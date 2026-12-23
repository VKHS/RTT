"""The reference continuation in float64 and the accumulation lengths of the checker."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rtt.core import api as R


def _system(reference_dtype: str, hub: int = 0) -> SimpleNamespace:
    """A small tanh-diffusion incumbent; ``hub`` adds one node connected to that many others."""
    torch.manual_seed(5)
    cfg = R.RTTConfig(T=8, open_first=3, b_window=3, hidden=12, enc_hidden=16, att_dim=4, head_hidden=16,
                      bank_size=4, spectral_rank=4, spectral_rank_tight=8, probes_per_sign=4, nq=24,
                      reference_dtype=reference_dtype)
    n = 400
    graph = R.synthetic_graph(n=n, num_classes=3, num_features=6, seed=7, avg_degree=6)
    if hub:
        u, v = np.concatenate([graph.und_u, np.zeros(hub, np.int64)]), np.concatenate([graph.und_v, np.arange(1, hub + 1)])
        pairs = np.unique(np.stack([np.minimum(u, v), np.maximum(u, v)]), axis=1)
        graph.und_u, graph.und_v = pairs[0], pairs[1]
    roles = R.DataRoles(pools={name: np.arange(n) for name in ("fit", "dev19", "final19")}, notes=[])
    env = R.BaseEnv(graph, roles, cfg, torch.device("cpu"), suite_seed=3)
    inc = R.TanhDiffusionIncumbent(6, 3, cfg, seed=11)
    inc.freeze()
    inc.eval()
    for p in inc.parameters():
        p.requires_grad_(False)
    env.attach_incumbent(inc)
    proposal = R.NativeProposal(cfg.hidden, cfg, seed=2)
    heads = R.RTTHeads(R.feature_dim(3, len(cfg.open_depths()), cfg.probes_per_sign), 3, len(cfg.open_depths()), cfg)
    with torch.no_grad():
        proposal.log_scale.fill_(0.0)
        heads.post.lins[-1].bias.copy_(torch.tensor([1.0, -0.5, -0.5]))
    registry = {"gamma": inc.gamma_delta(), "open_depths": cfg.open_depths(), "caps": R.uniform_caps(cfg),
                "growth": np.ones(cfg.T + 1)}
    system = R.RTTSystem(inc, proposal, heads, registry, cfg, torch.device("cpu"))
    return SimpleNamespace(cfg=cfg, env=env, inc=inc, system=system, checker=R.Checker(system))


def _policy(s, radius: float = 0.0, **kw):
    return R.PolicySpec(name="reference-test", kind="rtt", H_plus=0.05, H_row=1.0,
                        radii={l: radius for l in s.cfg.open_depths()}, **kw)


def _call(s, component: str = "clean", index: int = 0):
    return s.env.build(s.env.generator.make("reference-test", "final19", component, index))


def _damage(reference, served):
    a, b = (torch.log_softmax(z.double(), 1) for z in (reference, served))
    return (a - b).max(1).values


@pytest.mark.parametrize("component", ["clean", "cache", "noise", "dropout", "stress"])
def test_released_calls_respect_both_certificates_against_the_float64_reference(component):
    s = _system("float64")
    for index in range(3):
        ctx = _call(s, component, index)
        served, res, cert, _ = R.serve(s.system, s.checker, ctx, _policy(s))
        assert cert.mode in ("R1", "R2") and res.steps
        rows = _damage(s.system.reference_logits(ctx)[ctx.q_idx], served)
        assert 0.0 < float(rows.mean()) <= cert.damage_bound <= 0.05
        assert bool((rows <= cert.row_bounds).all()) and cert.row_bound_max <= 1.0
        assert cert.alloc["incumbent_f32_deviation"] < 1e-9


def test_fallback_and_no_step_serve_exactly_the_evaluation_reference(monkeypatch):
    s = _system("float64")
    ctx = _call(s, "cache")
    served, res, cert, _ = R.serve(s.system, s.checker, ctx, _policy(s, radius=float("inf")))
    assert cert.mode == "NO_STEP" and res.l0 is None
    s.system.prepare_call(ctx)                         # offline evaluation adds the endpoint afterwards
    assert torch.equal(served, ctx.inc_logits[ctx.q_idx])

    ctx = _call(s, "cache", 1)
    certify = s.checker.certify

    def reject(*args):
        result = certify(*args)
        result.mode, result.passed = "F", False
        return result

    monkeypatch.setattr(s.checker, "certify", reject)
    served, res, cert, timing = R.serve(s.system, s.checker, ctx, _policy(s))
    assert cert.mode == "F" and res.l0 is not None and timing["fallback_s"] > 0
    s.system.prepare_call(ctx)
    assert torch.equal(served, ctx.inc_logits[ctx.q_idx])


def test_policy_that_opens_late_is_certified_from_the_shared_depth():
    s = _system("float64")
    late = s.cfg.T - 1
    ctx = _call(s)
    served, res, cert, _ = R.serve(s.system, s.checker, ctx, _policy(s, open_depths=[late]))
    assert res.first_open == late and res.start_depth == s.system.reference_depth() == s.cfg.open_first
    assert sorted(cert.charges) == list(range(s.cfg.open_first, s.cfg.T))
    assert all(cert.charge_kind[j] == "residual" and cert.charges[j] < 1e-4 for j in range(s.cfg.open_first, late))
    assert float(_damage(s.system.reference_logits(ctx)[ctx.q_idx], served).mean()) <= cert.damage_bound


def test_float32_allowance_grows_with_the_hub_and_float64_removes_it():
    allowance = {}
    for dtype in ("float32", "float64"):
        for hub in (0, 390):
            s = _system(dtype, hub)
            ctx = _call(s)
            res = s.system.run(ctx, _policy(s))
            allowance[dtype, hub] = s.checker.certify_once(ctx, res, _policy(s), s.cfg.spectral_rank
                                                           ).alloc["incumbent_f32_deviation"]
    assert allowance["float32", 390] > 1.5 * allowance["float32", 0] > 0
    assert max(allowance["float64", hub] for hub in (0, 390)) < 1e-6 * allowance["float32", 0]


def test_each_row_uses_its_own_accumulation_length():
    s = _system("float32", hub=390)
    ctx = _call(s)
    s.system.prepare_call(ctx)
    j = s.cfg.open_first
    H, H0 = ctx.inc_states[j].double(), ctx.H0.double()
    _, Z, PH, act = s.checker._transition64(ctx, H, H0, j)
    r = torch.zeros(ctx.n, dtype=torch.float64)
    per_row = s.checker._step_errors(ctx, H, H0, PH, Z, act, r, j)[1]
    # the measured float32 error of the same transition stays below the bound in every row
    executed = s.inc.transition(ctx.inc_states[j], ctx.H0, ctx.op, s.inc.weight(), ctx, j).double()
    exact = s.inc.transition(H, H0, ctx.op, s.inc.weight().double(), ctx, j)
    assert bool((torch.linalg.norm(executed - exact, dim=1) <= per_row).all())
    # one shared length, the maximum over rows, would charge an ordinary row for the hub
    monkey = SimpleNamespace(op=SimpleNamespace(mm=ctx.op.mm, deg=torch.full_like(ctx.op.deg, ctx.op.max_row_nnz)),
                             keep=ctx.keep)
    shared = s.checker._step_errors(monkey, H, H0, PH, Z, act, r, j)[1]
    assert bool((per_row <= shared).all()) and float(shared.median() / per_row.median()) > 5


def test_steps_below_the_numerical_resolution_are_not_executed():
    s = _system("float64")
    ctx = _call(s)
    res = s.system.run(ctx, _policy(s))
    gains = [-r.phi_prov for r in res.records.values() if r.t is not None and np.any(r.t > 0)]
    assert gains and min(gains) >= s.cfg.min_descent
    s.cfg.min_descent = 10.0
    res = s.system.run(_call(s), _policy(s))
    assert res.l0 is None and {r.status for r in res.records.values()} >= {"below_min_descent"}


def test_first_release_configuration_keeps_its_arithmetic_and_basis():
    stored = R.RTTConfig().to_dict()
    for name in R.FIRST_RELEASE_DEFAULTS:
        stored.pop(name)
    stored["nq"] = 77
    old = R.restored_config(stored)
    assert old.nq == 77 and isinstance(old.call_sizes, tuple)
    assert (old.reference_dtype, old.field_basis, old.posterior_inputs) == ("float32", "hops", "lens")
    new = R.restored_config(R.RTTConfig().to_dict())
    assert new == R.RTTConfig()
