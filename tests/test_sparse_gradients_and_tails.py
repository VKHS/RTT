# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Edge-only gradients, restricted tangents, the local adjoint and the squaring bound."""
import types

import numpy as np
import pytest
import torch

from rtt.core import api as rtt


def _operator(n=40, edges=90, seed=0):
    pairs = np.random.default_rng(seed).integers(0, n, (2, edges))
    u, v = rtt._undirected_unique(pairs[0], pairs[1], n)
    rows, cols = rtt.directed_from_undirected(u, v)
    return rtt.GraphOp(n, torch.from_numpy(rows), torch.from_numpy(cols), torch.device("cpu"))


def _system(activation="tanh", component="clean", seed=5):
    cfg = rtt.RTTConfig(T=8, open_first=3, b_window=4, hidden=10, enc_hidden=12, nq=9, activation=activation,
                        spectral_rank=4, spectral_rank_tight=8, reserved_nodes=8)
    graph = rtt.synthetic_graph(n=160, num_classes=3, num_features=6, seed=seed, avg_degree=3.0)
    env = rtt.BaseEnv(graph, rtt.make_data_roles(graph, cfg, seed=1), cfg, torch.device("cpu"))
    inc = rtt.TanhDiffusionIncumbent(6, 3, cfg, seed)
    inc.freeze()
    inc.eval()
    for p in inc.parameters():
        p.requires_grad_(False)
    env.attach_incumbent(inc)
    ctx = env.build(env.generator.make("t", "final19", component, 0))
    ctx.H0 = inc.encode(ctx.x)
    ctx.inc_states = rtt.incumbent_rollout(inc, ctx.H0, ctx.op, masks=ctx)
    return cfg, inc, ctx


def test_every_sparse_gradient_matches_finite_differences():
    op = _operator()
    g = torch.Generator().manual_seed(0)
    draw = lambda *shape: torch.randn(*shape, dtype=torch.float64, generator=g, requires_grad=True)  # noqa: E731
    X, values, q, k = draw(op.n, 4), draw(op.nnz), draw(op.n, 3), draw(op.n, 3)
    assert torch.autograd.gradcheck(op.mm, (X,))
    assert torch.autograd.gradcheck(op.tmm, (X,))
    assert torch.autograd.gradcheck(op.edge_values_mm, (values, X))
    assert torch.autograd.gradcheck(op.edge_dot, (q, k))
    dense = torch.zeros(op.n, op.n, dtype=torch.float64)
    dense[op.rows, op.cols] = values.detach()
    torch.testing.assert_close(op.edge_values_mm(values, X), dense @ X)


def test_proposal_gradient_never_forms_a_dense_graph_matrix():
    # The stock gradient of torch.sparse.mm needs n * n floats: 40 GB for this graph.
    n = 100_000
    op = _operator(n=n, edges=150_000, seed=1)
    proposal = rtt.NativeProposal(4, rtt.RTTConfig(hidden=4, att_dim=2, bank_size=2, T=4))
    state = torch.randn(n, 4)
    candidates = proposal.candidates(state, 1, types.SimpleNamespace(op=op))
    candidates.square().sum().backward()
    for name in ("q_att", "k_att", "v_att"):
        assert float(getattr(proposal, name).weight.grad.abs().sum()) > 0


@pytest.mark.parametrize("component", ["clean", "cache", "degree", "stress"])
@pytest.mark.parametrize("depth", [3, 5, 7])
def test_restricted_tangents_equal_the_full_pass(component, depth):
    _, inc, ctx = _system(component=component)
    rows = torch.arange(0, ctx.n, 2)
    tangents = torch.randn(5, len(rows), inc.hidden)
    full = torch.zeros(5, ctx.n, inc.hidden)
    full[:, rows] = tangents
    _, derivs = rtt.tail_forward(inc, ctx, ctx.inc_states[depth], depth)
    expected = rtt.tail_jvp(inc, ctx, derivs, depth, full)[:, ctx.q_idx]
    actual = rtt.tail_jvp_scored(inc, ctx, derivs, depth, rows, tangents)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("component", ["clean", "cache"])
def test_local_adjoint_is_exact_for_a_linear_tail_and_close_near_the_end(component):
    for activation, tolerance in (("identity", 1e-5), ("tanh", 0.15)):
        _, inc, ctx = _system(activation=activation, component=component)
        depth = 5 if activation == "identity" else 6
        terminal = rtt.terminal_ce_grad(inc, ctx, ctx.inc_states[-1])
        _, derivs = rtt.tail_forward(inc, ctx, ctx.inc_states[depth], depth)
        exact = rtt.tail_vjp(inc, ctx, derivs, depth, terminal)
        _, Z = inc.transition(ctx.inc_states[depth - 1], ctx.H0, ctx.op, inc.weight(), ctx, depth - 1, return_pre=True)
        local = rtt.local_adjoint(inc, ctx, Z, depth, terminal)
        assert len(local) == inc.T - depth + 1 and local[0] is terminal
        assert float((local[-1] - exact).norm() / exact.norm()) < tolerance


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_repeated_squaring_is_a_tight_upper_bound(dtype):
    g = torch.Generator().manual_seed(2)
    root = torch.randn(400, 8, 8, dtype=torch.float64, generator=g) * torch.logspace(-6, 3, 400, dtype=torch.float64).view(-1, 1, 1)
    M = root @ root.transpose(1, 2)
    exact = torch.linalg.eigvalsh(M)[:, -1]
    bound = rtt.spectral_norm_upper(M.to(dtype)).to(torch.float64)
    slack = 1e-5 if dtype == torch.float32 else 1e-12
    assert bool((bound >= exact * (1 - slack)).all()) and bool((bound <= exact * 8 ** (1 / 32) * (1 + slack)).all())
    equal = torch.eye(8, dtype=dtype).expand(2, 8, 8)                     # the worst case: no spectral gap
    torch.testing.assert_close(rtt.spectral_norm_upper(equal), torch.full((2,), 8 ** (1 / 32), dtype=dtype))
    assert float(rtt.spectral_norm_upper(torch.zeros(1, 8, 8, dtype=dtype))[0]) < 1e-30


def test_interval_factors_accept_either_spectral_bound():
    _, inc, ctx = _system()
    split = rtt.SpectralSplit(inc.weight(), 4)
    Z = (ctx.op.mm(ctx.inc_states[4]) @ inc.weight()).to(torch.float64)
    rho = torch.full((ctx.n,), 0.2, dtype=torch.float64)
    eig, mu, _ = rtt.interval_factors(Z, rho, split, "tanh", torch.float64)
    power, mu_power, _ = rtt.interval_factors(Z, rho, split, "tanh", torch.float64, spectral="power")
    assert bool((power >= eig * (1 - 1e-12)).all()) and bool((power <= eig * 4 ** (1 / 64) * (1 + 1e-9)).all())
    torch.testing.assert_close(mu, mu_power)
    with pytest.raises(ValueError):
        rtt.interval_factors(Z, rho, split, "tanh", torch.float64, spectral="guess")


def test_growth_gate_matches_the_registered_factors():
    gate = rtt.scalar_growth({l: (1.2059 / 0.9 - 0.1) / 0.9 for l in range(32)}, 0.1, 0.9, 32)
    assert gate[16] == pytest.approx(20.0, rel=1e-3) and gate[31] == pytest.approx(1.2059)
    usable = [l for l, growth in rtt.scalar_growth({l: 1.6 for l in range(32)}, 0.1, 0.9, 32).items() if growth <= 20]
    assert min(usable) == 23


def test_facade_restores_a_replaced_symbol_and_protects_the_original():
    original = rtt.barrier_solve
    rtt.barrier_solve = lambda: "replacement"
    assert rtt.barrier_solve() == "replacement"
    del rtt.barrier_solve
    assert rtt.barrier_solve is original
    with pytest.raises(AttributeError):
        del rtt.barrier_solve
    assert rtt.barrier_solve is original
