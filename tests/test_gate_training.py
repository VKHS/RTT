# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Training the proposal for, and through, the gate that will execute it."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pytest
import torch

from rtt.core import api as R
from small_system import small_system


def _policy(s, **kw):
    return R.PolicySpec(name="gate-test", kind="rtt", H_plus=0.05, H_row=1.0,
                        radii={l: 0.0 for l in s.cfg.open_depths()}, **kw)


def _call(s, index: int = 0, component: str = "clean"):
    return s.env.build(s.env.generator.make("gate-test", "fit", component, index))


def test_adapter_starts_at_the_incumbent_and_does_not_store_it():
    s = small_system(adapter=True)
    ctx = _call(s)
    s.system.prepare_call(ctx)
    candidates = s.system.proposal.candidates(ctx.inc_states[-1], s.cfg.T - 1, ctx)
    assert candidates.shape == (2, ctx.n, s.cfg.hidden)
    assert float(candidates[0].abs().max()) == 0.0 < float(candidates[1].abs().max())
    assert not any("head" in name or "enc" in name for name in s.system.proposal.state_dict())


@pytest.mark.parametrize("target,rises", [(1e-6, True), (10.0, False)])
def test_price_weight_is_a_dual_variable(target, rises):
    s = small_system(adapter=True, proposal_price_target=target, proposal_dual_step=0.001, lr_proposal=1e-2)
    info = R.train_native_proposal(s.system, s.env, s.cfg, 6, seed=1)
    assert info["final_one_sided_price"] > 0
    assert (info["price_weight"] > 0) == rises and info["price_weight"] >= 0


def test_raw_update_and_its_training_use_the_declared_depths_and_weight():
    s = small_system(proposal_depths=(7,), proposal_raw_weight=0.5)
    ctx = _call(s)
    s.system.prepare_call(ctx)
    res = s.system.run(ctx, R.PolicySpec(name="raw", kind="raw", certify=False))
    assert list(res.steps) == [7] and torch.equal(res.states[7], ctx.inc_states[7])
    candidates = R.norm_trim(s.system.proposal.candidates(ctx.inc_states[8], 7, ctx), s.cfg.row_trim)
    assert torch.allclose(res.steps[7], 0.5 * candidates.sum(0))


def test_replay_reproduces_the_executed_call_and_trains_only_the_proposal():
    s = small_system(min_descent=0.0)              # also keep the small steps at internal depths
    ctx = _call(s, component="cache")
    replay = R.GateReplay()
    for p in s.system.proposal.parameters():
        p.requires_grad_(True)
    res = s.system.run(ctx, _policy(s), hook=replay.seen, post_hook=replay.accepted)
    assert len(replay.steps) == len(res.steps) > 1
    logits = replay.logits(s.system, ctx, res.states)
    assert torch.allclose(logits, res.logits_T[ctx.q_idx], atol=1e-5)
    logits.square().sum().backward()
    assert sum(float(p.grad.abs().sum()) for p in s.system.proposal.parameters() if p.grad is not None) > 0
    assert all(p.grad is None for p in s.system.heads.parameters())


def test_joint_phase_moves_the_proposal_and_freezes_it_again():
    s = small_system(lr_joint=1e-2, kappa_train=0.0)
    before = {k: v.clone() for k, v in s.system.proposal.state_dict().items()}
    info = R.train_heads(s.system, s.env, s.cfg, 1, seed=3, joint_steps=3, price_weight=0.1)
    assert info["joint_steps"] == 3 and info["gate_price"] >= 0
    after = s.system.proposal.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)
    assert not any(p.requires_grad for p in s.system.proposal.parameters())


def test_rows_never_receive_more_than_their_allowance():
    s = small_system()
    s.cfg.budget_reserve = 0.1
    ctx = _call(s)
    seen = {}
    s.system.run(ctx, _policy(s), hook=lambda info: seen.update({info["l"]: info}))
    last = seen[s.cfg.T - 1]
    bound = 0.9 * 1.0 / s.system.gamma
    assert float(last["rho"].max()) <= bound * (1 + 1e-6)
    assert bool((torch.linalg.norm(last["D"], dim=2) <= last["rho"] * (1 + 1e-5)).all())


def test_calibration_skips_levels_that_its_sample_cannot_support(monkeypatch):
    s = small_system()
    member = R.member_by_name("m4_25zeta")
    shares = {l: (0.98 if l == 7 else 0.005) for l in s.cfg.open_depths()}
    built = []
    build = s.env.build
    monkeypatch.setattr(s.env, "build", lambda spec, **kw: built.append(spec.stage) or build(spec, **kw))
    out = R.calibrate_member(s.system, s.env, s.cfg, member, "caps", shares, 12, "skip", pool="fit")
    assert {stage.rsplit(":", 1)[1] for stage in built} == {"d7"} and len(built) == 12
    assert all(out["radii"][str(l)] == float("inf") for l in s.cfg.open_depths() if l != 7)
    assert np.isfinite(out["radii"]["7"])


def _configured(tmp_path, **values):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(values))
    return R.config_from_args(argparse.Namespace(scale="full", config=str(path), seed=1))


def test_suite_registers_a_subset_of_members_and_swaps(tmp_path):
    cfg = _configured(tmp_path, members=["m3_10zeta", "m4_25zeta"], swaps=["swap_no_row"], call_sizes=[4096])
    tasks = {stage: [t["task"] for t in R.list_tasks(stage, cfg, None, {"breadth": False})]
             for stage in ("calibration", "selection")}
    assert tasks["calibration"] == ["native__m3_10zeta", "native__m4_25zeta", "native__swap_no_row"]
    assert len(tasks["selection"]) == 2 * 4 + 1
    everything = _configured(tmp_path)
    assert len(R.registered_library(everything)) == len(R.default_library())
    assert R.registered_swaps(everything) == R.SWAPS


@pytest.mark.parametrize("values", [{"members": ["m1_tolerance_point"]}, {"members": ["nonsense", "m4_25zeta"]},
                                    {"swaps": ["nonsense"]}, {"primary_corrector": "nonsense"},
                                    {"proposal_depths": [3]}, {"proposal_raw_weight": 1.5},
                                    {"reference_dtype": "float16"}, {"proposal_kind": "nonsense"}])
def test_invalid_declarations_are_rejected(tmp_path, values):
    with pytest.raises(R.RTTFailure):
        _configured(tmp_path, **values)
