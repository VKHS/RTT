# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Exact row prices at the last depth, and the proposal that aims at the output frontier."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from rtt.core import api as R
from rtt.frontier import continuous_floor_frontier
from small_system import small_system


def one_sided(before, after):
    return (torch.log_softmax(before.double(), 1) - torch.log_softmax(after.double(), 1)).max(1).values


def frontier_system(**overrides):
    s = small_system(row_trim_nats=50.0, **overrides)
    torch.manual_seed(8)
    s.cfg.proposal_kind = "frontier"
    proposal = R.make_native_proposal(s.inc, s.cfg, 1)
    with torch.no_grad():
        proposal.posterior.lins[-1].bias.copy_(torch.tensor([1.5, -0.5, -1.0]))
    s.system.proposal = proposal
    return s


def call_of(s, index=0, component="mixture"):
    call = s.env.build(s.env.generator.make("frontier", "final19", component, index))
    s.system.prepare_call(call)
    return call


def policy(s, H_plus=0.05, **kw):
    return R.PolicySpec(name="p", kind="rtt", H_plus=H_plus, H_row=kw.pop("H_row", 1.0),
                        radii={l: 0.0 for l in s.cfg.open_depths()}, **kw)


def test_row_scale_is_the_largest_one_inside_the_allowance():
    torch.manual_seed(0)
    n, d, C = 200, 5, 4
    z, A, cand = torch.randn(n, C), torch.randn(d, C), 3 * torch.randn(2, n, d)
    allowance = torch.rand(n) * 1.5
    allowance[:5] = 0.0
    cap = torch.where(torch.arange(n) % 7 == 0, 0.5, 1.0)
    cap[-3:] = 0.0
    scale = R.exact_row_scale(cand, z, A, allowance, cap)
    for m in range(2):
        for factor, inside in ((1.0, True), (1.01, False)):
            price = one_sided(z, z + (factor * scale[m] * cap).unsqueeze(1) * cand[m] @ A)
            clipped = (scale[m] > 0) & (scale[m] < 1)
            if inside:
                assert bool((price <= allowance + 1e-5).all())
            else:
                assert bool((price[clipped] > allowance[clipped]).all()) and int(clipped.sum()) > 20
    assert bool((scale[:, -3:] == 0).all()) and bool((scale[:, :5] < 1e-6).all())
    # every point of the capped hull keeps the allowance, not only its corners
    for _ in range(20):
        t = torch.rand(2, n)
        t = t / t.sum(0).clamp_min(1.0) * cap
        step = (t.unsqueeze(2) * scale.unsqueeze(2) * cand).sum(0)
        assert bool((one_sided(z, z + step @ A) <= allowance + 1e-5).all())


def test_candidates_reach_the_frontier_points_of_their_posterior():
    s = frontier_system()
    call = call_of(s)
    state, q = call.inc_states[-1], call.q_idx
    steps = s.system.proposal.candidates(state, s.cfg.T - 1, call)
    z, posterior = s.system.proposal.predict(state, call)
    share = 1.0 - s.cfg.budget_reserve
    for step, budget in zip(steps, s.cfg.frontier_budgets):
        target = continuous_floor_frontier(posterior.double(), torch.softmax(z.double(), 1), call.w64[q],
                                           share * budget, share * s.cfg.H_row)[1]
        reached = torch.softmax(s.inc.logits(state + step)[q].double(), 1)
        torch.testing.assert_close(reached, target, atol=2e-5, rtol=0)
        assert float((call.w64[q] * one_sided(z, s.inc.logits(state + step)[q])).sum()) <= budget
    assert not s.system.proposal.candidates(state, s.cfg.T - 2, call).any()
    outside = torch.ones(call.n, dtype=torch.bool)
    outside[q] = False
    assert not steps[:, outside].any()


@pytest.mark.parametrize("component", ["clean", "cache", "noise", "dropout", "stress"])
@pytest.mark.parametrize("H_row", [0.15, 1.0])
def test_exact_row_price_admits_more_and_stays_certified(component, H_row):
    spent = {}
    for exact in (True, False):
        s = frontier_system(exact_row_price=exact)
        call = call_of(s, component=component)
        with torch.no_grad():
            served, res, cert, _ = R.serve(s.system, s.checker, call, policy(s, H_row=H_row))
        assert cert.mode in ("R1", "R2") and res.steps
        reference = s.system.reference_logits(call)[call.q_idx]
        rows = one_sided(reference, served)
        assert bool((rows <= cert.row_bounds + 1e-12).all()) and float(cert.row_bounds.max()) <= H_row
        assert float((call.w64[call.q_idx] * rows).sum()) <= cert.damage_bound <= 0.05
        spent[exact] = float((call.w64[call.q_idx] * rows).sum())
    assert spent[True] >= spent[False] - 1e-9
    if H_row < 1.0:                                   # here the row budget binds
        assert spent[True] > 1.05 * spent[False]


def test_earlier_steps_are_added_to_the_exact_row_price():
    """With a step before the last depth the row certificate still holds and never exceeds Gamma times the radius."""
    s = small_system(row_trim_nats=50.0)
    call = call_of(s)
    with torch.no_grad():
        served, res, cert, _ = R.serve(s.system, s.checker, call, policy(s, H_plus=0.2))
    accepted = [l for l, rec in res.records.items() if rec.t is not None and np.any(np.asarray(rec.t) > 0)]
    assert max(accepted) == s.cfg.T - 1 and min(accepted) < s.cfg.T - 1
    rows = one_sided(s.system.reference_logits(call)[call.q_idx], served)
    assert bool((rows <= cert.row_bounds + 1e-12).all())
    loose = R.Checker(s.system)
    loose.cfg = dataclasses.replace(s.cfg, exact_row_price=False)
    radius = loose.certify_once(call, res, policy(s, H_plus=0.2), s.cfg.spectral_rank).row_bounds
    assert bool((cert.row_bounds <= radius + 1e-12).all()) and bool((cert.row_bounds < 0.9 * radius).any())


def test_a_tampered_last_step_is_still_rejected():
    s = frontier_system()
    call = call_of(s)
    with torch.no_grad():
        res = s.system.run(call, policy(s))
        assert s.checker.certify(call, res, policy(s)).passed
        res.states[-1] = res.states[-1].clone()
        res.states[-1][call.q_idx[0]] += 40.0
        res.logits_T = s.inc.logits(res.states[-1])
    assert s.checker.certify(call, res, policy(s)).mode == "F"


def test_training_lowers_the_posterior_loss_and_node_weights_learn_from_the_gain():
    s = frontier_system(lr_schedule="cosine", lr_heads=1e-2)
    s.system.proposal = R.make_native_proposal(s.inc, s.cfg, 1)

    def loss():
        total = 0.0
        for index in range(40):
            call = s.env.build(s.env.generator.make("phase2_proposal", "fit", "mixture", index))
            s.system.prepare_call(call)
            _, posterior = s.system.proposal.predict(call.inc_states[-1], call)
            total -= float(torch.log(posterior.gather(1, call.y_q.view(-1, 1))).mean()) / 40
        return total
    with torch.no_grad():
        before = loss()
    R.train_native_proposal(s.system, s.env, s.cfg, 300, seed=3)
    assert loss() < before - 0.01
    assert not any(p.requires_grad for p in s.system.proposal.parameters())
    s.system.reg["caps_train"] = R.uniform_caps(s.cfg)
    assert s.cfg.node_weight_loss == "gain"
    assert R.train_heads(s.system, s.env, s.cfg, 6, seed=4)["theta"] < 0       # the scaled step lowers the loss


def test_first_release_suites_keep_their_rules():
    old, new = R.restored_config({}), R.RTTConfig()
    assert (old.exact_row_price, old.node_weight_loss, old.lr_schedule) == (False, "sign", "constant")
    assert (new.exact_row_price, new.node_weight_loss) == (True, "gain")
