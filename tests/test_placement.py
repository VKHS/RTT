# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Placement must bill a replayed step the way the gate bills it."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rtt.core import api as R
from rtt.core.placement import STEP_GRID, replay_cells
from small_system import small_system


def replay(system, env, cfg, index=0):
    """The information that the gate hands to its hook at every open depth of one call."""
    call = env.build(env.generator.make("placement", "fit", "mixture", index))
    system.prepare_call(call, time_prefix=False)
    seen = {}

    def hook(info):
        seen[info["l"]] = info
    system.run(call, R.PolicySpec(name="placement", kind="rtt", H_plus=cfg.H_plus, H_row=cfg.H_row), hook=hook)
    return call, seen


def test_last_depth_is_billed_at_the_exact_one_sided_price():
    s = small_system()
    call, seen = replay(s.system, s.env, s.cfg, index=7)          # a call with a useful step
    info = seen[s.cfg.T - 1]
    gain, paid = replay_cells(s.system, call, info)
    q, w = call.q_idx, call.w64[call.q_idx]
    before = torch.log_softmax(s.inc.logits(info["Hbar"])[q].double(), 1)
    slope = R.true_slope_field(s.system, call, s.cfg.T - 1, info["Hbar"])[q].double()
    found = 0
    for block in range(s.cfg.K_roles):
        best = (0.0, 0.0)
        for m in range(info["D"].shape[0]):
            direction = torch.where((info["roles"] == block).view(-1, 1), info["D"][m], torch.zeros_like(info["D"][m]))
            for j in range(1, STEP_GRID + 1):
                t = j / STEP_GRID
                state = info["Hbar"].double().clone()
                state[q] += t * direction.double()
                after = torch.log_softmax(s.inc.logits(state.float())[q].double(), 1)
                price = float((w * (before - after).max(1).values).sum())
                remainder = float((w * (before.exp() * (before - after)).sum(1)).sum())
                linear = float((slope * direction.double()).sum()) * t
                net = -linear - remainder / s.cfg.omega
                if linear < 0 and net > best[0]:
                    best = (net, price)
        assert gain[block] == pytest.approx(best[0], abs=2e-6)
        assert paid[block] == pytest.approx(best[1], abs=2e-5)
        found += best[0] > 0
    assert found, "the fixture must contain a useful step"


def test_window_depths_never_cost_more_than_their_contract():
    s = small_system()
    call, seen = replay(s.system, s.env, s.cfg)
    cheaper = 0
    for depth, info in seen.items():
        if s.cfg.depth_kind(depth) == "last":
            continue
        s.cfg.placement_charge = "certified"
        gain, paid = replay_cells(s.system, call, info)
        s.cfg.placement_charge = "contract"
        gain_contract, contract = replay_cells(s.system, call, info)
        np.testing.assert_allclose(gain, gain_contract, rtol=1e-12)
        assert np.all(paid <= contract * (1 + 1e-12))
        if s.cfg.depth_kind(depth) == "contract":
            np.testing.assert_allclose(paid, contract, rtol=1e-12)
        else:
            cheaper += int(np.any(paid < 0.99 * contract))
    assert cheaper, "at least one window step must be cheaper than its contract"


def test_saved_first_release_suites_keep_the_contract_rule():
    assert R.restored_config({}).placement_charge == "contract"
    assert R.RTTConfig().placement_charge == "certified"


def test_expected_spend_allowance_opens_more_cells():
    s = small_system()
    caps = {}
    for fraction in (0.01, 5.0):
        s.cfg.expected_spend_frac = fraction
        placed = R.run_placement(s.system, s.env, s.cfg, 2, 1)
        caps[fraction] = placed["caps"]
        assert placed["expected_spend_used"] <= max(fraction * s.cfg.H_plus, placed["spend"].max() / 2) + 1e-12
        assert sum(placed["trust_share"].values()) == pytest.approx(1.0)
    assert caps[0.01].sum() < caps[5.0].sum()
