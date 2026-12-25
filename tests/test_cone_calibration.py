# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The calibration score covers exactly the steps that the gate can take."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from rtt.core import api as R
from small_system import small_system


@pytest.mark.parametrize("size", [1, 2, 3, 6])
def test_score_is_the_smallest_radius_for_every_nonnegative_step(size):
    rng = np.random.default_rng(size)
    for _ in range(40):
        root = rng.normal(size=(size, size))
        S, error = root @ root.T + 1e-3 * np.eye(size), rng.normal(size=size) * 10.0 ** rng.integers(-3, 3)
        score = R.cone_score(error, S)
        steps = rng.exponential(size=(4000, size)) * (rng.random((4000, size)) < 0.6)
        steps = steps[steps.any(1)]
        ratios = (steps @ error) / np.sqrt(np.einsum("ni,ij,nj->n", steps, S, steps))
        assert ratios.max() <= score * (1 + 1e-9) + 1e-12
        assert score <= np.sqrt(error @ np.linalg.solve(S, error)) * (1 + 1e-9)
        if size <= 2 and score > 0:
            assert ratios.max() >= 0.97 * score


def test_harmless_errors_and_rank_deficient_covariances():
    assert R.cone_score(np.array([-1.0, -2.0]), np.eye(2)) == 0.0            # the true slope is better than predicted
    assert R.cone_score(np.array([3.0, 0.0]), np.eye(2)) == pytest.approx(3.0)
    direction = np.array([1.0, 2.0])                                          # two collinear candidates
    assert R.cone_score(0.5 * direction, np.outer(direction, direction)) == pytest.approx(0.5)


def test_covered_calls_never_lose_whatever_the_covariance_says():
    """The implication behind G6: a radius at least as large as the score of a call rules out a loss on it."""
    s = small_system()
    stepped = 0
    for index in range(16):
        call = s.env.build(s.env.generator.make("cone", "final19", "mixture", index))
        s.system.prepare_call(call)
        last = s.cfg.T - 1
        seen = {}

        def policy(radius):
            return R.PolicySpec(name="p", kind="rtt", H_plus=0.05, H_row=1.0, open_depths=[last],
                                radii={l: radius for l in s.cfg.open_depths()})
        with torch.no_grad():
            s.system.run(call, policy(0.0), hook=lambda info: seen.update(score=R.calibration_score(s.system, call, info)))
            res = s.system.run(call, policy(1.001 * seen["score"]))          # the smallest radius that covers this call
        if not res.steps:
            continue
        labels = call.y_q.view(-1, 1)
        before = torch.log_softmax(s.system.reference_logits(call)[call.q_idx].double(), 1).gather(1, labels)
        after = torch.log_softmax(res.logits_T[call.q_idx].double(), 1).gather(1, labels)
        assert float((call.w64[call.q_idx].view(-1, 1) * (before - after)).sum()) <= 1e-7
        stepped += 1
    assert stepped >= 3


def test_first_release_suites_keep_the_joint_score():
    assert R.restored_config({}).calibration_cone is False and R.RTTConfig().calibration_cone is True
