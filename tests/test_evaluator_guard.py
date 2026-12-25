# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The output-space guard as a policy of the native audit."""
from __future__ import annotations

import numpy as np
import torch

from rtt import guard
from rtt.core import api as R
from small_system import small_system


def _records(s, policies, index):
    evaluator = R.Evaluator(s.system, s.checker, s.env, s.cfg, {})
    call = s.env.generator.make("guard audit", "final19", "mixture", index)
    with torch.no_grad():
        return {r["policy"]: r for r in evaluator.evaluate_call(call, policies)}, s.env.build(call)


def test_guarded_update_is_audited_like_every_other_policy():
    s = small_system()
    policies = [R.PolicyDef("raw", "raw", R.PolicySpec(name="raw", kind="raw", certify=False)),
                R.PolicyDef("guard_raw", "guard", None, {"update": "raw", "H_plus": 0.02, "H_row": 0.5})]
    for index in range(3):
        records, call = _records(s, policies, index)
        guarded, raw = records["guard_raw"], records["raw"]
        assert guarded["mode"] == "GUARDED" and guarded["status"] == raw["status"] == "OK"
        assert 0 < guarded["exact_S_plus"] <= 0.02 and guarded["max_row_dinf"] <= 0.5
        assert guarded["latency_s"] > raw["latency_s"]                 # it needs both predictions
        s.system.prepare_call(call)
        result = s.system.run(call, R.PolicySpec(name="raw", kind="raw", certify=False))
        today, update = (torch.softmax(z[call.q_idx].double(), 1) for z in (call.inc_logits, result.logits_T))
        served = guard.serve(today, update, call_budget=0.02, row_budget=0.5)
        rows = np.arange(len(call.y_q))
        change = torch.log(served.probs)[rows, call.y_q] - torch.log(today)[rows, call.y_q]
        np.testing.assert_allclose(guarded["gain"], float(change.mean()), atol=1e-9)


def test_ungated_frontier_update_is_the_average_of_its_two_candidates():
    s = small_system(open_first=7, b_window=1, row_trim_nats=16.0)
    s.system.proposal = proposal = R.FrontierProposal(s.inc, s.cfg, seed=4)
    with torch.no_grad():
        proposal.posterior.lins[-1].weight.normal_(0.0, 0.5, generator=torch.Generator().manual_seed(1))
    call = s.env.build(s.env.generator.make("raw update", "final19", "mixture", 0))
    s.system.prepare_call(call)
    with torch.no_grad():
        result = s.system.run(call, R.PolicySpec(name="raw", kind="raw", certify=False))
        before = s.inc.transition(call.inc_states[7], call.H0, call.op, s.inc.weight(), call, 7)
        average = before + proposal.candidates(before, 7, call).mean(0)
    torch.testing.assert_close(result.states[8], average, atol=1e-5, rtol=1e-5)
