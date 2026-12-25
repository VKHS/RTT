#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Recompute every number of the paper that follows from its own text (seconds, no data).

Two kinds of check:

* exact instances: Proposition 2(b) and 2(c), the worked example in the proof of
  Theorem 1(ii), the rates quoted in Section 3.2 and the depth gate of Table 7,
  run through the engine's solver, prices and floor projection where they apply;
* derived table entries: confidence bounds from printed event counts, latency
  ratios from printed milliseconds, shares, totals and ledgers.

Agreement shows that the text, the tables and this code are consistent with each
other. It is not evidence about the experiments behind the printed counts.

    python experiments/paper_checks/run.py --out results/paper_checks
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from rtt.core import api as rtt  # noqa: E402
from rtt.frontier import project_probability_floor  # noqa: E402

ROWS: list[dict] = []


def check(where: str, quantity: str, printed: float, computed: float, digits: int) -> None:
    """The computed value must round to the printed one at its number of decimals."""
    ROWS.append({"where": where, "quantity": quantity, "printed": printed, "computed": float(computed),
                 "decimals": digits, "match": bool(abs(computed - printed) <= 0.5 * 10 ** -digits * (1 + 1e-9))})


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def binary(margin):
    p = sigmoid(margin)
    return np.stack([1 - p, p], -1)


def gain(posterior, before, after):
    return float((posterior * np.log(after / before)).sum(-1))


def cost(before, after):
    return float(np.log(before / after).max(-1))


# ---------------------------------------------------------------------------
def cancellation(delta: float = 1.5) -> dict:
    """Proposition 2(b), Figure 6(a-b): two helpful-looking internal effects that cancel."""
    path = np.eye(5) + np.diag(np.ones(4), 1) + np.diag(np.ones(4), -1)
    P = path / path.sum(1, keepdims=True)
    margin = np.full(5, -1.0)
    bumps = np.zeros((2, 5))
    bumps[0, 1], bumps[1, 3] = delta, -delta
    reference, scored, bayes = P @ margin, 2, np.array([0.5, 0.5])
    raw = P @ (margin + bumps.sum(0))
    before = binary(reference[scored])

    # Block program of Algorithm 1 at the last transport: one block per candidate.
    effect = np.stack([np.zeros(2), (P @ bumps.T)[scored]])                     # [class, candidate]
    slope = (before - bayes) @ effect
    z = torch.tensor([[0.0, reference[scored]]], dtype=torch.float64)
    terms = rtt.HeavyTerms(torch.tensor(effect[None]), torch.ones(1, dtype=torch.float64), p=torch.softmax(z, 1),
                           z=z, beta=1e6)
    keep = [k for k in range(2) if slope[k] < 0]                                # the nonnegative-slope screen
    zeros = np.zeros((2, 2))
    solution = rtt.solve_block_program(
        dict(nv=2, blocks=[(0, 1), (1, 2)], caps=[1.0, 1.0], a_t=slope, S_t=zeros, Q_t=zeros, kappa=0.0, B=0.2,
             branch="cplus", heavy=terms, last=True, Qr=1e-9 * np.eye(2), omega=0.9), rtt.RTTConfig())
    admitted = np.round(solution.t, 6)
    served = P @ (margin + admitted @ bumps)
    after = binary(served[scored])
    spent = cost(before, after)
    projected = project_probability_floor(bayes[None], before[None], np.array([spent])).numpy()[0]
    inert = [cost(before, binary(raw[scored])), gain(bayes, before, binary(raw[scored]))]
    w = "Proposition 2(b)"
    check(w, "terminal effect of the raw update at the scored node", 0.0, raw[scored] - reference[scored], 12)
    check(w, "gain of the raw update and of every inert rule", 0.0, inert[1], 12)
    check(w, "candidates kept by the slope screen", 1, len(keep), 0)
    check(w, "one-sided cost of admitting the helpful candidate", 0.161, spent, 3)
    check(w, "gain of admitting it", 0.089, gain(bayes, before, after), 3)
    check(w, "oracle projection's gain at the same cost", 0.089, gain(bayes, before, projected), 3)
    for i, value in enumerate([0.44, 0.38, 0.27, 0.18, 0.15]):
        check("Figure 6(a)", f"P(class 1) at node {i}, raw update", value, float(sigmoid(raw[i])), 2)
    for i, value in enumerate([0.44, 0.38, 0.38, 0.27, 0.27]):
        check("Figure 6(a)", f"P(class 1) at node {i}, RTT", value, float(sigmoid(served[i])), 2)
    return {"solver_status": solution.status, "admitted_coefficients": admitted.tolist(), "slopes": slope.tolist()}


def chain(T: int = 32, hops: int = 2) -> dict:
    """Proposition 2(c): evidence that starts L - 1 hops from the scored node."""
    bayes, lengths = np.array([0.5, 0.5]), []
    for L in range(2, 10):
        shift = np.diag(np.ones(L - 1), -1)
        shift[0, 0] = 1.0                                   # node 0 keeps its state; node i copies node i - 1
        ends = {}
        for evidence in (0, 1):
            state = np.full(L, -1.0)
            for depth in range(T - L, T):                   # H_{depth+1} = P H_depth, plus the step at depth T - L
                state = shift @ state
                if depth == T - L:
                    state = state + evidence * np.eye(L)[0]
            ends[evidence] = state[-1]
        before, after = binary(ends[0]), binary(ends[1])
        visible = range(max(0, L - 1 - hops), L)            # proposal rows a k-hop corrector can read at node L - 1
        lengths.append({"nodes": L, "distance": L - 1, "corrector_sees_evidence": 0 in visible,
                        "rtt_gain": gain(bayes, before, after), "rtt_cost": cost(before, after)})
        check("Proposition 2(c)", f"RTT gain at distance {L - 1}", 0.120, lengths[-1]["rtt_gain"], 3)
        check("Proposition 2(c)", f"one-sided cost at distance {L - 1}", 0.380, lengths[-1]["rtt_cost"], 3)
    return {"corrector_hops": hops, "lengths": lengths}


def analysis_examples() -> None:
    t, omega = 0.45, 0.9
    phi, change = -t / 2 + t * t / (2 * omega), -t / 2 + t * t / 2
    w = "Theorem 1(ii), worked example"
    check(w, "robust model", -0.1125, phi, 4)
    check(w, "loss change", -0.12375, change, 5)
    check(w, "slack", 0.01125, phi - change, 5)
    rate = lambda q, p: float(np.max(np.array([q, 1 - q]) / np.array([p, 1 - p])) - 1)  # noqa: E731
    check("Section 3.2", "R - 1 for incumbent 0.99, conditional 0.7", 29, rate(0.7, 0.99), 0)
    check("Section 3.2", "R - 1 for incumbent 0.6, conditional 0.8", 0.33, rate(0.8, 0.6), 2)
    eps, step = 1e-3, 1e-5
    p, q = np.array([0.5, 0.5]), np.array([0.5 + eps, 0.5 - eps])
    moved = p * np.exp([step, -step])
    moved /= moved.sum()
    check("Proposition 1(ii)", "sharp constant", 2.0, gain(q, p, moved) / (eps * max(cost(p, moved), cost(moved, p))), 1)
    factor = 0.9 * (1 - 0.9 + 0.9 * 1.6)
    check("Table 7", "global one-step factor", 1.386, factor, 3)
    check("Table 7", "largest factor that keeps depth 16 open", 1.206, 20 ** (1 / 16), 3)
    growth = rtt.scalar_growth({j: 1.6 for j in range(32)}, 0.1, 0.9, 32)
    check("Table 7", "first depth usable with the global factor alone", 23, min(l for l, g in growth.items() if g <= 20), 0)


def tables() -> None:
    upper = lambda k, n, delta=0.05: 100 * rtt.clopper_pearson_upper(k, n, delta)  # noqa: E731
    counts = [("RTT, registered", 12, .95), ("RTT + corrector", 12, .95), ("corrector, 2-hop + rows", 14, 1.07),
              ("corrector, 2-hop", 14, 1.07), ("corrector, per row", 13, 1.01), ("corrector, 4-hop + rows", 14, 1.07),
              ("corrector, 8-hop + rows", 15, 1.13), ("adaptive mixing", 15, 1.13), ("uniform mixing", 14, 1.07),
              ("floor projection", 15, 1.13), ("uniform projection", 14, 1.07), ("per-node switch", 17, 1.24),
              ("matched TR", 18, 1.30), ("TR end to end", 19, 1.36), ("fine-tuned", 45, 2.81), ("KL fine-tuning", 29, 1.93),
              ("D_inf fine-tuning", 27, 1.81), ("positive-congruent", 30, 1.98), ("regression-aware", 30, 1.98),
              ("trained on corruptions", 62, 3.73), ("raw update", 159, 8.81), ("per-depth radii", 13, 1.01),
              ("no row budget", 12, .95), ("mean-pooled features", 13, 1.01), ("probe slopes", 15, 1.13),
              ("symmetric, 0.05", 10, .83), ("symmetric, 0.3", 14, 1.07), ("global factors", 11, .89), ("late 8", 11, .89)]
    for name, k, value in counts:
        check("Tables 2 and 12", f"call bound u, {name}", value, upper(k, 2048), 2)
    for name, k, value in [("TSA", 12, .95), ("STEM", 10, .83)]:
        check("Table 5", f"call bound u, {name}", value, upper(k, 2048), 2)
    for name, k, n, one, ten in [
            ("mixture event", 12, 2048, .95, 1.18), ("accuracy drop", 21, 2048, 1.47, 1.75), ("negative flips", 9, 2048, .77, .97),
            ("clean", 8, 4096, .35, .45), ("degree", 25, 4096, .85, 1.00), ("cache", 35, 4096, 1.13, 1.30),
            ("noise", 29, 4096, .96, 1.12), ("dropout", 27, 4096, .91, 1.06), ("severe stress", 41, 4096, 1.30, 1.48)]:
        check("Table 9(b)", f"{name}, bound at 0.05", one, upper(k, n), 2)
        check("Table 9(b)", f"{name}, bound at 0.05/10", ten, upper(k, n, 0.005), 2)
    for name, k, value in [("RTT", 16, 1.18), ("corrector", 17, 1.24), ("matched TR", 24, 1.64), ("KL fine-tuning", 38, 2.43)]:
        check("Table 10(b)", f"2020 cohort bound, {name}", value, upper(k, 2048), 2)
    for name, part, value in [("first-pass release", 2035, 99.37), ("first-pass failure", 13, .63),
                              ("re-certified", 6, .29), ("fallback", 7, .34)]:
        check("Table 9(a)", f"{name}, share of calls (%)", value, 100 * part / 2048, 2)
    check("Table 9(a)", "calls in the ledger", 2048, 2035 + 6 + 7, 0)
    for name, parts in [("TSA", (2030, 10, 8)), ("STEM", (2028, 10, 10))]:
        check("Table 5", f"calls in the {name} ledger", 2048, sum(parts), 0)
    check("Table 4", "gain retained by TSA + RTT (%)", 90.0, 100 * 7.2 / 8.0, 1)
    check("Table 4", "gain retained by STEM + RTT (%)", 88.1, 100 * 7.4 / 8.4, 1)
    # Table 10(a): two widths of the same record differ only by their quantiles.
    check("Table 10(a)", "Gaussian first-order width from the normal half-width", 0.304,
          0.204 * math.sqrt(2 * math.log(20)) / 1.6448536269514722, 2)
    pass_ms, rtt_ms = 41.6, 9.78
    for name, own, single, double, two_devices, incremental in [
            ("native", 7.5, 1.42, 2.18, 1.18, True), ("GPR-GNN", 12.1, 1.53, 2.29, 1.29, True),
            ("Co-GNN", 16.0, 1.62, 2.38, 1.38, True), ("AMP", 14.6, 1.59, 2.35, 1.35, True),
            ("GTrans", 91.0, 3.42, 3.19, 2.19, False), ("Matcha", 58.0, 2.63, 2.39, 1.39, False),
            ("retrained", 41.6, 2.24, 2.00, 1.00, False), ("LoRA-16", 43.0, 2.27, 2.03, 1.03, False)]:
        raw = own + (pass_ms if incremental else 0.0)
        check("Table 17(a)", f"RTT latency ratio, {name}", single, (pass_ms + own + rtt_ms) / pass_ms, 2)
        check("Table 17(a)", f"two rollouts, {name}", double, (pass_ms + raw) / pass_ms, 2)
        check("Table 17(a)", f"two devices, {name}", two_devices, max(pass_ms, raw) / pass_ms, 2)
    check("Table 17(a)", "corrector latency ratio", 1.25, (pass_ms + 10.4) / pass_ms, 2)
    tail_steps = sum(32 - l - 1 for l in range(16, 32))
    check("Table 8", "incumbent passes for the counterfactual tails", 3.75, tail_steps / 32, 2)
    check("Table 8", "forward passes in total", 4.97, 1.18 + 3.75 + 0.04, 2)
    check("Table 8", "backward passes in total", 3.83, 3.75 + 0.05 + 0.03, 2)
    episodes = [0, 6144, 6144, 3072, 2048, 32768, 20480, 51200, 26624, 2, 2048, 5120, 12000, 12000, 12000, 6144, 30720]
    hours = [.3, 6.9, 2.8, 1.4, .5, 3.1, 2.1, 8.8, 4.6, 0, .3, .3, .4, .4, .4, .6, 5.8]
    check("Table 17(b)", "episode evaluations", 228514, sum(episodes), 0)
    check("Table 17(b)", "labelled episode evaluations", 210370, sum(episodes) - 12000 - 6144, 0)
    check("Table 17(b)", "device-hours", 38.7, sum(hours), 1)
    levels = {"clean": (2.6, 1.3, 1.5, 50), "degree": (8.9, 5.3, 4.6, 60), "cache": (17.2, 10.8, 8.6, 63),
              "noise": (12.6, 7.7, 6.8, 61), "dropout": (11.8, 7.4, 6.4, 63)}
    for name, (out, served, _, share) in list(levels.items()) + [("mixture", (10.6, 6.5, 5.6, 61)), ("stress", (37.6, 23.9, 15.8, 64))]:
        check("Table 11(a)", f"share of the frontier, {name} (%)", share, 100 * served / out, 0)
    for column, name, value in [(0, "frontier", 10.6), (1, "RTT", 6.5), (2, "corrector", 5.6)]:
        check("Table 11(a)", f"{name}: mixture as the mean of its five components", value,
              float(np.mean([row[column] for row in levels.values()])), 1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="directory for checks.json and checks.csv")
    args = parser.parse_args(argv)
    ROWS.clear()
    details = {"cancellation": cancellation(), "chain": chain()}
    analysis_examples()
    tables()
    failed = [row for row in ROWS if not row["match"]]
    for row in ROWS[:12] + failed:
        print(f"{'ok  ' if row['match'] else 'FAIL'} {row['where']:<30} {row['quantity']:<58} "
              f"paper {row['printed']:<8g} here {row['computed']:.6g}")
    print(f"{len(ROWS) - len(failed)} of {len(ROWS)} printed numbers reproduced")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "checks.json").write_text(json.dumps({"checks": ROWS, "details": details}, indent=1) + "\n")
        with (args.out / "checks.csv").open("w") as stream:
            stream.write("where,quantity,printed,computed,decimals,match\n")
            for row in ROWS:
                stream.write(f"\"{row['where']}\",\"{row['quantity']}\",{row['printed']:g},{row['computed']:.10g},"
                             f"{row['decimals']},{row['match']}\n")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
