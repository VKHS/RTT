#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Write the readable tables of an exported study.

    python scripts/summarise_results.py results/arxiv_cs2019      # writes TABLES.md there
    python scripts/summarise_results.py results/arxiv_math2019    # the same for every run in seed1, seed2, ... and over all runs

Every number is computed from the call records in the folder. ``export_results.py`` calls this
at the end of an export.
"""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# policy: (group, name)
POLICIES = {
    "rtt_registered": ("Inside the network", "RTT"),
    "rtt_plus_corrector": ("Inside the network", "RTT, then the corrector on the unused budget"),
    "swap_no_row": ("Inside the network", "RTT without a row budget"),
    "swap_sym_005": ("Inside the network", "RTT with symmetric prices, budget 0.05"),
    "swap_sym_030": ("Inside the network", "RTT with symmetric prices, budget 0.30"),
    "posterior_slope_gate": ("Inside the network", "RTT with the slope of a cross-fitted posterior"),
    "tr_matched": ("Inside the network", "Trust region over the same candidates"),
    "tr_e2e": ("Inside the network", "Trust region trained end to end"),
    "corr_2hop": ("One-pass correctors", "One-pass corrector, 2 hops"),
    "corr_2hop_rows": ("One-pass correctors", "One-pass corrector, 2 hops and the proposal"),
    "corr_4hop_rows": ("One-pass correctors", "One-pass corrector, 4 hops and the proposal"),
    "corr_8hop_rows": ("One-pass correctors", "One-pass corrector, 8 hops and the proposal"),
    "corr_per_row": ("One-pass correctors", "One-pass corrector, own row only"),
    "projection_allocated": ("Floors on the output, two model runs", "Floor projection of the ungated update, allocated"),
    "projection_uniform": ("Floors on the output, two model runs", "Floor projection of the ungated update, uniform"),
    "mixing_allocated": ("Floors on the output, two model runs", "Mixing with the ungated update, allocated"),
    "mixing_uniform": ("Floors on the output, two model runs", "Mixing with the ungated update, uniform"),
    "guard_ft_pct": ("Floors on the output, two model runs", "`rtt.guard` around fine-tuned (PCT)"),
    "guard_ft_same_labels": ("Floors on the output, two model runs", "`rtt.guard` around fine-tuned"),
    "guard_raw": ("Floors on the output, two model runs", "`rtt.guard` around the ungated update"),
    "ft_pct": ("No guarantee", "Fine-tuned, positive-congruent (PCT)"),
    "ft_kl": ("No guarantee", "Fine-tuned, KL to the frozen model"),
    "ft_regaware": ("No guarantee", "Fine-tuned, regression-aware"),
    "ft_corruptions": ("No guarantee", "Fine-tuned on the corruptions"),
    "ft_same_labels": ("No guarantee", "Fine-tuned on the same labels"),
    "ft_dinf": ("No guarantee", "Fine-tuned, worst-case penalty"),
    "switch_ltt": ("No guarantee", "Switch between the models at a tested threshold"),
    "raw": ("No guarantee", "Ungated update"),
    "oracle_frontier": ("Diagnostic", "Output frontier of a cross-fitted posterior"),
}
POPULATIONS = {"clean": "Clean", "degree": "Shifted degrees", "cache": "Stale cache", "noise": "Noisy features",
               "dropout": "Missing edges", "stress": "Severe stress"}


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def numbers(rows: list[dict], key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows if r.get(key) not in (None, "")])


def one_decimal(value: float) -> str:
    return f"{round(value, 1) + 0.0:.1f}"                  # never "-0.0"


def gain(rows: list[dict]) -> str:
    values = 1e3 * numbers(rows, "gain")
    half = 1.96 * values.std(ddof=1) / len(values) ** 0.5
    return "{} [{}, {}]".format(*map(one_decimal, (values.mean(), values.mean() - half, values.mean() + half)))


def worse(rows: list[dict]) -> int:
    return sum(r["regress"] == "1" for r in rows)


def of(rows: list[dict], policy: str) -> list[dict]:
    return [r for r in rows if r["policy"] == policy]


def table(head: list[str], rows: list[list], align: str) -> str:
    rule = {"l": "---", "r": "---:"}
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [head, [rule[a] for a in align], *rows])


def main_audit(calls: list[dict]) -> str:
    from rtt.core.statistics import clopper_pearson_upper
    body, previous = [], None
    known = {r["policy"] for r in calls}
    for policy, (group, name) in POLICIES.items():
        if policy not in known:
            continue
        if group != previous:
            body.append([f"**{group}**", *[""] * 7])
            previous = group
        rows = of(calls, policy)
        cost, time = numbers(rows, "exact_S_plus"), numbers(rows, "latency_ratio")
        time = time[np.isfinite(time)]
        events = worse(rows)
        body.append([name, gain(rows), one_decimal(1e3 * numbers(rows, "gain").min()), f"{events} of {len(rows)}",
                     f"{clopper_pearson_upper(events, len(rows), 0.05):.2%}", f"{numbers(rows, 'acc_change_pp').mean():+.2f}",
                     f"{np.median(cost):.3f}, {cost.max():.3f}", f"{np.median(time):.2f}" if len(time) else ""])
    return table(["Policy", "Gain [95% CI]", "Worst call", "Calls that get worse", "Rate at most", "Accuracy, points",
                  "Loss under the worst labels: median, largest", "Time"], body, "lrrrrrrr")


def by_population(calls: list[dict]) -> str:
    policies = [p for p in ("rtt_registered", "corr_2hop", "tr_matched", "oracle_frontier") if of(calls, p)]
    body = []
    for key, name in POPULATIONS.items():
        rows = [r for r in calls if r["generator_component"] == key]
        if rows:
            body.append([name, *[f"{gain(of(rows, p))}, {worse(of(rows, p))} worse" for p in policies]])
    return table(["Population", *[POLICIES[p][1] for p in policies]], body, "l" + "r" * len(policies))


def by_size(calls: list[dict]) -> str:
    names = {"corrector_registered": "One-pass corrector, 2 hops", "corrector_H10z": "The same with budget 0.02",
             "corrector_H5z": "The same with budget 0.01", "corrector_H1z": "The same with budget 0.002",
             "rtt_H1z": "RTT with budget 0.002"}
    order = ["rtt_registered", "rtt_H1z", "corrector_registered", "corrector_H10z", "corrector_H5z", "corrector_H1z",
             "guard_ft_pct", "guard_ft_same_labels", "guard_raw", "ft_pct", "ft_same_labels", "raw"]
    sizes = sorted({int(r["nq"]) for r in calls})
    body = []
    for policy in order:
        cells = []
        for size in sizes:
            rows = [r for r in of(calls, policy) if int(r["nq"]) == size]
            cells.append(f"{gain(rows)}, {worse(rows) / len(rows):.1%}")
        body.append([names.get(policy) or POLICIES[policy][1], *cells])
    unchanged = [sum(r["mode"] in ("NO_STEP", "F") for r in of(calls, "rtt_registered") if int(r["nq"]) == s) for s in sizes]
    body.append(["Calls that RTT leaves unchanged", *unchanged])
    return table(["Policy", *[f"{size} rows" for size in sizes]], body, "l" + "r" * len(sizes))


def by_radius(calls: list[dict]) -> str:
    """RTT with fractions of its calibrated radius beside the corrector, for every call size."""
    fractions = sorted({float(r["policy"].rsplit("_", 1)[1]) for r in calls if r["policy"].startswith("rtt_radius_")}, reverse=True)
    names = {f"rtt_radius_{f:g}": "RTT, calibrated radius" if f == 1 else f"RTT, {f:g} of the radius" for f in fractions}
    names["corrector_registered"] = "One-pass corrector, 2 hops"
    sizes, body = sorted({int(r["nq"]) for r in calls}, reverse=True), []
    for policy, name in names.items():
        parts = [[r for r in of(calls, policy) if int(r["nq"]) == size] for size in sizes]
        body.append([name, *(cell for rows in parts for cell in (gain(rows), f"{worse(rows)} of {len(rows)}",
                                                                 f"{np.median(numbers(rows, 'exact_S_plus')):.3f}"))])
    return table(["Policy", *(f"{size} rows: {what}" for size in sizes for what in ("gain", "calls that get worse", "budget spent"))], body,
                 "l" + "r" * 3 * len(sizes))


def release(rows: list[dict]) -> str:
    body = [[r["statement"], f"{float(r['events']):.0f} of {float(r['n']):.0f}" if r["events"] else "",
             f"{float(r['u_delta']):.2%}" if r["u_delta"] else f"{float(r['lb_milli']):.1f}",
             "yes" if r["pass"] == "True" else "**no**"] for r in rows]
    return table(["Statement", "Events", "Bound", "Holds"], body, "lrrl")


def tables(folder: Path) -> str:
    mixture, components = read(folder / "calls/audit_mixture.csv.gz"), read(folder / "calls/audit_components.csv.gz")
    sizes = read(folder / "calls/audit_call_size.csv.gz")
    config = json.loads((folder / "config.json").read_text())["config"]
    rows, calls = max(int(r["nq"]) for r in mixture), len({r["call_id"] for r in mixture})
    up = "../" if folder.name.startswith("seed") else ""              # one of several runs, in a folder below the notes
    parts = [
        "# Tables", f"Written by [`scripts/summarise_results.py`]({up}../../scripts/summarise_results.py) from the records in this "
        f"folder; the [notes]({up}README.md) say how to read them. Gains are in 10⁻³ nats per call. A call gets worse when its loss rises by more than "
        f"{config['zeta']:g} nats. Time is relative to one run of the frozen network, on one CPU core.",
        "## Main audit", f"{calls} calls of {rows} rows, drawn from the mixture of populations. Budgets: "
        f"{config['H_plus']:g} nats per call and {config['H_row']:g} nat per row.", main_audit(mixture)]
    if components:
        n = len({r["call_id"] for r in components if r["generator_component"] == "clean"})
        parts += ["## Populations", f"{n} calls of {rows} rows for each.", by_population(components)]
    if sizes:
        n = len({r["call_id"] for r in sizes}) // len({r["nq"] for r in sizes})
        parts += ["## Calls of other sizes", f"A second audit with {n} fresh calls of every size: gain and share of calls "
                  "that get worse. No policy was recalibrated for the smaller calls.", by_size(sizes)]
    if radius := read(folder / "calls/audit_radius.csv.gz"):
        parts += ["## A bolder gate", "RTT with fractions of its calibrated radius, on other fresh calls. Budgets and checker are the same. The budget spent "
                  "is the median loss increase that the worst labels could cause.", by_radius(radius)]
    statements = read(folder / "tables/table9_statements.csv")
    if statements:
        parts += ["## Release rule", "Upper bounds at 95% for the rates, a lower bound for the mean gain. A rate passes "
                  "below 2%, the gain above 3.", release(statements)]
    return "\n\n".join(parts) + "\n"


def difference(rows: list[dict], first: str, second: str) -> str:
    """Gain of one policy minus that of another on the same calls."""
    other = {r["call_id"]: float(r["gain"]) for r in of(rows, second)}
    return gain([{"gain": float(r["gain"]) - other[r["call_id"]]} for r in of(rows, first)])


def tables_over_runs(folder: Path) -> str:
    """The main audit of several training runs, kept in the sub-folders seed1, seed2, ..."""
    runs = sorted(folder.glob("seed*"))
    calls = [read(run / "calls/audit_mixture.csv.gz") for run in runs]
    config = json.loads((runs[0] / "config.json").read_text())["config"]
    body, previous = [], None
    for policy, (group, name) in POLICIES.items():
        mine = [of(rows, policy) for rows in calls]
        if not any(mine):
            continue
        if group != previous:
            body.append([f"**{group}**", *[""] * (len(runs) + 2)])
            previous = group
        every = [r for rows in mine for r in rows]
        body.append([name, *[gain(rows) if rows else "" for rows in mine], f"{worse(every)} of {len(every)}",
                     f"{numbers(every, 'exact_S_plus').max():.3f}"])
    head = ["Policy", *[f"Run {i}" for i in range(1, len(runs) + 1)], "Calls that get worse", "Largest loss under the worst labels"]
    parts = ["# Tables over all training runs", "Written by [`scripts/summarise_results.py`](../../scripts/summarise_results.py) from "
             "the records of the runs, whose own tables are in " + ", ".join(f"[{r.name}]({r.name}/TABLES.md)" for r in runs) + ".",
             f"Mean gain in 10⁻³ nats per call with its 95% interval. Budgets: {config['H_plus']:g} nats per call and {config['H_row']:g} nat "
             f"per row. A call gets worse when its loss rises by more than {config['zeta']:g} nats.",
             table(head, body, "l" + "r" * (len(runs) + 2)),
             "## RTT against the matched corrector", "RTT minus the one-pass corrector on the same calls: "
             + ", ".join(f"{difference(rows, 'rtt_registered', 'corr_2hop')} in run {i}" for i, rows in enumerate(calls, 1)) + "."]
    return "\n\n".join(parts) + "\n"


def main(argv=None) -> None:
    for folder in map(Path, argv or sys.argv[1:]):
        runs = sorted(folder.glob("seed*"))
        for run in runs:
            (run / "TABLES.md").write_text(tables(run))
        (folder / "TABLES.md").write_text(tables_over_runs(folder) if runs else tables(folder))
        print(f"{folder}/TABLES.md")


if __name__ == "__main__":
    main()
