#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Audit the registered policy of a finished native suite on calls of several sizes.

    python scripts/audit_call_size.py --suite <suite> --sizes 64 128 256 512 --calls 400 --workers 2 \
        --dataset_name arxiv-cs2019 --dataset_root <data> --dataset_options '{"k": 7, "min_class": 80}'

Small calls are noisy: the same update that helps a call of 512 rows can hurt a call of 64.
Every policy is taken from the suite as it is, calibrated at its registered call size, and
evaluated on fresh calls from the final-audit papers:

* RTT and the one-pass corrector at the registered budget, and the corrector at smaller ones;
* RTT and the corrector at one tolerance (H+ = zeta), where a regression is impossible;
* the ungated update and two fine-tuned copies of the incumbent, each alone and inside
  ``rtt.guard`` with the registered budgets (one more model run).

Writes SUITE/097_CALL_SIZE/records.jsonl.gz and call_size.csv.

``--radius 1 0.5 0.25`` asks another question instead: RTT with these fractions of its calibrated
radius, beside the corrector, on other fresh calls. The budgets and the checker stay as they are,
and only the caution of the gate changes. Writes SUITE/098_RADIUS.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import dataclasses
import multiprocessing
from pathlib import Path
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", message=".*[Ss]parse.*")


def evaluate(arguments: list[str], device: str, fractions: list[float], size: int, first: int, last: int) -> list[dict]:
    import torch
    from rtt.core import api as rtt
    torch.set_num_threads(1)
    args = rtt.build_parser().parse_args(arguments)
    suite = rtt.Suite(args.suite)
    cfg, _ = suite.config()
    loaded = rtt.load_system(suite, args, cfg, torch.device(device), "native", need_models=("correctors", "ft"))
    registered, _ = rtt.registered_policy(suite, cfg)
    corrector = {"corrector": cfg.primary_corrector, "H_row": cfg.H_row}
    policies = [rtt.PolicyDef("rtt_registered", "rtt", registered),
                rtt.PolicyDef("rtt_H1z", "rtt", dataclasses.replace(registered, name="rtt_H1z", H_plus=cfg.zeta)),
                rtt.PolicyDef("raw", "raw", rtt.PolicySpec(name="raw", kind="raw", certify=False))]
    tuned = [name for name in ("ft_same_labels", "ft_pct") if name in loaded.models.get("ft", {})]
    policies += [rtt.PolicyDef(name, "ft", None, {"variant": name}) for name in tuned]
    policies += [rtt.PolicyDef(f"guard_{name}", "guard", None,
                               {"update": name, "H_plus": registered.H_plus, "H_row": cfg.H_row}) for name in ["raw", *tuned]]
    budgets = {"H1z": cfg.zeta, "H5z": 5 * cfg.zeta, "H10z": 10 * cfg.zeta, "registered": registered.H_plus}
    policies += [rtt.PolicyDef(f"corrector_{name}", "corrector", None, {**corrector, "H_plus": budget})
                 for name, budget in budgets.items()]
    if fractions:
        bolder = [dataclasses.replace(registered, name=f"rtt_radius_{f:g}", radii={d: f * r for d, r in registered.radii.items()})
                  for f in fractions]
        policies = [rtt.PolicyDef(spec.name, "rtt", spec) for spec in bolder] + policies[-1:]
    evaluator = rtt.Evaluator(loaded.system, loaded.checker, loaded.env, cfg, loaded.models)
    records = []
    for index in range(first, last):
        spec = loaded.env.generator.make(f"audit_{'radius' if fractions else 'size'}:nq{size}", "final19", "mixture", index, size)
        records += evaluator.evaluate_call(spec, policies)
    return records


def summarise(records: list[dict]) -> list[dict]:
    from rtt.core import api as rtt
    rows = []
    for size, policy in sorted({(r["nq"], r["policy"]) for r in records}):
        mine = [r for r in records if (r["nq"], r["policy"]) == (size, policy)]
        gain = 1e3 * np.array([r["gain"] for r in mine])
        regressions = sum(bool(r["regress"]) for r in mine)
        half = 1.96 * gain.std(ddof=1) / len(gain) ** 0.5
        rows.append({"call_size": size, "policy": policy, "calls": len(mine), "gain_milli": gain.mean(),
                     "ci_lo_milli": gain.mean() - half, "ci_hi_milli": gain.mean() + half, "worst_milli": gain.min(),
                     "regressions": regressions, "regression_rate": regressions / len(mine),
                     "rate_upper_95": rtt.clopper_pearson_upper(regressions, len(mine), 0.05),
                     "unchanged_calls": sum(r["mode"] in ("NO_STEP", "F") for r in mine)})
    return rows


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--calls", type=int, default=400, help="fresh calls of every size")
    parser.add_argument("--radius", type=float, nargs="+", default=[], help="fractions of the calibrated radius")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    args, dataset = parser.parse_known_args(argv)
    shared = ["--suite", str(args.suite.resolve()), *(["--cpu"] if args.device == "cpu" else []), *dataset]
    shards = [(size, first, min(first + 50, args.calls)) for size in args.sizes for first in range(0, args.calls, 50)]
    records = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for shard, part in zip(shards, pool.map(evaluate, [shared] * len(shards), [args.device] * len(shards), [args.radius] * len(shards), *zip(*shards))):
            records += part
            print(f"calls of {shard[0]} rows: {shard[2]}/{args.calls}", flush=True)
    from rtt.core import api as rtt
    out = args.suite / ("098_RADIUS" if args.radius else "097_CALL_SIZE")
    out.mkdir(exist_ok=True)
    rtt.write_records(out / "records.jsonl.gz", records)
    rows = summarise(records)
    with open(out / ("radius.csv" if args.radius else "call_size.csv"), "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'size':>5} {'policy':<22}{'gain [95% CI]':>24}{'regressions':>16}{'unchanged':>11}")
    for r in rows:
        print(f"{r['call_size']:>5} {r['policy']:<22}{r['gain_milli']:>9.1f} [{r['ci_lo_milli']:.1f}, {r['ci_hi_milli']:.1f}]"
              f"{r['regressions']:>9} ({r['regression_rate']:.1%}){r['unchanged_calls']:>10}")


if __name__ == "__main__":
    main()
