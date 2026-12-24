#!/usr/bin/env python3
"""One recipe, six frozen architectures: train, calibrate, select and audit each with several seeds.

    python experiments/arxiv_architectures/run.py --out outputs/architectures --workers 2

The runs are chained. Repeating the command resumes the study and skips what is finished.
Follow it with   tail -f outputs/architectures/logs/*.out outputs/architectures/logs/*.err
At the end the call records and tables are in OUT/results, and packed into
OUT/outputs/minimal.zip (results and settings) and OUT/outputs/full.zip (everything).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
STUDY = Path(__file__).with_name("study.json")
NAMES = {"graphsage": "GraphSAGE, 2 layers", "gcn": "GCN, 3 layers", "appnp": "APPNP, 16 steps", "gcnii": "GCNII, 16 layers",
         "grand": "GRAND, 16 steps", "tanh_diffusion": "Tanh diffusion, 32 steps"}
POLICIES = ("rtt", "corrector", "posterior")
TEXT = {"model", "policy", "mode", "selected", "status"}           # every other column of the two files is a number


def configuration(study: dict, model: str, seed: int) -> dict:
    return {"name": f"arxiv_architectures_{model}", "dataset": study["dataset"], "model": study["models"][model],
            "training": study["training"], "adaptation": study["adaptation"], "protocol": {**study["protocol"], "seed": seed}}


def run(args, study: dict, model: str, seed: int) -> str:
    name = f"{model}_seed{seed}"
    folder = args.out / "runs" / name
    if (folder / "summary.json").exists():
        return f"{name}: already finished"
    path = args.out / "configs" / f"{name}.json"
    path.write_text(json.dumps(configuration(study, model, seed), indent=2) + "\n")
    environment = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "PYTHONPATH": str(ROOT / "src"), "PYTHONUNBUFFERED": "1",
                   "PYTHONWARNINGS": "ignore"}
    command = [sys.executable, "-m", "rtt.cli", "run", "--config", str(path), "--data-root", str(args.data_root), "--run-dir", str(folder),
               "--device", args.device, "--threads", str(args.threads), *(["--download"] if args.download else [])]
    started = time.time()
    with open(args.out / "logs" / f"{name}.out", "a") as out, open(args.out / "logs" / f"{name}.err", "a") as err:
        code = subprocess.run(command, stdout=out, stderr=err, env=environment, cwd=ROOT).returncode
    return f"{name}: " + (f"finished in {(time.time() - started) / 60:.1f} min" if code == 0 else f"FAILED, see logs/{name}.err")


def read_runs(out: Path) -> tuple[list[dict], list[dict]]:
    """One line per call and policy, and one line per run."""
    calls, runs = [], []
    for summary_path in sorted((out / "runs").glob("*/summary.json")):
        folder = summary_path.parent
        model, seed = folder.name.rsplit("_seed", 1)
        summary, calibration = json.loads(summary_path.read_text()), json.loads((folder / "calibration.json").read_text())
        sizes = json.loads((folder / "protocol.json").read_text())["sizes"]
        member = next(iter(calibration["members"].values()))
        runs.append({"model": model, "seed": int(seed), "selected": summary["selection"]["selected"] or "none",
                     "radius": float(list(member["radii"].values())[-1]), "calls": summary["n"], "status": summary["status"],
                     **{f"items_{key}": sizes[key] for key in ("inc_train", "fit", "calibration", "selection", "audit")}})
        for file in sorted((folder / "records").glob("*.jsonl")):
            for index, line in enumerate(file.read_text().splitlines()):
                record = json.loads(line)
                frozen = record["incumbent_latency_seconds"]
                for policy, part in zip(POLICIES, (record, record["corrector"], record["posterior"])):
                    calls.append({"model": model, "seed": int(seed), "index": index, "policy": policy, "gain": part["gain"],
                                  "worse": int(-part["gain"] > 0.002), "call_damage_bound": part["call_damage_bound"],
                                  "row_damage_max": part["row_damage_max"], "accuracy_frozen": record["reference_metrics"]["accuracy"],
                                  "accuracy_served": part["metrics"]["accuracy"], "mode": part.get("mode", ""),
                                  "frozen_passes": part["latency_seconds"] / frozen if "latency_seconds" in part else ""})
    return calls, runs


def load(folder: Path) -> tuple[list[dict], list[dict]]:
    """The two tables that ``collect`` wrote."""
    def rows(stream):
        return [{key: value if key in TEXT or value == "" else float(value) for key, value in row.items()} for row in csv.DictReader(stream)]

    with gzip.open(folder / "calls.csv.gz", "rt", newline="") as calls, open(folder / "runs.csv", newline="") as runs:
        return rows(calls), rows(runs)


def interval(values) -> str:
    values = 1e3 * np.asarray(values)
    half = 1.96 * values.std(ddof=1) / len(values) ** 0.5
    return f"{values.mean():.1f} [{values.mean() - half:.1f}, {values.mean() + half:.1f}]"


def tables(calls: list[dict], runs: list[dict]) -> str:
    def rows(**wanted):
        return [c for c in calls if all(c[key] == value for key, value in wanted.items())]

    def column(name, part):
        return np.array([float(c[name]) for c in part])

    seeds = len({r["seed"] for r in runs})
    text = ["# Tables", "", "Written by [`run.py`](../../experiments/arxiv_architectures/run.py) from the call records in this folder. "
            "Gains are in 10⁻³ nats per call. A call gets worse when its loss rises by more than 0.002 nats.", "",
            f"## All calls, {seeds} training runs together", "",
            "| Frozen network | Accuracy, frozen → RTT | RTT | One-pass corrector | Same posterior, no budget | Calls that get worse: RTT, corrector, no budget | "
            "Largest loss under the worst labels, nats: RTT, no budget | Time of RTT, in frozen runs |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for model in (m for m in NAMES if rows(model=m)):
        rtt, corrector, free = (rows(model=model, policy=p) for p in POLICIES)
        text.append("| {} | {:.1f}% → {:.1f}% | {} | {} | {} | {} | {:.3f}, {:.2f} | {:.2f} |".format(
            NAMES[model], 100 * column("accuracy_frozen", rtt).mean(), 100 * column("accuracy_served", rtt).mean(),
            *(interval(column("gain", part)) for part in (rtt, corrector, free)),
            ", ".join(f"{int(column('worse', part).sum())} of {len(part)}" for part in (rtt, corrector, free)),
            column("call_damage_bound", rtt).max(), column("call_damage_bound", free).max(), np.median(column("frozen_passes", rtt))))
    text += ["", "## Run by run", "", "| Frozen network | Seed | Member | Radius | RTT | Worse | Corrector | Worse | Unchanged calls |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for run_ in sorted(runs, key=lambda r: (list(NAMES).index(r["model"]), r["seed"])):
        rtt, corrector = (rows(model=run_["model"], seed=run_["seed"], policy=p) for p in POLICIES[:2])
        text.append(f"| {NAMES[run_['model']]} | {run_['seed']:.0f} | {run_['selected']} | {run_['radius']:.2f} | {interval(column('gain', rtt))} | "
                    f"{int(column('worse', rtt).sum())} | {interval(column('gain', corrector))} | {int(column('worse', corrector).sum())} | "
                    f"{sum(c['mode'] in ('NO_STEP', 'F') for c in rtt)} |")
    return "\n".join(text) + "\n"


def collect(out: Path, destination: Path, commit: str) -> None:
    calls, runs = read_runs(out)
    destination.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(calls[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: format(v, ".9g") if isinstance(v, float) else v for k, v in row.items()} for row in calls)
    with open(destination / "calls.csv.gz", "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        stream.write(text.getvalue().encode())
    with open(destination / "runs.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    (destination / "TABLES.md").write_text(tables(*load(destination)))
    (destination / "study.json").write_bytes(STUDY.read_bytes())
    import torch
    (destination / "environment.json").write_text(json.dumps({
        "commit": commit, "machine": platform.machine(), "numpy": np.__version__, "platform": platform.platform(),
        "python": platform.python_version(), "torch": torch.__version__}, indent=1, sort_keys=True) + "\n")


def pack(out: Path) -> None:
    folder = out / "outputs"
    folder.mkdir(exist_ok=True)
    small = [p for top in ("results", "configs") for p in (out / top).rglob("*")] + list((out / "runs").glob("*/*.json"))
    for name, files in (("minimal.zip", small), ("full.zip", [p for p in out.rglob("*") if folder not in p.parents])):
        with zipfile.ZipFile(folder / name, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(p for p in files if p.is_file()):
                archive.write(path, path.relative_to(out))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/arxiv_architectures")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data/arxiv_cs2019")
    parser.add_argument("--download", action="store_true", help="fetch the two release files (260 MB) if they are missing")
    parser.add_argument("--study", type=Path, default=STUDY)
    parser.add_argument("--models", nargs="+", default=list(NAMES), choices=list(NAMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--workers", type=int, default=2, help="runs at the same time")
    parser.add_argument("--threads", type=int, default=1, help="threads of each run")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--results", type=Path, help="where to write the records and tables; default OUT/results")
    args = parser.parse_args(argv)
    args.out, args.data_root = args.out.resolve(), args.data_root.resolve()
    study = json.loads(args.study.read_text())
    for name in ("runs", "configs", "logs"):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    jobs = [(model, seed) for seed in args.seeds for model in args.models]
    failed = False
    with ThreadPoolExecutor(args.workers) as pool:
        for line in pool.map(lambda job: run(args, study, *job), jobs):
            print(f"[{time.strftime('%H:%M:%S')}] {line}", flush=True)
            failed |= "FAILED" in line
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip() or "unknown"
    results = args.results or args.out / "results"
    collect(args.out, results, commit)
    pack(args.out)
    print((results / "TABLES.md").read_text())
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
