#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run a native RTT suite on one machine, without a scheduler.

    python scripts/run_native_local.py --suite outputs/cs2019 \
        --config experiments/arxiv_cs2019/native_config.json \
        --dataset_name arxiv-cs2019 --dataset_root data/arxiv_cs2019 --workers 2

All stages run one after another. The tasks of a stage run in parallel worker
processes, and the gate of a stage must pass before the next stage starts. Running
the same command again resumes the suite: completed tasks are kept.

``--core`` keeps the method, its correctors and the output rules, and leaves out the
fine-tuned models, the swaps and the sweeps. It is the choice for further training seeds.

Follow a run with   tail -f SUITE/logs/*.out SUITE/logs/*.err
Results are packed into SUITE/outputs/minimal.zip (configuration, tables, figures,
summaries) and SUITE/outputs/full.zip (also every per-call record, artifact and log).
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "run_rtt_iclr2027_arrhenius.py"
STAGES = ("incumbent", "proposal", "phase2", "placement", "calibration", "selection",
          "development", "audit", "breadth", "node_transfer", "diagnostics", "reduce")
# tasks that need an artifact of another task of the same stage
WAITS_FOR = {"heads_mean_native": "heads_native", "heads_probe_native": "heads_native"}


def say(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def read_tasks(suite: Path, stage: str) -> list[dict]:
    lines = (suite / "000_MANIFEST" / f"tasks_{stage}.tsv").read_text().splitlines()
    header = lines[0].split("\t")
    return [dict(zip(header, line.split("\t"))) for line in lines[1:] if line]


def result_dir(suite: Path, stage: str, task: dict) -> Path:
    folder = next(p for p in STAGE_FOLDERS if p.endswith(stage.upper()))
    return suite / folder / "runs" / f"{task['ordinal']}_{task['task']}" / "RESULT"


STAGE_FOLDERS = ("010_INCUMBENT", "020_PROPOSAL", "030_PHASE2", "040_PLACEMENT", "050_CALIBRATION", "060_SELECTION",
                 "070_DEVELOPMENT", "080_AUDIT", "085_BREADTH", "090_NODE_TRANSFER", "095_DIAGNOSTICS", "900_REDUCE")


def is_complete(suite: Path, stage: str, task: dict) -> bool:
    path = result_dir(suite, stage, task) / "summary.json"
    return path.is_file() and json.loads(path.read_text()).get("status") == "COMPLETE"


def common_arguments(args) -> list[str]:
    out = ["--suite", str(args.suite), "--threads", str(args.threads), "--dataset_kind", args.dataset_kind,
           "--dataset_name", args.dataset_name, "--dataset_root", str(args.dataset_root)]
    if args.dataset_options:
        out += ["--dataset_options", args.dataset_options]
    if args.graph_npz:
        out += ["--rtt_graph_npz", str(args.graph_npz)]
    return out + (["--cpu"] if args.device == "cpu" else ["--require_cuda"] if args.device == "cuda" else [])


def call(args, name: str, extra: list[str]) -> int:
    logs = args.suite / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    environment = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "MKL_NUM_THREADS": str(args.threads),
                   "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore"}
    with open(logs / f"{name}.out", "a") as out, open(logs / f"{name}.err", "a") as err:
        return subprocess.run([sys.executable, str(RUNNER), *common_arguments(args), *extra],
                              stdout=out, stderr=err, env=environment, cwd=ROOT).returncode


def run_stage(args, stage: str) -> None:
    tasks = read_tasks(args.suite, stage)
    todo = [t for t in tasks if not is_complete(args.suite, stage, t)]
    say(f"{stage}: {len(tasks)} tasks, {len(tasks) - len(todo)} already complete")
    started, done = time.time(), {t["task"] for t in tasks if t not in todo}
    failed: list[str] = []

    def work(task: dict) -> tuple[dict, int, float]:
        t0 = time.time()
        code = call(args, f"{stage}__{task['task']}",
                    ["--stage", stage, "--task", task["task"], "--ordinal", task["ordinal"]])
        return task, code, time.time() - t0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        running: set[Future] = set()
        while todo or running:
            ready = [t for t in todo if WAITS_FOR.get(t["task"], t["task"]) in done | {t["task"]}]
            for task in ready[: max(0, args.workers - len(running))]:
                todo.remove(task)
                running.add(pool.submit(work, task))
            if not running:
                raise SystemExit(f"{stage}: {[t['task'] for t in todo]} wait for a task that did not complete")
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                task, code, seconds = future.result()
                if code == 0 and is_complete(args.suite, stage, task):
                    done.add(task["task"])
                    say(f"  {stage}/{task['task']} in {seconds:.0f} s ({len(done)}/{len(tasks)})")
                else:
                    failed.append(task["task"])
                    say(f"  {stage}/{task['task']} FAILED with exit code {code}; "
                        f"see logs/{stage}__{task['task']}.err")
    if stage != "reduce" and call(args, f"{stage}__gate", ["--stage_gate", stage]) != 0:
        raise SystemExit(f"The {stage} gate did not pass; see {args.suite}/logs/{stage}__gate.out")
    if failed:
        say(f"  optional tasks that failed: {failed}")
    say(f"{stage} finished in {(time.time() - started) / 60:.1f} min")


def keep_core(suite: Path, also: list[str], without: list[str]) -> None:
    """Reduce the task lists of a new suite to the method, its matched comparisons and the tasks named in ``also``."""
    sys.path.insert(0, str(ROOT))
    from rtt_pipeline import choose_core
    for stage in STAGES:
        path = suite / "000_MANIFEST" / f"tasks_{stage}.tsv"
        lines = path.read_text().splitlines()
        tasks = [line for line, task in zip(lines[1:], read_tasks(suite, stage))
                 if (choose_core(stage, task) or task["task"] in also) and task["task"] not in without]
        path.write_text("\n".join([lines[0], *tasks]) + "\n")


def pack(suite: Path) -> None:
    """Two archives: what one reads first, and everything."""
    outputs = suite / "outputs"
    outputs.mkdir(exist_ok=True)
    minimal = [p for p in (suite / "000_MANIFEST").rglob("*") if p.is_file()]
    minimal += [p for p in (suite / "900_REDUCE").rglob("*") if p.is_file()]
    minimal += [p for p in suite.glob("*/runs/*/RESULT/*.json") if p.is_file()]
    minimal += [p for p in suite.glob("*/GATE/*") if p.is_file()] + list((suite / "ARTIFACTS").glob("*.json"))
    everything = [p for p in suite.rglob("*") if p.is_file() and outputs not in p.parents]
    for name, files in (("minimal.zip", minimal), ("full.zip", everything)):
        with zipfile.ZipFile(outputs / name, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(set(files)):
                archive.write(path, path.relative_to(suite))
        say(f"outputs/{name}: {len(set(files))} files, {(outputs / name).stat().st_size / 1e6:.1f} MB")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=Path, required=True, help="new or existing suite directory")
    parser.add_argument("--config", type=Path, help="JSON overrides, frozen when the suite is created")
    parser.add_argument("--scale", default="full", choices=["full", "pilot", "preflight"])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dataset_kind", default="cached", choices=["cached", "synthetic"])
    parser.add_argument("--dataset_name", default="arxiv-cs2019")
    parser.add_argument("--dataset_root", type=Path, default=ROOT / "data" / "arxiv_cs2019")
    parser.add_argument("--dataset_options", help="JSON options of the dataset builder")
    parser.add_argument("--graph_npz", type=Path, help="cached ogbn-arxiv graph")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("--threads", type=int, default=1, help="threads of each worker")
    parser.add_argument("--stages", nargs="*", default=list(STAGES), choices=STAGES)
    parser.add_argument("--core", action="store_true", help="only the method and its matched comparisons")
    parser.add_argument("--also", nargs="*", default=[], help="further tasks to keep with --core, such as ft_pct")
    parser.add_argument("--without", nargs="*", default=[], help="tasks to leave out with --core, such as crossfit")
    parser.add_argument("--breadth", type=int, default=0, help="1 adds the external proposals")
    parser.add_argument("--swap_heads", type=int, default=0, help="1 adds the mean-pooled and probe-slope heads")
    parser.add_argument("--dev_groups", nargs="*", default=["budget", "rowbudget"],
                        choices=["budget", "callsize", "rowbudget", "robust"])
    parser.add_argument("--audit_shard", type=int, default=64)
    parser.add_argument("--audit_component_shard", type=int, default=64)
    parser.add_argument("--dev_shard", type=int, default=32)
    args = parser.parse_args(argv)
    args.suite, args.dataset_root = args.suite.resolve(), args.dataset_root.resolve()
    if not (args.suite / "000_MANIFEST" / "rtt_config.json").is_file():
        extra = ["--init_suite", "--scale", args.scale, "--seed", str(args.seed), "--breadth", str(args.breadth),
                 "--swap_heads", str(args.swap_heads), "--audit_shard", str(args.audit_shard),
                 "--audit_component_shard", str(args.audit_component_shard), "--dev_shard", str(args.dev_shard),
                 "--dev_groups", *args.dev_groups]
        if args.config:
            extra += ["--config", str(args.config.resolve())]
        if call(args, "init", extra) != 0:
            raise SystemExit(f"Initialisation failed; see {args.suite}/logs/init.err")
        if args.core:
            keep_core(args.suite, args.also, args.without)
        say(f"created {args.suite}")
    for stage in args.stages:
        run_stage(args, stage)
    if "reduce" in args.stages:
        pack(args.suite)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
