#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Turn a finished native suite into a compact folder of results that can be committed.

    python scripts/export_results.py --suite <suite> --out results/<name> --commit <hash>

What it writes:

* ``calls/*.csv.gz``  one line per call and policy, every scalar the evaluator recorded;
* ``tables/*.csv``    the tables of the report stage;
* ``training/*.txt``  the training log of every fitted part, without machine paths;
* ``TABLES.md``       readable tables, computed from the call records;
* ``radii.json``, ``placement.json``, ``config.json``, ``environment.json``, ``summary.json``.

Checkpoints, caches and machine paths stay outside. The export is a pure function of the
suite: running it twice gives the same bytes.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from pathlib import Path
import re
import shutil

import summarise_results

DROP = {"certificate_status", "timing_convention", "status", "stage"}
ORDER = ["pool", "component", "index", "call_id", "nq", "policy", "kind", "gain", "down", "regress", "acc_r", "acc_s",
         "acc_change_pp", "neg_flip_frac", "pos_flip_frac", "exact_S_plus", "max_row_dinf", "mode", "cert_damage",
         "cert_row_max", "cert_descent_max", "n_steps", "l0", "latency_ratio"]
LOCAL_PATH = re.compile(r"(?:/[\w.\-]+){2,}")


def load(path: Path):
    return json.loads(path.read_text())


def cell(value):
    if isinstance(value, bool) or value is None:
        return "" if value is None else int(value)
    if isinstance(value, float):
        return format(value, ".9g")
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(",", ":")) if value else ""
    return value


def write_gz(path: Path, rows: list[dict]) -> None:
    keys = {key for row in rows for key in row} - DROP
    head = [key for key in ORDER if key in keys] + sorted(keys - set(ORDER))
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(head)
    writer.writerows([cell(row.get(key)) for key in head] for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        stream.write(text.getvalue().encode())


def copy_csv(source: Path, target: Path) -> None:
    target.write_bytes(source.read_bytes().replace(b"\r\n", b"\n"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


def records(suite: Path, stage: str) -> list[dict]:
    rows = []
    for file in sorted(suite.glob(f"{stage}/runs/*/RESULT/records.jsonl.gz")):
        with gzip.open(file, "rt") as stream:
            task = file.parents[1].name.split("_", 1)[1]
            rows += [{**json.loads(line), "task": task} for line in stream if line.strip()]
    return sorted(rows, key=lambda r: (r.get("task", "").split("__")[0], str(r.get("pool")), str(r.get("generator_component")),
                                       int(r.get("index", 0)), str(r.get("policy"))))


def without_paths(value):
    if isinstance(value, dict):
        return {k: without_paths(v) for k, v in value.items()
                if not (isinstance(v, str) and LOCAL_PATH.search(v)) and k not in {"dataset_root", "suite", "host"}}
    if isinstance(value, list):
        return [without_paths(v) for v in value if not (isinstance(v, str) and LOCAL_PATH.search(v))]
    return value


def export(suite: Path, out: Path, commit: str, call_size_commit: str | None = None) -> None:
    report = load(suite / "900_REDUCE/summary.json")
    if report["audit_completeness"]["status"] != "COMPLETE":
        raise SystemExit("the audit is incomplete; finish the suite first")
    if out.exists():
        kept = {name: (out / name).read_bytes() for name in ("README.md",) if (out / name).exists()}
        shutil.rmtree(out)
    else:
        kept = {}
    out.mkdir(parents=True)
    for name, content in kept.items():
        (out / name).write_bytes(content)

    audit = records(suite, "080_AUDIT")
    calls, groups = ([r for r in audit if (r.get("kind") == "group") is flag] for flag in (False, True))
    write_gz(out / "calls/audit_mixture.csv.gz", [r for r in calls if r["task"].startswith("mixture")])
    write_gz(out / "calls/audit_components.csv.gz", [r for r in calls if not r["task"].startswith("mixture")])
    write_gz(out / "calls/audit_row_groups.csv.gz", groups)
    for extra, name in (("097_CALL_SIZE", "audit_call_size"), ("098_RADIUS", "audit_radius")):
        if (suite / extra / "records.jsonl.gz").exists():
            with gzip.open(suite / extra / "records.jsonl.gz", "rt") as stream:
                write_gz(out / f"calls/{name}.csv.gz", [json.loads(line) for line in stream if line.strip()])
    write_gz(out / "calls/selection.csv.gz", records(suite, "060_SELECTION"))
    write_gz(out / "calls/development.csv.gz", records(suite, "070_DEVELOPMENT"))

    (out / "tables").mkdir()
    for table in sorted((suite / "900_REDUCE/tables").glob("*.csv")):
        if len(table.read_text().strip().splitlines()) > 1:
            copy_csv(table, out / "tables" / table.name)

    for table in (suite / "097_CALL_SIZE/call_size.csv", suite / "098_RADIUS/radius.csv"):
        if table.exists():
            copy_csv(table, out / "tables" / table.name)

    (out / "training").mkdir()
    for log in sorted(suite.glob("logs/*.out")):
        stage = log.name.split("__")[0]
        if stage in {"incumbent", "proposal", "phase2", "calibration"} and "gate" not in log.name:
            lines = [line for line in log.read_text().splitlines() if not LOCAL_PATH.search(line)]
            (out / "training" / f"{log.stem}.txt").write_text("\n".join(lines) + "\n")
    for table in sorted(suite.glob("0[1-5]0_*/runs/*/RESULT/*.csv")):
        task = table.parents[1].name.split("_", 1)[1]
        copy_csv(table, out / "training" / f"{table.parents[3].name[4:].lower()}__{task}__{table.name}")

    write_json(out / "radii.json", {f.stem.split("__", 1)[1]: without_paths(load(f))
                                    for f in sorted(suite.glob("ARTIFACTS/radii_native__*.json"))
                                    if not f.name.endswith("manifest.json")})
    write_json(out / "placement.json", without_paths(load(suite / "ARTIFACTS/registry_native.json")))
    write_json(out / "config.json", without_paths(load(suite / "000_MANIFEST/rtt_config.json")))
    system = without_paths(load(next(iter(sorted(suite.glob("080_AUDIT/runs/*/RESULT/system.json"))))))
    later = {"call_size_commit": call_size_commit} if call_size_commit else {}
    write_json(out / "environment.json", {"commit": commit, **later, **{k: system.get(k) for k in
               ("python", "torch", "numpy", "platform", "machine", "device")}})
    report["checker"] = load(suite / "900_REDUCE/tables/table18_checker.json")
    if isinstance(report.get("per_node"), dict):
        report["per_node"].pop("inspected_node_ids", None)
    write_json(out / "summary.json", without_paths(report))

    summarise_results.main([out])

    for file in out.rglob("*"):
        if file.is_file() and file.name != "README.md":
            text = (gzip.decompress(file.read_bytes()) if file.suffix == ".gz" else file.read_bytes()).decode()
            if re.search(r"/(?:home|root|Users|nobackup|cephyr|mimer)/", text):
                raise SystemExit(f"{file} still names a local path")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--commit", required=True, help="commit of the code that ran the suite")
    parser.add_argument("--call_size_commit", help="commit of the code that ran scripts/audit_call_size.py, if another")
    args = parser.parse_args(argv)
    export(args.suite, args.out, args.commit, args.call_size_commit)
    for file in sorted(args.out.rglob("*")):
        if file.is_file():
            print(f"{file.stat().st_size:>10,}  {file}")


if __name__ == "__main__":
    main()
