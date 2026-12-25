# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The task lists of a suite that runs on one machine."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_native_local", ROOT / "scripts/run_native_local.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_core_keeps_the_method_and_the_tasks_named_beside_it(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    manifest = tmp_path / "000_MANIFEST"
    manifest.mkdir()
    tasks = {"phase2": ["heads_native", "correctors_native", "crossfit", "ft_kl", "ft_pct"],
             "development": ["budget__0000_0032"], "audit": ["mixture__00000_00064"]}
    for stage in runner.STAGES:
        rows = [f"{i:04d}\t{name}\t{stage}" for i, name in enumerate(tasks.get(stage, []))]
        (manifest / f"tasks_{stage}.tsv").write_text("\n".join(["ordinal\ttask\tstage", *rows]) + "\n")
    runner.keep_core(tmp_path, also=["ft_pct"], without=["crossfit"])
    kept = {stage: [(t["ordinal"], t["task"]) for t in runner.read_tasks(tmp_path, stage)] for stage in tasks}
    assert kept["phase2"] == [("0000", "heads_native"), ("0001", "correctors_native"), ("0004", "ft_pct")]
    assert kept["development"] == [] and kept["audit"] == [("0000", "mixture__00000_00064")]
