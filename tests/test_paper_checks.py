# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The numbers printed in the paper follow from its own text and from this code."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def test_printed_numbers_are_reproduced_and_the_committed_record_is_current(tmp_path):
    subprocess.run([sys.executable, str(ROOT / "experiments/paper_checks/run.py"), "--out", str(tmp_path)],
                   check=True, capture_output=True)
    fresh = json.loads((tmp_path / "checks.json").read_text())["checks"]
    stored = json.loads((ROOT / "results/paper_checks/checks.json").read_text())["checks"]
    assert fresh and all(row["match"] for row in fresh)
    assert [(r["where"], r["quantity"], r["printed"], r["match"]) for r in fresh] == \
           [(r["where"], r["quantity"], r["printed"], r["match"]) for r in stored]
