"""The committed results must agree with their own records, and the README with the results."""
from __future__ import annotations

import csv
import functools
import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "results/arxiv_cs2019"
CONFIGS = ROOT / "experiments/arxiv_cs2019"


def table(name):
    with open(STUDY / "tables" / f"{name}.csv", newline="") as stream:
        return list(csv.DictReader(stream))


@functools.lru_cache(maxsize=None)
def records(name):
    with gzip.open(STUDY / "calls" / f"{name}.csv.gz", "rt", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(scope="module")
def mixture():
    return records("audit_mixture")


def test_the_study_ran_with_the_registered_configuration():
    recorded = json.loads((STUDY / "config.json").read_text())["config"]
    for key, value in json.loads((CONFIGS / "native_config.json").read_text()).items():
        assert recorded[key] == value, key


def test_replications_change_only_the_amount_of_auditing():
    registered, replicate = (json.loads((CONFIGS / f"{n}.json").read_text()) for n in ("native_config", "replicate_config"))
    assert registered.keys() == replicate.keys()
    assert {k for k in registered if registered[k] != replicate[k]} == {
        "members", "swaps", "swap_calls", "audit_N_mixture", "audit_N_component",
        "checker_planted_violations", "checker_hp_certificates"}


def test_every_table_row_follows_from_the_call_records(mixture):
    calls = {r["index"] for r in mixture}
    registered = json.loads((CONFIGS / "native_config.json").read_text())
    assert calls == {str(i) for i in range(registered["audit_N_mixture"])}
    for row in table("table12_complete_mixture"):
        gains = np.array([float(r["gain"]) for r in mixture if r["policy"] == row["policy"]])
        assert len(gains) == int(row["n"])
        assert 1e3 * gains.mean() == pytest.approx(float(row["gain_milli"]), abs=1e-6)


def test_released_calls_keep_both_budgets(mixture):
    config = json.loads((STUDY / "config.json").read_text())["config"]
    calls = mixture + records("audit_components") + records("audit_call_size")
    for r in calls:
        if r["policy"].startswith(("rtt_registered", "guard_")):
            assert float(r["exact_S_plus"]) <= config["H_plus"] and float(r["max_row_dinf"]) <= config["H_row"]
            if r["cert_damage"]:
                assert float(r["exact_S_plus"]) <= float(r["cert_damage"]) + 1e-9
        elif r["policy"] in ("rtt_plus_corrector", "corr_2hop"):               # single precision in the last digit
            assert float(r["exact_S_plus"]) <= config["H_plus"] + 1e-6
            assert float(r["max_row_dinf"]) <= config["H_row"] + 1e-5


@pytest.mark.parametrize("folder", ["arxiv_cs2019", "arxiv_cs2019_seed2"])
def test_readable_tables_are_current(folder):
    specification = importlib.util.spec_from_file_location("summarise_results", ROOT / "scripts/summarise_results.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    folder = ROOT / "results" / folder
    assert module.tables(folder) == (folder / "TABLES.md").read_text()


# name in the README: (records, policy)
README_ROWS = {
    "RTT": ("audit_mixture", "rtt_registered"),
    "RTT + corrector": ("audit_mixture", "rtt_plus_corrector"),
    "One-pass corrector": ("audit_mixture", "corr_2hop"),
    "Trust region": ("audit_mixture", "tr_matched"),
    "Fine-tuned (PCT), guarded (400 other calls)": ("audit_call_size", "guard_ft_pct"),
    "Fine-tuned (PCT), no guard": ("audit_mixture", "ft_pct"),
    "Fine-tuned, no guard": ("audit_mixture", "ft_same_labels"),
}


def measured_section() -> str:
    text = (ROOT / "README.md").read_text()
    return text[text.index("## Measured with this repository"):text.index("## How RTT works, in pictures")]


def test_every_row_of_the_readme_table_follows_from_the_records():
    found = {}
    for line in measured_section().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] in README_ROWS:
            found[cells[0]] = cells[1:]
    assert found.keys() == README_ROWS.keys()
    for name, cells in found.items():
        table_name, policy = README_ROWS[name]
        rows = [r for r in records(table_name) if r["policy"] == policy and r["nq"] == "512"]
        gain = 1e3 * np.array([float(r["gain"]) for r in rows])
        half = 1.96 * gain.std(ddof=1) / len(gain) ** 0.5
        assert cells[0] == f"{gain.mean():.1f} [{gain.mean() - half:.1f}, {gain.mean() + half:.1f}]", name
        assert int(cells[1]) == sum(r["regress"] == "1" for r in rows), name
        assert cells[2] == f"{max(float(r['exact_S_plus']) for r in rows):.3f}", name


def test_the_second_training_run_is_quoted_correctly():
    folder = ROOT / "results/arxiv_cs2019_seed2"
    recorded = json.loads((folder / "config.json").read_text())["config"]
    assert recorded["seed"] == 2
    for key, value in json.loads((CONFIGS / "replicate_config.json").read_text()).items():
        assert recorded[key] == value, key
    with gzip.open(folder / "calls/audit_mixture.csv.gz", "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rtt, corrector = ([r for r in rows if r["policy"] == p] for p in ("rtt_registered", "corr_2hop"))
    unchanged = sum(r["mode"] == "NO_STEP" for r in rtt)
    worse = [sum(r["regress"] == "1" for r in policy) for policy in (rtt, corrector)]
    gain = [1e3 * np.mean([float(r["gain"]) for r in policy]) for policy in (rtt, corrector)]
    text = measured_section()
    assert (f"RTT leaves {unchanged} of {len(rtt)} calls unchanged, gains {gain[0]:.1f} and makes {worse[0]} calls worse. "
            f"The corrector gains {gain[1]:.1f} and makes {worse[1]} worse.") in text


def test_statements_of_the_readme_follow_from_the_records(mixture):
    text = measured_section()
    released = [r for r in mixture + records("audit_components") if r["policy"] == "rtt_registered"]
    assert {r["mode"] for r in released} == {"R1"} and f"all {len(released):,} calls" in text
    small = [r for r in records("audit_call_size") if r["nq"] == "64"]
    rtt, corrector = ([r for r in small if r["policy"] == p] for p in ("rtt_registered", "corrector_registered"))
    changed, worse = sum(r["mode"] == "R1" for r in rtt), sum(r["regress"] == "1" for r in rtt)
    assert worse == 1 and f"changes {changed} of {len(rtt)} and makes one worse" in text
    assert f"The corrector makes {np.mean([r['regress'] == '1' for r in corrector]):.0%} of them worse" in text
    for policy, phrase in (("rtt_registered", "RTT takes {:.1f} times"), ("guard_ft_pct", "the guard {:.1f} times")):
        ratio = [float(r["latency_ratio"]) for r in records("audit_call_size") if r["policy"] == policy and r["nq"] == "512"]
        assert phrase.format(np.median(ratio)) in text
    development = records("development")
    means = [1e3 * np.mean([float(r["gain"]) for r in development if r["policy"] == p]) for p in ("rtt_Hrow1", "corr_Hrow1")]
    assert "RTT gained {:.0f} and the corrector {:.0f}".format(*means) in text
    planted = json.loads((STUDY / "summary.json").read_text())["checker"]
    planted = next(c["result"] for c in planted if c["test"] == "checker_planted")
    assert planted["damage_rejected"] + planted["row_rejected"] == planted["damage_planted"] + planted["row_planted"] == 20_000
