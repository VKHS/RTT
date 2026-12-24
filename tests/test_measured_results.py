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


@pytest.fixture(scope="module")
def architectures():
    specification = importlib.util.spec_from_file_location("architectures", ROOT / "experiments/arxiv_architectures/run.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    folder = ROOT / "results/arxiv_architectures"
    calls, runs = module.load(folder)
    assert (folder / "TABLES.md").read_text() == module.tables(calls, runs)
    assert json.loads((folder / "study.json").read_text()) == json.loads(module.STUDY.read_text())
    return module, calls, runs


def values(calls, key, **wanted):
    return np.array([c[key] for c in calls if all(c[k] == v for k, v in wanted.items())])


def test_architecture_study_is_complete_and_inside_its_budgets(architectures):
    module, calls, runs = architectures
    settings = json.loads(module.STUDY.read_text())
    assert {(r["model"], r["seed"]) for r in runs} == {(m, s) for m in module.NAMES for s in (1, 2, 3)}
    audited = settings["protocol"]["audit_calls"]
    for run in runs:
        assert run["status"] == "COMPLETE" and run["calls"] == audited
        assert set(values(calls, "index", model=run["model"], seed=run["seed"], policy="rtt")) == set(range(audited))
    for policy in ("rtt", "corrector"):
        assert values(calls, "call_damage_bound", policy=policy).max() <= settings["adaptation"]["H_plus"]
        assert values(calls, "row_damage_max", policy=policy).max() <= settings["adaptation"]["H_row"]


def test_front_page_quotes_the_architecture_study_correctly(architectures):
    module, calls, _ = architectures
    text = measured_section()
    for model, name in module.NAMES.items():
        means = [1e3 * values(calls, "gain", policy="rtt", model=model, seed=seed).mean() for seed in (1, 2, 3)]
        accuracy = [100 * values(calls, key, policy="rtt", model=model).mean() for key in ("accuracy_frozen", "accuracy_served")]
        assert "| {} | {:.1f}% → {:.1f}% | {:.1f} ({:.1f} to {:.1f}) | {} | {:.3f} | {:.2f} |".format(
            name, *accuracy, np.mean(means), min(means), max(means), int(values(calls, "worse", policy="rtt", model=model).sum()),
            values(calls, "call_damage_bound", policy="rtt", model=model).max(),
            values(calls, "call_damage_bound", policy="posterior", model=model).max()) in text, name
    rise = []
    for run in [{"policy": "rtt", "model": model, "seed": seed} for model in module.NAMES for seed in (1, 2, 3)]:
        assert values(calls, "gain", **run).mean() > 0
        rise.append(100 * (values(calls, "accuracy_served", **run).mean() - values(calls, "accuracy_frozen", **run).mean()))
    assert min(rise) > 0 and f"by {min(rise):.1f} to {max(rise):.1f} points, and makes 1 of 7,200 calls worse" in (ROOT / "README.md").read_text()
    worse = {policy: int(values(calls, "worse", policy=policy).sum()) for policy in ("rtt", "posterior")}
    kept = values(calls, "gain", policy="rtt").mean() / values(calls, "gain", policy="corrector").mean()
    assert "a one-pass corrector gains {:.1f} on the six networks above and RTT {:.1f} ".format(
        *(1e3 * values(calls, "gain", policy=policy).mean() for policy in ("corrector", "rtt"))) in (ROOT / "README.md").read_text()
    assert worse["rtt"] == 1 and f"and 1 of {len(values(calls, 'gain', policy='rtt')):,} calls gets worse" in text
    assert f"makes {worse['posterior']} calls worse" in text and f"RTT keeps {kept:.0%} of what" in text
    assert f"up to {values(calls, 'call_damage_bound', policy='posterior').max():.1f} nats per call" in text
    time, added = {}, {}
    for model in module.NAMES:
        passes, seconds = (values(calls, key, policy="rtt", model=model) for key in ("frozen_passes", "frozen_seconds"))
        time[model], added[model] = float(np.median(passes)), float(np.median(seconds * (passes - 1)))
    assert all(abs(seconds - 0.12) < 0.011 for seconds in added.values()) and "adds about 0.12 seconds to a call" in text
    shallow, deep = [[v for m, v in time.items() if (m in ("graphsage", "gcn")) is flag] for flag in (True, False)]
    assert "RTT takes {:.1f} to {:.1f} times as long".format(min(deep), max(deep)) in text
    assert "and {:.1f} to {:.1f} times for the two shallow ones".format(min(shallow), max(shallow)) in text


# --------------------------------------------------------------------------
# Good updates and broken ones
@pytest.fixture(scope="module")
def updates():
    specification = importlib.util.spec_from_file_location("guard_updates", ROOT / "experiments/guard_updates/run.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    folder = ROOT / "results/guard_updates"
    calls, classes, study = module.read(folder)
    assert study == json.loads(module.STUDY.read_text())
    assert (folder / "TABLES.md").read_text() == module.tables(calls, classes, study)
    return module, calls, study


def test_every_guarded_update_stays_inside_its_budgets(updates):
    module, calls, study = updates
    assert {(r["dataset"], r["seed"]) for r in calls} == {(d, s) for d in module.DATASETS for s in study["seeds"]}
    for call, row in study["budgets"]:
        rows = [r for r in calls if r["policy"] == f"guard_{call:g}"]
        assert {(r["dataset"], r["update"]) for r in rows} == {(d, u) for d in module.DATASETS for u in module.UPDATES}
        assert max(r["worst_labels_call"] for r in rows) <= call and max(r["worst_labels_item"] for r in rows) <= row


def test_front_page_quotes_the_study_of_updates_correctly(updates):
    module, calls, study = updates
    summary = module.Summary(calls)
    main, double = (f"guard_{study['budgets'][study['main'] + k][0]:g}" for k in (0, 1))
    change = {(d, u, p): 100 * summary.change(d, u, p).mean() for d in module.DATASETS for u in module.UPDATES
              for p in ("update", "average", main, double)}
    pairs = [(d, u) for d in module.DATASETS for u in module.UPDATES]
    good = [k for k in pairs if change[(*k, "update")] > 0]
    broken = [k for k in pairs if k not in good]

    def kept(policy):
        return sum(change[(*k, policy)] for k in good) / sum(change[(*k, "update")] for k in good)

    text = (ROOT / "README.md").read_text()
    text = text[text.index("### Good updates and broken ones"):text.index("### An update that breaks while it runs")]
    lost = [-change[(*k, "update")] for k in broken]
    assert (f"broken updates that cost up to {max(lost):.0f} points of accuracy cost at most {max(-change[(*k, main)] for k in broken):.1f} behind the guard"
            in (ROOT / "README.md").read_text())
    assert f"the {len(broken)} updates in the lower row cost {min(lost):.0f} to {max(lost):.0f} points of accuracy" in text
    assert f"none costs more than {max(-change[(*k, main)] for k in broken):.1f}" in text
    assert f"The guard keeps {kept(main):.0%} of the accuracy that the {len(good)} updates in the upper row gain, and {kept(double):.0%} with twice" in text
    assert f"Averaging the two models under the same guarantee keeps {kept('average'):.0%}" in text
    assert all(change[d, "lost", main] > max(0, change[d, "lost", "update"]) for d in module.DATASETS)
    forest = [100 * summary.change("fashion_mnist", "stronger", f"guard_{call:g}").mean() for call, _ in study["budgets"]]
    assert next(call for (call, _), value in zip(study["budgets"], forest) if value > 0.9 * change["fashion_mnist", "stronger", "update"]) == 4 * study["budgets"][study["main"]][0]


# name in the README: (records, policy)
README_ROWS = {
    "RTT": ("audit_mixture", "rtt_registered"),
    "One-pass corrector": ("audit_mixture", "corr_2hop"),
    "Trust region": ("audit_mixture", "tr_matched"),
    "Fine-tuned (PCT), guarded (400 other calls)": ("audit_call_size", "guard_ft_pct"),
    "Fine-tuned (PCT), no guard": ("audit_mixture", "ft_pct"),
}


def measured_section() -> str:
    text = (ROOT / "README.md").read_text()
    return text[text.index("## Measured with this repository"):text.index("## How RTT works, in pictures")].replace("&nbsp;", " ")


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
    planted = json.loads((STUDY / "summary.json").read_text())["checker"]
    planted = next(c["result"] for c in planted if c["test"] == "checker_planted")
    assert planted["damage_rejected"] + planted["row_rejected"] == planted["damage_planted"] + planted["row_planted"] == 20_000
