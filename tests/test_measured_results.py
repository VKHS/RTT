# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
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
MATHEMATICS = ROOT / "results/arxiv_math2019"
RUNS = sorted(MATHEMATICS.glob("seed*"))


def table(name):
    with open(STUDY / "tables" / f"{name}.csv", newline="") as stream:
        return list(csv.DictReader(stream))


@functools.lru_cache(maxsize=None)
def records(name, folder=STUDY):
    with gzip.open(folder / "calls" / f"{name}.csv.gz", "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def numbers(rows, policy, key):
    return np.array([float(r[key]) for r in rows if r["policy"] == policy])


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


@pytest.mark.parametrize("folder", [STUDY, *RUNS], ids=lambda f: "/".join(f.parts[-2:]))
def test_released_calls_keep_both_budgets(folder):
    config = json.loads((folder / "config.json").read_text())["config"]
    names = [f.name.removesuffix(".csv.gz") for f in (folder / "calls").glob("audit_*.csv.gz") if "row_groups" not in f.name]
    assert {"audit_mixture", "audit_components"} <= set(names)
    for r in (r for name in names for r in records(name, folder)):
        if r["policy"].startswith(("rtt_registered", "guard_")):
            assert float(r["exact_S_plus"]) <= config["H_plus"] and float(r["max_row_dinf"]) <= config["H_row"]
            if r["cert_damage"]:
                assert float(r["exact_S_plus"]) <= float(r["cert_damage"]) + 1e-9
        elif r["policy"] in ("rtt_plus_corrector", "corr_2hop"):               # single precision in the last digit
            assert float(r["exact_S_plus"]) <= config["H_plus"] + 1e-6
            assert float(r["max_row_dinf"]) <= config["H_row"] + 1e-5


def test_readable_tables_are_current():
    specification = importlib.util.spec_from_file_location("summarise_results", ROOT / "scripts/summarise_results.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    for folder in (STUDY, ROOT / "results/arxiv_cs2019_seed2", *RUNS):
        assert module.tables(folder) == (folder / "TABLES.md").read_text(), folder
    assert module.tables_over_runs(MATHEMATICS) == (MATHEMATICS / "TABLES.md").read_text()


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


# --------------------------------------------------------------------------
# A language model that learns something new
@pytest.fixture(scope="module")
def language():
    specification = importlib.util.spec_from_file_location("language_model", ROOT / "experiments/language_model/run.py")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    folder = ROOT / "results/language_model"
    records_, study = module.read(folder)
    assert study == json.loads(module.STUDY.read_text())
    assert (folder / "TABLES.md").read_text() == module.tables(records_, study)
    return module, records_, study


def test_every_token_of_the_language_study_keeps_its_floor(language):
    module, blocks, study = language
    cells = {(r["update"], r["text"], int(r["seed"]), int(r["block"])) for r in blocks}
    assert len(cells) == len(blocks) == len(module.UPDATES) * len(module.TEXTS) * len(study["seeds"]) * study["blocks"]
    assert max(r["worst_token_guard"] for r in blocks) <= study["main"]
    for h in study["budgets"]:
        assert max(r[f"guard_{h:g}"] - r["today"] for r in blocks) <= h + 1e-6


def test_front_page_quotes_the_language_study_correctly(language):
    module, blocks, study = language
    summary, notes = module.Summary(blocks), (ROOT / "results/language_model/README.md").read_text()
    text = (ROOT / "README.md").read_text()
    text = text[text.index("### A language model that learns something new"):text.index("### An update that breaks while it runs")]
    learned = [u for u in module.UPDATES if u != "rounded"]
    others = [(u, t) for u in learned for t in module.TEXTS if t != u]

    def share(policy):
        return 100 * np.mean([summary.kept(u, policy).mean() for u in learned])

    def rises(pairs, policy):
        return [100 * (np.exp(summary.change(u, t, policy).mean()) - 1) for u, t in pairs]

    titles = [np.exp(summary.loss("titles", "titles", p).mean()) for p in ("today", "guard_0.1", "new")]
    assert "the perplexity falls from {:,.0f} to {:,.0f} behind the guard, and to {:,.0f} without it".format(*titles) in text
    assert f"the guard keeps {share('guard_0.1'):.0f}% of the gain in log-loss" in text and f"with the same floor keeps {share('average_0.1'):.0f}%" in text
    new, guarded = rises(others, "new"), rises(others, "guard_0.1")
    assert f"rises by {max(guarded):.1f}% at most behind the guard, and by {min(new):.0f}% to {max(new):.0f}% without it" in text
    broken = [("rounded", t) for t in module.TEXTS]
    new, guarded = rises(broken, "new"), rises(broken, "guard_0.1")
    assert f"the perplexity rises by {min(new):.0f}% to {max(new):.0f}%. Behind the guard it rises by {max(guarded):.1f}% at most" in text
    for update in learned:
        assert f"{100 * summary.kept(update, 'guard_0.1').mean():.0f}%" in notes and f"{100 * summary.kept(update, 'average_0.1').mean():.0f}%" in notes
        assert (summary.kept(update, "guard_0.1") > summary.kept(update, "average_0.1")).all()
    assert (np.array([summary.change(u, t, "new") for u, t in others]) > 0).all()


def measured_section() -> str:
    text = (ROOT / "README.md").read_text()
    return text[text.index("## Measured with this repository"):text.index("## How RTT works, in pictures")].replace("&nbsp;", " ")


# --------------------------------------------------------------------------
# The whole method on arXiv-Math-2019
def test_every_run_used_its_registered_configuration():
    configs = ROOT / "experiments/arxiv_math2019"
    assert len(RUNS) > 1
    for seed, folder in enumerate(RUNS, 1):
        recorded = json.loads((folder / "config.json").read_text())["config"]
        assert folder.name == f"seed{seed}" and recorded["seed"] == seed
        registered = json.loads((configs / ("native_config.json" if seed == 1 else "replicate_config.json")).read_text())
        for key, value in registered.items():
            assert recorded[key] == value, (seed, key)
        assert {r["index"] for r in records("audit_mixture", folder)} == {str(i) for i in range(registered["audit_N_mixture"])}


def test_front_page_table_of_the_whole_method():
    runs = [records("audit_mixture", folder) for folder in RUNS]
    text = measured_section()
    for name, policy in (("RTT", "rtt_registered"), ("One-pass corrector", "corr_2hop"), ("Fine-tuned (PCT), guarded", "guard_ft_pct"),
                         ("Fine-tuned (PCT), no guard", "ft_pct")):
        means = [1e3 * numbers(rows, policy, "gain").mean() for rows in runs]
        worse = sum(int(numbers(rows, policy, "regress").sum()) for rows in runs)
        largest = max(numbers(rows, policy, "exact_S_plus").max() for rows in runs)
        assert f"| {name} | {np.mean(means):.1f} ({min(means):.1f} to {max(means):.1f}) | {worse} | {largest:.3f} |" in text, name
    calls, audits = sum(len(numbers(rows, "rtt_registered", "gain")) for rows in runs), {2: "two", 3: "three"}[len(RUNS)]
    assert f"| {calls} calls of 512 papers, {audits} training runs |" in text and f"trained and audited {audits} times" in text


def test_statements_about_the_whole_method_follow_from_the_records():
    front, notes = measured_section(), (MATHEMATICS / "README.md").read_text()
    released = [r for folder in RUNS for name in ("audit_mixture", "audit_components") for r in records(name, folder) if r["policy"] == "rtt_registered"]
    changed = [r for r in released if r["mode"] == "R1"]
    assert {r["mode"] for r in released} == {"R1", "NO_STEP"} and not any(r["regress"] == "1" for r in released)
    assert all(float(r["exact_S_plus"]) <= float(r["cert_damage"]) for r in changed)
    assert f"RTT changed {len(changed):,} of {len(released):,} calls, and the checker released all of them at the first check" in front
    assert f"{len(released):,} of {len(released):,} calls. RTT leaves {len(released) - len(changed)} of them unchanged, all in the third run" in notes
    runs = [records("audit_mixture", folder) for folder in RUNS]
    mean = {p: np.mean([numbers(rows, p, "gain").mean() for rows in runs]) for p in ("rtt_registered", "corr_2hop", "guard_ft_pct")}
    assert f"RTT keeps {mean['rtt_registered'] / mean['corr_2hop']:.0%} of the corrector's gain" in front
    assert f"the guard around a fine-tuned model gains {1e3 * mean['guard_ft_pct']:.1f}." in front
    for policy, phrase in (("rtt_registered", "RTT takes {:.1f} times as long"), ("guard_ft_pct", "the guard {:.1f} times")):
        assert phrase.format(np.median(np.concatenate([numbers(rows, policy, "latency_ratio") for rows in runs]))) in front

    report = json.loads((RUNS[0] / "summary.json").read_text())
    statements = report["release"]["statements"]
    assert report["release"]["decision"] == "RELEASED" and len(statements) == 10 and all(s["pass"] for s in statements)
    bounds = {s["statement"].split(" ")[0]: s["u_delta"] for s in statements if s.get("u_delta") is not None}
    assert f"at most {bounds['mixture']:.2%} regressing calls" in front and f"and {bounds['component:']:.2%} in each of six populations" in front
    planted = next(c["result"] for c in report["checker"] if c["test"] == "checker_planted")
    assert planted["damage_rejected"] + planted["row_rejected"] == planted["damage_planted"] + planted["row_planted"] == 20_000


def test_small_calls_are_quoted_correctly():
    front, notes = measured_section(), (MATHEMATICS / "README.md").read_text()
    sizes = records("audit_call_size", RUNS[0])

    def rows(size, policy):
        return [r for r in sizes if r["nq"] == str(size) and r["policy"] == policy]

    unchanged = sum(r["mode"] == "NO_STEP" for r in rows(64, "rtt_registered"))
    assert f"In calls of 64 papers RTT leaves {unchanged} of 400 unchanged, and none gets worse" in front
    assert not any(r["regress"] == "1" for r in sizes if r["policy"] == "rtt_registered")
    gain = {size: 1e3 * np.mean([float(r["gain"]) for r in rows(size, "rtt_registered")]) for size in (64, 128, 256)}
    assert f"leaves {unchanged} unchanged and gains {gain[64]:.1f}, with 128 papers {gain[128]:.1f}, with 256 papers {gain[256]:.1f}" in notes
    assert [sum(r["regress"] == "1" for r in rows(size, "corrector_registered")) for size in (64, 128, 256, 512)] == [7, 1, 0, 0]
    assert "makes 7 calls of 64 papers and one of 128 worse" in notes
    corrector = [1e3 * np.mean([float(r["gain"]) for r in rows(size, "corrector_registered")]) for size in (64, 128, 256, 512)]
    assert f"The corrector gains {min(corrector):.0f} to {max(corrector):.0f} at every size" in notes

    small = [r for r in records("audit_call_size") if r["nq"] == "64"]                    # the first study, computer science
    rtt, corrector = ([r["regress"] == "1" for r in small if r["policy"] == p] for p in ("rtt_registered", "corrector_registered"))
    third = [r for r in records("audit_radius", RUNS[2]) if r["nq"] == "64"]
    protected, exposed = ([r["regress"] == "1" for r in third if r["policy"] == p] for p in ("rtt_radius_1", "corrector_registered"))
    assert sum(rtt) == 1 and len(rtt) == 400 and sum(protected) == 0 and len(exposed) == 200
    assert f"in the third run the corrector makes {sum(exposed)} of 200 such calls worse, on computer-science papers {np.mean(corrector):.0%}" in front
    assert "With RTT it is none and one of 400" in front


def listed(values) -> str:
    texts = [f"{v:.1f}" for v in values]
    return ", ".join(texts[:-1]) + " and " + texts[-1]


def test_the_bolder_gate_is_quoted_correctly():
    front, notes = measured_section(), (MATHEMATICS / "README.md").read_text()
    runs = [records("audit_radius", folder) for folder in RUNS]

    def calls(rows, policy, size):
        return {r["call_id"]: r for r in rows if r["policy"] == policy and r["nq"] == str(size)}

    def gains(policy, size):
        return [1e3 * np.mean([float(r["gain"]) for r in calls(rows, policy, size).values()]) for rows in runs]

    policies = ("rtt_radius_1", "rtt_radius_0.5", "rtt_radius_0.25", "corrector_registered")
    assert all(len(calls(rows, policy, size)) == 200 for rows in runs for policy in policies for size in (512, 64))
    bold, corrector = gains("rtt_radius_0.25", 512), gains("corrector_registered", 512)
    assert f"RTT gains {listed(bold)} on other calls of 512 papers, and the corrector {listed(corrector)}. RTT is then ahead in two of the three runs" in front
    assert sum(a > b for a, b in zip(bold, corrector)) == 2
    assert f"RTT gains {listed(gains('rtt_radius_0.25', 512))} on 200 fresh calls" in notes and f"With 64 papers it gains {listed(gains('rtt_radius_0.25', 64))} instead" in notes
    for rows, name in zip(runs, ("first", "second", "third")):
        bold, corrector = calls(rows, "rtt_radius_0.25", 512), calls(rows, "corrector_registered", 512)
        difference = 1e3 * np.mean([float(bold[k]["gain"]) - float(corrector[k]["gain"]) for k in corrector])
        assert f"{abs(difference):.1f} [" in notes and f"{'ahead' if difference > 0 else 'behind'} in the {name} run" in notes
    worse = {p: sum(r["regress"] == "1" for rows in runs for r in calls(rows, p, 64).values()) for p in policies}
    assert f"and {worse['rtt_radius_0.25']} of {200 * len(runs)} calls get worse, against {worse['corrector_registered']} with the corrector" in notes
    released = [r for rows in runs for r in rows if r["policy"].startswith("rtt_")]              # floors and budget do not depend on the radius
    assert len(released) == 3 * 400 * len(runs) and {r["mode"] for r in released} == {"R1", "NO_STEP"}
    assert all(float(r["exact_S_plus"]) <= 0.05 and float(r["max_row_dinf"]) <= 1 for r in released)
    assert all(float(r["exact_S_plus"]) <= float(r["cert_damage"]) for r in released if r["mode"] == "R1")


def test_the_first_study_is_quoted_correctly(mixture):
    second = ROOT / "results/arxiv_cs2019_seed2"
    recorded = json.loads((second / "config.json").read_text())["config"]
    assert recorded["seed"] == 2
    for key, value in json.loads((CONFIGS / "replicate_config.json").read_text()).items():
        assert recorded[key] == value, key
    gains = [1e3 * numbers(rows, "rtt_registered", "gain").mean() for rows in (mixture, records("audit_mixture", second))]
    assert "RTT gained {:.1f} in one run and {:.1f} in the other".format(*gains) in measured_section()
    notes = (STUDY / "README.md").read_text()
    rtt, corrector = ([r for r in mixture if r["policy"] == p] for p in ("rtt_registered", "corr_2hop"))
    assert f"with {sum(r['regress'] == '1' for r in rtt)} regressions in {len(rtt)} calls" in notes
    assert "with the same budget gains {:.1f} with {} regressions".format(1e3 * numbers(corrector, "corr_2hop", "gain").mean(),
                                                                         sum(r["regress"] == "1" for r in corrector)) in notes
