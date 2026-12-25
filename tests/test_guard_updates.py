# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The study of good and broken updates: every kind of update, served inside the budgets, on the digits."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
specification = importlib.util.spec_from_file_location("guard_updates", ROOT / "experiments/guard_updates/run.py")
study = importlib.util.module_from_spec(specification)
specification.loader.exec_module(study)


@pytest.fixture(scope="module")
def digits(tmp_path_factory):
    out = tmp_path_factory.mktemp("updates")
    assert study.main(["--datasets", "digits", "--seeds", "1", "--development", "--out", str(out)]) == 0
    return study.read(out / "results"), (out / "results/TABLES.md").read_text()


def test_every_guarded_call_keeps_both_budgets(digits):
    (calls, classes, settings), _ = digits
    for call, row in settings["budgets"]:
        rows = [r for r in calls if r["policy"] == f"guard_{call:g}"]
        assert {r["update"] for r in rows} == set(study.UPDATES)
        assert max(r["worst_labels_call"] for r in rows) <= call and max(r["worst_labels_item"] for r in rows) <= row
        assert max(r["worst_item"] for r in rows) <= row + 1e-9
    assert len(classes) == len(study.UPDATES)


def test_tables_follow_from_the_records(digits):
    records, text = digits
    assert text == study.tables(*records)
    summary = study.Summary(records[0])
    assert summary.change("digits", "swapped", "update").mean() < -0.1 < summary.change("digits", "swapped", "guard_0.05").mean()


def test_average_keeps_the_same_budgets_and_uses_one_of_them():
    generator = np.random.default_rng(3)
    today, update = generator.dirichlet(np.ones(6), 40), generator.dirichlet(np.ones(6) * 0.2, 40)
    mixed = study.average(today, update, 0.05, 0.5)
    damage = np.log(today / mixed).max(1)
    assert damage.mean() <= 0.05 and damage.max() <= 0.5
    assert np.isclose(damage.mean(), 0.05, atol=1e-6) or np.isclose(damage.max(), 0.5, atol=1e-6)


def test_fine_tuning_moves_towards_the_new_data():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    generator = np.random.default_rng(0)
    centre = generator.normal(size=(4, 8)) * 2
    label = np.repeat(np.arange(4), 50)
    items = centre[label] + generator.normal(size=(200, 8))
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(items, label)
    before = model.predict_proba(items)
    after = study.fine_tuned(model, items[label == 2], label[label == 2], items, 4)
    assert np.allclose(study.fine_tuned(model, items[:1], label[:1], items, 4, steps=0), before)
    assert after[:, 2].mean() > before[:, 2].mean() + 0.05 and np.allclose(after.sum(1), 1)


def test_downloads_are_checked(tmp_path):
    (tmp_path / "clinc150.json").write_text(json.dumps({"train": []}))
    with pytest.raises(SystemExit, match="not the expected file"):
        study.fetch(tmp_path, ["clinc150"], False)
    with pytest.raises(SystemExit, match="add --download"):
        study.fetch(tmp_path, ["banking77"], False)
