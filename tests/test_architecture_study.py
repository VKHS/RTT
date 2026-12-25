# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The study over six frozen architectures: one recipe, from configuration to table."""
import importlib.util
import json
from pathlib import Path

import pytest

from rtt.adaptation import AdaptationModules
from rtt.cli import main
from rtt.configuration import resolve_config
from rtt.models import build_model

ROOT = Path(__file__).resolve().parents[1]
specification = importlib.util.spec_from_file_location("architectures", ROOT / "experiments/arxiv_architectures/run.py")
study = importlib.util.module_from_spec(specification)
specification.loader.exec_module(study)
SETTINGS = json.loads(study.STUDY.read_text())


def write_config(folder, model, seed):
    path = folder / f"{model}.json"
    path.write_text(json.dumps(study.configuration(SETTINGS, model, seed)))
    return path


def test_every_architecture_gets_the_same_recipe(tmp_path):
    assert set(SETTINGS["models"]) == set(study.NAMES)
    configs = [resolve_config(write_config(tmp_path, model, 2), data_root=tmp_path) for model in study.NAMES]
    for section in ("training", "adaptation", "protocol"):
        assert all(config[section] == configs[0][section] for config in configs)
    assert configs[0]["protocol"]["seed"] == 2
    for config in configs:
        model = build_model(config["model"]["name"], 5, 3, config["model"])
        assert AdaptationModules(model, config["adaptation"]).open_depths == [model.T - 1]


def test_study_runs_from_training_to_its_table(tmp_path):
    (tmp_path / "runs").mkdir()
    for model in study.NAMES:
        common = ["--config", str(write_config(tmp_path, model, 1)), "--profile", "smoke", "--threads", "1"]
        assert main(["run", *common, "--run-dir", str(tmp_path / "runs" / f"{model}_seed1")]) == 0
    study.collect(tmp_path, tmp_path / "results", "test")
    calls, runs = study.read_runs(tmp_path)
    assert len(runs) == len(study.NAMES) and len(calls) == 4 * 3 * len(study.NAMES)
    for call in calls:
        if call["policy"] != "posterior":
            assert call["call_damage_bound"] <= 0.05 and call["row_damage_max"] <= 1.0
    text = (tmp_path / "results/TABLES.md").read_text()
    assert text == study.tables(*study.load(tmp_path / "results")) and all(name in text for name in study.NAMES.values())
