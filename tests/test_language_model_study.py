# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The language-model study from training to tables, on two tiny invented languages."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
specification = importlib.util.spec_from_file_location("language_model", ROOT / "experiments/language_model/run.py")
study = importlib.util.module_from_spec(specification)
specification.loader.exec_module(study)

SMALL = {"seeds": [1], "model": {"vocabulary": 300, "width": 32, "layers": 1, "heads": 2, "context": 16},
         "today": {"steps": 80, "batch": 8, "rate": 0.01}, "update": {"steps": 30, "batch": 8, "rate": 0.01},
         "blocks": 6, "budgets": [0.02, 0.1, 0.5], "main": 0.1}


@pytest.fixture(scope="module")
def records():
    pytest.importorskip("tokenizers")
    generator = np.random.default_rng(0)
    old, new = (["".join(generator.choice(list(letters), 4)) for _ in range(30)] for letters in ("abcde", "vwxyz"))

    def texts(count):
        return {name: [" ".join(generator.choice(old if name in ("wikipedia", "books") else new, 60)) for _ in range(count)] for name in study.TEXTS}
    return study.one_run((1, {"train": texts(120), "test": texts(20)}, ["reviews", "rounded"], SMALL, None))


def test_the_guard_bounds_what_the_model_can_forget(records):
    summary = study.Summary(records)
    assert len(records) == 2 * len(study.TEXTS) * SMALL["blocks"]
    assert max(r["worst_token_guard"] for r in records) <= 0.1 and max(r["worst_token_new"] for r in records) > 1
    for h in SMALL["budgets"]:
        for update in ("reviews", "rounded"):
            assert max(summary.change(update, text, f"guard_{h:g}").max() for text in study.TEXTS) <= h + 1e-9
            assert max(summary.change(update, text, f"average_{h:g}").max() for text in study.TEXTS) <= h + 1e-9
    assert summary.change("reviews", "wikipedia", "new").min() > 0.5                # it does forget without a guard
    assert 0.5 < summary.kept("reviews", "guard_0.1").mean() < 1


def test_tables_follow_from_the_records(records, tmp_path):
    study.write(tmp_path, records, SMALL, "test")
    again, settings = study.read(tmp_path)
    assert settings == SMALL and (tmp_path / "TABLES.md").read_text() == study.tables(again, settings)
    assert "rise by at most 10.5%" in (tmp_path / "TABLES.md").read_text()


def test_the_formula_for_one_token_is_the_guard():
    generator = torch.Generator().manual_seed(4)
    p, q = (torch.softmax(scale * torch.randn(60, 40, generator=generator, dtype=torch.float64), 1) for scale in (1.5, 2.5))
    q[:10] = p[:10] * (1 + 1e-3 * torch.rand(10, 40, generator=generator))           # these updates fit into every budget
    q /= q.sum(1, keepdim=True)
    target = torch.randint(40, (60,), generator=generator)
    for h, losses in zip((0.02, 0.1, 1.0), study.guarded_losses(p, q, target, (0.02, 0.1, 1.0))):
        served = study.guard.serve(p, q, call_budget=h, row_budget=h)
        assert torch.allclose(-torch.log(served.probs[torch.arange(60), target]), losses, atol=1e-8)


def test_articles_are_rebuilt_without_their_gaps():
    text = " = A title = \n\n The first @-@ ever sentence , with 1 @,@ 000 words . " + "It goes on and on . " * 25 + "One <unk> is gone . \n = = A part = = \n The end . \n"
    (article,) = study.articles(text)
    assert article.startswith("The first-ever sentence, with 1,000 words. It goes") and article.endswith("on. The end.") and "gone" not in article


def test_downloads_are_checked(tmp_path):
    with pytest.raises(SystemExit, match="add --download"):
        study.fetch(tmp_path, False)
    (tmp_path / next(iter(study.FILES))).write_text("something else")
    with pytest.raises(SystemExit, match="not the expected file"):
        study.fetch(tmp_path, False)
    settings = json.loads(study.STUDY.read_text())
    assert settings["main"] in settings["budgets"] and settings["update"]["steps"] < settings["today"]["steps"]
