# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""The code blocks and relative links of the documentation must keep working."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import tomllib

import numpy as np
from PIL import Image
import pytest
import torch

from rtt.core import api as R
from small_system import small_system

ROOT = Path(__file__).resolve().parents[1]
AUTHOR = "Abdolvahab Khalili Sadaghiani"
PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md")),
         *sorted((ROOT / "experiments").glob("*/README.md")), *sorted((ROOT / "results").rglob("*.md"))]


def python_blocks(page: str, marker: str) -> list[str]:
    blocks = re.findall(r"```python\n(.*?)```", (ROOT / page).read_text(), re.S)
    return [block for block in blocks if marker in block]


@pytest.mark.parametrize("page", ["README.md", "docs/EXTENDING.md"])
def test_guard_snippet_runs(page):
    rng = np.random.default_rng(0)
    p_today, p_new = rng.dirichlet(np.ones(4), 16), rng.dirichlet(np.ones(4), 16)
    for block in python_blocks(page, "guard.serve"):
        scope = {"p_today": p_today, "p_new": p_new}
        exec(compile(block, page, "exec"), scope)
        assert scope["served"].worst_case_loss_increase <= 0.05


def test_custom_proposal_from_the_guide_is_certified_and_trainable():
    block, = python_blocks("docs/EXTENDING.md", "PullToNeighbours")
    scope: dict = {}
    exec(compile(block, "docs/EXTENDING.md", "exec"), scope)
    s = small_system()
    s.system.proposal = scope["PullToNeighbours"](0.5)
    policy = R.PolicySpec(name="guide", H_plus=0.05, H_row=1.0, radii={l: 0.0 for l in s.cfg.open_depths()})
    for index in range(12):                            # until the untrained heads admit a step
        call = s.env.build(s.env.generator.make("guide", "final19", "mixture", index))
        with torch.no_grad():
            served, res, cert, _ = R.serve(s.system, s.checker, call, policy)
        if res.steps:
            break
    reference = torch.log_softmax(s.system.reference_logits(call)[call.q_idx].double(), 1)
    worst = float((reference - torch.log_softmax(served.double(), 1)).max(1).values.mean())
    assert res.steps and 0 < worst <= cert.damage_bound <= 0.05
    before = s.system.proposal.size.detach().clone()
    R.train_native_proposal(s.system, s.env, s.cfg, 2, seed=1)
    assert not torch.equal(before, s.system.proposal.size)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links_exist(page):
    text = re.sub(r"```.*?```", "", page.read_text(), flags=re.S)
    for target in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'(?:src|href)="([^"]+)"', text):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        assert (page.parent / target.split("#")[0]).exists(), f"{page.relative_to(ROOT)} links to {target}"


def test_licenses_are_complete_and_stated_everywhere():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["license"] == "MIT OR Apache-2.0" and project["license-files"] == ["LICENSE-MIT", "LICENSE-APACHE", "NOTICE"]
    mit, apache, notice = ((ROOT / name).read_text() for name in project["license-files"])
    assert mit.startswith(f"MIT License\n\nCopyright (c) 2026 {AUTHOR}\n") and mit.endswith("\nSOFTWARE.\n") and f"Copyright 2026 {AUTHOR}\n" in notice
    # the texts of apache.org/licenses/LICENSE-2.0.txt and creativecommons.org/licenses/by/4.0/legalcode.txt, unchanged
    assert hashlib.sha256(apache.encode()).hexdigest() == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
    assert hashlib.sha256((ROOT / "LICENSE-CC-BY").read_bytes()).hexdigest() == "f5b745ef98087f531e719ee8ca6a96809444573ecc7173c6fa68eaad39b3cc3f"
    assert "\nlicense:\n  - MIT\n  - Apache-2.0\n" in (ROOT / "CITATION.cff").read_text()
    for page in ("README.md", "CONTRIBUTING.md", "CHANGELOG.md"):
        assert all(f"({name})" in (ROOT / page).read_text() for name in ("LICENSE-MIT", "LICENSE-APACHE", "LICENSE-CC-BY"))


def test_every_source_file_and_figure_names_its_author():
    notice = f"# SPDX-FileCopyrightText: 2026 {AUTHOR}\n# SPDX-License-Identifier: MIT OR Apache-2.0\n"
    folders = [ROOT / name for name in ("src", "scripts", "tests", "examples", "experiments", "docs")]
    sources = [p for p in (*ROOT.glob("*"), *(q for folder in folders for q in folder.rglob("*"))) if p.suffix in (".py", ".sh")]
    assert len(sources) > 150
    for path in sources:
        text = path.read_text(encoding="utf-8")
        assert (text.split("\n", 1)[1] if text.startswith("#!") else text).startswith(notice), path
    figures = [p for p in (ROOT / "docs/figures").iterdir() if p.suffix in (".png", ".gif")]
    assert len(figures) > 20
    for path in figures:
        with Image.open(path) as image:
            stored = image.info.get("Copyright") or image.info.get("comment", b"").decode()
        assert stored.startswith(f"Copyright 2026 {AUTHOR}. CC BY 4.0, https://creativecommons.org/licenses/by/4.0/"), path
