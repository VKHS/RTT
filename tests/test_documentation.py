"""The code blocks and relative links of the documentation must keep working."""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pytest
import torch

from rtt.core import api as R
from small_system import small_system

ROOT = Path(__file__).resolve().parents[1]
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
