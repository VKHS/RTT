#!/usr/bin/env python3
"""A model update that helps at first and then collapses, served with and without a guard.

Runs in about a minute on a laptop CPU and downloads nothing:

    python examples/collapsing_adaptation.py                       # prints the table
    python examples/collapsing_adaptation.py --figure stream.png   # and draws it
    python examples/collapsing_adaptation.py --fast                # 120 calls, for continuous integration

A small classifier is trained and frozen; it is the model in production. The update
is Tent-style test-time adaptation: it lowers the entropy of its own predictions on
every incoming batch, without labels. The stream is synthetic and generated here:

* first half: shifted features, balanced classes. Adaptation helps for about a
  hundred calls and then drifts;
* second half: each call holds only two of the ten classes, and it collapses.

``guard.serve`` sees only the two sets of predicted probabilities, never a label.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rtt import guard  # noqa: E402

CLASSES, FEATURES, BATCH = 10, 32, 128
CALL_BUDGET, ROW_BUDGET, TOLERANCE = 0.05, 1.0, 0.02


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(FEATURES))          # the only parameters adaptation may change
        self.shift = nn.Parameter(torch.zeros(FEATURES))
        self.body = nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU(), nn.Linear(64, CLASSES))

    def forward(self, x):
        return self.body(x * self.scale + self.shift)


def sample(centres, labels, generator, shifted: bool):
    x = centres[labels] + 1.15 * torch.randn(len(labels), FEATURES, generator=generator)
    return 0.75 * x + 0.35 if shifted else x


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calls", type=int, default=600)
    parser.add_argument("--fast", action="store_true", help="120 calls")
    parser.add_argument("--figure", type=Path, help="write the figure here")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    calls = 120 if args.fast else args.calls
    start = time.time()
    torch.manual_seed(args.seed)
    g = torch.Generator().manual_seed(args.seed + 1)
    centres = 0.55 * torch.randn(CLASSES, FEATURES, generator=g)

    # 1. Train the model that is in production, then freeze it.
    model = Classifier()
    optimiser = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(400):
        y = torch.randint(CLASSES, (256,), generator=g)
        optimiser.zero_grad()
        F.cross_entropy(model(sample(centres, y, g, False)), y).backward()
        optimiser.step()
    adapted = Classifier()
    adapted.load_state_dict(model.state_dict())
    model.requires_grad_(False)
    adapted.body.requires_grad_(False)
    adapter = torch.optim.Adam([adapted.scale, adapted.shift], 1.5e-2)

    # 2. Serve the stream: adapt on each batch, then guard the adapted prediction.
    change = {"update": [], "guarded": []}
    reference_loss, served_loss, largest_row, fallbacks = [], [], 0.0, 0
    for call in range(calls):
        classes = torch.arange(CLASSES) if call < calls // 2 else torch.randperm(CLASSES, generator=g)[:2]
        y = classes[torch.randint(len(classes), (BATCH,), generator=g)]
        x = sample(centres, y, g, True)
        log_p = torch.log_softmax(adapted(x), 1)
        adapter.zero_grad()
        (-(log_p.exp() * log_p).sum(1).mean()).backward()
        adapter.step()
        with torch.no_grad():
            today, update = torch.softmax(model(x), 1), torch.softmax(adapted(x), 1)
        result = guard.serve(today, update, call_budget=CALL_BUDGET, row_budget=ROW_BUDGET)
        loss = [float(F.nll_loss(torch.log(p.clamp_min(1e-30)), y)) for p in (today, update, result.probs)]
        change["update"].append(loss[1] - loss[0])
        change["guarded"].append(loss[2] - loss[0])
        reference_loss.append(loss[0])
        served_loss.append(loss[2])
        largest_row = max(largest_row, float(result.row_damage.max()))
        fallbacks += result.fallback

    # 3. Report.
    half, rows = calls // 2, {}
    print(f"\n{calls} calls of {BATCH} rows; loss change against the frozen model, in nats (lower is better)\n")
    print(f"{'':<22}{'first half':>12}{'second half':>13}{'worst call':>12}{'calls worse by >' + str(TOLERANCE):>24}")
    for name, label in (("update", "update, unguarded"), ("guarded", "update, guarded")):
        d = np.asarray(change[name])
        rows[name] = {"first_half": d[:half].mean(), "second_half": d[half:].mean(), "worst": d.max(),
                      "worse": float((d > TOLERANCE).mean())}
        r = rows[name]
        print(f"{label:<22}{r['first_half']:>+12.3f}{r['second_half']:>+13.3f}{r['worst']:>+12.3f}{r['worse']:>23.1%}")
    print(f"\nGuaranteed for every update and every label: a call can lose at most {CALL_BUDGET} nats, a row at most "
          f"{ROW_BUDGET}.\nObserved: worst call {rows['guarded']['worst']:+.3f}, largest possible row loss "
          f"{largest_row:.3f}, {fallbacks} fallbacks.  ({time.time() - start:.0f} s)")
    if args.figure:
        draw(change, half, args.figure)
        print(f"Figure: {args.figure}")
    assert rows["guarded"]["worst"] <= CALL_BUDGET + 1e-6 and largest_row <= ROW_BUDGET
    return {"change": change, "rows": rows}


def draw(change, half, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(8, 3.6))
    axis.axvspan(half, 2 * half, color="#f3f3f3", lw=0)
    axis.axhline(0, color="#8a8a8a", lw=1)
    for name, label, colour in (("update", "update, unguarded", "#f47230"), ("guarded", "update, guarded", "#257de0")):
        axis.plot(change[name], color=colour, lw=1.4, label=label)
    axis.axhline(CALL_BUDGET, color="#257de0", lw=1, ls="--", label=f"guaranteed limit, {CALL_BUDGET} nats")
    top = max(change["update"])
    axis.set(xlabel="call", ylabel="loss change (nats)", xlim=(0, 2 * half))
    axis.text(0.25, 0.94, "shifted features", transform=axis.transAxes, ha="center", va="top", color="#666666")
    axis.text(0.75, 0.94, "two classes per call", transform=axis.transAxes, ha="center", va="top", color="#666666")
    axis.set_ylim(min(change["update"]) * 1.1, top * 1.18)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
