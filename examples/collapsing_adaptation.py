#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""A model update that helps at first and then collapses, served with and without a guard.

Runs in about a minute on a laptop CPU and downloads nothing:

    python examples/collapsing_adaptation.py                       # prints the table
    python examples/collapsing_adaptation.py --figure stream.png   # and draws it
    python examples/collapsing_adaptation.py --repeats 20          # 20 models and streams
    python examples/collapsing_adaptation.py --fast                # 120 calls, for continuous integration

A small classifier is trained and frozen; it is the model in production. The update
is Tent-style test-time adaptation: it lowers the entropy of its own predictions on
every incoming batch, without labels. The stream is synthetic and generated here:

* first half: shifted features, balanced classes. Adaptation helps for about a
  hundred calls and then drifts;
* second half: each call holds only two of the ten classes, and it collapses.

``guard.serve`` sees only the two sets of predicted probabilities, never a label.
``guard.Monitor`` gets the loss of each call afterwards, when its labels arrive, and raises
an alarm when more than one call in ten gets worse.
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
ACCEPTED_RATE = 0.10                                             # of calls worse by more than the tolerance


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


def stream(seed: int, calls: int) -> dict:
    """Train one model and serve one stream."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed + 1)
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
    monitors = {name: guard.Monitor(rate=ACCEPTED_RATE, tolerance=TOLERANCE, level=0.01) for name in change}
    largest_row, fallbacks = 0.0, 0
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
        for name, served in (("update", loss[1]), ("guarded", loss[2])):
            change[name].append(served - loss[0])
            monitors[name].update(loss[0], served)
        largest_row = max(largest_row, float(result.row_damage.max()))
        fallbacks += result.fallback

    half, rows = calls // 2, {}
    for name in change:
        d = np.asarray(change[name])
        rows[name] = {"first_half": d[:half].mean(), "second_half": d[half:].mean(), "worst": d.max(),
                      "worse": float((d > TOLERANCE).mean()), "alarm": monitors[name].alarm_at}
    assert rows["guarded"]["worst"] <= CALL_BUDGET + 1e-6 and largest_row <= ROW_BUDGET
    return {"change": change, "rows": rows, "largest_row": largest_row, "fallbacks": fallbacks}


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calls", type=int, default=600)
    parser.add_argument("--fast", action="store_true", help="120 calls")
    parser.add_argument("--figure", type=Path, help="write the figure here")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1, help="number of models and streams, one per seed")
    args = parser.parse_args(argv)
    calls, start = 120 if args.fast else args.calls, time.time()
    runs = [stream(args.seed + k, calls) for k in range(args.repeats)]
    print(f"\n{f'{args.repeats} streams of ' if args.repeats > 1 else ''}{calls} calls of {BATCH} rows; "
          "loss change against the frozen model, in nats (lower is better)\n")
    print(f"{'':<20}{'first half':>12}{'second half':>13}{'worst call':>12}{'calls worse by >' + str(TOLERANCE):>23}"
          f"{'alarm at call':>{15 if args.repeats == 1 else 31}}")
    for name, label in (("update", "update, unguarded"), ("guarded", "update, guarded")):
        rows = [run["rows"][name] for run in runs]
        first, second, worse = (np.mean([r[k] for r in rows]) for k in ("first_half", "second_half", "worse"))
        alarms = [r["alarm"] for r in rows if r["alarm"]]
        if args.repeats == 1:
            alarm = f"{alarms[0] if alarms else 'none':>15}"
        else:
            alarm = f"{f'{len(alarms)} streams' + (f', median {np.median(alarms):.0f}' if alarms else ''):>31}"
        print(f"{label:<20}{first:>+12.3f}{second:>+13.3f}{max(r['worst'] for r in rows):>+12.3f}{worse:>23.1%}{alarm}")
    print(f"\nGuaranteed for every update and every label: a call can lose at most {CALL_BUDGET} nats, a row at most "
          f"{ROW_BUDGET}.\nObserved: worst call {max(r['rows']['guarded']['worst'] for r in runs):+.3f}, largest possible "
          f"row loss {max(r['largest_row'] for r in runs):.3f}, {sum(r['fallbacks'] for r in runs)} fallbacks."
          f"  ({time.time() - start:.0f} s)")
    if args.figure:
        draw(runs[0]["change"], calls // 2, args.figure)
        print(f"Figure: {args.figure}")
    return {"change": runs[0]["change"], "rows": runs[0]["rows"], "runs": runs}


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
