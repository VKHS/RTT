#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Replace a model without losing what the old one could do.

    python examples/replace_a_model.py                # one split, table and figure, a few seconds
    python examples/replace_a_model.py --repeats 20   # the same over 20 random splits

Real data: the 8x8 handwritten digits that ship with scikit-learn. The model in
production was trained on 150 digits. Its replacement is larger and saw over four
times as many, but its training set contains almost no 8. It is better on most digits and
cannot read an 8 any more. ``guard.serve`` gets the two predictions, and no labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rtt import guard  # noqa: E402

CALL, CALL_BUDGET, ITEM_BUDGET = 64, 0.05, 0.5
NAMES = ("model today", "new model", "new model, guarded")


def one_split(seed: int):
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    images, digit = load_digits(return_X_y=True)
    order = np.random.default_rng(seed).permutation(len(digit))
    images, digit = images[order], digit[order]
    old, new, test = slice(0, 150), np.arange(150, 900), slice(900, None)
    new = new[(digit[new] != 8) | (np.arange(len(new)) % 50 == 0)]          # nearly every 8 is lost

    today = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)).fit(images[old], digit[old])
    update = make_pipeline(StandardScaler(), MLPClassifier((64,), max_iter=600, random_state=seed)
                           ).fit(images[new], digit[new])
    p_today, p_update = np.zeros((2, len(digit[test]), 10))
    p_today[:, today.classes_] = today.predict_proba(images[test])
    p_update[:, update.classes_] = update.predict_proba(images[test])

    # The three lines that matter: serve each call of 64 images with a guarantee.
    guarded = np.concatenate([
        guard.serve(p_today[i:i + CALL], p_update[i:i + CALL], call_budget=CALL_BUDGET, row_budget=ITEM_BUDGET).probs
        for i in range(0, len(p_today), CALL)])
    return digit[test], (p_today, p_update, guarded)


def average(p_today, p_update):
    """The two models averaged, each call with the largest weight that keeps the same two budgets."""
    served = []
    for i in range(0, len(p_today), CALL):
        today, update = p_today[i:i + CALL], p_update[i:i + CALL]
        low, high = 0.0, 1.0
        for _ in range(40):
            weight = (low + high) / 2
            damage = np.log(today / np.maximum((1 - weight) * today + weight * update, 1e-300)).max(1)
            low, high = (weight, high) if damage.mean() <= CALL_BUDGET and damage.max() <= ITEM_BUDGET else (low, weight)
        served.append((1 - low) * today + low * update)
    return np.concatenate(served)


def measure(digit, predictions):
    def loss(p):
        return -np.log(np.maximum(p[np.arange(len(digit)), digit], 1e-300))
    rows = []
    for p in predictions:
        change = loss(p) - loss(predictions[0])
        correct = p.argmax(1) == digit
        rows.append({"loss": loss(p).mean(), "accuracy": correct.mean(),
                     "by_digit": np.array([correct[digit == d].mean() for d in range(10)]),
                     "change": change, "worst_item": change.max(),
                     "worst_call": max(change[i:i + CALL].mean() for i in range(0, len(change), CALL))})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--average", action="store_true", help="compare with averaging the models under the same guarantee")
    parser.add_argument("--figure", type=Path, help="write the two-panel figure here")
    args = parser.parse_args(argv)
    splits = []
    for r in range(args.repeats):
        digit, predictions = one_split(args.seed + r)
        splits.append(measure(digit, (*predictions, average(*predictions[:2])) if args.average else predictions))
    print(f"\n{'mean of ' + str(args.repeats) + ' splits' if args.repeats > 1 else '897 test images':<22}"
          f"{'accuracy':>10}{'on 8s':>8}{'log-loss':>10}{'worst item':>12}{'worst call':>12}")
    for k, name in enumerate((*NAMES, "average, same limits")[:len(splits[0])]):
        accuracy, eights, loss = np.mean([(s[k]["accuracy"], s[k]["by_digit"][8], s[k]["loss"]) for s in splits], 0)
        print(f"{name:<22}{accuracy:>10.1%}{eights:>8.1%}{loss:>10.3f}"
              f"{max(s[k]['worst_item'] for s in splits):>+12.2f}{max(s[k]['worst_call'] for s in splits):>+12.3f}")
    print(f"\nGuaranteed for any new model and any labels: no item loses more than {ITEM_BUDGET} nats, "
          f"no call of {CALL} more than {CALL_BUDGET} on average.")
    guarded = [s[2] for s in splits]
    assert max(g["worst_item"] for g in guarded) <= ITEM_BUDGET and max(g["worst_call"] for g in guarded) <= CALL_BUDGET
    if args.figure:
        draw(splits[0], args.figure)
        print(f"Figure: {args.figure}")
    return splits


def draw(rows, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colours = ("#7d7d7d", "#f47230", "#257de0")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": (1.5, 1)})
    for k, (row, colour) in enumerate(zip(rows, colours)):
        left.bar(np.arange(10) + 0.27 * (k - 1), 100 * row["by_digit"], 0.25, color=colour, label=NAMES[k])
    left.set(xlabel="digit", ylabel="accuracy (%)", xticks=range(10), ylim=(0, 100))
    left.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9)
    items = np.arange(1, len(rows[0]["change"]) + 1)
    for k in (1, 2):
        right.plot(items, np.sort(rows[k]["change"])[::-1], color=colours[k], lw=2)
    right.axhline(ITEM_BUDGET, color=colours[2], lw=1, ls="--")
    right.text(len(items), ITEM_BUDGET + 0.15, f"guaranteed limit, {ITEM_BUDGET} nats", ha="right", fontsize=9, color=colours[2])
    right.set(xlabel="test images, most harmed first", ylabel="loss change (nats)", xscale="log",
              ylim=(-2, 1.05 * rows[1]["worst_item"]))
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
