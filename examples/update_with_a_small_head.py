#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Update a deployed network without a second network, and keep a guarantee.

    python examples/update_with_a_small_head.py                # one split, a few seconds
    python examples/update_with_a_small_head.py --repeats 20   # the same over 20 random splits

Real data: the 8x8 handwritten digits that ship with scikit-learn. The network in
production was trained on 200 digits and stays frozen. When new labelled images arrive, a
small head learns to correct its answers from its own last hidden layer. Serving then
needs one run of the network, and the head is a matrix product. ``guard.serve`` limits
what the correction can cost, also when the head has seen far too few images.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rtt import guard  # noqa: E402

CALL, CALL_BUDGET, ITEM_BUDGET = 64, 0.05, 0.5
NEW_IMAGES = (600, 20)


def fit(module: nn.Module, forward, images, digit, steps: int = 300) -> None:
    optimizer = torch.optim.Adam(module.parameters(), lr=3e-3, weight_decay=1e-3)
    for _ in range(steps):
        optimizer.zero_grad()
        nn.functional.cross_entropy(forward(images), digit).backward()
        optimizer.step()


def one_split(seed: int):
    from sklearn.datasets import load_digits
    images, digit = (torch.as_tensor(a) for a in load_digits(return_X_y=True))
    order = torch.as_tensor(np.random.default_rng(seed).permutation(len(digit)))
    images, digit = images[order].float() / 16, digit[order]
    old, new, test = slice(0, 200), slice(200, 200 + max(NEW_IMAGES)), slice(900, None)
    torch.manual_seed(seed)

    body, readout = nn.Sequential(nn.Linear(64, 64), nn.Tanh()), nn.Linear(64, 10)
    network = nn.Sequential(body, readout)
    fit(network, network, images[old], digit[old])
    network.requires_grad_(False)                                           # the network in production
    hidden = body(images[test])                                             # its only run
    today = torch.softmax(readout(hidden), 1)

    served = [today]
    for count in NEW_IMAGES:
        head = nn.Linear(64, 10)
        nn.init.zeros_(head.weight), nn.init.zeros_(head.bias)
        seen = slice(new.start, new.start + count)
        fit(head, lambda x: readout(body(x)) + head(body(x)), images[seen], digit[seen])
        with torch.no_grad():
            update = torch.softmax(readout(hidden) + head(hidden), 1)
        served += [update, torch.cat([guard.serve(p, q, call_budget=CALL_BUDGET, row_budget=ITEM_BUDGET).probs
                                      for p, q in zip(today.split(CALL), update.split(CALL))])]
    return digit[test], served


def measure(digit, served) -> np.ndarray:
    """Accuracy, log-loss, and the largest loss increase of an image and of a call, for every model."""
    loss = [-torch.log(p[torch.arange(len(digit)), digit].clamp_min(1e-300)).double() for p in served]
    return np.array([[float((p.argmax(1) == digit).double().mean()), float(value.mean()), float((value - loss[0]).max()),
                      max(float(part.mean()) for part in (value - loss[0]).split(CALL))] for p, value in zip(served, loss)])


def main(argv=None) -> np.ndarray:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args(argv)
    splits = np.array([measure(*one_split(args.seed + r)) for r in range(args.repeats)])
    names = ["network today", *(f"{prefix}{count} new images" for count in NEW_IMAGES for prefix in ("head, ", "guarded head, "))]
    print(f"\n{'mean of ' + str(args.repeats) + ' splits' if args.repeats > 1 else '897 test images':<30}"
          f"{'accuracy':>10}{'log-loss':>10}{'worst image':>13}{'worst call':>12}")
    for name, rows in zip(names, splits.transpose(1, 0, 2)):
        accuracy, loss = rows[:, :2].mean(0)
        print(f"{name:<30}{accuracy:>10.1%}{loss:>10.3f}{rows[:, 2].max():>+13.2f}{rows[:, 3].max():>+12.3f}")
    print(f"\nGuaranteed for any head and any labels: no image loses more than {ITEM_BUDGET} nats, "
          f"no call of {CALL} more than {CALL_BUDGET} on average.")
    assert splits[:, 2::2, 2].max() <= ITEM_BUDGET + 1e-6 and splits[:, 2::2, 3].max() <= CALL_BUDGET + 1e-6
    return splits


if __name__ == "__main__":
    main()
