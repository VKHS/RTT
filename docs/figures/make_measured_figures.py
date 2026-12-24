#!/usr/bin/env python3
"""Draw the README figures that show numbers measured with this repository.

    python docs/figures/make_measured_figures.py                 # all of them
    python docs/figures/make_measured_figures.py --only digits

``digits``, ``stream`` and ``social`` run the examples. ``study`` reads ``results/``.
Nothing here is typed in by hand; ``make_figures.py`` draws the method diagrams
and the values that the paper reports.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "examples"), str(ROOT / "src")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from make_figures import (  # noqa: E402
    BLUE, BLUE_RAMP, DPI, INC, INK, INK2, INK3, MUTE, ORANGE, WIDTH, _setup_style, grid_x, grid_y, panel_title,
)

ORANGE_TEXT = "#c04a12"          # orange dark enough for text on white
STUDY = ROOT / "results/arxiv_cs2019"


def save(fig, name: str) -> None:
    fig.savefig(HERE / name, dpi=DPI)
    plt.close(fig)
    print(f"docs/figures/{name}")


# --------------------------------------------------------------------------
def digits() -> None:
    """Replace a model that reads every digit by one that has forgotten the 8."""
    import replace_a_model as example
    rows = example.measure(*example.one_split(0))
    colours, names = (INC, ORANGE, BLUE), ("model today", "new model", "new model, guarded")
    fig = plt.figure(figsize=(WIDTH, 4.5))
    left = fig.add_axes((0.055, 0.15, 0.53, 0.66))
    right = fig.add_axes((0.655, 0.15, 0.33, 0.66))

    for k, (row, colour, name) in enumerate(zip(rows, colours, names)):
        left.bar(np.arange(10) + 0.28 * (k - 1), 100 * row["by_digit"], 0.25, color=colour, label=name, zorder=3)
    grid_y(left)
    left.text(8, 2, "0", ha="center", va="bottom", color=ORANGE_TEXT, fontsize=11.5, fontweight="semibold")
    left.set(xlabel="handwritten digit", ylabel="accuracy (%)", xticks=range(10), ylim=(0, 104), xlim=(-0.6, 9.6))
    left.legend(ncol=3, loc="lower left", bbox_to_anchor=(-0.01, 0.985), fontsize=10.5, columnspacing=1.6)
    left.set_title("(a)  The new model is better on most digits and cannot read an 8", fontsize=12.5,
                   fontweight="semibold", loc="left", pad=34)

    harmed = [np.sort(row["change"][row["change"] > 0])[::-1] for row in rows[1:]]
    grid_y(right)
    for values, colour in zip(harmed, colours[1:]):
        right.plot(np.arange(1, len(values) + 1), values, color=colour, lw=2.4, zorder=3)
    right.axhline(example.ITEM_BUDGET, color=BLUE, lw=1.1, ls=(0, (4, 3)), zorder=2)
    right.text(14, 7.4, "new model", fontsize=10.8, color=ORANGE_TEXT, fontweight="semibold")
    right.text(1.05, example.ITEM_BUDGET + 0.25, f"guarded: at most {example.ITEM_BUDGET} nats", fontsize=10.8,
               color=BLUE_RAMP[600], fontweight="semibold")
    right.set(xscale="log", xlabel="images whose loss rises, most harmed first", ylabel="loss increase (nats)",
              ylim=(0, 10), xlim=(0.9, 1.15 * max(map(len, harmed))), xticks=(1, 10, 100), xticklabels=("1", "10", "100"))
    right.minorticks_off()
    right.set_title("(b)  Every single image keeps its floor", fontsize=12.5, fontweight="semibold", loc="left", pad=34)
    save(fig, "measured_replace_a_model.png")


# --------------------------------------------------------------------------
def stream() -> None:
    """Test-time adaptation that helps, drifts and collapses, with and without the guard."""
    import collapsing_adaptation as example
    run = example.main([])
    change, alarm = run["change"], run["rows"]["update"]["alarm"]
    raw, guarded = (1e3 * np.asarray(change[k]) for k in ("update", "guarded"))
    limit, half, n = 1e3 * example.CALL_BUDGET, len(raw) // 2, len(raw)
    low = 100 * np.floor(min(raw.min(), guarded.min()) / 100)
    fig = plt.figure(figsize=(WIDTH, 4.7))
    left = fig.add_axes((0.07, 0.14, 0.555, 0.66))
    right = fig.add_axes((0.71, 0.14, 0.275, 0.66))

    left.axvspan(half, n, color="#f5f3f0", lw=0, zorder=0)
    grid_y(left)
    left.plot(np.arange(1, n + 1), raw, color=ORANGE, lw=1.1, zorder=3, label="adapted model")
    left.plot(np.arange(1, n + 1), guarded, color=BLUE, lw=1.5, zorder=4, label="adapted model, guarded")
    left.set(xlabel="call", ylabel="loss change (10$^{-3}$ nats)", xlim=(0, n), ylim=(low - 20, 1060),
             yticks=np.arange(low, 801, 200))
    left.text(half / 2, 985, "features shifted", ha="center", fontsize=10.8, color="#6b6b6b")
    left.text(1.5 * half, 985, "only two classes per call", ha="center", fontsize=10.8, color="#6b6b6b")
    left.plot([alarm, alarm], [230, 575], color=INK, lw=1.2, zorder=5)
    left.plot(alarm, 225, "v", ms=7, color=INK, zorder=5, clip_on=False)
    left.text(alarm + 7, 497, f"the monitor raises\nan alarm at call {alarm}", fontsize=10.2, color=INK, va="center",
              linespacing=1.25)
    for line in left.legend(ncol=2, loc="lower left", bbox_to_anchor=(-0.01, 0.985), fontsize=10.5).get_lines():
        line.set_linewidth(3)
    left.set_title("(a)  Adaptation helps, drifts and then collapses", fontsize=12.5, fontweight="semibold",
                   loc="left", pad=34)

    grid_y(right)
    share = 100 * np.arange(n, 0, -1) / n
    for values, colour in ((raw, ORANGE), (guarded, BLUE)):
        right.step(np.r_[low, np.sort(values), values.max()], np.r_[100, share, 0], where="pre", color=colour, lw=2.4,
                   zorder=3)
    right.axvline(limit, color=BLUE, lw=1.1, ls=(0, (4, 3)), zorder=2)
    right.text(limit + 25, 88, f"guaranteed limit {limit:.0f}", fontsize=10.2, color=BLUE_RAMP[600], va="center")
    right.set(xlabel="loss change (10$^{-3}$ nats)", ylabel="calls that lose more (%)", xlim=(low - 20, 930),
              ylim=(0, 101))
    right.set_title("(b)  No guarded call passes the limit", fontsize=12.5, fontweight="semibold", loc="left", pad=34)
    save(fig, "measured_stream.png")


# --------------------------------------------------------------------------
# The measured study on arXiv-CS-2019
GREEN = "#1d9a6c"
POLICIES = [   # (group, colour, label, policy); "guard_" policies come from the audit of call sizes, at 512 papers
    ("Guaranteed, one model run", BLUE, "RTT", "rtt_registered"),
    ("Guaranteed, one model run", BLUE, "RTT + corrector", "rtt_plus_corrector"),
    ("Guaranteed, one model run", ORANGE, "one-pass corrector, 2 hops", "corr_2hop"),
    ("Guaranteed, one model run", ORANGE, "one-pass corrector, own row only", "corr_per_row"),
    ("Guaranteed, one model run", MUTE, "trust region", "tr_matched"),
    ("Guaranteed, two model runs", GREEN, "fine-tuned (PCT), guarded", "guard_ft_pct"),
    ("Guaranteed, two model runs", GREEN, "fine-tuned, guarded", "guard_ft_same_labels"),
    ("No guarantee", INK2, "fine-tuned (PCT)", "ft_pct"),
    ("No guarantee", INK2, "fine-tuned (KL to today's model)", "ft_kl"),
    ("No guarantee", INK2, "fine-tuned (regression-aware)", "ft_regaware"),
    ("No guarantee", INK2, "fine-tuned on the corruptions", "ft_corruptions"),
    ("No guarantee", INK2, "fine-tuned", "ft_same_labels"),
    ("No guarantee", INK2, "fine-tuned (worst-case penalty)", "ft_dinf"),
]
BY_SIZE = [    # (colour, label, policy)
    (BLUE, "RTT", "rtt_registered"),
    (ORANGE, "one-pass corrector, 2 hops", "corrector_registered"),
    (GREEN, "fine-tuned (PCT), guarded", "guard_ft_pct"),
    (INK2, "fine-tuned (PCT), no guard", "ft_pct"),
]


def table(name: str) -> list[dict]:
    with open(STUDY / "tables" / f"{name}.csv", newline="") as stream:
        return list(csv.DictReader(stream))


def calls(name: str) -> list[dict]:
    with gzip.open(STUDY / "calls" / f"{name}.csv.gz", "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def column(rows: list[dict], policy: str, key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows if r["policy"] == policy and r[key] != ""])


def interval(events: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval of a proportion."""
    from scipy.stats import beta
    tail = (1 - level) / 2
    return (beta.ppf(tail, events, n - events + 1) if events else 0.0,
            beta.ppf(1 - tail, events + 1, n - events) if events < n else 1.0)


def study() -> None:
    """Gain and exposure of every policy, and what happens in smaller calls."""
    limit = json.loads((STUDY / "config.json").read_text())["config"]["H_plus"]
    sizes = calls("audit_call_size")
    records = calls("audit_mixture") + [r for r in sizes if r["policy"].startswith("guard_") and r["nq"] == "512"]
    fig = plt.figure(figsize=(WIDTH, 9.3))
    forest = fig.add_axes((0.255, 0.49, 0.275, 0.445))
    risk = fig.add_axes((0.685, 0.49, 0.29, 0.445))
    y, places, previous = 0.0, {}, None
    for group, colour, label, policy in POLICIES:
        if group != previous:
            y -= 0.45 if previous else 0.0
            forest.text(-0.02, y, group.upper(), transform=forest.get_yaxis_transform(), ha="right", va="center",
                        fontsize=8.8, color=INK3, fontweight="semibold")
            y, previous = y - 0.9, group
        gain = 1e3 * column(records, policy, "gain")
        mean, half = gain.mean(), 1.96 * gain.std(ddof=1) / np.sqrt(len(gain))
        hollow, line = group == "No guarantee", INK3 if colour == MUTE else colour
        marker = dict(marker="o", ls="", zorder=4, mew=1.5, color="white" if hollow else colour, mec=colour if hollow else "white")
        forest.plot([mean - half, mean + half], [y, y], color=line, lw=2.0, solid_capstyle="butt", zorder=3)
        forest.plot(mean, y, ms=7.5, **marker)
        forest.text(1.03, y, f"{mean:.1f}  [{mean - half:.1f}, {mean + half:.1f}]", transform=forest.get_yaxis_transform(),
                    fontsize=9.8, color=INK, va="center")
        damage = 1e3 * column(records, policy, "exact_S_plus")
        risk.plot(np.quantile(damage, (0.05, 0.95)), [y, y], color=line, lw=2.0, solid_capstyle="butt", zorder=3)
        risk.plot(np.median(damage), y, ms=6.5, **marker)
        risk.plot(damage.max(), y, "|", ms=9, mew=2, color=line, zorder=4)
        places[y] = label
        y -= 1.0
    for axis in (forest, risk):
        axis.set(ylim=(y + 0.4, 0.55), yticks=list(places))
        axis.set_yticklabels(places.values() if axis is forest else [], fontsize=10)
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
        grid_x(axis)
    forest.set(xlim=(0, 53), xlabel="mean gain per call of 512 papers, 10$^{-3}$ nats")
    forest.text(1.03, 0.55, "gain [95% CI]", transform=forest.get_yaxis_transform(), fontsize=9.4, color=INK2,
                va="bottom", fontweight="semibold")
    panel_title(forest, "a", "What each policy gains", pad=20)
    risk.axvline(1e3 * limit, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=2)
    risk.text(1e3 * limit * 1.12, 0.0, f"budget {1e3 * limit:.0f}", fontsize=9.6, color=INK2, va="center")
    risk.set(xscale="log", xlim=(3, 3200), xlabel="loss increase under the worst labels, 10$^{-3}$ nats")
    risk.set_xticks([3, 10, 30, 100, 300, 1000, 3000], ["3", "10", "30", "100", "300", "1,000", "3,000"])
    risk.minorticks_off()
    panel_title(risk, "b", "What the worst labels could cost", pad=20)

    gains, worse = fig.add_axes((0.065, 0.07, 0.40, 0.245)), fig.add_axes((0.575, 0.07, 0.40, 0.245))
    names = sorted({int(r["nq"]) for r in sizes})
    for order, (colour, label, policy) in enumerate(BY_SIZE):
        mine = [[r for r in sizes if r["policy"] == policy and int(r["nq"]) == size] for size in names]
        value = [1e3 * column(rows, policy, "gain") for rows in mine]
        half = [1.96 * v.std(ddof=1) / np.sqrt(len(v)) for v in value]
        events = [sum(r["regress"] == "1" for r in rows) for rows in mine]
        bounds = [interval(e, len(rows)) for e, rows in zip(events, mine)]
        x = np.arange(len(names)) + 0.05 * (order - 1.5)
        style = dict(color=colour, lw=2.0, marker="o", ms=7, mew=1.5, mfc="white" if colour == INK2 else colour,
                     mec=colour if colour == INK2 else "white", zorder=4)
        for axis, centre, low, high in (
                (gains, [v.mean() for v in value], [v.mean() - h for v, h in zip(value, half)],
                 [v.mean() + h for v, h in zip(value, half)]),
                (worse, [100 * e / len(rows) for e, rows in zip(events, mine)], [100 * b[0] for b in bounds],
                 [100 * b[1] for b in bounds])):
            axis.vlines(x, low, high, color=colour, lw=1.8, zorder=3)
            axis.plot(x, centre, label=label, **style)
    for axis in (gains, worse):
        grid_y(axis)
        axis.set(xlim=(-0.25, 3.25), xticks=range(len(names)), xticklabels=names, xlabel="papers per call")
    gains.set(ylim=(-2.5, 56), ylabel="mean gain, 10$^{-3}$ nats")
    worse.set(ylim=(-1.6, 34), yticks=(0, 10, 20, 30), ylabel="calls that get worse (%)")
    panel_title(gains, "c", "Gain by call size", pad=12)
    panel_title(worse, "d", "Calls that get worse, by call size", pad=12)
    fig.legend(*gains.get_legend_handles_labels(), ncol=4, loc="center", bbox_to_anchor=(0.52, 0.385), fontsize=10.5,
               columnspacing=2.2)
    save(fig, "measured_arxiv_cs2019.png")


# --------------------------------------------------------------------------
def social() -> None:
    """The 1280 x 640 preview that GitHub shows when the repository is linked (Settings > Social preview)."""
    import replace_a_model as example
    rows = example.measure(*example.one_split(0))
    fig = plt.figure(figsize=(12.8, 6.4))
    fig.text(0.055, 0.875, "Reference-Tail Trust", fontsize=21, color=BLUE_RAMP[600], fontweight="semibold")
    fig.text(0.055, 0.40, "Change the model\nin production.\nKeep a guarantee on\nevery prediction.", fontsize=33,
             color=INK, fontweight="bold", linespacing=1.18, va="bottom")
    fig.text(0.055, 0.215, "Probability floors for any model update.\nNo labels needed.", fontsize=17, color=INK2,
             linespacing=1.45, va="bottom")
    fig.text(0.055, 0.09, "github.com/VKHS/RTT  ·  arXiv:2609.34904", fontsize=14, color=INK3)
    axis = fig.add_axes((0.60, 0.20, 0.355, 0.56))
    for row, colour in ((rows[1], ORANGE), (rows[2], BLUE)):
        harmed = np.sort(row["change"][row["change"] > 0])[::-1]
        axis.plot(np.arange(1, len(harmed) + 1), harmed, color=colour, lw=4.5, solid_capstyle="round")
    grid_y(axis)
    axis.set(xscale="log", ylim=(-0.05, 10), xlim=(0.9, 400), xticks=(1, 10, 100), xticklabels=("1", "10", "100"),
             yticks=(0, 5, 10))
    axis.minorticks_off()
    axis.tick_params(labelsize=14)
    axis.set_xlabel("images, most harmed first", fontsize=15)
    axis.set_ylabel("loss increase (nats)", fontsize=15)
    axis.text(12, 7.4, "new model", fontsize=17, color=ORANGE_TEXT, fontweight="semibold")
    axis.text(1.05, 0.85, "with the guarantee", fontsize=17, color=BLUE_RAMP[600], fontweight="semibold")
    fig.savefig(HERE / "social_preview.png", dpi=100)
    plt.close(fig)
    print("docs/figures/social_preview.png")


# --------------------------------------------------------------------------
FIGURES = {"digits": digits, "stream": stream, "study": study, "social": social}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=sorted(FIGURES))
    parser.add_argument("--study", type=Path, default=STUDY, help="results folder of the study figures")
    args = parser.parse_args(argv)
    globals()["STUDY"] = args.study
    _setup_style()
    for name, draw in FIGURES.items():
        if args.only in (None, name):
            draw()


if __name__ == "__main__":
    main()
