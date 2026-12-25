#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Draw the README figures that show numbers measured with this repository.

    python docs/figures/make_measured_figures.py                 # all of them
    python docs/figures/make_measured_figures.py --only digits

``digits``, ``stream`` and ``social`` run the examples, ``motion`` runs the guard on one prediction. The others read ``results/``.
Nothing here is typed in by hand; ``make_figures.py`` draws the method diagrams
and the values that the paper reports.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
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
    BLUE, BLUE_RAMP, DPI, INC, INK, INK2, INK3, MARK, MUTE, ORANGE, VIOLET, WIDTH, Diagram, _setup_style, grid_x, grid_y, panel_title,
)

ORANGE_TEXT = "#c04a12"          # orange dark enough for text on white
STUDY = ROOT / "results/arxiv_cs2019"


def save(fig, name: str) -> None:
    fig.savefig(HERE / name, dpi=DPI, metadata=MARK)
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
def motion(frames: int = 84) -> None:
    """One prediction while the update wanders from good to broken, and what the guard serves. Animated."""
    from PIL import Image
    from rtt import guard
    today = np.array([0.52, 0.26, 0.12, 0.06, 0.04])
    stations = np.array([today, [0.86, 0.08, 0.03, 0.02, 0.01], [0.86, 0.08, 0.03, 0.02, 0.01], [0.10, 0.80, 0.05, 0.03, 0.02],
                         [0.10, 0.80, 0.05, 0.03, 0.02], [0.0006, 0.0014, 0.012, 0.976, 0.01], [0.0006, 0.0014, 0.012, 0.976, 0.01], today])
    words = ["same as today", "more confident", "more confident", "changes its mind", "changes its mind", "broken", "broken", "same as today"]
    at = np.linspace(0, len(stations) - 1, frames, endpoint=False)
    budget, pictures = 0.5, []
    place = np.arange(len(today))
    for t in at:
        k, share = int(t), 0.5 - 0.5 * np.cos(np.pi * (t - int(t)))
        update = np.exp((1 - share) * np.log(stations[k]) + share * np.log(stations[k + 1]))
        update /= update.sum()
        served = guard.serve(today[None], update[None], call_budget=budget, row_budget=budget).probs[0]
        fig = plt.figure(figsize=(9.6, 3.5))
        bars, facts = fig.add_axes((0.065, 0.13, 0.585, 0.72)), fig.add_axes((0.69, 0.0, 0.31, 1.0))
        grid_y(bars)
        for shift, values, colour in ((-0.28, today, "#c4c4c4"), (0.0, update, ORANGE), (0.28, served, BLUE)):
            bars.bar(place + shift, 100 * values, 0.26, color=colour, zorder=3)
        for x, floor in zip(place, 100 * np.exp(-budget) * today):
            bars.plot([x - 0.43, x + 0.43], [floor, floor], color=INK, lw=1.3, ls=(0, (3, 2)), zorder=4)
        bars.set(ylim=(0, 100), xlim=(-0.55, len(today) - 0.45), xticks=place, xticklabels=[f"class {c}" for c in "ABCDE"], ylabel="probability (%)")
        facts.set(xlim=(0, 1), ylim=(0, 1))
        facts.axis("off")
        harm = {"new model": np.log(today / update).max(), "guarded": np.log(today / served).max()}
        facts.text(0.0, 0.885, f"new model: {words[k if share < 0.5 else k + 1]}", fontsize=11.6, color=ORANGE_TEXT, fontweight="semibold", va="center")
        facts.text(0.0, 0.70, "largest possible loss increase", fontsize=10.4, color=INK2, va="center")
        for y, (name, value), colour in zip((0.52, 0.27), harm.items(), (ORANGE_TEXT, BLUE_RAMP[600])):
            facts.text(0.0, y, f"{max(0.0, value):.2f}", fontsize=22, color=colour, fontweight="semibold", va="center")
            facts.text(0.36, y - 0.012, f"nats, {name}", fontsize=11, color=colour, va="center")
        marks = [*(plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#c4c4c4", ORANGE, BLUE)), plt.Line2D([], [], color=INK, lw=1.3, ls=(0, (3, 2)))]
        fig.legend(marks, ["today", "new model", "guarded", "floor: 61% of today"], ncol=4, loc="upper left", bbox_to_anchor=(0.055, 1.0),
                   fontsize=10.6, columnspacing=1.8, handlelength=1.5, handletextpad=0.5)
        fig.canvas.draw()
        pictures.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    palette = pictures[int(0.75 * frames)].quantize(48, method=Image.Quantize.MEDIANCUT)
    pictures = [p.quantize(palette=palette, dither=Image.Dither.NONE) for p in pictures]
    pictures[0].save(HERE / "guard_in_motion.gif", save_all=True, append_images=pictures[1:], duration=110, loop=0, optimize=False, disposal=1,
                     comment=MARK["Copyright"].encode())
    print("docs/figures/guard_in_motion.gif")


# --------------------------------------------------------------------------
UPDATE_STYLE = {"more_data": (BLUE, "o"), "stronger": ("#008f7a", "s"), "pruned": (VIOLET, "D"),
                "narrow": (ORANGE, "^"), "lost": ("#c2185b", "v"), "swapped": ("#b07800", "X")}


def updates(folder: Path = ROOT / "results/guard_updates") -> None:
    """Accuracy of six kinds of updates against the budget of the guard, on four data sets."""
    import importlib.util
    specification = importlib.util.spec_from_file_location("guard_updates", ROOT / "experiments/guard_updates/run.py")
    source = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(source)
    calls, _, study = source.read(folder)
    summary = source.Summary(calls)
    budgets = [call for call, _ in study["budgets"]]
    place = np.r_[np.arange(len(budgets)), len(budgets) + 0.4]
    fig = plt.figure(figsize=(WIDTH, 6.6))
    left, gap, width = 0.075, 0.018, (0.985 - 0.075 - 3 * 0.018) / 4
    rows = [fig.add_axes((left + k * (width + gap), y, width, 0.325)) for y in (0.52, 0.135) for k in range(4)]
    curves = {(d, u): np.array([100 * summary.change(d, u, p).mean() for p in (*(f"guard_{b:g}" for b in budgets), "update")])
              for d in summary.datasets for u in source.UPDATES}
    for k, dataset in enumerate(summary.datasets):
        for row, axis in enumerate((rows[k], rows[k + 4])):
            axis.axhline(0, color=INK3, lw=1.1, zorder=2)
            axis.axvspan(study["main"] - 0.3, study["main"] + 0.3, color="#e3effc", lw=0, zorder=0)
            grid_y(axis)
            for update, (colour, marker) in UPDATE_STYLE.items():
                values = curves[dataset, update]
                if (values[-1] > 0) != (row == 0):
                    continue
                axis.plot(place[:-1], values[:-1], color=colour, lw=2, marker=marker, ms=6.5, mec="white", mew=0.9, zorder=4)
                axis.plot(place[-2:], values[-2:], color=colour, lw=1.1, ls=(0, (2, 2)), zorder=3)
                axis.plot(place[-1], values[-1], marker=marker, ms=7.5, color="white", mec=colour, mew=1.7, zorder=4, clip_on=False)
            axis.set(xlim=(place[0] - 0.4, place[-1] + 0.5), xticks=place, xticklabels=[*(f"{b:g}" for b in budgets), "no\nguard"] if row else [])
            axis.yaxis.set_major_locator(plt.MultipleLocator(20 if row else 5))
            if k:
                axis.set_yticklabels([])
        rows[k].set_title(source.DATASETS[dataset], fontsize=12.5, fontweight="semibold", loc="left", pad=8)
    good, bad = [v for v in curves.values() if v[-1] > 0], [v for v in curves.values() if v[-1] <= 0]
    for axes, group, label in ((rows[:4], good, "updates that help:\naccuracy change (points)"), (rows[4:], bad, "updates that went wrong:\naccuracy change (points)")):
        low, high = min(0, min(v.min() for v in group)), max(0, max(v.max() for v in group))
        for axis in axes:
            axis.set_ylim(low - 0.06 * (high - low), high + 0.08 * (high - low))
        axes[0].set_ylabel(label, fontsize=11)
    fig.text(0.53, 0.014, "budget of the guard, nats per call (ten times as much per item)", ha="center", fontsize=11.5, color=INK2)
    marks = [plt.Line2D([], [], marker=marker, color=colour, lw=2, ms=7, mec="white") for colour, marker in UPDATE_STYLE.values()]
    fig.legend(marks, list(source.UPDATES.values()), ncol=3, loc="center", bbox_to_anchor=(0.53, 0.945), fontsize=10.8, columnspacing=2.4,
               handletextpad=0.6, labelspacing=0.45)
    save(fig, "measured_updates.png")


# --------------------------------------------------------------------------
def language(folder: Path = ROOT / "results/language_model") -> None:
    """What fine-tuned language models gain and forget, with a floor under every token and without."""
    import importlib.util
    specification = importlib.util.spec_from_file_location("language_model", ROOT / "experiments/language_model/run.py")
    source = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(source)
    records, study = source.read(folder)
    summary, main = source.Summary(records), study["main"]
    titles = {"titles": "learned titles of papers", "reviews": "learned film reviews", "speeches": "learned speeches", "rounded": "weights rounded to 3 bits"}
    texts = list(source.TEXTS)
    fig = plt.figure(figsize=(WIDTH, 4.3))
    left, width, gap = 0.112, 0.146, 0.012
    limits = [np.exp(f(summary.change(u, t, "new").mean() for u in summary.updates for t in texts)) for f in (min, max)]
    for k, update in enumerate(summary.updates):
        axis = fig.add_axes((left + k * (width + gap), 0.165, width, 0.585))
        axis.axvspan(1e-3, math.exp(main), color="#e3effc", lw=0, zorder=0)
        axis.axvline(1, color=INK3, lw=1.1, zorder=1)
        axis.axvline(math.exp(main), color=BLUE, lw=1.3, ls=(0, (4, 3)), zorder=2)
        for row, text in enumerate(texts):
            y = len(texts) - 1 - row
            new, guarded = (np.exp(summary.change(update, text, policy)) for policy in ("new", f"guard_{main:g}"))
            middle = [np.exp(np.log(v).mean()) for v in (new, guarded)]
            axis.plot(middle, [y, y], color="#c9c9c9", lw=2.2, zorder=2, solid_capstyle="round")
            axis.plot(middle[0], y, "o", ms=9, color="white", mec=ORANGE, mew=2.1, zorder=4)
            axis.plot(middle[1], y, "o", ms=9, color=BLUE, mec="white", mew=1.0, zorder=5)
            if text == update:
                axis.text(limits[1] * 1.28, y, "learned", ha="right", va="center", fontsize=9.6, color=INK2, style="italic")
        axis.set(xscale="log", ylim=(-0.6, len(texts) - 0.4), yticks=range(len(texts)), yticklabels=[source.TEXTS[t] for t in reversed(texts)] if not k else [])
        axis.set_xticks([0.1, 1 / 3, 1, 3, 10], ["÷10", "÷3", "same", "×3", "×10"], fontsize=9.6)
        axis.set_xlim(limits[0] / 1.35, limits[1] * 1.35)
        axis.minorticks_off()
        axis.tick_params(axis="y", length=0)
        axis.set_title(titles[update], fontsize=11, fontweight="semibold", loc="left", pad=7)
    middle = left + 2 * width + 1.5 * gap
    fig.text(middle, 0.03, "perplexity against today's model", ha="center", fontsize=11.5, color=INK2)
    fig.text(0.012, 0.955, "(a)  What each update does to five kinds of text", fontsize=12.5, fontweight="semibold", va="center")
    marks = [plt.Line2D([], [], marker="o", ls="", ms=8.5, color="white", mec=ORANGE, mew=2.1), plt.Line2D([], [], marker="o", ls="", ms=8.5, color=BLUE, mec="white"),
             plt.Line2D([], [], color=BLUE, lw=1.3, ls=(0, (4, 3)))]
    fig.legend(marks, ["the update", "behind the guard", f"limit for any text: +{100 * (math.exp(main) - 1):.1f}%"], ncol=3, loc="center",
               bbox_to_anchor=(middle, 0.868), fontsize=10.6, columnspacing=1.8, handletextpad=0.5)

    right = fig.add_axes((0.805, 0.165, 0.185, 0.585))
    learned = [u for u in summary.updates if u in texts]
    place = np.arange(len(study["budgets"]))
    for who, colour, marker in (("average", INK2, "s"), ("guard", BLUE, "o")):
        kept = [100 * np.mean([summary.kept(u, f"{who}_{h:g}").mean() for u in learned]) for h in study["budgets"]]
        right.plot(place, kept, color=colour, lw=2, marker=marker, ms=7, mec="white", mew=0.9, zorder=4)
        right.text(place[2] + (0.0 if who == "guard" else 0.35), kept[2] + (9 if who == "guard" else -11), who, ha="right" if who == "guard" else "left",
                   fontsize=10.8, color=colour, fontweight="semibold")
    grid_y(right)
    chosen = study["budgets"].index(main)
    right.axvspan(chosen - 0.3, chosen + 0.3, color="#e3effc", lw=0, zorder=0)
    right.set(ylim=(0, 100), xlim=(-0.4, len(place) - 0.6), xticks=place, ylabel="gain kept on the new text (%)")
    right.set_xticklabels([f"+{100 * (math.exp(h) - 1):.0f}%" for h in study["budgets"]], fontsize=9.6)
    fig.text(0.8975, 0.03, "limit for any text", ha="center", fontsize=11.5, color=INK2)
    fig.text(0.765, 0.955, "(b)  You choose the limit", fontsize=12.5, fontweight="semibold", va="center")
    save(fig, "measured_language.png")


# --------------------------------------------------------------------------
# The measured studies of the native engine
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


def calls(folder: Path, name: str) -> list[dict]:
    with gzip.open(folder / "calls" / f"{name}.csv.gz", "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def column(rows: list[dict], policy: str, key: str) -> np.ndarray:
    return np.array([float(r[key]) for r in rows if r["policy"] == policy and r[key] != ""])


def interval(events: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Clopper-Pearson interval of a proportion."""
    from scipy.stats import beta
    tail = (1 - level) / 2
    return (beta.ppf(tail, events, n - events + 1) if events else 0.0,
            beta.ppf(1 - tail, events + 1, n - events) if events < n else 1.0)


def study(folders: tuple[Path, ...] = (), name: str = "measured_arxiv_cs2019.png") -> None:
    """Gain and exposure of every policy, one dot for each training run, and what happens in smaller calls of the first run."""
    folders = folders or (STUDY,)
    limit = json.loads((folders[0] / "config.json").read_text())["config"]["H_plus"]
    sizes = calls(folders[0], "audit_call_size")
    records = [calls(folder, "audit_mixture") for folder in folders]
    if not any(r["policy"].startswith("guard_ft") for r in records[0]):
        records[0] += [r for r in sizes if r["policy"].startswith("guard_") and r["nq"] == "512"]
    shown = sum(all(any(r["policy"] == policy for r in rows) for rows in records) for *_, policy in POLICIES)
    upper = 0.92 + 0.248 * shown                                     # inches for the forest; the lower panels keep their size
    height = 5.16 + upper
    fig = plt.figure(figsize=(WIDTH, height))

    def panel(x, inches, width, tall):
        return fig.add_axes((x, inches / height, width, tall / height))

    forest = panel(0.255, 4.557, 0.275, upper)
    risk = panel(0.685, 4.557, 0.29, upper)
    y, places, previous = 0.0, {}, None
    for group, colour, label, policy in POLICIES:
        mine = [1e3 * column(rows, policy, "gain") for rows in records]
        if not all(map(len, mine)):                                  # compare only what every run has
            continue
        if group != previous:
            y -= 0.45 if previous else 0.0
            forest.text(-0.02, y, group.upper(), transform=forest.get_yaxis_transform(), ha="right", va="center",
                        fontsize=8.8, color=INK3, fontweight="semibold")
            y, previous = y - 0.9, group
        hollow, line = group == "No guarantee", INK3 if colour == MUTE else colour
        marker = dict(marker="o", ls="", zorder=4, mew=1.5, color="white" if hollow else colour, mec=colour if hollow else "white")
        for place, gain in zip(y - 0.2 * (np.arange(len(mine)) - (len(mine) - 1) / 2), mine):
            mean, half = gain.mean(), 1.96 * gain.std(ddof=1) / np.sqrt(len(gain))
            forest.plot([mean - half, mean + half], [place, place], color=line, lw=2.0, solid_capstyle="butt", zorder=3)
            forest.plot(mean, place, ms=7.5 if len(folders) == 1 else 6.2, **marker)
        means = [gain.mean() for gain in mine]
        forest.text(1.03, y, f"{mean:.1f}  [{mean - half:.1f}, {mean + half:.1f}]" if len(mine) == 1 else
                    f"{np.mean(means):.1f}  ({min(means):.1f} to {max(means):.1f})", transform=forest.get_yaxis_transform(),
                    fontsize=9.8, color=INK, va="center")
        damage = 1e3 * np.concatenate([column(rows, policy, "exact_S_plus") for rows in records])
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
    largest = max(1e3 * column(rows, policy, "gain").mean() for rows in records for *_, policy in POLICIES if any(r["policy"] == policy for r in rows))
    forest.set(xlim=(0, 1.08 * largest), xlabel="mean gain per call of 512 papers, 10$^{-3}$ nats")
    forest.text(1.03, 0.55, "gain [95% CI]" if len(folders) == 1 else "gain (all runs)", transform=forest.get_yaxis_transform(), fontsize=9.4,
                color=INK2, va="bottom", fontweight="semibold")
    panel_title(forest, "a", "What each policy gains", pad=20)
    risk.axvline(1e3 * limit, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=2)
    risk.text(1e3 * limit * 1.12, 0.0, f"budget {1e3 * limit:.0f}", fontsize=9.6, color=INK2, va="center")
    risk.set(xscale="log", xlim=(3, 3200), xlabel="loss increase under the worst labels, 10$^{-3}$ nats")
    risk.set_xticks([3, 10, 30, 100, 300, 1000, 3000], ["3", "10", "30", "100", "300", "1,000", "3,000"])
    risk.minorticks_off()
    panel_title(risk, "b", "What the worst labels could cost", pad=20)

    gains, worse = panel(0.065, 0.651, 0.40, 2.279), panel(0.575, 0.651, 0.40, 2.279)
    names, highest = sorted({int(r["nq"]) for r in sizes}), 0.0
    bolder = calls(folders[0], "audit_radius") if (folders[0] / "calls/audit_radius.csv.gz").exists() else []
    series = [*BY_SIZE[:1], *([(BLUE, "RTT, a quarter of its radius", "rtt_radius_0.25")] if bolder else []), *BY_SIZE[1:]]
    for order, (colour, label, policy) in enumerate(series):
        source = bolder if policy.startswith("rtt_radius") else sizes
        places = [i for i, size in enumerate(names) if any(int(r["nq"]) == size and r["policy"] == policy for r in source)]
        mine = [[r for r in source if r["policy"] == policy and int(r["nq"]) == names[i]] for i in places]
        value = [1e3 * column(rows, policy, "gain") for rows in mine]
        half = [1.96 * v.std(ddof=1) / np.sqrt(len(v)) for v in value]
        events = [sum(r["regress"] == "1" for r in rows) for rows in mine]
        bounds = [interval(e, len(rows)) for e, rows in zip(events, mine)]
        highest = max(highest, *(100 * b[1] for b in bounds))
        x = np.array(places) + 0.05 * (order - (len(series) - 1) / 2)
        style = dict(color=colour, lw=2.0, marker="o", ms=7, mew=1.5, mfc="white" if colour == INK2 else colour,
                     mec=colour if colour == INK2 else "white", zorder=4) | ({"marker": "D", "ls": (0, (3, 2))} if source is bolder else {})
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
    top = max(line.get_ydata().max() for line in gains.get_lines())
    gains.set(ylim=(-0.05 * top, 1.12 * top), ylabel="mean gain, 10$^{-3}$ nats")
    worse.set(ylim=(-0.05 * highest, 1.04 * highest), ylabel="calls that get worse (%)")
    panel_title(gains, "c", "Gain by call size", pad=12)
    panel_title(worse, "d", "Calls that get worse, by call size", pad=12)
    fig.legend(*gains.get_legend_handles_labels(), ncol=len(series), loc="center", bbox_to_anchor=(0.52, 3.58 / height), fontsize=10.5,
               columnspacing=2.2)
    save(fig, name)


def mathematics() -> None:
    """The same figure for the three training runs of arXiv-Math-2019."""
    study(tuple(sorted((ROOT / "results/arxiv_math2019").glob("seed*"))), "measured_arxiv_math2019.png")


# --------------------------------------------------------------------------
def recipe(folder: Path = ROOT / "results/arxiv_architectures") -> None:
    """How one call is served in the study over six architectures, and which papers play which part."""
    with open(folder / "runs.csv", newline="") as stream:
        papers = {key: int(value) for key, value in next(csv.DictReader(stream)).items() if key.startswith("items_")}
    d = Diagram(height=5.9)
    top, low, thick = 47.0, 19.5, 6.6                              # centres of the two lanes, height of a layer

    def layer(x, y, name, width=9.0):
        d.box(x, y - thick / 2, width, thick, "grey", None, name, bsize=11, body_color=INK, lw=1.0, radius=0.9)

    def state(x, y, name, colour, above=True):
        d.ax.plot(x, y, "o", ms=11, color=colour, mec="white", mew=1.4, zorder=6)
        d.text(x, y + (3.4 if above else -3.4), name, size=12, color=INK)

    def line(x0, x1, y, colour=INC):
        d.arrow((x0, y), (x1, y), color=colour, lw=1.8, ms=12)

    d.text(1.0, 56.6, "The frozen network runs once, from the first layer to the last", size=12.2, color=INK, ha="left", weight="semibold")
    d.text(4.6, top, "a call:\n256 papers", size=10.6)
    line(9.6, 13.0, top)
    layer(13.0, top, "layer 1")
    line(22.0, 25.4, top)
    layer(25.4, top, "layer 2")
    line(34.4, 37.4, top)
    d.text(39.4, top, "…", size=15, color=INC)
    line(41.4, 44.4, top)
    layer(44.4, top, "layer $T-1$", 11.0)
    line(55.4, 65.4, top)
    state(60.4, top, "$h_{T-1}$", INC)
    layer(65.4, top, "layer $T$")
    line(74.4, 84.4, top)
    state(79.4, top, "$h_T$", INC)
    layer(84.4, top, "readout")
    line(93.4, 107.0, top)
    d.text(100.0, top + 3.3, "$p^{\\,r}$, today", size=11.4, color=INK)

    d.box(69.4, 28.4, 20.0, 9.6, "orange", "Small head", "predicts the label\nprobabilities", tsize=11.6, bsize=10.4)
    d.arrow((79.4, top - 1.2), (79.4, 38.0), color=ORANGE, lw=1.8, ms=12)
    d.box(28.4, 28.4, 27.0, 9.6, "blue", "Best output inside the budgets", "each paper at most 1 nat,\nthe call at most 0.05 nats", tsize=11.6, bsize=10.4)
    d.arrow((69.4, 33.2), (55.4, 33.2), color=ORANGE, lw=1.8, ms=12)
    d.box(8.0, 14.4, 33.0, 10.2, "blue", "Admission", "weighs the predicted gain against its\ncalibrated uncertainty, sets the size", tsize=11.6, bsize=10.4)
    d.arrow((34.7, 28.4), (34.7, 24.6), color=BLUE, lw=1.8, ms=12)

    d.arrow((60.4, top - 1.2), (60.4, low + 1.2), color=INC, lw=1.1, ms=9, ls=(0, (3, 2)), z=1)
    line(41.0, 59.4, low, BLUE)
    d.text(50.0, low + 2.4, "step $v$ on $h_{T-1}$", size=11.4, color=BLUE_RAMP[600], weight="semibold")
    state(60.4, low, "$h_{T-1}+v$", BLUE, above=False)
    line(61.4, 65.4, low, BLUE)
    layer(65.4, low, "layer $T$")
    line(74.4, 84.4, low, BLUE)
    state(79.4, low, "", BLUE, above=False)
    layer(84.4, low, "readout")
    line(93.4, 107.0, low, BLUE)
    d.text(100.0, low + 3.3, "$p^{\\,s}$, updated", size=11.4, color=BLUE_RAMP[600])
    d.text(79.4, low - 5.9, "only the last layer runs again", size=10.6)

    d.box(107.0, 14.4, 12.6, 38.0, "violet", None, None)
    d.text(113.3, 48.6, "Checker", size=12, color=INK, weight="semibold")
    d.text(113.3, 33.4, "compares\nboth outputs,\nevery class of\nevery paper", size=10.4, linespacing=1.4)
    line(119.6, 128.6, low, BLUE)
    d.text(124.2, low + 3.3, "serve $p^{\\,s}$", size=11.4, color=BLUE_RAMP[600], weight="semibold")
    line(119.6, 128.6, top)
    d.text(124.2, top + 3.3, "or $p^{\\,r}$", size=11.4, color=INK2, weight="semibold")
    d.text(124.2, top - 3.9, "if a check\nfails", size=10.0, linespacing=1.3)

    parts = [("up to 2015", f"train the network: {papers['items_inc_train']:,} papers", INC, 47.0),
             ("2016", f"train the head: {papers['items_fit']:,}", ORANGE, 25.0),
             ("2017", f"calibrate and select: {papers['items_calibration']:,} each", VIOLET, 27.0),
             ("2018 and 2019", f"audit, once: {papers['items_audit']:,}", BLUE, 27.0)]
    x = 1.0
    for year, use, colour, width in parts:
        d.ax.plot([x + 0.3, x + width - 0.3], [8.4, 8.4], color=colour, lw=5, solid_capstyle="butt", zorder=2)
        d.text(x + 0.3, 5.9, year, size=10.8, color=INK, ha="left", weight="semibold")
        d.text(x + 0.3, 2.6, use, size=10.0, ha="left")
        x += width + 0.7
    save(d.fig, "recipe_architectures.png")


def architectures(folder: Path = ROOT / "results/arxiv_architectures") -> None:
    """One recipe on six frozen networks: gain, accuracy, and what the worst labels could cost."""
    import importlib.util
    specification = importlib.util.spec_from_file_location("architectures", ROOT / "experiments/arxiv_architectures/run.py")
    source = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(source)
    records, runs = source.load(folder)
    seeds = sorted({r["seed"] for r in runs})

    def values(key, **wanted):
        return np.array([r[key] for r in records if all(r[k] == v for k, v in wanted.items())])

    fig = plt.figure(figsize=(WIDTH, 4.7))
    gains, accuracy, risk = (fig.add_axes((left, 0.155, width, 0.63)) for left, width in ((0.165, 0.27), (0.475, 0.20), (0.715, 0.27)))
    names = [m for m in source.NAMES if any(r["model"] == m for r in runs)]
    reached = []
    for y, model in zip(-np.arange(len(names)), names):
        for policy, colour, shift in (("rtt", BLUE, 0.13), ("corrector", INK3, -0.17)):
            for k, seed in enumerate(seeds):
                gain = 1e3 * values("gain", model=model, policy=policy, seed=seed)
                place = y + shift + 0.085 * (k - (len(seeds) - 1) / 2)
                half = 1.96 * gain.std(ddof=1) / np.sqrt(len(gain))
                gains.plot([gain.mean() - half, gain.mean() + half], [place] * 2, color=colour, lw=1.6, zorder=3)
                gains.plot(gain.mean(), place, "o", ms=5.6, color=colour if policy == "rtt" else "white",
                           mec="white" if policy == "rtt" else colour, mew=1.2, zorder=4)
        before, after = (100 * values(key, model=model, policy="rtt").mean() for key in ("accuracy_frozen", "accuracy_served"))
        accuracy.annotate("", (after, y), (before, y), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=2, shrinkA=3, shrinkB=0))
        accuracy.plot(before, y, "o", ms=7, color=INC, mec="white", mew=1.2, zorder=4)
        reached += [before, after]
        accuracy.text(max(before, after) + 0.25, y, f"{after - before:+.1f}", fontsize=10.2, color=BLUE_RAMP[600], va="center", fontweight="semibold")
        for policy, colour in (("rtt", BLUE), ("posterior", ORANGE)):
            damage = 1e3 * values("call_damage_bound", model=model, policy=policy)
            line = dict(color=colour, zorder=3)
            risk.plot(np.quantile(damage, (0.05, 0.95)), [y, y], lw=2.2, **line)
            risk.plot(np.median(damage), y, "o", ms=7, color=colour, mec="white", mew=1.2, zorder=4)
            risk.plot(damage.max(), y, "|", ms=10, mew=2, **line)
    for axis in (gains, accuracy, risk):
        axis.set(ylim=(-len(names) + 0.45, 0.55), yticks=-np.arange(len(names)), yticklabels=[source.NAMES[m] for m in names] if axis is gains else [])
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0, labelsize=10.8)
        grid_x(axis)
    gains.set(xlim=(0, None), xlabel="mean gain per call, 10$^{-3}$ nats")
    accuracy.set(xlim=(min(reached) - 0.6, max(reached) + 1.6), xlabel="accuracy (%)")
    risk.axvline(50, color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=2)
    risk.text(56, 0.42, "budget", fontsize=9.6, color=INK2, va="center")
    risk.set(xscale="log", xlim=(20, 9000), xlabel="loss increase under the worst labels, 10$^{-3}$ nats")
    risk.set_xticks([30, 100, 300, 1000, 3000], ["30", "100", "300", "1,000", "3,000"])
    risk.minorticks_off()
    for axis, letter, title in zip((gains, accuracy, risk), "abc", ("Gain in every training run", "Accuracy, frozen → RTT", "What the worst labels could cost")):
        panel_title(axis, letter, title, pad=14)
    marks = [plt.Line2D([], [], marker="o", ls="", ms=7, color=BLUE, mec="white"), plt.Line2D([], [], marker="o", ls="", ms=6.5, color="white", mec=INK3, mew=1.4),
             plt.Line2D([], [], marker="o", ls="", ms=7, color=INC, mec="white"), plt.Line2D([], [], marker="o", ls="", ms=7, color=ORANGE, mec="white")]
    fig.legend(marks, ["RTT", "one-pass corrector, same prediction and budgets", "frozen network", "same prediction, no budget"], ncol=4,
               loc="center", bbox_to_anchor=(0.52, 0.955), fontsize=10.8, columnspacing=2.4, handletextpad=0.5)
    save(fig, "measured_architectures.png")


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
    fig.savefig(HERE / "social_preview.png", dpi=100, metadata=MARK)
    plt.close(fig)
    print("docs/figures/social_preview.png")


# --------------------------------------------------------------------------
FIGURES = {"digits": digits, "motion": motion, "updates": updates, "language": language, "stream": stream, "study": study, "mathematics": mathematics, "recipe": recipe, "architectures": architectures, "social": social}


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
