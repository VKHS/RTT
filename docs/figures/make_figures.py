#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Abdolvahab Khalili Sadaghiani
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generate the README figures for Reference-Tail Trust (RTT).

Usage (from the repository root):

    python docs/figures/make_figures.py            # all figures
    python docs/figures/make_figures.py --only 04  # figures whose name starts with fig04

Requirements: numpy, scipy, matplotlib (already package dependencies). The
Inter typeface is used when installed; otherwise DejaVu Sans.

Three kinds of figure are produced:

* Block diagrams of the method, the per-call procedure, the protocol and
  the code base.
* Illustrations computed here from the paper's equations on small
  examples (toy tanh diffusion, three-class floor geometry, two-branch
  window solve). Their numbers are those of the examples, not paper results.
* Plots of values reported in arXiv:2609.34904. Every reported value is
  stored in the ``PAPER`` dictionary below with its table or section. This
  repository does not regenerate these numbers.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager, rcParams  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
from scipy.stats import beta as beta_dist  # noqa: E402

OUT = Path(__file__).resolve().parent
WIDTH = 13.0  # inches; README images are shown about 880 px wide
DPI = 170
MARK = {"Author": "Abdolvahab Khalili Sadaghiani",
        "Copyright": "Copyright 2026 Abdolvahab Khalili Sadaghiani. CC BY 4.0, https://creativecommons.org/licenses/by/4.0/. "
                     "Source: https://github.com/VKHS/RTT"}          # stored inside every image

# --------------------------------------------------------------------------
# Palette and type
# --------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
INK, INK2, INK3 = "#191919", "#666666", "#8a8a8a"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
MUTE = "#b4b4b4"          # de-emphasised marks
INC = "#7d7d7d"           # incumbent / reference
WARN = "#fbb315"          # status: warning
BLUE_RAMP = {100: "#cce3fd", 150: "#b6d5f8", 200: "#9dc8f7", 250: "#84b9f3",
             300: "#6aabf1", 350: "#519ced", 400: "#338ced", 450: "#257de0",
             500: "#2370cd", 550: "#1b64be", 600: "#1757ac", 650: "#0f4a96",
             700: "#0e3d7e"}
TINT = {  # (fill, stroke) for diagram blocks
    "blue": ("#eaf3fd", BLUE), "orange": ("#fef0e8", ORANGE),
    "violet": ("#f0edfc", VIOLET), "aqua": ("#e3f7f2", "#00a888"),
    "grey": ("#f3f3f3", "#a0a0a0"), "yellow": ("#fef5dd", "#d28e05"),
    "green": ("#e6f4e8", GREEN), "white": ("#ffffff", "#c8c8c8"),
    "red": ("#fdeaea", RED),
}


def _setup_style():
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Inter" if "Inter" in names else "DejaVu Sans"
    rcParams.update({
        "font.family": family,
        "font.size": 12,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 11.5,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.major.pad": 5,
        "ytick.major.pad": 5,
        "legend.frameon": False,
        "legend.fontsize": 10.5,
        "legend.handlelength": 1.4,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "mathtext.fontset": "custom" if family == "Inter" else "dejavusans",
        "mathtext.rm": family,
        "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "mathtext.fallback": "stixsans",
    })


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=DPI, facecolor="white", metadata=MARK)
    plt.close(fig)
    print(f"wrote {path.relative_to(OUT.parents[1])}")


def grid_y(ax):
    ax.grid(axis="y", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)


def grid_x(ax):
    ax.grid(axis="x", color=GRID, linewidth=0.9)
    ax.set_axisbelow(True)


def panel_title(ax, letter, text, pad=None):
    ax.set_title(f"({letter})  {text}", loc="left", pad=pad or 10)


def source_note(fig, text, y=0.012):
    fig.text(0.012, y, text, fontsize=9.5, color=INK3, ha="left", va="bottom")


# --------------------------------------------------------------------------
# Diagram helpers (coordinates in tenths of an inch)
# --------------------------------------------------------------------------
class Diagram:
    def __init__(self, width=WIDTH, height=6.0):
        self.fig = plt.figure(figsize=(width, height))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, width * 10)
        self.ax.set_ylim(0, height * 10)
        self.ax.axis("off")
        self.W, self.H = width * 10, height * 10

    def box(self, x, y, w, h, tint="grey", title=None, body=None, tsize=12,
            bsize=10.5, align="center", lw=1.1, radius=1.4, title_color=INK,
            body_color=INK2, z=2, fill=None, dashed=False, pad_top=None,
            line_gap=1.0):
        fc, ec = TINT[tint]
        patch = FancyBboxPatch((x, y), w, h,
                               boxstyle=f"round,pad=0,rounding_size={radius}",
                               fc=fill or fc, ec=ec, lw=lw, zorder=z,
                               linestyle=(0, (3, 2)) if dashed else "solid")
        self.ax.add_patch(patch)
        cx = x + w / 2 if align == "center" else x + 1.2
        ha = "center" if align == "center" else "left"
        if title and body:
            top = y + h - (pad_top if pad_top is not None else 1.0)
            self.ax.text(cx, top, title, ha=ha, va="top", fontsize=tsize,
                         fontweight="semibold", color=title_color, zorder=z + 1,
                         linespacing=1.15)
            n_title = title.count("\n") + 1
            self.ax.text(cx, top - n_title * tsize * 0.165 - 0.9 * line_gap, body,
                         ha=ha, va="top", fontsize=bsize, color=body_color,
                         zorder=z + 1, linespacing=1.32)
        elif title:
            self.ax.text(cx, y + h / 2, title, ha=ha, va="center", fontsize=tsize,
                         fontweight="semibold", color=title_color, zorder=z + 1,
                         linespacing=1.2)
        elif body:
            self.ax.text(cx, y + h / 2, body, ha=ha, va="center", fontsize=bsize,
                         color=body_color, zorder=z + 1, linespacing=1.32)
        return patch

    def text(self, x, y, s, size=10.5, color=INK2, ha="center", va="center",
             weight="normal", z=5, **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va,
                            fontweight=weight, zorder=z, **kw)

    def arrow(self, p0, p1, color="#555555", lw=1.4, style="-|>", ms=13, rad=0.0,
              z=3, shrink=0.0, ls="solid"):
        a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                            color=color, lw=lw, zorder=z,
                            connectionstyle=f"arc3,rad={rad}",
                            shrinkA=shrink, shrinkB=shrink, linestyle=ls)
        self.ax.add_patch(a)
        return a

    def path_arrow(self, pts, color="#555555", lw=1.4, ms=13, z=3):
        """Orthogonal poly-line ending in an arrow head."""
        xs, ys = zip(*pts)
        self.ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color=color, lw=lw,
                     zorder=z, solid_capstyle="butt")
        self.arrow(pts[-2], pts[-1], color=color, lw=lw, ms=ms, z=z)

    def diamond(self, cx, cy, w, h, text, tint="yellow", size=10.5):
        fc, ec = TINT[tint]
        poly = Polygon([(cx - w / 2, cy), (cx, cy + h / 2), (cx + w / 2, cy),
                        (cx, cy - h / 2)], closed=True, fc=fc, ec=ec, lw=1.1,
                       zorder=2)
        self.ax.add_patch(poly)
        self.text(cx, cy, text, size=size, color=INK, z=4)

    def pill(self, x, y, w, h, text, fc, tc="white", size=10, weight="semibold"):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={h/2}",
                           fc=fc, ec="none", zorder=4)
        self.ax.add_patch(p)
        self.text(x + w / 2, y + h / 2, text, size=size, color=tc, weight=weight, z=5)


# --------------------------------------------------------------------------
# Values reported in arXiv:2609.34904 (units: 1e-3 nats per call unless noted)
# --------------------------------------------------------------------------
PAPER = {
    # Table 2 / Table 12: ogbn-arxiv final audit, 2,048 calls
    "table12": [
        # (group, label, gain, lo, hi, N_zeta, u %, latency x)
        ("RTT", "RTT (registered, $H^+=25\\zeta$)", 6.5, 6.3, 6.7, 12, 0.95, 1.42),
        ("RTT", "RTT + corrector on unused budget", 6.7, 6.5, 7.0, 12, 0.95, 1.49),
        ("RTT", "RTT at tolerance point ($H^+=\\zeta$)", 2.0, 2.0, 2.1, 0, 0.0, 1.42),
        ("Corrector", "One-pass corrector, 2-hop head + rows", 5.6, 5.4, 5.8, 14, 1.07, 1.25),
        ("Corrector", "One-pass corrector, 4-hop head + rows", 5.3, 5.1, 5.6, 14, 1.07, None),
        ("Corrector", "One-pass corrector, 2-hop head", 5.1, 4.8, 5.3, 14, 1.07, 1.07),
        ("Corrector", "One-pass corrector, 8-hop head + rows", 5.0, 4.8, 5.2, 15, 1.13, None),
        ("Corrector", "One-pass corrector, per-row head", 4.5, 4.3, 4.7, 13, 1.01, 1.02),
        ("Two rollouts", "Floor projection of raw update, allocated", 5.2, 5.0, 5.5, 15, 1.13, 2.18),
        ("Two rollouts", "Adaptive mixing, allocated", 5.1, 4.9, 5.3, 15, 1.13, 2.18),
        ("Two rollouts", "Per-node switch (learn-then-test)", 4.5, 4.3, 4.8, 17, 1.24, None),
        ("Two rollouts", "Floor projection, uniform row budgets", 4.3, 4.1, 4.5, 14, 1.07, None),
        ("Two rollouts", "Mixing $1-e^{-h}$, uniform row budgets", 4.1, 3.9, 4.3, 14, 1.07, None),
        ("Trust region", "Matched TR (same hull and certificate)", 5.8, 5.6, 6.0, 18, 1.30, 1.41),
        ("Trust region", "TR trained end to end", 5.5, 5.2, 5.7, 19, 1.36, None),
        ("Raw update", "Learned update alone, trimmed", 3.9, 3.6, 4.3, 159, 8.81, 2.18),
        ("Weight change", "$D_\\infty$-regularised fine-tuning", 3.4, 3.2, 3.6, 27, 1.81, 1.00),
        ("Weight change", "Incumbent trained on corruptions", 3.4, 3.1, 3.6, 62, 3.73, 1.00),
        ("Weight change", "Regression-aware fine-tuning", 3.1, 2.9, 3.3, None, None, 1.00),
        ("Weight change", "Positive-congruent training", 2.9, 2.7, 3.0, 30, 1.98, 1.00),
        ("Weight change", "KL-to-incumbent fine-tuning", 2.8, 2.6, 3.0, 29, 1.93, 1.00),
        ("Weight change", "Incumbent fine-tuned on same labels", 1.0, 0.9, 1.2, 45, 2.81, 1.00),
    ],
    "oracle_frontier": 10.6,
    # Table 14(a): neighbouring methods (gain, u %, latency)
    "neighbours": [("WiSE-FT", 3.4, 2.15, 1.00), ("LoRA scaling", 3.2, 2.20, 1.00),
                   ("EATA", 2.6, 3.51, 2.10), ("RDumb", 2.2, 2.86, 2.05)],
    # Table 11(a): frontier chain by population
    "table11a": [  # name, U_out, U_reach, U_cert, U_RTT, corrector
        ("Clean", 2.6, 2.1, 1.8, 1.3, 1.5),
        ("Degree shift", 8.9, 7.4, 6.4, 5.3, 4.6),
        ("Real cache", 17.2, 14.6, 12.9, 10.8, 8.6),
        ("Feature noise", 12.6, 10.6, 9.4, 7.7, 6.8),
        ("Edge dropout", 11.8, 10.0, 8.8, 7.4, 6.4),
        ("Mixture (audit)", 10.6, 8.9, 7.9, 6.5, 5.6),
        ("Severe stress", 37.6, 31.8, 28.4, 23.9, 15.8),
    ],
    # Table 11(b): planted partition, miscalibration gamma
    "table11b": {"gamma": [0.1, 0.2, 0.3, 0.4, 0.5],
                 "U_out": [0.21, 0.72, 1.46, 2.31, 3.18],
                 "U_reach": [0.15, 0.53, 1.07, 1.70, 2.35],
                 "U_cert": [0.12, 0.42, 0.86, 1.37, 1.90],
                 "U_RTT": [0.07, 0.29, 0.61, 0.99, 1.40]},
    # Section 4.3 / Figure 3(d): contributions to the mean gain by row group
    "row_groups": [("Near-cancellation rows (7%)", 0.9, 0.1),
                   ("Evidence beyond two hops (22%)", 2.2, 1.1),
                   ("Remaining rows (71%)", 3.4, 4.4)],
    # Table 13: one-swap ablations (alternative, registered 6.50)
    "table13": [("Pricing: symmetric → one-sided", 3.92, 0.83),
                ("Tube: global → interval factors", 4.12, 0.89),
                ("Depths: late eight → efficiency-placed", 4.84, 0.89),
                ("Slopes: probe loss → full loss", 6.16, 1.13),
                ("Placement: spend → certified efficiency", 6.17, 0.95),
                ("Features: mean pooling → support functions", 6.39, 1.01),
                ("Window: envelope only → two branches", 6.45, 0.95),
                ("Per-node budget: none → $H_{\\rm row}$ = 1 nat", 6.69, 0.95),
                ("Radii: per depth → sequential (valid)", 6.86, 1.01)],
    # Table 15: breadth (U_out, RTT, corr, TR, share %, u %, u_node %, verified %, latency, metric)
    "table15": [
        ("ogbn-arxiv · tanh diffusion", "arxiv", 10.6, 6.5, 5.6, 5.8, 61, 0.95, 0.51, 99.37, 1.42, "acc", 75.7, 76.1),
        ("ogbn-arxiv · APPNP", "arxiv", 9.4, 6.0, 5.4, 5.3, 64, 0.89, 0.46, 100.0, 1.22, "acc", 75.5, 75.9),
        ("ogbn-arxiv · GraphSAGE-2", "arxiv", 8.1, 5.2, 5.0, 4.6, 64, 0.83, 0.46, 100.0, 1.52, "acc", 72.1, 72.4),
        ("ogbn-arxiv · GCN-3", "arxiv", 8.4, 5.4, 5.2, 4.8, 64, 0.89, 0.46, 100.0, 1.47, "acc", 71.8, 72.2),
        ("ogbn-arxiv · 2020 cohort", "arxiv", 2.9, 1.9, 1.6, 1.3, 66, 1.18, None, 99.51, 1.42, "acc", 74.1, 74.2),
        ("GOOD-Arxiv degree · GCNII", "shift", 9.7, 5.8, 5.1, 4.9, 60, 1.13, 0.61, 99.22, 1.43, "acc", 63.8, 64.1),
        ("GOOD-Arxiv time · GRAND", "shift", 8.3, 5.2, 4.6, 4.3, 63, 1.18, 0.63, 99.41, 1.47, "acc", 66.7, 67.0),
        ("Twitch · APPNP", "shift", 6.4, 4.2, 3.9, 3.5, 66, 1.13, 0.66, 100.0, 1.20, "AUC", 63.4, 63.8),
        ("Facebook-100 · GCNII", "shift", 5.1, 3.1, 2.9, 2.6, 61, 1.07, 0.71, 99.32, 1.41, "acc", 55.6, 55.8),
        ("Elliptic · GRAND", "shift", 24.6, 16.9, 14.1, 14.3, 69, 1.30, 0.78, 99.12, 1.46, "F1", 47.9, 49.0),
        ("ogbn-products · tanh diffusion", "shift", 10.4, 7.6, 6.9, 6.8, 73, 1.07, 0.61, 99.51, 1.39, "acc", 80.1, 80.5),
        ("ImageNet-C · ResNet-50", "other", 452.0, 214.0, 171.0, 168.0, 47, 1.47, None, 99.07, 1.34, "top-1", 40.1, 45.6),
        ("ACSIncome · residual MLP", "other", 6.2, 3.9, 3.7, 3.4, 63, 1.07, None, 99.90, 1.21, "acc", 80.6, 80.9),
    ],
    # Table 3: eight proposals (raw, raw u %, TR, corrector, RTT, RTT u %, d, d_lo, d_hi, lat RTT, lat 2 rollouts)
    "table3": [
        ("Bank prior + signed attention", 3.9, 8.81, 5.8, 5.6, 6.5, 0.95, 0.9, 0.8, 1.1, 1.42, 2.18),
        ("GPR-GNN adapter", 3.2, 6.99, 5.5, 5.4, 6.2, 0.95, 0.8, 0.6, 1.0, 1.53, 2.29),
        ("Co-GNN adapter", 2.7, 8.19, 5.2, 5.2, 5.9, 1.01, 0.7, 0.5, 0.9, 1.62, 2.38),
        ("AMP adapter", 3.0, 7.67, 5.4, 5.3, 6.0, 1.01, 0.7, 0.5, 0.9, 1.59, 2.35),
        ("GTrans (test-time)", 2.3, 6.00, 4.3, 4.4, 4.9, 0.89, 0.5, 0.3, 0.7, 3.42, 3.19),
        ("Matcha (test-time)", 2.9, 5.21, 4.6, 4.6, 5.2, 0.95, 0.6, 0.4, 0.8, 2.63, 2.39),
        ("Retrained incumbent v2", 2.8, 5.00, 4.7, 4.7, 5.3, 0.95, 0.6, 0.4, 0.8, 2.24, 2.00),
        ("LoRA-16 weight delta", 2.7, 5.48, 4.5, 4.5, 5.1, 1.01, 0.6, 0.4, 0.8, 2.27, 2.03),
    ],
    # Table 17(a): incumbent pass (ms) and latency ratios RTT / 2 rollouts / 2 devices
    "table17a": [
        ("Bank prior + signed attention", 7.5, 1.42, 2.18, 1.18),
        ("GPR-GNN adapter", 12.1, 1.53, 2.29, 1.29),
        ("Co-GNN adapter", 16.0, 1.62, 2.38, 1.38),
        ("AMP adapter", 14.6, 1.59, 2.35, 1.35),
        ("GTrans (test-time)", 91.0, 3.42, 3.19, 2.19),
        ("Matcha (test-time)", 58.0, 2.63, 2.39, 1.39),
        ("Retrained incumbent v2", 41.6, 2.24, 2.00, 1.00),
        ("LoRA-16 weight delta", 43.0, 2.27, 2.03, 1.03),
    ],
    # Table 4: TSA / STEM
    "table4": {"TSA": [8.0, 6.5, 6.0, 6.2, 7.2], "STEM": [8.4, 6.8, 6.3, 6.4, 7.4]},
    # Table 16: ogbg-molpcba AP (reference, TR, RTT, RTT-TR, lo, hi)
    "table16": [("Contractive diffusion", 26.4, 27.8, 28.5, 0.7, 0.4, 1.0),
                ("Centered GIN-style", 27.3, 28.2, 28.4, 0.2, 0.0, 0.4),
                ("GIN-style (deployed)", 27.7, 28.2, 28.6, 0.4, 0.1, 0.7),
                ("GIN-style + virtual node", 28.4, 28.8, 29.2, 0.4, 0.2, 0.6)],
    # Table 14(b): collapse stream (mean damage, regressing calls %)
    "table14b": [("GTrans, raw", 38.0, 31.0), ("EATA", 9.1, 12.4), ("RDumb", 5.2, 8.9),
                 ("GTrans, RTT-gated", 0.4, 1.3)],
    # Table 9(a) release ledger and 9(b) statements
    "ledger": {"N": 2048, "first_pass": 2035, "failed": 13, "fail_damage": 2,
               "fail_row": 4, "fail_descent": 7, "recertified": 6, "fallback": 7},
    "statements": [  # name, events, N
        ("Mixture: damage > ζ", 12, 2048), ("Accuracy drop > 0.1 pt", 21, 2048),
        ("Negative flips > 1%", 9, 2048), ("Clean: damage > ζ", 8, 4096),
        ("Degree: damage > ζ", 25, 4096), ("Cache: damage > ζ", 35, 4096),
        ("Noise: damage > ζ", 29, 4096), ("Dropout: damage > ζ", 27, 4096),
        ("Severe stress: damage > ζ", 41, 4096)],
    # Table 10
    "table10a": [("Registered bets (tuned to N)", 0.295), ("Horizon-free sequence", 0.316),
                 ("Hedged capital (δ/2)", 0.328), ("Approximate Kelly", 0.352),
                 ("Gaussian first-order width", 0.304),
                 ("Normal interval (not finite-sample valid)", 0.204)],
    "table10b": [("RTT", 16, 1.18, 1.9, True), ("One-pass corrector", 17, 1.24, 1.6, True),
                 ("Matched TR", 24, 1.64, 1.3, True), ("KL-to-incumbent FT", 38, 2.43, 0.9, False)],
    "table10c": {"rho": [0, 0.001, 0.002, 0.004, 0.008, 0.016],
                 "cert": [6.05, 5.87, 5.77, 5.57, 5.37, 4.97]},
    # Table 8: training cost per episode (forward, backward passes)
    "table8": [("Policy pass", 1.18, 0.0), ("Counterfactual tails (16)", 3.75, 3.75),
               ("Field, covariance and posterior heads", 0.04, 0.05),
               ("Implicit differentiation (KKT, 16)", 0.0, 0.03)],
    # Table 17(b): compute ledger (episodes, device-hours)
    "table17b": [
        ("Development half, 2019 (25 configurations)", 51200, 8.8),
        ("Proposal, field and covariance heads (≤2017)", 6144, 6.9),
        ("Breadth: families, shifts, molecules, non-graph", 30720, 5.8),
        ("Final audit, 2019 final half", 26624, 4.6),
        ("Sequential calibration (2018)", 32768, 3.1),
        ("One-pass correctors, matched effort (≤2017)", 6144, 2.8),
        ("Joint selection, 5 members (2018)", 20480, 2.1),
        ("Adapters of external proposals (≤2017)", 3072, 1.4),
        ("Stress, invariance and checker tests", 6144, 0.6),
        ("Efficiency placement replay (≤2017)", 2048, 0.5),
        ("Service streams, drifted (20 × 600)", 12000, 0.4),
        ("Collapse streams (20 × 600)", 12000, 0.4),
        ("Service streams, clean (20 × 600)", 12000, 0.4),
        ("Incumbent temperature (2018)", 0, 0.3),
        ("Transfer, reserved 2020 cohort", 2048, 0.3),
        ("Held-out family audit and re-audit", 5120, 0.3),
        ("Per-node audit", 2, 0.0),
    ],
    # Table 7 / Section 4.1: registered configuration
    "params": {"H_plus": 0.05, "zeta": 0.002, "H_row": 1.0, "delta": 0.05,
               "p_star": 2.0, "delta_cov": 0.1, "K": 8, "b": 4, "n_r": 512,
               "W2": 1.60, "L_global": 1.386, "Gamma": 5.21, "L_int": 1.107,
               "L_gate": 1.206, "Pi_max": 20.0, "T": 32},
}


def cp_upper(k, n, level=0.95):
    """One-sided Clopper-Pearson upper bound (Eq. 21)."""
    return 1.0 if k >= n else float(beta_dist.ppf(level, k + 1, n - k))


# --------------------------------------------------------------------------
# fig00: at a glance
# --------------------------------------------------------------------------
def _toy_paths():
    """Schematic one-dimensional picture of an RTT call (illustrative only)."""
    xs = np.arange(0, 33)
    inc = 5.2 + 1.25 * np.sin(xs / 5.2) - 0.035 * xs
    steps = {17: 0.30, 20: 0.26, 23: 0.22, 26: 0.24, 28: 0.16, 30: 0.12, 31: 0.08}
    kappa = 1.03
    exe = inc.copy()
    pre = {}
    for j in range(16, 32):
        nxt = inc[j + 1] + kappa * (exe[j] - inc[j])
        pre[j] = nxt
        exe[j + 1] = nxt + steps.get(j, 0.0)
    r = np.zeros_like(xs, dtype=float)
    for j in range(16, 32):
        r[j + 1] = kappa * r[j] + steps.get(j, 0.0)
    tails = {}
    for j in steps:
        y = [pre[j]]
        for k in range(j + 1, 32):
            y.append(inc[k + 1] + kappa * (y[-1] - inc[k]))
        tails[j] = (np.arange(j + 1, 33), np.array(y))
    return xs, inc, exe, r, steps, pre, tails


def fig00_hero():
    fig = plt.figure(figsize=(WIDTH, 5.3))
    ax = fig.add_axes([0.012, 0.085, 0.585, 0.80])
    ax.set_xlim(-0.5, 47)
    ax.set_ylim(1.2, 9.4)
    ax.axis("off")
    xs, inc, exe, r, steps, pre, tails = _toy_paths()

    ax.add_patch(Rectangle((0, 1.6), 16, 7.0, fc="#f4f4f4", ec="none", zorder=0))
    ax.add_patch(Rectangle((16, 1.6), 16, 7.0, fc="#eef5fe", ec="none", zorder=0))
    ax.text(8, 8.95, "frozen depths 0–15", ha="center", fontsize=10.5, color=INK2)
    ax.text(24, 8.95, "open depths 16–31", ha="center", fontsize=10.5, color=BLUE_RAMP[600],
            fontweight="semibold")
    for j in range(0, 33, 4):
        ax.text(j, 1.25, str(j), ha="center", fontsize=9.5, color=INK3)

    sel = xs >= 16
    ax.fill_between(xs[sel], exe[sel] - r[sel], exe[sel] + r[sel], color=BLUE_RAMP[150],
                    alpha=0.55, lw=0, zorder=1)
    for j, (tx, ty) in tails.items():
        ax.plot(np.r_[j + 1, tx[1:]], ty, color=INC, lw=0.9, alpha=0.75, zorder=2)
    ax.plot(xs, inc, color=INC, lw=2.2, zorder=3)
    ax.plot(xs[:17], exe[:17], color=INC, lw=2.2, zorder=3)
    # executed path: segments between steps, with vertical jumps
    for j in range(16, 32):
        ax.plot([j, j + 1], [exe[j], pre[j]], color=BLUE, lw=2.4, zorder=4)
        if j in steps:
            ax.add_patch(FancyArrowPatch((j + 1, pre[j]), (j + 1, exe[j + 1]),
                                         arrowstyle="-|>", mutation_scale=9, color=ORANGE,
                                         lw=1.8, zorder=5, shrinkA=0, shrinkB=0))
    ax.plot([32], [exe[32]], "o", ms=7, color=BLUE, mec="white", mew=1.8, zorder=6)
    ax.plot([32], [inc[32]], "o", ms=7, color=INC, mec="white", mew=1.8, zorder=6)

    # annotations
    ax.annotate("admitted step $v_\\ell$\n(learned proposal, priced)", xy=(18, exe[18] + 0.06),
                xytext=(9.0, 7.45), fontsize=10, color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8,
                                connectionstyle="arc3,rad=-0.2"))
    ax.annotate("tube $r_j$ encloses every\nincumbent continuation",
                xy=(27.0, exe[27] + 0.75 * r[27]), xytext=(23.5, 8.05), fontsize=10,
                color=INK, ha="center", arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8))
    ax.annotate("reference tails\n(incumbent only)", xy=(29.0, tails[23][1][5]),
                xytext=(22.6, 2.35), fontsize=10, color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8,
                                connectionstyle="arc3,rad=0.2"))
    ax.text(3.0, inc[3] + 0.55, "incumbent", fontsize=10.5, color=INC, fontweight="semibold")
    ax.text(31.2, exe[32] + r[32] + 0.25, "executed", fontsize=10.5, color=BLUE,
            fontweight="semibold", ha="right")
    ax.text(32.8, 1.25, "depth ℓ", ha="left", fontsize=9.5, color=INK3)

    # checker gate and outcomes
    gate = FancyBboxPatch((33.2, 3.7), 5.9, 3.3, boxstyle="round,pad=0,rounding_size=0.5",
                          fc=TINT["violet"][0], ec=VIOLET, lw=1.3, zorder=4)
    ax.add_patch(gate)
    ax.text(36.15, 6.35, "checker", ha="center", fontsize=11, fontweight="semibold",
            color=INK, zorder=6)
    ax.text(36.15, 5.0, "recomputes\ntube, charges\nand descent", ha="center", va="center",
            fontsize=9, color=INK2, linespacing=1.25, zorder=6)
    ax.add_patch(FancyArrowPatch((32.2, exe[32]), (33.2, 5.5), arrowstyle="-|>",
                                 mutation_scale=11, color="#555555", lw=1.3, zorder=5))
    ax.add_patch(FancyArrowPatch((39.1, 6.4), (40.4, 7.35), arrowstyle="-|>",
                                 mutation_scale=12, color=BLUE, lw=1.8, zorder=5))
    ax.add_patch(FancyArrowPatch((39.1, 4.3), (40.4, 3.35), arrowstyle="-|>",
                                 mutation_scale=12, color=INC, lw=1.8, zorder=5))
    ax.text(40.6, 7.6, "release $p^{\\pi}$", fontsize=11, fontweight="semibold", color=INK,
            va="center")
    ax.text(40.6, 6.95, "R1 / R2", fontsize=9.5, color=INK2, va="center")
    ax.text(40.6, 3.2, "fallback $p^{r}$", fontsize=11, fontweight="semibold", color=INK,
            va="center")
    ax.text(40.6, 2.55, "F: whole call", fontsize=9.5, color=INK2, va="center")

    # stat tiles
    tiles = [
        ("Mean gain per call", "6.5×10⁻³ nats", "+0.9×10⁻³ over the strongest\none-pass corrector (5.6)"),
        ("Call regression-rate bound", "0.95%", "12 of 2,048 calls had damage > ζ;\none-sided 95% Clopper–Pearson"),
        ("Negative-flip bound", "0.51%", "reserved nodes, 95%\nhypergeometric bound"),
        ("Share of oracle frontier", "61%", "6.5 of 10.6 estimated with a\ncross-fitted posterior"),
        ("Latency", "1.42×", "one incumbent pass = 1;\ntwo sequential rollouts = 2.18×"),
        ("Released on first pass", "99.37%", "6 re-certified, 7 whole-call\nfallbacks among 2,048 calls"),
    ]
    tx = fig.add_axes([0.605, 0.075, 0.388, 0.81])
    tx.set_xlim(0, 2)
    tx.set_ylim(0, 3)
    tx.axis("off")
    for k, (label, value, note) in enumerate(tiles):
        c, rr = k % 2, 2 - k // 2
        x0, y0 = c + 0.03, rr + 0.04
        tx.add_patch(FancyBboxPatch((x0, y0), 0.94, 0.9, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="#fafbfd", ec="#e3e6ea", lw=1.0,
                                    transform=tx.transData, mutation_aspect=0.5))
        tx.text(x0 + 0.06, y0 + 0.78, label, fontsize=10.5, color=INK2, va="center")
        tx.text(x0 + 0.06, y0 + 0.52, value, fontsize=21, fontweight="semibold", color=INK,
                va="center")
        tx.text(x0 + 0.06, y0 + 0.2, note, fontsize=9.0, color=INK2, va="center",
                linespacing=1.25)
    fig.text(0.605, 0.935, "Reported on the ogbn-arxiv final audit (2,048 calls)",
             fontsize=12.5, fontweight="semibold", color=INK)
    fig.text(0.012, 0.935, "One call through RTT (schematic)", fontsize=12.5,
             fontweight="semibold", color=INK)
    source_note(fig, "Right: values reported in arXiv:2609.34904 (Tables 2, 9, 11, 17); "
                     "this repository does not regenerate them. Left: illustration.")
    save(fig, "fig00_hero")



# --------------------------------------------------------------------------
# fig01: architecture
# --------------------------------------------------------------------------
def fig01_architecture():
    d = Diagram(height=7.85)
    ax = d.ax
    d.text(1.0, 75.6, "(a)  Where RTT acts inside the frozen incumbent", size=13,
           color=INK, ha="left", weight="semibold")

    # equations strip
    d.box(1.0, 59.1, 128.0, 12.6, "white", None, None, lw=0.9)
    rows = [("incumbent step", "$F_\\ell(H)=\\alpha H_0+(1-\\alpha)\\,[(1-\\tau)H+\\tau\\tanh(PHW)]$,"
             "   T = 32,  α = 0.1,  τ = 0.9,  $\\|W\\|_2=1.6$;  readout $z=H_TA+b$"),
            ("open depth", "$H_{\\ell+1}=\\bar H_{\\ell+1}+v_\\ell$ with $\\bar H_{\\ell+1}=F_\\ell(H_\\ell)$;"
             "  global one-step factor $(1-\\alpha)(1-\\tau+\\tau\\|W\\|_2)=1.386>1$,"
             " so prices use tube-wide interval factors"),
            ("served output", "$p^{s}=p^{\\pi}$ when the checker passes (R1, R2);"
             "  otherwise $p^{s}=p^{r}$ for the whole call (F).  No admitted step: $p^{s}=p^{r}$ exactly")]
    for k, (lab, txt) in enumerate(rows):
        yy = 68.2 - k * 3.9
        d.text(2.8, yy, lab, size=10.2, color=INK, ha="left", weight="semibold")
        d.text(19.5, yy, txt, size=10.2, color=INK2, ha="left")

    # input, encoder, ribbon, readout, output
    yr, ch = 38.1, 9.0
    d.box(1.0, yr - 2.0, 12.5, ch + 4.0, "grey", "Input call",
          "features $X$,\ngraph $P$,\nrow weights $w_i$", tsize=10.8, bsize=9.4)
    d.box(15.5, yr, 8.5, ch, "grey", "$H_0=\\mathrm{Enc}(X)$", tsize=10)
    x0, cw = 26.0, 2.25
    zone_fill = lambda j: ("#efefef" if j < 16 else BLUE_RAMP[150] if j < 28
                           else BLUE_RAMP[300] if j < 31 else BLUE_RAMP[500])
    for j in range(32):
        ax.add_patch(Rectangle((x0 + j * cw + 0.12, yr), cw - 0.24, ch, fc=zone_fill(j),
                               ec="none", zorder=2))
    for j in (0, 8, 16, 24, 28, 31):
        d.text(x0 + (j + 0.5) * cw, yr - 1.7, str(j), size=9.5, color=INK3)
    d.text(x0 - 0.6, yr - 1.7, "ℓ", size=9.5, color=INK3, ha="right")
    xe = x0 + 32 * cw
    d.box(xe + 2.0, yr, 12.0, ch, "grey", "readout", "$z=H_TA+b$", tsize=10.5, bsize=9.6)
    d.box(xe + 16.0, yr - 2.0, 14.0, ch + 4.0, "blue", "served $p^{s}$",
          "$p^{\\pi}$ (R1, R2)\nor $p^{r}$ (F)", tsize=10.8, bsize=9.6)
    ym = yr + ch / 2
    for p0, p1 in [((13.5, ym), (15.5, ym)), ((24.0, ym), (x0, ym)),
                   ((xe, ym), (xe + 2.0, ym)), ((xe + 14.0, ym), (xe + 16.0, ym))]:
        d.arrow(p0, p1, lw=1.2, ms=10)

    def bracket(j0, j1, label, sub, lx, ly, lead=False):
        yb_ = yr + ch + 1.0
        xa, xb = x0 + j0 * cw + 0.3, x0 + (j1 + 1) * cw - 0.3
        ax.plot([xa, xa, xb, xb], [yb_ - 0.7, yb_, yb_, yb_ - 0.7], color=INK3, lw=0.9, zorder=3)
        if lead:
            ax.plot([(xa + xb) / 2, lx], [yb_, ly - 0.5], color=INK3, lw=0.8, zorder=3)
        d.text(lx, ly + 2.5, label, size=10.2, color=INK, weight="semibold", va="bottom")
        d.text(lx, ly, sub, size=9.7, color=INK2, va="bottom")

    bracket(0, 15, "frozen depths 0–15", "incumbent transitions only", x0 + 8 * cw, 48.8)
    bracket(16, 27, "contract depths 16–27",
            "price $\\sigma_\\ell(v)=\\Sigma_i\\,\\Lambda_{\\ell+1,i}\\|v_i\\|$", x0 + 22 * cw, 48.8)
    bracket(28, 30, "window 28–30", "price $\\min(\\sigma_\\ell,\\mathrm{env}^+_\\ell)$, two branches",
            x0 + 27.0 * cw, 53.8, lead=True)
    bracket(31, 31, "terminal 31", "exact all-label price $C^+$", xe + 12.0, 48.8, lead=True)

    # (b) admission pipeline
    d.text(1.0, 32.6, "(b)  Admission at one open depth ℓ", size=13, color=INK, ha="left",
           weight="semibold")
    w, gap, yb, hb = 23.6, 2.5, 2.0, 24.0
    steps = [
        ("orange", "1  Learned proposal",
         "two candidate moves per row,\nrelative to $\\bar H_{\\ell+1}$:\n\n• bank prior: state-conditioned\n   mix of 16 learned vectors\n• signed one-hop attention\n   over the call graph"),
        ("orange", "2  Trim → candidate hull",
         "norm trim, learned node weight\nand row allowance $\\rho_{\\ell,i}$ (Eq. 13)\n\n$K=8$ role blocks share\ncoefficients $t_{km}\\geq 0$,\n$\\Sigma_m t_{km}\\leq\\bar c_{\\ell k}$\n\nstep $v=D_\\ell t$,  $D_\\ell=Q_\\ell\\Theta_\\ell$"),
        ("blue", "3  Support features",
         "$s_{ij}=\\max\\{0,\\,\\max_m\\langle u_j,d_i^{(m)}\\rangle\\}$\nfor 2 × 16 fixed probes $u_j$\n\nunchanged when candidates are\nduplicated, permuted or added\ninside the post-trim hull\n(Lemma 3)"),
        ("blue", "4  Slope and uncertainty",
         "field head: slope $\\hat a_x$\ncovariance head: $\\hat\\Sigma_x$\n\nradius $\\kappa_\\ell$: sequential\nconformal order statistic,\n512 episodes per depth\n(Lemma 6)"),
        ("blue", "5  Priced robust step",
         "minimise over the hull\n$\\Phi_\\ell(x)=\\hat a_x^{\\top}x+\\kappa_\\ell\\|\\hat\\Sigma_x^{1/2}x\\|$\n$+\\,[(1+\\rho_D)\\|v\\|_\\Xi^2+\\rho_x\\|v\\|^2]/2\\omega$\n\nsubject to price$_\\ell(v)\\leq\\mathcal{B}$,\nthe remaining call budget\n\n$v_\\ell=Q_\\ell x^{\\star}$, or zero"),
    ]
    for k, (tint, title, body) in enumerate(steps):
        x = 1.0 + k * (w + gap)
        d.box(x, yb, w, hb, tint, title, body, tsize=11, bsize=9.6, align="left", pad_top=1.4)
        if k < 4:
            d.arrow((x + w + 0.1, yb + hb / 2), (x + w + gap - 0.1, yb + hb / 2), lw=1.3, ms=10)
    # links between (a) and (b)
    xl = x0 + 19.5 * cw
    xr = x0 + 21.5 * cw
    yl = 28.6
    d.path_arrow([(xl, yr - 0.2), (xl, yl), (12.8, yl), (12.8, yb + hb + 0.1)],
                 color=INK2, lw=1.1, ms=10)
    d.text(xl - 1.0, yl + 1.5, "pre-step state $\\bar H_{\\ell+1}=F_\\ell(H_\\ell)$", size=9.6,
           ha="right")
    x5 = 1.0 + 4 * (w + gap) + w / 2
    d.path_arrow([(x5, yb + hb + 0.1), (x5, yl), (xr, yl), (xr, yr - 0.2)],
                 color=BLUE, lw=1.3, ms=11)
    d.text(xr + 1.0, yl + 1.5,
           "admitted $v_\\ell$;  budget $\\mathcal{B}\\leftarrow\\mathcal{B}-$price$_\\ell(v_\\ell)$",
           size=9.6, ha="left", color=BLUE_RAMP[600])
    save(d.fig, "fig01_architecture")



# --------------------------------------------------------------------------
# fig02: Algorithm 1
# --------------------------------------------------------------------------
def fig02_algorithm():
    d = Diagram(height=9.9)
    L = dict(tsize=10.8, bsize=9.8)
    d.text(1.0, 96.6, "(a)  Per-depth loop over ℓ = 0, …, T − 1", size=13, color=INK,
           ha="left", weight="semibold")
    cx = 22.0
    d.box(5, 86.0, 34, 7.5, "grey", "Start of a call",
          "input $X$, graph $P$, $n_q=4{,}096$ scored rows", **L)
    d.box(5, 76.5, 34, 7.5, "grey", "Initialise",
          "budget $\\mathcal{B}\\leftarrow H^{+}=0.05$ nats,  ℓ ← 0", **L)
    d.box(5, 67.0, 34, 7.5, "grey", "Incumbent transition",
          "$\\bar H_{\\ell+1}=F_\\ell(H_\\ell)$,   $v_\\ell\\leftarrow 0$", **L)
    d.diamond(cx, 58.5, 31, 10, "ℓ in open depths 16–31\nand $\\mathcal{B}>0$ ?", size=10.2)
    d.box(5, 41.5, 34, 7.5, "grey", "Advance",
          "$H_{\\ell+1}=\\bar H_{\\ell+1}+v_\\ell$,   ℓ ← ℓ + 1", **L)
    for y0, y1 in [(86.0, 84.0), (76.5, 74.5), (67.0, 63.5), (53.5, 49.0)]:
        d.arrow((cx, y0), (cx, y1), lw=1.2, ms=10)
    d.text(cx + 1.2, 51.2, "no", size=9.8, ha="left")
    d.path_arrow([(5, 45.25), (2.6, 45.25), (2.6, 70.75), (5, 70.75)], lw=1.1, ms=9)
    d.text(1.6, 58.0, "ℓ < T", size=9.8, rotation=90)

    # admission block
    d.box(44, 52.0, 84.5, 41.5, "blue", None, None, lw=1.0, fill="#f5f9ff")
    d.text(46.0, 90.4, "Admission at an open depth ℓ", size=11.5, color=INK, ha="left",
           weight="semibold")
    d.text(46.0, 86.6, "build candidates:  trim → hull $D_\\ell=Q_\\ell\\Theta_\\ell$ → support "
           "features → slope $\\hat a_x$, covariance $\\hat\\Sigma_x$, radius $\\kappa_\\ell$",
           size=9.9, ha="left")
    subs = [
        ("contract depths 16–27",
         "price $\\sigma_\\ell(v)=\\Sigma_i\\,\\Lambda_{\\ell+1,i}\\|v_i\\|$\n\nscreen out role blocks whose\nslopes are all non-negative;\nbisection on the multiplier\n(Lemma 5)"),
        ("window depths 28–30",
         "price $\\min(\\sigma_\\ell,\\mathrm{env}^+_\\ell)$ (Eq. 10)\n\nthe union of two convex sets:\nsolve each branch separately,\nkeep the better feasible step\n(Lemma 4)"),
        ("terminal depth 31",
         "exact all-label price $C^+$\n(Eq. 11)\n\nminimise $\\Phi_\\ell$ subject to\n$C^+\\leq\\mathcal{B}$; the KL remainder\nreplaces the quadratic term"),
    ]
    ws, g = 25.6, 2.0
    for k, (t, body) in enumerate(subs):
        d.box(46.0 + k * (ws + g), 63.5, ws, 19.8, "white", t, body, tsize=10.4, bsize=9.6,
              align="left", pad_top=1.3)
    d.text(46.0, 57.6, "$v_\\ell=Q_\\ell x^{\\star}$ (zero if no feasible descent);   "
           "$\\mathcal{B}\\leftarrow\\mathcal{B}-\\mathrm{price}_\\ell(v_\\ell)$;   "
           "cache $H_{\\ell_0}$ at the first nonzero step", size=9.9, ha="left", color=INK)
    d.arrow((cx + 15.5, 58.5), (44, 58.5), lw=1.3, ms=10, color=BLUE)
    d.text(41.0, 60.0, "yes", size=9.8)
    d.path_arrow([(86, 52.0), (86, 45.25), (39, 45.25)], color=BLUE, lw=1.3, ms=10)

    # (b) certification and release
    d.text(30.0, 38.4, "(b)  Certification and release at the end of the call", size=13,
           color=INK, ha="left", weight="semibold")
    d.arrow((cx, 41.5), (cx, 32.0), lw=1.2, ms=10)
    d.text(cx - 1.2, 36.8, "ℓ = T", size=9.8, ha="right")
    d.box(5, 24.0, 34, 8.0, "grey", "Readout", "$p^{\\pi}=\\mathrm{softmax}(H_TA+b)$", **L)
    d.box(44, 8.0, 33, 28.5, "violet", "Checker",
          "independent, outward-rounded\nrecomputation of the executed\ntrajectory:\n"
          "• forward tube $r_j$, interval factors\n• backward contracts $\\Lambda_j,\\ \\Xi_j$\n"
          "• charges, certified descent $\\Phi^{\\rm cert}_\\ell$\n\n"
          "P1  $\\Sigma_\\ell\\,$charge$_\\ell\\leq H^{+}$\n"
          "P2  $\\Gamma_\\Delta r_{T,i}\\leq H_{\\rm row}$, every scored row\n"
          "P3  $\\Phi^{\\rm cert}_\\ell\\leq 0$ at accepted depths",
          tsize=11, bsize=9.6, align="left", pad_top=1.3)
    d.arrow((39, 28.0), (44, 28.0), lw=1.2, ms=10)
    d.diamond(86.0, 29.0, 14, 9, "P1–P3\nhold?", size=10)
    d.arrow((77, 29.0), (79, 29.0), lw=1.2, ms=10)
    d.box(99, 25.0, 29.5, 8.0, "blue", "R1  release $p^{\\pi}$",
          "2,035 of 2,048 calls · 99.37%", tsize=10.8, bsize=9.6)
    d.arrow((93, 29.0), (99, 29.0), lw=1.3, ms=10, color=BLUE)
    d.text(96.0, 30.4, "yes", size=9.6)
    d.box(78, 12.5, 16, 8.0, "yellow", "re-check with\ntighter row factors", tsize=9.8)
    d.arrow((86, 24.5), (86, 20.5), lw=1.2, ms=10)
    d.text(87.2, 22.7, "no: 13 calls (0.63%) · damage 2 · row 4 · descent 7", size=9.4,
           ha="left", color=INK)
    d.box(99, 12.5, 29.5, 8.0, "blue", "R2  release $p^{\\pi}$ after re-check",
          "6 calls · 0.29%", tsize=10.8, bsize=9.6)
    d.arrow((94, 16.5), (99, 16.5), lw=1.3, ms=10, color=BLUE)
    d.text(96.5, 17.9, "pass", size=9.4)
    d.box(99, 1.0, 29.5, 9.0, "grey", "F  serve $p^{r}$ for the whole call",
          "incumbent tail from the cached $H_{\\ell_0}$\n7 calls · 0.34%", tsize=10.8, bsize=9.4)
    d.path_arrow([(86, 12.5), (86, 5.5), (99, 5.5)], lw=1.2, ms=10)
    d.text(87.2, 7.0, "fails", size=9.4, ha="left")
    d.text(1.0, 1.0, "Counts: final audit of\n2,048 calls, Table 9(a)\nof arXiv:2609.34904",
           size=9.2, color=INK3, ha="left", va="bottom")
    save(d.fig, "fig02_algorithm")


# --------------------------------------------------------------------------
# fig04: prices and admissible depths (computed)
# --------------------------------------------------------------------------
def _two_branch_example(n=700):
    t1, t2 = np.meshgrid(np.linspace(0, 3.2, n), np.linspace(0, 3.2, n))
    hull = (t1 + t2) <= 3.0
    sigma = 0.80 * t1 + 0.30 * t2
    lin = np.maximum.reduce([0.24 * t1 + 0.50 * t2, 0.10 * t1 + 0.62 * t2,
                             0.30 * t1 + 0.22 * t2])
    env = lin + 0.5 * (0.05 * t1 ** 2 + 0.10 * t2 ** 2)
    a = np.array([-0.62, -0.50])
    quad = 0.5 * 0.55 * (0.30 * t1 ** 2 + 0.2 * t1 * t2 + 0.30 * t2 ** 2)
    phi = a[0] * t1 + a[1] * t2 + 0.22 * np.sqrt(0.5 * t1 ** 2 + 0.8 * t2 ** 2) + quad
    B = 1.0
    out = {"t1": t1, "t2": t2, "hull": hull, "sigma": sigma, "env": env, "phi": phi, "B": B}
    for key, price in (("s", sigma), ("e", env)):
        feas = hull & (price <= B)
        k = np.argmin(np.where(feas, phi, np.inf))
        out[f"x_{key}"] = (t1.flat[k], t2.flat[k], phi.flat[k])
    return out


def fig04_prices():
    P = PAPER["params"]
    fig = plt.figure(figsize=(WIDTH, 4.9))
    gs = fig.add_gridspec(1, 3, left=0.055, right=0.985, bottom=0.165, top=0.87, wspace=0.32)

    # (a) contract growth and admissible depths
    ax = fig.add_subplot(gs[0])
    depths = np.arange(16, 32)
    T = P["T"]
    for L, col, lab in [(P["L_global"], INC, "global factor 1.386"),
                        (P["L_gate"], MUTE, "gate 1.206 = 20^(1/16)"),
                        (P["L_int"], BLUE, "interval factor 1.107")]:
        ax.plot(depths, L ** (T - depths), color=col, lw=2.2 if col != MUTE else 1.6,
                marker="o", ms=4.5, mec="white", mew=1.0, label=lab)
    ax.axhline(P["Pi_max"], color=INK2, lw=1.0)
    ax.text(31.3, P["Pi_max"] * 1.1, "admissibility cap $\\Pi_{\\max}=20$", fontsize=10,
            color=INK2, va="bottom", ha="right")
    ax.axvspan(15.5, 22.5, color="#f3f3f3", zorder=0)
    ax.text(19.0, 1.25, "not usable\nwith 1.386", ha="center", fontsize=9.6, color=INK2)
    ax.set_yscale("log")
    ax.set_ylim(1, 300)
    ax.set_xlim(15.5, 31.5)
    ax.set_xticks([16, 20, 23, 27, 31])
    ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 200])
    ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100", "200"])
    ax.set_xlabel("open depth ℓ")
    ax.set_ylabel("contract growth $\\Pi_\\ell=\\bar L^{\\,T-\\ell}$")
    grid_y(ax)
    ax.legend(loc="upper right", fontsize=9.6)
    panel_title(ax, "a", "Which depths can be priced")

    # (b) two-branch window solve
    ax = fig.add_subplot(gs[1])
    ex = _two_branch_example()
    t1, t2, hull = ex["t1"], ex["t2"], ex["hull"]
    phi = np.where(hull, ex["phi"], np.nan)
    ax.contour(t1, t2, phi, levels=14, colors=GRID, linewidths=0.9, linestyles="solid", zorder=0)
    sig_ok = hull & (ex["sigma"] <= ex["B"])
    env_ok = hull & (ex["env"] <= ex["B"])
    ax.contourf(t1, t2, sig_ok.astype(float), levels=[0.5, 1.5], colors=[ORANGE], alpha=0.18)
    ax.contourf(t1, t2, env_ok.astype(float), levels=[0.5, 1.5], colors=[AQUA], alpha=0.20)
    ax.contour(t1, t2, sig_ok.astype(float), levels=[0.5], colors=[ORANGE], linewidths=1.6)
    ax.contour(t1, t2, env_ok.astype(float), levels=[0.5], colors=["#00a888"], linewidths=1.6)
    ax.plot([0, 3.0], [3.0, 0], color=INK3, lw=1.0)
    ax.text(2.16, 1.16, "hull cap  $t_1+t_2\\leq\\bar c$", fontsize=9.4, color=INK2, rotation=-45,
            ha="center", va="center", rotation_mode="anchor")
    xs, xe = ex["x_s"], ex["x_e"]
    best, other = (xs, xe) if xs[2] < xe[2] else (xe, xs)
    ax.plot([xs[0], xe[0]], [xs[1], xe[1]], color=INK3, lw=0.9, ls=(0, (2, 2)))
    mid = ((xs[0] + xe[0]) / 2, (xs[1] + xe[1]) / 2)
    ax.plot(*mid, "x", color=RED, ms=7, mew=1.8, zorder=6)
    ax.plot(xs[0], xs[1], "o", ms=8, mfc="white", mec=INK, mew=1.6, zorder=5)
    ax.plot(xe[0], xe[1], "o", ms=9, color=BLUE, mec="white", mew=1.8, zorder=6)
    better = "env" if xe[2] < xs[2] else "σ"
    entries = [("o", dict(mfc="white", mec=INK, mew=1.6, ms=8),
                f"σ-branch optimum, Φ = {xs[2]:.2f}".replace("-", "−")),
               ("o", dict(color=BLUE, mec="white", mew=1.6, ms=9),
                f"env-branch optimum, Φ = {xe[2]:.2f}".replace("-", "−")),
               ("x", dict(color=RED, ms=7, mew=1.8), "midpoint lies in neither set")]
    for k, (mk, kw, lab) in enumerate(entries):
        yy = 3.02 - k * 0.27
        ax.plot(1.13, yy, mk, **kw, zorder=6)
        ax.text(1.27, yy, lab, fontsize=9.3, color=INK, va="center")
    ax.text(1.27, 3.02 - 3 * 0.27, f"the {better}-branch step is kept", fontsize=9.3,
            color=BLUE_RAMP[600], va="center", fontweight="semibold")
    ax.text(0.08, 3.0, "$\\sigma_\\ell\\leq\\mathcal{B}$", fontsize=10.5, color=INK)
    ax.text(1.32, 0.08, "$\\mathrm{env}^+_\\ell\\leq\\mathcal{B}$", fontsize=10.5, color=INK)
    ax.set_xlim(0, 3.2)
    ax.set_ylim(0, 3.2)
    ax.set_xlabel("coefficient $t_1$ (candidate 1)")
    ax.set_ylabel("coefficient $t_2$ (candidate 2)")
    ax.set_aspect("equal")
    ax.set_anchor("N")
    panel_title(ax, "b", "Window depths: two convex branches")

    # (c) one-sided versus symmetric price
    ax = fig.add_subplot(gs[2])
    z = np.array([1.6, 0.4, -0.6])
    dz = np.array([-1.0, 0.9, 0.1])
    sgrid = np.linspace(0, 1.6, 400)
    lse = lambda v: np.log(np.exp(v - v.max()).sum()) + v.max()
    logp = z - lse(z)
    rows = np.array([(z + t * dz) - lse(z + t * dz) for t in sgrid])
    inc = logp[None, :] - rows            # loss increase for each label
    one_sided = inc.max(axis=1)            # = D_inf(p || p_t) = exact C+
    reverse = (-inc).max(axis=1)           # = D_inf(p_t || p)
    sym = np.maximum(one_sided, reverse)
    for c, lab in enumerate(["label 1", "label 2", "label 3"]):
        ax.plot(sgrid, inc[:, c], color=MUTE, lw=1.1)
        ax.text(1.62, inc[-1, c], lab, fontsize=9.2, color=INK2, va="center", ha="left")
    ax.plot(sgrid, sym, color=ORANGE, lw=2.2, label="symmetric price")
    ax.plot(sgrid, one_sided, color=BLUE, lw=2.4, label="one-sided price $C^+$")
    Bc = 0.6
    ax.axhline(Bc, color=INK2, lw=1.0)
    s1 = sgrid[np.argmax(one_sided > Bc)]
    s2 = sgrid[np.argmax(sym > Bc)]
    for sv, col in [(s1, BLUE), (s2, ORANGE)]:
        ax.plot([sv, sv], [-1.5, Bc], color=col, lw=1.0)
        ax.plot(sv, Bc, "o", color=col, ms=6.5, mec="white", mew=1.5, zorder=5)
    ax.text(0.03, Bc + 0.06, "budget", fontsize=9.6, color=INK2)
    ax.annotate("", xy=(s1, -1.25), xytext=(s2, -1.25),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=10))
    ax.text((s1 + s2) / 2, -1.12, f"{s1 / s2:.1f}× larger step", fontsize=9.6, color=INK,
            ha="center", va="bottom")
    ax.axhline(0, color=AXIS, lw=0.9)
    ax.set_xlim(0, 1.9)
    ax.set_ylim(-1.5, 2.0)
    ax.set_xticks([0, 0.4, 0.8, 1.2, 1.6])
    ax.set_xlabel("step scale $s$ along a fixed logit change")
    ax.set_ylabel("loss change (nats)")
    grid_y(ax)
    ax.legend(loc="upper left", fontsize=9.6)
    panel_title(ax, "c", "Only possible damage is charged")
    source_note(fig, "(a) uses the factors reported in Table 7 of arXiv:2609.34904 "
                     "(Π_ℓ = L̄^(T−ℓ), T = 32). (b) and (c) are small examples computed by this "
                     "script.")
    save(fig, "fig04_prices")


# --------------------------------------------------------------------------
# fig03: trajectory tube and telescoping (computed on a toy incumbent)
# --------------------------------------------------------------------------
class ToyDiffusion:
    """Small tanh-diffusion incumbent with the paper's Eq. (5) and settings.

    Four communities, a signed-permutation transport weight scaled to
    spectral norm 1.6 and an encoder with partly saturated units.
    """

    def __init__(self, n=48, d=8, C=4, T=32, alpha=0.1, tau=0.9, wnorm=1.6, seed=7,
                 enc_scale=2.5, k=4, pin=0.35, pout=0.03, noise=0.6, weak=1):
        rng = np.random.default_rng(seed)
        self.n, self.d, self.C, self.T = n, d, C, T
        self.alpha, self.tau = alpha, tau
        comm = np.arange(n) % k
        same = comm[:, None] == comm[None, :]
        A = np.where(same, rng.random((n, n)) < pin, rng.random((n, n)) < pout).astype(float)
        A = np.triu(A, 1)
        A = A + A.T + np.eye(n)
        self.P = A / A.sum(1, keepdims=True)
        perm, sgn = rng.permutation(d), rng.choice([-1.0, 1.0], size=d)
        Wp = np.zeros((d, d))
        Wp[np.arange(d), perm] = sgn
        self.W = wnorm * Wp
        cent = rng.choice([-1.0, 1.0], size=(k, d))
        scale = np.ones(d)
        scale[:weak] = 0.25
        self.H0 = enc_scale * (cent[comm] + noise * rng.normal(size=(n, d))) * scale
        Ar = rng.normal(size=(d, C))
        self.A = 1.4 * Ar / np.linalg.norm(Ar, 2)
        self.b = np.zeros(C)
        self.Gamma = max(np.linalg.norm(self.A[:, c] - self.A[:, j])
                         for c in range(C) for j in range(C))
        self.wcol = np.linalg.norm(self.W, axis=0)

    def step(self, H):
        return (self.alpha * self.H0 + (1 - self.alpha)
                * ((1 - self.tau) * H + self.tau * np.tanh(self.P @ H @ self.W)))

    def tail(self, H, start):
        for _ in range(start, self.T):
            H = self.step(H)
        return H

    def logits(self, H):
        return H @ self.A + self.b

    @staticmethod
    def logsoftmax(z):
        m = z.max(1, keepdims=True)
        return z - m - np.log(np.exp(z - m).sum(1, keepdims=True))

    def loss(self, H_T, y, w):
        lp = self.logsoftmax(self.logits(H_T))
        return -(w * lp[np.arange(len(y)), y]).sum()

    def price(self, H_minus, H_plus, w):
        """Exact all-label price: sum_i w_i max_c (log p-_ic - log p+_ic)."""
        lpm = self.logsoftmax(self.logits(H_minus))
        lpp = self.logsoftmax(self.logits(H_plus))
        return (w * np.maximum(0.0, (lpm - lpp).max(1))).sum()

    def tail_grad(self, H, start, y, w):
        """Gradient of the incumbent-only tail loss V_start(H) with respect to H."""
        states = [H]
        for _ in range(start, self.T):
            states.append(self.step(states[-1]))
        p = np.exp(self.logsoftmax(self.logits(states[-1])))
        G = (w[:, None] * (p - np.eye(self.C)[y])) @ self.A.T
        for Hj in reversed(states[:-1]):
            s = 1.0 - np.tanh(self.P @ Hj @ self.W) ** 2
            G = (1 - self.alpha) * ((1 - self.tau) * G
                                    + self.tau * self.P.T @ ((G * s) @ self.W.T))
        return G


def _tube_experiment(budget=0.05, misled=(21, 27), seed=11):
    """Run one call with priced steps at odd open depths and certify it."""
    m = ToyDiffusion()
    rng = np.random.default_rng(seed)
    n, T = m.n, m.T
    scored = np.arange(0, n, 3)
    w = np.zeros(n)
    w[scored] = 1.0 / len(scored)
    H = [m.H0]
    for _ in range(T):
        H.append(m.step(H[-1]))
    z_ref = m.logits(H[-1])
    y = np.argmax(z_ref + rng.gumbel(size=z_ref.shape) * 1.6, axis=1)
    opened = [j for j in range(16, 32) if j % 2 == 1]
    exe, pre, steps = [m.H0], {}, {}
    for j in range(T):
        hb = m.step(exe[-1])
        v = np.zeros_like(hb)
        if j in opened:
            labels = rng.permutation(y) if j in misled else y   # a misleading slope
            g = m.tail_grad(hb, j + 1, labels, w)
            v = -(g + rng.normal(size=g.shape) * np.abs(g).mean())
            v /= np.linalg.norm(v)
            tm = m.tail(hb, j + 1)
            target = budget / len(opened)
            lo, hi = 0.0, 1.0
            while m.price(tm, m.tail(hb + hi * v, j + 1), w) < target:
                hi *= 2.0
            for _ in range(60):                         # spend the per-depth share exactly
                mid = 0.5 * (lo + hi)
                if m.price(tm, m.tail(hb + mid * v, j + 1), w) < target:
                    lo = mid
                else:
                    hi = mid
            v = lo * v
        pre[j], steps[j] = hb, v
        exe.append(hb + v)
    f, price = {}, {}
    for j in opened:
        tm, tp = m.tail(pre[j], j + 1), m.tail(pre[j] + steps[j], j + 1)
        f[j] = m.loss(tp, y, w) - m.loss(tm, y, w)
        price[j] = m.price(tm, tp, w)
    total = m.loss(exe[-1], y, w) - m.loss(H[-1], y, w)
    r_glob, r_int = np.zeros(n), np.zeros(n)
    R_glob, R_int, Lgeo = [r_glob.copy()], [r_int.copy()], []
    Lg = np.linalg.norm(m.W, 2)
    for j in range(T):
        Z = m.P @ exe[j] @ m.W
        rad = (m.P @ r_int)[:, None] * m.wcol[None, :]
        sbar = 1.0 / np.cosh(np.maximum(0.0, np.abs(Z) - rad)) ** 2
        Lint = np.array([np.linalg.norm(m.W * sbar[i][None, :], 2) for i in range(n)])
        Lgeo.append(float(np.exp(np.mean(np.log(Lint)))))
        vn = np.linalg.norm(steps[j], axis=1)
        r_glob = (1 - m.alpha) * ((1 - m.tau) * r_glob + m.tau * Lg * (m.P @ r_glob)) + vn
        r_int = (1 - m.alpha) * ((1 - m.tau) * r_int + m.tau * Lint * (m.P @ r_int)) + vn
        R_glob.append(r_glob.copy())
        R_int.append(r_int.copy())
    R_glob, R_int = np.array(R_glob), np.array(R_int)
    # incumbent continuations launched from points on every accepted segment
    cont = []
    for j in opened:
        for frac in np.linspace(0.0, 1.0, 6):
            Hc, dist = pre[j] + frac * steps[j], {}
            for k in range(j + 1, T + 1):
                dist[k] = np.linalg.norm(Hc - exe[k], axis=1)
                if k < T:
                    Hc = m.step(Hc)
            cont.append(dist)
    lp_ref = m.logsoftmax(m.logits(H[-1]))
    lp_exe = m.logsoftmax(m.logits(exe[-1]))
    return dict(m=m, f=f, price=price, total=total, R_glob=R_glob, R_int=R_int, Lgeo=Lgeo,
                cont=cont, inc=[np.linalg.norm(H[k] - exe[k], axis=1) for k in range(T + 1)],
                scored=scored, dinf=(lp_ref - lp_exe).max(1), misled=misled,
                bound_int=m.Gamma * R_int[-1], bound_glob=m.Gamma * R_glob[-1])


def fig03_tube():
    budget = 0.04
    ex = _tube_experiment(budget=budget)
    m, T, sc = ex["m"], ex["m"].T, ex["scored"]
    R_int, R_glob = ex["R_int"], ex["R_glob"]
    fig = plt.figure(figsize=(WIDTH, 4.95))
    gs = fig.add_gridspec(1, 3, left=0.058, right=0.985, bottom=0.165, top=0.87, wspace=0.34)

    # (a) distances measured in units of the interval tube radius
    ax = fig.add_subplot(gs[0])
    ax.axhspan(0, 1, color=BLUE_RAMP[100], alpha=0.5, lw=0, zorder=0)
    ax.axhline(1.0, color=BLUE, lw=1.8, zorder=2)
    ax.text(31.6, 1.04, "tube boundary", fontsize=9.4, color=BLUE_RAMP[600], va="bottom",
            ha="right")
    first = min(ex["f"])
    env = {}
    for d in ex["cont"]:
        ks = [k for k in sorted(d) if k > min(d)]
        if len(ks) < 2:
            continue
        rr = [(d[k][sc] / R_int[k][sc]).max() for k in ks]
        for k, v in zip(ks, rr):
            env[k] = max(env.get(k, 0.0), v)
        ax.plot(ks, rr, color=BLUE_RAMP[300], lw=0.8, alpha=0.8, zorder=3)
    ke = sorted(env)
    ax.plot(ke, [env[k] for k in ke], color=BLUE_RAMP[650], lw=2.2, zorder=4)
    depth = np.arange(first + 2, T + 1)
    inc = [(ex["inc"][k][sc] / R_int[k][sc]).max() for k in depth]
    ax.plot(depth, inc, color=ORANGE, lw=2.2, zorder=5)
    handles = [plt.Line2D([], [], color=BLUE_RAMP[300], lw=1.0),
               plt.Line2D([], [], color=BLUE_RAMP[650], lw=2.2),
               plt.Line2D([], [], color=ORANGE, lw=2.2)]
    ax.legend(handles, ["incumbent continuations from step segments",
                        f"their largest value (peak {max(env.values()):.0%})",
                        "incumbent trajectory itself"], loc="upper left", fontsize=9.0)
    ax.set_xlim(16, T)
    ax.set_xticks([16, 20, 24, 28, 32])
    ax.set_ylim(0, 1.62)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("depth j")
    ax.set_ylabel("distance to executed state ÷ tube radius")
    grid_y(ax)
    panel_title(ax, "a", "The tube encloses every continuation")

    # (b) telescoping identity
    ax = fig.add_subplot(gs[1])
    js = sorted(ex["f"])
    fv = np.array([ex["f"][j] for j in js]) * 1e3
    pv = np.array([ex["price"][j] for j in js]) * 1e3
    xs = np.arange(len(js))
    ax.bar(xs, fv, width=0.56, color=[BLUE if v < 0 else ORANGE for v in fv], zorder=3)
    ax.plot(xs, pv, "_", color=INK, ms=17, mew=2.2, zorder=4)
    ax.plot(xs, np.cumsum(fv), color=VIOLET, lw=2.0, marker="o", ms=5.5, mec="white", mew=1.2,
            zorder=5)
    ax.axhline(0, color=AXIS, lw=1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(j) + ("*" if j in ex["misled"] else "") for j in js])
    ax.set_xlabel("open depth ℓ with a step  (* misleading slope)")
    ax.set_ylabel("$10^{-3}$ nats")
    grid_y(ax)
    handles = [Rectangle((0, 0), 1, 1, color=BLUE), Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Line2D([], [], color=INK, marker="_", ms=14, mew=2.2, ls="none"),
               plt.Line2D([], [], color=VIOLET, lw=2.0, marker="o", ms=5, mec="white")]
    ax.legend(handles, ["$f_\\ell<0$: loss falls", "$f_\\ell>0$: loss rises",
                        "all-label price $C_\\ell\\geq f_\\ell$", "running sum of $f_\\ell$"],
              loc="lower left", fontsize=9.0)
    gap = abs(fv.sum() / 1e3 - ex["total"])
    gap_s = "below $10^{-15}$" if gap < 1e-15 else f"{gap:.0e}"
    ax.text(0.98, 0.97, f"$\\Sigma_\\ell f_\\ell$ = {fv.sum():.2f}".replace("-", "−")
            + " = $J(p^{\\pi})-J(p^{r})$" + f"\n(gap {gap_s});  "
            + f"$\\Sigma_\\ell C_\\ell$ = {pv.sum():.1f} = $H^+$ of the toy",
            transform=ax.transAxes, fontsize=9.2, color=INK, ha="right", va="top",
            linespacing=1.4)
    lo = min(np.cumsum(fv).min(), fv.min())
    ax.set_ylim(lo * 1.75, pv.max() * 2.2)
    panel_title(ax, "b", "Local reference tails telescope")

    # (c) per-row floor certificate
    ax = fig.add_subplot(gs[2])
    exact = ex["dinf"][sc]
    bi, bg = ex["bound_int"][sc], ex["bound_glob"][sc]
    xlo, xhi, ylo, yhi = 0.1, 2.0, 2e-3, 2.0
    ax.fill_between([1.0, xhi], ylo, yhi, color="#fbe9e9", lw=0, zorder=0)
    ax.plot([ylo, xhi], [ylo, xhi], color=AXIS, lw=1.0)
    ax.axvline(1.0, color=INK2, lw=1.0)
    ax.text(1.55, 0.0028, "fails P2: bound > $H_{\\rm row}$", fontsize=9.0, color=INK2,
            rotation=90, va="bottom", ha="center")
    for i in range(len(sc)):
        ax.plot([bi[i], bg[i]], [exact[i], exact[i]], color=GRID, lw=1.0, zorder=1)
    ax.scatter(bg, exact, s=36, facecolor="white", edgecolor=INC, lw=1.3, zorder=3,
               label=f"global: {(bg > 1).sum()} of {len(sc)} rows fail")
    ax.scatter(bi, exact, s=42, color=BLUE, edgecolor="white", lw=1.0, zorder=4,
               label=f"interval: all {len(sc)} rows pass")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ax.set_xticks([0.1, 0.2, 0.5, 1.0, 2.0])
    ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2"])
    ax.set_yticks([0.01, 0.1, 1.0])
    ax.set_yticklabels(["0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.set_xlabel("certified bound $\\Gamma_\\Delta r_{T,i}$ (nats)")
    ax.set_ylabel("exact $D_\\infty(p^r_i\\,\\|\\,p^{\\pi}_i)$ (nats)")
    ax.text(0.16, 0.22, "bound = exact", fontsize=9.0, color=INK2, rotation=37)
    grid_y(ax)
    ax.legend(loc="upper left", fontsize=9.2)
    panel_title(ax, "c", "Per-row floor and predicate P2")
    source_note(fig, "Computed by this script on a 48-node tanh diffusion with the paper's "
                     "settings (T = 32, α = 0.1, τ = 0.9, ‖W‖₂ = 1.6): 16 scored rows, steps "
                     "priced at H⁺/8, two driven by a misleading slope.")
    save(fig, "fig03_tube")


# --------------------------------------------------------------------------
# fig05: probability floor, projection and output frontier (computed)
# --------------------------------------------------------------------------
def kl(q, p):
    q, p = np.asarray(q, float), np.asarray(p, float)
    m = q > 0
    return float((q[m] * np.log(q[m] / p[m])).sum())


def floor_project(q, pr, h):
    """KL projection of q onto F_h(pr): p'_c = max(e^-h pr_c, q_c / lam), sum p' = 1."""
    a = np.exp(-h) * np.asarray(pr, float)
    q = np.asarray(q, float)
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        tot = np.maximum(a, q / np.exp(mid)).sum()
        lo, hi = (mid, hi) if tot > 1.0 else (lo, mid)
    pp = np.maximum(a, q / np.exp(0.5 * (lo + hi)))
    return pp / pp.sum()


def row_gain(q, pr, h):
    return kl(q, pr) - kl(q, floor_project(q, pr, h))


def mix_weight(pr, raw, h):
    pr, raw = np.asarray(pr, float), np.asarray(raw, float)
    lim = [(1 - np.exp(-h)) * pr[c] / (pr[c] - raw[c]) for c in range(len(pr)) if raw[c] < pr[c]]
    return min([1.0] + lim)


def _tern(p):
    p = np.asarray(p, float)
    return p[..., 1] + 0.5 * p[..., 2], (np.sqrt(3) / 2) * p[..., 2]


FLOOR_ROWS = [  # (label, incumbent p^r, posterior q)
    ("row 1", (0.80, 0.15, 0.05), (0.45, 0.30, 0.25)),
    ("row 2", (0.60, 0.30, 0.10), (0.35, 0.45, 0.20)),
    ("row 3", (0.50, 0.40, 0.10), (0.30, 0.60, 0.10)),
    ("row 4", (0.70, 0.20, 0.10), (0.62, 0.26, 0.12)),
    ("row 5", (0.40, 0.35, 0.25), (0.42, 0.34, 0.24)),
]


def _waterfill(rows, budget, hrow=1.0, n=1601):
    hs = np.linspace(0, hrow, n)
    G = np.array([[row_gain(q, pr, h) for h in hs] for _, pr, q in rows])
    dG = np.gradient(G, hs, axis=1)
    dG = np.minimum.accumulate(dG, axis=1)        # enforce the concave (non-increasing) slope
    w = np.full(len(rows), 1.0 / len(rows))

    def alloc(eta):
        return np.array([hs[np.nonzero(d >= eta)[0][-1]] if d[0] >= eta else 0.0 for d in dG])

    lo, hi = 0.0, float(dG[:, 0].max())
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if (w * alloc(mid)).sum() > budget else (lo, mid)
    eta = hi
    h = alloc(eta)
    gains = np.array([np.interp(hh, hs, g) for hh, g in zip(h, G)])
    return hs, G, dG, eta, h, gains, w


def fig05_floor():
    pr = np.array([0.55, 0.25, 0.20])
    q = np.array([0.22, 0.52, 0.26])
    raw = np.array([0.12, 0.42, 0.46])
    h0 = 0.45
    fig = plt.figure(figsize=(WIDTH, 9.9))
    gs = fig.add_gridspec(2, 2, left=0.06, right=0.985, bottom=0.085, top=0.945, wspace=0.24,
                          hspace=0.38)

    # (a) simplex geometry
    ax = fig.add_subplot(gs[0, 0])
    tri = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2], [0, 0]])
    ax.plot(tri[:, 0], tri[:, 1], color=AXIS, lw=1.2)
    for h, alpha_ in [(1.0, 0.10), (h0, 0.20), (0.2, 0.32)]:
        verts = np.array([np.exp(-h) * pr + (1 - np.exp(-h)) * np.eye(3)[c] for c in range(3)])
        x, y = _tern(verts)
        ax.fill(x, y, color=BLUE, alpha=alpha_, lw=0)
        ax.plot(np.r_[x, x[0]], np.r_[y, y[0]], color=BLUE, lw=0.8, alpha=0.8)
        ax.text(x[2], y[2] + 0.012, f"$F_{{{h:g}}}$", fontsize=10, color=BLUE_RAMP[650],
                ha="center", va="bottom")
    path = np.array([floor_project(q, pr, h) for h in np.linspace(0, 2.0, 300)])
    x, y = _tern(path)
    ax.plot(x, y, color=BLUE_RAMP[650], lw=2.0, zorder=4)
    bm = mix_weight(pr, raw, h0)
    seg = np.array([(1 - b_) * pr + b_ * raw for b_ in np.linspace(0, 1, 50)])
    x, y = _tern(seg)
    ax.plot(x, y, color=ORANGE, lw=1.1, zorder=3)
    proj = floor_project(q, pr, h0)
    mixb = (1 - bm) * pr + bm * raw
    mixu = np.exp(-h0) * pr + (1 - np.exp(-h0)) * raw
    g_proj, g_mb, g_mu = kl(q, pr) - kl(q, proj), kl(q, pr) - kl(q, mixb), kl(q, pr) - kl(q, mixu)
    marks = [
        (pr, dict(marker="o", color=INC, ms=9, mec="white", mew=1.5), "incumbent $p^r$"),
        (q, dict(marker="*", color=INK, ms=13, mec="white", mew=1.0), "posterior $p^B$"),
        (raw, dict(marker="s", color="white", ms=7.5, mec=ORANGE, mew=1.8), "raw update"),
        (proj, dict(marker="o", color=BLUE, ms=9, mec="white", mew=1.5),
         f"floor projection: {g_proj:.3f}"),
        (mixb, dict(marker="o", color=ORANGE, ms=8.5, mec="white", mew=1.5),
         f"mixing, largest weight: {g_mb:.3f}"),
        (mixu, dict(marker="o", color="white", ms=8, mec=ORANGE, mew=1.8),
         f"mixing, weight $1-e^{{-h}}$: {g_mu:.3f}"),
    ]
    hs_ = []
    for pt, kw, lab in marks:
        x_, y_ = _tern(pt)
        hs_.append(ax.plot(x_, y_, ls="none", zorder=7, label=lab, **kw)[0])
    leg1 = ax.legend(handles=hs_[:3], loc="upper left", bbox_to_anchor=(-0.02, 0.80),
                     fontsize=9.3, handletextpad=0.4, frameon=True, facecolor="white",
                     edgecolor="none", framealpha=1.0)
    ax.add_artist(leg1)
    ax.legend(handles=hs_[3:], loc="upper right", bbox_to_anchor=(1.04, 0.80), fontsize=9.3,
              handletextpad=0.4, title=f"gain at h = {h0} (nats)", title_fontsize=9.3,
              alignment="left", frameon=True, facecolor="white", edgecolor="none",
              framealpha=1.0)
    mid = _tern(path[len(path) // 3])
    ax.annotate("projection path", xy=mid, xytext=(mid[0] + 0.07, mid[1] - 0.13),
                fontsize=9.2, color=BLUE_RAMP[650], ha="left",
                arrowprops=dict(arrowstyle="-", color=BLUE_RAMP[400], lw=0.8))
    for lab, xy, ha in [("class 1", (0.0, -0.04), "center"), ("class 2", (1.0, -0.04), "center"),
                        ("class 3", (0.5, np.sqrt(3) / 2 + 0.02), "center")]:
        ax.text(*xy, lab, fontsize=10, color=INK2, ha=ha, va="top" if xy[1] < 0 else "bottom")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.09, 0.95)
    ax.set_aspect("equal")
    ax.axis("off")
    panel_title(ax, "a", f"Floor sets $F_h=e^{{-h}}p^r+(1-e^{{-h}})\\Delta$")

    # (b) gain versus row budget h
    ax = fig.add_subplot(gs[0, 1])
    hs = np.linspace(0, 2.0, 300)
    gp = [row_gain(q, pr, h) for h in hs]
    gm = [kl(q, pr) - kl(q, (1 - mix_weight(pr, raw, h)) * pr + mix_weight(pr, raw, h) * raw)
          for h in hs]
    gu = [kl(q, pr) - kl(q, np.exp(-h) * pr + (1 - np.exp(-h)) * raw) for h in hs]
    R = (q / pr).max()
    tan_h = np.linspace(0, 0.32, 20)
    ax.plot(tan_h, (R - 1) * tan_h, color=INK3, lw=1.2)
    ax.text(0.30, (R - 1) * 0.272, f"slope $R-1$ = {R - 1:.2f}", fontsize=9.4, color=INK2,
            ha="left", va="center")
    ax.plot(hs, gp, color=BLUE, lw=2.4, label="KL projection onto $F_h$: frontier $G(h)$")
    ax.plot(hs, gm, color=ORANGE, lw=2.0, label="mixing toward the raw update, largest weight")
    ax.plot(hs, gu, color=ORANGE, lw=1.4, alpha=0.55, label="mixing with weight $1-e^{-h}$")
    full = kl(q, pr)
    ax.axhline(full, color=INK3, lw=1.0)
    ax.text(1.98, full + 0.006, "KL$(p^B\\|p^r)$: all the available gain", fontsize=9.3,
            color=INK2, ha="right", va="bottom")
    ax.axvline(h0, color=GRID, lw=1.0, zorder=0)
    for v, col in [(g_proj, BLUE), (g_mb, ORANGE), (g_mu, ORANGE)]:
        ax.plot(h0, v, "o", color=col, ms=6.5, mec="white", mew=1.4, zorder=5)
    ax.set_xlim(0, 2.0)
    ax.set_ylim(0, full * 1.3)
    ax.set_xlabel("row budget h (nats)")
    ax.set_ylabel("expected gain under $p^B$ (nats)")
    grid_y(ax)
    ax.legend(loc="lower right", fontsize=9.4)
    panel_title(ax, "b", "Concave row frontier with slope $R-1$ at zero")

    # (c) water-filling across rows
    ax = fig.add_subplot(gs[1, 0])
    budget = 0.2
    hs2, G, dG, eta, halloc, gains, w = _waterfill(FLOOR_ROWS, budget)
    ymax = 1.25
    for k, (lab, prk, qk) in enumerate(FLOOR_ROWS):
        ax.plot(hs2, dG[k], color=MUTE, lw=1.7)
        Rk = (np.asarray(qk) / np.asarray(prk)).max()
        if halloc[k] > 0:
            yk = np.interp(halloc[k], hs2, dG[k])
            ax.plot(halloc[k], yk, "o", color=BLUE, ms=8, mec="white", mew=1.6, zorder=5)
            ax.text(halloc[k] + 0.012, yk + 0.045, f"{k + 1}", fontsize=9.6, color=INK,
                    ha="left", va="bottom", fontweight="semibold")
        else:
            ax.plot(0.004, dG[k][0], "o", ms=7, mfc="white", mec=INK2, mew=1.5, zorder=5)
            ax.text(0.03, dG[k][0] + 0.03, f"{k + 1}: $R-1$ = {Rk - 1:.2f} < η, no budget",
                    fontsize=9.2, color=INK2, va="bottom")
    ax.axhline(eta, color=BLUE, lw=1.6)
    ax.text(0.98, eta + 0.03, f"water level η = {eta:.2f}", fontsize=9.6, color=BLUE_RAMP[600],
            ha="right", va="bottom")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, ymax)
    ax.set_xlabel("row budget $h_i$ (nats);  each row capped at $H_{\\rm row}$ = 1")
    ax.set_ylabel("marginal gain $G_i'(h)$")
    grid_y(ax)
    txt = ",  ".join(f"$h_{k + 1}$ = {v:.2f}" for k, v in enumerate(halloc))
    ax.text(0.98, 0.96, f"call budget $\\Sigma_i w_ih_i$ = {budget} nats, equal weights\n{txt}",
            transform=ax.transAxes, fontsize=9.3, color=INK, va="top", ha="right")
    R1 = (np.asarray(FLOOR_ROWS[0][2]) / np.asarray(FLOOR_ROWS[0][1])).max()
    ax.annotate(f"row 1 starts at $R-1$ = {R1 - 1:.1f}", xy=(0.05, ymax), xytext=(0.12, 1.02),
                fontsize=9.2, color=INK2, arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8))
    panel_title(ax, "c", "Water-filling equalises marginal gains")

    # (d) output frontier versus call budget: allocated versus uniform
    ax = fig.add_subplot(gs[1, 1])
    budgets = np.linspace(0, 1.0, 41)
    alloc_g, unif_g = [], []
    for B in budgets:
        if B == 0:
            alloc_g.append(0.0)
            unif_g.append(0.0)
            continue
        *_, gains_b, w_b = _waterfill(FLOOR_ROWS, B, n=801)
        alloc_g.append(float((w_b * gains_b).sum()))
        unif_g.append(float(np.mean([row_gain(qq, pp, min(B, 1.0)) for _, pp, qq in FLOOR_ROWS])))
    ax.plot(budgets, alloc_g, color=BLUE, lw=2.4, label="allocated budgets (water-filling)")
    ax.plot(budgets, unif_g, color=INC, lw=2.0, label="uniform budgets $h_i=H^+$")
    k2 = int(np.argmin(np.abs(budgets - 0.2)))
    ax.plot(budgets[k2], alloc_g[k2], "o", color=BLUE, ms=7, mec="white", mew=1.4, zorder=5)
    ax.plot(budgets[k2], unif_g[k2], "o", color=INC, ms=7, mec="white", mew=1.4, zorder=5)
    ax.annotate(f"+{(alloc_g[k2] / unif_g[k2] - 1):.0%} at $H^+$ = 0.2",
                xy=(budgets[k2], alloc_g[k2]), xytext=(0.36, alloc_g[k2] * 0.62), fontsize=9.6,
                color=INK, arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, max(alloc_g) * 1.15)
    ax.set_xlabel("call budget $H^+$ (nats)")
    ax.set_ylabel("call frontier $U_{\\rm out}$ (nats)")
    grid_y(ax)
    ax.legend(loc="lower right", fontsize=9.4)
    panel_title(ax, "d", "Allocating the call budget across rows")
    source_note(fig, "All panels computed by this script from Proposition 1(iv) and Theorem 2 "
                     "on three-class examples; the paper's own example (Fig. 2a) uses other "
                     "distributions.", y=0.006)
    save(fig, "fig05_floor")


# --------------------------------------------------------------------------
# fig06: protocol
# --------------------------------------------------------------------------
def fig06_protocol():
    d = Diagram(height=10.2)
    d.text(1.0, 99.0, "(a)  Data roles by publication year (ogbn-arxiv)", size=13, color=INK,
           ha="left", weight="semibold")
    cols = [
        ("≤ 2017", "yellow", "fit",
         ["incumbent weights", "proposal, field, covariance\nand posterior heads",
          "matched one-pass\ncorrectors", "efficiency placement\nreplay"]),
        ("2018", "violet", "calibrate and select",
         ["temperature", "sequential calibration:\n16 depths × 512 episodes\n× 4 members",
          "joint selection: 5 members\non 4 pools of 1,024"]),
        ("2019, first half", "grey", "develop",
         ["design decisions:\n25 configurations\n× 2,048 episodes",
          "call-size study: bound\n1.01% at 4,096 nodes,\n7.36% at 64 nodes"]),
        ("2019, second half", "blue", "final audit",
         ["2,048 mixture calls\n+ 6 × 4,096 component\nand stress calls",
          "reserved nodes: uniform\ninspection of 4,096 labels\n(negative-flip bound)"]),
        ("2020", "aqua", "transfer",
         ["reserved cohort:\n2,048 calls",
          "reported: u = 1.18%,\nbetting bound on gain\n1.7 × 10⁻³ nats"]),
    ]
    cw, gap, x0, ytop = 24.6, 1.25, 1.0, 93.5
    for k, (year, tint, role, items) in enumerate(cols):
        x = x0 + k * (cw + gap)
        fc, ec = TINT[tint]
        d.ax.add_patch(FancyBboxPatch((x, 60.0), cw, ytop - 60.0,
                                      boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec,
                                      lw=1.0, zorder=1))
        d.text(x + 1.2, ytop - 2.3, year, size=11.5, color=INK, ha="left", weight="semibold")
        d.text(x + cw - 1.2, ytop - 2.3, role, size=9.8, color=INK2, ha="right")
        y = ytop - 5.6
        for it in items:
            nl = it.count("\n") + 1
            h = 2.2 + 1.75 * nl
            d.box(x + 1.0, y - h, cw - 2.0, h, "white", None, it, bsize=9.6, lw=0.8, radius=0.8)
            y -= h + 1.0
    d.text(1.0, 57.2, "Labels never enter serving: audit labels are read only after the served "
           "prediction is fixed. Reusing an audit population for a later decision is reanalysis, "
           "not a new evaluation.", size=9.8, color=INK2, ha="left")

    # (b) stage chain
    d.text(1.0, 51.8, "(b)  Stages and the frozen artifacts that bind them", size=13, color=INK,
           ha="left", weight="semibold")
    stages = [("prepare", "validate data, record its\ndigest, allocate label roles"),
              ("train", "incumbent, temperature,\nproposal, heads, corrector"),
              ("calibrate", "radii $\\kappa_\\ell$ depth by depth,\nearlier radii frozen"),
              ("select", "fixed sequence over the\nbudget menu"),
              ("audit", "predetermined call\nindices, optional shards"),
              ("report", "require the complete\naudit; release decision")]
    arts = ["data digest +\nlabel-role protocol", "training manifest\n+ checkpoints",
            "calibration record", "selected member\n(or incumbent only)", "per-call records",
            "summary,\nten statements"]
    sw, sg = 19.6, 2.08
    for k, ((name, body), art) in enumerate(zip(stages, arts)):
        x = 1.0 + k * (sw + sg)
        d.box(x, 36.4, sw, 11.2, "blue" if k in (1, 2, 3) else "grey", name, body,
              tsize=11, bsize=9.4)
        d.box(x + 1.2, 24.6, sw - 2.4, 7.2, "white", None, art, bsize=9.2, lw=0.9,
              radius=0.8)
        d.arrow((x + sw / 2, 36.4), (x + sw / 2, 31.8), lw=1.0, ms=8, color=INK3)
        if k < 5:
            d.arrow((x + sw + 0.1, 42.0), (x + sw + sg - 0.1, 42.0), lw=1.3, ms=10)
            d.arrow((x + sw - 1.2, 28.2), (x + sw + sg + 1.2, 28.2), lw=1.0, ms=8,
                    color=VIOLET)
    d.text(1.0, 22.2, "Violet arrows: each artifact records the hashes of the artifacts it "
           "depends on; the report needs every predetermined call index exactly once.",
           size=9.6, color=INK2, ha="left")

    # (c) calibration and selection
    d.text(1.0, 17.6, "(c)  Sequential calibration and fixed-sequence selection", size=13,
           color=INK, ha="left", weight="semibold")
    chips = ["ℓ = 16", "ℓ = 17", "…", "ℓ = 31"]
    for k, c in enumerate(chips):
        x = 1.0 + k * 9.3
        if c == "…":
            d.text(x + 3.6, 10.0, "…", size=14, color=INK2)
            continue
        d.box(x, 6.5, 7.2, 7.0, "violet", c, tsize=10.2)
        if k < 3:
            d.arrow((x + 7.3, 10.0), (x + 9.2, 10.0), lw=1.1, ms=9)
    d.text(1.0, 3.6, "fresh episodes, earlier radii frozen;  $s_\\ell=\\|\\hat\\Sigma_x^{-1/2}"
           "(a_x-\\hat a_x)\\|$;  $\\kappa_\\ell$ = order statistic $k=\\lceil(1-\\delta_\\ell)"
           "(n_r+1)\\rceil$", size=9.6, color=INK2, ha="left")
    kk = math.ceil((1 - 0.1 / 16) * 513)
    d.text(1.0, 0.9, f"e.g. $\\delta_{{\\rm cov}}$ = 0.1 spread evenly over 16 depths, "
           f"$n_r$ = 512:  $\\delta_\\ell$ = 0.00625,  k = {kk} of 512 (radius = ∞ if k > n)",
           size=9.6, color=INK2, ha="left")
    menu = [1, 5, 10, 25, 50]
    x = 72.0
    d.text(x, 15.2, "budget menu:", size=9.8, color=INK, ha="left", weight="semibold")
    for k, mlt in enumerate(menu):
        xx = x + k * 11.3
        reg = mlt == 25
        d.box(xx, 6.5, 9.4, 6.0, "blue" if reg else "white",
              f"{mlt}ζ" if mlt > 1 else "ζ", tsize=10.5, lw=1.6 if reg else 0.9)
        if k < 4:
            d.arrow((xx + 9.5, 9.5), (xx + 11.2, 9.5), lw=1.0, ms=8)
    d.text(x + 3 * 11.3 + 4.7, 15.2, "registered: $H^+$ = 25ζ = 0.05", size=9.4,
           color=BLUE_RAMP[600], ha="center")
    d.text(x, 0.6, "least to most aggressive; each member needs u ≤ p* = 2% and a betting\n"
           "lower bound above the minimum gain; the search stops at the first failure;\n"
           "if none passes, the incumbent alone is served", size=9.3, color=INK2, ha="left",
           va="bottom", linespacing=1.3)
    save(d.fig, "fig06_protocol")


# --------------------------------------------------------------------------
# fig07: main comparison on ogbn-arxiv (reported values)
# --------------------------------------------------------------------------
def _family_color(group):
    return {"RTT": BLUE, "Corrector": ORANGE}.get(group, MUTE)


def fig07_main_results():
    rows = PAPER["table12"]
    fig = plt.figure(figsize=(WIDTH, 11.2))
    gsa = fig.add_gridspec(1, 1, left=0.30, right=0.70, top=0.955, bottom=0.425)
    gsb = fig.add_gridspec(1, 2, left=0.065, right=0.985, top=0.335, bottom=0.075, wspace=0.22)

    # (a) forest plot
    ax = fig.add_subplot(gsa[0])
    groups = []
    for g, *_ in rows:
        if g not in groups:
            groups.append(g)
    names = {"RTT": "RTT", "Corrector": "One-pass output correctors (one incumbent pass)",
             "Two rollouts": "Output rules on two rollouts", "Trust region": "Trust region",
             "Raw update": "Raw learned update", "Weight change": "Changing the incumbent's weights"}
    y, ticks, labels = 0.0, [], []
    for g in groups:
        y -= 0.55
        ax.text(-0.015, y, names[g].upper(), transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=8.8, color=INK3, fontweight="semibold")
        y -= 0.85
        for (gg, lab, gain, lo, hi, nz, u, lat) in [r for r in rows if r[0] == g]:
            col = _family_color(g)
            ax.plot([lo, hi], [y, y], color=col if g in ("RTT", "Corrector") else INK3, lw=2.0,
                    solid_capstyle="butt", zorder=3)
            ax.plot(gain, y, "o", color=col, ms=7.5, mec="white", mew=1.5, zorder=4)
            ticks.append(y)
            labels.append(lab)
            ax.text(1.03, y, f"{gain:.1f}  [{lo:.1f}, {hi:.1f}]", transform=ax.get_yaxis_transform(),
                    fontsize=9.6, color=INK, va="center", ha="left")
            ax.text(1.36, y, "—" if u is None else ("0 (det.)" if u == 0 else f"{u:.2f}%"),
                    transform=ax.get_yaxis_transform(), fontsize=9.6, color=INK, va="center",
                    ha="left")
            ax.text(1.57, y, "—" if lat is None else f"{lat:.2f}×",
                    transform=ax.get_yaxis_transform(), fontsize=9.6, color=INK, va="center",
                    ha="left")
            y -= 1.0
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_ylim(y + 0.3, 0.2)
    ax.set_xlim(0, 11.2)
    ax.axvline(PAPER["oracle_frontier"], color=INK2, lw=1.2)
    ax.text(PAPER["oracle_frontier"] - 0.15, y + 1.2, "oracle frontier\n$\\hat U_{\\rm out}$ = 10.6\n"
            "(cross-fitted\nposterior\nestimate)", fontsize=9.2, color=INK2, ha="right",
            va="bottom")
    ax.axvline(6.5, color=BLUE_RAMP[250], lw=1.0, zorder=1)
    for xx, lab_ in [(1.03, "mean gain [95% CI]"), (1.36, "bound u"), (1.57, "latency")]:
        ax.text(xx, 0.2, lab_, transform=ax.get_yaxis_transform(), fontsize=9.4, color=INK2,
                ha="left", va="bottom", fontweight="semibold")
    ax.set_xlabel("mean gain per call, $10^{-3}$ nats  (final audit, 2,048 calls)")
    grid_x(ax)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    panel_title(ax, "a", "Every registered comparison on ogbn-arxiv", pad=22)

    # (b) gain versus regression bound
    ax = fig.add_subplot(gsb[0])
    pts = [(r[6], r[2], r[0], r[1]) for r in rows if r[6] not in (None, 0.0)]
    pts += [(u, g, "Neighbour", n) for n, g, u, _ in PAPER["neighbours"]]
    for u, g, grp, lab in pts:
        col = _family_color(grp)
        ax.plot(u, g, "o", ms=8 if grp in ("RTT", "Corrector") else 7, color=col,
                mec="white", mew=1.5, zorder=4 if grp != "RTT" else 5)
    ax.axvline(PAPER["params"]["p_star"], color=INK2, lw=1.0)
    ax.text(PAPER["params"]["p_star"] * 1.04, 7.25, "rate target p* = 2%", fontsize=9.3,
            color=INK2, ha="left")
    ax.set_xscale("log")
    ax.set_xlim(0.7, 12)
    ax.set_xticks([0.8, 1, 2, 4, 8])
    ax.set_xticklabels(["0.8%", "1%", "2%", "4%", "8%"])
    ax.minorticks_off()
    ax.set_ylim(0, 7.6)
    ann = [(0.95, 6.5, "RTT", (0.76, 7.15)), (1.07, 5.6, "strongest\ncorrector", (1.3, 6.2)),
           (8.81, 3.9, "raw update\nalone", (6.2, 5.0)),
           (2.81, 1.0, "fine-tuned on\nthe same labels", (3.4, 1.55)),
           (3.73, 3.4, "trained on\ncorruptions", (4.6, 2.35))]
    for x_, y_, t, xt in ann:
        ax.annotate(t, xy=(x_, y_), xytext=xt, fontsize=9.2, color=INK, ha="left",
                    arrowprops=dict(arrowstyle="-", color=INK3, lw=0.7))
    ax.set_xlabel("one-sided 95% bound u on Pr(damage > ζ)")
    ax.set_ylabel("mean gain, $10^{-3}$ nats")
    grid_y(ax)
    hdl = [plt.Line2D([], [], marker="o", ls="none", color=c, mec="white", ms=8)
           for c in (BLUE, ORANGE, MUTE)]
    ax.legend(hdl, ["RTT", "one-pass correctors", "other policies and neighbours"],
              loc="lower left", fontsize=9.2)
    panel_title(ax, "b", "Gain against the call regression bound")

    # (c) gain versus latency
    ax = fig.add_subplot(gsb[1])
    pts = [(r[7], r[2], r[0], r[1]) for r in rows if r[7] is not None]
    pts += [(lat, g, "Neighbour", n) for n, g, u, lat in PAPER["neighbours"]]
    pareto = sorted({(x_, y_) for x_, y_, *_ in pts if not any(
        (x2 <= x_ and y2 > y_) or (x2 < x_ and y2 >= y_) for x2, y2, *_ in pts)})
    ax.step([p_[0] for p_ in pareto], [p_[1] for p_ in pareto], where="post", color=GRID,
            lw=6, zorder=1, solid_capstyle="round")
    for x_, y_, grp, lab in pts:
        if grp == "RTT" and "tolerance" in lab:
            continue
        ax.plot(x_, y_, "o", ms=8 if grp in ("RTT", "Corrector") else 7,
                color=_family_color(grp), mec="white", mew=1.5, zorder=4)
    for x_, y_, t, xt in [(1.42, 6.5, "RTT 1.42×", (1.50, 7.05)),
                          (1.25, 5.6, "corrector 1.25×", (1.47, 4.75)),
                          (2.18, 5.2, "two rollouts 2.18×", (1.80, 6.15)),
                          (2.10, 2.6, "EATA", (2.20, 1.6))]:
        ax.annotate(t, xy=(x_, y_), xytext=xt, fontsize=9.2, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK3, lw=0.7))
    ax.text(1.0, 0.35, "pale line: best gain at each latency", fontsize=9.2, color=INK2)
    ax.set_xlim(0.95, 2.35)
    ax.set_ylim(0, 7.6)
    ax.set_xlabel("latency, multiples of one incumbent pass")
    ax.set_ylabel("mean gain, $10^{-3}$ nats")
    grid_y(ax)
    panel_title(ax, "c", "Gain against latency")
    source_note(fig, "Values reported in arXiv:2609.34904, Tables 2, 12 and 14(a); ζ = 0.002 nats, "
                     "H_row = 1 nat, H⁺ = 0.05 nats. Not regenerated by this repository.",
                y=0.008)
    save(fig, "fig07_main_results")


# --------------------------------------------------------------------------
# fig08: where the gain comes from (reported values)
# --------------------------------------------------------------------------
def fig08_gain_anatomy():
    fig = plt.figure(figsize=(WIDTH, 10.0))
    gs = fig.add_gridspec(2, 2, left=0.135, right=0.985, bottom=0.075, top=0.945, wspace=0.42,
                          hspace=0.42, width_ratios=[1.12, 1.0])
    ramp = [BLUE_RAMP[200], BLUE_RAMP[400], BLUE_RAMP[650]]

    # (a) frontier chain by population, normalised by the oracle frontier
    ax = fig.add_subplot(gs[0, 0])
    rows = PAPER["table11a"]
    for k, (name, uo, ur, uc, ut, co) in enumerate(rows):
        y = len(rows) - 1 - k
        ax.plot([0, 100], [y, y], color=GRID, lw=5, solid_capstyle="round", zorder=1)
        fr = [ur / uo * 100, uc / uo * 100, ut / uo * 100]
        ax.plot([fr[2], 100], [y, y], color=BLUE_RAMP[150], lw=5, solid_capstyle="butt", zorder=2)
        for v, c in zip(fr, ramp):
            ax.plot(v, y, "o", color=c, ms=8.5, mec="white", mew=1.5, zorder=4)
        ax.plot(co / uo * 100, y, "D", color=ORANGE, ms=6.5, mec="white", mew=1.2, zorder=5)
        ax.text(-3, y, f"{name}", ha="right", va="center", fontsize=10, color=INK,
                transform=ax.transData)
        ax.text(102.5, y, f"{fr[2]:.0f}%", ha="left", va="center", fontsize=9.8, color=INK,
                fontweight="semibold")
        ax.text(-3, y - 0.36, f"$\\hat U_{{\\rm out}}$ = {uo:g}", ha="right", va="center",
                fontsize=8.8, color=INK3)
    ax.set_xlim(0, 112)
    ax.set_ylim(-0.7, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("share of the estimated output frontier $\\hat U_{\\rm out}$")
    grid_x(ax)
    hdl = [plt.Line2D([], [], marker="o", ls="none", color=c, mec="white", ms=8) for c in ramp]
    hdl.append(plt.Line2D([], [], marker="D", ls="none", color=ORANGE, mec="white", ms=6.5))
    ax.legend(hdl, ["reachable by internal steps", "certifiable", "achieved by RTT",
                    "one-pass corrector"], loc="upper center", bbox_to_anchor=(0.5, -0.17),
              ncol=2, fontsize=9.2, columnspacing=1.2)
    ax.text(102.5, len(rows) - 0.55, "RTT", ha="left", fontsize=9.2, color=INK2)
    panel_title(ax, "a", "Frontier chain by audit population")

    # (b) where the mean gain comes from
    ax = fig.add_subplot(gs[0, 1])
    groups = PAPER["row_groups"]
    yy = np.arange(len(groups))[::-1] * 1.0
    hgt = 0.26
    for y, (name, rtt, cor) in zip(yy, groups):
        ax.barh(y + hgt / 2 + 0.02, rtt, height=hgt, color=BLUE, zorder=3)
        ax.barh(y - hgt / 2 - 0.02, cor, height=hgt, color=ORANGE, zorder=3)
        ax.text(rtt + 0.07, y + hgt / 2 + 0.02, f"{rtt:.1f}", va="center", fontsize=9.8,
                color=INK)
        ax.text(cor + 0.07, y - hgt / 2 - 0.02, ("≤ " if cor <= 0.1 else "") + f"{cor:.1f}",
                va="center", fontsize=9.8, color=INK)
    ax.set_yticks(yy)
    ax.set_yticklabels([g[0].replace(" (", "\n(") for g in groups], fontsize=10)
    ax.set_xlim(0, 5.2)
    ax.set_xlabel("contribution to the mean gain, $10^{-3}$ nats per call")
    grid_x(ax)
    ax.legend([Rectangle((0, 0), 1, 1, color=BLUE), Rectangle((0, 0), 1, 1, color=ORANGE)],
              ["RTT: 0.9 + 2.2 + 3.4 = 6.5", "strongest corrector: 5.6 in total"],
              loc="upper right", fontsize=9.2)
    ax.tick_params(axis="y", length=0)
    panel_title(ax, "b", "Where RTT's lead comes from")

    # (c) planted miscalibration
    ax = fig.add_subplot(gs[1, 0])
    t = PAPER["table11b"]
    for key, col, lab in [("U_out", INC, "output frontier $U_{\\rm out}$"),
                          ("U_reach", ramp[0], "reachable $\\tilde U_{\\rm reach}$"),
                          ("U_cert", ramp[1], "certifiable $\\tilde U_{\\rm cert}$"),
                          ("U_RTT", ramp[2], "RTT $\\hat U_{\\rm RTT}$")]:
        ax.plot(t["gamma"], t[key], color=col, lw=2.2, marker="o", ms=6, mec="white", mew=1.3,
                label=lab)
    ax.annotate("RTT reaches 42% of\nthe frontier at γ = 0.3", xy=(0.3, 0.61), xytext=(0.36, 0.18),
                fontsize=9.4, color=INK, arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8))
    ax.set_xlabel("planted miscalibration γ of the incumbent")
    ax.set_ylabel("$10^{-3}$ nats per call")
    ax.set_xticks(t["gamma"])
    ax.set_xlim(0.08, 0.52)
    ax.set_ylim(0, 3.5)
    grid_y(ax)
    ax.legend(loc="upper left", fontsize=9.3)
    panel_title(ax, "c", "Planted partitions: gain needs miscalibration")

    # (d) one-swap ablations
    ax = fig.add_subplot(gs[1, 1])
    rows = sorted(PAPER["table13"], key=lambda r: r[1])
    reg = 6.50
    for k, (name, alt, u_alt) in enumerate(rows):
        y = k * 1.25
        ax.text(2.65, y + 0.42, name, fontsize=9.3, color=INK, ha="left", va="center")
        ax.plot([alt, reg], [y, y], color=GRID, lw=3, zorder=1, solid_capstyle="round")
        ax.plot(alt, y, "o", ms=7.5, mfc="white", mec=INC, mew=1.6, zorder=3)
        ax.plot(reg, y, "o", ms=8, color=BLUE, mec="white", mew=1.4, zorder=4)
        if alt < reg:
            ax.text(alt - 0.1, y, f"{alt:.2f}", va="center", ha="right", fontsize=9.2, color=INK2)
        else:
            ax.text(alt + 0.1, y, f"{alt:.2f}", va="center", ha="left", fontsize=9.2, color=INK2)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.axvline(reg, color=BLUE_RAMP[250], lw=1.0, zorder=0)
    ax.set_xlim(2.6, 7.6)
    ax.set_ylim(-0.6, (len(rows) - 1) * 1.25 + 0.9)
    ax.set_xlabel("mean gain, $10^{-3}$ nats  (blue: registered, 6.50)")
    grid_x(ax)
    panel_title(ax, "d", "One design choice swapped at a time")
    source_note(fig, "Values reported in arXiv:2609.34904: (a) Table 11(a), (b) Section 4.3 and "
                     "Fig. 3(d), (c) Table 11(b), (d) Table 13. Not regenerated by this "
                     "repository.", y=0.008)
    save(fig, "fig08_gain_anatomy")


# --------------------------------------------------------------------------
# fig09: breadth across incumbents, shifts and modalities (reported values)
# --------------------------------------------------------------------------
def fig09_breadth():
    rows = PAPER["table15"]
    n = len(rows)
    fig = plt.figure(figsize=(WIDTH, 7.9))
    gs = fig.add_gridspec(1, 4, left=0.215, right=0.985, bottom=0.15, top=0.9, wspace=0.16,
                          width_ratios=[1.35, 1.0, 1.25, 0.8])
    ys = []
    y = 0.0
    prev = None
    gaps = {}
    for r in rows:
        if prev is not None and r[1] != prev:
            y -= 1.1
            gaps[r[1]] = y + 0.75
        ys.append(y)
        prev = r[1]
        y -= 1.0
    ylim = (y + 0.4, 0.75)
    axes = [fig.add_subplot(gs[k]) for k in range(4)]
    for ax in axes:
        ax.set_ylim(*ylim)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        grid_x(ax)
        for yy in gaps.values():
            ax.axhline(yy, color=GRID, lw=1.0)
    # row labels
    for r, yy in zip(rows, ys):
        name, _ = r[0], r[1]
        ds, model = name.split(" · ")
        axes[0].text(-0.03, yy + 0.13, ds, transform=axes[0].get_yaxis_transform(), ha="right",
                     va="center", fontsize=10, color=INK)
        axes[0].text(-0.03, yy - 0.25, model, transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", fontsize=8.8, color=INK3)
    for key, label, yy in [("arxiv", "OGBN-ARXIV, FIVE INCUMBENTS", ys[0] + 0.55),
                           ("shift", "SHIFTS AND OTHER GRAPHS", gaps["shift"] + 0.08),
                           ("other", "IMAGES AND TABLES", gaps["other"] + 0.08)]:
        axes[0].text(-0.03, yy, label, transform=axes[0].get_yaxis_transform(), ha="right",
                     va="bottom", fontsize=8.6, color=INK3, fontweight="semibold")

    # (a) share of the estimated frontier
    ax = axes[0]
    for r, yy in zip(rows, ys):
        uo, rtt, cor, tr = r[2], r[3], r[4], r[5]
        vals = [(tr / uo, AQUA, "s"), (cor / uo, ORANGE, "D"), (rtt / uo, BLUE, "o")]
        lo_, hi_ = min(v for v, *_ in vals), max(v for v, *_ in vals)
        ax.plot([lo_ * 100, hi_ * 100], [yy, yy], color=GRID, lw=3, zorder=1)
        for v, c, m in vals:
            ax.plot(v * 100, yy, m, color=c, ms=7.5 if m == "o" else 6.2, mec="white", mew=1.3,
                    zorder=3 if c != BLUE else 4)
        ax.text(hi_ * 100 + 1.5, yy, f"{rtt / uo:.0%}", va="center", fontsize=9.2, color=INK)
    ax.set_xlim(30, 85)
    ax.set_xticks([30, 40, 50, 60, 70, 80])
    ax.set_xticklabels(["30%", "40%", "50%", "60%", "70%", "80%"])
    ax.set_xlabel("gain ÷ estimated frontier $\\hat U_{\\rm out}$")
    hdl = [plt.Line2D([], [], marker=m, ls="none", color=c, mec="white", ms=7)
           for m, c in (("o", BLUE), ("D", ORANGE), ("s", AQUA))]
    ax.legend(hdl, ["RTT", "matched corrector", "matched TR"], loc="upper center",
              bbox_to_anchor=(0.5, -0.11), ncol=3, fontsize=9.2, columnspacing=0.8,
              handletextpad=0.3)
    ax.set_title("(a)  Share of the frontier", loc="left", pad=12)

    # (b) regression bounds
    ax = axes[1]
    for r, yy in zip(rows, ys):
        u, un = r[7], r[8]
        ax.plot(u, yy, "o", color=BLUE, ms=7.5, mec="white", mew=1.3, zorder=4)
        if un is not None:
            ax.plot(un, yy, "o", ms=7, mfc="white", mec=BLUE, mew=1.5, zorder=3)
        ax.text(u + 0.06, yy + 0.02, f"{u:.2f}%", va="center", fontsize=9.0, color=INK)
    ax.axvline(PAPER["params"]["p_star"], color=INK2, lw=1.0)
    ax.text(PAPER["params"]["p_star"] - 0.04, ylim[1] - 0.1, "p* = 2%", ha="right",
            fontsize=9.0, color=INK2, va="top")
    ax.set_xlim(0, 2.15)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0", "0.5%", "1%", "1.5%", "2%"])
    ax.set_xlabel("95%: call u (filled), node (hollow)")
    ax.set_title("(b)  Regression bounds", loc="left", pad=12)

    # (c) task metric before -> after
    ax = axes[2]
    for r, yy in zip(rows, ys):
        metric, before, after = r[11], r[12], r[13]
        ax.plot([before, after], [yy, yy], color=BLUE_RAMP[250], lw=3, zorder=1)
        ax.plot(before, yy, "o", ms=6.5, mfc="white", mec=INC, mew=1.5, zorder=3)
        ax.plot(after, yy, "o", ms=7.5, color=BLUE, mec="white", mew=1.3, zorder=4)
        ax.text(max(before, after) + 2.2, yy, f"{metric} {before:.1f} → {after:.1f}", va="center",
                fontsize=8.9, color=INK)
    ax.set_xlim(35, 102)
    ax.set_xticks([40, 50, 60, 70, 80])
    ax.set_xlabel("%, hollow = incumbent")
    ax.set_title("(c)  Task metric", loc="left", pad=12)

    # (d) latency
    ax = axes[3]
    for r, yy in zip(rows, ys):
        ax.plot([1.0, r[10]], [yy, yy], color=GRID, lw=3, zorder=1)
        ax.plot(r[10], yy, "o", color=BLUE, ms=7.5, mec="white", mew=1.3, zorder=3)
        ax.text(r[10] + 0.03, yy, f"{r[10]:.2f}×", va="center", fontsize=9.0, color=INK)
    ax.set_xlim(1.0, 1.85)
    ax.set_xticks([1.0, 1.25, 1.5])
    ax.set_xticklabels(["1×", "1.25×", "1.5×"])
    ax.set_xlabel("latency ÷ incumbent")
    ax.set_title("(d)  Latency", loc="left", pad=12)
    source_note(fig, "Values reported in arXiv:2609.34904, Table 15 (final audits; ζ differs by "
                     "dataset). Not regenerated by this repository.", y=0.01)
    save(fig, "fig09_breadth")


# --------------------------------------------------------------------------
# fig10: proposals, molecules, strong external methods, collapse (reported)
# --------------------------------------------------------------------------
def fig10_proposals():
    fig = plt.figure(figsize=(WIDTH, 10.6))
    top = fig.add_gridspec(1, 2, left=0.19, right=0.985, bottom=0.615, top=0.955, wspace=0.30,
                           width_ratios=[1.3, 1.0])
    bot = fig.add_gridspec(1, 2, left=0.19, right=0.985, bottom=0.125, top=0.44, wspace=0.62,
                           width_ratios=[1.05, 1.0])
    rows = PAPER["table3"]
    n = len(rows)

    # (a) eight proposals
    ax = fig.add_subplot(top[0])
    for k, r in enumerate(rows):
        name, raw, raw_u, tr, cor, rtt, u, dd, dlo, dhi, lr, l2 = r
        y = n - 1 - k
        ax.plot([raw, rtt], [y, y], color=GRID, lw=3, zorder=1)
        ax.plot(raw, y, "s", ms=6.5, mfc="white", mec=INC, mew=1.5, zorder=3)
        ax.plot(tr, y, "s", color=AQUA, ms=6.5, mec="white", mew=1.2, zorder=3)
        ax.plot(cor, y, "D", color=ORANGE, ms=6.2, mec="white", mew=1.2, zorder=4)
        ax.plot(rtt, y, "o", color=BLUE, ms=8, mec="white", mew=1.4, zorder=5)
        ax.text(6.85, y, f"+{dd:.1f} [{dlo:+.1f}, {dhi:+.1f}]", va="center", fontsize=9.2,
                color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9.8)
    ax.tick_params(axis="y", length=0)
    ax.text(6.85, n - 0.4, "RTT − corrector", fontsize=9.2, color=INK2, fontweight="semibold")
    ax.set_xlim(2.0, 8.6)
    ax.set_xticks([2, 3, 4, 5, 6])
    ax.set_ylim(-0.6, n - 0.1)
    ax.set_xlabel("mean gain, $10^{-3}$ nats")
    grid_x(ax)
    hdl = [plt.Line2D([], [], marker="o", ls="none", color=BLUE, mec="white", ms=8),
           plt.Line2D([], [], marker="D", ls="none", color=ORANGE, mec="white", ms=6.5),
           plt.Line2D([], [], marker="s", ls="none", color=AQUA, mec="white", ms=6.5),
           plt.Line2D([], [], marker="s", ls="none", mfc="white", mec=INC, mew=1.5, ms=6.5)]
    ax.legend(hdl, ["RTT", "matched corrector", "matched TR",
                    "raw proposal alone (u 5.0–8.8%)"], loc="upper center",
              bbox_to_anchor=(0.42, -0.15), ncol=2, fontsize=9.2, columnspacing=1.0)
    panel_title(ax, "a", "Eight proposals behind one certificate")

    # (b) latency, same rows
    ax = fig.add_subplot(top[1])
    rows17 = PAPER["table17a"]
    for k, (name, ms_, lr, l2, l2d) in enumerate(rows17):
        y = n - 1 - k
        ax.plot([min(lr, l2d), max(lr, l2)], [y, y], color=GRID, lw=3, zorder=1)
        ax.plot(l2d, y, "o", ms=6.5, mfc="white", mec=INC, mew=1.4, zorder=3)
        ax.plot(l2, y, "o", ms=7, color=INC, mec="white", mew=1.3, zorder=3)
        ax.plot(lr, y, "o", ms=8, color=BLUE, mec="white", mew=1.4, zorder=4)
        if lr > l2:
            ax.text(lr + 0.08, y, "RTT slower", va="center", fontsize=9.0, color=INK)
        ax.text(0.42, y, f"{ms_:g} ms", va="center", ha="left", fontsize=9.0, color=INK3)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.4, 4.3)
    ax.set_xticks([1, 1.5, 2, 2.5, 3, 3.5, 4])
    ax.set_xticklabels(["1×", "1.5×", "2×", "2.5×", "3×", "3.5×", "4×"])
    ax.set_ylim(-0.6, n - 0.1)
    ax.text(0.42, n - 0.4, "incumbent pass", fontsize=9.0, color=INK2, fontweight="semibold")
    ax.set_xlabel("latency ÷ one incumbent pass")
    grid_x(ax)
    hdl = [plt.Line2D([], [], marker="o", ls="none", color=BLUE, mec="white", ms=8),
           plt.Line2D([], [], marker="o", ls="none", color=INC, mec="white", ms=7),
           plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=INC, mew=1.4, ms=6.5)]
    ax.legend(hdl, ["RTT", "two rollouts, sequential", "two rollouts, two devices"],
              loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9.2,
              columnspacing=1.0)
    panel_title(ax, "b", "Cost depends on the proposal")

    # (c) molecules
    ax = fig.add_subplot(bot[0])
    mol = PAPER["table16"]
    for k, (name, ref, tr, rtt, dd, lo, hi) in enumerate(mol):
        y = len(mol) - 1 - k
        ax.plot([ref, rtt], [y, y], color=BLUE_RAMP[200], lw=3, zorder=1)
        ax.plot(ref, y, "o", ms=7, mfc="white", mec=INC, mew=1.5, zorder=3)
        ax.plot(tr, y, "s", ms=6.5, color=AQUA, mec="white", mew=1.2, zorder=3)
        ax.plot(rtt, y, "o", ms=8, color=BLUE, mec="white", mew=1.4, zorder=4)
        ax.text(29.45, y, f"+{dd:.1f} [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=9.2,
                color=INK)
    ax.set_yticks(range(len(mol)))
    ax.set_yticklabels([m[0] for m in mol][::-1], fontsize=9.8)
    ax.tick_params(axis="y", length=0)
    ax.text(29.45, len(mol) - 0.45, "RTT − TR, AP", fontsize=9.2, color=INK2,
            fontweight="semibold")
    ax.set_xlim(26.0, 29.4)
    ax.set_ylim(-0.95, len(mol) + 0.2)
    ax.set_xlabel("macro AP, %  (reserved-scaffold protocol)")
    grid_x(ax)
    ax.text(26.05, -0.85, "official test split: deployed GIN 27.7 → 28.5;  GIN + virtual node "
            "28.4 → 29.1", fontsize=9.0, color=INK2, va="bottom")
    hdl = [plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=INC, mew=1.5, ms=7),
           plt.Line2D([], [], marker="s", ls="none", color=AQUA, mec="white", ms=6.5),
           plt.Line2D([], [], marker="o", ls="none", color=BLUE, mec="white", ms=8)]
    ax.legend(hdl, ["incumbent", "matched TR", "RTT"], loc="upper left", ncol=3, fontsize=9.2,
              handletextpad=0.3, columnspacing=1.0)
    panel_title(ax, "c", "ogbg-molpcba: 128 masked binary assays")

    # (d) collapse stream (top) and strong external methods (bottom)
    sub = bot[1].subgridspec(2, 1, hspace=0.95, height_ratios=[1.35, 1.0])
    ax = fig.add_subplot(sub[0])
    col = PAPER["table14b"]
    ys = np.arange(len(col))[::-1]
    for y, (name, dmg, reg) in zip(ys, col):
        ax.barh(y, reg, height=0.42, color=BLUE if "RTT" in name else INC, zorder=3)
        extra = ";  falls back on 6.1% of calls" if "RTT" in name else ""
        ax.text(reg + 0.8, y, f"{reg:.1f}%  (damage {dmg:+.1f}){extra}", va="center",
                fontsize=9.0, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([c_[0] for c_ in col], fontsize=9.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 48)
    ax.set_xlabel("% of calls regressing;  damage in 10⁻³ nats")
    grid_x(ax)
    panel_title(ax, "d", "Collapse stream and strong methods")
    ax = fig.add_subplot(sub[1])
    t4 = PAPER["table4"]
    kinds = [("native full", dict(marker="o", mfc="white", mec=INC, mew=1.5, ms=7)),
             ("native + floor", dict(marker="o", color=INC, mec="white", mew=1.2, ms=7)),
             ("matched TR", dict(marker="s", color=AQUA, mec="white", mew=1.2, ms=6.5)),
             ("matched corrector", dict(marker="D", color=ORANGE, mec="white", mew=1.2, ms=6.2)),
             ("RTT-derived", dict(marker="o", color=BLUE, mec="white", mew=1.3, ms=8))]
    handles = []
    for j, (nm, vals) in enumerate(t4.items()):
        y = 1 - j
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=3, zorder=1)
        for (kn, kw), v in zip(kinds, vals):
            h_ = ax.plot(v, y, ls="none", zorder=3, **kw)[0]
            if j == 0:
                handles.append(h_)
    ax.set_yticks([1, 0])
    ax.set_yticklabels(list(t4.keys()), fontsize=9.6)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, 1.6)
    ax.set_xlim(5.7, 8.7)
    ax.set_xlabel("mean gain, $10^{-3}$ nats (TSA and STEM proposals)")
    grid_x(ax)
    ax.legend(handles, [k for k, _ in kinds], loc="upper center", bbox_to_anchor=(0.42, -0.42),
              ncol=3, fontsize=8.8, columnspacing=0.8, handletextpad=0.3)
    source_note(fig, "Values reported in arXiv:2609.34904: (a) Table 3, (b) Table 17(a), "
                     "(c) Table 16, (d) Tables 14(b) and 4. Not regenerated by this repository.",
                y=0.006)
    save(fig, "fig10_proposals")


# --------------------------------------------------------------------------
# fig11: release ledger and statistics (reported values)
# --------------------------------------------------------------------------
def _band(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha=0.35):
    t = np.linspace(0, 1, 60)
    s_ = 3 * t ** 2 - 2 * t ** 3
    xs = x0 + (x1 - x0) * t
    lo = y0a + (y1a - y0a) * s_
    hi = y0b + (y1b - y0b) * s_
    ax.fill_between(xs, lo, hi, color=color, alpha=alpha, lw=0)


def fig11_statistics():
    L = PAPER["ledger"]
    fig = plt.figure(figsize=(WIDTH, 10.4))
    gs = fig.add_gridspec(2, 2, left=0.07, right=0.985, bottom=0.085, top=0.95, wspace=0.30,
                          hspace=0.42, width_ratios=[1.15, 1.0])

    # (a) release ledger
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.set_aspect("equal")
    ax.axis("off")
    H, y0 = 50.0, 9.0
    h_fail = H * L["failed"] / L["N"]
    ax.add_patch(Rectangle((2, y0), 6, H, color=INC, lw=0))
    ax.text(5.0, y0 + H + 1.6, "2,048 calls", ha="center", fontsize=10, color=INK,
            fontweight="semibold")
    ax.add_patch(Rectangle((24, y0 + h_fail + 0.3), 6, H - h_fail - 0.3, color=BLUE, lw=0))
    ax.add_patch(Rectangle((24, y0), 6, max(h_fail, 0.4), color=WARN, lw=0))
    _band(ax, 8, y0 + h_fail + 0.3, y0 + H, 24, y0 + h_fail + 0.3, y0 + H, BLUE, 0.18)
    _band(ax, 8, y0, y0 + max(h_fail, 0.4), 24, y0, y0 + max(h_fail, 0.4), WARN, 0.7)
    ax.text(32, y0 + H * 0.62, "R1  released on\nthe first pass\n2,035 calls\n99.37%",
            fontsize=10, color=INK, va="center", linespacing=1.35)
    ax.text(24, y0 - 2.2, "13 calls (0.63%) fail the first pass", fontsize=9.4, color=INK,
            va="top")
    zx, zy, zw, zh = 50.0, 9.0, 49.0, 33.0
    ax.add_patch(FancyBboxPatch((zx, zy), zw, zh, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="#fafafa", ec="#dedede", lw=0.9))
    ax.plot([30, zx], [y0 + 0.2, zy + 0.6], color=INK3, lw=0.7)
    ax.plot([30, zx], [y0 + max(h_fail, 0.4), zy + zh - 0.6], color=INK3, lw=0.7)
    sq, gp = 2.9, 0.55
    cats = ([ORANGE] * L["fail_damage"] + [YELLOW] * L["fail_row"]
            + [VIOLET] * L["fail_descent"])
    outs = [BLUE_RAMP[300]] * L["recertified"] + [INC] * L["fallback"]
    x0s = zx + 2.5
    ax.text(x0s, zy + zh - 2.6, "predicate that failed first", fontsize=9.2, color=INK2)
    for k, c in enumerate(cats):
        ax.add_patch(Rectangle((x0s + k * (sq + gp), zy + 21.0), sq, sq, color=c, lw=0))
    ax.text(x0s, zy + 13.3, "after a re-check with tighter factors", fontsize=9.2, color=INK2)
    for k, c in enumerate(outs):
        ax.add_patch(Rectangle((x0s + k * (sq + gp), zy + 6.2), sq, sq, color=c, lw=0))

    def under(i0, i1, yy, txt):
        xm = x0s + (i0 + i1 + 1) / 2 * (sq + gp) - gp / 2
        ax.text(xm, yy, txt, ha="center", va="top", fontsize=8.9, color=INK)

    under(0, 1, zy + 20.2, "damage 2")
    under(2, 5, zy + 20.2, "row 4")
    under(6, 12, zy + 20.2, "descent 7")
    under(0, 5, zy + 5.4, "R2 released 6")
    under(6, 12, zy + 5.4, "F fallback 7")
    ax.text(zx + zw, zy + zh + 1.2, "one square = one call", fontsize=8.6, color=INK3,
            ha="right")
    panel_title(ax, "a", "Release ledger of the final audit")

    # (b) ten statements
    ax = fig.add_subplot(gs[0, 1])
    st = PAPER["statements"]
    for k, (name, ev, N) in enumerate(st):
        y = len(st) - 1 - k
        obs, u1, u10 = ev / N * 100, cp_upper(ev, N) * 100, cp_upper(ev, N, 0.995) * 100
        ax.plot([obs, u10], [y, y], color=GRID, lw=3, zorder=1)
        ax.plot(obs, y, "o", ms=6.5, mfc="white", mec=INC, mew=1.4, zorder=3)
        ax.plot(u10, y, "|", ms=11, mew=2.0, color=BLUE_RAMP[650], zorder=3)
        ax.plot(u1, y, "o", ms=8, color=BLUE, mec="white", mew=1.3, zorder=4)
        ax.text(2.07, y, f"{ev}/{N:,}", va="center", fontsize=9.0, color=INK2)
    ax.axvline(2.0, color=INK2, lw=1.0)
    ax.text(1.97, len(st) - 0.35, "p* = 2%", fontsize=9.0, color=INK2, ha="right")
    ax.set_yticks(range(len(st)))
    ax.set_yticklabels([n_ for n_, *_ in st][::-1], fontsize=9.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 2.55)
    ax.set_ylim(-1.9, len(st) - 0.1)
    ax.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xticklabels(["0", "0.5%", "1%", "1.5%", "2%"])
    ax.set_xlabel("rate of the event")
    grid_x(ax)
    ax.text(0.02, -1.2, "10th: certified mean 6.5; betting bound 6.2\n(6.1 at δ/10) "
            "> release threshold 3.0 (10⁻³ nats)", fontsize=9.0, color=INK, va="center")
    hdl = [plt.Line2D([], [], marker="o", ls="none", mfc="white", mec=INC, mew=1.4, ms=6.5),
           plt.Line2D([], [], marker="o", ls="none", color=BLUE, mec="white", ms=8),
           plt.Line2D([], [], marker="|", ls="none", color=BLUE_RAMP[650], ms=10, mew=2)]
    ax.legend(hdl, ["observed", "95% bound", "99.5% bound (δ/10)"], loc="upper center",
              bbox_to_anchor=(0.45, -0.1), ncol=3, fontsize=9.2, columnspacing=1.0)
    panel_title(ax, "b", "Ten release statements, all passed")

    # (c) betting constructions
    ax = fig.add_subplot(gs[1, 0])
    t10 = PAPER["table10a"]
    cert = {"Registered bets (tuned to N)": 6.20, "Horizon-free sequence": 6.18,
            "Hedged capital (δ/2)": 6.17, "Approximate Kelly": 6.15,
            "Normal interval (not finite-sample valid)": 6.30}
    ys = np.arange(len(t10))[::-1] * 1.35
    for y, (name, hw) in zip(ys, t10):
        valid = "not finite" not in name and "Gaussian" not in name
        c = BLUE if name.startswith("Registered") else (MUTE if not valid else BLUE_RAMP[250])
        ax.barh(y, hw, height=0.42, color=c, zorder=3)
        ax.text(0.002, y + 0.47, name, fontsize=9.4, color=INK, va="center")
        lab = f"{hw:.3f}"
        if name in cert:
            lab += f"   lower bound {cert[name]:.2f}"
        ax.text(hw + 0.006, y, lab, va="center", fontsize=9.2, color=INK)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 0.52)
    ax.set_ylim(-0.5, ys[0] + 0.9)
    ax.set_xlabel("half-width of the gain interval at N = 2,048 (10⁻³ nats)")
    grid_x(ax)
    panel_title(ax, "c", "Betting confidence sequences")

    # (d) robustness and the 2020 cohort
    sub = gs[1, 1].subgridspec(2, 1, hspace=0.75)
    ax = fig.add_subplot(sub[0])
    t = PAPER["table10c"]
    xs = np.arange(len(t["rho"]))
    ax.plot(xs, t["cert"], color=BLUE, lw=2.2, marker="o", ms=6.5, mec="white", mew=1.3)
    for x_, v in zip(xs, t["cert"]):
        ax.text(x_, v + 0.17, f"{v:.2f}", ha="center", fontsize=8.8, color=INK)
    ax.axhline(3.0, color=INK2, lw=1.0)
    ax.text(len(xs) - 1, 3.1, "release threshold 3.0", ha="right", va="bottom", fontsize=8.8,
            color=INK2)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r:g}" for r in t["rho"]])
    ax.set_xlabel("KL radius ρ of the shifted episode law")
    ax.set_ylabel("certified mean")
    ax.set_ylim(2.5, 7.0)
    grid_y(ax)
    panel_title(ax, "d", "Robustness and the 2020 transfer cohort")
    ax = fig.add_subplot(sub[1])
    t10b = PAPER["table10b"]
    for k, (name, ev, u, lb, ok) in enumerate(t10b):
        y = len(t10b) - 1 - k
        c = BLUE if name == "RTT" else (INC if ok else RED)
        ax.plot(u, y, "o", ms=8, color=c, mec="white", mew=1.3, zorder=3)
        ax.text(u + 0.05, y, f"u {u:.2f}%, gain bound {lb:.1f}  " + ("pass" if ok else "fail"),
                va="center", fontsize=8.9, color=INK,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9))
    ax.axvline(2.0, color=INK2, lw=1.0)
    ax.set_yticks(range(len(t10b)))
    ax.set_yticklabels([r[0] for r in t10b][::-1], fontsize=9.4)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0.9, 4.1)
    ax.set_ylim(-0.6, len(t10b) - 0.4)
    ax.set_xticks([1, 1.5, 2, 2.5])
    ax.set_xticklabels(["1%", "1.5%", "2%", "2.5%"])
    ax.set_xlabel("2020 cohort: call regression bound u (2,048 calls)")
    grid_x(ax)
    source_note(fig, "Values reported in arXiv:2609.34904: (a) Table 9(a), (b) Table 9(b) with "
                     "bounds recomputed here by Eq. (21) from the reported counts, (c) Table 10(a), "
                     "(d) Tables 10(c) and 10(b).", y=0.008)
    save(fig, "fig11_statistics")


# --------------------------------------------------------------------------
# fig12: checker evidence and compute (reported values)
# --------------------------------------------------------------------------
def fig12_checker_cost():
    fig = plt.figure(figsize=(WIDTH, 9.6))
    tiles = [
        ("Planted violations rejected", "10,000 / 10,000", "planted margins 10⁻⁷ to 10⁻³"),
        ("High-precision re-check", "3.1 × 10⁻¹⁰", "largest gap, 1,000 certificates\nre-evaluated with 50 digits"),
        ("Endpoint cost violations", "0 of 2,048", "certified ÷ exact charge:\nmedian 1.61 (4.6 early depths)"),
        ("Candidate edits", "0% change", "support features under duplicate,\npermute, interior point; mean\npooling moves the step by up to 21%"),
        ("Factors set 30% too low", "41% released", "mean damage 29, max 49 × 10⁻³ nats:\nunsound factors void the guarantee"),
    ]
    tx = fig.add_axes([0.0, 0.73, 1.0, 0.24])
    tx.set_xlim(0, 5)
    tx.set_ylim(0, 1)
    tx.axis("off")
    tx.text(0.04, 0.97, "(a)  Checker evidence (Table 18)", fontsize=13, fontweight="semibold",
            color=INK, va="top")
    for k, (lab, val, note) in enumerate(tiles):
        x0 = k + 0.04
        warn = k == 4
        tx.add_patch(FancyBboxPatch((x0, 0.02), 0.92, 0.78, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#fffaf0" if warn else "#fafbfd",
                                    ec="#f1d9a6" if warn else "#e3e6ea", lw=1.0,
                                    mutation_aspect=0.4))
        tx.text(x0 + 0.06, 0.70, lab, fontsize=10, color=INK2, va="center")
        tx.text(x0 + 0.06, 0.51, val, fontsize=17, color=INK, fontweight="semibold", va="center")
        tx.text(x0 + 0.06, 0.24, note, fontsize=8.7, color=INK2, va="center", linespacing=1.3)

    # (b) training cost per episode
    ax = fig.add_axes([0.075, 0.37, 0.30, 0.27])
    comps = PAPER["table8"]
    colors = [BLUE, ORANGE, AQUA, VIOLET]
    for j, idx in enumerate([1, 2]):
        left = 0.0
        y = 1 - j
        for (name, fw, bw), c in zip(comps, colors):
            v = (fw, bw)[idx - 1]
            if v <= 0:
                continue
            ax.barh(y, v - 0.03 if v > 0.1 else v, left=left, height=0.36, color=c, zorder=3)
            if v >= 0.9:
                ax.text(left + v / 2, y, f"{v:.2f}", ha="center", va="center", fontsize=9.4,
                        color="white", fontweight="semibold", zorder=4)
            left += v
        ax.text(left + 0.1, y, f"{left:.2f}", va="center", fontsize=10, color=INK,
                fontweight="semibold")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(["forward", "backward"], fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 5.8)
    ax.set_ylim(-0.5, 1.5)
    ax.set_xlabel("passes per training episode (incumbent pass = 1)")
    grid_x(ax)
    hdl = [Rectangle((0, 0), 1, 1, color=c) for c in colors]
    ax.legend(hdl, [n_ for n_, *_ in comps], loc="upper left", bbox_to_anchor=(-0.24, -0.33),
              ncol=1, fontsize=9.2)
    ax.text(-0.24, -0.86, "peak memory 18.4 GB on one A100 80 GB;\ncounterfactual tails "
            "checkpointed every 4 steps", transform=ax.transAxes, fontsize=9.0, color=INK2,
            va="top")
    panel_title(ax, "b", "Training cost per episode (Table 8)")

    ax = fig.add_axes([0.655, 0.085, 0.33, 0.555])
    # (c) compute ledger
    led = sorted(PAPER["table17b"], key=lambda r: -r[2])
    ys = np.arange(len(led))[::-1]
    for y, (name, ep, hrs) in zip(ys, led):
        ax.barh(y, hrs, height=0.55, color=BLUE if hrs >= 2.0 else BLUE_RAMP[250], zorder=3)
        ax.text(hrs + 0.12, y, f"{hrs:.1f} h · {ep:,} ep.", va="center", fontsize=8.6, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in led], fontsize=8.9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 12.5)
    ax.set_ylim(-0.7, len(led) - 0.3)
    ax.set_xlabel("device-hours  (total 228,514 episodes, 210,370 labelled)")
    grid_x(ax)
    panel_title(ax, "c", "Compute ledger: 38.7 device-hours")
    source_note(fig, "Values reported in arXiv:2609.34904, Tables 8, 17(b) and 18. Not "
                     "regenerated by this repository.", y=0.006)
    save(fig, "fig12_checker_cost")


# --------------------------------------------------------------------------
# fig13: repository map
# --------------------------------------------------------------------------
def fig13_repo_map():
    d = Diagram(height=10.4)
    MONO = "DejaVu Sans Mono"

    def code(x, y, txt, size=8.9, color=INK, ha="left", va="top"):
        return d.ax.text(x, y, txt, fontsize=size, color=color, ha=ha, va=va, family=MONO,
                         zorder=6, linespacing=1.35)

    def head(x, y, txt):
        d.text(x, y, txt, size=11.5, color=INK, ha="left", weight="semibold")

    # the output guard, which stands on its own
    d.box(1.0, 88.6, 128.0, 14.2, "aqua", None, None, lw=1.1)
    d.text(2.2, 100.6, "Guard for any two classifiers", size=11.2, color=INK, ha="left", weight="semibold")
    code(2.2, 98.6, "src/rtt/guard.py", size=8.6, color=INK2)
    d.text(2.2, 92.9, "needs both predictions, nothing\nabout the models", size=9.2, color=INK2, ha="left", linespacing=1.35)
    for k, (name, tag) in enumerate([("serve(p_today, p_new)", "a floor for every\nclass and a budget\nfor every call"),
                                     ("NextToken(today)", "a floor for every\ntoken a language\nmodel writes"),
                                     ("audit(losses)", "bounds the\nregression rate when\nlabels arrive"),
                                     ("Monitor", "raises an alarm\nwhile the service\nruns"),
                                     ("examples/", "five scripts and\na notebook")]):
        d.box(31.5 + 19.5 * k, 89.8, 18.6, 11.8, "white", None, None, lw=0.8, radius=0.8)
        code(32.4 + 19.5 * k, 100.4, name, size=8.6)
        d.text(32.4 + 19.5 * k, 97.8, tag, size=9.0, color=INK2, ha="left", va="top", linespacing=1.35)

    head(1.0, 85.6, "Entry points of the method")
    head(34.0, 85.6, "Orchestration")
    head(67.0, 85.6, "Engines")
    entries = [
        (72.0, "experiments/<name>/", "run.py · config.json · README\ndatasets, and six architectures\nprofiles: full · pilot · smoke"),
        (59.0, "rtt command", "rtt --list-datasets\nrtt inspect --config … --profile …\nrtt <stage> …"),
        (46.0, "native engine", "scripts/run_native_local.py\nexperiments/*/run_native.sh\nrun_rtt_iclr2027_arrhenius.py"),
        (33.0, "Arrhenius (Slurm)", "scripts/setup_arrhenius.sh\nscripts/arrhenius.sh\n<dataset>/run.sh smoke|prepare|pilot"),
    ]
    for y, title, body in entries:
        d.box(1.0, y, 29.0, 11.6, "grey", None, None, lw=1.0)
        d.text(2.2, y + 9.9, title, size=10.4, color=INK, ha="left", weight="semibold")
        code(2.2, y + 7.6, body, size=8.3)
    orch = [
        (66.0, 17.6, "cli.py · stage interface", "prepare → train → calibrate\n→ select → audit → report\npredict · evaluate (pooled)"),
        (51.5, 12.5, "experiment.Experiment", "frozen, hash-bound stage artifacts;\nconfiguration.py and runtime.py\nresolve configs and checksums"),
        (33.0, 14.5, "hpc.py · Slurm", "submits stages as dependent jobs;\nimmutable source snapshot, stage\nreceipts, resume without re-running"),
    ]
    for y, h, title, body in orch:
        d.box(34.0, y, 29.0, h, "blue", None, None, lw=1.0)
        d.text(35.2, y + h - 1.7, title, size=10.4, color=INK, ha="left", weight="semibold")
        d.text(35.2, y + h - 4.0, body, size=9.0, color=INK2, ha="left", va="top",
               linespacing=1.35)

    def module_grid(x0, y0, w, h, title, sub, mods, tint):
        d.box(x0, y0, w, h, tint, None, None, lw=1.1)
        d.text(x0 + 1.2, y0 + h - 1.8, title, size=10.8, color=INK, ha="left", weight="semibold")
        code(x0 + w - 1.2, y0 + h - 1.05, sub, size=8.6, color=INK2, ha="right")
        cols = 4
        mw = (w - 2.4 - (cols - 1) * 1.0) / cols
        mh = (h - 5.2 - 1.0) / 2
        for k, (name, tag) in enumerate(mods):
            r, c = divmod(k, cols)
            xx = x0 + 1.2 + c * (mw + 1.0)
            yy = y0 + 1.2 + (1 - r) * (mh + 1.0)
            d.box(xx, yy, mw, mh, "white", None, None, lw=0.8, radius=0.8)
            code(xx + 0.8, yy + mh - 0.8, name, size=8.4)
            d.text(xx + 0.8, yy + mh - 3.1, tag, size=8.5, color=INK2, ha="left", va="top",
                   linespacing=1.25)

    module_grid(67.0, 58.5, 62.0, 25.6, "Shared reference-tail engine", "src/rtt/",
                [("datasets/", "validated adapters\nfor eleven profiles"),
                 ("models.py", "graph networks and\ndiffusions, GIN,\nMLP, ResNet-50"),
                 ("tent.py", "independent-call\nTent proposal"),
                 ("adaptation.py", "candidates, slopes,\nexact prices,\nadmission, check"),
                 ("losses.py", "all-class prices,\nmasked losses,\nAP / AUC / F1"),
                 ("frontier.py", "continuous floor\nfrontier (Eq. 18)"),
                 ("training.py", "frozen network,\nproposal, posterior,\nuncertainty"),
                 ("protocol.py", "label roles,\nconformal radii,\naudit summaries")], "blue")
    module_grid(67.0, 29.5, 62.0, 26.0, "Native trajectory tube", "src/rtt/core/",
                [("models", "tanh diffusion\nincumbent (Eq. 5)"),
                 ("proposals", "bank + signed\nattention, trim\n(Eqs. 6–8, 13)"),
                 ("bounds, tails", "interval factors,\ntube, contracts\n(Lemma 1, Eqs. 9–11)"),
                 ("solver", "robust block\nprogram (Eq. 12,\nLemmas 4–5)"),
                 ("checker", "Algorithm 1\nexecution and\nrelease R1/R2/F"),
                 ("calibration", "sequential radii\n(Lemma 6)"),
                 ("statistics", "Clopper–Pearson,\nbetting and node\nbounds (Thms 3–4)"),
                 ("placement", "efficiency\nplacement and\nadmissibility gate")], "violet")

    # bottom row: artifacts, checks, docs
    d.box(1.0, 2.0, 62.0, 24.0, "yellow", None, None, lw=1.0)
    d.text(2.2, 23.5, "Run artifacts", size=10.8, color=INK, ha="left", weight="semibold")
    code(61.8, 24.25, "outputs/<dataset>/<profile>/", size=8.6, color=INK2, ha="right")
    chain = ["data digest", "training\nmanifest", "calibration", "selection", "audit\nshards",
             "report"]
    cw_ = 8.8
    for k, c in enumerate(chain):
        xx = 2.2 + k * (cw_ + 1.15)
        d.box(xx, 11.5, cw_, 8.0, "white", None, c, bsize=8.8, lw=0.8, radius=0.8)
        if k < len(chain) - 1:
            d.arrow((xx + cw_ + 0.05, 15.5), (xx + cw_ + 1.1, 15.5), lw=1.0, ms=7, color=VIOLET)
    d.text(2.2, 9.0, "each artifact records the hashes of its inputs; a changed input is refused",
           size=8.9, color=INK2, ha="left")
    d.text(2.2, 5.3, "predict:  item IDs, logits and normalised log-probabilities;\n"
           "evaluate:  official-split predictions pooled before AP is computed", size=8.9,
           color=INK2, ha="left", va="center", linespacing=1.35)
    d.box(67.0, 2.0, 62.0, 24.0, "green", None, None, lw=1.0)
    d.text(68.2, 23.5, "Checks and documentation", size=10.8, color=INK, ha="left",
           weight="semibold")
    code(68.2, 20.4, "results/       call records and tables measured here\n"
                     "tests/         mathematics, models, adapters, launchers,\n"
                     "               and every measured number of the README\n"
                     "docs/          evidence, method, data, protocols, clusters\n"
                     "docs/figures/  the two scripts that draw every figure\n"
                     "validation/    captured environment, tests, packaging\n"
                     "scripts/       runners, exports, repository checks\n"
                     "CITATION.cff · SOURCE_PROVENANCE.json", size=8.4)

    # arrows
    d.arrow((30.0, 77.8), (34.0, 76.0), lw=1.1, ms=9, color=INK3)
    d.arrow((30.0, 64.8), (34.0, 71.0), lw=1.1, ms=9, color=INK3)
    d.arrow((30.0, 38.8), (34.0, 40.25), lw=1.1, ms=9, color=INK3)
    d.arrow((48.5, 66.0), (48.5, 64.0), lw=1.1, ms=9, color=INK3)
    d.arrow((30.0, 50.0), (67.0, 50.0), lw=1.3, ms=10, color=VIOLET)
    d.text(36.0, 49.3, "via core/cli.py", size=8.4, color=VIOLET, ha="left", va="top",
           family=MONO)
    d.arrow((63.0, 58.0), (67.0, 66.0), lw=1.3, ms=10, color=BLUE)
    d.arrow((98.0, 58.5), (98.0, 55.5), lw=1.0, ms=8, color=INK3)
    d.text(99.0, 57.0, "shared models and data", size=8.4, color=INK3, ha="left")
    d.arrow((48.5, 33.0), (48.5, 26.0), lw=1.3, ms=10, color=INK3)
    d.path_arrow([(80.0, 29.5), (80.0, 27.8), (57.0, 27.8), (57.0, 26.0)], lw=1.3, ms=10,
                 color=INK3)
    save(d.fig, "fig13_repo_map")

FIGURES = {
    "fig00_hero": fig00_hero,
    "fig01_architecture": fig01_architecture,
    "fig02_algorithm": fig02_algorithm,
    "fig03_tube": fig03_tube,
    "fig04_prices": fig04_prices,
    "fig05_floor": fig05_floor,
    "fig06_protocol": fig06_protocol,
    "fig07_main_results": fig07_main_results,
    "fig08_gain_anatomy": fig08_gain_anatomy,
    "fig09_breadth": fig09_breadth,
    "fig10_proposals": fig10_proposals,
    "fig11_statistics": fig11_statistics,
    "fig12_checker_cost": fig12_checker_cost,
    "fig13_repo_map": fig13_repo_map,
}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", default=None,
                        help="Figure name prefixes to build, e.g. 04 or fig04")
    args = parser.parse_args(argv)
    _setup_style()
    for name, func in FIGURES.items():
        if args.only and not any(name.startswith(p if p.startswith("fig") else f"fig{p}")
                                 for p in args.only):
            continue
        func()


if __name__ == "__main__":
    main()
