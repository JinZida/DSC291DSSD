"""55  The RQ4 visit-list charts. Both read piece 41. No model is fitted.

Paper figure (run with "paper"): the two panels compare the transferred centred list with random visits and
with the transferred tonnes list. The survey rows give the number of eligible village-seasons, the paired
recall gain in percentage points and its village-bootstrap interval. Each survey counts equally in the mean.

The "talk" run adds a title and note to the paper chart. The original presentation illustration is retained
for runs without either argument. Its design and example follow.

    (a) an illustration, NOT data: ten villages of ten fields; in each, the two weakest fields (the weakest fifth)
        and the two fields that are visited. Visits at random reach 4 of the 20 weakest on average; the list here
        reaches 6 of 20, drawn to match the 31 % that piece 41 measures (mean of 9 surveys).
    (b) the data: recall of the centred stack in a held-out country minus chance, per survey, with the 95 %
        interval (results/41_visit_lists/paired.csv); filled = clear after Holm over the 9 surveys. Beside each
        survey: its number of lists (results/41_visit_lists/recall.csv); the mean counts each survey once.

Writes the illustration above to results/figures/55_visit_lists.png.
Run from the repository folder:   python scripts/5_figures/55_visit_figure.py
The paper chart uses a common axis scale and goes to results/figures/paper/55_visit_lists.png.
"""
import importlib.util
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

spec = importlib.util.spec_from_file_location("figures", "scripts/5_figures/figure_style.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)                      # the colours, names and save() of the paper charts
PAPER = "paper" in sys.argv
LIGHT = "#d9d8d2"

# the illustration: for each of 10 villages (rows), the places of its 2 weakest fields and of its 2 visits
WEAKEST = [(1, 6), (3, 8), (0, 4), (2, 9), (5, 7), (1, 8), (4, 6), (0, 9), (3, 7), (2, 5)]
VISITS = {"by chance": [(1, 3), (5, 9), (2, 8), (0, 9), (4, 6), (8, 3), (0, 2), (5, 6), (7, 1), (0, 8)],
          "a satellite list": [(6, 2), (3, 8), (1, 5), (9, 4), (0, 3), (1, 4), (6, 9), (2, 3), (0, 5), (8, 6)]}
SAYS = {"by chance": "4 of 20 on average", "a satellite list": "6 of 20"}


def grid(ax, title):
    """Ten villages of ten fields (one row each): orange = among the weakest fifth, blue ring = visited."""
    found = 0
    for row, (weak, seen) in enumerate(zip(WEAKEST, VISITS[title])):
        for col in range(10):
            ring = col in seen
            found += ring and col in weak
            ax.add_patch(Rectangle((col + 0.1, 9 - row + 0.1), 0.8, 0.8, facecolor=F.ORANGE if col in weak else LIGHT,
                                   edgecolor=F.BLUE if ring else "none", linewidth=1.6 if ring else 0))
    assert found == int(SAYS[title].split()[0])
    ax.set_xlim(-0.1, 10.1)
    ax.set_ylim(-0.1, 10.1)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.5, color=F.INK, loc="left")
    ax.text(0, -0.4, "visits reach\n" + SAYS[title], fontsize=7.5, color=F.INK, va="top", fontweight="bold")


def forest(ax, paired, recall):
    """Recall minus chance per survey, the centred stack in a held-out country."""
    p = paired[(paired.a == "Sc abroad") & (paired.b == "chance")].set_index("data_set")
    lists = recall[recall.list == "Sc abroad"].set_index("data_set").lists
    rows = F.ORDER + ["pooled"]
    for i, data_set in enumerate(rows):
        y, line = len(rows) - 1 - i, p.loc[data_set]
        pooled = data_set == "pooled"
        filled = pooled or line.p_holm < 0.05
        ax.hlines(y, 100 * line.low, 100 * line.high, color=F.ORANGE, lw=2)
        ax.scatter([100 * line.difference], [y], s=42 if pooled else 26, marker="D" if pooled else "o", zorder=3,
                   color=F.ORANGE if filled else "#fcfcfb", edgecolor=F.ORANGE, linewidth=1.5)
    ax.axvline(0, color=F.MUTED, lw=0.8, ls="--")
    ax.axhline(0.5, color=LIGHT, lw=1)
    ax.set_yticks(range(len(rows))[::-1], [f"{F.NAMES[d]} ({lists[d]:,})" if d in F.NAMES else "Mean of nine"
                                           for d in rows], fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel("share of the weakest fifth reached, minus chance (points)", fontsize=8.5)
    ax.set_title("(b) the data: held-out country, centred stack", loc="left", fontsize=9, color=F.INK)


def illustration(paired, recall):
    fig = plt.figure(figsize=(7.4, 2.9))
    left = fig.add_gridspec(1, 2, left=0.0, right=0.36, wspace=0.12)
    for k, title in enumerate(VISITS):
        ax = fig.add_subplot(left[k])
        grid(ax, title)
        if k == 0:                                # the panel title, just above the two grids
            ax.text(0, 1.2, "(a) an illustration, not data: ten villages", transform=ax.transAxes, fontsize=9,
                    color=F.INK)
    forest(fig.add_subplot(fig.add_gridspec(1, 1, left=0.62, right=1.0)[0]), paired, recall)
    return fig


def contrast_figure(paired, recall):
    """The same visit budget, with one row per survey and two paired reference lists."""
    rows = F.ORDER + ["pooled"]
    count = recall[recall.list == "Sc abroad"].set_index("data_set").lists
    data = paired[paired.a == "Sc abroad"].set_index(["b", "data_set"])
    if not count.index.is_unique or not data.index.is_unique:
        raise ValueError("Duplicate visit scores")
    fig, axes = plt.subplots(1, 2, figsize=(7.45, 2.90), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.245, right=0.99, bottom=0.17, top=0.84, wspace=0.13)
    background = fig.get_facecolor()
    y = np.arange(len(rows))[::-1]
    for ax, reference, title in zip(axes, ["chance", "S abroad"],
                                    ["(a) Centred − chance", "(b) Centred − tonnes"]):
        part = data.loc[reference].loc[rows]
        x, low, high = (100 * part[c].to_numpy() for c in ["difference", "low", "high"])
        ax.axhspan(-0.55, 0.50, color="#f4efe6", zorder=0)
        ax.axvline(0, color=F.MUTED, lw=0.8, ls="--")
        ax.grid(False, axis="y")
        ax.hlines(y, low, high, color=F.ORANGE, lw=1.8)
        fill = [F.ORANGE if p < 0.05 else background for p in part.p_holm.iloc[:-1]]
        ax.scatter(x[:-1], y[:-1], s=18, facecolors=fill, edgecolors=F.ORANGE, lw=1.3, zorder=3)
        ax.scatter(x[-1], y[-1], s=30, marker="D", color=F.ORANGE, zorder=3)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold", pad=20, color=F.INK)
        summary = f"Mean {x[-1]:+.1f}  [{low[-1]:.1f}, {high[-1]:.1f}]".replace("-", "−")
        ax.text(0, 1.038, summary, transform=ax.transAxes, color=F.MUTED, fontsize=8)
        ax.tick_params(axis="x", labelsize=8)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-0.56, len(rows) - 0.35)
    axes[0].set_yticks(y, [""] * len(y))
    transform = axes[0].get_yaxis_transform()
    for row, name in zip(y, rows):
        mean = name == "pooled"
        axes[0].text(-0.62, row, "Mean of nine" if mean else F.NAMES[name], fontsize=8.5,
                     transform=transform, va="center", fontweight="bold" if mean else "normal")
        if not mean:
            axes[0].text(-0.06, row, f"{count[name]:,}", transform=transform, ha="right", va="center",
                         fontsize=8, color=F.MUTED)
    for x, label, align in [(-0.62, "Survey", "left"), (-0.06, "Lists", "right")]:
        axes[0].text(x, 1.038, label, transform=axes[0].transAxes, ha=align, color=F.MUTED, fontsize=8)
    fig.text(0.615, 0.025, "Difference in recall of the weakest fifth (percentage points)", ha="center", fontsize=8.5)
    return fig


def draw(paired, recall, mode):
    F.OUT.mkdir(parents=True, exist_ok=True)
    if mode == "paper":
        fig = contrast_figure(paired, recall)
        (F.OUT / "paper").mkdir(parents=True, exist_ok=True)
        fig.savefig(F.OUT / "paper" / "55_visit_lists.png", bbox_inches="tight")
        plt.close(fig)
    elif mode == "talk":
        pooled = recall.loc[(recall.data_set == "pooled") & (recall.list == "Sc abroad"), "recall"].item()
        F.save(contrast_figure(paired, recall), "55_visit_lists.png",
               f"The village-centred list finds {pooled:.0%} of the weakest fields abroad",
               "Each list uses the same visit budget in each village-season. Bars give paired 95% village-bootstrap "
               "intervals. Filled survey points pass Holm correction. Diamonds give the mean of nine surveys.")
    else:
        fig = illustration(paired, recall)
        F.save(fig, "55_visit_lists.png", "How a one-in-five visit list selects fields",
               "Left: made-up villages. Right: piece 41; 95 % intervals from 2,000 re-draws "
               "of villages; filled: clear after Holm over the 9 surveys; diamond: mean of the 9 surveys.")
    print("chart in", F.OUT)


if __name__ == "__main__":
    mode = "illustration"
    if PAPER:
        mode = "paper"
    elif "talk" in sys.argv[1:]:
        mode = "talk"
    draw(pd.read_csv("results/41_visit_lists/paired.csv"), pd.read_csv("results/41_visit_lists/recall.csv"), mode)
