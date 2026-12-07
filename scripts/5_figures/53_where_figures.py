"""53  The chart of RQ2: where does the skill lie? No model is fitted.

    53  where the skill lies        (a) the split of R2 along the ladder, mean of the 9 data sets      (22)
                                    (b) the split of the top rung in each data set                     (14, 22)
                                    (c) the wrong year: rank inside villages with this season's and
                                        last season's pictures, Ridge on the monthly bands             (21, 22)
                                    (d) paper: paired crop-cut reliability and achieved R2 in Zimbabwe (22)

Writes 53_where_the_skill_lies.png. Overleaf uses the name 56_rq2_results.png for the four-panel paper
version. The three-panel talk chart gives the per-survey intervals and the between-village shares.
Run from the repository folder:   python scripts/5_figures/53_where_figures.py [paper]
"""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cropyield import author_figures
from cropyield.finetune_results import require_same_run, run_directory


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = load_module("why_figures", "scripts/5_figures/54_why_figures.py")      # colours, save(), w(): talk or paper wording
F, w, save = W.F, W.w, W.save
BLUE, ORANGE, AQUA, GRAY, INK, MUTED, LIGHT = W.BLUE, W.ORANGE, W.AQUA, W.GRAY, W.INK, W.MUTED, W.LIGHT
PAGE, DARK = "#fcfcfb", "#6b6a66"
R = Path("results")
STEPS = ["L0", "L1", "L2", "L3", "L4"]
STEP_NAMES = ["place", "+ year", "+ spectral\nfeatures", "+ frozen\nfeatures", "+ fine-tuned\nPresto"]
TOP = "L4"
MEAN = w("mean of 9", "mean of nine")
TITLE = dict(loc="left", fontsize=11.5, pad=30)                       # room for the column heads under the title


def weight(name):
    return "bold" if name == MEAN else "normal"


def panel_ladder(ax, pooled, rungs=STEPS):
    """(a) One bar per rung: the part of R2 between villages and the part inside, mean of the data sets."""
    table = pooled[pooled.scope == "all fields"].pivot(index="arm", columns="score", values="value").loc[rungs]
    x = np.arange(len(rungs))
    between, inside = table.part_between.to_numpy(), table.part_inside.to_numpy()
    inside_base = np.where(between * inside >= 0, between, 0.)
    ax.bar(x, between, width=0.66, color=BLUE, edgecolor=PAGE, linewidth=1.5, label="between villages")
    ax.bar(x, inside, bottom=inside_base, width=0.66, color=ORANGE, edgecolor=PAGE, linewidth=1.5, label="inside villages")
    ax.axhline(0, color=MUTED, lw=0.8)
    tops = np.maximum.reduce([between, inside_base + inside, np.zeros(len(x))])
    bottom = min(0, between.min(), (inside_base + inside).min())
    span = max(tops.max() - bottom, .05)
    for xi, (_, row) in zip(x, table.iterrows()):
        if min(abs(row.part_inside), abs(row.part_between)) > .08 * span:   # both parts are drawn: a number in each
            ax.text(xi, row.part_between / 2, f"{row.part_between:.2f}", ha="center", va="center", fontsize=9.5,
                    color="white", fontweight="bold")
            ax.text(xi, inside_base[xi] + row.part_inside / 2, f"{row.part_inside:.2f}", ha="center", va="center",
                    fontsize=9.5, color="white", fontweight="bold")
        ax.text(xi, tops[xi] + .025 * span, f"{row.r2:.2f}", ha="center", va="bottom", fontsize=10.5, color=INK,
                fontweight="bold")
    ax.set_xticks(x, STEP_NAMES[:len(rungs)], fontsize=8.5)
    ax.set_ylim(bottom - .06 * span, tops.max() + .33 * span)
    ax.set_ylabel(w("part of R² (mean of 9 data sets)", "part of out-of-sample R² (mean of nine surveys)"))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5)
    ax.set_title(w("the split along the ladder", "(a) the split along the ladder"), **TITLE)


def panel_data_sets(ax, metrics, parts, top_arm=TOP):
    """(b) One bar per data set: the two parts of the R2 of the top rung, and two shares beside it."""
    top = metrics[metrics.arm == top_arm].set_index("data_set").loc[F.ORDER]
    mean = parts[(parts.scope == "all fields") & (parts.arm == top_arm) & (parts.data_set == "pooled")].iloc[0]
    rows = [(F.NAMES[d], row.part_between, row.part_inside, row.s) for d, row in top.iterrows()]
    rows.append((MEAN, mean.part_between, mean.part_inside, mean.s))
    for i, (name, between, inside, s) in enumerate(rows):
        y0 = len(rows) - 1 - i - (0.5 if name == MEAN else 0.0)
        ax.barh(y0, between, height=0.62, color=BLUE, edgecolor=PAGE, linewidth=1.5)
        ax.barh(y0, inside, left=between if between * inside >= 0 else 0, height=0.62, color=ORANGE,
                edgecolor=PAGE, linewidth=1.5)
        ax.text(-0.03, y0, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5, color=INK,
                fontweight=weight(name))
        skill = f"{100 * between / (between + inside):.0f} %" if between + inside > 0 else "—"
        ax.text(1.09, y0, f"{100 * s:.0f} %", transform=ax.get_yaxis_transform(), ha="center", va="center",
                fontsize=9.5, color=DARK, fontweight=weight(name))
        ax.text(1.29, y0, skill, transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=9.5,
                color=BLUE, fontweight=weight(name))
    ax.text(1.09, 1.015, w("of the\nspread", "of the\nvariance"), transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.5, color=DARK)
    ax.text(1.29, 1.015, w("of the\nskill (R²)", "of the\nskill (R²)"), transform=ax.transAxes, ha="center",
            va="bottom", fontsize=8.5, color=BLUE)
    ax.text(1.19, 1.105, "share between villages", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5,
            color=INK)
    ax.axhline(0.25, color=LIGHT, lw=1)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_yticks([])
    ax.set_ylim(-1.0, len(rows) - 0.45)
    ax.margins(x=0.06)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(w("part of R² (top rung)", "part of out-of-sample R² (top stack)"))
    ax.set_title(w("the split in each data set", "(b) the split in each survey"), **TITLE)


def panel_wrong_year(ax, wrong_year, pairs, pooled):
    """(c) Rank inside villages with this season's and with last season's pictures (Ridge, monthly bands)."""
    ranks = wrong_year[wrong_year.model == "M"].set_index("data_set").loc[F.ORDER]
    gap = pairs[(pairs.model == "M") & (pairs.a == "true") & (pairs.b == "wrong")].set_index("data_set")
    mean = pooled[pooled.model == "M"].set_index("what")
    rows = [(F.NAMES[d], row.true, row.true_low, row.true_high, row.wrong, row.wrong_low, row.wrong_high,
             gap.loc[d, "difference"], gap.loc[d, "p_holm"] < 0.05) for d, row in ranks.iterrows()]
    difference = mean.loc["true - wrong"]
    rows.append((MEAN, mean.loc["true", "value"], mean.loc["true", "low"], mean.loc["true", "high"],
                 mean.loc["wrong", "value"], mean.loc["wrong", "low"], mean.loc["wrong", "high"],
                 difference.value, bool(difference.low > 0 or difference.high < 0)))
    for i, (name, true, t_low, t_high, wrong, w_low, w_high, diff, clear) in enumerate(rows):
        y0 = len(rows) - 1 - i - (0.5 if name == MEAN else 0.0)
        marker = "D" if name == MEAN else "o"
        ax.hlines(y0 + 0.16, t_low, t_high, color=AQUA, lw=2.2, alpha=0.85)
        ax.scatter([true], [y0 + 0.16], s=66, marker=marker, color=AQUA, edgecolor=PAGE, linewidth=1.5, zorder=3)
        ax.hlines(y0 - 0.16, w_low, w_high, color=GRAY, lw=2.2, alpha=0.9)
        ax.scatter([wrong], [y0 - 0.16], s=66, marker=marker, color=PAGE, edgecolor=DARK, linewidth=1.6, zorder=3)
        ax.text(-0.03, y0, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5,
                color=INK, fontweight=weight(name))
        ax.text(1.10, y0, f"{diff:+.2f}".replace("-", "−"), transform=ax.get_yaxis_transform(), ha="center",
                va="center", fontsize=9.5, color=INK if clear else MUTED, fontweight="bold" if clear else "normal")
    ax.text(1.10, 1.015, "this − last", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=DARK)
    ax.axhline(0.25, color=LIGHT, lw=1)
    ax.axvline(0, color=MUTED, lw=0.9)
    _, _, _, t_high, _, _, w_high, _, _ = rows[0]                     # the two markers are named in the first row
    first = len(rows) - 1
    left, right = ax.get_xlim()
    span = right - left
    label_x = max(t_high, w_high) + .04 * span
    ax.text(label_x, first + 0.25, w("this season's pictures", "this season's imagery"),
            fontsize=9, color=AQUA, va="center", fontweight="bold")
    ax.text(label_x, first - 0.25, w("the year before", "the year before"),
            fontsize=9, color=DARK, va="center", fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(-1.0, len(rows) - 0.45)
    ax.set_xlim(left, max(right, label_x + .48 * span))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(w("rank inside villages (0 = no order)", "rank correlation inside villages (0 = no order)"))
    ax.set_title(w("this season or the land?", "(c) this season's crop or the land?"), **TITLE)


def fig_where(tables=R / "22_where", ladder=R / "14_ladder", rungs=STEPS):
    if W.PAPER:
        return author_figures.rq2(pd.read_csv(ladder / "metrics.csv"), pd.read_csv(tables / "pooled.csv"),
                                  pd.read_csv(R / "21_why/wrong_year.csv"), pd.read_csv(tables / "ceiling.csv"),
                                  rungs, F.NAMES)
    fig = plt.figure(figsize=(16.5, 5.3))
    grid = fig.add_gridspec(1, 6, width_ratios=[1.12, 0.52, 1.0, 0.95, 1.0, 0.12], wspace=0.0)
    axes = [fig.add_subplot(grid[0, column]) for column in (0, 2, 4)]
    panel_ladder(axes[0], pd.read_csv(tables / "pooled.csv"), rungs)
    panel_data_sets(axes[1], pd.read_csv(ladder / "metrics.csv"), pd.read_csv(tables / "between_minus_inside.csv"), rungs[-1])
    panel_wrong_year(axes[2], pd.read_csv(R / "21_why/wrong_year.csv"), pd.read_csv(R / "21_why/pairs.csv"),
                     pd.read_csv(tables / "wrong_year_pooled.csv"))
    return fig


if __name__ == "__main__":
    require_same_run(run_directory(R), R / "14_ladder", R / "22_where")
    save(fig_where(), "53_where_the_skill_lies.png",
         "Where yield predictions capture variation, and what changes with last year's imagery",
         "Pieces 14, 21 and 22; four development folds of whole spatial clusters. (a) R² = part between + part inside, exact. "
         "(b) A village-season of one field is all 'between'. (c) Ridge on the monthly bands, the same fields and "
         "months; 95 % intervals from 2,000 re-draws of villages; bold = clear after Holm (mean: interval excludes 0).")
    print("figure in", F.OUT)
