"""54  The charts of RQ3 (pieces 31–35): one chart per question. No model is fitted.

    One chart = one file results/figures/54_<name>.png. The pieces that made its numbers are at the end of the line.
    The unit of RQ3 is the stack of the 8 linear heads; the math is tested on each of the 8 heads on its own.
    rq3_travel             the answer: the stack in local spatial folds and in a held-out country, with the top
                           stack of RQ2 as a mark; the gain of centring per survey                (22, 31, 32)
    three_targets          the central chart: tonnes, z-score, centred, both settings, 8 heads + stack (32)
    why_centring           why centring may help, 3 checks on each of the 8 heads: which side to centre, where
                           the inputs vary, a country classifier                                  (33)
    pooling_schematic      the idea in one picture: an illustration, not data
    tuning_sensitivity     stack scores by tuning procedure and the paired gain at every fixed penalty (34, 35)

Writes results/figures/54_*.png.   Run from the repository folder:   python scripts/5_figures/54_why_figures.py
With the word "paper" after it, the same charts go to results/figures/paper/ with no title and no note inside the
image (the caption of the paper carries them) and with the wording of the paper on the axes.
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from cropyield.finetune_results import require_same_run, run_directory


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F = load_module("figures", "scripts/5_figures/figure_style.py")          # the colours, fonts and save() of the paper charts
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = F.BLUE, F.ORANGE, F.AQUA, F.GRAY, F.INK, F.MUTED
LIGHT = "#e6e5e0"
R = Path("results")
NAMES = {**F.NAMES, "pooled": "Mean of nine"}
PAPER = "paper" in sys.argv


def w(talk, paper):
    """The wording of a label: for the talk charts, or for the paper."""
    return paper if PAPER else talk


def save(fig, name, title, note):
    """Talk charts: title and note in the image (figures.save). Paper charts: neither."""
    if not PAPER:
        return F.save(fig, name, title, note)
    (F.OUT / "paper").mkdir(parents=True, exist_ok=True)
    fig.savefig(F.OUT / "paper" / name, bbox_inches="tight")
    plt.close(fig)


INPUTS = ["A1", "M", "P", "GL", "GB", "OE", "AE", "TS"]     # the 8 heads of piece 31, in the order of the paper
LABEL = {"A1": "Indices", "M": "Bands", "P": "Presto", "GL": "Galileo-tiny", "GB": "Galileo-base",
         "OE": "OlmoEarth", "AE": "AlphaEarth", "TS": "TESSERA", "S": "Stack of the 8"}
TARGET = {"tonnes": ("", GRAY, "tonnes"), "z": ("z", BLUE, "z-score per survey"),
          "c": ("c", ORANGE, w("centred in the village", "village-centred"))}
ARMS = {"T": (GRAY, "tonnes"), "Z": (BLUE, "z-score per survey"), "Yc": (AQUA, "yield centred only"),
        "Xc": ("#c99a2e", "inputs centred only"), "C": (ORANGE, "both centred")}


def dot(ax, x, y, low, high, colour, filled=True, size=55, marker="o", label=None):
    ax.hlines(y, low, high, color=colour, lw=2, alpha=0.85)
    ax.scatter([x], [y], s=size, marker=marker, zorder=3, label=label, linewidth=1.5,
               color=colour if filled else "#fcfcfb", edgecolor="#fcfcfb" if filled else colour)


def stack_divider(ax, rows):
    """A thin line under the stack, which is the first row."""
    ax.axhline(len(rows) - 1.5, color=LIGHT, lw=1.2)


# ---------------------------------------------------------------- the main test with intervals

def clear(line):
    """The 95 % interval of a difference excludes 0."""
    return line.low > 0 or line.high < 0


def legend_above(ax, handles):
    """A one-line legend just above the panel, under its title. handles = [(marker kwargs, label), ...]."""
    for kwargs, label in handles:
        ax.scatter([], [], label=label, **kwargs)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 0.99), ncol=len(handles), frameon=False, fontsize=7.5,
              handletextpad=0.2, columnspacing=0.8, borderaxespad=0)


HOME, ABROAD = dict(s=26, color=BLUE), dict(s=26, color=ORANGE)


def fig_rq3_travel(pooled32, families, where22):
    """What travels, for the stack. (a) The order of villages and the order inside villages, at home and abroad,
    for the three targets; dotted: the top stack of RQ2 in local spatial folds (piece 22).
    (b) The gain of the centred stack over the tonnes stack abroad, per survey."""
    p = pooled32[pooled32.input == "S"].set_index(["setting", "model", "score"])
    rows = [("tonnes", "rank_between", "Village-season means\n(tonnes)"),
            ("tonnes", "rank_inside", "Field deviations\n(tonnes)"),
            ("z", "rank_inside", "Field deviations\n(survey z-score)"),
            ("c", "rank_inside", "Field deviations\n(village-centred)")]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.75})
    ax = axes[0]
    for i, (model, score, _) in enumerate(rows):
        y0 = len(rows) - 1 - i
        for setting, colour, shift in [("village", BLUE, 0.16), ("country", ORANGE, -0.16)]:
            line = p.loc[(setting, model, score)]
            dot(ax, line["mean"], y0 + shift, line.low, line.high, colour, size=26)
    ax.axhline(len(rows) - 1.5, color=LIGHT, lw=1)
    rq2 = where22[(where22.arm == "L4") & (where22.score == "rank_inside") & (where22.scope == "all fields")].value.iloc[0]
    ax.vlines(rq2, -0.45, len(rows) - 1.55, color=INK, lw=0.9, ls=":")
    ax.text(rq2 + 0.012, -0.5, w("top stack of RQ2", "top stack of RQ2"), fontsize=6.5, color=INK, va="bottom")
    ax.set_yticks(range(len(rows))[::-1], [label for _, _, label in rows], fontsize=8)
    ax.set_xlim(0, 0.68)
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel(w("rank correlation (mean of 9 data sets)", "rank correlation (mean of nine surveys)"), fontsize=8.5)
    ax.set_title(w("(a) the stack at home and abroad", "(a) Ranking in each setting"), loc="left", fontsize=9,
                 fontweight="bold", color=INK, pad=17)
    legend_above(ax, [(HOME, w("home", "local spatial folds")), (ABROAD, w("abroad", "held-out country"))])

    ax = axes[1]
    fam = families[(families.setting == "country") & (families.a == "Sc") & (families.b == "S")].set_index("data_set")
    rows = F.ORDER + ["pooled"]
    for i, data_set in enumerate(rows):
        y0 = len(rows) - 1 - i
        if data_set == "pooled":
            line = p.loc[("country", "c - tonnes", "rank_inside")]
            dot(ax, line["mean"], y0, line.low, line.high, ORANGE, filled=True, size=40, marker="D")
        else:
            line = fam.loc[data_set]
            dot(ax, line.difference, y0, line.low, line.high, ORANGE, filled=line.p_holm < 0.05, size=26)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.axhline(0.5, color=LIGHT, lw=1)
    ax.set_yticks(range(len(rows))[::-1], [NAMES[d] for d in rows], fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlabel(w("centred stack − tonnes stack, abroad", "centred minus tonnes, held-out country"), fontsize=8.5)
    ax.set_title(w("(b) gain of centring abroad, per survey", "(b) Centring gain by survey"),
                 loc="left", fontsize=9, fontweight="bold", color=INK, pad=17)
    legend_above(ax, [(ABROAD, "Holm p < .05"), (dict(s=26, color="#fcfcfb", edgecolor=ORANGE, linewidth=1.5),
                                                 "Holm p ≥ .05")])
    for axis in axes:
        axis.grid(False, axis="y")
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
    save(fig, "54_rq3_travel.png", "The village-centred stack has the highest mean field-deviation rank score abroad",
         "Stack of the 8 linear heads (pieces 31, 32), folds 1-4. Lines: 95 % intervals from 2,000 re-draws of whole "
         "villages. (b) Paired difference on the same fields; filled: "
         "clear after Holm over the 9 surveys; diamond: mean of the 9 surveys.")


# ---------------------------------------------------------------- three targets

def fig_three_targets(pooled32):
    """The central chart of RQ3: tonnes, z-score and centred, for each of the 8 heads and their stack, at home and
    abroad (rank inside villages, mean of 9 data sets, 95 % interval)."""
    p = pooled32[(pooled32.score == "rank_inside") & pooled32.model.isin(list(TARGET))
                 & pooled32.setting.isin(["village", "country"])]
    rows = ["S"] + INPUTS
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.65), sharex=True, sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, setting, title in [(axes[0], "village", "(a) Buffered folds within each survey"),
                               (axes[1], "country", "(b) Held-out country")]:
        for i, inp in enumerate(rows):
            y0 = len(rows) - 1 - i
            for (model, (_, colour, label)), shift in zip(TARGET.items(), [0.24, 0.0, -0.24]):
                line = p[(p.setting == setting) & (p.input == inp) & (p.model == model)].iloc[0]
                dot(ax, line["mean"], y0 + shift, line.low, line.high, colour, size=40 if inp == "S" else 20,
                    marker="D" if inp == "S" else "o")
        stack_divider(ax, rows)
        ax.set_yticks(range(len(rows))[::-1], [LABEL[r] for r in rows], fontsize=8)
        ax.set_xlim(min(0.05, p.low.min() - 0.01), max(0.34, p.high.max() + 0.01))
        ax.set_xticks([0.1, 0.15, 0.2, 0.25, 0.3])
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK, pad=17)
    fig.supxlabel(w("Rank correlation of field deviations (mean of nine surveys)",
                    "Spearman correlation of field deviations (mean of nine surveys)"), fontsize=8.5, y=0.01)
    legend_above(axes[1], [(dict(s=26, color=colour), label) for _, colour, label in TARGET.values()])
    save(fig, "54_three_targets.png", "How the three fits rank fields in each setting",
         "Bars give 95% intervals for each score from 2,000 village resamples. The z-score standardises training "
         "yields by survey. The centred fit subtracts village-season means from both inputs and yields and trains "
         "on cells with at least three fields in the outer training set.")


# ---------------------------------------------------------------- why: the three checks of piece 33 in one chart

def fig_why(paired33, shares, classifier):
    """Why centring may help, the three checks of piece 33 on each of the 8 inputs.
    (a) which side to centre, held-out country: each head minus the head with both sides centred (C).
    (b) where the inputs vary: the spread of each input and of the yield, split into four nested levels.
    (c) a linear classifier tells the country from the raw input, hardly from the village-centred input."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.05), sharey=True)
    fig.subplots_adjust(left=0.11, right=0.99, wspace=0.18, top=0.80)
    rows = INPUTS + ["yield"]
    y = np.arange(len(rows))[::-1]
    axes[0].set_yticks(y, [LABEL.get(i, "Observed yield") for i in rows], fontsize=8)
    titles = ["(a) Which side to centre", "(b) Where variation lies", "(c) Predicting country"]
    for ax, title in zip(axes, titles):
        ax.grid(False, axis="y")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylim(-0.58, len(rows)-0.38)
        ax.axhline(0.5, color=LIGHT, lw=0.9)
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", color=INK, pad=18)

    def legend(ax, ncol):
        ax.legend(loc="lower left", bbox_to_anchor=(-0.015, 1.02), ncol=ncol, frameon=False, fontsize=6.8,
                  handlelength=0.8, handletextpad=0.25, columnspacing=0.50, borderaxespad=0.0)

    ax = axes[0]
    d = paired33[(paired33.setting == "country") & (paired33.data_set == "pooled") & (paired33.b == "C")]
    d = d.set_index(["input", "a"]).sort_index()
    shown = {"T": (GRAY, "neither"), "Yc": (AQUA, "yield only"), "Xc": ("#c99a2e", "inputs only")}
    for inp, y0 in zip(INPUTS, y):
        for (arm, (colour, _)), shift in zip(shown.items(), [0.22, 0.0, -0.22]):
            line = d.loc[(inp, arm)]
            dot(ax, line.value, y0 + shift, line.low, line.high, colour, size=17)
    ax.axvline(0, color=MUTED, lw=0.9, ls="--")
    ax.set_xlabel("Rank difference vs. both centred", fontsize=8)
    for colour, label in shown.values():
        ax.scatter([], [], s=14, color=colour, label=label)
    legend(ax, 3)

    ax = axes[1]
    parts = ["between countries", "between data sets", "between villages", "inside villages"]
    names = ["country", "survey", "village", "within"]
    colours = [ORANGE, "#c99a2e", BLUE, GRAY]
    for k, row in enumerate(rows):
        y0 = len(rows) - 1 - k
        values = (shares[shares.of == "yield"] if row == "yield" else
                  shares[(shares.of == "input") & (shares.input == row)])[parts].iloc[0]
        left = 0.0
        for part, colour, name in zip(parts, colours, names):
            ax.barh(y0, values[part], left=left, color=colour, height=0.62, label=name if k == 0 else None)
            left += values[part]
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("Share of variance", fontsize=8)
    legend(ax, 4)

    ax = axes[2]
    raw = classifier[classifier.inputs == "as it is"].set_index("input").balanced_accuracy
    cen = classifier[classifier.inputs == "centred in its village"].set_index("input").balanced_accuracy
    ax.hlines(y[:-1], cen.loc[INPUTS], raw.loc[INPUTS], color=LIGHT, lw=2.4)
    ax.scatter(raw.loc[INPUTS], y[:-1], s=18, color=GRAY, label="raw input", zorder=3)
    ax.scatter(cen.loc[INPUTS], y[:-1], s=18, color=ORANGE, label="centred input", zorder=3)
    ax.axvline(classifier.chance.iloc[0], color=MUTED, lw=0.9, ls="--", label="chance")
    ax.set_xlim(0, 1.035)
    ax.set_xticks([0, 0.5, 1])
    ax.set_xlabel("Balanced accuracy", fontsize=8)
    legend(ax, 3)
    save(fig, "54_why_centring.png", "Why centring may help: three checks on each of the 8 inputs",
         "Piece 33. (a) Held-out country, mean of the 9 surveys, 95 % intervals from 2,000 re-draws of villages: "
         "centring the yield only or the inputs only ranks like centring both; tonnes loses. (b) The spread of each "
         "standardised input number and of the yield, in four nested levels. (c) Five folds of whole villages.")


# ---------------------------------------------------------------- the idea in one picture (made-up points)

def fig_schematic():
    """An illustration, NOT data: three villages with the same slope inside, and another slope through all points.
    (a) the fields as they are: a line fitted to all points bends away from the slope inside the villages;
    (b) each village minus its own mean: the three clouds lie on top of each other and one slope is left."""
    rng = np.random.default_rng(7)
    inside_slope = 0.9
    villages = [("village A", BLUE, 1.2, 2.5), ("village B", ORANGE, 3.2, 3.2), ("village C", AQUA, 5.2, 3.4)]
    clouds = []
    for name, colour, x_mean, y_mean in villages:
        x = rng.normal(0, 0.55, 26)
        clouds.append((name, colour, x_mean, y_mean, x, inside_slope * x + rng.normal(0, 0.22, 26)))
    all_x = np.concatenate([x_mean + x for _, _, x_mean, _, x, _ in clouds])
    all_y = np.concatenate([y_mean + y for _, _, _, y_mean, _, y in clouds])
    pooled_slope, pooled_constant = np.polyfit(all_x, all_y, 1)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    for name, colour, x_mean, y_mean, x, y in clouds:
        ax.scatter(x_mean + x, y_mean + y, s=16, color=colour, alpha=0.75, edgecolor="#fcfcfb", linewidth=0.4,
                   label=name)
        ends = np.array([-1.1, 1.1])
        ax.plot(x_mean + ends, y_mean + inside_slope * ends, color=colour, lw=2.2)
    ends = np.array([all_x.min() - 0.2, all_x.max() + 0.2])
    ax.plot(ends, pooled_constant + pooled_slope * ends, color=INK, lw=2.4, ls="--")
    ax.annotate(w("one line through all fields\n(a model trained on tonnes)", "one line through all fields\n(model trained on tonnes)"),
                xy=(2.2, pooled_constant + pooled_slope * 2.2), xytext=(1.9, 1.35), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate(w("inside each village:\nthe same, steeper slope", "inside each village:\nthe same, steeper slope"),
                xy=(1.2 + 0.8, 2.5 + inside_slope * 0.8), xytext=(0.0, 4.75), fontsize=9, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.set_xlabel(w("what the satellite sees (one number)", "satellite feature (one of many dimensions)"))
    ax.set_ylabel(w("yield (t/ha)", "yield (t/ha)"))
    ax.set_ylim(1.0, 5.6)
    ax.set_title(w("the fields as they are", "(a) pooled villages, yield in tonnes"), loc="left", fontsize=10.5)
    ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=1, handletextpad=0.2)

    ax = axes[1]
    for name, colour, _, _, x, y in clouds:
        ax.scatter(x - x.mean(), y - y.mean(), s=16, color=colour, alpha=0.75, edgecolor="#fcfcfb", linewidth=0.4)
    centred_x = np.concatenate([x - x.mean() for *_, x, _ in clouds])
    centred_y = np.concatenate([y - y.mean() for *_, y in clouds])
    centred_slope = np.polyfit(centred_x, centred_y, 1)[0]
    ends = np.array([-1.4, 1.4])
    ax.plot(ends, centred_slope * ends, color=INK, lw=2.4)
    ax.annotate(w("one line through all fields\n= the slope inside villages", "one line through all fields\n= the slope inside villages"),
                xy=(0.9, centred_slope * 0.9), xytext=(-1.45, 1.25), fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.axvline(0, color=MUTED, lw=0.6)
    ax.set_xlabel(w("the same number minus its village mean", "feature minus its village mean"))
    ax.set_ylabel(w("yield minus its village mean (t/ha)", "yield minus its village mean (t/ha)"))
    ax.set_ylim(-2.0, 2.0)
    ax.set_title(w("each village minus its own mean", "(b) the same fields, village-centred"), loc="left", fontsize=10.5)
    save(fig, "54_pooling_schematic.png", "The idea in one picture: a line through all villages is not the line inside a village",
         f"An illustration with made-up points, not data. Inside each village the slope is {inside_slope}; the line through all "
         f"points has slope {pooled_slope:.2f} (it bends, it does not reverse); after centring it is {centred_slope:.2f}.")
    return pooled_slope, centred_slope


# ---------------------------------------------------------------- penalty selection and stack weights

PROTOCOLS = {"spatial": "Spatial folds (main)", "original": "Response formed once",
             "felix": "Country folds for penalties", "country_weights": "Country folds for weights",
             "clusters": "Five spatial cluster folds"}


def include_clusters(protocols, clusters):
    """Append only the matched held-out-country estimates, excluding the local and interaction rows."""
    added = clusters[(clusters.data_set == "pooled") & (clusters.setting == "abroad")]
    if added.empty:
        raise ValueError("No pooled held-out-country scores in the cluster comparison")
    return pd.concat([protocols, added.assign(protocol="clusters")], ignore_index=True)


def tuned_scores(ax, protocols):
    """Give the two scores beside the paired contrast, so a weaker comparator is visible."""
    data = protocols[protocols.data_set == "pooled"].set_index(["protocol", "metric", "arm"])
    if not data.index.is_unique:
        raise ValueError("Duplicate tuning scores")
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    heading = dict(fontsize=9.4, fontweight="bold", va="center", color=INK)
    subhead = dict(fontsize=8, va="center", color=MUTED)
    ax.text(0, 0.93, "(a)  Tuned penalties", **heading)
    ax.text(0, 0.72, "Procedure", **subhead)
    keys = list(PROTOCOLS) if "clusters" in data.index.get_level_values("protocol") else list(PROTOCOLS)[:-1]
    ys = np.linspace(0.55, 0.065, len(keys))
    half = 0.5 * (ys[0] - ys[1])
    ax.axhspan(ys[0] - half, ys[0] + half, color="#e8f1fb")
    for y, key in zip(ys, keys):
        ax.text(0, y, PROTOCOLS[key], fontsize=8.2, va="center")
    groups = [("rank_inside", "Rank of field deviations", (0.29, 0.37, 0.43), 1, 3),
              ("recall", "Recall of weakest fifth (%)", (0.695, 0.77, 0.82), 100, 1)]
    for metric, label, (xt, xc, xdiff), scale, digits in groups:
        ax.text(xt - 0.025, 0.93, label, **heading)
        ax.text(xt, 0.72, "Tonnes", ha="center", **subhead)
        ax.text(xc, 0.72, "Centred", ha="center", **subhead)
        ax.text(xdiff, 0.72, "Gain [95% interval]", **subhead)
        for y, key in zip(ys, keys):
            for x, arm in [(xt, "T"), (xc, "C")]:
                value = scale * data.loc[(key, metric, arm), "value"]
                ax.text(x, y, f"{value:.{digits}f}", ha="center", va="center", fontsize=8.2)
            diff = data.loc[(key, metric, "C-T")]
            gain, lo, hi = (scale * diff[k] for k in ["value", "low", "high"])
            text = f"{gain:+.{digits}f}  [{lo:.{digits}f}, {hi:.{digits}f}]".replace("-", "−")
            ax.text(xdiff, y, text, va="center", fontsize=8.2)
    ax.hlines([0.83, 0], 0, 1, color=LIGHT, lw=1)


def tuning_figure(grid, protocols):
    """Compare the two arms in country holdouts and show the entire common-penalty grid."""
    fig = plt.figure(figsize=(7.55, 4.35))
    tuned_scores(fig.add_axes([0.025, 0.61, 0.95, 0.365]), protocols)
    fig.text(0.025, 0.526, "(b)  Fixed common penalty", fontsize=9.4, fontweight="bold")
    grid = grid[(grid.data_set == "pooled") & (grid.arm == "C-T")]
    alphas = np.sort(grid.alpha.unique())
    panels = [("rank_inside", "Gain in rank of field deviations", 1), ("recall", "Gain in recall (percentage points)", 100)]
    rules = [("spatial", "Spatial folds for weights", BLUE, "o", "-"),
             ("country", "Country folds for weights", ORANGE, "D", "--")]
    for left, (metric, label, scale) in zip([0.076, 0.565], panels):
        ax = fig.add_axes([left, 0.117, 0.406, 0.31])
        for rule, title, colour, marker, style in rules:
            curve = grid[(grid.metric == metric) & (grid.weight_rule == rule)].sort_values("alpha")
            if len(alphas) != 17 or not np.array_equal(curve.alpha.to_numpy(), alphas):
                plt.close(fig)
                raise ValueError(f"Incomplete 17-penalty grid for {metric} and {rule}")
            value, low, high = (curve[k].to_numpy() * scale for k in ["value", "low", "high"])
            ax.fill_between(alphas, low, high, color=colour, alpha=0.12, lw=0)
            ax.plot(alphas, value, color=colour, marker=marker, ls=style, lw=1.4,
                    markersize=3.3, markeredgecolor=colour, label=title, zorder=3)
        ax.set_xscale("log")
        ax.set_xticks(alphas[::4])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=8)
        ax.axhline(0, color=MUTED, lw=0.9, ls=":")
        ax.margins(x=0.02)
        ax.grid(False, axis="x")
        ax.spines["left"].set_visible(False)
        ax.set_title(label, loc="left", fontsize=8.5)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="center right", bbox_to_anchor=(0.98, 0.54), frameon=False,
               fontsize=8, columnspacing=1.2, handlelength=2, handletextpad=0.45, borderaxespad=0)
    fig.text(0.53, 0.013, r"Common ridge penalty $\lambda$", ha="center", fontsize=8.5)
    return fig


if __name__ == "__main__":
    require_same_run(run_directory(R), R / "22_where")
    F.OUT.mkdir(parents=True, exist_ok=True)
    print("schematic slopes (pooled, centred):", fig_schematic())
    p33 = R / "33_why_centring"
    pooled32 = pd.read_csv(R / "32_transfer_split/pooled.csv")
    fig_rq3_travel(pooled32, pd.read_csv(R / "31_targets/families.csv"), pd.read_csv(R / "22_where/pooled.csv"))
    fig_three_targets(pooled32)
    fig_why(pd.read_csv(p33 / "paired.csv"), pd.read_csv(p33 / "place_shares.csv"),
            pd.read_csv(p33 / "place_classifier.csv"))
    p34 = R / "34_tuning_checks"
    protocols = include_clusters(pd.read_csv(p34 / "protocols.csv"), pd.read_csv(R / "35_cluster_check/comparison.csv"))
    sensitivity = tuning_figure(pd.read_csv(p34 / "fixed_lambda.csv"), protocols)
    save(sensitivity, "54_tuning_sensitivity.png", "How much does tuning change the centring gain?",
         "Held-out countries, equally weighted surveys (pieces 34 and 35). Gains are centred minus tonnes. "
         "Intervals and bands are pointwise 95% intervals from 2,000 paired village resamples.")
    print("figures in", F.OUT)
