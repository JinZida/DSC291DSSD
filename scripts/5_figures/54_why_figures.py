"""54  The charts of pieces 33 and 37, with intervals of pieces 31 to 33: one chart per question. No model is fitted.

    One chart = one file results/figures/54_<name>.png. The pieces that made its numbers are at the end of the line.
    bootstrap_main_test    the main test with its intervals: GLc - GL and GLz - GL abroad          (31, 32)
    three_targets          tonnes, z-score, centred: rank inside, home and abroad, A1 / M / GL     (32)
    visits_with_intervals  the weakest fifth found abroad: GL, GLz, GLc, chance (not in the paper) (33)
    what_travels           which skill travels: 4 scores, home -> abroad                           (33)
    centre_what            why: centre the yield, the inputs, or both? 7 Ridge heads               (33)
    bend                   why: the bend of the slope, rank / rank of C against the cosine to C    (33)
    gl_is_mostly_where     why: GL is mostly "where": spread shares, country classifier            (33)
    trees_regularisation   boosted trees, weak to strong regularisation                            (37)
    nets_weight_decay      neural nets, weak to strong weight decay                                (37)
    every_family           every family in one picture (not in the paper)                          (33, 37)
    pooling_schematic      the idea in one picture: an illustration, not data

Writes results/figures/54_*.png.   Run from the repository folder:   python scripts/5_figures/54_why_figures.py
With the word "paper" after it, the same charts go to results/figures/paper/ with no title and no note inside the
image (the caption of the paper carries them) and with the wording of the paper on the axes.
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F = load_module("figures", "scripts/5_figures/figure_style.py")          # the colours, fonts and save() of the paper charts
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = F.BLUE, F.ORANGE, F.AQUA, F.GRAY, F.INK, F.MUTED
LIGHT = "#e6e5e0"
R = Path("results")
NAMES = {**F.NAMES, "pooled": "mean of 9"}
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


ARMS = {"T": w("T   tonnes (Model 1)", "Tonnes"), "Z": w("Z   z-score per survey", "z-score per survey"),
        "Yc": w("Yc  only the yield centred", "Yield centred only"),
        "Xc": w("Xc  only the inputs centred", "Inputs centred only"),
        "Xc3": w("Xc3 inputs centred, rows of C", "Inputs centred only (rows of centred head)"),
        "MU": w("MU  inputs split: inside + village mean", "Mundlak: within part and village mean"),
        "C": w("C   both centred (Model 2)", "Both centred")}
ARM_ORDER = ["T", "Z", "Yc", "MU", "Xc", "Xc3", "C"]


def dot(ax, x, y, low, high, colour, filled=True, size=55, marker="o", label=None):
    ax.hlines(y, low, high, color=colour, lw=2, alpha=0.85)
    ax.scatter([x], [y], s=size, marker=marker, zorder=3, label=label, linewidth=1.5,
               color=colour if filled else "#fcfcfb", edgecolor="#fcfcfb" if filled else colour)


# ---------------------------------------------------------------- 21 the main test with intervals

def fig_main_test(families, pooled32):
    fam = families[(families.setting == "country") & (families.b == "GL") & families.a.isin(["GLc", "GLz"])]
    rows = F.ORDER + ["pooled"]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    for i, data_set in enumerate(rows):
        y0 = len(rows) - 1 - i
        for a, colour, shift in [("GLc", ORANGE, 0.17), ("GLz", BLUE, -0.17)]:
            if data_set == "pooled":
                line = pooled32[(pooled32.setting == "country") & (pooled32.input == "GL") &
                                (pooled32.model == {"GLc": "c - tonnes", "GLz": "z - tonnes"}[a]) &
                                (pooled32.score == "rank_inside")].iloc[0]
                dot(ax, line["mean"], y0 + shift, line.low, line.high, colour, True, 90, "D")
                ax.text(line.high + 0.006, y0 + shift, f"{line['mean']:+.3f} [{line.low:.3f}, {line.high:.3f}]",
                        va="center", fontsize=8, color=colour)
                continue
            line = fam[(fam.data_set == data_set) & (fam.a == a)].iloc[0]
            dot(ax, line.difference, y0 + shift, line.low, line.high, colour, line.p_holm < 0.05)
    ax.axvline(0, color=MUTED, lw=1)
    ax.axhline(0.55, color=LIGHT, lw=1)
    ax.set_yticks(range(len(rows))[::-1], [NAMES[d] for d in rows])
    ax.scatter([], [], color=ORANGE, label=w("centred target (GLc) minus tonnes (GL)", "village-centred minus tonnes"))
    ax.scatter([], [], color=BLUE, label=w("z-score target (GLz) minus tonnes (GL)", "z-score minus tonnes"))
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    ax.set_xlabel(w("change in rank inside villages, new country (Spearman)   better →",
                    "change in within-village rank correlation, held-out country"))
    save(fig, "54_bootstrap_main_test.png", "Intervals: the centred target beats tonnes; the z-score helps less",
           "Galileo-tiny + Ridge, leave one country out, folds 1-4. Line = 95 % interval from 2,000 re-draws of whole "
           "villages, paired (same fields, same draws). Filled = clear after Holm over 9 data sets. Diamond = mean of "
           "the 9 data sets in each re-draw (pieces 31 and 32).")


# ---------------------------------------------------------------- 22 three targets

def fig_three_targets(pooled32):
    p = pooled32[(pooled32.score == "rank_inside") & pooled32.model.isin(["tonnes", "z", "c"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    inputs = {"A1": "season indices (A1)", "M": "monthly bands (M)", "GL": "Galileo-tiny (GL)"}
    for ax, setting, title in [(axes[0], "village", w("home: unseen villages of the same survey",
                                                      "(a) home: unseen villages of the own survey")),
                               (axes[1], "country", w("abroad: a country that never trained",
                                                      "(b) abroad: held-out country"))]:
        for i, inp in enumerate(inputs):
            y0 = 2 - i
            for model, colour, shift, label in [("tonnes", GRAY, 0.22, "tonnes"), ("z", BLUE, 0.0, "z-score per survey"),
                                                ("c", ORANGE, -0.22, w("centred in the village", "village-centred"))]:
                line = p[(p.setting == setting) & (p.input == inp) & (p.model == model)].iloc[0]
                dot(ax, line["mean"], y0 + shift, line.low, line.high, colour, label=label if i == 0 else None)
        ax.set_yticks([2, 1, 0], list(inputs.values()))
        ax.set_xlim(0.05, 0.3)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel(w("rank inside villages (mean of 9 data sets)",
                        "within-village rank correlation (mean of nine surveys)"))
    axes[1].legend(loc="upper left", frameon=False, fontsize=8.5)
    save(fig, "54_three_targets.png", "Tonnes, z-score or centred: equal at home, apart abroad",
           "Ridge heads, folds 1-4; 95 % interval from 2,000 re-draws of villages (piece 32). The z-score removes the "
           "level and the spread of each survey; centring removes the level of each village-season.")


# ---------------------------------------------------------------- 23 visits

def fig_visits(visits):
    rows = F.ORDER + ["pooled"]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    for i, data_set in enumerate(rows):
        y0 = len(rows) - 1 - i
        part = visits[visits.data_set == data_set].set_index("arm")
        ax.plot([part.loc["chance", "value"]] * 2, [y0 - 0.35, y0 + 0.35], color=INK, lw=1.5)
        for arm, colour, shift in [("GL", GRAY, 0.22), ("GLz", BLUE, 0.0), ("GLc", ORANGE, -0.22)]:
            line = part.loc[arm]
            dot(ax, line.value, y0 + shift, line.low, line.high, colour, True, 90 if data_set == "pooled" else 50,
                "D" if data_set == "pooled" else "o")
    diff = visits[visits.arm == "GLc - GL"].iloc[0]
    ax.axhline(0.55, color=LIGHT, lw=1)
    ax.set_yticks(range(len(rows))[::-1], [NAMES[d] for d in rows])
    ax.plot([], [], color=INK, lw=1.5, label="a random list (chance)")
    for arm, colour, label in [("GL", GRAY, "tonnes (GL)"), ("GLz", BLUE, "z-score (GLz)"), ("GLc", ORANGE, "centred (GLc)")]:
        ax.scatter([], [], color=colour, label=label)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    ax.set_xlabel("share of the weakest fifth found when a fifth of each village is visited   better →")
    save(fig, "54_visits_with_intervals.png",
           f"Visit lists in a new country: centred finds {100 * diff.value:.1f} points more of the weakest fifth",
           f"One list per village-season of 5+ fields (visit_rules.py), leave one country out. GLc - GL pooled: "
           f"{diff.value:+.3f}, 95 % interval [{diff.low:.3f}, {diff.high:.3f}], p = {diff.p:.3f}. Lines = 95 % "
           f"intervals from 2,000 re-draws of villages; diamond = mean of 9 data sets (piece 33).")


# ---------------------------------------------------------------- 24 which skill travels

def fig_what_travels(every):
    scores_ = {"pearson": w("Pearson r of the yield\n(the level, all fields)", "(a) Pearson r, all fields\n(level)"),
               "spearman": w("Spearman of the yield\n(the order of all fields)",
                             "(b) Spearman, all fields\n(overall order)"),
               "rank_between": w("rank between villages\n(the order of the village means)",
                                 "(c) rank between villages\n(order of village means)"),
               "rank_inside": w("rank inside villages\n(the order of the fields)",
                                "(d) rank within villages\n(order of neighbouring fields)")}
    rows = [i + t for i in ["A1", "M", "GL"] for t in ["", "z", "c"]]
    labels = {"": "tonnes", "z": "z-score", "c": "centred"}
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.6), sharey=True)
    for ax, (score, title) in zip(axes, scores_.items()):
        for i, arm in enumerate(rows):
            y0 = len(rows) - 1 - i
            home = every[(every.setting == "village") & (every.arm == arm) & (every.score == score)]
            abroad = every[(every.setting == "country") & (every.arm == arm) & (every.score == score)]
            if home.empty:
                continue
            h, a = home.iloc[0], abroad.iloc[0]
            ax.annotate("", xy=(a.value, y0), xytext=(h.value, y0),
                        arrowprops=dict(arrowstyle="->", color=ORANGE if a.value >= h.value else GRAY, lw=1.8))
            ax.scatter([h.value], [y0], s=45, color=BLUE, zorder=3, edgecolor="#fcfcfb", linewidth=1.2)
            ax.scatter([a.value], [y0], s=45, color=ORANGE, zorder=3, edgecolor="#fcfcfb", linewidth=1.2)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK)
        ax.set_xlim(-0.05, 0.6)
        ax.axvline(0, color=MUTED, lw=0.8)
    inputs = w({"A1": "A1", "M": "M", "GL": "GL"}, {"A1": "Indices", "M": "Bands", "GL": "Galileo"})
    axes[0].set_yticks(range(len(rows))[::-1], [f"{inputs[a.rstrip('zc')]}, {labels[a[len(a.rstrip('zc')):]]}"
                                                for a in rows])
    axes[0].scatter([], [], color=BLUE, label="home")
    axes[0].scatter([], [], color=ORANGE, label="abroad")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    for ax in axes:
        ax.set_xlabel(w("correlation (mean of 9)", "correlation (mean of nine surveys)"))
    fig.subplots_adjust(top=0.80)
    save(fig, "54_what_travels.png", "Which skill travels to a new country? The order inside villages, not the level",
           "Piece 31's saved predictions, scored four ways (piece 33); arrow = home -> abroad. A centred head has no "
           "level and no village order by design, so it is shown only inside villages. Intervals in "
           "results/33_why_centring/every_score.csv (500 re-draws of villages).")


# ---------------------------------------------------------------- 25 centre what?

def fig_centring_2x2(pooled33, paired33):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, arm in enumerate(ARM_ORDER):
        y0 = len(ARM_ORDER) - 1 - i
        for setting, colour, shift in [("village", BLUE, 0.15), ("country", ORANGE, -0.15)]:
            line = pooled33[(pooled33.setting == setting) & (pooled33.arm == arm)].iloc[0]
            dot(ax, line.value, y0 + shift, line.low, line.high, colour)
        if arm != "T":
            d = paired33[(paired33.setting == "country") & (paired33.data_set == "pooled") & (paired33.a == arm) &
                         (paired33.b == "T")].iloc[0]
            ax.text(0.305, y0 - 0.15, f"{d.value:+.3f} [{d.low:+.3f}, {d.high:+.3f}]", va="center", fontsize=8,
                    color=ORANGE)
    ax.text(0.305, len(ARM_ORDER) - 0.45, w("abroad minus T", "abroad: difference to tonnes"), fontsize=8,
            color=MUTED)
    ax.set_yticks(range(len(ARM_ORDER))[::-1], [ARMS[a] for a in ARM_ORDER])
    ax.set_xlim(0.1, 0.38)
    ax.scatter([], [], color=BLUE, label="home")
    ax.scatter([], [], color=ORANGE, label=w("abroad (new country)", "abroad (held-out country)"))
    ax.legend(loc="lower left", frameon=False, fontsize=8.5)
    ax.set_xlabel(w("rank inside villages (mean of 9 data sets, 95 % interval)",
                    "within-village rank correlation (mean of nine surveys, 95 % interval)"))
    save(fig, "54_centre_what.png", "Why it works, test 1: take the village part out of EITHER side",
           "Galileo-tiny + Ridge (piece 33). A tonnes slope learns from the cross-product of inputs and yield, and "
           "abroad most of it is between villages and countries. Centring the yield (Yc), the inputs (Xc, Xc3), both "
           "(C), or giving the village means their own slope (MU) removes that part: all reach the same rank. The "
           "z-score removes only the survey part, so it gets half way. 2,000 paired re-draws of villages.")


# ---------------------------------------------------------------- 26 the bend

def fig_bend(bend):
    b = bend[bend.setting == "country"]
    rank_c = b[b.arm == "C"].set_index("data_set").rank_inside
    b = b.assign(ratio=b.rank_inside / b.data_set.map(rank_c))
    colours = {"T": GRAY, "Z": BLUE, "Yc": AQUA, "MU": "#7b61c9", "Xc": "#c99a2e", "Xc3": "#8a6d1f", "C": ORANGE}
    fig, ax = plt.subplots(figsize=(6.4, 5))
    ax.plot([0, 1.05], [0, 1.05], color=LIGHT, lw=2, zorder=1)
    for arm in ARM_ORDER:
        part = b[b.arm == arm]
        ax.scatter(part.cos_to_C, part.ratio, s=40, color=colours[arm], label=ARMS[arm], zorder=3,
                   edgecolor="#fcfcfb", linewidth=1)
    spearman = b[b.arm != "C"][["cos_to_C", "ratio"]].corr(method="spearman").iloc[0, 1]
    ax.set_xlabel(w("cosine of the head's inside-village predictions with those of C",
                    "correlation of within-village predictions with the centred head"))
    ax.set_ylabel(w("rank inside villages / rank of C", "within-village rank relative to the centred head"))
    ax.set_xlim(0, 1.05)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)
    save(fig, "54_bend.png", "Why it works, test 2: a head ranks as well as it points like C",
           f"Abroad, one dot per head and data set (piece 33). Grey line = rank exactly cos x rank of C, the math for a "
           f"linear head. Spearman of the two axes (C left out): {spearman:.2f}.")


# ---------------------------------------------------------------- 27 GL is mostly "where"

def fig_place(shares, classifier, prediction_shares):
    parts = ["between countries", "between data sets", "between villages", "inside villages"]
    colours = [ORANGE, "#c99a2e", BLUE, GRAY]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.4, 0.8, 1.2]})
    ax = axes[0]
    gl = shares[shares.column != "yield"][parts].mean()
    yl = shares[shares.column == "yield"][parts].iloc[0]
    shown = dict(zip(parts, w(parts, ["between countries", "between surveys", "between villages", "within villages"])))
    for y0, values in [(1, gl), (0, yl)]:
        left = 0.0
        for part, colour in zip(parts, colours):
            ax.barh(y0, values[part], left=left, color=colour, height=0.55, label=shown[part] if y0 == 1 else None)
            if values[part] > 0.06:
                ax.text(left + values[part] / 2, y0, f"{values[part]:.0%}", ha="center", va="center", color="white",
                        fontsize=9, fontweight="bold")
            left += values[part]
    ax.set_yticks([1, 0], [w("Galileo-tiny numbers\n(mean of 192)", "Galileo-tiny embedding\n(mean of 192 dimensions)"),
                           "maize yield"])
    ax.set_xlim(0, 1)
    ax.set_xlabel(w("share of the spread", "share of variance"))
    ax.set_ylim(-0.5, 2.15)
    ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=8, columnspacing=1.2, handlelength=1.2)
    ax.set_title(w("where the spread is", "(a) variance by level"), loc="left", fontsize=10.5)

    ax = axes[1]
    ax.bar([0, 1], classifier.balanced_accuracy, color=[ORANGE, BLUE], width=0.55)
    ax.axhline(classifier.chance.iloc[0], color=INK, lw=1.2, ls="--")
    ax.text(0.5, classifier.chance.iloc[0] + 0.02, "chance", ha="center", fontsize=8, color=INK)
    for i, value in enumerate(classifier.balanced_accuracy):
        ax.text(i, value + 0.02, f"{value:.0%}", ha="center", fontsize=9)
    ax.set_xticks([0, 1], w(["GL as it is", "GL centred\nin its village"],
                            ["raw\nembedding", "village-centred\nembedding"]))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(w("country told right (balanced)", "balanced accuracy"))
    ax.set_title(w("can GL tell the country?", "(b) country classifier"), loc="left", fontsize=10.5)

    ax = axes[2]
    p = prediction_shares.groupby(["arm", "of"]).between_share.mean().unstack()
    arms = ["T", "Z", "Yc", "MU"]
    ax.bar([-1], [p["yield"].mean()], color=INK, width=0.6)
    ax.bar(range(len(arms)), [p.loc[a, "prediction"] for a in arms], color=[GRAY, BLUE, AQUA, "#7b61c9"], width=0.6)
    ax.set_xticks([-1] + list(range(len(arms))),
                  [w("yield\n(truth)", "observed\nyield")] + w(arms, ["tonnes", "z-score", "yield\ncentred", "Mundlak"]))
    ax.set_ylim(0, 1)
    ax.set_ylabel(w("share of the spread between villages", "between-village share of variance"))
    ax.set_title(w("abroad: where the heads' predictions vary", "(c) predictions abroad"), loc="left",
                 fontsize=10.5)
    save(fig, "54_gl_is_mostly_where.png", "Why it works, test 3: Galileo numbers mostly say WHERE a field is",
           "Left: the spread of each standardised GL number (and of the yield), split into four nested levels (piece 33). "
           "Middle: a logistic classifier guesses the country from GL (5 folds of whole villages); after centring in "
           "the village it is near chance, so the centred inputs look alike in every country. Right: mean over 9 data "
           "sets; C, Xc and Xc3 vary only inside villages by design.")


# ---------------------------------------------------------------- 28, 29 regularisation curves

def fig_grid(grid, pooled37, pooled33, family, name, title, xlabel, ticks):
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    levels = np.array(sorted(grid.level.unique()))
    for kind, colour, label, shift in [("T", GRAY, w("tonnes, GL as it is", "tonnes, raw inputs"), 0.0),
                                       ("C", ORANGE, w("centred target, centred GL", "centred target and inputs"), -0.08),
                                       ("FE", BLUE, w("within loss, GL as it is", "within loss, raw inputs"), 0.08)]:
        g = grid[grid.arm == family + kind].sort_values("level")
        ax.fill_between(g.level, g.low, g.high, color=colour, alpha=0.15)
        ax.plot(g.level, g.value, marker="o", color=colour, lw=2, label=label)
        chosen = pooled37[(pooled37.setting == "country") & (pooled37.arm == family + kind)]
        if not chosen.empty:
            c = chosen.iloc[0]
            ax.errorbar([levels.max() + 1.0 + shift], [c.value], yerr=[[c.value - c.low], [c.high - c.value]],
                        fmt="*", color=colour, ms=12, capsize=3)
    for arm, colour, text in [("T", GRAY, w("Ridge T", "ridge, tonnes")), ("C", ORANGE, w("Ridge C", "ridge, centred"))]:
        value = pooled33[(pooled33.setting == "country") & (pooled33.arm == arm)].value.iloc[0]
        ax.axhline(value, color=colour, ls="--", lw=1)
        ax.text(levels.max() + 1.45, value, text, fontsize=8, color=colour, va="center",
                bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1.5))
    ax.set_xticks(list(levels) + [levels.max() + 1.0], ticks + ["chosen on\ninner folds"])
    ax.set_xlim(levels.min() - 0.5, levels.max() + 2.4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(w("rank inside villages, new country\n(mean of 9 data sets)",
                    "within-village rank correlation,\nheld-out country (mean of nine surveys)"))
    ax.legend(loc="lower center", frameon=False, fontsize=8.5, ncol=3, bbox_to_anchor=(0.5, -0.42))
    save(fig, name, title,
           "Leave one country out, folds 1-4 (piece 37). Band = 95 % interval from 500 re-draws of villages; the "
           "curve shows every level on the test fields (a sensitivity check, not a choice). Star = the level chosen "
           "on the inner village folds of the train rows, 2,000 re-draws. Dashed = Ridge heads of piece 33.")


# ---------------------------------------------------------------- 30 every family

def fig_every_family(pooled33, pooled37, paired33, paired37):
    rows = [("Ridge", "T", "C", pooled33, paired33), ("Trees (LightGBM)", "GBT", "GBC", pooled37, paired37),
            ("Trees, within loss", "GBT", "GBFE", pooled37, paired37),
            ("Neural net", "NNT", "NNC", pooled37, paired37), ("Neural net, within loss", "NNT", "NNFE", pooled37, paired37)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, setting, title in [(axes[0], "village", w("home", "(a) home")),
                               (axes[1], "country", w("abroad (new country)", "(b) abroad: held-out country"))]:
        for i, (label, t, c, pooled, paired) in enumerate(rows):
            y0 = len(rows) - 1 - i
            a = pooled[(pooled.setting == setting) & (pooled.arm == t)]
            b = pooled[(pooled.setting == setting) & (pooled.arm == c)]
            if a.empty or b.empty:
                continue
            a, b = a.iloc[0], b.iloc[0]
            ax.plot([a.value, b.value], [y0, y0], color=LIGHT, lw=3, zorder=1)
            dot(ax, a.value, y0, a.low, a.high, GRAY)
            dot(ax, b.value, y0, b.low, b.high, ORANGE)
            d = paired[(paired.setting == setting) & (paired.data_set == "pooled") & (paired.a == c) & (paired.b == t)]
            if not d.empty:
                d = d.iloc[0]
                ax.text(0.335, y0, f"{d.value:+.3f}\n[{d.low:+.3f}, {d.high:+.3f}]", va="center", fontsize=7.5,
                        color=ORANGE if d.low > 0 else MUTED)
        ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
        ax.set_xlim(0.08, 0.38)
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel(w("rank inside villages (mean of 9)", "within-village rank correlation (mean of nine surveys)"))
    handles = [axes[1].scatter([], [], color=GRAY), axes[1].scatter([], [], color=ORANGE)]
    fig.legend(handles, ["tonnes", "centred (or within loss)"], loc="lower center", ncol=2, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, -0.07))
    save(fig, "54_every_family.png", "Every model family: does the centred objective win abroad?",
           "Galileo-tiny inputs; pieces 33 (Ridge) and 37 (LightGBM, neural nets; abroad: level chosen on inner folds; "
           "home: the middle level). Right numbers: centred minus tonnes, pooled, 95 % interval of 2,000 paired "
           "re-draws of villages (orange = interval above 0).")


# ---------------------------------------------------------------- 34 the idea in one picture (made-up points)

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


if __name__ == "__main__":
    F.OUT.mkdir(parents=True, exist_ok=True)
    print("schematic slopes (pooled, centred):", fig_schematic())
    p33, p37 = R / "33_why_centring", R / "37_nonlinear_heads"
    fig_main_test(pd.read_csv(R / "31_targets/families.csv"), pd.read_csv(R / "32_transfer_split/pooled.csv"))
    fig_three_targets(pd.read_csv(R / "32_transfer_split/pooled.csv"))
    if (p33 / "visits.csv").exists():
        pooled33, paired33 = pd.read_csv(p33 / "pooled.csv"), pd.read_csv(p33 / "paired.csv")
        fig_visits(pd.read_csv(p33 / "visits.csv"))
        fig_what_travels(pd.read_csv(p33 / "every_score.csv"))
        fig_centring_2x2(pooled33, paired33)
        fig_bend(pd.read_csv(p33 / "bend.csv"))
        fig_place(pd.read_csv(p33 / "place_shares.csv"), pd.read_csv(p33 / "place_classifier.csv"),
                  pd.read_csv(p33 / "prediction_shares.csv"))
        if (p37 / "paired.csv").exists():
            grid, pooled37, paired37 = (pd.read_csv(p37 / "grid.csv"), pd.read_csv(p37 / "pooled.csv"),
                                        pd.read_csv(p37 / "paired.csv"))
            fig_grid(grid, pooled37, pooled33, "GB", "54_trees_regularisation.png",
                     "Boosted trees: tonnes against centred, from weak to strong regularisation",
                     "regularisation of the trees", ["1\nweak", "2", "3", "4", "5\nstrong"])
            fig_grid(grid, pooled37, pooled33, "NN", "54_nets_weight_decay.png",
                     "Neural nets: tonnes against centred, from weak to strong weight decay",
                     "weight decay of the net", ["1e-5", "1e-3", "1e-2", "0.1", "1"])
            fig_every_family(pooled33, pooled37, paired33, paired37)
    print("figures in", F.OUT)
