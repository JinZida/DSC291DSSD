"""Figures of the paper, made from the result tables (no model is fitted here).

Writes results/figures/*.png. Run from the repository folder:   python experiments/figures.py   (a few seconds)
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from crop import scores

OUT = Path("results/figures")
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29b", "#0b0b0b", "#52514e"
NAMES = {"kenya_oaf": "Kenya", "malawi_oaf_2020": "Malawi 2020", "malawi_2022": "Malawi 2022",
         "malawi_2023": "Malawi 2023", "zimbabwe_2024": "Zimbabwe 2024", "zimbabwe_lacuna": "Zimbabwe Lacuna",
         "tanzania_oaf": "Tanzania", "zambia_oaf": "Zambia", "rwanda_oaf": "Rwanda"}
ORDER = list(NAMES)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.dpi": 200})


def by_data_set(table):
    """The rows in the fixed order of the data sets (top to bottom)."""
    return table.set_index("data_set").loc[[d for d in ORDER if d in set(table.data_set)]].reset_index()


def save(fig, name, title, note):
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.02, -0.03, textwrap.fill(note, 125), fontsize=8, color=MUTED, ha="left", va="top")
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def forest(ax, table, colour, label=None, shift=0.0):
    """RMSE change in % with its 95 % interval; a filled dot = clear after Holm (p < 0.05)."""
    y = np.arange(len(table))[::-1] + shift
    clear = table.rmse_p_holm < 0.05
    ax.hlines(y, table.rmse_change_percent_low, table.rmse_change_percent_high, color=colour, lw=2, label=label)
    ax.scatter(table.rmse_change_percent[clear], y[clear], s=70, color=colour, zorder=3,
               edgecolor="#fcfcfb", linewidth=1.5)
    ax.scatter(table.rmse_change_percent[~clear], y[~clear], s=60, facecolor="#fcfcfb", edgecolor=colour,
               linewidth=1.5, zorder=3)
    return y


def fig_pictures_add(paired):
    t = by_data_set(paired[(paired.a == "S1+") & (paired.b == "S0+")])
    fig, ax = plt.subplots(figsize=(7, 4))
    y = forest(ax, t, BLUE)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, [NAMES[d] for d in t.data_set])
    ax.set_xlabel("RMSE change when pictures join the place-and-year model (%)   ← better")
    for yi, value in zip(y, t.rmse_change_percent):
        ax.text(value, yi + 0.28, f"{value:.1f}", ha="center", fontsize=8, color=MUTED)
    save(fig, "1_pictures_add_to_place.png", "RQ1  Pictures add to a model that knows the place and the year",
         "Stack S1+ minus stack S0+, village folds 1-4 with a 2 km gap. Line = 95 % interval (2,000 village re-draws). "
         "Filled = clear after Holm (p < 0.05).")


def fig_r2_ladder(metrics_04, metrics_07):
    r2 = pd.concat([metrics_04, metrics_07])
    r2 = r2[(r2.run == "new") & r2.arm.isin(["S0+", "S1+", "S6+"])].drop_duplicates(["data_set", "arm"])
    wide = r2.pivot(index="data_set", columns="arm", values="r2").loc[ORDER]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    y = np.arange(len(wide))[::-1]
    ax.hlines(y, wide.min(axis=1), wide.max(axis=1), color="#e6e5e0", lw=3)
    for arm, colour, label in [("S0+", GRAY, "place + year (S0+)"), ("S1+", BLUE, "+ pictures (S1+)"),
                               ("S6+", ORANGE, "+ foundation models (S6+)")]:
        ax.scatter(wide[arm], y, s=60, color=colour, label=label, zorder=3, edgecolor="#fcfcfb", linewidth=2)
    ax.set_yticks(y, [NAMES[d] for d in wide.index])
    ax.set_xlabel("R²  on the pooled test fields")
    legend_below(ax, len(wide))
    save(fig, "2_r2_ladder.png", "R²  of the three stacks in each data set",
         "Village folds 1-4, 2 km gap. Fold 0 stays locked.")


def fig_between_inside(metrics_04):
    t = by_data_set(metrics_04[(metrics_04.run == "new") & (metrics_04.arm == "S1+")])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    y = np.arange(len(t))[::-1]
    between, inside = t.part_between.clip(lower=0), t.part_inside.clip(lower=0)
    ax.barh(y, between, height=0.6, color=BLUE, label="between villages", edgecolor="#fcfcfb", linewidth=2)
    ax.barh(y, inside, left=between, height=0.6, color=ORANGE, label="inside villages", edgecolor="#fcfcfb",
            linewidth=2)
    for yi, row in zip(y, t.itertuples()):
        ax.text(max(row.r2, 0) + 0.01, yi, f"R² {row.r2:.3f} = {row.part_between:.3f} + {row.part_inside:.3f}"
                f"   (s = {row.s:.2f})", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(y, [NAMES[d] for d in t.data_set])
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("part of R²")
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    save(fig, "3_between_inside.png", "RQ2  Most of the skill is between villages, little is inside them",
         "Exact split R² = part between + part inside (stack S1+). A part below 0 is drawn as 0; its number is in the label.")


def fig_steps(ladder_05):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, column, label in [(axes[0], "r2_pictures", "R² of place + pictures (S1+)"),
                              (axes[1], "r2_difference", "R² gain of pictures (S1+ minus S0+)")]:
        wide = ladder_05.pivot(index="data_set", columns="split_type", values=column).loc[ORDER]
        y = np.arange(len(wide))[::-1]
        ax.hlines(y, wide.min(axis=1), wide.max(axis=1), color="#e6e5e0", lw=3)
        for step, colour, name in [("random", GRAY, "random split (too easy)"), ("village", BLUE, "unseen villages"),
                                   ("region", ORANGE, "unseen regions")]:
            ax.scatter(wide[step], y, s=55, color=colour, label=name, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(y, [NAMES[d] for d in wide.index])
        ax.set_xlabel(label)
    legend_on_top(fig, axes[0])
    save(fig, "4_gain_by_split.png", "RQ1  Accuracy drops as the training fields move away, but the gain of pictures stays",
         "Same models on three splits. Each split has its own place-and-year model (S0+) to beat; "
         "the place model loses more than the picture model.")


def legend_below(ax, rows):
    """The legend in an empty band under the last row, so it covers no data."""
    ax.set_ylim(-1.7, rows - 0.4)
    ax.legend(loc="lower right", frameon=False, fontsize=9, ncol=3)


def dumbbell(ax, t, left, right, left_label, right_label):
    y = np.arange(len(t))[::-1]
    ax.hlines(y, t[left], t[right], color="#e6e5e0", lw=3)
    ax.scatter(t[left], y, s=60, color=GRAY, label=left_label, zorder=3, edgecolor="#fcfcfb", linewidth=2)
    ax.scatter(t[right], y, s=60, color=BLUE, label=right_label, zorder=3, edgecolor="#fcfcfb", linewidth=2)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y, [NAMES[d] for d in t.data_set])
    legend_below(ax, len(t))


def fig_wrong_year(wrong_year):
    t = by_data_set(wrong_year[wrong_year.model == "M"])
    fig, ax = plt.subplots(figsize=(7, 4.4))
    dumbbell(ax, t, "wrong", "true", "pictures of the year before", "pictures of this season")
    ax.set_xlabel("rank inside villages (Ridge on monthly bands, M)")
    save(fig, "5_wrong_year.png", "RQ3  Last year's pictures rank the fields worse: the model reads this season",
         "Same fields, same yields, same months; only the year of the pictures changes.")


def fig_visits(visits):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, scope, title in [(axes[0], "whole", "whole area"), (axes[1], "inside", "inside each village")]:
        t = visits[(visits.setting == "village") & (visits.scope == scope) & visits.arm.isin(["S0+", "S1+", "S6+"])]
        curve = t.groupby(["arm", "visit"]).found.median().unstack(0)
        ax.plot([0.1, 0.5], [0.1, 0.5], color=GRAY, lw=2, ls="--", label="chance")
        for arm, colour, name in [("S0+", MUTED, "place + year (S0+)"), ("S1+", BLUE, "+ pictures (S1+)"),
                                  ("S6+", ORANGE, "+ foundation models (S6+)")]:
            ax.plot(curve.index, curve[arm], color=colour, lw=2, marker="o", markersize=6, label=name)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_xlabel("share of fields visited (lowest predictions first)")
    axes[0].set_ylabel("share of the truly weakest found")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.02, 0.93), ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(top=0.80)
    save(fig, "7_visit_lists.png", "RQ5  A visit list finds the weakest fields much better than chance",
         "Median over the 9 data sets, village folds. Inside villages the place model is at chance: there, all the lift "
         "comes from the pictures. (The '1 of 144' of the tables is another test: single picture heads against the best "
         "of 14 models with no picture.)")


def fig_more_inputs(paired_07, paired_07b, predictions_07):
    in_season = by_data_set(paired_07[(paired_07.a == "S5+") & (paired_07.b == "S1+")])
    with_ae = by_data_set(paired_07[(paired_07.a == "S6+") & (paired_07.b == "S1+")])
    more = by_data_set(paired_07b[(paired_07b.a == "S1x+") & (paired_07b.b == "S1+")])
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    y = forest(ax, in_season, BLUE, "+ in-season foundation models (S5+)", shift=0.22)
    forest(ax, with_ae, ORANGE, "+ AlphaEarth too (S6+)", shift=0.0)
    forest(ax, more, AQUA, "+ weather, soil, terrain, radar (S1x+)", shift=-0.22)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks(y - 0.22, [NAMES[d] for d in in_season.data_set])
    ax.set_xlabel("RMSE change against place + pictures (S1+) (%)   ← better")
    ax.set_ylim(-1.7, len(in_season) - 0.4)                 # an empty band at the bottom for the legend
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, ncol=2)
    # one number over the 9 data sets (each data set with its own village re-draws)
    new = predictions_07[predictions_07.run == "new"]
    pooled = {a: scores.pooled_effect(new[new.arm.isin([a, "S1+"])], a, "S1+") for a in ["S5+", "S6+"]}
    note = "; ".join(f"{a} {r['percent']:.2f} % ({r['low']:.2f} to {r['high']:.2f})" for a, r in pooled.items())
    save(fig, "8_more_inputs.png", "RQ2  Foundation models give a small, steady gain; weather, soil and radar do not",
         f"All 9 data sets together: {note}; S1x+ -0.09 % (-0.56 to 0.40). Filled = clear after Holm in one data set "
         "(S5+ 1, S6+ 0, S1x+ 0 of 9). S5+ = Presto, Galileo, MOSAIKS: no month after the harvest.")


def legend_on_top(fig, ax):
    """One legend for all panels, under the title."""
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.02, 0.93), ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(top=0.80)


def fig_between_and_inside_r2(metrics_04, metrics_07):
    """R2 between villages and R2 inside villages, side by side, for the three stacks."""
    r2 = pd.concat([metrics_04, metrics_07])
    r2 = r2[(r2.run == "new") & r2.arm.isin(["S0+", "S1+", "S6+"])].drop_duplicates(["data_set", "arm"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for ax, column, label in [(axes[0], "r2_between", "R² between villages (the village means)"),
                              (axes[1], "r2_inside", "R² inside villages (each field minus its village mean)")]:
        wide = r2.pivot(index="data_set", columns="arm", values=column).loc[ORDER]
        y = np.arange(len(wide))[::-1]
        ax.hlines(y, wide.min(axis=1), wide.max(axis=1), color="#e6e5e0", lw=3)
        for arm, colour, name in [("S0+", GRAY, "place + year (S0+)"), ("S1+", BLUE, "+ pictures (S1+)"),
                                  ("S6+", ORANGE, "+ foundation models (S6+)")]:
            ax.scatter(wide[arm], y, s=55, color=colour, label=name, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_yticks(y, [NAMES[d] for d in wide.index])
        ax.set_xlabel(label)
    legend_on_top(fig, axes[0])
    save(fig, "9_r2_between_and_inside.png", "RQ2  Between villages the models reach R² 0.1-0.7; inside villages 0-0.2",
         "Exact split: R² = s × R² between + (1 - s) × R² inside, s = share of the yield spread between villages.")


def fig_harmonisation(ranks, families, controls):
    """Three targets x three inputs in a country that never trained: the rank inside villages.
    Filled = clear win over the head on tonnes (Holm); black tick = the best model with no picture."""
    t = ranks[ranks.setting == "country"].set_index(["data_set", "arm"]).rank_inside
    f = families[families.setting == "country"].set_index(["data_set", "a", "b"])
    best_control = controls[controls.setting == "country"].set_index("data_set").its_rank
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.8), sharey=True, sharex=True)
    y = np.arange(len(ORDER))[::-1]
    for ax, base, title in [(axes[0], "A1", "A1: 10 season numbers"), (axes[1], "M", "M: monthly bands (calendar months)"),
                            (axes[2], "GL", "GL: Galileo vectors")]:
        values = pd.DataFrame({target: [t.get((d, base + suffix), np.nan) for d in ORDER]
                               for target, suffix in [("tonnes", ""), ("z", "z"), ("difference", "c")]})
        ax.hlines(y, values.min(axis=1), values.max(axis=1), color="#e6e5e0", lw=3)
        ax.scatter([best_control.get(d, np.nan) for d in ORDER], y, marker="|", s=160, color=INK, zorder=2,
                   label="best model with no picture")
        ax.scatter(values.tonnes, y, s=55, color=GRAY, label="target: tonnes per ha", zorder=3,
                   edgecolor="#fcfcfb", linewidth=1.5)
        for target, suffix, colour, name in [("z", "z", BLUE, "target: z-score per data set"),
                                             ("difference", "c", ORANGE, "target: difference from the village mean")]:
            clear = np.array([(d, base + suffix, base) in f.index and f.loc[(d, base + suffix, base)].p_holm < 0.05
                              and f.loc[(d, base + suffix, base)].difference > 0 for d in ORDER])
            ax.scatter(values[target][clear], y[clear], s=55, color=colour, label=name, zorder=5,
                       edgecolor="#fcfcfb", linewidth=1.5)
            ax.scatter(values[target][~clear], y[~clear], s=55, facecolor="none", edgecolor=colour,
                       linewidth=1.5, zorder=4)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(title, fontsize=10, loc="left", color=INK)
        ax.set_yticks(y, [NAMES[d] for d in ORDER])
        ax.set_xlabel("rank inside villages")
    axes[0].set_xlim(-0.06, 0.46)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.02, 0.93), ncol=4, frameon=False, fontsize=9)
    fig.subplots_adjust(top=0.80)
    save(fig, "10_harmonisation.png", "RQ4  Harmonised targets travel better to a country that never trained",
         "Leave one country out. Black tick = the best of 14 models with no picture (terrain, soil, weather, picture dates, place inside the village, all of them together). Filled = clear win over tonnes (Holm): difference A1 3, M 1, GL 5 of 9; "
         "z-score A1 5, M 4, GL 5 of 9; 0 clear losses. Inside a country: 0-2 of 9. M uses calendar months, "
         "which do not line up across countries with other seasons.")


def fig_centring_scale(pooled):
    """Rank inside villages in a new country, for each level that is taken out of the training target."""
    p = pooled[pooled.kind == "rank"].set_index("a")
    levels = [("", "tonnes (nothing taken out)"), ("ct", "country mean"), ("ds", "data-set mean"),
              ("z", "data-set z-score"), ("rg", "region mean"), ("rs", "region-season mean"),
              ("c", "village-season mean"), ("bx", "2 km box mean *")]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    y = np.arange(len(levels))[::-1]
    for base, colour, shift, name in [("A1", GRAY, 0.2, "A1: 10 season numbers"), ("M", BLUE, 0.0, "M: monthly bands"),
                                      ("GL", ORANGE, -0.2, "GL: Galileo vectors")]:
        rows = p.loc[[base + suffix for suffix, _ in levels]]
        ax.hlines(y + shift, rows["low"], rows["high"], color=colour, lw=2)
        ax.scatter(rows["mean"], y + shift, s=50, color=colour, zorder=3, edgecolor="#fcfcfb", linewidth=1.5, label=name)
    ax.set_yticks(y, [name for _, name in levels])
    ax.set_xlabel("rank inside villages in a country that never trained (mean of 9 data sets, 95 % interval)")
    ax.set_ylim(-1.2, len(levels) - 0.4)
    ax.legend(loc="lower right", frameon=False, fontsize=9, ncol=3)
    save(fig, "11_centring_scale.png", "RQ4  Take the coarse levels out of the target; the village is not needed",
         "Leave one country out (experiment 13). Region-season reaches 86-105 % of the village gain. * A 2 km box is "
         "SMALLER than a village-season here (median 2 fields), so it removes variation that is scored.")


def fig_identical_pixels(fields, pictures, metrics_04):
    """Share of fields whose pictures equal a neighbour's, against the skill inside villages."""
    X = pictures.reindex(fields.field_season_id)
    same = pd.util.hash_pandas_object(X.round(6).fillna(-999), index=False).to_numpy()
    twin = fields.assign(same=same).groupby(["cell", "same"]).field_season_id.transform("size").to_numpy() > 1
    share = pd.Series(twin & X.notna().any(axis=1).to_numpy()).groupby(fields.data_set.to_numpy()).mean()
    skill = metrics_04[(metrics_04.run == "new") & (metrics_04.arm == "S1+")].set_index("data_set").r2_inside
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    for d in ORDER:
        ax.scatter(100 * share[d], skill[d], s=60, color=BLUE, edgecolor="#fcfcfb", linewidth=1.5, zorder=3)
        ax.annotate(NAMES[d], (100 * share[d], skill[d]), xytext=(6, -11 if d == "zambia_oaf" else 3),
                    textcoords="offset points", fontsize=8, color=MUTED)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel("fields with exactly the same pictures as a field of the same village (%)")
    ax.set_ylabel("R² inside villages (stack S1+)")
    save(fig, "12_identical_pixels.png", "RQ3  Where neighbours share one pixel, pictures cannot rank them",
         "A field whose 120 picture values equal another field's in the same village-season gives the model "
         "nothing to tell them apart. Malawi 2022/2023 and Zimbabwe 2024 (polygons, precise points) have none. Rwanda is "
         "low although few fields share pixels: another reason is at work there. 9 data sets: a pattern, not a proof.")


def fig_split_ladder(metrics_05, metrics_05b):
    """R2 of place, pictures and both, from a random split to whole regions held out (median of 9 data sets)."""
    steps = [("random", "random split\n(0.2 km)"), ("gap_2km", "unseen villages,\n2 km gap (4.9 km)"),
             ("gap_5km", "5 km gap\n(8 data sets)"), ("gap_10km", "10 km gap\n(8 data sets)"),
             ("region", "unseen regions\n(21 km)")]
    table = pd.concat([metrics_05[metrics_05.split_type.isin(["random", "region"])],
                       metrics_05b[metrics_05b.split_type.str.startswith("gap_")]])
    if "run" in table:
        table = table[table.run.fillna("new") == "new"]
    median = table.groupby(["split_type", "arm"]).r2.median().unstack()
    x = np.arange(len(steps))
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for arm, colour, name in [("S0+", GRAY, "place + year, no picture (S0+)"), ("M", ORANGE, "pictures only (M)"),
                              ("S1+", BLUE, "place + year + pictures (S1+)")]:
        values = [median.loc[step, arm] for step, _ in steps]
        ax.plot(x, values, color=colour, lw=2, marker="o", markersize=7, label=name)
        ax.text(x[0] - 0.12, values[0], f"{values[0]:.2f}", ha="right", va="center", fontsize=8, color=MUTED)
        ax.text(x[1] + 0.12, values[1], f"{values[1]:.2f}", ha="left", va="bottom", fontsize=8, color=MUTED)
    ax.axvspan(0.6, 4.4, color="#e6e5e0", alpha=0.35, zorder=0)
    ax.text(2.5, ax.get_ylim()[1] * 0.97, "honest tests: no neighbour of a test field trains", ha="center", va="top",
            fontsize=8, color=MUTED)
    ax.set_xticks(x, [name for _, name in steps], fontsize=8.5)
    ax.set_ylabel("R² (median of 9 data sets)")
    ax.set_xlim(-0.6, len(steps) - 0.4)
    ax.legend(loc="upper right", frameon=False, fontsize=9, bbox_to_anchor=(1, 0.88))
    save(fig, "13_split_ladder.png", "RQ1  A random split flatters the place model; with a gap the pictures matter",
         "Same models, same test fields, only the split changes. In brackets: median km from a test field to the "
         "nearest training field. Our main test = unseen villages with a 2 km gap. Wider gaps (5/10/20 km) have a "
         "same-size control in results/05b_distance. A 20 km gap leaves enough training fields in only 2 data sets: not shown.")


def fig_concept_centring():
    """Concept with invented points: tonnes training learns the between-village line, centring the inside line."""
    offsets = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    groups = [(2.0, 1.4, BLUE, [0.15, -0.2, 0.1, -0.1, 0.12]),          # village mean of x and of y, and noise
              (5.0, 3.6, ORANGE, [-0.12, 0.18, -0.15, 0.2, -0.05]),
              (8.0, 5.6, AQUA, [0.05, 0.1, -0.2, -0.05, 0.15])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    xs, ys = [], []
    for x_mean, y_mean, colour, wiggle in groups:
        x, y = x_mean + offsets, y_mean + 0.3 * offsets + np.array(wiggle)
        xs.append(x), ys.append(y)
        axes[0].scatter(x, y, s=60, color=colour, edgecolor="#fcfcfb", linewidth=1.5, zorder=3)
        axes[1].scatter(x - x.mean(), y - y.mean(), s=60, color=colour, edgecolor="#fcfcfb", linewidth=1.5, zorder=3)
    x_all, y_all = np.concatenate(xs), np.concatenate(ys)
    slope, intercept = np.polyfit(x_all, y_all, 1)
    line = np.linspace(0.5, 9.5, 10)
    axes[0].plot(line, intercept + slope * line, color=INK, lw=2, ls="--")
    inside_x = np.concatenate([x - x.mean() for x in xs])
    inside_y = np.concatenate([y - y.mean() for y in ys])
    inside_slope = np.polyfit(inside_x, inside_y, 1)[0]
    axes[1].plot([-1.3, 1.3], [-1.3 * inside_slope, 1.3 * inside_slope], color=INK, lw=2, ls="--")
    axes[0].set_title("Training on tonnes", loc="left", fontsize=11, color=INK)
    axes[0].set_xlabel("satellite feature")
    axes[0].set_ylabel("yield")
    axes[0].text(0.03, 0.97, f"the line follows the villages:\nslope {slope:.2f}", fontsize=9, color=MUTED, va="top",
                 transform=axes[0].transAxes)
    axes[1].set_title("Training on yield minus the village mean", loc="left", fontsize=11, color=INK)
    axes[1].set_xlabel("satellite feature minus its village mean")
    axes[1].set_ylabel("yield minus its village mean")
    axes[1].text(0.03, 0.97, f"only the fields inside villages remain:\nslope {inside_slope:.2f}", fontsize=9,
                 color=MUTED, va="top", transform=axes[1].transAxes)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    save(fig, "14_concept_centring.png", "Concept: what the two targets learn (invented points; colours = villages)",
         "In one dimension both lines rise, so both order the fields of a village the same way. With many features "
         "the two lines point in different directions, and only the inside line orders the fields of a village "
         "(THEORY.md sections 3-4). Not data.")


def fig_hypothesis_vs_observed(ranks_19):
    """A reviewer's sketch (smooth divergence with distance) next to what experiment 19 measured."""
    steps = ["village", "region", "country"]           # random split left out: see the note
    names = ["unseen\nvillages", "unseen\nregions", "new\ncountry"]
    x = np.arange(len(steps))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    axes[0].plot(x, [0.80, 0.63, 0.40], color=GRAY, lw=2.5, marker="o", markersize=8, label="tonnes")
    axes[0].plot(x, [0.80, 0.74, 0.69], color=ORANGE, lw=2.5, marker="o", markersize=8, label="centred")
    axes[0].set_yticks([])
    axes[0].set_ylabel("skill inside villages (no scale)")
    axes[0].set_title("The hypothesis: a gap that widens with distance", loc="left", fontsize=10.5, color=INK)
    mean = ranks_19[ranks_19.arm.isin(["GL", "GLc"])].groupby(["setting", "arm"]).rank_inside.mean().unstack()
    for arm, colour, name in [("GL", GRAY, "trained on tonnes"), ("GLc", ORANGE, "trained on deviations")]:
        values = mean.loc[steps, arm].to_numpy()
        axes[1].plot(x, values, color=colour, lw=2.5, marker="o", markersize=8, label=name)
        for xi, v in zip(x, values):
            axes[1].text(xi, v + (0.003 if arm == "GLc" else -0.006), f"{v:.3f}", ha="center", fontsize=8,
                         color=MUTED)
    axes[1].set_ylim(0.175, 0.262)
    axes[1].set_ylabel("rank inside villages (Galileo, mean of 9 data sets)")
    axes[1].set_title("What we measured: no gap at home, a step at the border", loc="left", fontsize=10.5, color=INK)
    axes[1].legend(loc="upper center", frameon=False, fontsize=9)
    for ax in axes:
        ax.set_xticks(x, names, fontsize=9)
        ax.axvspan(1.5, 2.5, color="#e6e5e0", alpha=0.5, zorder=0)
        ax.set_xlim(-0.4, 2.4)
    save(fig, "15_hypothesis_vs_observed.png", "RQ4  Hypothesis and measurement: the transfer gain is a step, not a curve",
         "Left: a reviewer's sketch, not data. Right: experiment 19, same fields and re-draws in all steps. A1 and M "
         "show the same step (tonnes falls in a new country, centred holds). The random split is left out: there the "
         "fields of one village are predicted by different fold models, which distorts the rank inside villages.")


def fig_between_inside_abroad(scores_20):
    """Rank between and inside villages, at home and in a new country, for each input and target."""
    mean = scores_20.groupby(["setting", "input", "target"])[["rank_between", "rank_inside"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=False)
    for ax, score, targets, title in [(axes[0], "rank_between", ["tonnes", "z"], "between villages (order of the village means)"),
                                      (axes[1], "rank_inside", ["tonnes", "c"], "inside villages (order of the fields)")]:
        rows = [(inp, t) for inp in ["A1", "M", "GL"] for t in targets]
        y = np.arange(len(rows))[::-1]
        for yi, (inp, t) in zip(y, rows):
            home, abroad = mean.loc[("village", inp, t), score], mean.loc[("country", inp, t), score]
            ax.annotate("", xy=(abroad, yi), xytext=(home, yi),
                        arrowprops=dict(arrowstyle="->", color=ORANGE if abroad >= home else GRAY, lw=1.8))
            ax.scatter([home], [yi], s=55, color=BLUE, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
            ax.scatter([abroad], [yi], s=55, color=ORANGE, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
        names = {"tonnes": "tonnes", "z": "z-score", "c": "centred"}
        ax.set_yticks(y, [f"{inp}, {names[t]}" for inp, t in rows])
        ax.set_xlim(0, 0.56)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("rank correlation (mean of 9 data sets)")
    axes[1].scatter([], [], s=55, color=BLUE, label="home (unseen villages)")
    axes[1].scatter([], [], s=55, color=ORANGE, label="abroad (new country)")
    axes[1].legend(loc="upper right", frameon=False, fontsize=9)
    save(fig, "16_between_inside_abroad.png", "Between or inside: the between skill stays home, the inside skill travels",
         "Experiment 20, from the saved predictions of piece 06 (no refit). Between = Spearman of the village-season "
         "means; inside = rank inside villages (identical to piece 06). A centred model has no between part by design.")


def spread(values, gap):
    """Label heights that keep at least `gap` apart, in the same order as the values."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    out = np.empty(len(values))
    out[order] = placed - (placed.mean() - np.mean(values)) * 0.5
    return out


def fig_model1_vs_model2(scores_21, families):
    """The main result in one picture: Model 1 (tonnes), Model 2 (yield minus village mean), Model 3 (order only)."""
    s = scores_21[scores_21.learner == "GL"].set_index(["data_set", "target"])
    f = families[(families.setting == "country") & (families.a == "GLc") & (families.b == "GL")].set_index("data_set")
    one, two, three = [np.array([s.loc[(d, t)].rank_inside for d in ORDER]) for t in ["tonnes", "c", "o"]]
    pair = [np.mean([s.loc[(d, t)].pair_accuracy for d in ORDER]) for t in ["tonnes", "c", "o"]]
    clear = np.array([f.loc[d].p_holm < 0.05 and f.loc[d].difference > 0 for d in ORDER])
    fig, ax = plt.subplots(figsize=(9, 6.4))
    for a, b, c, strong in zip(one, two, three, clear):
        ax.plot([0, 1, 2], [a, b, c], color=ORANGE, lw=2.2 if strong else 1.4, alpha=1 if strong else 0.45, zorder=2)
        ax.scatter([0, 1, 2], [a, b, c], s=46, color=[GRAY, ORANGE, BLUE], edgecolor="#fcfcfb", linewidth=1.2,
                   zorder=3, alpha=1 if strong else 0.6)
    means = [one.mean(), two.mean(), three.mean()]
    ax.plot([0, 1, 2], means, color=INK, lw=4, zorder=4, solid_capstyle="round")
    ax.scatter([0, 1, 2], means, s=140, color=INK, zorder=5, edgecolor="#fcfcfb", linewidth=2)
    ax.text(-0.06, means[0], f"mean {means[0]:.2f}", ha="right", va="center", fontsize=11, fontweight="bold", color=INK)
    ax.text(1, means[1] - 0.022, f"mean {means[1]:.2f}", ha="center", va="top", fontsize=11, fontweight="bold",
            color=INK)
    ax.text(2.06, means[2], f"mean {means[2]:.2f}", ha="left", va="center", fontsize=11, fontweight="bold", color=INK)
    label_y = spread(three, gap=0.0115)
    for name, value, at in zip(ORDER, three, label_y):
        ax.annotate(f"{NAMES[name]}", xy=(2, value), xytext=(2.42, at), fontsize=8.5, color=MUTED,
                    va="center", arrowprops=dict(arrowstyle="-", color="#cfcec8", lw=0.6))
    ax.set_xticks([0, 1, 2], [f"Model 1\ntrained on tonnes\n(picks the better\nneighbour {100 * pair[0]:.1f} %)",
                              f"Model 2\nyield minus the\nvillage mean\n({100 * pair[1]:.1f} %)",
                              f"Model 3\nonly the order of\nthe fields, no yield\n({100 * pair[2]:.1f} %)"], fontsize=9.5)
    ax.set_xlim(-0.6, 2.95)
    ax.set_ylabel("rank inside villages in the new country\n(1 = perfect order, 0 = chance)")
    ax.grid(axis="x", visible=False)
    ax.text(0.5, 0.41, f"+{means[1] - means[0]:.2f}", ha="center", fontsize=22, fontweight="bold", color=ORANGE)
    ax.text(0.5, 0.392, f"higher in {int((two > one).sum())} of 9 surveys", ha="center", fontsize=9.5, color=INK)
    ax.text(1.5, 0.41, "about the same", ha="center", fontsize=13, fontweight="bold", color=BLUE)
    ax.text(1.5, 0.392, "without any yield number", ha="center", fontsize=9.5, color=INK)
    ax.set_ylim(0.04, 0.435)
    save(fig, "17_model1_vs_model2.png", "In a country it never saw, the model that learns the village order wins",
         f"Galileo vectors, leave one country out (experiments 06 and 21). Bold lines: Model 2 clearly above Model 1 after "
         f"Holm ({int(clear.sum())} of 9). Same inputs, same fields, same Ridge model; only what it learns differs. "
         "Model 3 learns only '3rd of 8' inside each village of the training countries.")


def fig_every_model(pooled_21):
    """Every model type and the stack: trained on tonnes, on yield minus the village mean, and on the order only."""
    rows = [("S", "STACK of 10 models"), ("TS", "TESSERA *"), ("GB", "Galileo-base"), ("GL", "Galileo-tiny"),
            ("OE", "OlmoEarth"), ("MK", "MOSAIKS (6 surveys)"), ("P", "Presto"), ("A1", "A1: 10 season numbers"),
            ("M", "M: monthly bands"), ("G_GL", "trees on Galileo"), ("G", "trees on monthly bands"),
            ("AE", "AlphaEarth *")]
    p = pooled_21.set_index(["learner", "target"]).rank_inside
    fig, ax = plt.subplots(figsize=(8.5, 6))
    y = np.arange(len(rows))[::-1]
    for yi, (learner, name) in zip(y, rows):
        tonnes, centred, order = p[(learner, "tonnes")], p[(learner, "c")], p[(learner, "o")]
        ax.annotate("", xy=(centred, yi), xytext=(tonnes, yi),
                    arrowprops=dict(arrowstyle="->", color=ORANGE if centred - tonnes > 0.03 else GRAY, lw=2))
        ax.scatter([tonnes], [yi], s=60, color=GRAY, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
        ax.scatter([centred], [yi], s=60, color=ORANGE, zorder=3, edgecolor="#fcfcfb", linewidth=1.5)
        ax.scatter([order], [yi], s=70, marker="D", facecolor="none", edgecolor=BLUE, linewidth=1.5, zorder=4)
        ax.text(0.31, yi, f"+{centred - tonnes:.3f}", va="center", fontsize=8.5,
                color=ORANGE if centred - tonnes > 0.03 else MUTED, fontweight="bold" if learner == "S" else "normal")
    ax.set_yticks(y, [name for _, name in rows])
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.axhspan(len(rows) - 1.5, len(rows) - 0.5, color="#e6e5e0", alpha=0.5, zorder=0)
    ax.set_xlim(0.08, 0.34)
    ax.set_xlabel("rank inside villages in a new country (mean of 9 surveys)")
    ax.scatter([], [], s=60, color=GRAY, label="trained on tonnes")
    ax.scatter([], [], s=60, color=ORANGE, label="yield minus the village mean")
    ax.scatter([], [], s=70, marker="D", facecolor="none", edgecolor=BLUE, label="order only")
    ax.legend(loc="lower right", frameon=False, fontsize=8.5, bbox_to_anchor=(0.9, 0))
    save(fig, "19_every_model.png", "The learning objective helps almost every model, and the stack the most",
         "Experiment 21, leave one country out, same fields for every row. Number = gain of 'minus village mean' over "
         "tonnes. * = calendar-year product (can hold months after the harvest). No gain: AlphaEarth, trees on "
         "calendar-month bands.")


def fig_math_check(misalignment_21):
    """Our math: the tonnes model's rank is about cos x the centred model's rank (cos = label-free angle)."""
    m = misalignment_21[misalignment_21.linear.astype(bool)]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    ax.plot([-0.05, 0.45], [-0.05, 0.45], color=MUTED, lw=1, ls="--")
    ax.scatter(m.predicted_rank_T, m.rank_T, s=34, color=BLUE, edgecolor="#fcfcfb", linewidth=1, alpha=0.85, zorder=3)
    rho = m[["predicted_rank_T", "rank_T"]].corr(method="spearman").iloc[0, 1]
    ax.text(0.02, 0.38, f"Spearman {rho:.2f}\n{len(m)} cases (9 models x 9 surveys)", fontsize=10, color=INK, va="top")
    ax.set_xlabel("predicted from the angle alone:  cos x rank of the centred model")
    ax.set_ylabel("measured rank of the tonnes model")
    ax.set_xlim(-0.05, 0.42), ax.set_ylim(-0.05, 0.42)
    save(fig, "20_math_check.png", "The math predicts the tonnes model's skill from one angle",
         "cos = how alike the tonnes and the centred model order the fields inside villages of the new country "
         "(no yield needed). THEORY.md section 4: for a linear model the rank depends only on the slope direction.")


def fig_training_pool(pooled_22):
    """Model 1 and Model 2 on the same unseen villages at home, trained on five different pools (Galileo)."""
    pools = [("P1", "home survey\nonly"), ("P2", "home\ncountry"), ("P3", "home + all\nforeign surveys"),
             ("P5", "foreign only\n(new country)"), ("P4", "home + foreign,\ncut to local size")]
    p = pooled_22[pooled_22.input == "GL"].set_index(["pool", "target"])
    x = np.arange(len(pools))
    fig, ax = plt.subplots(figsize=(9, 5))
    for target, colour, name, shift in [("tonnes", GRAY, "Model 1: trained on tonnes", -0.08),
                                        ("c", ORANGE, "Model 2: trained on yield minus village mean", 0.08)]:
        rows = [p.loc[(pool, target)] for pool, _ in pools]
        values = np.array([r.rank_inside for r in rows])
        ax.vlines(x + shift, [r.low for r in rows], [r.high for r in rows], color=colour, lw=2, alpha=0.6)
        ax.plot(x[:4] + shift, values[:4], color=colour, lw=2.5, marker="o", markersize=9, label=name, zorder=3)
        ax.scatter(x[4] + shift, values[4], s=80, color=colour, zorder=3)
        for xi, v in zip(x + shift, values):
            ax.text(xi + (0.1 if target == "c" else -0.1), v, f"{v:.2f}", ha="left" if target == "c" else "right",
                    va="center", fontsize=8.5, color=MUTED)
    ax.axvspan(3.5, 4.5, color="#e6e5e0", alpha=0.6, zorder=0)
    ax.text(4, 0.29, "mixed, but\ntoo small", ha="center", fontsize=8.5, color=MUTED)
    ax.set_xticks(x, [name for _, name in pools], fontsize=9)
    ax.set_xlim(-0.5, 4.5)
    ax.set_ylabel("rank inside villages\n(the same test fields in every column)")
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    save(fig, "18_training_pool.png", "The gain comes from the training pool, not from distance",
         "Experiment 22, Galileo, unseen villages with the 2 km gap. When foreign surveys join the pool, Model 1 "
         "loses order inside villages; Model 2 holds and gains. With the same mix cut to local size, both are weak. "
         "Mean of 9 data sets, 95 % interval.")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    R = Path("results")
    fig_pictures_add(pd.read_csv(R / "04_ladder/paired.csv"))
    fig_r2_ladder(pd.read_csv(R / "04_ladder/metrics.csv"), pd.read_csv(R / "07_foundation_models/metrics.csv"))
    fig_between_inside(pd.read_csv(R / "04_ladder/metrics.csv"))
    fig_steps(pd.read_csv(R / "05_steps/ladder.csv"))
    fig_wrong_year(pd.read_csv(R / "08_why/wrong_year.csv"))
    fig_visits(pd.read_csv(R / "09_use/visits.csv"))
    fig_more_inputs(pd.read_csv(R / "07_foundation_models/paired.csv"), pd.read_csv(R / "07b_extra_inputs/paired.csv"),
                    pd.read_parquet(R / "07_foundation_models/predictions.parquet"))
    fig_between_and_inside_r2(pd.read_csv(R / "04_ladder/metrics.csv"), pd.read_csv(R / "07_foundation_models/metrics.csv"))
    fig_harmonisation(pd.read_csv(R / "06_targets/ranks.csv"), pd.read_csv(R / "06_targets/families.csv"),
                      pd.read_csv(R / "06_targets/controls.csv"))
    fig_centring_scale(pd.read_csv(R / "13_centring_scale/pooled.csv"))
    fig_split_ladder(pd.read_csv(R / "05_steps/metrics.csv"), pd.read_csv(R / "05b_distance/metrics.csv"))
    fig_concept_centring()
    fig_hypothesis_vs_observed(pd.read_csv(R / "19_shift_curve/ranks.csv"))
    fig_between_inside_abroad(pd.read_csv(R / "20_transfer_split/scores.csv"))
    fig_model1_vs_model2(pd.read_csv(R / "21_objective_everywhere/scores.csv"),
                         pd.read_csv(R / "06_targets/families.csv"))
    fig_every_model(pd.read_csv(R / "21_objective_everywhere/pooled.csv"))
    fig_math_check(pd.read_csv(R / "21_objective_everywhere/misalignment.csv"))
    from crop import data
    fig_identical_pixels(data.load_fields(), data.load_pictures(), pd.read_csv(R / "04_ladder/metrics.csv"))
    print("figures in", OUT)
