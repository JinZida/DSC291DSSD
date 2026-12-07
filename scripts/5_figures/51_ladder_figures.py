"""51  The charts of the step-up ladder (piece 14). No model is fitted.

    51  the ladder                  paper: rung R2, spectral gain by survey, pooled increments and single members.
                                    The talk version highlights the ladder and paired changes with numerical labels.
    51  members and weights         (a) R2 of every single member per data set; (b) the weights of the top stack

Writes 51_ladder.png and 51_members_and_weights.png. The four-panel ladder is exported to Overleaf
as 56_rq1_results.png, retaining the contributor's asset name.
Run from the repository folder:   python scripts/5_figures/51_ladder_figures.py [paper]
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
F, w, save, dot = W.F, W.w, W.save, W.dot
BLUE, ORANGE, AQUA, GRAY, INK, MUTED, LIGHT = W.BLUE, W.ORANGE, W.AQUA, W.GRAY, W.INK, W.MUTED, W.LIGHT
R = Path("results/14_ladder")
STEPS = ["L0", "L1", "L2", "L3", "L4"]
STEP_NAMES = ["place", "+ year", "+ spectral\nfeatures", "+ frozen\nrepresentations", "+ fine-tuned\nPresto"]
ROW_NAMES = ["+ year", "+ spectral features", "+ frozen\nrepresentations", "+ fine-tuned Presto"]
FAMILIES = [("place", GRAY, ["R1", "D"]), ("year", "#6b6a66", ["RG", "SY", "R1S"]),
            ("spectral features", BLUE, ["A1", "M", "G"]),
            ("frozen representations", ORANGE, ["P", "GL", "GB", "OE", "AE", "TS", "MK"]),
            ("fine-tuned", AQUA, ["PF"])]
MEMBER_NAMES = {"R1": "10 nearest fields", "D": "district mean", "RG": "region mean", "SY": "season mean",
                "R1S": "10 nearest, same season", "A1": "ridge, season indices", "M": "ridge, monthly bands",
                "G": "trees, monthly bands", "P": "Presto", "GL": "Galileo-tiny", "GB": "Galileo-base",
                "OE": "OlmoEarth", "AE": "AlphaEarth†", "TS": "TESSERA†", "MK": "MOSAIKS",
                "PF": "Presto, fine-tuned"}
COMBINERS = {"OLS": "free weights (OLS)", "RF": "random forest", "GBT": "boosted trees", "MLP": "neural network"}


def clear_counts(steps, a, b):
    """(clear gains, clear losses) of a against b over the data sets, after Holm."""
    part = steps[(steps.a == a) & (steps.b == b)]
    clear = part.rmse_p_holm < 0.05
    return int((clear & (part.rmse_difference < 0)).sum()), int((clear & (part.rmse_difference > 0)).sum())


def fig_ladder(metrics, steps, pooled, rungs=STEPS, side=None):
    if W.PAPER:
        side = pd.read_csv(R / "side_pooled.csv") if side is None else side
        members = pd.read_csv(R.parent / "12_foundation_models/metrics.csv").query("run == 'new'")
        members = pd.concat([members, metrics[metrics.arm == "PF"]], ignore_index=True)
        fig = author_figures.rq1(metrics, steps, pooled, side, members, rungs, F.NAMES)
        save(fig, "51_ladder.png", "", "")
        return
    r2 = metrics.pivot(index="data_set", columns="arm", values="r2").loc[F.ORDER, rungs]
    top_rung = rungs[-1]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.62})

    ax = axes[0]                                                    # (a) the ladder itself
    x = np.arange(len(rungs))
    for data_set, row in r2.iterrows():
        ax.plot(x, row.to_numpy(), color="#b9c6d8", lw=1.3, marker="o", ms=3.5, zorder=2)
    labels_y = W.F.spread(r2[top_rung].to_numpy(), 0.034)
    for (data_set, row), ly in zip(r2.iterrows(), labels_y):
        ax.plot([x[-1] + 0.04, x[-1] + 0.2], [row[top_rung], ly], color="#b9c6d8", lw=0.7, zorder=1)
        ax.text(x[-1] + 0.23, ly, F.NAMES[data_set], fontsize=7.5, color=MUTED, va="center")
    median = r2.median()
    ax.plot(x, median.to_numpy(), color=INK, lw=2.6, marker="o", ms=7, zorder=4, label=w("median of 9 data sets",
                                                                                         "median of nine surveys"))
    for xi, value in zip(x, median):
        ax.text(xi - (0.16 if xi == x[-1] else 0.0), value + 0.03, f"{value:.2f}", ha="center", fontsize=9.5,
                fontweight="bold", color=INK, zorder=5,
                bbox=dict(facecolor="#fcfcfb", edgecolor="none", pad=1.0))
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x, STEP_NAMES[:len(rungs)], fontsize=8)
    ax.set_xlim(-0.3, len(rungs) + 0.55)
    ax.set_ylabel(w("R² on spatial folds", "out-of-sample R² (spatial folds)"))
    ax.set_title(w("the ladder", "(a) the ladder: each rung is a stack of all rungs below"), loc="left", fontsize=10.5)
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)

    ax = axes[1]                                                    # (b) what each rung adds
    rows = [(b, a, name) for a, b, name in zip(rungs[:-1], rungs[1:], ROW_NAMES)]
    if top_rung == "L4":
        rows += [(c, "L4", name) for c, name in COMBINERS.items()]
    for i, (a, b, name) in enumerate(rows):
        y0 = len(rows) - 1 - i - (0.6 if a in COMBINERS else 0.0)
        line = pooled[(pooled.a == a) & (pooled.b == b)].iloc[0]
        gains, losses = clear_counts(steps, a, b)
        colour = ORANGE if a in COMBINERS else BLUE
        dot(ax, line.percent, y0, line.low, line.high, colour, filled=bool(line.high < 0 or line.low > 0), size=70)
        ax.text(1.02, y0, f"{line.percent:+.1f} %   [{line.low:+.1f}, {line.high:+.1f}]", transform=ax.get_yaxis_transform(),
                fontsize=8.5, va="center", color=INK)
        ax.text(1.60, y0, f"{gains} / {losses}", transform=ax.get_yaxis_transform(), fontsize=8.5, va="center",
                color=MUTED, ha="center")
        ax.text(-0.03, y0, name, transform=ax.get_yaxis_transform(), fontsize=8.5, va="center", ha="right", color=INK)
    top = len(rows) - 0.35
    ax.text(1.02, top, w("RMSE change\n[95 % interval]", "RMSE change\n[95 % interval]"), transform=ax.get_yaxis_transform(),
            fontsize=7.5, color=MUTED, va="center")
    ax.text(1.60, top, w("clear gains /\nlosses (of 9)", "clear gain /\nloss (of 9)"),
            transform=ax.get_yaxis_transform(), fontsize=7.5, color=MUTED, ha="center", va="center")
    if top_rung == "L4":
        split_y = len(rows) - 1 - 3 - 0.8
        ax.axhline(split_y, color=LIGHT, lw=1)
        ax.text(-0.03, split_y - 0.02, w("combiner against the weighted sum", "combiner, against the weighted sum:"),
                transform=ax.get_yaxis_transform(), fontsize=7.5, color=MUTED, ha="right", va="top")
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_yticks([])
    ax.set_ylim(-1.1, len(rows) - 0.1)
    ax.set_xlabel(w("RMSE change against the rung below (%)   ← better",
                    "pooled change in RMSE relative to the rung below (%)   ← better"))
    ax.set_title(w("what each rung adds", "(b) what each rung adds"), loc="left", fontsize=10.5)
    fig.subplots_adjust(right=0.78)
    save(fig, "51_ladder.png", "What each model adds beyond place and year",
         "Piece 14, four development folds of whole spatial clusters. Left: R2 of the stack of each rung, one thin line per data set. Right: "
         "mean relative RMSE change over the 9 data sets against the rung below (2,000 re-draws of villages); filled = "
         "interval excludes 0. Annual products can include months after harvest.")


def fig_members(metrics, weights):
    members = [m for _, _, group in FAMILIES for m in group]
    colour_of = {m: colour for _, colour, group in FAMILIES for m in group}
    r2 = metrics.pivot(index="data_set", columns="arm", values="r2").reindex(index=F.ORDER, columns=members)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.0, 1.05], "wspace": 0.55})

    ax = axes[0]                                                    # (a) every member alone
    y = np.arange(len(members))[::-1]
    for yi, m in zip(y, members):
        values = r2[m].dropna().to_numpy()
        ax.scatter(values, np.full(len(values), yi), s=22, color=colour_of[m], alpha=0.55, zorder=3,
                   edgecolor="#fcfcfb", linewidth=0.6)
        ax.plot([np.median(values)] * 2, [yi - 0.32, yi + 0.32], color=INK, lw=2.2, zorder=4)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(y, [MEMBER_NAMES[m] for m in members], fontsize=8.5)
    ax.set_xlabel(w("R² of the member alone (dot = data set, bar = median)",
                    "out-of-sample R² of the member alone (dot: survey; bar: median)"))
    ax.set_title(w("every member alone", "(a) every member on its own"), loc="left", fontsize=10.5)
    for name, colour, group in FAMILIES:
        ax.scatter([], [], s=28, color=colour, label=name)
    ax.legend(loc="upper right", frameon=False, fontsize=7.5)

    ax = axes[1]                                                    # (b) the weights of the top stack
    top = weights[weights.step == "L4"].groupby(["member", "data_set"]).weight.mean().unstack()
    top = top.reindex(index=members, columns=F.ORDER)
    image = ax.imshow(top.to_numpy(), cmap="Blues", vmin=0, vmax=max(0.6, np.nanmax(top.to_numpy())), aspect="auto")
    for i in range(top.shape[0]):
        for j in range(top.shape[1]):
            value = top.iat[i, j]
            if np.isnan(value):
                ax.text(j, i, "–", ha="center", va="center", fontsize=7.5, color=MUTED)
            elif value >= 0.005:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if value > 0.35 else INK)
    ax.set_xticks(range(top.shape[1]), [F.NAMES[d] for d in top.columns], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(top.shape[0]), [MEMBER_NAMES[m] for m in members], fontsize=8.5)
    for tick, m in zip(ax.get_yticklabels(), members):
        tick.set_color(colour_of[m] if colour_of[m] != GRAY else MUTED)
    ax.grid(False)
    ax.set_title(w("weights of the top stack (mean of 4 folds)", "(b) weights of the top stack (mean of four folds)"),
                 loc="left", fontsize=10.5)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02).ax.tick_params(labelsize=8)
    save(fig, "51_members_and_weights.png", "RQ1  The members on their own, and where the stack puts its weight",
         "Piece 14. Left: each member's own R2 on held-out spatial clusters. Right: non-negative weights of the stack of the top rung, "
         "learned on inner-fold predictions; empty = weight below 0.005; a dash = the data set has no such member. "
         "† annual products with months after harvest.")


if __name__ == "__main__":
    require_same_run(run_directory(R.parent), R)
    metrics, steps = pd.read_csv(R / "metrics.csv"), pd.read_csv(R / "steps.csv")
    pooled, weights = pd.read_csv(R / "pooled.csv"), pd.read_csv(R / "weights.csv")
    fig_ladder(metrics, steps, pooled)
    fig_members(metrics, weights)
    print("figures in", F.OUT)
