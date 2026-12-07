"""52  The charts of the fine-tuned network. No model is fitted.

    52  the learning curves of fine-tuned Presto   (a) one panel per data set: the training loss and the
                                                       validation error after each epoch                (13)
                                                   (b) fine-tuned against frozen: the gain on the validation
                                                       folds that chose, and on the test folds          (15)
    52  the network and its two heads              a field's year -> tokens -> the Presto encoder -> one
                                                   vector; the frozen head (P0) and the fine-tuned head
                                                   (PF); one transformer block; the training run       (15)

Each number of 52_network is read from results/15_finetune_facts/ (recipe.json, steps.csv), which piece 15 reads
from src/cropyield/finetune.py: the chart cannot say something else than the code.
Writes results/figures/52_finetune_curves.png and 52_network.png; with the word "paper" after the command the same
charts go to results/figures/paper/ with no title and no note in the image.
Run from the repository folder:   python scripts/5_figures/52_finetune_figures.py [paper]
"""
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Arc, FancyBboxPatch, Rectangle
from cropyield.finetune_results import require_same_run, run_directory


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = load_module("why_figures", "scripts/5_figures/54_why_figures.py")      # colours, save(), w(): talk or paper wording
F, w, save = W.F, W.w, W.save
BLUE, ORANGE, AQUA, GRAY, INK, MUTED, LIGHT = W.BLUE, W.ORANGE, W.AQUA, W.GRAY, W.INK, W.MUTED, W.LIGHT
PAGE, DARK, GREEN = "#fcfcfb", "#6b6a66", "#11855c"
BLUE_TINT, ORANGE_TINT, AQUA_TINT, GRAY_TINT = "#e4eefb", "#fde9df", "#ddf3ea", "#f1f0ec"
R = Path("results")
FACTS = R / "15_finetune_facts"
CURVE_TABLES = ("curves_summary.csv", "best_per_setting.csv", "choices.csv")
MEAN = w("mean of 9", "mean of nine")


# ---------------------------------------------------------------- 36 the learning curves

def best_setting(best, data_set):
    """The setting with the lowest mean validation error in this data set."""
    part = best[best.data_set == data_set]
    return part.loc[part.val_mse.idxmin()]


def curve_lines(summary, best, data_set):
    """What a panel draws: the validation error of each setting (1 - R2) and the training loss per epoch, and
    the best setting with its epoch. Both are shares of the variance: 1 = as good as the mean."""
    part = summary[summary.data_set == data_set]
    error = 1.0 - part.pivot(index="epoch", columns="config", values="val_r2")
    loss = part.pivot(index="epoch", columns="config", values="train_loss")
    return error, loss, best_setting(best, data_set)


def panel_curves(ax, curves, fields, data_set, upper):
    error, loss, top = curves
    others = error.drop(columns=top.config)
    for config in others:
        ax.plot(error.index, others[config], color=GRAY, lw=0.8, alpha=0.5, zorder=1)
    peaks = others.max().sort_values(ascending=False)
    off_scale = peaks[peaks > upper]
    if not off_scale.empty:
        epochs = others[off_scale.index].idxmax()
        ax.scatter(epochs, np.full(len(epochs), upper), marker="^", s=25, color=DARK,
                   edgecolors=PAGE, linewidths=0.5, clip_on=False, zorder=5)
        labels = [f"{config}  {peak:.2f} (ep. {epochs[config]})" for config, peak in off_scale.items()]
        ax.text(0.98, 0.97, "\n".join(labels), transform=ax.transAxes, ha="right", va="top",
                color=DARK, fontsize=8.5, bbox=dict(facecolor=PAGE, edgecolor="none", pad=0.4))
    ax.axhline(error[top.config].iloc[0], color=INK, lw=1.0, ls=(0, (1.5, 2)), zorder=2)
    ax.plot(loss.index, loss[top.config], color=ORANGE, lw=2.0, zorder=3)
    ax.plot(error.index, error[top.config], color=BLUE, lw=2.0, zorder=4)
    ax.scatter([top.best_epoch], [error.loc[top.best_epoch, top.config]], s=50, color=BLUE, edgecolor=PAGE,
               linewidth=1.5, zorder=5)
    ax.set_xlim(-0.7, 40.7)
    ax.set_ylim(0, upper)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.locator_params(axis="y", nbins=5)
    ax.tick_params(labelsize=8.5)
    ax.set_title(F.NAMES[data_set], loc="left", fontsize=10, fontweight="bold", color=INK, pad=4)
    ax.set_title(f"n = {fields:,.0f}", loc="right", fontsize=8.5, color=MUTED, pad=4)


def signed_percent(value):
    return "0.0" if round(value, 1) == 0 else f"{value:+.1f}".replace("-", "−")


def panel_promised(ax, table):
    """Fine-tuned against frozen, RMSE change in %: on the validation folds that chose and on the test folds."""
    table = table.set_index("data_set")
    rows = [(F.NAMES[d], table.loc[d]) for d in F.ORDER] + [(MEAN, table.loc["pooled"])]
    for i, (name, row) in enumerate(rows):
        mean = name == MEAN
        y0 = len(rows) - 1 - i - (0.5 if mean else 0.0)
        weight, marker = ("bold", "D") if mean else ("normal", "o")
        clear = bool(row.test_high < 0 or row.test_low > 0) if mean else bool(row.test_p_holm < 0.05)
        if not mean:                                        # the least and the most of the four fits
            ax.hlines(y0 + 0.17, row.validation_min, row.validation_max, color=BLUE, lw=1.2, alpha=0.6)
        ax.scatter([row.validation], [y0 + 0.17], s=62, marker=marker, color=PAGE, edgecolor=BLUE, linewidth=1.7,
                   zorder=3)
        ax.hlines(y0 - 0.17, row.test_low, row.test_high, color=AQUA, lw=2.2, alpha=0.85)
        ax.scatter([row.test], [y0 - 0.17], s=62, marker=marker, color=AQUA if clear else PAGE,
                   edgecolor=PAGE if clear else AQUA, linewidth=1.7, zorder=3)
        ax.text(-0.03, y0, name, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=9.5,
                color=INK, fontweight=weight)
        ax.text(1.09, y0, signed_percent(row.validation), transform=ax.get_yaxis_transform(),
                ha="center", va="center", fontsize=9.5, color=BLUE, fontweight=weight)
        ax.text(1.27, y0, signed_percent(row.test), transform=ax.get_yaxis_transform(), ha="center",
                va="center", fontsize=9.5, color=GREEN, fontweight="bold" if clear or mean else "normal")
    ax.text(1.09, 1.012, "validation", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=BLUE)
    ax.text(1.27, 1.012, "test", transform=ax.transAxes, ha="center", va="bottom", fontsize=8.5, color=GREEN)
    ax.axhline(0.25, color=LIGHT, lw=1)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_yticks([])
    ax.set_ylim(-1.0, len(rows) - 0.45)
    ax.margins(x=.06)
    ax.locator_params(axis="x", nbins=5)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("RMSE change against the frozen network (%)   ← fine-tuned better")


def fig_curves(piece=None, facts=FACTS):
    if piece is None:
        piece = run_directory(R, CURVE_TABLES)  # the saved run of piece 13
    print("Learning curves from", piece)
    summary = pd.read_csv(piece / "curves_summary.csv")
    best = pd.read_csv(piece / "best_per_setting.csv")
    choices = pd.read_csv(piece / "choices.csv")
    # Each validation curve trains on an inner fit, once per inner fold of each outer fold.
    fields = choices[(choices.arm == "PF") & (choices.level == "inner")].groupby("data_set").n_fit.median()
    curves = {data_set: curve_lines(summary, best, data_set) for data_set in F.ORDER}
    selected_peak = max(max(error[top.config].max(), loss[top.config].max()) for error, loss, top in curves.values())
    # Use the same scale for all surveys, including every selected curve and its frozen starting value.
    upper = np.ceil(2 * max(1, selected_peak * 1.04)) / 2
    fig = plt.figure(figsize=(15.5, 6.3))
    grid = fig.add_gridspec(3, 6, width_ratios=[1, 1, 1, 0.80, 1.5, 0.50], wspace=0.09, hspace=0.32, top=0.835,
                            bottom=0.095, left=0.055, right=0.995)
    first = None
    for at, data_set in enumerate(F.ORDER):
        ax = fig.add_subplot(grid[at // 3, at % 3], sharex=first, sharey=first)
        first = first or ax
        panel_curves(ax, curves[data_set], fields[data_set], data_set, upper)
        if at // 3 < 2:
            plt.setp(ax.get_xticklabels(), visible=False)
        else:
            ax.set_xlabel("epoch")
        if at % 3 > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
        if at == 3:
            ax.set_ylabel(w("error, share of the spread (1 = the mean as prediction)",
                            "error as a share of the variance (1 = predicting the mean)"))
    right = fig.add_subplot(grid[:, 4])
    panel_promised(right, pd.read_csv(facts / "promised.csv"))
    start = right.get_position().x0 - 0.082
    fig.text(0.052, 0.965, w("the curves of fine-tuned Presto", "(a) learning curves of fine-tuned Presto"),
             fontsize=11.5, color=INK, ha="left", va="center")
    fig.text(start, 0.965, w("RMSE change on validation and test folds", "(b) RMSE change on validation and test folds"),
             fontsize=11.5, color=INK, ha="left", va="center")
    look = dict(frameon=False, fontsize=8.8, handlelength=1.6, columnspacing=1.3, borderaxespad=0.0,
                handletextpad=0.5)
    fig.legend(handles=[plt.Line2D([], [], color=ORANGE, lw=2, label="training loss"),
                        plt.Line2D([], [], color=BLUE, lw=2, marker="o", markersize=6.5, markeredgecolor=PAGE,
                                   label="validation error and selected epoch"),
                        plt.Line2D([], [], color=INK, lw=1, ls=(0, (1.5, 2)), label="frozen network (no step)"),
                        plt.Line2D([], [], color=GRAY, lw=0.9, label="other settings (▲ = off-scale peak)")],
               loc="lower left", bbox_to_anchor=(0.05, 0.89), ncol=4, **look)
    fig.legend(handles=[plt.Line2D([], [], color=BLUE, lw=1.2, marker="o", markersize=7, markerfacecolor=PAGE,
                                   markeredgewidth=1.7, label="validation folds, at the chosen point"),
                        plt.Line2D([], [], color=AQUA, lw=2.2, marker="o", markersize=7, markerfacecolor=PAGE,
                                   markeredgewidth=1.7, label="test folds")],
               loc="lower left", bbox_to_anchor=(start - 0.003, 0.89), ncol=2, **look)
    return fig


# ---------------------------------------------------------------- 37 the network

def box(ax, x, y, width, height, text="", face=PAGE, edge=GRAY, size=9.5, colour=INK, weight="normal", lw=1.1,
        radius=0.9, style="-", z=2, hatch=None):
    ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=face, edgecolor=edge, linewidth=lw, linestyle=style, zorder=z, hatch=hatch))
    if text:
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=size, color=colour,
                fontweight=weight, zorder=z + 1, linespacing=1.3)


def arrow(ax, start, end, colour=DARK, lw=1.3, style="-", z=3):
    ax.annotate("", xy=end, xytext=start, zorder=z,
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=lw, linestyle=style, shrinkA=0, shrinkB=0,
                                mutation_scale=11))


def path(ax, points, colour=DARK, lw=1.3, style="-", z=3):
    """A line through the points, with an arrow head at the last one."""
    xs, ys = zip(*points)
    ax.plot(xs[:-1], ys[:-1], color=colour, lw=lw, linestyle=style, zorder=z, solid_capstyle="round")
    arrow(ax, points[-2], points[-1], colour, lw, style, z)


def lock(ax, x, y, colour, opened=False, size=1.0, z=6):
    """A small padlock; opened = the shackle is lifted on one side."""
    ax.add_patch(FancyBboxPatch((x - 0.85 * size, y - 0.9 * size), 1.7 * size, 1.35 * size,
                                boxstyle=f"round,pad=0,rounding_size={0.25 * size}", facecolor=colour,
                                edgecolor=colour, linewidth=0.8, zorder=z))
    ax.add_patch(Arc((x + (0.75 * size if opened else 0.0), y + 0.45 * size), 1.05 * size, 1.5 * size,
                     theta1=0, theta2=180, color=colour, lw=1.6, zorder=z))


def plus(ax, x, y, radius=1.05):
    ax.add_patch(plt.Circle((x, y), radius, facecolor=PAGE, edgecolor=DARK, linewidth=1.2, zorder=4))
    ax.plot([x - 0.6 * radius, x + 0.6 * radius], [y, y], color=DARK, lw=1.2, zorder=5)
    ax.plot([x, x], [y - 0.6 * radius, y + 0.6 * radius], color=DARK, lw=1.2, zorder=5)


def head_line(ax, x, text):
    ax.text(x, 66.0, text.upper(), ha="left", va="center", fontsize=9.0, color=MUTED, fontweight="bold")


def number(value):
    """404160 -> '0.40 M'."""
    return f"{value / 1e6:.2f} M"


def power(value):
    """0.0001 -> '$10^{-4}$' (a power of ten), other values as they are."""
    exponent = np.log10(value)
    return f"$10^{{{int(round(exponent))}}}$" if abs(exponent - round(exponent)) < 1e-9 else f"{value:g}"


def fig_network(facts=FACTS):
    recipe = json.loads((facts / "recipe.json").read_text())
    steps = pd.read_csv(facts / "steps.csv")
    width, codes, base = recipe["width"], recipe["code_widths"], recipe["base"]
    groups = recipe["band_groups"]
    months, least = int(steps.months_median.median()), int(steps.months_least.min())
    tokens = 1 + len(groups) * months
    fig, ax = plt.subplots(figsize=(15.0, 6.8))
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 68)
    ax.set_aspect("equal")
    ax.axis("off")
    lane = 36.0                                             # the height of the gradient line

    # ---- 1 the input: the months of one year, six band groups
    head_line(ax, 1.5, "1  One field, one year")
    names = ["RGB", "red edge", "NIR 10 m", "NIR 20 m", "SWIR", "NDVI"]
    x0, y0, cw, ch = 11.8, 44.4, 1.42, 2.2
    missing = {0, 1}                                        # an example: two months with no clear image
    for column, letter in enumerate("JFMAMJJASOND"):
        ax.text(x0 + (column + 0.5) * cw, y0 + 6 * ch + 0.9, letter, ha="center", va="center", fontsize=7.8,
                color=MUTED)
        for row in range(6):
            empty = column in missing
            ax.add_patch(Rectangle((x0 + column * cw + 0.1, y0 + (5 - row) * ch + 0.14), cw - 0.2, ch - 0.28,
                                   facecolor=PAGE if empty else AQUA, edgecolor=GRAY if empty else AQUA,
                                   linewidth=0.7, linestyle=(0, (1.5, 1.5)) if empty else "-",
                                   alpha=1.0 if empty else 0.35 + 0.1 * ((row * 5 + column * 3) % 6), zorder=2))
    for row, name in enumerate(names):
        ax.text(x0 - 0.7, y0 + (5 - row + 0.5) * ch, name, ha="right", va="center", fontsize=8.8, color=INK)
    ax.text(x0 + cw, y0 + 6 * ch + 2.0, "no clear\nimage", ha="center", va="bottom", fontsize=7.6, color=MUTED,
            linespacing=1.1)
    for at, line in enumerate(["Sentinel-2, each month:", "10 bands and NDVI", "c = months with a clear image"]):
        ax.text(x0 + 6 * cw, y0 - 1.8 - at * 2.3, line, ha="center", va="center", fontsize=8.6, color=MUTED)
    arrow(ax, (x0 + 12 * cw + 0.5, 51.0), (32.1, 51.0))

    # ---- 2 tokens
    head_line(ax, 32.5, "2  Tokens")
    box(ax, 32.5, 56.0, 22, 4.8, "position token: latitude 0,\nlongitude 0 for every field", face=GRAY_TINT,
        edge=GRAY, size=8.2)
    box(ax, 32.5, 47.4, 22, 7.2, "6 linear projections\n(one per band group)", face=AQUA_TINT, edge=AQUA, size=9.6)
    ax.text(43.5, 45.9, "+", ha="center", va="center", fontsize=13, color=DARK, fontweight="bold")
    left, total = 32.5, 22.0
    unit = total / (codes["month"] + codes["band_group"] + codes["place_in_series"])
    for name, key, fixed in [("month", "month", True), ("group", "band_group", False),
                             ("place in series", "place_in_series", True)]:
        span = unit * codes[key]
        box(ax, left, 38.9, span, 5.6, f"{name}\n{codes[key]}\n{'fixed' if fixed else 'learned'}",
            face=GRAY_TINT if fixed else PAGE, edge=GRAY, size=7.6, radius=0.4, hatch="////" if fixed else None)
        left += span
    tx, ty, ts = 58.0, 60.2, 2.05                           # the column of tokens
    for at in range(8):
        if at == 5:
            ax.text(tx + ts / 2, ty - (at + 0.5) * ts - 0.15, "⋮", ha="center", va="center", fontsize=11, color=DARK)
            continue
        first = at == 0
        ax.add_patch(Rectangle((tx + 0.12, ty - (at + 1) * ts + 0.12), ts - 0.24, ts - 0.24,
                               facecolor=GRAY_TINT if first else AQUA_TINT, edgecolor=GRAY if first else AQUA,
                               linewidth=1.0, zorder=3))
    for at, line in enumerate(["1 + 6c", "tokens,", f"width {width}"]):
        ax.text(tx + ts / 2, ty - 8 * ts - 1.4 - at * 2.0, line, ha="center", va="center", fontsize=8.6, color=INK)
    arrow(ax, (54.5, ty - 0.5 * ts), (tx - 0.1, ty - 0.5 * ts), colour=GRAY)
    arrow(ax, (54.5, 51.0), (tx - 0.1, 51.0))

    # ---- 3 the encoder
    head_line(ax, 65.5, "3  Presto encoder")
    box(ax, 65.5, 38.6, 40.5, 22.0, face="#f6f5f1", edge=DARK, lw=1.3, radius=1.4, z=1)
    ax.text(67.6, 58.3, f"{number(recipe['encoder_numbers'])} parameters", ha="left", va="center", fontsize=9.0,
            color=MUTED)
    for at in range(recipe["blocks"]):
        box(ax, 68.0, 49.9 - at * 8.3, 19, 5.8, f"transformer block {at + 1}", face=PAGE, edge=DARK, size=9.6)
    arrow(ax, (77.5, 49.9), (77.5, 47.6))
    arrow(ax, (tx + ts + 0.2, 52.8), (67.6, 52.8))
    box(ax, 92.5, 46.8, 11.5, 8.4, "mean of\nall tokens,\nLayerNorm", face=PAGE, edge=DARK, size=8.8)
    path(ax, [(87.0, 44.5), (90.2, 44.5), (90.2, 51.0), (92.1, 51.0)])
    sx, sy, sh = 108.6, 43.2, 1.95                          # the vector of the field
    for at in range(8):
        ax.add_patch(Rectangle((sx, sy + at * sh), 2.0, sh, facecolor=[GRAY_TINT, "#dedcd4", PAGE][at % 3],
                               edgecolor=DARK, linewidth=0.7, zorder=3))
    ax.text(sx + 1.0, sy - 1.5, "vector", ha="center", va="center", fontsize=8.6, color=INK)
    ax.text(sx + 1.0, sy - 3.5, f"({width})", ha="center", va="center", fontsize=8.6, color=INK)
    arrow(ax, (104.0, 51.0), (sx - 0.2, 51.0))

    # ---- 4 the two heads
    head_line(ax, 113.5, "4  Two heads")
    path(ax, [(sx + 2.0, 55.0), (113.4, 55.0), (113.4, 57.4), (116.6, 57.4)], colour=BLUE)
    box(ax, 117, 54.0, 17, 6.8, "ridge regression", face=BLUE_TINT, edge=BLUE, size=9.6)
    lock(ax, 118.2, 62.9, BLUE)
    ax.text(120.2, 62.8, "P0  frozen: only the head learns", ha="left", va="center", fontsize=8.8, color=BLUE,
            fontweight="bold")
    arrow(ax, (134.0, 57.4), (137.8, 57.4), colour=BLUE)
    ax.text(139.8, 57.4, "ŷ", ha="center", va="center", fontsize=13, color=INK, fontweight="bold")
    path(ax, [(sx + 2.0, 47.0), (113.4, 47.0), (113.4, 44.4), (116.6, 44.4)], colour=ORANGE)
    box(ax, 117, 41.0, 17, 6.8, f"dropout,\nlinear {width} → 1", face=ORANGE_TINT, edge=ORANGE, size=9.6)
    lock(ax, 118.2, 50.1, ORANGE, opened=True)
    ax.text(120.4, 50.0, "PF  fine-tuned: all layers learn", ha="left", va="center", fontsize=8.8, color=ORANGE,
            fontweight="bold")
    arrow(ax, (134.0, 44.4), (137.8, 44.4), colour=ORANGE)
    ax.text(139.8, 44.4, "ẑ", ha="center", va="center", fontsize=13, color=INK, fontweight="bold")

    # ---- the training run of PF, and the way of its gradient
    box(ax, 113.5, 3.0, 35.0, 28.2, face=ORANGE_TINT, edge=ORANGE, lw=1.2, radius=1.2, z=1)
    ax.text(115.3, 28.5, "Training of PF (base setting)", ha="left", va="center", fontsize=9.8, color=INK,
            fontweight="bold")
    batch, rate = recipe["batch_size"], base["lr"]
    lines = ["loss: (ẑ − z)²,  with z = (y − mean) / SD",
             f"optimizer: {'AdamW' if base['optimizer'] == 'adamw' else 'Adam'}, weight decay {base['weight_decay']:g}",
             f"learning rate {power(rate)} (encoder), {power(rate * recipe['head_lr_factor'])} (head)",
             f"dropout {base['dropout']:g}; gradient clipped to length {recipe['grad_clip']:g}",
             f"batches of {batch['default']} fields (Kenya: {batch['more_than_5000_fields']})",
             f"at most {recipe['epochs']} epochs; {len(recipe['grid'])} settings; {len(recipe['seeds'])} seeds",
             "setting and epochs chosen on inner folds",
             "start: the ridge head, so epoch 0 = P0"]
    for at, line in enumerate(lines):
        ax.text(115.3, 25.2 - at * 2.95, line, ha="left", va="center", fontsize=8.5, color=INK)
    arrow(ax, (139.8, 42.4), (139.8, 31.5), colour=ORANGE)
    ax.text(140.9, 37.0, "loss", ha="left", va="center", fontsize=8.4, color=ORANGE, fontweight="bold")
    dashed = dict(color=ORANGE, lw=1.5, linestyle=(0, (4, 2.5)), zorder=3)
    grad = dict(colour=ORANGE, lw=1.5)
    ax.plot([125.5, 125.5], [31.2, lane], **dashed)
    ax.plot([40.75, 125.5], [lane, lane], **dashed)
    arrow(ax, (125.5, lane), (125.5, 40.7), **grad)
    arrow(ax, (85.75, lane), (85.75, 38.3), **grad)
    arrow(ax, (40.75, lane), (40.75, 38.6), **grad)
    ax.text(63.0, lane - 2.0, "gradient of the loss", ha="center", va="center", fontsize=8.6, color=ORANGE,
            fontweight="bold")

    # ---- one transformer block
    box(ax, 32.5, 3.0, 77.5, 28.2, face=PAGE, edge=DARK, lw=1.1, radius=1.2, style=(0, (4, 3)), z=1)
    ax.plot([68.0, 33.1], [41.6, 31.2], color=GRAY, lw=0.8, zorder=0)
    ax.plot([87.0, 109.4], [41.6, 31.2], color=GRAY, lw=0.8, zorder=0)
    ax.text(34.5, 28.5, f"One transformer block (the encoder has {recipe['blocks']})", ha="left", va="center",
            fontsize=9.8, color=INK, fontweight="bold")
    mid = 14.8
    box(ax, 40.5, mid - 3.2, 9.5, 6.4, "Layer-\nNorm", size=8.8, edge=DARK)
    box(ax, 52.5, mid - 3.2, 17.0, 6.4, f"self-attention\n{recipe['heads']} heads", face=GRAY_TINT, edge=DARK, size=9.2)
    plus(ax, 73.2, mid)
    box(ax, 77.8, mid - 3.2, 9.5, 6.4, "Layer-\nNorm", size=8.8, edge=DARK)
    box(ax, 89.8, mid - 3.2, 13.8, 6.4, f"MLP, GELU\n{width} → {recipe['mlp_width']} → {width}", face=GRAY_TINT,
        edge=DARK, size=8.8)
    plus(ax, 106.6, mid)
    arrow(ax, (34.2, mid), (40.2, mid))
    arrow(ax, (50.0, mid), (52.2, mid))
    arrow(ax, (69.5, mid), (71.9, mid))
    arrow(ax, (74.25, mid), (77.5, mid))
    arrow(ax, (87.3, mid), (89.5, mid))
    arrow(ax, (103.6, mid), (105.3, mid))
    ax.plot([107.65, 109.5], [mid, mid], color=DARK, lw=1.3, zorder=3)
    path(ax, [(37.3, mid), (37.3, 23.0), (73.2, 23.0), (73.2, mid + 1.2)], colour=DARK, lw=1.1)
    path(ax, [(75.6, mid), (75.6, 23.0), (106.6, 23.0), (106.6, mid + 1.2)], colour=DARK, lw=1.1)
    ax.text(55.2, 24.4, "skip connection", ha="center", va="center", fontsize=8.0, color=MUTED)
    ax.text(91.1, 24.4, "skip connection", ha="center", va="center", fontsize=8.0, color=MUTED)
    ax.text(61.0, 8.4, "each token looks at all\ntokens of its field", ha="center", va="center", fontsize=8.0,
            color=MUTED, linespacing=1.2)
    ax.text(96.7, 8.4, "dropout at four\nplaces of a block", ha="center", va="center", fontsize=8.0, color=MUTED,
            linespacing=1.2)

    # ---- the key
    ax.text(1.5, 28.5, "Key", ha="left", va="center", fontsize=9.8, color=INK, fontweight="bold")
    keys = [(AQUA_TINT, AQUA, None, "satellite input and its tokens"),
            (BLUE_TINT, BLUE, None, "P0: the encoder stays frozen"),
            (ORANGE_TINT, ORANGE, None, "PF: every layer is trained"),
            (GRAY_TINT, GRAY, "////", "fixed table, never trained")]
    for at, (face, edge, hatch, text) in enumerate(keys):
        box(ax, 1.5, 23.2 - at * 4.0, 3.4, 2.4, face=face, edge=edge, radius=0.4, hatch=hatch)
        ax.text(6.0, 24.4 - at * 4.0, text, ha="left", va="center", fontsize=8.6, color=INK)
    ax.text(1.5, 7.6, f"c is {least} to 12 months (median {months}):", ha="left", va="center", fontsize=8.6,
            color=MUTED)
    ax.text(1.5, 5.3, f"{tokens} tokens for a field with {months} months", ha="left", va="center", fontsize=8.6,
            color=MUTED)
    return fig


if __name__ == "__main__":
    piece = run_directory(R, CURVE_TABLES)
    require_same_run(piece, FACTS)
    save(fig_curves(piece), "52_finetune_curves.png",
         "Fine-tuned Presto on validation and test folds",
         "Piece 13, development folds 1–4. (a) Mean of the 12 curve runs of a data set (4 test folds x 3 inner folds); "
         "blue and orange: the setting with the lowest mean validation error; training loss with dropout on. "
         "(b) Open: the validation folds at the chosen setting and epochs (mean of 4 fits, line = least to most). "
         "Green: the test folds, PF against P0, 95 % interval; filled = clear after Holm (mean: interval excludes 0).")
    save(fig_network(), "52_network.png", "The network of piece 13: Presto, frozen (P0) and fine-tuned (PF)",
         "Every number is read from src/cropyield/finetune.py by piece 15. The months in the grid are an example.")
    print("figures in", F.OUT)
