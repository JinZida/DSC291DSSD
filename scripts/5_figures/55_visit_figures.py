"""55  The chart of the visit lists (piece 41). No model is fitted.

    55  visit curves    (a) recall at home, (b) recall abroad, (c) precision of the best list at home and abroad,
                        for 10 % to 50 % of the fields of each village-season visited

Writes results/figures/55_visit_curves.png; with the word "paper" after the command the chart goes to
results/figures/paper/ with no title and no note in the image.
Run from the repository folder:   python scripts/5_figures/55_visit_figures.py [paper]
"""
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W = load_module("why_figures", "scripts/5_figures/54_why_figures.py")      # colours, save(), w(): talk or paper wording
w, save = W.w, W.save
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = W.BLUE, W.ORANGE, W.AQUA, W.GRAY, W.INK, W.MUTED
R = Path("results/41_visit_lists")
HOME = [("L1", GRAY, "place and year (no imagery)"), ("L2", BLUE, "+ spectral features"),
        ("L4", ORANGE, "+ foundation models (top stack)")]
ABROAD = [("GL", GRAY, "Galileo, tonnes"), ("GLc", ORANGE, "Galileo, village-centred"),
          ("S", BLUE, "stack of ten, tonnes"), ("Sc", AQUA, "stack of ten, village-centred")]


def curve(ax, pooled, name, colour, label, score="recall", band=True, style="-"):
    part = pooled[pooled["list"] == name].sort_values("visit")
    x = 100 * part.visit
    if band:
        ax.fill_between(x, 100 * part[f"{score}_low"], 100 * part[f"{score}_high"], color=colour, alpha=0.13, lw=0)
    ax.plot(x, 100 * part[score], color=colour, lw=2.2, marker="o", ms=5, ls=style, label=label)


def fig_visit_curves(curves):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"wspace": 0.28})
    for ax, setting, lists, title in [(axes[0], "home", HOME, w("home: unseen villages", "(a) recall at home: unseen villages")),
                                      (axes[1], "abroad", ABROAD, w("abroad: a new country",
                                                                    "(b) recall abroad: held-out country"))]:
        pooled = curves[(curves.setting == setting) & (curves.data_set == "pooled")]
        curve(ax, pooled, "chance", INK, w("a random list", "random list (chance)"), band=False, style="--")
        for name, colour, label in lists:
            curve(ax, pooled, name, colour, label)
        at = pooled[pooled.visit == 0.2].set_index("list").recall
        best = max((name for name, _, _ in lists), key=lambda name: at[name])
        ax.annotate(f"{100 * at[best]:.0f} %", xy=(20, 100 * at[best]), xytext=(13.5, 100 * at[best] + 9),
                    fontsize=9.5, fontweight="bold", color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        ax.annotate(f"{100 * at['chance']:.0f} %", xy=(20, 100 * at["chance"]), xytext=(23, 100 * at["chance"] - 9),
                    fontsize=9, color=MUTED, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        ax.set_title(title, loc="left", fontsize=10.5)
        ax.set_xlabel(w("fields of each village visited (%)", "share of the fields of each village visited (%)"))
        ax.set_ylabel(w("weakest fifth found (%)", "share of the weakest fifth found (recall, %)"))
        ax.set_xticks([10, 20, 30, 40, 50])
        ax.set_ylim(0, 75)
        ax.legend(loc="upper left", frameon=False, fontsize=8)

    ax = axes[2]                                                      # (c) precision of the best lists
    for setting, name, colour, label in [("home", "L4", ORANGE, "home: top stack"),
                                         ("abroad", "Sc", AQUA, "abroad: centred stack"),
                                         ("abroad", "GLc", "#c99a2e", "abroad: centred Galileo")]:
        curve(ax, curves[(curves.setting == setting) & (curves.data_set == "pooled")], name, colour, label, "precision")
    curve(ax, curves[(curves.setting == "abroad") & (curves.data_set == "pooled")], "chance", INK,
          w("a random list", "random list (chance)"), "precision", band=False, style="--")
    ax.set_title(w("precision: visits that hit a weak field", "(c) precision: visits that reach a weakest-fifth field"),
                 loc="left", fontsize=10.5)
    ax.set_xlabel(w("fields of each village visited (%)", "share of the fields of each village visited (%)"))
    ax.set_ylabel(w("visits on a weakest-fifth field (%)", "share of visits on a weakest-fifth field (precision, %)"))
    ax.set_xticks([10, 20, 30, 40, 50])
    ax.set_ylim(15, 42)
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    save(fig, "55_visit_curves.png", "RQ4  Visit lists inside villages: about 1.5 times chance, at home and in a new country",
         "Piece 41. One list per village-season of 5+ fields; target = the weakest fifth of its fields. Mean of 9 data sets; "
         "bands = 95 % intervals from 2,000 re-draws of villages. Lists are made at the end of the season.")


if __name__ == "__main__":
    fig_visit_curves(pd.read_csv(R / "curves.csv"))
    print("figures in", W.F.OUT)
