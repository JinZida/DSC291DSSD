"""The look of the paper charts: colours, the names and the order of the data sets, save() and spread().

The chart scripts of this folder load it. It draws nothing itself.
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def spread(values, gap):
    """Label heights that keep at least `gap` apart, in the same order as the values."""
    order = np.argsort(values)
    placed = np.array(values, dtype=float)[order]
    for i in range(1, len(placed)):
        placed[i] = max(placed[i], placed[i - 1] + gap)
    out = np.empty(len(values))
    out[order] = placed - (placed.mean() - np.mean(values)) * 0.5
    return out
