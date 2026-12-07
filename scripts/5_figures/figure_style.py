"""The look of the paper charts: colours, the names and the order of the data sets, save() and spread().

The chart scripts of this folder load it. It draws nothing itself.
"""
import sys
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("results/figures")
if "talk" in sys.argv[1:]:
    OUT = OUT / "talk"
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
    # Put the talk text outside the measured chart; several panels already use its full height.
    fig.canvas.draw()
    bounds = fig.get_tightbbox()
    width, height = fig.get_size_inches()
    left = bounds.x0 / width
    fig.suptitle(textwrap.fill(title, max(25, int(bounds.width * 10))), x=left, y=(bounds.y1 + 0.09) / height,
                 ha="left", va="bottom", fontsize=12, fontweight="bold", color=INK)
    fig.text(left, (bounds.y0 - 0.10) / height, textwrap.fill(note, max(40, int(bounds.width * 16))),
             fontsize=8, color=MUTED, ha="left", va="top")
    OUT.mkdir(parents=True, exist_ok=True)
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
