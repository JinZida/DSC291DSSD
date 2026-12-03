"""The inputs of the picture models, made from the team's pictures.

    M   (monthly table) 10 bands + 5 vegetation indices for each of the 12 months: 180 columns
    A1  (season table)  the peak and the mean of each index over the months: 10 columns

A picture model gets these numbers only: never a position, a district or a year.
"""
import numpy as np
import pandas as pd

BANDS = ["b02", "b03", "b04", "b05", "b06", "b07", "b08", "b8a", "b11", "b12"]
INDICES = ["ndvi", "gcvi", "ndre", "mtci", "ndmi"]
MONTHS = range(1, 13)


def indices(b):
    """Five vegetation indices from the bands b of one month. A division by 0 gives an empty value."""
    out = {"ndvi": (b["b08"] - b["b04"]) / (b["b08"] + b["b04"]),
           "gcvi": b["b08"] / b["b03"] - 1,
           "ndre": (b["b8a"] - b["b05"]) / (b["b8a"] + b["b05"]),
           "mtci": (b["b06"] - b["b05"]) / (b["b05"] - b["b04"]),
           "ndmi": (b["b8a"] - b["b11"]) / (b["b8a"] + b["b11"])}
    return {name: value.replace([np.inf, -np.inf], np.nan) for name, value in out.items()}


def monthly_table(pictures):
    """M: the bands and the indices of each month, in a fixed column order (sorted by name, then month)."""
    table = pictures[[f"{band}_m{month}" for band in BANDS for month in MONTHS]].copy()
    for month in MONTHS:
        bands = {band: pictures[f"{band}_m{month}"] for band in BANDS}
        for name, value in indices(bands).items():
            table[f"{name}_m{month}"] = value
    names = sorted(BANDS + INDICES)
    return table[[f"{name}_m{month}" for name in names for month in MONTHS]]


def season_table(monthly):
    """A1: for each index, its peak (max) and its mean over the months that have a value."""
    table = pd.DataFrame(index=monthly.index)
    for name in INDICES:
        months = monthly[[f"{name}_m{month}" for month in MONTHS]]
        table[f"{name}_max"] = months.max(axis=1)
        table[f"{name}_mean"] = months.mean(axis=1)
    return table
