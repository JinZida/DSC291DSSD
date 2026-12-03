"""Inputs with no picture, from the open copy (used by piece 31; old piece 07b, in old/, used it too):

    TR   terrain: elevation, slope, relief                                   (n, 3)
    SO   soil: the 14 SoilGrids layers that end in "cm_mean"                  (n, 14)
    W    weather of each SEASON month: AgERA5 temperature and rain, CHIRPS rain (n, 9 months, 3)

A value that the table marks as not valid becomes empty (NaN).
"""
import numpy as np
import pandas as pd

from cropyield.data import query

MONTHS = 9                       # the longest season has 9 months
TERRAIN = ["elevation_m", "slope_deg", "relief_3x3_m"]
WEATHER = [("extra_weather_agera5", "agera5_temperature_2m_k", "agera5_temperature_valid"),
           ("extra_weather_agera5", "agera5_total_precipitation_m", "agera5_precipitation_valid"),
           ("extra_rain_chirps", "chirps_precip_mm", "chirps_valid")]


def one_value_per_field(table, ids, columns, valid):
    """(n, columns): one row per id; empty where `valid` is not True."""
    found = table.set_index("field_season_id").reindex(list(ids))
    out = np.array(found[list(columns)], dtype=float)
    out[~found[valid].eq(True).fillna(False).to_numpy(dtype=bool)] = np.nan
    out[~np.isfinite(out)] = np.nan
    return out


def one_value_per_month(table, ids, column, valid):
    """(n, 9 months): one row per id; empty where the month is missing or not valid."""
    good = table[table[valid].eq(True).fillna(False).to_numpy(dtype=bool)]
    out = np.full((len(ids), MONTHS), np.nan)
    row = pd.Index(list(ids)).get_indexer(good.field_season_id)
    month = good.season_month.to_numpy(dtype=int) - 1
    out[row[row >= 0], month[row >= 0]] = good[column].to_numpy(dtype=float)[row >= 0]
    out[~np.isfinite(out)] = np.nan
    return out


def load_terrain(ids):
    return one_value_per_field(query("select * from extra_terrain"), ids, TERRAIN, "terrain_valid")


def load_soil(ids):
    soil = query("select * from extra_soil")
    layers = [name for name in soil.columns if name.endswith("cm_mean")]
    return one_value_per_field(soil, ids, layers, "soilgrids_valid")


def load_weather(ids):
    tables = {name: query(f"select * from {name}") for name in ["extra_weather_agera5", "extra_rain_chirps"]}
    return np.stack([one_value_per_month(tables[name], ids, column, valid) for name, column, valid in WEATHER], axis=2)


def with_flags(values):
    """The values (flattened to one row per field) and one column per value that says "missing"."""
    flat = values.reshape(len(values), -1)
    return np.column_stack([flat, np.isnan(flat).astype(float)])
