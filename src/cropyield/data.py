"""Load the data. The code reads two files and nothing else:

    data/team_data_open_v1.duckdb                the "open copy" of the team's data file: fields,
                                                 yields, folds, positions, stored vectors. The yields
                                                 of the locked test fields are NOT in this file.
    data/clean/team_full_year_pictures.parquet   the team's pictures: 10 bands x 12 calendar months
                                                 for each kept field (no yield)

THE LOCK: fold 0 (a fifth of the villages) and each field within 2 km of it are kept for one
final test. load_fields() drops these rows, so no model, no tuning step and no score sees them.

NOTE: THE FOLD 0 IS NEVER USED FOR TRAINING NOR PREDICTION!!!
"""
import os

import duckdb
import numpy as np
import pandas as pd

DATA_FILE = os.environ.get("CROPYIELD_DATA", "data/team_data_open_v1.duckdb")
PICTURES_FILE = "data/clean/team_full_year_pictures.parquet"

# The 9 data sets with a score of their own, and 2 that only add training fields.
SCORED = ["kenya_oaf", "malawi_oaf_2020", "malawi_2022", "malawi_2023", "zimbabwe_2024",
          "zimbabwe_lacuna", "tanzania_oaf", "zambia_oaf", "rwanda_oaf"]
TRAIN_ONLY = ["burundi_oaf", "uganda_oaf"]


def query(sql):
    """Run one SQL query on the open copy (read only) and give back a table."""
    with duckdb.connect(DATA_FILE, read_only=True) as con:
        return con.execute(sql).df()


def load_fields():
    """One row per field-season that a model may see: not locked, village fold 1 to 4.

    Columns: the id, data set, country, year, season, village, district, region, position,
    the folds (fold, region_fold), the frozen 2 km gaps (gap_1 ... gap_4), and the yield.
    `cell` = village + year + season (a "village-season").
    """
    df = query("""
        select f.field_season_id, f.data_set, f.country_iso3, f.season_year,
               coalesce(f.season, '') as season, f.village, l.district, f.region,
               l.latitude, l.longitude, f.fold, f.region_fold,
               f.gap_1, f.gap_2, f.gap_3, f.gap_4, l.strict, l.yield_t_ha
        from folds f join labels l using (field_season_id)
        where f.locked = false and f.fold between 1 and 4
        order by f.field_season_id
    """)
    for gap in ["gap_1", "gap_2", "gap_3", "gap_4"]:
        df[gap] = df[gap].astype(bool)
    df["cell"] = df.village + "|" + df.season_year.astype(str) + "|" + df.season
    return df


def load_pictures():
    """The team's pictures: one row per field, columns {band}_m{month} (month 1 = January)."""
    return pd.read_parquet(PICTURES_FILE).set_index("field_season_id").astype("float64")


def load_data_file_pictures(which_year="this_season"):
    """The pictures of the data file: the clearest pass of each SEASON month (month 1 = the first
    month of the season), 12 bands. One row per field and month. `which_year` = "this_season" or
    "previous_year" (the wrong-year test). The stored vectors of the foundation models were made
    from these pictures."""
    return query(f"""
        select field_season_id, season_month, b01, b02, b03, b04, b05, b06, b07, b08, b8a, b09, b11, b12
        from monthly_clearest
        where which_year = '{which_year}' and status = 'clear'
        order by field_season_id, season_month
    """)


# The stored vectors of the frozen foundation models (made once from the pictures, never trained by us).
VECTOR_TABLES = {"P": "emb_presto", "GL": "emb_galileo_tiny", "GB": "emb_galileo_base", "OE": "emb_olmoearth",
                 "AE": "emb_alphaearth", "TS": "emb_tessera", "MK": "emb_mosaiks"}


def load_vectors(name, ids):
    """The vectors of one foundation model for the given field ids: one row per id.
    A field with no usable vector gets an empty row (NaN); at fit time it gets the training median."""
    table = query(f"select * exclude (release) from {VECTOR_TABLES[name]}")
    ok = table.embedding.notna().to_numpy()
    if "embedded" in table.columns:                      # False = a zero vector on disk: not usable
        ok = ok & table.embedded.fillna(False).to_numpy(dtype=bool)
    table = table[ok]
    values = np.stack(table.embedding.to_numpy()).astype(np.float64)
    good = np.isfinite(values).all(axis=1)
    vectors = pd.DataFrame(values[good], index=table.field_season_id.to_numpy()[good])
    return vectors.reindex(list(ids)).to_numpy()
