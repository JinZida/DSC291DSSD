"""Read the shared team database through the frozen all-year spatial partition.

Fold 0 is sealed throughout this run. Model readers join the permitted field IDs
inside DuckDB before returning yields or crop-cut measurements to Python.
The development picture cache is derived from the same database.
"""
import gzip
import hashlib
import io
import os
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = os.environ.get("CROPYIELD_DATA", str(ROOT / "data/team_data_full_v1.duckdb"))
PUBLISHED_FOLDS = ROOT / "protocol/zida_folds.csv.gz"
FOLD_PROTOCOL = "zida-all-years-2km-fold0"
FOLD_SHA256 = "ec1063d62cda4a7d8903760213c0dbf59eb9591e6c03129cb2f0852cfd52bfdd"
SOURCE_SHA256 = "17fe82d849c7afff71ff20152fff42b912458ffecc75dec1f54d2d67e6149fd9"
PICTURES_FILE = ROOT / "data/evaluation/all_year_spatial_clusters/development_pictures.parquet"

# The 9 data sets with a score of their own, and 2 that only add training fields.
SCORED = ["kenya_oaf", "malawi_oaf_2020", "malawi_2022", "malawi_2023", "zimbabwe_2024",
          "zimbabwe_lacuna", "tanzania_oaf", "zambia_oaf", "rwanda_oaf"]
TRAIN_ONLY = ["burundi_oaf", "uganda_oaf"]
VECTOR_TABLES = {"P": "emb_presto", "GL": "emb_galileo_tiny", "GB": "emb_galileo_base", "OE": "emb_olmoearth",
                 "AE": "emb_alphaearth", "TS": "emb_tessera", "MK": "emb_mosaiks"}
FEATURE_TABLES = {*VECTOR_TABLES.values(), "extra_terrain", "extra_soil", "extra_weather_agera5",
                  "extra_rain_chirps", "monthly_clearest"}


def fold_manifest():
    """Read the frozen ID/cluster/fold map. The hash is of the uncompressed, sorted CSV."""
    raw = gzip.decompress(PUBLISHED_FOLDS.read_bytes())
    if hashlib.sha256(raw).hexdigest() != FOLD_SHA256:
        raise ValueError("Spatial assignments differ from the frozen release")
    return pd.read_csv(io.BytesIO(raw))


@lru_cache(maxsize=2)
def _file_hash(path, size, modified):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_database():
    """Check the exact single source used for this release, including the imagery and vectors."""
    path = Path(DATA_FILE).resolve()
    state = path.stat()
    digest = _file_hash(str(path), state.st_size, state.st_mtime_ns)
    if digest != SOURCE_SHA256:
        raise ValueError(f"Expected the shared full database (SHA-256 {SOURCE_SHA256}), got {digest}")
    return digest


def development_folds(ids=None):
    """Return only development IDs. A request containing an unknown or sealed ID fails."""
    manifest = fold_manifest()
    dev = manifest.loc[manifest.fold.between(1, 4)]
    if ids is None:
        return dev
    requested = pd.Index(ids)
    if requested.has_duplicates or requested.hasnans or not requested.isin(dev.field_season_id).all():
        raise ValueError("Model inputs require unique IDs from development folds 1–4")
    return dev.set_index("field_season_id").loc[requested].rename_axis("field_season_id").reset_index()


def _read(sql, parameters=None, fields=None):
    """Execute an internal read-only query, optionally registering a restricted list of IDs."""
    verify_database()
    with duckdb.connect(str(DATA_FILE), read_only=True) as db:
        if fields is not None:
            db.register("selected_fields", fields)
        return db.execute(sql, parameters or []).df()


def field_metadata():
    """All retained field locations and group identifiers; this query projects no outcomes."""
    meta = _read("""
        select l.field_season_id, l.data_set, l.country_iso3, l.season_year,
               coalesce(l.season, '') as season, f.village, l.district, f.region,
               l.latitude, l.longitude
        from labels l join folds f using (field_season_id)
        where l.keep order by l.field_season_id
    """)
    result = fold_manifest().merge(meta, on="field_season_id", how="outer", validate="one_to_one", indicator=True)
    if not result._merge.eq("both").all():
        raise ValueError("The retained field IDs in the database do not match Zida's frozen split")
    return result.drop(columns="_merge").sort_values("field_season_id").reset_index(drop=True)


def load_fields():
    """Development rows in stable ID order. Cell identifies a survey village, year and season."""
    development = development_folds()
    fields = _read("""
        select d.field_season_id, f.data_set, f.country_iso3, f.season_year,
               coalesce(f.season, '') as season, f.village, l.district, f.region,
               l.latitude, l.longitude, d.fold, d.spatial_cluster, l.strict, l.yield_t_ha
        from selected_fields d join folds f using (field_season_id) join labels l using (field_season_id)
        where d.fold between 1 and 4 and l.keep order by d.field_season_id
    """, fields=development)
    if not fields.field_season_id.equals(development.field_season_id.reset_index(drop=True)):
        raise ValueError("Missing or duplicate development field in the full database")
    if not np.isfinite(fields.yield_t_ha).all():
        raise ValueError("Missing development yield; check that the full database was supplied")
    fields["cell"] = fields.village + "|" + fields.season_year.astype(str) + "|" + fields.season
    return fields


def load_pictures():
    """The development fields' ten Sentinel-2 bands in twelve calendar months (January first)."""
    verify_database()
    if not PICTURES_FILE.is_file():
        raise FileNotFoundError("Build development imagery from the shared database with python run_all.py 03")
    table = pq.read_table(PICTURES_FILE)
    meta = table.schema.metadata or {}
    if meta.get(b"fold_sha256") != FOLD_SHA256.encode() or meta.get(b"database_sha256") != SOURCE_SHA256.encode():
        raise ValueError("The development imagery comes from another database or spatial partition")
    frame = table.to_pandas().set_index("field_season_id")
    if not frame.index.equals(pd.Index(development_folds().field_season_id)):
        raise ValueError("The imagery does not cover exactly development folds 1–4")
    return frame.astype("float64")


def feature_rows(table, ids=None, columns=None):
    """Read selected feature columns for development fields only, directly from the common database."""
    if table not in FEATURE_TABLES:
        raise ValueError(f"Unknown feature table {table!r}")
    if columns is not None and (not columns or not all(c.isidentifier() for c in columns)):
        raise ValueError("Expected feature column names")
    projection = ", ".join(f't."{c}"' for c in columns) if columns else "t.*"
    return _read(f"select {projection} from {table} t semi join selected_fields using (field_season_id)",
                 fields=development_folds(ids))


def load_data_file_pictures(which_year="this_season"):
    """Clearest pass in each season month, including the previous-year negative control."""
    if which_year not in ("this_season", "previous_year"):
        raise ValueError("Expected this_season or previous_year")
    return _read("""
        select field_season_id, season_month, b01, b02, b03, b04, b05, b06, b07, b08, b8a, b09, b11, b12
        from monthly_clearest semi join selected_fields using (field_season_id)
        where which_year = ? and status = 'clear' order by field_season_id, season_month
    """, [which_year], development_folds())


def load_measurements(ids, names):
    """Repeated crop cuts for the requested development fields, filtered in SQL in both archives."""
    source = " union all ".join(
        f"select field_season_id, measurement, value from {schema}.label_measurements "
        "semi join selected_fields using (field_season_id) where measurement in (select unnest(?))"
        for schema in ("raw_oaf5", "raw_v1"))
    return _read(source, [list(names), list(names)], development_folds(ids))


def load_vectors(name, ids):
    """Frozen external vectors; a missing/unusable embedding is imputed inside each model fit."""
    ids = list(ids)
    table = feature_rows(VECTOR_TABLES[name], ids)
    ok = table.embedding.notna().to_numpy()
    if "embedded" in table.columns:
        ok = ok & table.embedded.fillna(False).to_numpy(dtype=bool)
    table = table[ok]
    values = np.stack(table.embedding.to_numpy()).astype(np.float64)
    good = np.isfinite(values).all(axis=1)
    vectors = pd.DataFrame(values[good], index=table.field_season_id.to_numpy()[good])
    return vectors.reindex(ids).to_numpy()
