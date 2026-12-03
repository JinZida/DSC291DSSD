"""Step 1 of release ``passarchive_oaf5_v1``: every One Acre Fund survey row of the five countries that v1 lacks.

Same readers and the same rules as v1 (``survey.py``): every row of Tanzania, Zambia, Rwanda, Burundi and Uganda
in the full workbook (all crops, all years), and the curated rows of those countries and Nigeria; a curated row
that matches exactly one full-workbook row shares its field-season. Nothing is filtered: a row without a field
GPS point (many have only the site point) stays, with location quality ``missing`` as in v1, and gets no pixels.
No legacy tables and no frozen splits exist for these rows, so those columns are empty and ``splits`` has no row.

Writes the same nine Parquet tables, with the same column types, to ``data/passarchive_oaf5_v1/staging/survey``.
Run: ``PASSARCHIVE_RELEASE=passarchive_oaf5_v1 python -m cropyield.archive.survey``
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa

from . import ids, paths
from .survey import CURATED_FACTOR, link_curated, read_oaf_curated, read_oaf_full, sha256

COUNTRIES = ("Tanzania", "Zambia", "Rwanda", "Burundi", "Uganda")
CURATED_ISOS = ("TZA", "ZMB", "RWA", "BDI", "UGA", "NGA")

S, B, I, F, D = pa.large_string(), pa.bool_(), pa.int64(), pa.float64(), pa.date32()
SCHEMAS = {   # the column types of the v1 staging tables
    "source_files": [("source_file_id", S), ("dataset", S), ("title", S), ("licence", S), ("path", S), ("bytes", I),
                     ("rows_in_scope", I), ("rows_other_countries", I)],
    "source_records": [("source_observation_id", S), ("field_season_id", S), ("dataset", S), ("source_file_id", S),
                       ("provider_record_id", S), ("provider_id_damaged_by_excel", B), ("source_row_number", I),
                       ("country_iso3", S), ("crop_raw", S), ("crop", S), ("harvest_year", I), ("label_status", S),
                       ("location_quality", S), ("usable_at_field_scale", B), ("payload_json", S)],
    "fields": [("field_season_id", S), ("primary_source_observation_id", S), ("dataset", S), ("country_iso3", S),
               ("crop", S), ("harvest_year", I), ("year_basis", S), ("year_inferred", B), ("window_status", S),
               ("season_raw", S), ("planting_date", D), ("harvest_date", D), ("survey_date", D),
               ("survey_date_basis", S), ("admin_unit", S), ("site_unit", S), ("intercropped", B), ("irrigated", B),
               ("geometry_type", S), ("latitude", F), ("longitude", F), ("geometry_wkt_wgs84", S),
               ("geometry_transformation", S), ("source_crs", S), ("source_geometry_wkt", S),
               ("polygon_was_invalid", B), ("location_quality", S), ("usable_at_field_scale", B),
               ("unusable_reason", S), ("location_id", S), ("identity_status", S), ("overlap_group_id", S),
               ("n_source_records", I), ("legacy_cohort", S), ("legacy_include_primary", B),
               ("legacy_exclusion_reason", S), ("fold0_reserved", B)],
    "locations": [("location_id", S), ("geometry_type", S), ("geometry_wkt_wgs84", S), ("latitude", F),
                  ("longitude", F), ("country_iso3", S), ("n_field_seasons", I)],
    "field_source_crosswalk": [("field_season_id", S), ("source_observation_id", S), ("link_role", S),
                               ("match_method", S), ("n_candidates", I)],
    "labels": [("field_season_id", S), ("source_observation_id", S), ("crop", S), ("label_status", S),
               ("yield_raw", F), ("yield_raw_unit", S), ("yield_kg_ha", F), ("yield_conversion", S),
               ("moisture_basis", S), ("n_cuts", I), ("cut_area_m2", F), ("protocol", S), ("zero_evidence", S)],
    "label_measurements": [("field_season_id", S), ("source_observation_id", S), ("measurement", S),
                           ("cut_number", F), ("value", F), ("unit", S)],
    "splits": [("split_name", S), ("field_season_id", S), ("obs_id", S), ("season_year", I), ("cluster_id", S),
               ("group_id", S), ("fold", I), ("repeat", I)],
    "split_specs": [("split_name", S), ("frozen", B), ("version", S), ("cohort", S), ("family", S),
                    ("source_file", S), ("sha256", S), ("rows", I), ("seed", I), ("generator_commit", S)],
}


def typed(name: str, table: pd.DataFrame) -> pa.Table:
    """The table with exactly the v1 columns, in the v1 order, with the v1 types (empty columns included)."""
    schema = pa.schema(SCHEMAS[name])
    frame = table.reindex(columns=schema.names).astype(object).where(table.reindex(columns=schema.names).notna(), None)
    return pa.Table.from_pandas(frame, schema=schema, preserve_index=False)


TOLERANCE = 1e-6       # kg/ha: on the kg/acre column a curated row and its workbook row agree to about 1e-12


def one_per_workbook_row(one: dict, frame: pd.DataFrame) -> tuple[dict, list]:
    """A workbook row takes at most one curated row. When two match it, keep the one with the same harvest date
    (if exactly one has it); the others stay field-seasons of their own."""
    harvest = frame.set_index("source_observation_id").harvest_date
    targets: dict[str, list[str]] = {}
    for curated, full in one.items():
        targets.setdefault(full, []).append(curated)
    dropped = []
    for full, curated_rows in targets.items():
        if len(curated_rows) < 2:
            continue
        same = [c for c in curated_rows if pd.notna(harvest[c]) and harvest[c] == harvest[full]]
        keep = same[0] if len(same) == 1 else None
        dropped += [c for c in curated_rows if c != keep]
    return {c: f for c, f in one.items() if c not in dropped}, sorted(dropped)


def site_only_copies(frame: pd.DataFrame, links: pd.DataFrame, per_acre: dict) -> dict:
    """Unlinked curated rows that equal exactly one workbook row with only a site point (same country, year,
    harvest date, kg/acre x 2.41705, planting date equal or missing, curated point within 0.00151 degrees of the
    site point). Counted, not merged: the v1 rule needs the field point, and neither copy has a usable location."""
    unlinked = set(links[links.candidates.map(len) == 0].curated_id)
    curated = frame[frame.source_observation_id.isin(unlinked)]
    full = frame[(frame.dataset == "one_acre_fund_full") & frame.latitude.isna()].copy()
    site = full.payload_json.map(json.loads)
    full["site_lat"], full["site_lon"] = site.map(lambda r: r.get("site_latitude")), site.map(lambda r: r.get("site_longitude"))
    full["as_curated"] = full.source_observation_id.map(per_acre) * CURATED_FACTOR
    full = full[full.site_lat.notna() & full.as_curated.notna()]
    out: dict[str, int] = {}
    for row in curated.itertuples():
        point = curated.payload_json[row.Index]
        lat, lon = (json.loads(point).get(k) for k in ("lat", "lon"))
        near = full[(full.country_iso3 == row.country_iso3) & (full.harvest_year == row.harvest_year)
                    & (full.as_curated - row.yield_raw).abs().le(TOLERANCE)
                    & (full.site_lat - lat).abs().le(0.00151) & (full.site_lon - lon).abs().le(0.00151)
                    & (full.harvest_date == row.harvest_date)]
        if pd.notna(row.planting_date):
            near = near[near.planting_date.isna() | (near.planting_date == row.planting_date)]
        if len(near) == 1:
            out[row.country_iso3] = out.get(row.country_iso3, 0) + 1
    return dict(sorted(out.items()))


def build() -> dict:
    raw, out, data = paths.raw_dir(), paths.staging_dir("survey"), paths.data_dir()
    out.mkdir(parents=True, exist_ok=True)
    sources = [
        ("one_acre_fund_full", raw / "one_acre_fund_full" / "one_acre_fund_mel_data_all_countries.xlsx",
         "One Acre Fund MEL data, all countries (workbook, sheet Data)", "CC BY 4.0"),
        ("one_acre_fund_curated", raw / "one_acre_fund_curated" / "One_Acre_Fund_MEL_maize_survey_data_2016-2022.csv",
         "One Acre Fund MEL maize survey data 2016-2022, curated (Zenodo 11122388)", "CC BY 4.0"),
    ]
    files, records, measures = [], [], []
    for dataset, path, title, licence in sources:
        file_id = sha256(path)
        if dataset == "one_acre_fund_full":
            new, extra, info = read_oaf_full(path, file_id, COUNTRIES)
            skipped = int(info.out_of_scope_rows[0])
        else:
            new, extra, skipped = read_oaf_curated(path, file_id, CURATED_ISOS)
        records += new
        measures += extra
        files.append({"source_file_id": file_id, "dataset": dataset, "title": title, "licence": licence,
                      "path": path.relative_to(data).as_posix(), "bytes": path.stat().st_size,
                      "rows_in_scope": len(new), "rows_other_countries": skipped})
        print(f"{dataset}: {len(new)} rows in scope, {skipped} rows of other countries", flush=True)

    frame = pd.DataFrame(records)
    points = frame.geometry_type.eq("point") & frame.latitude.notna()
    frame["geometry_wkt_wgs84"], frame["geometry_transformation"] = None, None
    frame.loc[points, "geometry_wkt_wgs84"] = [f"POINT ({lon:.7f} {lat:.7f})" for lon, lat in
                                               zip(frame.longitude[points], frame.latitude[points])]
    frame.loc[points, "geometry_transformation"] = "none"
    frame["polygon_was_invalid"] = False
    assert frame.source_observation_id.is_unique, "source_observation_id repeats"

    # --- field-seasons: one per source record, except a curated row that matches exactly one full-workbook row
    # match on the kg/acre column (the curated release multiplied it by 2.41705; Burundi's kg/ha column is rounded)
    per_acre = {row["source_observation_id"]: row["value"] for row in measures if row["measurement"] == "yield_kg_pa"}
    links = link_curated(frame, pd.Series(per_acre, dtype=float), tolerance=TOLERANCE)
    one = {row.curated_id: row.candidates[0] for row in links.itertuples() if len(row.candidates) == 1}
    many = {row.curated_id: row.candidates for row in links.itertuples() if len(row.candidates) > 1}
    one, unlinked_twins = one_per_workbook_row(one, frame)
    primary_of = {obs: one.get(obs, obs) for obs in frame.source_observation_id}
    frame["field_season_id"] = [ids.field_season_id([primary_of[obs]]) for obs in frame.source_observation_id]
    crosswalk = pd.DataFrame({
        "field_season_id": frame.field_season_id, "source_observation_id": frame.source_observation_id,
        "link_role": ["same_record_other_release" if obs in one else "primary" for obs in frame.source_observation_id],
        "match_method": ["year + yield (kg/acre) x 2.41705 + point within 0.00151 deg + planting date" if obs in one or obs in many
                         else None for obs in frame.source_observation_id],
        "n_candidates": [1 if obs in one else len(many.get(obs, [])) for obs in frame.source_observation_id],
    })
    overlap = {}
    for group, (curated_id, candidates) in enumerate(sorted(many.items()), start=1):
        for obs in [curated_id, *candidates]:
            overlap[obs] = f"overlap_{group:04d}"
    linked = set(one.values())

    primary = frame[frame.source_observation_id.map(primary_of) == frame.source_observation_id].copy()
    primary["identity_status"] = ["ambiguous_overlap" if obs in overlap else "linked_confident" if obs in linked
                                  else "single_source" for obs in primary.source_observation_id]
    primary["overlap_group_id"] = primary.source_observation_id.map(overlap)
    primary["n_source_records"] = primary.field_season_id.map(crosswalk.field_season_id.value_counts())
    primary["window_status"] = np.where(primary.harvest_year.notna(), "dated", "undated")
    primary["location_id"] = [ids.location_id(wkt) if usable and wkt else None for wkt, usable in
                              zip(primary.geometry_wkt_wgs84, primary.usable_at_field_scale)]
    for column in ("legacy_cohort", "legacy_include_primary", "legacy_exclusion_reason"):
        primary[column] = None                       # no older label table holds these rows
    fields = primary.rename(columns={"source_observation_id": "primary_source_observation_id"})
    fields["fold0_reserved"] = False                 # no frozen split; Stage 0 folds_v3 holds the lock
    assert fields.field_season_id.is_unique

    labels = primary
    by_obs = frame.set_index("source_observation_id").field_season_id
    measurements = pd.DataFrame(measures)
    measurements.insert(0, "field_season_id", measurements.source_observation_id.map(by_obs))
    usable = fields[fields.location_id.notna()]
    locations = (usable.groupby("location_id", sort=True)
                 .agg(geometry_type=("geometry_type", "first"), geometry_wkt_wgs84=("geometry_wkt_wgs84", "first"),
                      latitude=("latitude", "first"), longitude=("longitude", "first"),
                      country_iso3=("country_iso3", "first"), n_field_seasons=("field_season_id", "size"))
                 .reset_index())

    tables = {"source_files": pd.DataFrame(files), "source_records": frame, "fields": fields, "locations": locations,
              "field_source_crosswalk": crosswalk, "labels": labels, "label_measurements": measurements,
              "splits": pd.DataFrame(), "split_specs": pd.DataFrame()}
    import pyarrow.parquet as pq
    for name, table in tables.items():
        temporary = out / f"{name}.parquet.part"
        pq.write_table(typed(name, table), temporary)
        temporary.replace(out / f"{name}.parquet")
    summary = {name: len(table) for name, table in tables.items()}
    summary["curated_linked_to_one_full_row"] = len(one)
    summary["curated_unlinked_because_two_matched_one_workbook_row"] = len(unlinked_twins)
    summary["curated_copies_of_site_only_rows_not_merged"] = site_only_copies(frame, links, per_acre)
    summary["curated_ambiguous"] = len(many)
    summary["usable_by_country"] = usable.country_iso3.value_counts().sort_index().to_dict()
    summary["field_seasons_by_country"] = fields.country_iso3.value_counts().sort_index().to_dict()
    summary["full_rows_with_only_a_site_point"] = int(
        frame[(frame.dataset == "one_acre_fund_full") & frame.latitude.isna()].payload_json
        .map(lambda text: "site_latitude" in json.loads(text)).sum())
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
