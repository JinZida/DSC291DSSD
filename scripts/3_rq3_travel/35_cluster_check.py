"""35  Verify the single release partition and the coverage of saved RQ3/RQ4 inputs.

Use the retained field identifiers, group labels and coordinates to describe each numeric
fold. Fold 0 contributes geometry and counts only. Then check each expected field, model,
run and test setting in the prediction files from 31, 33 and 34. These checks read only
the field and model identifiers. Pieces 32 and 41 score the same outputs from 31.

Writes results/35_cluster_check/fold_counts.csv and coverage.csv. Run after 31, 33 and 34.
"""
import importlib.util
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow.parquet as pq

from cropyield import data, scores, splits, spatial_cluster_folds

spec = importlib.util.spec_from_file_location("checks", "scripts/3_rq3_travel/34_tuning_checks.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)
rq3 = checks.rq3
why = checks.load("why", "scripts/3_rq3_travel/33_why_centring.py")
OUT = Path("results/35_cluster_check")


def fold_counts(manifest):
    """Count every retained record, including survey-fold combinations with zero fields."""
    if (not manifest.field_season_id.is_unique or not manifest.fold.isin([0, *splits.OPEN_FOLDS]).all()
            or manifest.groupby(["data_set", "village"]).fold.nunique().ne(1).any()
            or manifest.groupby("spatial_cluster").fold.nunique().ne(1).any()
            or manifest.nearest_any_survey_km.isna().any() or manifest.nearest_any_survey_km.min() < splits.GAP_KM):
        raise ValueError("Invalid geography, duplicate field ID, or split village/component in the frozen manifest")
    development = manifest.fold.isin(splits.OPEN_FOLDS)
    cell_n = manifest.groupby(["data_set", "village", "season_year", "season"]).field_season_id.transform("size")
    table = manifest.assign(development=development, sealed=~development,
                            rank_fields=development & cell_n.ge(scores.MIN_CELL),
                            visit_fields=development & cell_n.ge(checks.visits.LIST_SIZE))
    index = pd.MultiIndex.from_product([sorted(manifest.data_set.unique()), [0, *splits.OPEN_FOLDS]],
                                       names=["data_set", "fold"])
    counts = (table.groupby(["data_set", "fold"])
              .agg(retained=("field_season_id", "size"), clusters=("spatial_cluster", "nunique"),
                   minimum_separation_km=("nearest_any_survey_km", "min"), development=("development", "sum"),
                   sealed=("sealed", "sum"), rank_fields=("rank_fields", "sum"), visit_fields=("visit_fields", "sum"))
              .reindex(index))
    for key in counts.columns.drop("minimum_separation_km"):
        counts[key] = counts[key].fillna(0).astype(int)
    return counts.reset_index()


def prediction_coverage(path, stage, manifest, arms, *, country_weights=False):
    """Compare expected field/model pairs with their saved keys. No outcome or prediction is queried."""
    expected = int((manifest.fold.isin(splits.OPEN_FOLDS) & manifest.data_set.isin(data.SCORED)).sum())
    if stage == 34:
        # One wide row per destination field: each of the two arms must exist for each procedure/penalty.
        procedures = ("spatial", "country_weights") if country_weights else dict(checks.specifications())
        needed = {f"{key}_{arm}" for key in procedures for arm in checks.ARMS}
        saved = set(pq.ParquetFile(path).schema_arrow.names) - {"field_season_id", "data_set", "cell", "village", "y"}
        if saved != needed:
            raise ValueError("Piece 34 must contain both arms for every declared procedure and rate")
        run_name = "country_weights" if country_weights else "new"
        source = f"select field_season_id, data_set, 'country' as setting, '{run_name}' as run, 'grid' as arm from read_parquet(?)"
        fold_check = "true"    # country is implied by the survey; 34 pairs its fields with 31 before scoring
        arms, settings, runs = ["grid"], ["country"], [run_name]
    else:
        arm = "arm" if stage == 31 else "input || '/' || arm"
        run = "run" if stage == 31 else "'new'"
        source = (f"select field_season_id, data_set, setting, {run} as run, fold, {arm} as arm "
                  "from read_parquet(?)")
        fold_check = "p.fold = case when p.setting = 'country' then m.country_iso3 else cast(m.fold as varchar) end"
        settings, runs = ["country", "village"], (["new", "shuffled"] if stage == 31 else ["new"])
    meta = manifest[["field_season_id", "data_set", "country_iso3", "fold"]].copy()
    meta["scored"] = meta.fold.isin(splits.OPEN_FOLDS) & meta.data_set.isin(data.SCORED)
    with duckdb.connect() as db:
        db.register("meta", meta)
        db.register("arms", pd.DataFrame({"arm": arms}))
        # Count distinct pairs as well as raw rows: duplicating one arm cannot substitute for another.
        result = db.execute(f"""
            with checked as (
                select p.*, m.fold = 0 as sealed,
                       coalesce(m.scored and p.data_set = m.data_set and {fold_check} and a.arm is not null, false) as valid
                from ({source}) p left join meta m using (field_season_id) left join arms a using (arm)
            )
            select setting, run, count(*) as records,
                count(distinct field_season_id) as observed_fields,
                count(distinct field_season_id) filter (where sealed) as sealed_fields,
                count(*) - count(distinct (field_season_id, arm)) as duplicate_rows,
                count(distinct (field_season_id, arm)) filter (where valid) as matched,
                count(*) filter (where not valid) as unexpected_rows
            from checked group by setting, run
        """, [str(path)]).df()
    groups = pd.MultiIndex.from_product([settings, runs], names=["setting", "run"])
    result = result.set_index(["setting", "run"])
    if len(result.index.difference(groups)):
        raise ValueError(f"Unexpected test setting or run in piece {stage}")
    result = result.reindex(groups, fill_value=0).reset_index()
    result["stage"], result["expected_fields"] = stage, expected
    result["missing_rows"] = expected * len(arms) - result.matched
    bad = result[["sealed_fields", "duplicate_rows", "missing_rows", "unexpected_rows"]].ne(0).any(axis=1)
    if bad.any():
        raise ValueError(f"Piece {stage} prediction coverage failed:\n{result[bad].to_string(index=False)}")
    return result[["stage", "setting", "run", "expected_fields", "observed_fields", "sealed_fields",
                   "duplicate_rows", "missing_rows", "unexpected_rows", "records"]]


def main():
    manifest = spatial_cluster_folds.load_manifest()
    if "season" not in manifest:
        season = data.field_metadata()[["field_season_id", "season"]]
        manifest = manifest.merge(season, on="field_season_id", validate="one_to_one")
    counts = fold_counts(manifest)
    coverage = pd.concat([
        prediction_coverage(rq3.OUT / "predictions.parquet", 31, manifest, [*rq3.HEADS, *rq3.STACKS, *rq3.CONTROLS]),
        prediction_coverage(why.OUT / "predictions.parquet", 33, manifest,
                            [f"{name}/{arm}" for name in rq3.PICTURES for arm in why.ARMS]),
        prediction_coverage(checks.OUT / "predictions.parquet", 34, manifest, []),
        prediction_coverage(checks.OUT / "country_weight_predictions.parquet", 34, manifest, [], country_weights=True),
    ], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUT / "fold_counts.csv", index=False)
    coverage.to_csv(OUT / "coverage.csv", index=False)
    print(coverage.to_string(index=False))


if __name__ == "__main__":
    main()
