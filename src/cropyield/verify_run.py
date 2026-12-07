"""Check the complete run against the frozen field IDs before issuing a release receipt."""
import hashlib
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from cropyield import data, finetune_results


# Outer files must record the field's own spatial fold. Inner files record the
# outer test fold excluded while fitting their stack. The wrong-year check has
# a smaller, satellite-coverage-defined population.
FILES = {
    "11_first_ladder/predictions.parquet": "outer",
    "12_foundation_models/predictions.parquet": "outer",
    "13_finetune/predictions.parquet": "outer",
    "13_finetune/shuffled_predictions.parquet": "outer",
    "13_finetune/inner_predictions.parquet": "inner",
    "14_ladder/predictions.parquet": "outer",
    "14_ladder/inner.parquet": "inner",
    "21_why/predictions.parquet": "matched outer",
    "31_targets/predictions.parquet": "transfer",
    "33_why_centring/predictions.parquet": "transfer",
    "34_tuning_checks/predictions.parquet": "transfer",
    "34_tuning_checks/country_weight_predictions.parquet": "transfer",
}

TRANSFER_RUNS = {(31, setting, run) for setting in ("country", "village") for run in ("new", "shuffled")}
TRANSFER_RUNS.update({(33, "country", "new"), (33, "village", "new"),
                      (34, "country", "new"), (34, "country", "country_weights")})


def check_prediction_keys(path, role, scored):
    """Project only identifiers and fold assignments. No response or prediction is read."""
    columns = ["field_season_id"] if role == "transfer" else ["field_season_id", "data_set", "fold"]
    if role != "transfer":
        schema = pq.read_schema(path).names
        columns += [name for name in ("run", "arm", "model") if name in schema]
    keys = pq.read_table(path, columns=columns, use_pandas_metadata=False)
    ids = set(keys["field_season_id"].unique().to_pylist())
    expected = set(scored.index)
    if not ids or ids != expected:
        raise ValueError(f"Wrong prediction cohort in {path}")
    if role != "transfer":
        records = keys.to_pandas()
        if records.duplicated().any():
            raise ValueError(f"Duplicate prediction identifiers in {path}")
        table = records[["field_season_id", "data_set", "fold"]].drop_duplicates()
        truth = scored.loc[table.field_season_id]
        if not (table.data_set.to_numpy() == truth.data_set.to_numpy()).all() or not table.fold.isin([1, 2, 3, 4]).all():
            raise ValueError(f"Wrong survey or fold in {path}")
        own_fold = table.fold.to_numpy() == truth.fold.to_numpy()
        if role == "inner":
            if own_fold.any() or not table.groupby("field_season_id").fold.nunique().eq(3).all():
                raise ValueError(f"Inner predictions must cover precisely the three eligible outer fits in {path}")
        elif not own_fold.all():
            raise ValueError(f"Outer predictions disagree with frozen test IDs in {path}")
        # Check each model and control separately. The union of two incomplete
        # comparisons could otherwise cover every development field.
        observed = records.groupby(["data_set", *columns[3:]], dropna=False).size().reset_index(name="count")
        fits_per_field = 3 if role == "inner" else 1
        populations = observed.data_set.map(scored.data_set.value_counts()) * fits_per_field
        if not observed["count"].eq(populations).all():
            raise ValueError(f"Incomplete model or control across the survey folds in {path}")
    return {"field_seasons": len(ids), "prediction_rows": keys.num_rows}


def wrong_year_fields(scored):
    """Reconstruct the matched-season inclusion rule from image availability, without yields."""
    images = data.feature_rows("monthly_clearest", scored.index,
                               ["field_season_id", "season_month", "which_year", "status"])
    clear = images.loc[images.status.eq("clear") & images.which_year.isin(["this_season", "previous_year"])]
    paired_month = clear.groupby(["field_season_id", "season_month"]).which_year.nunique().eq(2)
    paired_ids = paired_month[paired_month].index.get_level_values("field_season_id").unique()
    early = scored.data_set.isin(["kenya_oaf", "rwanda_oaf"]) & scored.season_year.eq(2016)
    return scored.loc[scored.index.isin(paired_ids) & ~early]


def check_transfer_coverage(coverage, expected_fields):
    cases = set(zip(coverage.stage, coverage.setting, coverage.run))
    error_counts = coverage[["sealed_fields", "duplicate_rows", "missing_rows", "unexpected_rows"]]
    if (len(coverage) != len(TRANSFER_RUNS) or cases != TRANSFER_RUNS or error_counts.ne(0).any().any()
            or not coverage.expected_fields.eq(expected_fields).all()
            or not coverage.observed_fields.eq(expected_fields).all()):
        raise ValueError("Incomplete transfer coverage or a sealed field in the published comparisons")


def check(results=Path("results")):
    meta = data.field_metadata()
    scored = meta[meta.fold.ne(0) & meta.data_set.isin(data.SCORED)].set_index("field_season_id")
    matched = wrong_year_fields(scored)
    files = {name: check_prediction_keys(results / name, role, matched if role == "matched outer" else scored)
             for name, role in FILES.items()}
    for name, checked in files.items():
        with (results / name).open("rb") as stream:
            checked["sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    run = results / "13_finetune"
    source = finetune_results.source_of(run)
    if source != finetune_results.current_source(run):
        raise ValueError("Presto's current predictions disagree with the completed training receipt")
    finetune_results.require_same_run(run, *(results / d for d in ["14_ladder", "15_finetune_facts", "22_where"]))
    coverage = pd.read_csv(results / "35_cluster_check/coverage.csv")
    check_transfer_coverage(coverage, len(scored))
    return {"database_sha256": data.verify_database(), "fold_protocol": data.FOLD_PROTOCOL,
            "fold_sha256": data.FOLD_SHA256, "retained": len(meta),
            "sealed": int(meta.fold.eq(0).sum()), "development": int(meta.fold.ne(0).sum()),
            "scored_development": len(scored), "presto_run_sha256": source["sha256"], "files": files}


def main():
    receipt = check()
    path = Path("results/unified_run.json")
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)
    print(f"Checked {len(receipt['files'])} prediction files and {receipt['scored_development']:,} scored field IDs.")


if __name__ == "__main__":
    main()
