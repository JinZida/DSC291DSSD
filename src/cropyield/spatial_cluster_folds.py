"""Build the five all-year spatial folds from retained field metadata.

From the repository root run: PYTHONPATH=src python -m cropyield.spatial_cluster_folds
The input defaults to data/team_data_open_v1.duckdb (override with CROPYIELD_DATA).
Join the output to prepared data by field_season_id. When holding out a fold, the
other available fold labels already satisfy the 2 km separation requirement.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from cropyield import data, splits


MANIFEST = Path("data/evaluation/all_year_spatial_clusters/folds.parquet")
N_FOLDS = 5
SEED = 20261206


def source_fields():
    return data.query("""
        select l.field_season_id, l.data_set, l.country_iso3, l.season_year,
               f.village, l.latitude, l.longitude
        from labels l left join folds f using (field_season_id)
        where l.keep order by l.field_season_id
    """)


def assign(fields):
    """Form survey components, align components touching across surveys, then balance field counts."""
    fields = fields.sort_values("field_season_id").reset_index(drop=True).copy()
    if fields.empty or not fields.field_season_id.is_unique or fields.isna().any().any():
        raise ValueError("Each retained field-season needs one complete metadata row")
    if not (fields.latitude.between(-90, 90).all() and fields.longitude.between(-180, 180).all()):
        raise ValueError("Invalid recorded coordinates")
    points = splits.xyz(fields)
    fields["survey_cluster"] = ""
    for survey, idx in fields.groupby("data_set").indices.items():
        components = splits.spatial_components(points[idx])
        fields.loc[idx, "survey_cluster"] = [f"{survey}:{i}" for i in components]

    # Adding all cross-survey links to the survey graphs gives exactly the pooled graph.
    fields["spatial_cluster"] = splits.spatial_components(points)
    if fields.groupby("survey_cluster").spatial_cluster.nunique().gt(1).any():
        raise ValueError("A survey cluster spans pooled components")

    counts = pd.crosstab(fields.spatial_cluster, fields.data_set)
    shares = counts.div(counts.sum(axis=0), axis="columns")
    # Give priority to components carrying the largest fraction of a survey.
    order = shares.max(axis=1).sort_values(ascending=False, kind="stable").index
    loads = np.zeros((N_FOLDS, len(counts.columns)))
    rng = np.random.default_rng(SEED)
    assignment = {}
    for cluster in order:
        weight = shares.loc[cluster].to_numpy()
        ties = rng.permutation(N_FOLDS)
        # Placing weight here gives the smallest increase in squared survey-share imbalance.
        chosen = ties[np.argmin(loads[ties] @ weight)]
        loads[chosen] += weight
        assignment[cluster] = chosen
    fields["fold"] = fields.spatial_cluster.map(assignment).astype(int)
    return fields


def nearest_outside(rows):
    """One exact great-circle nearest distance per row to any field with a different fold."""
    fold = rows.fold.to_numpy()
    points = splits.xyz(rows)
    result = np.empty(len(rows))
    for k in range(N_FOLDS):
        held = fold == k
        if not held.any() or held.all():
            raise ValueError(f"Fold {k} needs both test fields and training fields")
        result[held] = splits.nearest_km(points[held], points[~held])
    if not np.isfinite(result).all() or result.min() < splits.GAP_KM:
        raise ValueError("Cross-fold distance below 2 km or missing")
    return result


def verify(fields):
    """Check every field against the full complement of its fold, and each survey separately."""
    if not fields.fold.isin(range(N_FOLDS)).all() or not fields.field_season_id.is_unique:
        raise ValueError("Invalid fold or duplicate field-season")
    for key in (["data_set", "village"], ["survey_cluster"], ["spatial_cluster"]):
        if fields.groupby(key).fold.nunique().ne(1).any():
            raise ValueError(f"Group split between folds: {key}")
    fields = fields.copy()
    fields["nearest_any_survey_km"] = nearest_outside(fields)
    for _, group in fields.groupby("data_set"):
        fields.loc[group.index, "nearest_same_survey_km"] = nearest_outside(group)
    return fields


def main():
    fields = verify(assign(source_fields()))
    if MANIFEST.exists():
        pd.testing.assert_frame_equal(fields, pd.read_parquet(MANIFEST))
    else:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=MANIFEST.parent) as directory:
            output = Path(directory) / MANIFEST.name
            fields.to_parquet(output, index=False)
            output.replace(MANIFEST)
    print(f"{MANIFEST}: {len(fields):,} field-seasons, {fields.spatial_cluster.nunique():,} clusters, "
          f"closest cross-fold pair {fields.nearest_any_survey_km.min():.8f} km")


if __name__ == "__main__":
    main()
