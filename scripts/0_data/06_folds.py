"""06  Audit the one frozen spatial partition and its history using metadata only.

Local and nested validation rotate whole Zida groups across development folds 1–4.
Country transfer withholds all development fields in one target country. The sealed
fields enter only the geometry and historical membership audit. No yields are read.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from cropyield import data, splits

OUT = Path("results/06_folds")


def all_splits(df):
    """Each spatial development fold and each scored target country, as (split, fold, train rows, test rows)."""
    folds = []
    for k in splits.OPEN_FOLDS:
        train, test = splits.village_split(df, k)
        folds.append(("village", k, train, test))
    for country in sorted(df.loc[df.data_set.isin(data.SCORED), "country_iso3"].unique()):
        train, test = splits.country_split(df, country)
        folds.append(("country", country, train, test))
    return folds


# ---------------------------------------------------------------- step 1: the role of each field

def roles(df, folds):
    """Every development field has exactly one role in each spatial or country holdout."""
    tables = []
    for split, fold, train, test in folds:
        if not np.array_equal(np.sort(np.r_[train, test]), np.arange(len(df))):
            raise ValueError(f"{split} {fold} does not partition the development fields")
        role = np.full(len(df), "train", dtype=object)
        role[test] = "test"
        tables.append(pd.DataFrame({"field_season_id": df.field_season_id, "data_set": df.data_set,
                                    "split_type": split, "split_fold": str(fold), "role": role}))
    return pd.concat(tables, ignore_index=True)


# ---------------------------------------------------------------- step 2: km from test to train

def km_to_nearest(points, others):
    """Great-circle km from each point to the nearest of the `others`. No others: infinite."""
    if len(others) == 0:
        return np.full(len(points), np.inf)
    return splits.nearest_km(points, others)


def km_same_group(df, points, train, test, column):
    """For each test row: km to the nearest training row with the same value in `column`."""
    key = df[column].to_numpy()
    km = np.full(len(test), np.inf)
    for name in np.unique(key[test]):
        here_test = test[key[test] == name]
        here_train = train[key[train] == name]
        km[key[test] == name] = km_to_nearest(points[here_test], points[here_train])
    return km


def distances(df, folds):
    """One row per fold and test field: km to the nearest training field of the same country,
    of the same data set and of any data set, and how many training fields its data set has."""
    points = splits.xyz(df)
    tables = []
    for split, fold, train, test in folds:
        train_per_data_set = df.data_set.iloc[train].value_counts()
        tables.append(pd.DataFrame({
            "data_set": df.data_set.to_numpy()[test], "split_type": split, "split_fold": str(fold),
            "km_same_country": km_same_group(df, points, train, test, "country_iso3"),
            "km_same_data_set": km_same_group(df, points, train, test, "data_set"),
            "km_any": km_to_nearest(points[test], points[train]),
            "train_rows_same_data_set": df.data_set.iloc[test].map(train_per_data_set).fillna(0).to_numpy()}))
    return pd.concat(tables, ignore_index=True)


def split_audit(km_table):
    """One line per data set and split: how far are the test fields from the training fields?"""
    lines = []
    for (split, data_set), part in km_table.groupby(["split_type", "data_set"], sort=False):
        # The separation check covers all countries. The local median describes the within-survey
        # fit. A country holdout uses the distance to the nearest available field in any source country.
        km = part.km_any if split == "country" else part.km_same_data_set
        km = km[np.isfinite(km)]
        # train_rows_mean: the training fields of this data set, one number per fold, then the mean over the folds
        lines.append({"data_set": data_set, "split": split, "test_rows": len(part),
                      "test_folds_with_rows": part.split_fold.nunique(),
                      "train_rows_mean": part.groupby("split_fold").train_rows_same_data_set.first().mean(),
                      "min_km_to_train": part.km_any.min(),
                      "share_within_2km": (part.km_any <= splits.GAP_KM).mean(),
                      "median_km_to_train": np.median(km) if len(km) else np.nan})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- step 3: the inner folds

def share_within_2km(points, inner):
    """Share of inner validation fields within 2 km of any fitting field, including across borders."""
    close, total = 0, 0
    for inner_train, inner_test in inner:
        close += (km_to_nearest(points[inner_test], points[inner_train]) <= splits.GAP_KM).sum()
        total += len(inner_test)
    return close / total


def inner_audit(df, folds):
    """One line per split, fold and data set (country split: all training rows together).
    The new_ column prefix is retained for readers of the audit table."""
    points, data_set = splits.xyz(df), df.data_set.to_numpy()
    lines = []
    for split, fold, train, test in folds:
        if split == "country":
            groups = {"all countries but one": train}
        else:
            groups = {name: train[data_set[train] == name] for name in data.SCORED}
        for group, rows in groups.items():
            if len(rows) == 0:
                continue                                   # this data set has no field in the other folds
            inner = splits.inner_folds(df, rows)
            lines.append({"split": split, "split_fold": str(fold), "data_set": group, "train_rows": len(rows),
                          "new_inner_folds": len(inner),
                          "new_share_within_2km": share_within_2km(points, inner),
                          "new_inner_fit_share": np.mean([len(fit) for fit, _ in inner]) / len(rows),
                          "largest_inner_fold_share": max(len(held) for _, held in inner) / len(rows)})
    return pd.DataFrame(lines)


# ---------------------------------------------------------------- step 4: places

def places(kept):
    """Size of intact all-year spatial groups in each survey's development fields."""
    place = kept.spatial_cluster
    lines = []
    for data_set, part in kept.assign(place=place)[kept.open].groupby("data_set", sort=False):
        size = part.groupby("place").size()
        lines.append({"data_set": data_set, "open_rows": len(part), "villages": part.village.nunique(),
                      "places_over_all_years": len(size), "largest_place_share": size.max() / len(part),
                      "top_five_places_share": size.nlargest(5).sum() / len(part)})
    return pd.DataFrame(lines)


def holdout_history(manifest):
    """Trace exposure by ID using the archived release's exact development prediction membership.

    The saved local and country prediction files have identical field IDs. Their ID-only
    checksum below binds this audit to the released 24,620 scored development fields.
    No predictions, measurements or outcomes are needed to reproduce these flags.
    """
    previous = data._read("""
        select f.field_season_id, f.locked as historical_lock, f.old_row, f.old_fold,
               l.legacy_cohort, f.data_set
        from folds f join labels l using (field_season_id)
        order by f.field_season_id
    """)
    history = manifest[["field_season_id", "fold", "spatial_cluster"]].merge(
        previous, on="field_season_id", validate="one_to_one")
    if len(history) != len(manifest):
        raise ValueError("Missing historical membership for a retained field")
    history["prior_development"] = ~history.historical_lock
    history["prior_scored"] = history.prior_development & history.data_set.isin(data.SCORED)
    recorded_ids = "\n".join(sorted(history.loc[history.prior_scored, "field_season_id"]))
    if hashlib.sha256(recorded_ids.encode()).hexdigest() != "04e44934b33dd318222a37282741e1704e54c9df54fa8629595387bf15795a18":
        raise ValueError("Historical field IDs disagree with the archived transfer predictions")
    history = history.loc[history.fold == 0].copy()
    history["sealed"] = True
    history["prior_training_only"] = history.prior_development & ~history.prior_scored
    history["historically_locked"] = history.historical_lock
    history["legacy_linked"] = history.historical_lock & (history.old_row | history.legacy_cohort.notna())
    history["no_identified_prior_use"] = history.historical_lock & ~history.legacy_linked
    # A recorded prediction key is stronger evidence than membership in a legacy cohort.
    witnesses = pd.read_csv(data.ROOT / "protocol/earlier_prediction_witnesses.csv")
    sources = pd.read_csv(data.ROOT / "protocol/historical_prediction_sources.csv")
    backed = witnesses.merge(sources[["historical_file", "match_key", "source_id_sha256"]],
                             validate="many_to_one", how="inner")
    if (len(backed) != len(witnesses) or not witnesses.field_season_id.is_unique or
            not witnesses.field_season_id.isin(history.loc[history.legacy_linked, "field_season_id"]).all()):
        raise ValueError("Invalid or unsupported historical prediction evidence")
    history["earlier_prediction_confirmed"] = history.field_season_id.isin(witnesses.field_season_id)
    history["legacy_cohort_evidence_only"] = history.legacy_linked & ~history.earlier_prediction_confirmed
    categories = ["prior_scored", "prior_training_only", "legacy_linked", "no_identified_prior_use"]
    if not history[categories].sum(axis=1).eq(1).all():
        raise ValueError("Historical membership categories do not partition fold 0")
    count_cols = ["sealed", "prior_development", "prior_scored", "prior_training_only",
                  "historically_locked", "legacy_linked", "earlier_prediction_confirmed",
                  "legacy_cohort_evidence_only", "no_identified_prior_use"]
    counts = history.groupby("data_set")[count_cols].sum().astype(int).reset_index()
    return history.sort_values("field_season_id"), counts


if __name__ == "__main__":
    from cropyield import spatial_cluster_folds
    manifest = spatial_cluster_folds.load_manifest()
    if manifest.groupby("spatial_cluster").country_iso3.nunique().gt(1).any():
        raise ValueError("Country transfer would split an all-year spatial component")
    kept = manifest.assign(open=manifest.fold.between(1, 4))
    df = kept.loc[kept.open].reset_index(drop=True)
    history, counts = holdout_history(manifest)
    folds = all_splits(df)

    OUT.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUT / "holdout_history.csv", index=False)
    history.to_csv(OUT / "holdout_field_history.csv.gz", index=False, lineterminator="\n",
                   compression={"method": "gzip", "mtime": 0})
    roles(df, folds).to_parquet(OUT / "folds.parquet", index=False)
    audit = split_audit(distances(df, folds))
    audit.to_csv(OUT / "split_audit.csv", index=False)
    inner = inner_audit(df, folds)
    inner.to_csv(OUT / "inner_audit.csv", index=False)
    chain_table = places(kept)
    chain_table.to_csv(OUT / "places.csv", index=False)

    print("median km from a test field to the nearest training field:")
    print(audit.pivot(index="data_set", columns="split", values="median_km_to_train").round(2))
    print("largest share of inner test fields with an inner training field within 2 km:",
          inner.new_share_within_2km.max())
    print(chain_table.round(3).to_string(index=False))
