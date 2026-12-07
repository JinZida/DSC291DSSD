"""05  The data: how many fields each data set has, and how many of them are locked.

Each retained field-season belongs to one all-year spatial component. Fold 0
is sealed. All reported model fits and scores use development folds 1 to 4.

Steps:
    1. read every kept field, the locked ones too: data set, village, year, fold, lock. No yield.
    2. count per data set: kept, locked, open, open and strict, villages, village-seasons, regions, years;
       the harvest years and the open fields of each season (for the data table, piece 66)
    3. the cleaning funnel: why each label row of the data file was kept or left out

Writes results/05_data/: dataset_counts.csv, cleaning_funnel.csv
Run from the repository folder (C:/Dev/DSC291DSSD), with PYTHONPATH=src (or: python run_all.py 05):
    python scripts/0_data/05_data.py      (a few seconds)
"""
from pathlib import Path

import numpy as np

from cropyield import data, splits

OUT = Path("results/05_data")


def kept_fields():
    """Every kept field-season, the locked ones too: data set, village, year, fold and lock. No yield."""
    df = data.field_metadata()
    strict = data._read("""select field_season_id, strict from labels
                           semi join selected_fields using (field_season_id)""", fields=data.development_folds())
    df = df.merge(strict, on="field_season_id", how="left", validate="one_to_one")
    df["locked"] = df.fold.eq(0)
    # the village-season, with the same rule as data.load_fields (that loader has no locked rows)
    df["cell"] = df.village + "|" + df.season_year.astype(str) + "|" + df.season
    df["open"] = ~df.locked & df.fold.isin(splits.OPEN_FOLDS)
    return df


def counts(kept):
    """One line per data set. strict = the field also passes the stricter label rules of the data file."""
    kept = kept.assign(open_strict=kept.open & kept.strict)
    # groupby sorts the data sets by name, like the old file
    table = kept.groupby("data_set").agg(
        country=("country_iso3", "first"), kept=("field_season_id", "size"), locked=("locked", "sum"),
        open=("open", "sum"), open_strict=("open_strict", "sum"), villages=("village", "nunique"),
        cells=("cell", "nunique"), regions=("region", "nunique"), years=("season_year", "nunique")).reset_index()
    table.insert(2, "role", np.where(table.data_set.isin(data.SCORED), "scored", "train only"))
    # for the data table of the paper (piece 66): the harvest years, and the open fields of each season
    table["harvest_years"] = table.data_set.map(
        kept.groupby("data_set").season_year.agg(lambda years: " ".join(str(y) for y in sorted(set(years)))))
    open_rows = kept[kept.open]
    table["open_by_season"] = table.data_set.map(open_rows.groupby("data_set").season.agg(
        lambda seasons: ", ".join(f"{name or 'main'} {n}" for name, n in seasons.value_counts().sort_index().items())))
    return table


def funnel():
    """All label rows of the data file, by the reason they were left out ('kept' = not left out)."""
    return data._read("""
        select case when keep then 'kept'
                    when exclusion_reason in ('zimbabwe_2024_zero','no_yield','yield_formula_mismatch',
                                               'yield_above_15_t_ha') then 'label_rule'
                    else exclusion_reason end as reason, count(*) as label_rows
        from labels group by all order by label_rows desc, reason
    """)


if __name__ == "__main__":
    kept = kept_fields()
    table = counts(kept)
    reasons = funnel()

    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "dataset_counts.csv", index=False)
    reasons.to_csv(OUT / "cleaning_funnel.csv", index=False)
    print(table.to_string(index=False))
    print(reasons.to_string(index=False))
    print(f"label rows {reasons.label_rows.sum():,}   kept {len(kept):,}   locked {kept.locked.sum():,}   "
          f"open {kept.open.sum():,}   open in the 9 scored data sets "
          f"{(kept.open & kept.data_set.isin(data.SCORED)).sum():,}")
