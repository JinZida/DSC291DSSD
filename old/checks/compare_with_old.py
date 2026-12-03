"""Proof: do the new results give the same numbers as the old build?

For each table that both have (same file name), it matches the lines by their keys (the text
columns, and a few number columns that name a line, like the fold) and prints the largest
difference of each number column. A difference of about 1e-12 or less is the same number
(the computer added in another order).

Run from the repository folder:   python checks/compare_with_old.py [04 05 ...]
Writes results/COMPARISON.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OLD = Path("results/old_build/chunks__team_full_year_pictures")
if not OLD.exists():                                   # before the old build was moved
    OLD = Path("results/chunks__team_full_year_pictures")
PIECES = {"01": "01_data", "02": "02_folds", "03": "03_old_scores", "04": "04_ladder", "05": "05_steps",
          "05b": "05b_distance", "05c": "05c_new_year", "06": "06_targets", "07": "07_foundation_models",
          "07b": "07b_extra_inputs", "08": "08_why", "09": "09_use", "11": "11_finetune"}
NUMBER_KEYS = {"fold", "k", "visit", "split_fold", "km", "gap_km", "year", "test_year", "season_year", "draw"}


def read(path):
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def compare(new, old):
    """(one line per number column with its largest difference, number of lines, lines only old, only new)."""
    old = old[[column for column in old.columns if column in new.columns]]      # columns the new code dropped
    keys = [c for c in old.columns if not pd.api.types.is_numeric_dtype(old[c]) or c in NUMBER_KEYS]
    numbers = [c for c in old.columns if c not in keys and pd.api.types.is_numeric_dtype(new[c])]
    if keys and not old.duplicated(keys).any() and not new.duplicated(keys).any():
        both = old.merge(new, on=keys, how="outer", suffixes=("_old", ""), indicator=True)
        only_old, only_new = int((both._merge == "left_only").sum()), int((both._merge == "right_only").sum())
    elif len(old) == len(new):                         # no unique key: compare line by line, in file order
        both = pd.concat([old[numbers].add_suffix("_old"), new[numbers].reset_index(drop=True)], axis=1)
        only_old = only_new = 0
    else:
        return None, len(new), len(old), len(new)
    lines = []
    for column in numbers:
        a, b = both[f"{column}_old"].to_numpy(dtype=float), both[column].to_numpy(dtype=float)
        differ = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))
        differ = np.where(np.isinf(a) & (a == b), 0.0, differ)
        lines.append({"column": column, "largest difference": float(np.nanmax(differ)) if len(differ) else 0.0,
                      "one side empty": int((np.isnan(a) != np.isnan(b)).sum())})
    return pd.DataFrame(lines), len(both), only_old, only_new


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(PIECES)
    report = ["# The new code against the old build", "",
              f"Old results: `{OLD}`. A difference near 1e-12 or smaller is the same number.", "",
              "| new file | lines | only old | only new | largest difference | one side empty |", "|---|---|---|---|---|---|"]
    details = []
    for piece in wanted:
        folder = Path("results") / PIECES[piece]
        for new_path in sorted(folder.glob("*.csv")) + sorted(folder.glob("predictions.parquet")):
            old_path = OLD / f"piece_{piece}" / new_path.name
            name = f"{PIECES[piece]}/{new_path.name}"
            if not old_path.exists():
                report.append(f"| {name} | - | no old file | | | |")
                continue
            table, n, only_old, only_new = compare(read(new_path), read(old_path))
            if table is None:
                report.append(f"| {name} | {n} | {only_old} | {only_new} | not comparable (no key, other length) | |")
                continue
            worst = table["largest difference"].max() if len(table) else 0.0
            empty = int(table["one side empty"].sum()) if len(table) else 0
            report.append(f"| {name} | {n:,} | {only_old} | {only_new} | {worst:.1e} | {empty} |")
            details += [f"## {name}", "", "```", table.to_string(index=False, float_format="%.1e"), "```", ""]
            print(f"{name:50s} lines {n:>8,}  only old {only_old:>5}  only new {only_new:>5}  "
                  f"largest difference {worst:.1e}  one side empty {empty}")
    Path("results/COMPARISON.md").write_text("\n".join(report + [""] + details), encoding="utf-8")
