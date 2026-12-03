# Receipt of piece 1: the data and the lock

**Result: PASS (5 checks).**

- PASS: each count per data set equals the count of the paper (11 data sets)
- PASS: the totals equal those of the paper
- PASS: no locked row holds a label value in the open copy
- PASS: the open copy has no raw schema (a second copy of the labels)
- PASS: the funnel counts add up to all label rows

## What this piece does

- It makes an open copy of the data file. In the copy the yield of each locked row is blank.
- The code of this build reads the open copy only. So none of its models, scores or means can see a locked yield.
- It counts the rows of each data set and compares them with the counts of the paper.

## Old number, new number

`old` = the paper's table of 22 Nov. `new` = counted now from the open copy.

| data_set | role | kept_old | kept | locked_old | locked | open_old | open | open_strict_old | open_strict | equal |
|---|---|---|---|---|---|---|---|---|---|---|
| burundi_oaf | train only | 1,052 | 1,052 | 220 | 220 | 832 | 832 | 105 | 105 | yes |
| kenya_oaf | scored | 23,159 | 23,159 | 7,831 | 7,831 | 15,328 | 15,328 | 5,126 | 5,126 | yes |
| malawi_2022 | scored | 529 | 529 | 113 | 113 | 416 | 416 | 416 | 416 | yes |
| malawi_2023 | scored | 267 | 267 | 62 | 62 | 205 | 205 | 205 | 205 | yes |
| malawi_oaf_2020 | scored | 1,738 | 1,738 | 348 | 348 | 1,390 | 1,390 | 0 | 0 | yes |
| rwanda_oaf | scored | 1,250 | 1,250 | 250 | 250 | 1,000 | 1,000 | 676 | 676 | yes |
| tanzania_oaf | scored | 1,975 | 1,975 | 395 | 395 | 1,580 | 1,580 | 1,405 | 1,405 | yes |
| uganda_oaf | train only | 246 | 246 | 50 | 50 | 196 | 196 | 91 | 91 | yes |
| zambia_oaf | scored | 1,297 | 1,297 | 260 | 260 | 1,037 | 1,037 | 1,027 | 1,027 | yes |
| zimbabwe_2024 | scored | 2,458 | 2,458 | 514 | 514 | 1,944 | 1,944 | 1,944 | 1,944 | yes |
| zimbabwe_lacuna | scored | 2,261 | 2,261 | 541 | 541 | 1,720 | 1,720 | 1,543 | 1,543 | yes |

| Total | old | new |
|---|---|---|
| label_rows | 95,114 | 95,114 |
| kept | 36,232 | 36,232 |
| locked | 10,584 | 10,584 |
| open | 25,648 | 25,648 |
| open_scored | 24,620 | 24,620 |
| locked rows that hold a label value | 0 | 0 |

Why no number moved: this piece changes how the data is read, not which rows are in it.

## More counts (new)

village = the frozen village of the fold table (one year in the six older data sets, all years in the five newer ones). cell = village-season: one village, one year, one season.

| data_set | villages | cells | regions | years |
|---|---|---|---|---|
| burundi_oaf | 25 | 25 | 7 | 1 |
| kenya_oaf | 2,370 | 2,370 | 52 | 5 |
| malawi_2022 | 97 | 97 | 41 | 1 |
| malawi_2023 | 53 | 53 | 21 | 1 |
| malawi_oaf_2020 | 63 | 63 | 4 | 1 |
| rwanda_oaf | 215 | 312 | 28 | 3 |
| tanzania_oaf | 174 | 195 | 10 | 3 |
| uganda_oaf | 22 | 22 | 3 | 1 |
| zambia_oaf | 137 | 188 | 4 | 3 |
| zimbabwe_2024 | 996 | 996 | 20 | 1 |
| zimbabwe_lacuna | 352 | 352 | 23 | 2 |

## The funnel: all label rows by the reason they were left out

Counted on all rows of the source file when the copy was made. The four reasons that come from the yield are one line (`label_rule`): apart, a count minus the open rows would tell the reason of single locked rows. The paper's funnel by exact reason stays in the archive.

| reason | label_rows |
|---|---|
| location_not_usable | 49,116 |
| kept | 36,232 |
| not_maize | 7,040 |
| label_rule | 2,721 |
| irrigated | 5 |

## The cleaning table

Cleaning table `data/clean/team_full_year_pictures.parquet` (the table of this run): 25,648 of 25,648 open rows may train. The test rows do not change with a cleaning.

## Three things to know

1. The lock of a kept row comes from the frozen table `folds`. The wider table `folds_all` locks 69 kept rows more (they lie within 2 km of a fold-0 row that is not kept). These 69 stay open, as in all earlier results. With `folds_all` the open rows would be 25,579. A cleaning that adds rows to the kept ones must use `folds_all`.
2. Four exclusion reasons come from the yield (zimbabwe_2024_zero, no_yield, yield_formula_mismatch, yield_above_15_t_ha). On a locked row they would say what the yield is, so the copy writes `label_rule` there (564 rows; none of them is a kept row). An independent review found this.
3. The team's curation code (`notebook/curate_dataset.ipynb` with `scripts/curation_optics.py`) opens the source file and writes a table with the yield of each row, the locked rows too. It is not part of this build. The build takes only the band columns of that table (`scripts/make_cleaning_table.py`), never its yield.

## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 1 | "RISK (the lock): `exclusion_reason` and `keep` are not blanked, and some of their values come from the yield." | Fixed. On a locked row a reason that comes from the yield is now the neutral word `label_rule`. A test on the real data holds it. |
| 1 | "NOTE: the guide tables in the open copy are copied from the source without a change." | Fixed. The copy has its own `readme` and `about`. |
| 1 | "NOTE: the loader guard checks only a table name." | Fixed. The loader counts the locked rows that hold a label, on each open, and refuses the file if there is one. |
| 1 | "NOTE: `scripts/spatial_folds.py:36` opens `team_data_full_v1.duckdb` directly." | Not changed, on purpose. It is an older script of the team, it reads no yield, and it is not part of the build. The protocol page says so. |
| 2 | "NOTE: `funnel_counts` can name single rows." | Fixed. The four reasons that come from the yield are one line in `funnel_counts`. |
| 2 | "NOTE: two `about` rows are stale." | Fixed. |
| 3 | "The copy also holds `prev_season_yield` for 1,177 open Kenya 2016 fields. [...] a future data set could leak through it." | Written into the protocol page (section 1). No model reads it; no row of that earlier season is in the data. |

Second author: 497 tests of pieces 0 to 3 pass (the lock, the loader, the folds, the scores).

The reviewer's own check of the lock (round 1): "0 rows have a yield, a raw yield, a zero flag or a label status while they are locked under either table."

## Made from

This piece fits no picture model, so the pictures of the run (the cleaning table team_full_year_pictures.parquet) do not enter its numbers.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece01_data.py` `49c1819c793b`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
