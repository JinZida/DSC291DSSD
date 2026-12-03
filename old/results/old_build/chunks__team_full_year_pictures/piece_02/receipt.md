# Receipt of piece 2: the folds

**Result: PASS (7 checks).**

- PASS: the frozen lock and gaps come back when they are made again from the positions
- PASS: the fold tables of the open copy equal those of the source file
- PASS: each open row is a test row exactly once in each split
- PASS: village and region splits: no training row within 2 km of a test row
- PASS: new inner folds, all four splits: no inner training row within 2 km of an inner test row
- PASS: new inner folds: none holds more than 45% of its training rows
- PASS: distance to the training fields equals the paper (village folds)

## What this piece does

- It reads the frozen folds, the lock and the 2 km gaps. It does not make them again.
- It writes the role of each open field (test, train, out) in each fold of four splits: village (main), region, random (a diagnostic) and country.
- It repairs the inner folds, which choose a penalty and the stack weights.
- It measures each distance. No rule is taken on trust.

## Old number, new number: the inner folds

Share of inner test rows that have an inner training row within 2 km (lowest and highest of the four test folds). Old = villages of one year, dealt by size with scikit-learn's GroupKFold, no gap: five folds chose the Ridge penalty, three folds made the stack weights. New = the frozen folds with their gaps.

| data_set | old, penalty (5 folds), lowest | highest | old, stack (3 folds), lowest | highest  | new | share of training rows in an inner fit (new) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.761 | 0.815 | 0.726 | 0.778 | 0.000 | 0.571 |
| malawi_oaf_2020 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.667 |
| malawi_2022 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.654 |
| malawi_2023 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.642 |
| zimbabwe_2024 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.650 |
| zimbabwe_lacuna | 0.060 | 0.135 | 0.052 | 0.126 | 0.000 | 0.629 |
| tanzania_oaf | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.667 |
| zambia_oaf | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.667 |
| rwanda_oaf | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.667 |

Why it moved: in the old inner folds the same spot in another year, or the next village, sat on the other side. The penalty and the stack weights were chosen with neighbours in the training rows, but the real test has none within 2 km. That favours models that copy neighbours, such as the place model.

The new rule for the training rows of the other splits (all must be 0):

| split | cases | inner_folds_low | inner_folds_high | share_within_2km |
|---|---|---|---|---|
| country | 8 | 4 | 4 | 0.000 |
| random | 45 | 4 | 4 | 0.000 |
| region | 45 | 4 | 4 | 0.000 |

## Old number, new number: the distance to the training fields

Median km from a test field to the nearest training field of its data set, village folds.

| data_set | old_km | new_km | equal |
|---|---|---|---|
| kenya_oaf | 3.50 | 3.50 | yes |
| malawi_oaf_2020 | 5.80 | 5.80 | yes |
| malawi_2022 | 4.71 | 4.71 | yes |
| malawi_2023 | 4.96 | 4.96 | yes |
| zimbabwe_2024 | 4.42 | 4.42 | yes |
| zimbabwe_lacuna | 6.11 | 6.11 | yes |
| tanzania_oaf | 5.08 | 5.08 | yes |
| zambia_oaf | 4.44 | 4.44 | yes |
| rwanda_oaf | 4.46 | 4.46 | yes |

## The four splits: same fields, other distance

Median km from a test field to the nearest training field (country: of any other country).

| data_set | village | region | random | country |
|---|---|---|---|---|
| kenya_oaf | 3.50 | 6.19 | 0.11 | 146.85 |
| malawi_oaf_2020 | 5.80 | 21.29 | 0.21 | 303.12 |
| malawi_2022 | 4.71 | 12.11 | 0.21 | 315.17 |
| malawi_2023 | 4.96 | 9.43 | 0.29 | 389.66 |
| zimbabwe_2024 | 4.42 | 45.08 | 1.30 | 405.33 |
| zimbabwe_lacuna | 6.11 | 39.16 | 0.44 | 484.16 |
| tanzania_oaf | 5.08 | 21.35 | 0.02 | 273.73 |
| zambia_oaf | 4.44 | 28.67 | 0.41 | 236.89 |
| rwanda_oaf | 4.46 | 9.53 | 0.49 | 106.47 |

Share of test fields with a training field within 2 km. It must be 0 for village and region. The random split has no distance rule: it is the diagnostic that shows what a leak looks like.

| data_set | village | region | random | country |
|---|---|---|---|---|
| kenya_oaf | 0.000 | 0.000 | 0.991 | 0.000 |
| malawi_oaf_2020 | 0.000 | 0.000 | 0.988 | 0.000 |
| malawi_2022 | 0.000 | 0.000 | 0.981 | 0.000 |
| malawi_2023 | 0.000 | 0.000 | 0.966 | 0.000 |
| zimbabwe_2024 | 0.000 | 0.000 | 0.719 | 0.000 |
| zimbabwe_lacuna | 0.000 | 0.000 | 0.931 | 0.000 |
| tanzania_oaf | 0.000 | 0.000 | 0.977 | 0.000 |
| zambia_oaf | 0.000 | 0.000 | 0.950 | 0.000 |
| rwanda_oaf | 0.000 | 0.000 | 0.897 | 0.000 |

A region fold can be empty for a data set with few regions. A run per data set must skip it:

| data_set | region folds with test rows (of 5) |
|---|---|
| malawi_oaf_2020 | 4 |
| uganda_oaf | 2 |
| zambia_oaf | 4 |

## The frozen columns

- rows that differ when the lock and the gaps are made again from the positions: {'lock': 0, 'gap_1': 0, 'gap_2': 0, 'gap_3': 0, 'gap_4': 0}
- rows of the fold tables that differ from the source file: {'folds': 0, 'folds_all': 0}

## A finding: one place cannot be one fold

A place = a chain of fields with gaps up to 2 km, over all years. The plan was to deal whole places into the inner folds. In Kenya the chains of five years grow together:

| data_set | open_rows | villages | places_over_all_years | largest_place_share | top_five_places_share |
|---|---|---|---|---|---|
| malawi_oaf_2020 | 1,390 | 51 | 51 | 0.127 | 0.509 |
| kenya_oaf | 15,328 | 1,801 | 417 | 0.530 | 0.765 |
| rwanda_oaf | 1,000 | 173 | 173 | 0.090 | 0.339 |
| zimbabwe_lacuna | 1,720 | 261 | 242 | 0.036 | 0.159 |
| tanzania_oaf | 1,580 | 142 | 142 | 0.078 | 0.223 |
| malawi_2022 | 416 | 77 | 76 | 0.048 | 0.197 |
| zimbabwe_2024 | 1,944 | 788 | 762 | 0.014 | 0.064 |
| burundi_oaf | 832 | 24 | 24 | 0.249 | 0.635 |
| uganda_oaf | 196 | 16 | 16 | 0.163 | 0.714 |
| zambia_oaf | 1,037 | 110 | 110 | 0.100 | 0.374 |
| malawi_2023 | 205 | 44 | 44 | 0.088 | 0.263 |

`top_five_places_share` = the share of the open fields in the five largest places. A fold or a re-draw unit of that size would hang on one chain.

So the inner folds use the frozen folds and their gaps. They are balanced, and they are already 2 km apart in every year. The cost: an inner fit sees 57 % (Kenya) to 67 % of the training rows.

How balanced: the largest inner fold of any fit holds 37.6% of its training rows on the village split (three inner folds, so one third is even), and 40.7% over all four splits. A check and a test fail above 45%: a deal of whole places would give about one half in Kenya.

## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 1 | "RISK: a piece 2 check can PASS without testing anything." | Fixed. A check that cannot run says `NOT RUN`, the receipt starts with `INCOMPLETE`, the exit code is 3. |
| 1 | "NOTE: some region folds have no test rows." | Kept as it is and said: a fold with no test row or no training row in a data set is left out by each run. The table of this receipt shows the folds that hold rows. |
| 1 | "NOTE: the "old" inner folds in piece 2 are not quite the old ones." | Fixed. The receipt shows both old rules (five folds for the penalty, three for the stack), and the words "dealt at random" are gone. |

Second author: 506 tests after the inner folds changed (the second author rewrote its inner-fold tests for the new contract).

The reviewer's own run of the inner folds (round 1): "The smallest distance from an inner test row to an inner training row is 2.0003 km." A side chat of the owner measured the size of the places over all years (Kenya: one place holds 53 % of the open fields). The build had found the same and uses no place for a fold or a re-draw: see the table of places in this receipt.

## Made from

This piece fits no picture model, so the pictures of the run (the cleaning table team_full_year_pictures.parquet) do not enter its numbers.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece02_folds.py` `9ec913f4a878`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
