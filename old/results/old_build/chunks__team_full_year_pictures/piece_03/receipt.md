# Receipt of piece 3: the score card and the exact split

**Result: PASS (7 checks).** No model was fitted: the saved predictions of 22 Nov were scored again.

- PASS: each saved prediction is for an open row
- PASS: the saved yields equal the yields of the open copy
- PASS: each stack was scored on all open fields of its data set
- PASS: old point scores come back (27 lines, 6 scores)
- PASS: old intervals come back (same re-draws)
- PASS: the two parts add up to R2 (27 lines)
- PASS: each interval stands on all 2,000 re-draws

## What this piece does

- It holds the scores of the main tables in one place: RMSE, MAE, R2, the rank inside villages, the weakest 20 % found (whole area), and intervals from 2,000 re-draws of villages. The paired test and Holm are built and tested on made-up data; piece 4 is the first to use them on real data. The visit curves and the weakest 20 % inside villages come in piece 9.
- It adds the exact split: R2 = s x R2_between + (1 - s) x R2_inside, on all scored fields.
- It proves itself on old numbers: the same predictions must give the same scores as on 22 Nov.

## Old number, new number

Old = the score files of 22 Nov. New = the same predictions, scored by the new code. The largest difference over the 27 lines (9 data sets x 3 stacks):

| score | largest difference to the old value |
|---|---|
| r2 | 0.000000000000 |
| r2_between | 0.000000000000 |
| r2_within_3plus | 0.000000000001 |
| rank_inside | 0.000000000000 |
| rmse | 0.000000000000 |
| weakest_20 | 0.000000000000 |
| r2_low | 0.000000000000 |
| r2_high | 0.000000000000 |
| r2_between_low | 0.000000000000 |
| r2_between_high | 0.000000000000 |
| rank_inside_low | 0.000000000000 |
| rank_inside_high | 0.000000000000 |

Why nothing moved: the definitions of these scores did not change. The rank interval is compared under the old rule (re-draw the villages of the large cells only). The new rule uses the same re-draws for every score of a data set; it moves a bound of the rank by at most 0.017.

One trap found: the score 'weakest 20 % found' breaks ties by the order of the rows. With the rows in the order of the saved file it moves by up to 0.0026 (Zimbabwe 2024 has many equal yields). The score card now sorts each table by the field id, which is the order of the old run.

## What is new: the exact split

Old: 'between' used all fields and 'inside' used only villages of 3 or more fields, so the two did not add up to R2. New: both use all scored fields. A village-season of one field counts between villages only. `s` = the share of the yield spread that lies between villages.

`part between` = s x R2 between. `part inside` = (1 - s) x R2 inside. The two parts add up to R2 (largest error: 3.3e-16).

### Stack S6: + foundation models

| data set | fields | in cells of 3+ | s | R2 between | R2 inside, old (3+) | R2 inside, new (all) | part between | part inside | R2 |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 15,328 | 0.943 | 0.389 | 0.455 | 0.011 | 0.011 | 0.177 | 0.006 | 0.183 |
| malawi_oaf_2020 | 1,390 | 0.985 | 0.201 | 0.676 | 0.145 | 0.146 | 0.136 | 0.116 | 0.252 |
| malawi_2022 | 416 | 0.945 | 0.631 | 0.764 | 0.177 | 0.173 | 0.482 | 0.064 | 0.546 |
| malawi_2023 | 205 | 0.893 | 0.381 | 0.059 | 0.188 | 0.185 | 0.022 | 0.114 | 0.137 |
| zimbabwe_2024 | 1,944 | 0.619 | 0.680 | 0.406 | 0.085 | 0.084 | 0.276 | 0.027 | 0.303 |
| zimbabwe_lacuna | 1,720 | 0.898 | 0.562 | 0.540 | 0.142 | 0.143 | 0.303 | 0.063 | 0.366 |
| tanzania_oaf | 1,580 | 0.953 | 0.518 | 0.466 | 0.005 | 0.007 | 0.242 | 0.003 | 0.245 |
| zambia_oaf | 1,037 | 0.900 | 0.390 | 0.535 | 0.071 | 0.075 | 0.208 | 0.046 | 0.254 |
| rwanda_oaf | 1,000 | 0.810 | 0.487 | 0.233 | -0.006 | -0.010 | 0.114 | -0.005 | 0.109 |

### Stack S1: place + simple pictures

| data set | fields | in cells of 3+ | s | R2 between | R2 inside, old (3+) | R2 inside, new (all) | part between | part inside | R2 |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 15,328 | 0.943 | 0.389 | 0.453 | 0.004 | 0.004 | 0.176 | 0.003 | 0.179 |
| malawi_oaf_2020 | 1,390 | 0.985 | 0.201 | 0.691 | 0.122 | 0.122 | 0.139 | 0.098 | 0.237 |
| malawi_2022 | 416 | 0.945 | 0.631 | 0.758 | 0.188 | 0.183 | 0.478 | 0.068 | 0.546 |
| malawi_2023 | 205 | 0.893 | 0.381 | 0.195 | 0.158 | 0.154 | 0.074 | 0.095 | 0.170 |
| zimbabwe_2024 | 1,944 | 0.619 | 0.680 | 0.400 | 0.072 | 0.070 | 0.271 | 0.022 | 0.294 |
| zimbabwe_lacuna | 1,720 | 0.898 | 0.562 | 0.516 | 0.149 | 0.150 | 0.290 | 0.066 | 0.355 |
| tanzania_oaf | 1,580 | 0.953 | 0.518 | 0.421 | -0.009 | -0.006 | 0.218 | -0.003 | 0.215 |
| zambia_oaf | 1,037 | 0.900 | 0.390 | 0.476 | 0.052 | 0.055 | 0.185 | 0.034 | 0.219 |
| rwanda_oaf | 1,000 | 0.810 | 0.487 | 0.236 | -0.011 | -0.016 | 0.115 | -0.008 | 0.107 |

### Stack S0: place

| data set | fields | in cells of 3+ | s | R2 between | R2 inside, old (3+) | R2 inside, new (all) | part between | part inside | R2 |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 15,328 | 0.943 | 0.389 | 0.398 | 0.001 | 0.001 | 0.155 | 0.000 | 0.155 |
| malawi_oaf_2020 | 1,390 | 0.985 | 0.201 | 0.521 | -0.004 | -0.003 | 0.105 | -0.003 | 0.102 |
| malawi_2022 | 416 | 0.945 | 0.631 | 0.429 | 0.002 | 0.002 | 0.271 | 0.001 | 0.271 |
| malawi_2023 | 205 | 0.893 | 0.381 | -0.072 | -0.000 | -0.001 | -0.027 | -0.000 | -0.028 |
| zimbabwe_2024 | 1,944 | 0.619 | 0.680 | 0.285 | -0.012 | -0.011 | 0.194 | -0.003 | 0.190 |
| zimbabwe_lacuna | 1,720 | 0.898 | 0.562 | 0.423 | -0.019 | -0.018 | 0.238 | -0.008 | 0.230 |
| tanzania_oaf | 1,580 | 0.953 | 0.518 | 0.391 | 0.000 | -0.000 | 0.202 | -0.000 | 0.202 |
| zambia_oaf | 1,037 | 0.900 | 0.390 | 0.378 | -0.010 | -0.008 | 0.147 | -0.005 | 0.142 |
| rwanda_oaf | 1,000 | 0.810 | 0.487 | 0.173 | 0.002 | 0.002 | 0.084 | 0.001 | 0.085 |

## How to read it

- `R2 between` did not change: it always used all fields.
- `R2 inside` moves a little, because villages of two fields now count.
- The new columns `s`, `part between` and `part inside` show how much of R2 each side gives. For the full stack, the part between villages is at least four times the part inside in 7 of 9 data sets. Not so in malawi_oaf_2020: 0.136 between, 0.116 inside. Not so in malawi_2023: 0.022 between, 0.114 inside.
- These are the predictions of 22 Nov, made with the old inner folds. Pieces 4 and 7 make them again with the repaired inner folds. The numbers here test the score card, not the models.

## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 1 | "RISK: re-draws that give no value are dropped without a word." | Fixed. Each table says how many re-draws gave a value (`draws_used_*`), and a check needs all of them for the scores that are compared. |
| 1 | "Piece 3, "It holds every score of the paper": the weakest 20 % inside villages and the visit curves are not built." | Reworded then. The visit lists are now piece 9. |

Second author: The scores, the exact split, the re-draws and Holm are tested against the second author's own reference.

The reviewer's own check (round 1): "I wrote a brute-force script that builds the re-drawn sample by repeating rows. [...] All scores in `score_draws` agree to 6e-9 at most."

## Made from

This piece fits no picture model, so the pictures of the run (the cleaning table team_full_year_pictures.parquet) do not enter its numbers.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece03_scorecard.py` `b5701e3f7e6a`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
