# Receipt of piece 9: what a list from a model is good for

**Result: PASS (7 checks).**

- PASS: the predictions of pieces 4, 6 and 7 (run new) are there
- PASS: old numbers: each visit line of 22 Nov comes back (value and interval, to 1e-9)
- PASS: old numbers: the local-cut table of 22 Nov comes back (RMSE, interval, difference and p, to 1e-9)
- PASS: the yields beside the saved predictions are those of the open copy
- PASS: each list has one value for each open field of its data set
- PASS: a list with no order finds exactly what chance finds, at each share of visits
- PASS: each compared list has a value in each re-draw

**WARNING: this piece mixes two sets of pictures.** The cleaning table `team_full_year_pictures.parquet` brings other pictures than the data file (compared on the calendar months of the season year: 2,390,567 values differ, 170,610 months are only in the cleaning table, 92 only in the data file; 36,938 more clear season months of the data file lie in another calendar year and have no month in the cleaning table), and the predictions of pieces 6 and 7 that this piece reads (stored vectors of the foundation models, and the picture facts of the controls) come from the pictures of the data file. Its numbers are for a first look only (flag `--old-pictures`).

## What this piece does

- It fits no model. It reads the predictions of pieces 4, 6 and 7 (the repaired rules).
- Visits: if a fifth of the fields can be visited, how many of the weakest fifth does a list from a model find? Chance finds a fifth.
- Local cuts: in a country that the model has never seen, do a few crop cuts per village plus the model beat the cuts alone?
- Ties are split evenly, so the order of the rows gives no skill.

## Old number, new number

The visit lines of 22 Nov (held-out country, a fifth of the fields visited, 360 lines: 9 data sets, 20 lists, two tests) were made again from the predictions that were saved on that day. Largest difference:

| test | lines | value_difference | low_difference | high_difference |
|---|---|---|---|---|
| weakest_20 | 180 | 0.000000000000 | 0.000000000000 | 0.000000000000 |
| weakest_20_inside | 180 | 0.000000000000 | 0.000000000000 | 0.000000000000 |

The old test gave one value to fields with an identical picture. That step is not made here. The numbers come back all the same, so it changed nothing.

The local-cut table of 22 Nov (324 RMSE lines and 144 paired lines) was made again in the same way. Largest difference: 4.4e-16.

## 1 Visits in a country (unseen villages)

A fifth of the fields is visited, the fields with the lowest prediction first. The number is the share of the truly weakest fifth that is found. `chance` = what a random list finds. `S0+` = place that knows the year. `S1+` = with the simple picture models. `S6+` = with the frozen foundation models.

### One list for the whole area

| data set | chance | S0+ | S1+ | S6+ | S1+ minus S0+ | p (Holm), S1+ | S6+ minus S0+ | p (Holm), S6+ |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.200 | 0.442 | 0.445 | 0.439 | +0.003 [-0.005, +0.015] | 1.000 | -0.003 [-0.011, +0.012] | 1.000 |
| malawi_oaf_2020 | 0.200 | 0.371 | 0.369 | 0.427 | -0.002 [-0.032, +0.171] | 1.000 | +0.056 [-0.016, +0.215] | 0.976 |
| malawi_2022 | 0.200 | 0.492 | 0.566 | 0.542 | +0.075 [-0.045, +0.169] | 1.000 | +0.051 [-0.052, +0.169] | 1.000 |
| malawi_2023 | 0.200 | 0.187 | 0.488 | 0.463 | +0.301 [+0.068, +0.462] | 0.099 | +0.276 [+0.047, +0.451] | 0.180 |
| zimbabwe_2024 | 0.200 | 0.474 | 0.510 | 0.483 | +0.036 [-0.017, +0.081] | 1.000 | +0.009 [-0.037, +0.062] | 1.000 |
| zimbabwe_lacuna | 0.200 | 0.483 | 0.549 | 0.520 | +0.067 [-0.023, +0.142] | 1.000 | +0.038 [-0.055, +0.125] | 1.000 |
| tanzania_oaf | 0.200 | 0.408 | 0.462 | 0.453 | +0.054 [-0.023, +0.135] | 1.000 | +0.045 [-0.055, +0.150] | 1.000 |
| zambia_oaf | 0.200 | 0.382 | 0.425 | 0.488 | +0.043 [-0.036, +0.152] | 1.000 | +0.106 [-0.022, +0.207] | 0.976 |
| rwanda_oaf | 0.200 | 0.278 | 0.295 | 0.295 | +0.017 [-0.039, +0.066] | 1.000 | +0.017 [-0.051, +0.080] | 1.000 |

- `S1+` finds more weak fields than `S0+`, after Holm: in 0 of 9 data sets (none); fewer in 0.
- `S6+` finds more weak fields than `S0+`, after Holm: in 0 of 9 data sets (none); fewer in 0.
- `S6+` finds more weak fields than `S1+`, after Holm: in 0 of 9 data sets (none); fewer in 0.

### One list per village-season (five or more fields)

| data set | chance | S0+ | S1+ | S6+ | S1+ minus S0+ | p (Holm), S1+ | S6+ minus S0+ | p (Holm), S6+ |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.201 | 0.206 | 0.228 | 0.240 | +0.022 [+0.005, +0.039] | 0.072 | +0.034 [+0.016, +0.051] | 0.009 |
| malawi_oaf_2020 | 0.200 | 0.203 | 0.318 | 0.336 | +0.116 [+0.056, +0.180] | 0.009 | +0.133 [+0.077, +0.186] | 0.009 |
| malawi_2022 | 0.199 | 0.208 | 0.383 | 0.383 | +0.175 [+0.002, +0.341] | 0.250 | +0.175 [+0.002, +0.341] | 0.200 |
| malawi_2023 | 0.216 | 0.174 | 0.292 | 0.333 | +0.118 [-0.006, +0.266] | 0.250 | +0.159 [+0.009, +0.343] | 0.185 |
| zimbabwe_2024 | 0.197 | 0.186 | 0.233 | 0.233 | +0.047 [-0.006, +0.099] | 0.250 | +0.047 [-0.011, +0.109] | 0.342 |
| zimbabwe_lacuna | 0.200 | 0.192 | 0.327 | 0.343 | +0.135 [+0.081, +0.189] | 0.009 | +0.151 [+0.098, +0.206] | 0.009 |
| tanzania_oaf | 0.202 | 0.199 | 0.256 | 0.276 | +0.056 [+0.014, +0.100] | 0.049 | +0.076 [+0.025, +0.137] | 0.012 |
| zambia_oaf | 0.199 | 0.243 | 0.326 | 0.326 | +0.083 [-0.010, +0.169] | 0.250 | +0.083 [-0.042, +0.198] | 0.388 |
| rwanda_oaf | 0.201 | 0.241 | 0.208 | 0.223 | -0.033 [-0.076, -0.000] | 0.250 | -0.018 [-0.056, +0.016] | 0.388 |

- `S1+` finds more weak fields than `S0+`, after Holm: in 3 of 9 data sets (malawi_oaf_2020, zimbabwe_lacuna, tanzania_oaf); fewer in 0.
- `S6+` finds more weak fields than `S0+`, after Holm: in 4 of 9 data sets (kenya_oaf, malawi_oaf_2020, zimbabwe_lacuna, tanzania_oaf); fewer in 0.
- `S6+` finds more weak fields than `S1+`, after Holm: in 0 of 9 data sets (none); fewer in 0.

## 2 Visits in a held-out country

The model has seen no field of the country. `GL` = a head on tonnes on the vector of Galileo. `GLc` = a head on differences inside villages (it has no level between villages, so its list for the whole area is weak by design). A picture list is compared with each list that has no picture (terrain, soil, weather, flags, position inside the village, all of them, and no order). It has to beat every one. `best control` = the list with no picture that finds most.

### One list for the whole area

| data set | chance | best control | A1 | M | GL | GLc | GL beats every control | GLc beats every control |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.200 | TR 0.363 | 0.280 | 0.152 | 0.224 | 0.212 | NO | NO |
| malawi_oaf_2020 | 0.200 | NP 0.308 | 0.290 | 0.248 | 0.299 | 0.291 | NO | NO |
| malawi_2022 | 0.200 | NPG 0.482 | 0.373 | 0.277 | 0.253 | 0.157 | NO | NO |
| malawi_2023 | 0.200 | TR 0.244 | 0.341 | 0.293 | 0.220 | 0.390 | NO | NO |
| zimbabwe_2024 | 0.200 | SO 0.279 | 0.210 | 0.267 | 0.263 | 0.207 | NO | NO |
| zimbabwe_lacuna | 0.200 | TR 0.448 | 0.378 | 0.247 | 0.375 | 0.180 | NO | NO |
| tanzania_oaf | 0.200 | SO 0.312 | 0.215 | 0.248 | 0.196 | 0.184 | NO | NO |
| zambia_oaf | 0.200 | W 0.454 | 0.285 | 0.348 | 0.309 | 0.348 | NO | NO |
| rwanda_oaf | 0.200 | W 0.340 | 0.210 | 0.230 | 0.180 | 0.225 | NO | NO |

- `A1` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).
- `M` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).
- `GL` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).
- `GLc` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).

### One list per village-season (five or more fields)

| data set | chance | best control | A1 | M | GL | GLc | GL beats every control | GLc beats every control |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.201 | GEO 0.209 | 0.230 | 0.189 | 0.228 | 0.236 | NO | NO |
| malawi_oaf_2020 | 0.200 | NPG 0.239 | 0.260 | 0.197 | 0.293 | 0.330 | NO | NO |
| malawi_2022 | 0.199 | TR 0.277 | 0.298 | 0.234 | 0.255 | 0.383 | NO | NO |
| malawi_2023 | 0.216 | FLc 0.297 | 0.396 | 0.333 | 0.375 | 0.396 | NO | NO |
| zimbabwe_2024 | 0.197 | NPc 0.241 | 0.213 | 0.193 | 0.210 | 0.284 | NO | NO |
| zimbabwe_lacuna | 0.200 | FLc 0.242 | 0.268 | 0.273 | 0.303 | 0.355 | NO | yes |
| tanzania_oaf | 0.202 | GEO 0.229 | 0.259 | 0.201 | 0.214 | 0.228 | NO | NO |
| zambia_oaf | 0.199 | FL 0.222 | 0.284 | 0.287 | 0.260 | 0.326 | NO | NO |
| rwanda_oaf | 0.201 | TR 0.286 | 0.215 | 0.211 | 0.190 | 0.223 | NO | NO |

- `A1` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).
- `M` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).
- `GL` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).
- `GLc` finds more weak fields than every list with no picture, after Holm: in 1 of 9 data sets (zimbabwe_lacuna).

Old result, counted from the archive's table of 22 Nov (old inner folds, five lists with no picture): the list of `GL` beat every one of them in 0 of 9 data sets for the whole area, and in 0 of 9 inside villages.

The same test on the village folds, inside villages (the heads of piece 6, each trained in its own country): `A1` in 0 of 9, `M` in 0 of 9, `GL` in 0 of 9, `GLc` in 0 of 9.

## 3 More visits

The share of the weakest fifth that is found when 10 % to 50 % of the fields are visited. Mean over the data sets that have the list: a summary for the eye, not a test. `NP` = all inputs with no picture.

| where | list | model | 10 % | 20 % | 30 % | 40 % | 50 % |
|---|---|---|---|---|---|---|---|
| in a country (unseen villages) | whole | chance | 0.100 | 0.200 | 0.300 | 0.400 | 0.500 |
| in a country (unseen villages) | whole | S0+ | 0.237 | 0.391 | 0.537 | 0.646 | 0.747 |
| in a country (unseen villages) | whole | S1+ | 0.258 | 0.457 | 0.600 | 0.706 | 0.795 |
| in a country (unseen villages) | whole | S6+ | 0.258 | 0.457 | 0.614 | 0.718 | 0.801 |
| in a country (unseen villages) | inside | chance | 0.112 | 0.201 | 0.302 | 0.396 | 0.514 |
| in a country (unseen villages) | inside | S0+ | 0.114 | 0.206 | 0.301 | 0.391 | 0.506 |
| in a country (unseen villages) | inside | S1+ | 0.169 | 0.286 | 0.394 | 0.513 | 0.616 |
| in a country (unseen villages) | inside | S6+ | 0.179 | 0.299 | 0.411 | 0.519 | 0.633 |
| in a held-out country | whole | chance | 0.100 | 0.200 | 0.300 | 0.400 | 0.500 |
| in a held-out country | whole | NP | 0.122 | 0.245 | 0.380 | 0.485 | 0.571 |
| in a held-out country | whole | GL | 0.138 | 0.258 | 0.367 | 0.496 | 0.598 |
| in a held-out country | whole | GLc | 0.138 | 0.244 | 0.371 | 0.482 | 0.590 |
| in a held-out country | inside | chance | 0.112 | 0.201 | 0.302 | 0.396 | 0.514 |
| in a held-out country | inside | NP | 0.096 | 0.185 | 0.289 | 0.374 | 0.486 |
| in a held-out country | inside | GL | 0.133 | 0.259 | 0.382 | 0.493 | 0.621 |
| in a held-out country | inside | GLc | 0.174 | 0.307 | 0.436 | 0.538 | 0.651 |

## 4 A few local cuts in a held-out country

In each village-season k fields are cut (20 random picks). The other fields are scored. Three ways to predict them: the mean of the k cuts; the model as it is (`zero_shot`); the model plus its mean error on the k cuts (`shifted`). Numbers are RMSE in t/ha: lower is better. Only village-seasons of k + 2 or more fields take part.

### Two cuts per village-season

| data set | fields scored | mean of the cuts | GL zero_shot | GL shifted | GLc shifted | GL shifted minus mean of the cuts | p (Holm) |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 11,775 | 1.759 | 2.166 | 1.909 | 1.765 | +0.150 [+0.129, +0.171] | 0.009 |
| malawi_oaf_2020 | 1,292 | 1.545 | 1.422 | 1.557 | 1.482 | +0.012 [-0.028, +0.045] | 1.000 |
| malawi_2022 | 254 | 1.671 | 2.028 | 1.606 | 1.596 | -0.065 [-0.136, +0.016] | 0.468 |
| malawi_2023 | 120 | 1.692 | 1.640 | 1.597 | 1.623 | -0.096 [-0.178, -0.016] | 0.096 |
| zimbabwe_2024 | 778 | 0.871 | 2.077 | 0.880 | 0.837 | +0.009 [-0.031, +0.052] | 1.000 |
| zimbabwe_lacuna | 1,282 | 1.818 | 1.880 | 1.720 | 1.712 | -0.098 [-0.138, -0.055] | 0.009 |
| tanzania_oaf | 1,283 | 1.632 | 2.049 | 1.725 | 1.624 | +0.092 [+0.054, +0.133] | 0.009 |
| zambia_oaf | 756 | 1.638 | 1.602 | 1.629 | 1.547 | -0.009 [-0.068, +0.057] | 1.000 |
| rwanda_oaf | 578 | 2.270 | 2.801 | 2.332 | 2.261 | +0.062 [+0.002, +0.134] | 0.235 |

### All numbers of cuts

In how many data sets is the shifted model better than the mean of the cuts, and the other way round (paired RMSE difference, Holm over the nine data sets)?

| model | cuts per village-season | data sets | model better (Holm) | mean of the cuts better (Holm) |
|---|---|---|---|---|
| A1 | 1 | 9 | 1 | 2 |
| A1 | 2 | 9 | 1 | 2 |
| A1 | 5 | 9 | 1 | 2 |
| A1 | 10 | 9 | 1 | 2 |
| GL | 1 | 9 | 1 | 2 |
| GL | 2 | 9 | 1 | 2 |
| GL | 5 | 9 | 1 | 2 |
| GL | 10 | 9 | 2 | 2 |
| GLc | 1 | 9 | 5 | 0 |
| GLc | 2 | 9 | 6 | 0 |
| GLc | 5 | 9 | 4 | 0 |
| GLc | 10 | 9 | 3 | 0 |
| M | 1 | 9 | 0 | 4 |
| M | 2 | 9 | 0 | 5 |
| M | 5 | 9 | 0 | 5 |
| M | 10 | 9 | 0 | 5 |

A head on differences (`GLc`) has no level. With the shift it gets the level from the cuts and gives the order from the picture.

Old result (22 Nov, `GL` with two cuts, old inner folds): the shifted model was better in 1 of 9 data sets, the mean of the cuts in 2.

## How to read it

- A list for the whole area can be good because the model knows the weak villages. That is place, not the single field.
- A list per village-season shows if the model can tell neighbours apart. This is the hard part.
- The tests use one share of visits: a fifth, the share of the old test of 22 Nov. This piece has no frozen plan of its own. The other shares are for the eye.
- Village-seasons with fields in two folds (a list of such a village-season holds predictions of two fits): kenya_oaf 232 of 1,801; zimbabwe_lacuna 15 of 261.
- These lists are made on folds 1 to 4. Nothing here is a confirmed result: fold 0 is not touched.

## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 3 | "Piece 9 line 315: "no list finds fewer weak fields when more are visited" always holds" | Fixed. It is no check of the receipt any more; the second author's tests hold it. |
| 3 | "Piece 9 line 470 says the share of a fifth was "fixed before the look". Piece 9 has no frozen plan." | Fixed. The receipt says that this piece has no frozen plan of its own. |
| 3 | "piece 9 lines 384-385 (0 of 9)" | Fixed. The old count is now counted from the archive's table. |
| 3 | "Piece 9 `old_visits` (line 124) reads every column of the archive's `step1/predictions.parquet`" | Fixed. Only the columns that are needed are read. |

Second author: 84 tests of pieces 8 and 9 (visit lists with fair ties against a brute-force count, the local cuts).

## Made from

Pictures of this season: the cleaning table team_full_year_pictures.parquet, 10 bands, 12 calendar months of the season year (month 1 = January; the data file has months of the season) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run. 36,938 clear season months of the data file, on 12,111 fields, lie in another calendar year (the start of a season that begins in the year before): the cleaning table has no month for them, and it has the months after the harvest. So "the peak of the season" of a model on indices is here the peak of the calendar year.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece09_use.py` `2487836c5beb`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
