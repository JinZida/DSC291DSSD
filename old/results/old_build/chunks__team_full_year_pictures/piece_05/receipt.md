# Receipt of piece 5: the steps of RQ1 (random, unseen villages, unseen regions)

**Result: PASS (7 checks).**

- PASS: each step scores all open fields of each data set (the same fields in each step)
- PASS: RMSE, R2 and the split of each model have a value in each re-draw
- PASS: the distance to the training fields is known for each step
- PASS: the country step: the heads of piece 6 (run new) are there, for each open field
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)
- PASS: real data (malawi_2023, one random fold): no prediction moves when a yield outside its training rows changes
- PASS: real data (malawi_2023, one region fold): no prediction moves when a yield outside its training rows changes

**WARNING: this piece mixes two sets of pictures.** The cleaning table `team_full_year_pictures.parquet` brings other pictures than the data file (compared on the calendar months of the season year: 2,390,567 values differ, 170,610 months are only in the cleaning table, 92 only in the data file; 36,938 more clear season months of the data file lie in another calendar year and have no month in the cleaning table), and the heads of piece 6 that the country step reads (its Galileo head stands on the stored vectors) come from the pictures of the data file. Its numbers are for a first look only (flag `--old-pictures`).

## What this piece does

- It runs the models of piece 4 on two more splits: a random split (a diagnostic: neighbours are in the training rows) and unseen regions (whole districts or blocks are held out, with the 2 km gap).
- For each step it compares the stack with pictures against the place model that knows the year, on the same fields.
- The country step uses other models (one model for all countries): it has its own section.

## The steps

`S0+` = the place model that knows the year. `S1+` = the same with the simple picture models. `RMSE change %` = the stack with pictures against the place model: below 0 = the pictures help. `low` and `high` = its 95 % interval. Holm over the nine data sets of a step.

| data_set | step | km to training | R2 S0+ | R2 S1+ | RMSE change % | low | high | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | random | 0.107 | 0.249 | 0.257 | -0.542 | -0.804 | -0.274 | 0.009 |
| kenya_oaf | village | 3.502 | 0.188 | 0.200 | -0.791 | -1.105 | -0.479 | 0.009 |
| kenya_oaf | region | 6.186 | 0.059 | 0.096 | -2.015 | -2.497 | -1.580 | 0.009 |
| malawi_oaf_2020 | random | 0.208 | 0.134 | 0.246 | -6.686 | -9.003 | -4.911 | 0.009 |
| malawi_oaf_2020 | village | 5.800 | 0.116 | 0.211 | -5.558 | -7.697 | -3.791 | 0.009 |
| malawi_oaf_2020 | region | 21.289 | -0.084 | 0.137 | -10.810 | -15.320 | -6.643 | 0.009 |
| malawi_2022 | random | 0.207 | 0.462 | 0.552 | -8.708 | -15.334 | -2.243 | 0.012 |
| malawi_2022 | village | 4.713 | 0.268 | 0.505 | -17.739 | -26.271 | -10.000 | 0.009 |
| malawi_2022 | region | 12.115 | 0.222 | 0.517 | -21.250 | -27.255 | -15.106 | 0.009 |
| malawi_2023 | random | 0.287 | 0.012 | 0.163 | -7.960 | -13.700 | -2.667 | 0.009 |
| malawi_2023 | village | 4.961 | -0.036 | 0.160 | -9.943 | -14.595 | -5.968 | 0.009 |
| malawi_2023 | region | 9.434 | -0.098 | 0.026 | -5.826 | -13.549 | 1.177 | 0.327 |
| zimbabwe_2024 | random | 1.301 | 0.269 | 0.344 | -5.243 | -7.182 | -3.324 | 0.009 |
| zimbabwe_2024 | village | 4.424 | 0.187 | 0.277 | -5.671 | -7.727 | -3.551 | 0.009 |
| zimbabwe_2024 | region | 45.078 | -0.008 | 0.125 | -6.831 | -8.692 | -5.064 | 0.009 |
| zimbabwe_lacuna | random | 0.443 | 0.379 | 0.451 | -6.019 | -8.809 | -2.851 | 0.009 |
| zimbabwe_lacuna | village | 6.110 | 0.227 | 0.328 | -6.709 | -9.742 | -3.434 | 0.009 |
| zimbabwe_lacuna | region | 39.162 | -0.138 | 0.136 | -12.891 | -16.520 | -9.121 | 0.009 |
| tanzania_oaf | random | 0.021 | 0.378 | 0.417 | -3.180 | -4.714 | -1.848 | 0.009 |
| tanzania_oaf | village | 5.080 | 0.224 | 0.250 | -1.665 | -3.207 | -0.245 | 0.069 |
| tanzania_oaf | region | 21.349 | -0.211 | -0.159 | -2.188 | -4.116 | -0.060 | 0.180 |
| zambia_oaf | random | 0.406 | 0.231 | 0.298 | -4.445 | -7.010 | -1.974 | 0.009 |
| zambia_oaf | village | 4.436 | 0.177 | 0.226 | -3.019 | -6.084 | 0.054 | 0.112 |
| zambia_oaf | region | 28.674 | 0.118 | 0.126 | -0.411 | -3.296 | 2.438 | 1.000 |
| rwanda_oaf | random | 0.491 | 0.232 | 0.231 | 0.083 | -0.079 | 0.267 | 0.333 |
| rwanda_oaf | village | 4.461 | 0.155 | 0.146 | 0.512 | -0.063 | 1.210 | 0.112 |
| rwanda_oaf | region | 9.530 | 0.037 | 0.037 | 0.029 | -0.061 | 0.120 | 1.000 |

## The country step

A whole country is held out. No field of it trains. `R0` = the mean yield of the training countries: the model with no picture has no neighbour and no district in a new country. `A1`, `M`, `GL` = Ridge heads on tonnes on the season indices, the monthly bands and the Galileo vector, trained on the other countries (piece 6). There is no stack at this step. `bias` = prediction minus truth, t/ha. `RMSE change %` = `M` against `R0`; Holm over the nine data sets.

| data set | km to training | R2 R0 | R2 A1 | R2 M | R2 GL | bias M | RMSE change %, M | low | high | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 146.848 | -0.148 | -0.066 | -1.166 | -0.629 | -1.446 | 37.370 | 34.129 | 41.040 | 0.009 |
| malawi_oaf_2020 | 303.124 | -0.171 | -0.086 | -0.192 | -0.057 | 0.465 | 0.910 | -2.143 | 4.113 | 1.000 |
| malawi_2022 | 315.174 | -0.003 | 0.196 | 0.051 | 0.053 | -0.424 | -2.703 | -11.060 | 5.475 | 1.000 |
| malawi_2023 | 389.664 | -0.022 | 0.080 | -0.074 | -0.176 | -0.509 | 2.531 | -9.706 | 14.778 | 1.000 |
| zimbabwe_2024 | 405.331 | -5.007 | -3.676 | -3.719 | -3.207 | 1.913 | -11.364 | -12.637 | -10.072 | 0.009 |
| zimbabwe_lacuna | 484.163 | -0.000 | 0.118 | 0.021 | 0.159 | -0.220 | -1.077 | -3.758 | 1.559 | 1.000 |
| tanzania_oaf | 273.728 | -0.061 | -0.127 | -0.281 | -0.318 | -0.888 | 9.874 | 6.720 | 12.728 | 0.009 |
| zambia_oaf | 236.889 | -0.000 | -0.044 | 0.043 | -0.027 | -0.336 | -2.185 | -6.599 | 2.039 | 1.000 |
| rwanda_oaf | 106.468 | -0.109 | -0.111 | -0.331 | -0.606 | -1.081 | 9.567 | 6.377 | 12.669 | 0.009 |

A picture head lowers the RMSE against the mean of the other countries, after Holm: `A1` in 5 of 9 data sets, `M` in 1 of 9 data sets, `GL` in 2 of 9 data sets.

Read it with care: an R2 below 0 means that the level is wrong in the new country. The rank inside villages in a new country is the subject of piece 6.

## The leak test: shuffled yields

The yields of each data set were dealt at random to its fields, and each step was fitted again. No model can have skill then. The village step is the shuffled run of piece 4.

| split_type | highest_r2 | highest_rank | lowest_rank | beyond_the_limit |
|---|---|---|---|---|
| random | 0.0204 | -0.0237 | -0.3862 | 0 |
| village | 0.0000 | 0.0988 | -0.0995 | 0 |
| region | -0.0003 | 0.0349 | -0.0813 | 0 |

Scores beyond the limit of chance: 0 of 135. This test sees the yield of a test field in its own prediction; a neighbour's yield is the job of the distances (piece 2) and of the direct probe (piece 4).

In the random split 11 ranks of stacks that hold a place model lie below the NEGATIVE limit. That is expected and it is no leak: there a place model predicts a field from the other fields of its own village, and the mean of the others is low when the field itself is high (the leave-one-out effect). A leak would push the rank up. So for these stacks, in the random split, only the positive side is a flag; for a picture model alone, and in the village and the region step, both sides are.

This rule has a weak point: the expected rank of such a stack is below zero, so a small leak could hide in that shift. Two things cover it: R2 has no such shift and must stay near zero, and the direct probe (a check above) changes each yield outside the training rows of one random fold and of one region fold and demands that no prediction moves.

## The mean over the data sets

A mean over nine data sets of very different size is a summary for the eye, not a test.

| split_type | km | r2_place | r2_pictures | rmse_change_percent | data_sets_where_pictures_help |
|---|---|---|---|---|---|
| random | 0.287 | 0.261 | 0.329 | -4.744 | 8 |
| village | 4.713 | 0.167 | 0.256 | -5.620 | 6 |
| region | 21.289 | -0.012 | 0.116 | -6.910 | 5 |

## How to read it

- In the random split a neighbour of each test field is in the training rows. A model with no picture then knows much of the answer. This is why a random split says little about a new place.
- From villages to regions the training fields move farther away. The place model loses skill. The table shows if the pictures lose less.
- These are new numbers. There is no old number to compare: the region folds were never scored before, and the place model that knows the year is new in this form.

## Intervals on fewer re-draws

A place model that gives one value to all fields of a village has no order inside villages in some re-draws. Its rank interval stands on fewer re-draws. This piece makes no claim from these ranks:

| data_set | split_type | arm | rank_inside | draws_used_rank | draws |
|---|---|---|---|---|---|
| malawi_oaf_2020 | region | S0 | -0.066 | 1,916 | 2,000 |
| malawi_oaf_2020 | region | S0+ | -0.066 | 1,916 | 2,000 |

## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 3 | "Piece 5's checks are real, and its receipt matches its CSV." | Nothing to do. |
| 4 | "RISK, the reasoning is right but the rule can hide a leak: the one-sided rank test in the random split." | Taken. Only a stack that holds a place model is let off on the negative side, and only in the random split; a picture model alone keeps both sides. A direct probe was added on one random fold and one region fold (change each yield outside the training rows: no prediction may move). The receipt names the weak point. |
| 4 | "NOTE: piece 5 reads `piece_02/split_audit.csv` (the km column), but `USES["05"]` does not list piece 2." | Fixed. A new run of piece 2 now marks piece 5 stale. |
| 4 | "Country step: R0 = the mean of the training-country yields with `train_ok`, from `country_split`, so no held-out yield enters it." | Nothing to do. |

Second author: The split functions (village, region, random, country) are in the tests of pieces 0 to 4. The country step of this receipt was added after round 3: it is in round 4 of the review.

## Made from

Pictures of this season: the cleaning table team_full_year_pictures.parquet, 10 bands, 12 calendar months of the season year (month 1 = January; the data file has months of the season) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run. 36,938 clear season months of the data file, on 12,111 fields, lie in another calendar year (the start of a season that begins in the year before): the cleaning table has no month for them, and it has the months after the harvest. So "the peak of the season" of a model on indices is here the peak of the calendar year.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece05_split_ladder.py` `35b55209f114`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
