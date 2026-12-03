# Receipt of piece 07b: more inputs: weather, soil, terrain, radar

**Result: INCOMPLETE: 1 of 6 checks did NOT RUN (the others passed).**

- PASS: each model has one prediction for each open field of its data set, in each run
- NOT RUN: old rules: each saved prediction of 22 Nov comes back (largest difference below 1e-6 t/ha)
- PASS: real data (malawi_2023, fold 2): no prediction moves when a yield outside its training rows changes
- PASS: the two stacks have a value in each re-draw
- PASS: the stack S1+ of this run is the one of piece 4 (to 1e-6 t/ha)
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)

**Two kinds of month stand side by side in this piece.** The monthly bands come from the cleaning table `team_full_year_pictures.parquet` and are calendar months of the season year (month 1 = January). The weather and the radar of the models `XR` and `XG` (and of the heads `W` and `SR`) are months of the season (month 1 = the first month of the season calendar). Each column keeps one meaning inside a data set, and each model is fitted inside one data set; but a band of month 3 and a weather value of month 3 are not the same month.

## What this part does

- Four blocks of inputs beside the pictures: weather of each season month (AgERA5 temperature and rain, CHIRPS rain), 14 soil layers (SoilGrids, 250 m), terrain (elevation, slope, relief) and Sentinel-1 radar of each season month (VV, VH).
- Six models: a Ridge head on each block, and Ridge and trees on the monthly bands with all blocks.
- They join the stack of place and simple pictures. The test is the stack with them against the stack without them, on the same fields.
- Weather and soil change slowly in space, so they also tell where a field lies. A gain is a gain over place and pictures. It is no proof of a cause.
- Radar: in the two Zimbabwe data sets few fields have a valid value (Sentinel-1 covers them badly). A missing value has a flag.
- Such a flag can tell a model the year (a season with no radar is marked by its flags), as a weather value does. So read the single-model numbers of the six models with care. The test of the two stacks is not touched by this: both stacks hold the season mean, so both know the year.

## The single models (new rules)

R2 of each model alone. `M`, `G` = Ridge and trees on the monthly bands (piece 4), for comparison. `W` = weather; `SO` = soil; `TR` = terrain; `SR` = radar; `XR` = bands and all blocks, Ridge; `XG` = bands and all blocks, trees.

| data_set | M | G | W | SO | TR | SR | XR | XG |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.097 | 0.114 | 0.125 | 0.068 | 0.093 | 0.040 | 0.145 | 0.174 |
| malawi_oaf_2020 | 0.165 | 0.115 | 0.136 | -0.016 | 0.098 | 0.041 | 0.191 | 0.158 |
| malawi_2022 | 0.471 | 0.459 | 0.370 | 0.362 | 0.374 | 0.239 | 0.487 | 0.499 |
| malawi_2023 | 0.091 | 0.026 | -0.013 | -0.057 | -0.027 | 0.008 | 0.028 | 0.016 |
| zimbabwe_2024 | 0.168 | 0.142 | 0.075 | 0.107 | 0.013 | 0.007 | 0.196 | 0.231 |
| zimbabwe_lacuna | 0.275 | 0.245 | 0.080 | 0.084 | 0.108 | -0.007 | 0.267 | 0.269 |
| tanzania_oaf | 0.086 | 0.168 | 0.177 | 0.013 | -0.014 | 0.061 | 0.166 | 0.136 |
| zambia_oaf | 0.136 | 0.129 | 0.150 | 0.047 | 0.056 | 0.028 | 0.222 | 0.205 |
| rwanda_oaf | -0.006 | -0.094 | 0.067 | 0.003 | 0.022 | 0.050 | 0.071 | 0.038 |

Rank inside villages of the same models:

| data_set | M | G | W | SO | TR | SR | XR | XG |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.061 | 0.073 | 0.016 | -0.012 | 0.008 | -0.005 | 0.080 | 0.078 |
| malawi_oaf_2020 | 0.282 | 0.239 | 0.110 | 0.045 | 0.069 | 0.118 | 0.265 | 0.279 |
| malawi_2022 | 0.347 | 0.271 | 0.038 | 0.084 | -0.048 | -0.064 | 0.296 | 0.312 |
| malawi_2023 | 0.449 | 0.331 | -0.013 | 0.030 | -0.178 | 0.051 | 0.408 | 0.292 |
| zimbabwe_2024 | 0.219 | 0.200 | 0.059 | 0.032 | 0.015 | 0.042 | 0.237 | 0.266 |
| zimbabwe_lacuna | 0.326 | 0.328 | -0.009 | -0.006 | -0.012 | 0.028 | 0.321 | 0.305 |
| tanzania_oaf | 0.030 | 0.092 | -0.052 | 0.012 | -0.005 | 0.028 | 0.024 | 0.068 |
| zambia_oaf | 0.198 | 0.192 | -0.022 | -0.036 | -0.022 | 0.045 | 0.234 | 0.249 |
| rwanda_oaf | -0.005 | -0.058 | -0.006 | -0.073 | 0.092 | -0.018 | 0.009 | 0.039 |

## The question: do the more inputs add to place and simple pictures?

`S1+` = the place model that knows the year, with the simple picture models (piece 4). `S1x+` = the same, plus the six models above. `RMSE change %` below 0 = the more inputs help. Holm over the nine data sets. `part between` and `part inside` = the two parts of the exact split of R2: where a change sits.

| data set | R2 S1+ | R2 S1x+ | RMSE change % | low | high | p (Holm) | part between, change | part inside, change |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.200 | 0.204 | -0.237 | -0.461 | -0.009 | 0.276 | 0.001 | 0.003 |
| malawi_oaf_2020 | 0.211 | 0.209 | 0.168 | -0.907 | 1.367 | 1.000 | -0.007 | 0.005 |
| malawi_2022 | 0.505 | 0.532 | -2.801 | -5.170 | -0.553 | 0.099 | 0.021 | 0.007 |
| malawi_2023 | 0.160 | 0.162 | -0.123 | -0.613 | 0.265 | 1.000 | -0.001 | 0.003 |
| zimbabwe_2024 | 0.277 | 0.284 | -0.453 | -1.134 | 0.259 | 0.788 | 0.002 | 0.005 |
| zimbabwe_lacuna | 0.328 | 0.308 | 1.458 | 0.325 | 2.858 | 0.099 | -0.020 | 0.001 |
| tanzania_oaf | 0.250 | 0.221 | 1.901 | -0.288 | 4.666 | 0.635 | -0.021 | -0.008 |
| zambia_oaf | 0.226 | 0.223 | 0.211 | -1.239 | 1.599 | 1.000 | -0.012 | 0.009 |
| rwanda_oaf | 0.146 | 0.162 | -0.919 | -1.665 | -0.139 | 0.224 | 0.009 | 0.006 |

After Holm the more inputs lower the RMSE in 0 of 9 data sets, and raise it in 0.

One number over the data sets (the mean of the RMSE change): -0.09 % [-0.56, 0.40], p = 0.690.

Old result, quoted from the meeting pack of 22 Nov and not computed here (six older data sets, the stack with all models and no year in the place model, old inner folds): the more inputs helped in Kenya only, and there between villages. The new test has the year in the place model, so it asks less of the weather: a weather value of a season also tells the year.

## The leak test: shuffled yields

The yields of each data set were dealt at random to its fields, and the whole run was made again. No model can have skill then.

- Highest R2 of any model in any data set: 0.0170.
- Largest rank inside villages: 0.1501.
- Scores beyond the limit of chance: 0 of 81.


## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 4 | "NOTE: the missing-flags of the radar and weather blocks (07b) can tell the year." | Said in the receipt: read the single-model numbers with care. The test of the two stacks is not touched, because both stacks know the year. |
| 4 | "The six extra models: inputs only, the same Ridge and tree paths, and they join the stack through the same inner folds." | Nothing to do. |

Second author: 40 tests of the extra steps (models with trees through `tree_inputs`, also as members of a stack). The six models are also checked on real data: the old predictions come back.

## Made from

Pictures of this season: the cleaning table team_full_year_pictures.parquet, 10 bands, 12 calendar months of the season year (month 1 = January; the data file has months of the season) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run. 36,938 clear season months of the data file, on 12,111 fields, lie in another calendar year (the start of a season that begins in the year before): the cleaning table has no month for them, and it has the months after the harvest. So "the peak of the season" of a model on indices is here the peak of the calendar year.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece07b_extra_inputs.py` `c25f830116d1`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
