# Receipt of piece 4: place models, simple picture models and stacks

**Result: PASS (4 checks).**

- PASS: each model was scored on all open fields of its data set, in each run
- PASS: the models that the paper compares have a value in each re-draw
- PASS: real data (malawi_2023, fold 2): no prediction moves when a yield outside its training rows changes
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)

Data gate of the newer countries: open. Data sets in this run: 9.

## What this piece does

- It fits the models with no picture (nearest fields, district, region, season) and the simple picture models (Ridge on indices, Ridge on monthly bands, trees) on the village folds.
- It joins them in stacks. The paper's comparison is the stack with pictures against the place model that knows the year, on the same fields.
- It runs the same code three times: with the old rules, with the repaired rules, and with shuffled yields.

## The question of RQ1: what do pictures add to a model that knows the place and the year?

`S0+` = nearest fields, district, region, season and the nearest fields of the same season (no picture). `S1+` = the same, plus Ridge on indices, Ridge on monthly bands and trees. Both are scored on the same fields, with the same re-draws of villages. `RMSE change %` below 0 = the pictures help; `low` and `high` = its 95 % interval; Holm over the nine data sets.

| data set | R2 S0+ | R2 S1+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.188 | 0.198 | -0.670 | -0.968 | -0.382 | 0.009 | 0.062 |
| malawi_oaf_2020 | 0.116 | 0.236 | -7.017 | -9.310 | -4.810 | 0.009 | 0.356 |
| malawi_2022 | 0.268 | 0.514 | -18.494 | -26.640 | -11.377 | 0.009 | 0.351 |
| malawi_2023 | -0.036 | 0.187 | -11.427 | -16.505 | -6.960 | 0.009 | 0.477 |
| zimbabwe_2024 | 0.187 | 0.278 | -5.764 | -7.838 | -3.593 | 0.009 | 0.236 |
| zimbabwe_lacuna | 0.227 | 0.346 | -7.962 | -11.189 | -4.419 | 0.009 | 0.379 |
| tanzania_oaf | 0.224 | 0.240 | -1.034 | -2.161 | -0.072 | 0.126 | 0.075 |
| zambia_oaf | 0.177 | 0.227 | -3.052 | -6.581 | 0.053 | 0.126 | 0.167 |
| rwanda_oaf | 0.155 | 0.155 | 0.021 | -0.494 | 0.484 | 0.928 | 0.004 |

After Holm the pictures lower the RMSE in 6 of 9 data sets. These are folds 1 to 4, which were seen many times: the test is exploratory.

What the year adds to the place model (the same table for `S0+` against `S0`):

| data set | R2 S0 | R2 S0+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.158 | 0.188 | -1.780 | -2.351 | -1.169 | 0.009 | -0.010 |
| malawi_oaf_2020 | 0.116 | 0.116 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |
| malawi_2022 | 0.297 | 0.268 | 2.070 | 0.465 | 4.261 | 0.072 | -0.001 |
| malawi_2023 | -0.027 | -0.036 | 0.459 | 0.107 | 0.896 | 0.032 | -0.037 |
| zimbabwe_2024 | 0.184 | 0.187 | -0.219 | -0.924 | 0.491 | 1.000 | 0.004 |
| zimbabwe_lacuna | 0.228 | 0.227 | 0.061 | -0.052 | 0.202 | 0.990 | 0.011 |
| tanzania_oaf | 0.202 | 0.224 | -1.380 | -3.065 | 0.225 | 0.420 | -0.015 |
| zambia_oaf | 0.144 | 0.177 | -1.954 | -4.047 | 0.301 | 0.420 | 0.016 |
| rwanda_oaf | 0.087 | 0.155 | -3.788 | -6.271 | -1.311 | 0.042 | 0.018 |

## Side check: village-seasons that lie in two folds

The frozen folds were dealt on smaller units than the 2 km chains that the paper calls villages. So the fields of one village-season can lie in two folds. The 2 km gap holds for them as for all fields: this is no leak. But the rank inside villages then compares predictions of two fits inside one village-season. The table gives the rank a second time, with each such village-season counted as two groups (one per fold). It is a side check: the paper's number is the first one.

| data set | model | village-seasons | in two folds | fields in them | rank inside | rank inside, one group per fold | fields in groups of 3+ | the same, per fold |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | S0+ | 1,801 | 232 | 6,184 | 0.026 | 0.040 | 14,456 | 14,284 |
| kenya_oaf | S1+ | 1,801 | 232 | 6,184 | 0.088 | 0.104 | 14,456 | 14,284 |
| kenya_oaf | A1 | 1,801 | 232 | 6,184 | 0.092 | 0.091 | 14,456 | 14,284 |
| kenya_oaf | M | 1,801 | 232 | 6,184 | 0.056 | 0.054 | 14,456 | 14,284 |
| kenya_oaf | G | 1,801 | 232 | 6,184 | 0.069 | 0.068 | 14,456 | 14,284 |
| zimbabwe_lacuna | S0+ | 261 | 15 | 303 | -0.012 | 0.011 | 1,544 | 1,532 |
| zimbabwe_lacuna | S1+ | 261 | 15 | 303 | 0.366 | 0.377 | 1,544 | 1,532 |
| zimbabwe_lacuna | A1 | 261 | 15 | 303 | 0.309 | 0.307 | 1,544 | 1,532 |
| zimbabwe_lacuna | M | 261 | 15 | 303 | 0.348 | 0.349 | 1,544 | 1,532 |
| zimbabwe_lacuna | G | 261 | 15 | 303 | 0.334 | 0.339 | 1,544 | 1,532 |

A limit for small data sets: each fit chooses its Ridge penalty inside its own rows. In Malawi 2023 the smallest of these fits has 37 rows, so the penalty is noisy there, the inner predictions of the picture models are weaker, and the stack can give the pictures too little weight. The bias is against the pictures, not for them.

## The leak tests

Three tests look for a label that reaches a model by a wrong path. Each sees another kind:

| Test | What it can see | What it cannot see |
|---|---|---|
| Shuffled yields (this piece) | the yield of a test field itself in its own prediction | a neighbour's yield: after the shuffle a neighbour says nothing |
| Yields outside the training rows changed (this piece, one fold; the tests, each fold of made-up data) | any use of a test yield or a gap yield | a rule that puts the wrong rows into the training rows |
| Distances (piece 2) | a training field within 2 km of a test field, outer and inner | what a fit does with its rows |

Shuffled yields: the yields of each data set were dealt at random to its fields, and the whole run was made again.

- Highest R2 of any model in any data set: 0.0024.
- Largest rank inside villages: 0.1580.
- Scores beyond the limit of chance: 0 of 114.

| data_set | R1 | D | M | G | S0+ | S1+ |
|---|---|---|---|---|---|---|
| kenya_oaf | -0.104 | -0.005 | -0.000 | -0.025 | -0.000 | -0.000 |
| malawi_oaf_2020 | -0.164 | -0.005 | -0.003 | -0.140 | -0.001 | -0.002 |
| malawi_2022 | -0.112 | - | -0.003 | -0.174 | -0.013 | -0.007 |
| malawi_2023 | -0.010 | - | -0.026 | -0.281 | -0.021 | -0.024 |
| zimbabwe_2024 | -0.079 | - | -0.002 | -0.154 | -0.001 | -0.001 |
| zimbabwe_lacuna | -0.098 | -0.016 | -0.003 | -0.134 | -0.000 | -0.000 |
| tanzania_oaf | -0.119 | -0.010 | -0.003 | -0.136 | -0.007 | -0.009 |
| zambia_oaf | -0.145 | -0.008 | -0.007 | -0.174 | -0.009 | -0.009 |
| rwanda_oaf | -0.078 | -0.124 | -0.005 | -0.164 | -0.004 | -0.009 |

The limit grows as a data set gets smaller: a small data set can show 0.05 by chance, a large one cannot. So this test is sharp for Kenya and blunt for Malawi 2023.

## Intervals on fewer re-draws

A model that gives nearly one value to all fields of a village (a district mean, a region mean) has no order inside villages in some re-draws. Its rank interval stands on fewer re-draws. These lines are not used for a claim:

| data_set | arm | rank_inside | draws_used_rank | draws |
|---|---|---|---|---|
| malawi_2022 | R0 | - | 0 | 2,000 |
| malawi_2022 | RG | - | 0 | 2,000 |
| malawi_2022 | SY | - | 0 | 2,000 |
| malawi_2023 | R0 | - | 0 | 2,000 |
| malawi_2023 | RG | - | 0 | 2,000 |
| malawi_2023 | SY | - | 0 | 2,000 |
| malawi_oaf_2020 | D | - | 0 | 2,000 |
| malawi_oaf_2020 | R0 | - | 0 | 2,000 |
| malawi_oaf_2020 | RG | - | 0 | 2,000 |
| malawi_oaf_2020 | SY | - | 0 | 2,000 |
| rwanda_oaf | R0 | - | 0 | 2,000 |
| rwanda_oaf | SY | - | 0 | 2,000 |
| tanzania_oaf | D | -0.034 | 1,735 | 2,000 |
| tanzania_oaf | R0 | - | 0 | 2,000 |
| tanzania_oaf | RG | -0.034 | 1,735 | 2,000 |
| tanzania_oaf | SY | - | 0 | 2,000 |
| zambia_oaf | D | 0.034 | 1,905 | 2,000 |
| zambia_oaf | R0 | - | 0 | 2,000 |
| zambia_oaf | RG | 0.010 | 1,997 | 2,000 |
| zambia_oaf | SY | - | 0 | 2,000 |
| zimbabwe_2024 | R0 | - | 0 | 2,000 |
| zimbabwe_2024 | RG | 0.051 | 1,744 | 2,000 |
| zimbabwe_2024 | SY | - | 0 | 2,000 |


## Made from

Pictures of this season: the cleaning table team_rule_season_months.parquet, 10 bands, months of the season (a table that does not say what its months are is read so) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece04_ladder.py` `61e7b23d8487`, data file `6cfc588697c6`, cleaning table: team_rule_season_months.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
