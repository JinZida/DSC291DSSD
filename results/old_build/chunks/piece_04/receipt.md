# Receipt of piece 4: place models, simple picture models and stacks

**Result: PASS (5 checks).**

- PASS: each model was scored on all open fields of its data set, in each run
- PASS: the models that the paper compares have a value in each re-draw
- PASS: old rules: each prediction of 22 Nov comes back (largest difference below 1e-6 t/ha)
- PASS: real data (malawi_2023, fold 2): no prediction moves when a yield outside its training rows changes
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)

Data gate of the newer countries: open. Data sets in this run: 9.

## What this piece does

- It fits the models with no picture (nearest fields, district, region, season) and the simple picture models (Ridge on indices, Ridge on monthly bands, trees) on the village folds.
- It joins them in stacks. The paper's comparison is the stack with pictures against the place model that knows the year, on the same fields.
- It runs the same code three times: with the old rules, with the repaired rules, and with shuffled yields.

## Old number, new number: the old rules give the old predictions

The same code, run with the inner folds and the tree stop rule of 22 Nov. Largest difference between a prediction of this run and the saved prediction of 22 Nov (169,775 predictions), in t/ha, per model:

| data_set | R1 | D | A1 | M | G | S0 | S1 |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |
| malawi_oaf_2020 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |
| malawi_2022 | 0.000000000 | - | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |
| malawi_2023 | 0.000000000 | - | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |
| zimbabwe_2024 | 0.000000000 | - | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |
| zimbabwe_lacuna | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |
| tanzania_oaf | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |
| zambia_oaf | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |
| rwanda_oaf | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |

So this is the old code where nothing was to change. Below, only the rules change.

## Old number, new number, why: every model

For each single model and each stack: the data set in which its RMSE moved most between the old rules and the repaired rules, and why it can move. All nine data sets and both numbers of each model are in `old_new.csv`.

| model | what it is | data sets | largest RMSE change % | in | R2 there, old | R2 there, new | why |
|---|---|---|---|---|---|---|---|
| R0 | the mean of the training fields | 9 | 0.000 | - | -0.001 | -0.001 | no inner fold, no setting: it cannot move |
| R1 | the 10 nearest training fields | 9 | 0.000 | - | 0.057 | 0.057 | no inner fold, no setting: it cannot move |
| D | the mean of the district | 6 | 0.000 | - | 0.152 | 0.152 | no inner fold, no setting: it cannot move |
| RG | the mean of the region | 9 | 0.000 | - | 0.153 | 0.153 | no inner fold, no setting: it cannot move |
| SY | the mean of the season | 9 | 0.000 | - | 0.014 | 0.014 | no inner fold, no setting: it cannot move |
| R1S | the 10 nearest training fields of the same season | 9 | 0.000 | - | 0.100 | 0.100 | no inner fold, no setting: it cannot move |
| A1 | Ridge on ten season indices | 9 | -0.679 | tanzania_oaf | 0.033 | 0.046 | its penalty is chosen on the inner folds |
| M | Ridge on monthly bands and indices | 9 | 0.873 | malawi_2023 | 0.074 | 0.058 | its penalty is chosen on the inner folds |
| G | trees on monthly bands and indices | 9 | 0.046 | kenya_oaf | 0.106 | 0.105 | no inner fold; the old stop rule worked only above 10,000 training rows, so only Kenya can move |
| S0 | stack: R1, D | 9 | -1.799 | malawi_2022 | 0.271 | 0.297 | its weights are learned on inner predictions |
| S0+ | stack: R1, D, RG, SY, R1S | 9 | 1.415 | malawi_2022 | 0.288 | 0.268 | its weights are learned on inner predictions |
| S1 | stack: S0 and A1, M, G | 9 | 2.017 | zambia_oaf | 0.219 | 0.187 | its weights and the penalties of its members |
| S1+ | stack: S0+ and A1, M, G | 9 | 1.492 | zambia_oaf | 0.222 | 0.199 | its weights and the penalties of its members |

The six place models have no setting that an inner fold chooses. They must not move at all, and they do not: that is a check of the code, not a result.

## Old number, new number: what the repair changes

R2 with the old rules (run `old`):

| data_set | S0 | S0+ | S1 | S1+ | A1 | M | G |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.155 | 0.188 | 0.179 | 0.199 | 0.049 | 0.096 | 0.106 |
| malawi_oaf_2020 | 0.102 | 0.102 | 0.237 | 0.237 | 0.130 | 0.220 | 0.135 |
| malawi_2022 | 0.271 | 0.288 | 0.546 | 0.549 | 0.420 | 0.513 | 0.524 |
| malawi_2023 | -0.028 | -0.028 | 0.170 | 0.170 | 0.210 | 0.074 | 0.044 |
| zimbabwe_2024 | 0.190 | 0.193 | 0.294 | 0.292 | 0.185 | 0.193 | 0.174 |
| zimbabwe_lacuna | 0.230 | 0.229 | 0.355 | 0.354 | 0.198 | 0.294 | 0.300 |
| tanzania_oaf | 0.202 | 0.226 | 0.215 | 0.236 | 0.033 | 0.061 | 0.080 |
| zambia_oaf | 0.142 | 0.179 | 0.219 | 0.222 | 0.003 | 0.124 | 0.124 |
| rwanda_oaf | 0.085 | 0.157 | 0.107 | 0.161 | -0.003 | -0.007 | -0.005 |

R2 with the repaired inner folds and trees without early stop (run `new`):

| data_set | S0 | S0+ | S1 | S1+ | A1 | M | G |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.158 | 0.188 | 0.181 | 0.198 | 0.050 | 0.095 | 0.105 |
| malawi_oaf_2020 | 0.116 | 0.116 | 0.231 | 0.232 | 0.128 | 0.220 | 0.135 |
| malawi_2022 | 0.297 | 0.268 | 0.559 | 0.557 | 0.423 | 0.520 | 0.524 |
| malawi_2023 | -0.027 | -0.036 | 0.179 | 0.178 | 0.204 | 0.058 | 0.044 |
| zimbabwe_2024 | 0.184 | 0.187 | 0.289 | 0.286 | 0.191 | 0.193 | 0.174 |
| zimbabwe_lacuna | 0.228 | 0.227 | 0.347 | 0.347 | 0.197 | 0.297 | 0.300 |
| tanzania_oaf | 0.202 | 0.224 | 0.222 | 0.240 | 0.046 | 0.066 | 0.080 |
| zambia_oaf | 0.144 | 0.177 | 0.187 | 0.199 | 0.005 | 0.117 | 0.124 |
| rwanda_oaf | 0.087 | 0.155 | 0.103 | 0.158 | -0.002 | -0.015 | -0.005 |

New minus old:

| data_set | S0 | S0+ | S1 | S1+ | A1 | M | G |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.003 | -0.001 | 0.002 | -0.001 | 0.000 | -0.001 | -0.001 |
| malawi_oaf_2020 | 0.014 | 0.014 | -0.005 | -0.005 | -0.002 | -0.000 | 0.000 |
| malawi_2022 | 0.026 | -0.020 | 0.013 | 0.007 | 0.003 | 0.007 | 0.000 |
| malawi_2023 | 0.001 | -0.008 | 0.010 | 0.008 | -0.006 | -0.016 | 0.000 |
| zimbabwe_2024 | -0.006 | -0.006 | -0.005 | -0.005 | 0.006 | 0.000 | 0.000 |
| zimbabwe_lacuna | -0.002 | -0.001 | -0.009 | -0.007 | -0.001 | 0.002 | 0.000 |
| tanzania_oaf | -0.000 | -0.002 | 0.007 | 0.004 | 0.013 | 0.005 | 0.000 |
| zambia_oaf | 0.002 | -0.002 | -0.032 | -0.023 | 0.002 | -0.007 | 0.000 |
| rwanda_oaf | 0.002 | -0.002 | -0.004 | -0.003 | 0.002 | -0.008 | 0.000 |

The largest change of an RMSE of any model in any data set is 2.0 %.

Why: the inner folds choose the Ridge penalty and the stack weights. With the old folds a neighbour of each inner test field was in the inner training rows, so a model that copies neighbours looked better there than it is 2 km away. The single place arms R1 and D have no inner fold, so they do not move. The trees `G` move in Kenya only: the old stop rule worked only above 10,000 training rows.

## The question of RQ1: what do pictures add to a model that knows the place and the year?

`S0+` = nearest fields, district, region, season and the nearest fields of the same season (no picture). `S1+` = the same, plus Ridge on indices, Ridge on monthly bands and trees. Both are scored on the same fields, with the same re-draws of villages. `RMSE change %` below 0 = the pictures help; `low` and `high` = its 95 % interval; Holm over the nine data sets.

| data set | R2 S0+ | R2 S1+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.188 | 0.198 | -0.674 | -0.979 | -0.386 | 0.009 | 0.056 |
| malawi_oaf_2020 | 0.116 | 0.232 | -6.774 | -9.227 | -4.455 | 0.009 | 0.352 |
| malawi_2022 | 0.268 | 0.557 | -22.172 | -31.641 | -13.668 | 0.009 | 0.428 |
| malawi_2023 | -0.036 | 0.178 | -10.924 | -16.236 | -6.099 | 0.009 | 0.408 |
| zimbabwe_2024 | 0.187 | 0.286 | -6.268 | -8.660 | -3.912 | 0.009 | 0.244 |
| zimbabwe_lacuna | 0.227 | 0.347 | -8.064 | -11.414 | -4.136 | 0.009 | 0.376 |
| tanzania_oaf | 0.224 | 0.240 | -1.006 | -2.138 | -0.010 | 0.141 | 0.059 |
| zambia_oaf | 0.177 | 0.199 | -1.311 | -5.650 | 4.085 | 0.610 | 0.155 |
| rwanda_oaf | 0.155 | 0.158 | -0.169 | -0.543 | 0.153 | 0.610 | 0.024 |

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
| kenya_oaf | S1+ | 1,801 | 232 | 6,184 | 0.083 | 0.097 | 14,456 | 14,284 |
| kenya_oaf | A1 | 1,801 | 232 | 6,184 | 0.088 | 0.087 | 14,456 | 14,284 |
| kenya_oaf | M | 1,801 | 232 | 6,184 | 0.062 | 0.062 | 14,456 | 14,284 |
| kenya_oaf | G | 1,801 | 232 | 6,184 | 0.062 | 0.062 | 14,456 | 14,284 |
| zimbabwe_lacuna | S0+ | 261 | 15 | 303 | -0.012 | 0.011 | 1,544 | 1,532 |
| zimbabwe_lacuna | S1+ | 261 | 15 | 303 | 0.363 | 0.373 | 1,544 | 1,532 |
| zimbabwe_lacuna | A1 | 261 | 15 | 303 | 0.314 | 0.313 | 1,544 | 1,532 |
| zimbabwe_lacuna | M | 261 | 15 | 303 | 0.338 | 0.341 | 1,544 | 1,532 |
| zimbabwe_lacuna | G | 261 | 15 | 303 | 0.330 | 0.334 | 1,544 | 1,532 |

A limit for small data sets: each fit chooses its Ridge penalty inside its own rows. In Malawi 2023 the smallest of these fits has 37 rows, so the penalty is noisy there, the inner predictions of the picture models are weaker, and the stack can give the pictures too little weight. The bias is against the pictures, not for them.

## The leak tests

Three tests look for a label that reaches a model by a wrong path. Each sees another kind:

| Test | What it can see | What it cannot see |
|---|---|---|
| Shuffled yields (this piece) | the yield of a test field itself in its own prediction | a neighbour's yield: after the shuffle a neighbour says nothing |
| Yields outside the training rows changed (this piece, one fold; the tests, each fold of made-up data) | any use of a test yield or a gap yield | a rule that puts the wrong rows into the training rows |
| Distances (piece 2) | a training field within 2 km of a test field, outer and inner | what a fit does with its rows |

Shuffled yields: the yields of each data set were dealt at random to its fields, and the whole run was made again.

- Highest R2 of any model in any data set: 0.0072.
- Largest rank inside villages: 0.1759.
- Scores beyond the limit of chance: 0 of 114.

| data_set | R1 | D | M | G | S0+ | S1+ |
|---|---|---|---|---|---|---|
| kenya_oaf | -0.104 | -0.005 | -0.000 | -0.027 | -0.000 | -0.000 |
| malawi_oaf_2020 | -0.164 | -0.005 | -0.003 | -0.156 | -0.001 | -0.001 |
| malawi_2022 | -0.112 | - | -0.001 | -0.152 | -0.013 | -0.006 |
| malawi_2023 | -0.010 | - | -0.007 | -0.323 | -0.021 | -0.035 |
| zimbabwe_2024 | -0.079 | - | -0.002 | -0.143 | -0.001 | -0.001 |
| zimbabwe_lacuna | -0.098 | -0.016 | -0.001 | -0.150 | -0.000 | -0.000 |
| tanzania_oaf | -0.119 | -0.010 | -0.002 | -0.121 | -0.007 | -0.007 |
| zambia_oaf | -0.145 | -0.008 | -0.005 | -0.185 | -0.009 | -0.009 |
| rwanda_oaf | -0.078 | -0.124 | -0.004 | -0.194 | -0.004 | -0.005 |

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


## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 2 | "RISK: the shuffle test cannot detect a neighbour leak." | Fixed. A direct test on real data was added (change each yield outside the training rows of one fold: no prediction may move), and the receipt has a table of what each leak test can and cannot see. |
| 2 | "NOTE: `run_piece04_ladder.py:97-122` has its own copy of `paired_table`." | Fixed. The script uses the one of the package; Holm is also given for R2 and the rank. |
| 2 | "RISK: piece 4 fits the newer countries when the gate cannot be checked." | Fixed. "Not checked" leaves the newer countries out, unless the flag `--allow-unchecked-gate` is set. |
| 2 | "Another check that tests less than its name says: piece 4 line 224." | Fixed. The check compares with all open fields; since round 3 it also fails when a whole model or data set is missing. |
| 2 | "RISK, environment: a fatal native crash." | Guarded: each script limits the threads, and no two tree runs go at once. The crash was not seen again. |
| 2 | "The old code decided whether to use `D` from all rows of the data set, test rows included. The new code uses the training rows only, which is stricter." | Kept (the stricter rule). The old predictions still come back, so it moves no number. |
| 3 | "NOTE: some village-seasons span two folds (counted on the real data)." | Taken in part. The paper's score stays one rank over the whole village-season. The receipt now gives the rank a second time with such a village-season counted as two groups; the protocol page says it. Not taken: to centre per cell and fold in the main score, because that would change the paper's definition. |

Second author: 625 tests with piece 4 (place models, Ridge, trees, the stack, the ladder run and its leak rule).

## Made from

Pictures of this season: the data file (monthly_clearest: the clearest pass of each season month), 12 bands.

Code `e691ea3b48dc` (all files under `src/cropyield`), script `run_piece04_ladder.py` `61e7b23d8487`, data file `6cfc588697c6`, cleaning table: none. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
