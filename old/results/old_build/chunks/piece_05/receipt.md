# Receipt of piece 5: the steps of RQ1 (random, unseen villages, unseen regions)

**Result: PASS (4 checks).**

- PASS: each step scores all open fields of each data set (the same fields in each step)
- PASS: RMSE, R2 and the split of each model have a value in each re-draw
- PASS: the distance to the training fields is known for each step
- PASS: the country step: the heads of piece 6 (run new) are there, for each open field

## What this piece does

- It runs the models of piece 4 on two more splits: a random split (a diagnostic: neighbours are in the training rows) and unseen regions (whole districts or blocks are held out, with the 2 km gap).
- For each step it compares the stack with pictures against the place model that knows the year, on the same fields.
- The country step uses other models (one model for all countries): it has its own section.

## The steps

`S0+` = the place model that knows the year. `S1+` = the same with the simple picture models. `RMSE change %` = the stack with pictures against the place model: below 0 = the pictures help. `low` and `high` = its 95 % interval. Holm over the nine data sets of a step.

| data_set | step | km to training | R2 S0+ | R2 S1+ | RMSE change % | low | high | p (Holm) |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | random | 0.107 | 0.249 | 0.256 | -0.496 | -0.732 | -0.256 | 0.009 |
| kenya_oaf | village | 3.502 | 0.188 | 0.198 | -0.674 | -0.979 | -0.386 | 0.009 |
| kenya_oaf | region | 6.186 | 0.059 | 0.094 | -1.899 | -2.391 | -1.470 | 0.009 |
| malawi_oaf_2020 | random | 0.208 | 0.134 | 0.267 | -8.010 | -10.980 | -5.779 | 0.009 |
| malawi_oaf_2020 | village | 5.800 | 0.116 | 0.232 | -6.774 | -9.227 | -4.455 | 0.009 |
| malawi_oaf_2020 | region | 21.289 | -0.084 | 0.168 | -12.398 | -17.376 | -7.763 | 0.009 |
| malawi_2022 | random | 0.207 | 0.462 | 0.579 | -11.475 | -19.330 | -4.100 | 0.012 |
| malawi_2022 | village | 4.713 | 0.268 | 0.557 | -22.172 | -31.641 | -13.668 | 0.009 |
| malawi_2022 | region | 12.115 | 0.222 | 0.525 | -21.907 | -28.147 | -15.721 | 0.009 |
| malawi_2023 | random | 0.287 | 0.012 | 0.218 | -11.028 | -16.630 | -5.926 | 0.009 |
| malawi_2023 | village | 4.961 | -0.036 | 0.178 | -10.924 | -16.236 | -6.099 | 0.009 |
| malawi_2023 | region | 9.434 | -0.098 | 0.125 | -10.754 | -16.981 | -5.097 | 0.009 |
| zimbabwe_2024 | random | 1.301 | 0.269 | 0.352 | -5.862 | -8.089 | -3.797 | 0.009 |
| zimbabwe_2024 | village | 4.424 | 0.187 | 0.286 | -6.268 | -8.660 | -3.912 | 0.009 |
| zimbabwe_2024 | region | 45.078 | -0.008 | 0.153 | -8.320 | -10.324 | -6.390 | 0.009 |
| zimbabwe_lacuna | random | 0.443 | 0.379 | 0.478 | -8.365 | -11.868 | -4.479 | 0.009 |
| zimbabwe_lacuna | village | 6.110 | 0.227 | 0.347 | -8.064 | -11.414 | -4.136 | 0.009 |
| zimbabwe_lacuna | region | 39.162 | -0.138 | 0.198 | -16.085 | -20.316 | -11.577 | 0.009 |
| tanzania_oaf | random | 0.021 | 0.378 | 0.393 | -1.200 | -2.545 | -0.080 | 0.086 |
| tanzania_oaf | village | 5.080 | 0.224 | 0.240 | -1.006 | -2.138 | -0.010 | 0.141 |
| tanzania_oaf | region | 21.349 | -0.211 | -0.185 | -1.083 | -2.750 | 0.533 | 0.380 |
| zambia_oaf | random | 0.406 | 0.231 | 0.299 | -4.563 | -6.633 | -2.288 | 0.009 |
| zambia_oaf | village | 4.436 | 0.177 | 0.199 | -1.311 | -5.650 | 4.085 | 0.610 |
| zambia_oaf | region | 28.674 | 0.118 | 0.083 | 1.966 | -0.588 | 4.852 | 0.372 |
| rwanda_oaf | random | 0.491 | 0.232 | 0.231 | 0.035 | -0.563 | 0.641 | 0.902 |
| rwanda_oaf | village | 4.461 | 0.155 | 0.158 | -0.169 | -0.543 | 0.153 | 0.610 |
| rwanda_oaf | region | 9.530 | 0.037 | 0.043 | -0.323 | -0.943 | 0.244 | 0.380 |

## The country step

A whole country is held out. No field of it trains. `R0` = the mean yield of the training countries: the model with no picture has no neighbour and no district in a new country. `A1`, `M`, `GL` = Ridge heads on tonnes on the season indices, the monthly bands and the Galileo vector, trained on the other countries (piece 6). There is no stack at this step. `bias` = prediction minus truth, t/ha. `RMSE change %` = `M` against `R0`; Holm over the nine data sets.

| data set | km to training | R2 R0 | R2 A1 | R2 M | R2 GL | bias M | RMSE change %, M | low | high | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 146.848 | -0.148 | -0.018 | -0.147 | -0.629 | -0.373 | -0.046 | -1.195 | 1.032 | 0.966 |
| malawi_oaf_2020 | 303.124 | -0.171 | -0.062 | -0.287 | -0.057 | 0.643 | 4.835 | 0.686 | 9.260 | 0.110 |
| malawi_2022 | 315.174 | -0.003 | 0.155 | -0.072 | 0.053 | 0.011 | 3.393 | -0.500 | 7.435 | 0.428 |
| malawi_2023 | 389.664 | -0.022 | 0.046 | -0.094 | -0.176 | 0.112 | 3.452 | -3.111 | 9.928 | 0.648 |
| zimbabwe_2024 | 405.331 | -5.007 | -3.241 | -2.702 | -3.207 | 1.627 | -21.500 | -22.906 | -20.045 | 0.009 |
| zimbabwe_lacuna | 484.163 | -0.000 | 0.113 | 0.114 | 0.159 | -0.289 | -5.874 | -9.095 | -2.931 | 0.009 |
| tanzania_oaf | 273.728 | -0.061 | -0.074 | -0.166 | -0.318 | -0.663 | 4.820 | 0.935 | 8.994 | 0.096 |
| zambia_oaf | 236.889 | -0.000 | -0.060 | -0.069 | -0.027 | -0.409 | 3.382 | -1.092 | 8.113 | 0.428 |
| rwanda_oaf | 106.468 | -0.109 | -0.136 | -0.169 | -0.606 | -0.939 | 2.680 | 0.779 | 4.460 | 0.049 |

A picture head lowers the RMSE against the mean of the other countries, after Holm: `A1` in 5 of 9 data sets, `M` in 2 of 9 data sets, `GL` in 2 of 9 data sets.

Read it with care: an R2 below 0 means that the level is wrong in the new country. The rank inside villages in a new country is the subject of piece 6.

## The mean over the data sets

A mean over nine data sets of very different size is a summary for the eye, not a test.

| split_type | km | r2_place | r2_pictures | rmse_change_percent | data_sets_where_pictures_help |
|---|---|---|---|---|---|
| random | 0.287 | 0.261 | 0.342 | -5.663 | 7 |
| village | 4.713 | 0.167 | 0.266 | -6.374 | 6 |
| region | 21.289 | -0.012 | 0.134 | -7.867 | 6 |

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
