# Receipt of piece 9: what a list from a model is good for

**Result: PASS (7 checks).**

- PASS: the predictions of pieces 4, 6 and 7 (run new) are there
- PASS: old numbers: each visit line of 22 Nov comes back (value and interval, to 1e-9)
- PASS: old numbers: the local-cut table of 22 Nov comes back (RMSE, interval, difference and p, to 1e-9)
- PASS: the yields beside the saved predictions are those of the open copy
- PASS: each list has one value for each open field of its data set
- PASS: a list with no order finds exactly what chance finds, at each share of visits
- PASS: each compared list has a value in each re-draw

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
| kenya_oaf | 0.200 | 0.442 | 0.440 | 0.440 | -0.003 [-0.013, +0.009] | 1.000 | -0.002 [-0.014, +0.010] | 1.000 |
| malawi_oaf_2020 | 0.200 | 0.371 | 0.424 | 0.420 | +0.053 [-0.003, +0.202] | 0.549 | +0.048 [-0.010, +0.222] | 0.792 |
| malawi_2022 | 0.200 | 0.492 | 0.554 | 0.566 | +0.063 [-0.049, +0.186] | 1.000 | +0.075 [-0.042, +0.204] | 1.000 |
| malawi_2023 | 0.200 | 0.187 | 0.390 | 0.341 | +0.203 [-0.001, +0.365] | 0.549 | +0.154 [-0.008, +0.362] | 0.594 |
| zimbabwe_2024 | 0.200 | 0.474 | 0.488 | 0.488 | +0.014 [-0.041, +0.066] | 1.000 | +0.014 [-0.034, +0.071] | 1.000 |
| zimbabwe_lacuna | 0.200 | 0.483 | 0.532 | 0.526 | +0.049 [-0.042, +0.129] | 1.000 | +0.044 [-0.054, +0.125] | 1.000 |
| tanzania_oaf | 0.200 | 0.408 | 0.443 | 0.465 | +0.035 [-0.016, +0.109] | 1.000 | +0.057 [-0.062, +0.142] | 1.000 |
| zambia_oaf | 0.200 | 0.382 | 0.473 | 0.498 | +0.092 [-0.025, +0.215] | 0.966 | +0.116 [-0.014, +0.220] | 0.812 |
| rwanda_oaf | 0.200 | 0.278 | 0.300 | 0.310 | +0.022 [-0.024, +0.068] | 1.000 | +0.032 [-0.046, +0.078] | 1.000 |

- `S1+` finds more weak fields than `S0+`, after Holm: in 0 of 9 data sets (none); fewer in 0.
- `S6+` finds more weak fields than `S0+`, after Holm: in 0 of 9 data sets (none); fewer in 0.
- `S6+` finds more weak fields than `S1+`, after Holm: in 0 of 9 data sets (none); fewer in 0.

### One list per village-season (five or more fields)

| data set | chance | S0+ | S1+ | S6+ | S1+ minus S0+ | p (Holm), S1+ | S6+ minus S0+ | p (Holm), S6+ |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.201 | 0.206 | 0.231 | 0.238 | +0.024 [+0.008, +0.041] | 0.049 | +0.031 [+0.014, +0.047] | 0.009 |
| malawi_oaf_2020 | 0.200 | 0.203 | 0.348 | 0.341 | +0.146 [+0.099, +0.192] | 0.009 | +0.138 [+0.086, +0.184] | 0.009 |
| malawi_2022 | 0.199 | 0.208 | 0.362 | 0.383 | +0.153 [+0.028, +0.267] | 0.090 | +0.175 [+0.045, +0.288] | 0.048 |
| malawi_2023 | 0.216 | 0.174 | 0.438 | 0.438 | +0.264 [+0.071, +0.487] | 0.049 | +0.264 [+0.071, +0.487] | 0.048 |
| zimbabwe_2024 | 0.197 | 0.186 | 0.227 | 0.233 | +0.041 [-0.013, +0.101] | 0.414 | +0.047 [-0.014, +0.112] | 0.420 |
| zimbabwe_lacuna | 0.200 | 0.192 | 0.348 | 0.341 | +0.157 [+0.101, +0.220] | 0.009 | +0.149 [+0.099, +0.204] | 0.009 |
| tanzania_oaf | 0.202 | 0.199 | 0.246 | 0.247 | +0.047 [+0.001, +0.096] | 0.192 | +0.048 [+0.000, +0.102] | 0.200 |
| zambia_oaf | 0.199 | 0.243 | 0.308 | 0.320 | +0.065 [-0.047, +0.170] | 0.540 | +0.077 [-0.030, +0.177] | 0.420 |
| rwanda_oaf | 0.201 | 0.241 | 0.239 | 0.239 | -0.002 [-0.054, +0.073] | 0.927 | -0.002 [-0.058, +0.069] | 0.886 |

- `S1+` finds more weak fields than `S0+`, after Holm: in 4 of 9 data sets (kenya_oaf, malawi_oaf_2020, malawi_2023, zimbabwe_lacuna); fewer in 0.
- `S6+` finds more weak fields than `S0+`, after Holm: in 5 of 9 data sets (kenya_oaf, malawi_oaf_2020, malawi_2022, malawi_2023, zimbabwe_lacuna); fewer in 0.
- `S6+` finds more weak fields than `S1+`, after Holm: in 0 of 9 data sets (none); fewer in 0.

## 2 Visits in a held-out country

The model has seen no field of the country. `GL` = a head on tonnes on the vector of Galileo. `GLc` = a head on differences inside villages (it has no level between villages, so its list for the whole area is weak by design). A picture list is compared with each list that has no picture (terrain, soil, weather, flags, position inside the village, all of them, and no order). It has to beat every one. `best control` = the list with no picture that finds most.

### One list for the whole area

| data set | chance | best control | A1 | M | GL | GLc | GL beats every control | GLc beats every control |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.200 | TR 0.363 | 0.304 | 0.262 | 0.224 | 0.212 | NO | NO |
| malawi_oaf_2020 | 0.200 | NP 0.308 | 0.291 | 0.284 | 0.299 | 0.291 | NO | NO |
| malawi_2022 | 0.200 | NPG 0.482 | 0.313 | 0.205 | 0.253 | 0.157 | NO | NO |
| malawi_2023 | 0.200 | TR 0.244 | 0.268 | 0.220 | 0.220 | 0.390 | NO | NO |
| zimbabwe_2024 | 0.200 | SO 0.279 | 0.251 | 0.221 | 0.263 | 0.207 | NO | NO |
| zimbabwe_lacuna | 0.200 | TR 0.448 | 0.419 | 0.387 | 0.375 | 0.180 | NO | NO |
| tanzania_oaf | 0.200 | SO 0.312 | 0.237 | 0.244 | 0.196 | 0.184 | NO | NO |
| zambia_oaf | 0.200 | W 0.454 | 0.246 | 0.329 | 0.309 | 0.348 | NO | NO |
| rwanda_oaf | 0.200 | W 0.340 | 0.240 | 0.285 | 0.180 | 0.225 | NO | NO |

- `A1` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).
- `M` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).
- `GL` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).
- `GLc` finds more weak fields than every list with no picture, after Holm: in 0 of 9 data sets (none).

### One list per village-season (five or more fields)

| data set | chance | best control | A1 | M | GL | GLc | GL beats every control | GLc beats every control |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.201 | GEO 0.209 | 0.242 | 0.225 | 0.228 | 0.236 | NO | NO |
| malawi_oaf_2020 | 0.200 | NPG 0.239 | 0.290 | 0.261 | 0.293 | 0.330 | NO | NO |
| malawi_2022 | 0.199 | TR 0.277 | 0.255 | 0.340 | 0.255 | 0.383 | NO | NO |
| malawi_2023 | 0.216 | FLc 0.297 | 0.292 | 0.333 | 0.375 | 0.396 | NO | NO |
| zimbabwe_2024 | 0.197 | NPc 0.241 | 0.201 | 0.233 | 0.210 | 0.284 | NO | NO |
| zimbabwe_lacuna | 0.200 | FLc 0.242 | 0.341 | 0.282 | 0.303 | 0.355 | NO | yes |
| tanzania_oaf | 0.202 | GEO 0.229 | 0.266 | 0.208 | 0.214 | 0.228 | NO | NO |
| zambia_oaf | 0.199 | FL 0.222 | 0.228 | 0.299 | 0.260 | 0.326 | NO | NO |
| rwanda_oaf | 0.201 | TR 0.286 | 0.254 | 0.259 | 0.190 | 0.223 | NO | NO |

- `A1` finds more weak fields than every list with no picture, after Holm: in 2 of 9 data sets (kenya_oaf, zimbabwe_lacuna).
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
| in a country (unseen villages) | whole | S1+ | 0.264 | 0.449 | 0.599 | 0.712 | 0.798 |
| in a country (unseen villages) | whole | S6+ | 0.256 | 0.451 | 0.603 | 0.710 | 0.795 |
| in a country (unseen villages) | inside | chance | 0.112 | 0.201 | 0.302 | 0.396 | 0.514 |
| in a country (unseen villages) | inside | S0+ | 0.114 | 0.206 | 0.301 | 0.391 | 0.506 |
| in a country (unseen villages) | inside | S1+ | 0.191 | 0.305 | 0.420 | 0.517 | 0.625 |
| in a country (unseen villages) | inside | S6+ | 0.185 | 0.309 | 0.428 | 0.532 | 0.636 |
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
| A1 | 5 | 9 | 2 | 3 |
| A1 | 10 | 9 | 1 | 2 |
| GL | 1 | 9 | 1 | 2 |
| GL | 2 | 9 | 1 | 2 |
| GL | 5 | 9 | 1 | 2 |
| GL | 10 | 9 | 2 | 2 |
| GLc | 1 | 9 | 5 | 0 |
| GLc | 2 | 9 | 6 | 0 |
| GLc | 5 | 9 | 4 | 0 |
| GLc | 10 | 9 | 3 | 0 |
| M | 1 | 9 | 1 | 3 |
| M | 2 | 9 | 1 | 3 |
| M | 5 | 9 | 1 | 3 |
| M | 10 | 9 | 1 | 4 |

A head on differences (`GLc`) has no level. With the shift it gets the level from the cuts and gives the order from the picture.

Old result (22 Nov, `GL` with two cuts, old inner folds): the shifted model was better in 1 of 9 data sets, the mean of the cuts in 2.

## How to read it

- A list for the whole area can be good because the model knows the weak villages. That is place, not the single field.
- A list per village-season shows if the model can tell neighbours apart. This is the hard part.
- The tests use one share of visits: a fifth, the share of the old test of 22 Nov. This piece has no frozen plan of its own. The other shares are for the eye.
- Village-seasons with fields in two folds (a list of such a village-season holds predictions of two fits): kenya_oaf 232 of 1,801; zimbabwe_lacuna 15 of 261.
- These lists are made on folds 1 to 4. Nothing here is a confirmed result: fold 0 is not touched.
