# Receipt of piece 05b: the distance curve (a wider gap around the test fields)

**Result: PASS (6 checks).**

- PASS: each point scores each open field of its data set (the fields of the village split)
- PASS: each planned point was made, or the table says why not
- PASS: no kept training field is nearer to a test field than the gap
- PASS: each control has as many training fields as its gap keeps
- PASS: RMSE and R2 of each model have a value in each re-draw
- PASS: real data (zambia_oaf, fold 3, gap 5 km): no prediction moves when a yield outside its training rows changes

## What this part does

- It is the village split of piece 4 with a wider gap: each training field nearer than 5, 10 or 20 km to a test field leaves the fit. The test fields do not change.
- A wider gap leaves fewer training fields. So each point has a control with the same number of training fields, taken at random from the village split. The gap against its control shows what the DISTANCE costs; the control against the 2 km point shows what the smaller training set costs.
- A point is made only when each of the four folds keeps 100 training fields.
- There is no old number: this curve was never made before.

## How many training fields a gap keeps

Per cent of the training fields of the village split, and the number in the smallest fold:

| data set | 5 km: kept % | 10 km: kept % | 20 km: kept % | 5 km: smallest fold | 10 km: smallest fold | 20 km: smallest fold |
|---|---|---|---|---|---|---|
| kenya_oaf | 47.4 | 8.7 | 1.1 | 3,966 | 547 | 22 |
| malawi_oaf_2020 | 86.3 | 49.6 | 4.9 | 879 | 400 | 1 |
| malawi_2022 | 77.4 | 48.0 | 13.9 | 211 | 120 | 25 |
| malawi_2023 | 76.2 | 42.3 | 3.7 | 93 | 42 | 0 |
| zimbabwe_2024 | 71.9 | 39.6 | 15.2 | 985 | 490 | 191 |
| zimbabwe_lacuna | 81.6 | 55.9 | 33.9 | 960 | 635 | 347 |
| tanzania_oaf | 80.2 | 43.9 | 12.5 | 905 | 451 | 58 |
| zambia_oaf | 73.0 | 26.4 | 3.1 | 513 | 118 | 0 |
| rwanda_oaf | 74.2 | 32.5 | 3.6 | 518 | 175 | 7 |

## R2 of the place model that knows the year (`S0+`)

A dash = the point was not made (too few training fields).

| data set | 2 km | 5 km | same size as 5 km | 10 km | same size as 10 km | 20 km | same size as 20 km |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.188 | 0.155 | 0.186 | 0.068 | 0.128 | - | - |
| malawi_oaf_2020 | 0.116 | 0.109 | 0.110 | -0.058 | 0.089 | - | - |
| malawi_2022 | 0.268 | 0.350 | 0.283 | 0.315 | 0.308 | - | - |
| malawi_2023 | -0.036 | - | - | - | - | - | - |
| zimbabwe_2024 | 0.187 | 0.144 | 0.159 | 0.019 | 0.109 | -0.030 | 0.101 |
| zimbabwe_lacuna | 0.227 | 0.226 | 0.221 | 0.206 | 0.217 | -0.020 | 0.179 |
| tanzania_oaf | 0.224 | 0.186 | 0.230 | 0.143 | 0.213 | - | - |
| zambia_oaf | 0.177 | 0.145 | 0.168 | 0.057 | 0.120 | - | - |
| rwanda_oaf | 0.155 | 0.126 | 0.131 | -0.055 | 0.042 | - | - |

## R2 of the stack with pictures (`S1+`)

| data set | 2 km | 5 km | same size as 5 km | 10 km | same size as 10 km | 20 km | same size as 20 km |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.198 | 0.169 | 0.195 | 0.086 | 0.138 | - | - |
| malawi_oaf_2020 | 0.232 | 0.217 | 0.237 | 0.117 | 0.201 | - | - |
| malawi_2022 | 0.557 | 0.535 | 0.547 | 0.496 | 0.484 | - | - |
| malawi_2023 | 0.178 | - | - | - | - | - | - |
| zimbabwe_2024 | 0.286 | 0.243 | 0.263 | 0.162 | 0.224 | 0.098 | 0.187 |
| zimbabwe_lacuna | 0.347 | 0.340 | 0.348 | 0.301 | 0.332 | 0.135 | 0.306 |
| tanzania_oaf | 0.240 | 0.199 | 0.245 | 0.130 | 0.213 | - | - |
| zambia_oaf | 0.199 | 0.207 | 0.163 | 0.080 | 0.142 | - | - |
| rwanda_oaf | 0.158 | 0.126 | 0.134 | -0.063 | 0.044 | - | - |

## What the distance costs: the gap against its control of the same size

RMSE change in per cent with its 95 % interval; above 0 = the gap is worse than the control. The same fields and the same re-draws of villages for both. p without Holm: this table is a description.

| data set | gap km | S0+: RMSE change % | p | S1+: RMSE change % | p  |
|---|---|---|---|---|---|
| kenya_oaf | 5 | +1.9 [+1.2, +2.5] | 0.001 | +1.6 [+0.9, +2.2] | 0.001 |
| kenya_oaf | 10 | +3.4 [+1.9, +5.2] | 0.001 | +3.0 [+1.6, +4.5] | 0.001 |
| malawi_2022 | 5 | -4.8 [-9.5, -0.7] | 0.016 | +1.3 [-3.1, +5.2] | 0.537 |
| malawi_2022 | 10 | -0.5 [-5.3, +4.4] | 0.819 | -1.2 [-7.2, +5.1] | 0.705 |
| malawi_oaf_2020 | 5 | +0.1 [-0.6, +0.8] | 0.952 | +1.3 [-0.2, +3.0] | 0.087 |
| malawi_oaf_2020 | 10 | +7.8 [-0.1, +16.1] | 0.061 | +5.1 [+0.4, +9.9] | 0.026 |
| rwanda_oaf | 5 | +0.3 [-2.2, +3.1] | 0.828 | +0.5 [-2.1, +3.3] | 0.713 |
| rwanda_oaf | 10 | +5.0 [+0.6, +9.4] | 0.028 | +5.4 [+1.2, +9.8] | 0.012 |
| tanzania_oaf | 5 | +2.8 [-0.1, +6.1] | 0.062 | +3.0 [+0.1, +6.3] | 0.043 |
| tanzania_oaf | 10 | +4.3 [+0.4, +8.6] | 0.032 | +5.1 [-0.2, +11.2] | 0.056 |
| zambia_oaf | 5 | +1.4 [-0.8, +3.4] | 0.201 | -2.7 [-7.5, +1.2] | 0.248 |
| zambia_oaf | 10 | +3.5 [-1.3, +8.9] | 0.167 | +3.5 [-0.8, +7.8] | 0.125 |
| zimbabwe_2024 | 5 | +0.9 [-1.4, +4.0] | 0.577 | +1.3 [-0.8, +4.0] | 0.277 |
| zimbabwe_2024 | 10 | +4.9 [+1.8, +8.0] | 0.003 | +3.9 [+1.1, +6.8] | 0.006 |
| zimbabwe_2024 | 20 | +7.0 [+4.0, +10.2] | 0.001 | +5.3 [+2.7, +8.2] | 0.001 |
| zimbabwe_lacuna | 5 | -0.3 [-3.4, +2.3] | 0.893 | +0.6 [-1.4, +2.5] | 0.519 |
| zimbabwe_lacuna | 10 | +0.7 [-3.6, +5.2] | 0.735 | +2.3 [-1.5, +5.8] | 0.240 |
| zimbabwe_lacuna | 20 | +11.4 [+5.1, +18.6] | 0.001 | +11.6 [+6.9, +16.2] | 0.001 |

## What the pictures add at each gap: `S1+` against `S0+`

Below 0 = the pictures help. Holm over the nine data sets of one gap.

| data set | gap km | RMSE change % | low | high | p (Holm) |
|---|---|---|---|---|---|
| kenya_oaf | 2 | -0.674 | -0.979 | -0.386 | 0.009 |
| kenya_oaf | 5 | -0.829 | -1.146 | -0.521 | 0.009 |
| kenya_oaf | 10 | -0.954 | -1.433 | -0.602 | 0.009 |
| malawi_oaf_2020 | 2 | -6.774 | -9.227 | -4.455 | 0.009 |
| malawi_oaf_2020 | 5 | -6.256 | -8.650 | -3.624 | 0.009 |
| malawi_oaf_2020 | 10 | -8.653 | -14.727 | -3.637 | 0.009 |
| malawi_2022 | 2 | -22.172 | -31.641 | -13.668 | 0.009 |
| malawi_2022 | 5 | -15.453 | -23.091 | -8.058 | 0.009 |
| malawi_2022 | 10 | -14.267 | -21.854 | -7.090 | 0.009 |
| malawi_2023 | 2 | -10.924 | -16.236 | -6.099 | 0.009 |
| zimbabwe_2024 | 2 | -6.268 | -8.660 | -3.912 | 0.009 |
| zimbabwe_2024 | 5 | -5.951 | -8.105 | -3.724 | 0.009 |
| zimbabwe_2024 | 10 | -7.588 | -9.711 | -5.521 | 0.009 |
| zimbabwe_2024 | 20 | -6.406 | -8.589 | -4.434 | 0.009 |
| zimbabwe_lacuna | 2 | -8.064 | -11.414 | -4.136 | 0.009 |
| zimbabwe_lacuna | 5 | -7.643 | -10.692 | -4.051 | 0.009 |
| zimbabwe_lacuna | 10 | -6.188 | -9.621 | -2.787 | 0.010 |
| zimbabwe_lacuna | 20 | -7.928 | -11.287 | -4.501 | 0.009 |
| tanzania_oaf | 2 | -1.006 | -2.138 | -0.010 | 0.141 |
| tanzania_oaf | 5 | -0.804 | -2.008 | 0.358 | 0.486 |
| tanzania_oaf | 10 | 0.760 | -2.089 | 4.192 | 1.000 |
| zambia_oaf | 2 | -1.311 | -5.650 | 4.085 | 0.610 |
| zambia_oaf | 5 | -3.721 | -6.060 | -1.456 | 0.016 |
| zambia_oaf | 10 | -1.237 | -2.534 | -0.146 | 0.112 |
| rwanda_oaf | 2 | -0.169 | -0.543 | 0.153 | 0.610 |
| rwanda_oaf | 5 | 0.029 | -0.499 | 0.571 | 1.000 |
| rwanda_oaf | 10 | 0.336 | -0.407 | 1.186 | 1.000 |

## How to read it

- If the place model loses more to the distance than the stack with pictures, the pictures hold a part of the skill when the neighbours are gone.
- A point with few training fields is noisy: look at the interval, and at the number in the smallest fold.
- The inner folds (for the penalty and the stack weights) keep their frozen 2 km gap. They are not widened: a model is tuned for 2 km and tested farther away. That is a part of what the distance costs.
