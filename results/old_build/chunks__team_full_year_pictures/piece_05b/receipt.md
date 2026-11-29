# Receipt of piece 05b: the distance curve (a wider gap around the test fields)

**Result: PASS (7 checks).**

- PASS: each point scores each open field of its data set (the fields of the village split)
- PASS: each planned point was made, or the table says why not
- PASS: no kept training field is nearer to a test field than the gap
- PASS: each control has as many training fields as its gap keeps
- PASS: RMSE and R2 of each model have a value in each re-draw
- PASS: real data (zambia_oaf, fold 3, gap 5 km): no prediction moves when a yield outside its training rows changes
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)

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
| kenya_oaf | 0.200 | 0.171 | 0.195 | 0.081 | 0.124 | - | - |
| malawi_oaf_2020 | 0.211 | 0.190 | 0.196 | 0.101 | 0.168 | - | - |
| malawi_2022 | 0.505 | 0.508 | 0.507 | 0.460 | 0.484 | - | - |
| malawi_2023 | 0.160 | - | - | - | - | - | - |
| zimbabwe_2024 | 0.277 | 0.228 | 0.260 | 0.143 | 0.214 | 0.092 | 0.171 |
| zimbabwe_lacuna | 0.328 | 0.325 | 0.330 | 0.294 | 0.312 | 0.109 | 0.293 |
| tanzania_oaf | 0.250 | 0.206 | 0.248 | 0.138 | 0.229 | - | - |
| zambia_oaf | 0.226 | 0.207 | 0.216 | 0.078 | 0.143 | - | - |
| rwanda_oaf | 0.146 | 0.122 | 0.122 | -0.072 | 0.031 | - | - |

## What the distance costs: the gap against its control of the same size

RMSE change in per cent with its 95 % interval; above 0 = the gap is worse than the control. The same fields and the same re-draws of villages for both. p without Holm: this table is a description.

| data set | gap km | S0+: RMSE change % | p | S1+: RMSE change % | p  |
|---|---|---|---|---|---|
| kenya_oaf | 5 | +1.9 [+1.2, +2.5] | 0.001 | +1.5 [+0.8, +2.1] | 0.001 |
| kenya_oaf | 10 | +3.4 [+1.9, +5.2] | 0.001 | +2.4 [+1.0, +3.9] | 0.002 |
| malawi_2022 | 5 | -4.8 [-9.5, -0.7] | 0.016 | -0.1 [-3.0, +2.7] | 0.959 |
| malawi_2022 | 10 | -0.5 [-5.3, +4.4] | 0.819 | +2.3 [-3.7, +8.9] | 0.439 |
| malawi_oaf_2020 | 5 | +0.1 [-0.6, +0.8] | 0.952 | +0.4 [-1.0, +1.8] | 0.594 |
| malawi_oaf_2020 | 10 | +7.8 [-0.1, +16.1] | 0.061 | +4.0 [-0.9, +9.2] | 0.160 |
| rwanda_oaf | 5 | +0.3 [-2.2, +3.1] | 0.828 | -0.1 [-2.7, +2.8] | 0.976 |
| rwanda_oaf | 10 | +5.0 [+0.6, +9.4] | 0.028 | +5.2 [+0.9, +9.6] | 0.023 |
| tanzania_oaf | 5 | +2.8 [-0.1, +6.1] | 0.062 | +2.7 [-0.2, +6.0] | 0.069 |
| tanzania_oaf | 10 | +4.3 [+0.4, +8.6] | 0.032 | +5.7 [+1.3, +11.0] | 0.007 |
| zambia_oaf | 5 | +1.4 [-0.8, +3.4] | 0.201 | +0.6 [-2.1, +3.2] | 0.716 |
| zambia_oaf | 10 | +3.5 [-1.3, +8.9] | 0.167 | +3.7 [-1.3, +8.9] | 0.156 |
| zimbabwe_2024 | 5 | +0.9 [-1.4, +4.0] | 0.577 | +2.1 [-0.0, +4.6] | 0.055 |
| zimbabwe_2024 | 10 | +4.9 [+1.8, +8.0] | 0.003 | +4.4 [+1.9, +6.9] | 0.002 |
| zimbabwe_2024 | 20 | +7.0 [+4.0, +10.2] | 0.001 | +4.6 [+1.8, +7.6] | 0.002 |
| zimbabwe_lacuna | 5 | -0.3 [-3.4, +2.3] | 0.893 | +0.4 [-1.8, +2.3] | 0.682 |
| zimbabwe_lacuna | 10 | +0.7 [-3.6, +5.2] | 0.735 | +1.3 [-3.0, +5.2] | 0.528 |
| zimbabwe_lacuna | 20 | +11.4 [+5.1, +18.6] | 0.001 | +12.3 [+7.8, +17.0] | 0.001 |

## What the pictures add at each gap: `S1+` against `S0+`

Below 0 = the pictures help. Holm over the nine data sets of one gap.

| data set | gap km | RMSE change % | low | high | p (Holm) |
|---|---|---|---|---|---|
| kenya_oaf | 2 | -0.791 | -1.105 | -0.479 | 0.009 |
| kenya_oaf | 5 | -0.966 | -1.285 | -0.645 | 0.009 |
| kenya_oaf | 10 | -0.715 | -1.301 | -0.231 | 0.010 |
| malawi_oaf_2020 | 2 | -5.558 | -7.697 | -3.791 | 0.009 |
| malawi_oaf_2020 | 5 | -4.670 | -6.547 | -2.532 | 0.009 |
| malawi_oaf_2020 | 10 | -7.819 | -13.643 | -3.242 | 0.009 |
| malawi_2022 | 2 | -17.739 | -26.271 | -10.000 | 0.009 |
| malawi_2022 | 5 | -13.040 | -19.444 | -6.631 | 0.009 |
| malawi_2022 | 10 | -11.224 | -17.648 | -4.297 | 0.009 |
| malawi_2023 | 2 | -9.943 | -14.595 | -5.968 | 0.009 |
| zimbabwe_2024 | 2 | -5.671 | -7.727 | -3.551 | 0.009 |
| zimbabwe_2024 | 5 | -5.035 | -6.948 | -3.128 | 0.009 |
| zimbabwe_2024 | 10 | -6.557 | -8.699 | -4.398 | 0.009 |
| zimbabwe_2024 | 20 | -6.088 | -8.303 | -4.020 | 0.009 |
| zimbabwe_lacuna | 2 | -6.709 | -9.742 | -3.434 | 0.009 |
| zimbabwe_lacuna | 5 | -6.573 | -9.360 | -3.569 | 0.009 |
| zimbabwe_lacuna | 10 | -5.715 | -8.640 | -2.848 | 0.009 |
| zimbabwe_lacuna | 20 | -6.520 | -9.591 | -3.264 | 0.009 |
| tanzania_oaf | 2 | -1.665 | -3.207 | -0.245 | 0.069 |
| tanzania_oaf | 5 | -1.255 | -2.862 | 0.384 | 0.360 |
| tanzania_oaf | 10 | 0.289 | -2.185 | 2.971 | 1.000 |
| zambia_oaf | 2 | -3.019 | -6.084 | 0.054 | 0.112 |
| zambia_oaf | 5 | -3.714 | -7.242 | -0.638 | 0.040 |
| zambia_oaf | 10 | -1.121 | -2.344 | -0.154 | 0.048 |
| rwanda_oaf | 2 | 0.512 | -0.063 | 1.210 | 0.112 |
| rwanda_oaf | 5 | 0.217 | -0.101 | 0.580 | 0.368 |
| rwanda_oaf | 10 | 0.780 | 0.197 | 1.462 | 0.028 |

## The leak test: shuffled yields

The yields of each data set were dealt at random to its fields, and each point and each control was fitted again. No model can have skill then.

- Highest R2 of any model at any point: 0.0013.
- Largest rank inside villages: 0.0943.
- Scores beyond the limit of chance: 0 of 108.

## How to read it

- If the place model loses more to the distance than the stack with pictures, the pictures hold a part of the skill when the neighbours are gone.
- A point with few training fields is noisy: look at the interval, and at the number in the smallest fold.
- The inner folds (for the penalty and the stack weights) keep their frozen 2 km gap. They are not widened: a model is tuned for 2 km and tested farther away. That is a part of what the distance costs.

## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 4 | "Wider gap: only training rows go, and the test rows do not change; the "nearest kept field >= gap" check is real. The inner folds keep the 2 km gap, and the receipt says so." | Nothing to do. |
| 4 | "Size control: a seeded random draw of the same number of training rows. It is a fair control for size, and the paired test uses the same fields and the same re-draws." | Nothing to do. |

Second author: 40 tests of the extra steps (the wider gap, the size control, custom folds and their leak rule).

## Made from

Pictures of this season: the cleaning table team_full_year_pictures.parquet, 10 bands, 12 calendar months of the season year (month 1 = January; the data file has months of the season) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run. 36,938 clear season months of the data file, on 12,111 fields, lie in another calendar year (the start of a season that begins in the year before): the cleaning table has no month for them, and it has the months after the harvest. So "the peak of the season" of a model on indices is here the peak of the calendar year.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece05b_distance.py` `7ec31d3f1251`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
