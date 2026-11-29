# Receipt of piece 6: three targets times three inputs, held-out country and inside a country

**Result: INCOMPLETE: 1 of 7 checks did NOT RUN (the others passed).**

- PASS: the plan has the hash that was recorded before the first fit with the repaired rules
- NOT RUN: old rules: the saved predictions of 22 Nov come back (the run `old` was not asked for)
- PASS: each model predicts each open field of its data set once, in each run and setting
- PASS: each picture head has a rank in each re-draw
- PASS: real data (held-out RWA): no prediction moves when a held-out yield changes
- PASS: real data (malawi_2023, village fold 2): no prediction moves when a yield outside its training rows changes
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)

**WARNING: this piece mixes two sets of pictures.** The cleaning table `team_full_year_pictures.parquet` brings other pictures than the data file (compared on the calendar months of the season year: 2,390,567 values differ, 170,610 months are only in the cleaning table, 92 only in the data file; 36,938 more clear season months of the data file lie in another calendar year and have no month in the cleaning table), and the Galileo vectors and the picture facts of the controls (dates, cloud, clear months) come from the pictures of the data file. Its numbers are for a first look only (flag `--old-pictures`).

The plan of this piece was fixed before its first fit: `docs/protocol/PIECE_6_PLAN.md`; its SHA-256 `5b070cca728079e3...` was recorded at 2026-11-25T09:02:46+00:00 (`PIECE_6_PLAN.recorded.json`), before the first fit with the repaired rules. Nothing is committed yet, so the record rests on the files of this branch. Folds 1 to 4 were seen before, so this is no confirmation: see the plan.

## What this piece does

- One Ridge head learns one of three targets (tonnes, z-score, difference inside villages) from one of three inputs (season indices, monthly bands, the Galileo vector).
- It is tested where the country was never seen (six countries held out in turn), and inside each country on the village folds.
- The score is the rank inside villages. 14 models with no picture are the controls.

**These guards did not run here. Until they have run and passed, the numbers below are not the report of this piece:**

- old rules: the saved predictions of 22 Nov come back (the run `old` was not asked for)

## 1 The level in a held-out country (heads on tonnes)

R2 and bias (prediction minus truth, t/ha) when the country was never seen. A head on z-scores or on differences has no level, so it is not in this table.

| data_set | R2 A1 | R2 M | R2 GL |
|---|---|---|---|
| kenya_oaf | -0.066 | -1.166 | -0.629 |
| malawi_oaf_2020 | -0.086 | -0.192 | -0.057 |
| malawi_2022 | 0.196 | 0.051 | 0.053 |
| malawi_2023 | 0.080 | -0.074 | -0.176 |
| zimbabwe_2024 | -3.676 | -3.719 | -3.207 |
| zimbabwe_lacuna | 0.118 | 0.021 | 0.159 |
| tanzania_oaf | -0.127 | -0.281 | -0.318 |
| zambia_oaf | -0.044 | 0.043 | -0.027 |
| rwanda_oaf | -0.111 | -0.331 | -0.606 |

| data_set | bias A1 | bias M | bias GL |
|---|---|---|---|
| kenya_oaf | -0.438 | -1.446 | -1.115 |
| malawi_oaf_2020 | 0.583 | 0.465 | 0.419 |
| malawi_2022 | -0.180 | -0.424 | -0.554 |
| malawi_2023 | -0.076 | -0.509 | -0.480 |
| zimbabwe_2024 | 1.936 | 1.913 | 1.811 |
| zimbabwe_lacuna | -0.246 | -0.220 | -0.186 |
| tanzania_oaf | -0.697 | -0.888 | -0.934 |
| zambia_oaf | -0.373 | -0.336 | -0.395 |
| rwanda_oaf | -0.624 | -1.081 | -1.532 |

## 2 The rank inside villages in a held-out country: nine heads

No letter = the head learned tonnes; `z` = z-scores of each data set; `c` = differences inside villages.

| data_set | A1 | A1z | A1c | M | Mz | Mc | GL | GLz | GLc |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.077 | 0.095 | 0.093 | -0.007 | -0.020 | -0.020 | 0.086 | 0.103 | 0.110 |
| malawi_oaf_2020 | 0.221 | 0.257 | 0.280 | 0.076 | 0.097 | 0.204 | 0.199 | 0.254 | 0.293 |
| malawi_2022 | 0.279 | 0.368 | 0.387 | 0.118 | 0.229 | 0.289 | 0.236 | 0.308 | 0.372 |
| malawi_2023 | 0.320 | 0.423 | 0.387 | 0.259 | 0.318 | 0.346 | 0.276 | 0.270 | 0.368 |
| zimbabwe_2024 | 0.074 | 0.113 | 0.220 | 0.077 | 0.114 | 0.130 | 0.178 | 0.211 | 0.211 |
| zimbabwe_lacuna | 0.286 | 0.304 | 0.328 | 0.169 | 0.228 | 0.269 | 0.320 | 0.353 | 0.384 |
| tanzania_oaf | 0.074 | 0.077 | 0.079 | 0.031 | 0.053 | 0.114 | 0.067 | 0.082 | 0.115 |
| zambia_oaf | 0.179 | 0.227 | 0.237 | 0.202 | 0.258 | 0.259 | 0.209 | 0.221 | 0.303 |
| rwanda_oaf | 0.044 | 0.051 | 0.049 | 0.002 | 0.080 | -0.033 | 0.091 | 0.094 | 0.120 |

## 3 The main test: differences against tonnes, Galileo, held-out country

| data set | GL | GLc | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.086 | 0.110 | 0.023 | 0.007 | 0.040 | 0.020 |
| malawi_oaf_2020 | 0.199 | 0.293 | 0.094 | 0.050 | 0.133 | 0.009 |
| malawi_2022 | 0.236 | 0.372 | 0.136 | 0.057 | 0.233 | 0.016 |
| malawi_2023 | 0.276 | 0.368 | 0.092 | -0.037 | 0.228 | 0.417 |
| zimbabwe_2024 | 0.178 | 0.211 | 0.033 | -0.012 | 0.077 | 0.417 |
| zimbabwe_lacuna | 0.320 | 0.384 | 0.064 | 0.030 | 0.100 | 0.016 |
| tanzania_oaf | 0.067 | 0.115 | 0.049 | 0.001 | 0.093 | 0.180 |
| zambia_oaf | 0.209 | 0.303 | 0.094 | 0.049 | 0.129 | 0.016 |
| rwanda_oaf | 0.091 | 0.120 | 0.029 | -0.033 | 0.090 | 0.417 |

Result: `GLc` above `GL` in 9 of 9 data sets; 5 of 9 after Holm.

## 4 Is it the target, or the foundation model?

The same step from tonnes to differences on the simple inputs:

- `Mc` above `M` in 7 of 9 data sets; 1 of 9 after Holm.
- `A1c` above `A1` in 9 of 9 data sets; 3 of 9 after Holm.

| data set | M | Mc | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | -0.007 | -0.020 | -0.014 | -0.032 | 0.006 | 0.740 |
| malawi_oaf_2020 | 0.076 | 0.204 | 0.128 | 0.036 | 0.215 | 0.056 |
| malawi_2022 | 0.118 | 0.289 | 0.171 | 0.046 | 0.290 | 0.056 |
| malawi_2023 | 0.259 | 0.346 | 0.086 | -0.173 | 0.352 | 0.904 |
| zimbabwe_2024 | 0.077 | 0.130 | 0.053 | -0.030 | 0.134 | 0.904 |
| zimbabwe_lacuna | 0.169 | 0.269 | 0.100 | 0.038 | 0.166 | 0.036 |
| tanzania_oaf | 0.031 | 0.114 | 0.082 | 0.024 | 0.138 | 0.056 |
| zambia_oaf | 0.202 | 0.259 | 0.057 | -0.038 | 0.136 | 0.904 |
| rwanda_oaf | 0.002 | -0.033 | -0.035 | -0.098 | 0.038 | 0.904 |

| data set | A1 | A1c | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.077 | 0.093 | 0.016 | 0.003 | 0.029 | 0.095 |
| malawi_oaf_2020 | 0.221 | 0.280 | 0.059 | 0.014 | 0.105 | 0.060 |
| malawi_2022 | 0.279 | 0.387 | 0.109 | 0.049 | 0.179 | 0.009 |
| malawi_2023 | 0.320 | 0.387 | 0.067 | -0.032 | 0.170 | 0.579 |
| zimbabwe_2024 | 0.074 | 0.220 | 0.147 | 0.086 | 0.211 | 0.009 |
| zimbabwe_lacuna | 0.286 | 0.328 | 0.041 | 0.015 | 0.067 | 0.028 |
| tanzania_oaf | 0.074 | 0.079 | 0.005 | -0.034 | 0.040 | 1.000 |
| zambia_oaf | 0.179 | 0.237 | 0.058 | 0.005 | 0.110 | 0.128 |
| rwanda_oaf | 0.044 | 0.049 | 0.005 | -0.058 | 0.074 | 1.000 |

Galileo against the simple inputs, all on differences:

- `GLc` above `Mc` in 9 of 9 data sets; 3 of 9 after Holm.
- `GLc` above `A1c` in 6 of 9 data sets; 1 of 9 after Holm.

| data set | Mc | GLc | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | -0.020 | 0.110 | 0.130 | 0.106 | 0.154 | 0.009 |
| malawi_oaf_2020 | 0.204 | 0.293 | 0.089 | 0.015 | 0.152 | 0.115 |
| malawi_2022 | 0.289 | 0.372 | 0.083 | -0.033 | 0.208 | 0.664 |
| malawi_2023 | 0.346 | 0.368 | 0.022 | -0.114 | 0.168 | 1.000 |
| zimbabwe_2024 | 0.130 | 0.211 | 0.081 | 0.018 | 0.140 | 0.072 |
| zimbabwe_lacuna | 0.269 | 0.384 | 0.115 | 0.066 | 0.162 | 0.009 |
| tanzania_oaf | 0.114 | 0.115 | 0.002 | -0.053 | 0.049 | 1.000 |
| zambia_oaf | 0.259 | 0.303 | 0.044 | -0.027 | 0.124 | 0.664 |
| rwanda_oaf | -0.033 | 0.120 | 0.153 | 0.063 | 0.244 | 0.014 |

| data set | A1c | GLc | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.093 | 0.110 | 0.016 | 0.002 | 0.031 | 0.200 |
| malawi_oaf_2020 | 0.280 | 0.293 | 0.013 | -0.078 | 0.098 | 1.000 |
| malawi_2022 | 0.387 | 0.372 | -0.015 | -0.091 | 0.061 | 1.000 |
| malawi_2023 | 0.387 | 0.368 | -0.019 | -0.116 | 0.084 | 1.000 |
| zimbabwe_2024 | 0.220 | 0.211 | -0.009 | -0.061 | 0.041 | 1.000 |
| zimbabwe_lacuna | 0.328 | 0.384 | 0.056 | 0.024 | 0.092 | 0.027 |
| tanzania_oaf | 0.079 | 0.115 | 0.036 | -0.024 | 0.095 | 1.000 |
| zambia_oaf | 0.237 | 0.303 | 0.066 | 0.008 | 0.130 | 0.200 |
| rwanda_oaf | 0.049 | 0.120 | 0.071 | -0.019 | 0.168 | 0.780 |

## 5 Does a z-score help?

- `GLz` above `GL` in 8 of 9 data sets; 5 of 9 after Holm.
- `Mz` above `M` in 8 of 9 data sets; 4 of 9 after Holm.
- `A1z` above `A1` in 9 of 9 data sets; 5 of 9 after Holm.

| data set | GL | GLz | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.086 | 0.103 | 0.017 | 0.004 | 0.030 | 0.042 |
| malawi_oaf_2020 | 0.199 | 0.254 | 0.055 | 0.029 | 0.076 | 0.009 |
| malawi_2022 | 0.236 | 0.308 | 0.071 | 0.034 | 0.118 | 0.009 |
| malawi_2023 | 0.276 | 0.270 | -0.006 | -0.083 | 0.079 | 1.000 |
| zimbabwe_2024 | 0.178 | 0.211 | 0.033 | 0.011 | 0.056 | 0.042 |
| zimbabwe_lacuna | 0.320 | 0.353 | 0.033 | 0.016 | 0.053 | 0.009 |
| tanzania_oaf | 0.067 | 0.082 | 0.015 | -0.010 | 0.039 | 1.000 |
| zambia_oaf | 0.209 | 0.221 | 0.012 | -0.013 | 0.035 | 1.000 |
| rwanda_oaf | 0.091 | 0.094 | 0.003 | -0.035 | 0.046 | 1.000 |

| data set | M | Mz | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | -0.007 | -0.020 | -0.013 | -0.025 | -0.002 | 0.145 |
| malawi_oaf_2020 | 0.076 | 0.097 | 0.021 | -0.026 | 0.057 | 0.885 |
| malawi_2022 | 0.118 | 0.229 | 0.111 | 0.053 | 0.173 | 0.009 |
| malawi_2023 | 0.259 | 0.318 | 0.058 | -0.048 | 0.184 | 0.885 |
| zimbabwe_2024 | 0.077 | 0.114 | 0.037 | 0.013 | 0.063 | 0.028 |
| zimbabwe_lacuna | 0.169 | 0.228 | 0.059 | 0.033 | 0.088 | 0.009 |
| tanzania_oaf | 0.031 | 0.053 | 0.022 | -0.021 | 0.064 | 0.885 |
| zambia_oaf | 0.202 | 0.258 | 0.056 | 0.007 | 0.102 | 0.145 |
| rwanda_oaf | 0.002 | 0.080 | 0.078 | 0.024 | 0.136 | 0.042 |

| data set | A1 | A1z | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.077 | 0.095 | 0.018 | 0.009 | 0.027 | 0.009 |
| malawi_oaf_2020 | 0.221 | 0.257 | 0.036 | 0.002 | 0.063 | 0.120 |
| malawi_2022 | 0.279 | 0.368 | 0.090 | 0.049 | 0.137 | 0.009 |
| malawi_2023 | 0.320 | 0.423 | 0.102 | 0.027 | 0.180 | 0.030 |
| zimbabwe_2024 | 0.074 | 0.113 | 0.039 | 0.021 | 0.059 | 0.009 |
| zimbabwe_lacuna | 0.286 | 0.304 | 0.017 | 0.002 | 0.031 | 0.120 |
| tanzania_oaf | 0.074 | 0.077 | 0.003 | -0.020 | 0.024 | 1.000 |
| zambia_oaf | 0.179 | 0.227 | 0.048 | 0.022 | 0.077 | 0.018 |
| rwanda_oaf | 0.044 | 0.051 | 0.007 | -0.029 | 0.042 | 1.000 |

## 6 Against the models with no picture

`GLc` has to beat every control (terrain, soil, weather, picture facts, place inside the village; each on tonnes and on differences; all together with Ridge and with trees). `largest p` = the largest p over the 14 controls.

| data_set | rank_GLc | strongest_control | its_rank | difference_to_it | largest_p | p_holm | beats_every_control |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.110 | Wc | 0.022 | 0.087 | 0.001 | 0.009 | yes |
| malawi_oaf_2020 | 0.293 | TR | 0.110 | 0.183 | 0.002 | 0.014 | yes |
| malawi_2022 | 0.372 | NP | 0.089 | 0.283 | 0.005 | 0.030 | yes |
| malawi_2023 | 0.368 | TRc | 0.080 | 0.289 | 0.147 | 0.441 | NO |
| zimbabwe_2024 | 0.211 | NPc | 0.045 | 0.166 | 0.006 | 0.030 | yes |
| zimbabwe_lacuna | 0.384 | NPG | 0.085 | 0.299 | 0.001 | 0.009 | yes |
| tanzania_oaf | 0.115 | FLc | 0.064 | 0.051 | 0.307 | 0.614 | NO |
| zambia_oaf | 0.303 | NPG | 0.093 | 0.210 | 0.007 | 0.030 | yes |
| rwanda_oaf | 0.120 | NPG | 0.116 | 0.004 | 0.925 | 0.925 | NO |

`GLc` beats every control in 6 of 9 data sets (before Holm); after Holm in 6.

## 7 Inside a country (village folds)

| data_set | A1 | A1z | A1c | M | Mz | Mc | GL | GLz | GLc |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.092 | 0.092 | 0.099 | 0.061 | 0.061 | 0.102 | 0.074 | 0.073 | 0.106 |
| malawi_oaf_2020 | 0.259 | 0.259 | 0.264 | 0.282 | 0.282 | 0.245 | 0.358 | 0.358 | 0.351 |
| malawi_2022 | 0.371 | 0.371 | 0.385 | 0.347 | 0.348 | 0.281 | 0.300 | 0.301 | 0.352 |
| malawi_2023 | 0.410 | 0.407 | 0.356 | 0.449 | 0.448 | 0.423 | 0.277 | 0.281 | 0.182 |
| zimbabwe_2024 | 0.227 | 0.228 | 0.218 | 0.219 | 0.219 | 0.217 | 0.210 | 0.211 | 0.236 |
| zimbabwe_lacuna | 0.305 | 0.303 | 0.326 | 0.326 | 0.325 | 0.359 | 0.345 | 0.344 | 0.404 |
| tanzania_oaf | 0.101 | 0.100 | 0.061 | 0.030 | 0.030 | 0.041 | 0.047 | 0.047 | 0.078 |
| zambia_oaf | 0.201 | 0.201 | 0.222 | 0.198 | 0.198 | 0.237 | 0.247 | 0.248 | 0.253 |
| rwanda_oaf | 0.021 | 0.021 | 0.056 | -0.005 | -0.005 | 0.046 | 0.048 | 0.048 | 0.039 |

- `GLc` above `GL` in 6 of 9 data sets; 2 of 9 after Holm.
- `Mc` above `M` in 5 of 9 data sets; 1 of 9 after Holm.
- `A1c` above `A1` in 6 of 9 data sets; 0 of 9 after Holm.
- `GLc` above `Mc` in 7 of 9 data sets; 1 of 9 after Holm.

Inside one data set a z-score is tonnes on another scale, so `GLz` must rank nearly like `GL` there (each fold has its own scale, so the one rank over all fields can move a little). It does: the largest difference of their ranks is 0.0044.

## 8 Side check: boxes of 2 km in place of villages (held-out country)

| data_set | GL | GLc | Mc | A1c |
|---|---|---|---|---|
| kenya_oaf | 0.076 | 0.099 | -0.023 | 0.095 |
| malawi_oaf_2020 | 0.176 | 0.279 | 0.179 | 0.240 |
| malawi_2022 | 0.300 | 0.391 | 0.280 | 0.431 |
| malawi_2023 | 0.177 | 0.266 | 0.257 | 0.396 |
| zimbabwe_2024 | 0.149 | 0.158 | 0.169 | 0.186 |
| zimbabwe_lacuna | 0.285 | 0.326 | 0.218 | 0.261 |
| tanzania_oaf | 0.023 | 0.069 | 0.075 | 0.060 |
| zambia_oaf | 0.289 | 0.360 | 0.281 | 0.300 |
| rwanda_oaf | 0.055 | 0.030 | -0.031 | -0.008 |

## 9 The leak test: shuffled yields

- Largest rank inside villages of any model: 0.2465.
- Highest R2 of a head on tonnes: -0.0004.
- Scores beyond the limit of chance: 0 of 414.


## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 3 | "Plan break (confirmed by reading): piece 6 reports every number even when a check fails." | Fixed. When the old predictions do not come back or a leak test fails, the receipt holds the checks only and no result table is written. |
| 3 | "Two old-anchor checks pass when new rows are missing (confirmed)." | Fixed. Each saved prediction of the held-out countries must be made again. |
| 3 | "Piece 6 line 164: "the plan exists and its hash is in the manifest" is a literal `True`." | Fixed. The hash of the plan was recorded in its own file before the first fit with the repaired rules; the run compares the two. |
| 3 | "NOTE: piece 6 has a real-data leak probe for the held-out country only (RWA)." | Fixed. A second probe runs on one village fold. |
| 3 | "NOTE: `paired_rank` has no guard for a missing prediction." | Fixed. |
| 3 | "For the `c` heads, `centre_in_cells` centres the inputs of training rows with test rows of the same cell. These are inputs, not labels, so there is no leak." | Kept as it is. Said in the protocol page (village-seasons in two folds). |
| 4 | "NOTE: the piece 6 plan record is weaker than its words." | Not fixed here: it needs the owner. The record copies the hash from the manifest of a trial run that was later written over, and nothing is committed. The receipt says that the record rests on the files of this branch. To do: commit the plan and its record. |

Second author: 722 tests with pieces 6 and 7. Two of them failed at first and were right: a table with only broken vectors did not raise an error. The code was fixed.

The reviewer on the plan (round 3): "the nine heads, 14 controls, families, main pair, support rule, boxes side check and held countries all match the plan. Nothing looks chosen after the look, apart from finding 2."

## Made from

Pictures of this season: the cleaning table team_full_year_pictures.parquet, 10 bands, 12 calendar months of the season year (month 1 = January; the data file has months of the season) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run. 36,938 clear season months of the data file, on 12,111 fields, lie in another calendar year (the start of a season that begins in the year before): the cleaning table has no month for them, and it has the months after the harvest. So "the peak of the season" of a model on indices is here the peak of the calendar year.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece06_targets.py` `75b5c91c0c8c`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
