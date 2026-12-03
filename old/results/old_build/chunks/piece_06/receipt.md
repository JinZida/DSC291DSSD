# Receipt of piece 6: three targets times three inputs, held-out country and inside a country

**Result: PASS (7 checks).**

- PASS: the plan has the hash that was recorded before the first fit with the repaired rules
- PASS: each model predicts each open field of its data set once, in each run and setting
- PASS: old rules: each saved prediction of 22 Nov comes back (largest difference below 1e-6 t/ha)
- PASS: each picture head has a rank in each re-draw
- PASS: real data (held-out RWA): no prediction moves when a held-out yield changes
- PASS: real data (malawi_2023, village fold 2): no prediction moves when a yield outside its training rows changes
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)

The plan of this piece was fixed before its first fit: `docs/protocol/PIECE_6_PLAN.md`; its SHA-256 `5b070cca728079e3...` was recorded at 2026-11-25T09:02:46+00:00 (`PIECE_6_PLAN.recorded.json`), before the first fit with the repaired rules. Nothing is committed yet, so the record rests on the files of this branch. Folds 1 to 4 were seen before, so this is no confirmation: see the plan.

## What this piece does

- One Ridge head learns one of three targets (tonnes, z-score, difference inside villages) from one of three inputs (season indices, monthly bands, the Galileo vector).
- It is tested where the country was never seen (six countries held out in turn), and inside each country on the village folds.
- The score is the rank inside villages. 14 models with no picture are the controls.

## Old number, new number: the old rules give the old predictions

The same code with the rules of 22 Nov, for the held-out countries: 418,540 saved predictions of the three heads on tonnes, of the head on differences `GLc` and of 13 controls. Largest difference per model over the nine data sets, in t/ha:

| model | largest difference |
|---|---|
| NPGc | 0.000000000 |
| W | 0.000000000 |
| GLc | 0.000000000 |
| NPc | 0.000000000 |
| FLc | 0.000000000 |
| TRc | 0.000000000 |
| SOc | 0.000000000 |
| Wc | 0.000000000 |
| NP | 0.000000000 |
| FL | 0.000000000 |
| GL | 0.000000000 |
| M | 0.000000000 |
| SO | 0.000000000 |
| A1 | 0.000000000 |
| TR | 0.000000000 |
| NPG | 0.000000000 |
| GEO | 0.000000000 |

So the inputs of the open copy (bands, vectors, terrain, soil, weather, picture facts) are those of 22 Nov, and the code is the old code where nothing was to change.

## 1 The level in a held-out country (heads on tonnes)

R2 and bias (prediction minus truth, t/ha) when the country was never seen. A head on z-scores or on differences has no level, so it is not in this table.

| data_set | R2 A1 | R2 M | R2 GL |
|---|---|---|---|
| kenya_oaf | -0.018 | -0.147 | -0.629 |
| malawi_oaf_2020 | -0.062 | -0.287 | -0.057 |
| malawi_2022 | 0.155 | -0.072 | 0.053 |
| malawi_2023 | 0.046 | -0.094 | -0.176 |
| zimbabwe_2024 | -3.241 | -2.702 | -3.207 |
| zimbabwe_lacuna | 0.113 | 0.114 | 0.159 |
| tanzania_oaf | -0.074 | -0.166 | -0.318 |
| zambia_oaf | -0.060 | -0.069 | -0.027 |
| rwanda_oaf | -0.136 | -0.169 | -0.606 |

| data_set | bias A1 | bias M | bias GL |
|---|---|---|---|
| kenya_oaf | -0.184 | -0.373 | -1.115 |
| malawi_oaf_2020 | 0.576 | 0.643 | 0.419 |
| malawi_2022 | -0.167 | 0.011 | -0.554 |
| malawi_2023 | -0.094 | 0.112 | -0.480 |
| zimbabwe_2024 | 1.830 | 1.627 | 1.811 |
| zimbabwe_lacuna | -0.307 | -0.289 | -0.186 |
| tanzania_oaf | -0.640 | -0.663 | -0.934 |
| zambia_oaf | -0.392 | -0.409 | -0.395 |
| rwanda_oaf | -0.721 | -0.939 | -1.532 |

## 2 The rank inside villages in a held-out country: nine heads

No letter = the head learned tonnes; `z` = z-scores of each data set; `c` = differences inside villages.

| data_set | A1 | A1z | A1c | M | Mz | Mc | GL | GLz | GLc |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.084 | 0.100 | 0.098 | 0.077 | 0.097 | 0.110 | 0.086 | 0.103 | 0.110 |
| malawi_oaf_2020 | 0.240 | 0.276 | 0.297 | 0.130 | 0.136 | 0.287 | 0.199 | 0.254 | 0.293 |
| malawi_2022 | 0.275 | 0.340 | 0.381 | 0.132 | 0.116 | 0.200 | 0.236 | 0.308 | 0.372 |
| malawi_2023 | 0.255 | 0.326 | 0.331 | 0.122 | 0.167 | 0.201 | 0.276 | 0.270 | 0.368 |
| zimbabwe_2024 | 0.067 | 0.099 | 0.182 | 0.134 | 0.152 | 0.165 | 0.178 | 0.211 | 0.211 |
| zimbabwe_lacuna | 0.314 | 0.327 | 0.357 | 0.272 | 0.287 | 0.372 | 0.320 | 0.353 | 0.384 |
| tanzania_oaf | 0.085 | 0.084 | 0.095 | 0.093 | 0.093 | 0.095 | 0.067 | 0.082 | 0.115 |
| zambia_oaf | 0.167 | 0.200 | 0.192 | 0.161 | 0.209 | 0.269 | 0.209 | 0.221 | 0.303 |
| rwanda_oaf | 0.033 | 0.040 | 0.015 | 0.081 | 0.074 | 0.074 | 0.091 | 0.094 | 0.120 |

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

- `Mc` above `M` in 8 of 9 data sets; 3 of 9 after Holm.
- `A1c` above `A1` in 8 of 9 data sets; 3 of 9 after Holm.

| data set | M | Mc | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.077 | 0.110 | 0.033 | 0.018 | 0.050 | 0.009 |
| malawi_oaf_2020 | 0.130 | 0.287 | 0.157 | 0.077 | 0.231 | 0.009 |
| malawi_2022 | 0.132 | 0.200 | 0.068 | -0.029 | 0.179 | 0.835 |
| malawi_2023 | 0.122 | 0.201 | 0.079 | -0.083 | 0.249 | 1.000 |
| zimbabwe_2024 | 0.134 | 0.165 | 0.031 | -0.047 | 0.108 | 1.000 |
| zimbabwe_lacuna | 0.272 | 0.372 | 0.100 | 0.042 | 0.165 | 0.009 |
| tanzania_oaf | 0.093 | 0.095 | 0.002 | -0.063 | 0.063 | 1.000 |
| zambia_oaf | 0.161 | 0.269 | 0.108 | 0.019 | 0.185 | 0.096 |
| rwanda_oaf | 0.081 | 0.074 | -0.007 | -0.095 | 0.077 | 1.000 |

| data set | A1 | A1c | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.084 | 0.098 | 0.014 | 0.001 | 0.028 | 0.135 |
| malawi_oaf_2020 | 0.240 | 0.297 | 0.057 | 0.013 | 0.092 | 0.078 |
| malawi_2022 | 0.275 | 0.381 | 0.106 | 0.039 | 0.190 | 0.016 |
| malawi_2023 | 0.255 | 0.331 | 0.076 | -0.022 | 0.179 | 0.540 |
| zimbabwe_2024 | 0.067 | 0.182 | 0.115 | 0.058 | 0.181 | 0.009 |
| zimbabwe_lacuna | 0.314 | 0.357 | 0.044 | 0.016 | 0.073 | 0.016 |
| tanzania_oaf | 0.085 | 0.095 | 0.011 | -0.022 | 0.042 | 0.970 |
| zambia_oaf | 0.167 | 0.192 | 0.026 | -0.022 | 0.073 | 0.912 |
| rwanda_oaf | 0.033 | 0.015 | -0.018 | -0.075 | 0.037 | 0.970 |

Galileo against the simple inputs, all on differences:

- `GLc` above `Mc` in 8 of 9 data sets; 1 of 9 after Holm.
- `GLc` above `A1c` in 7 of 9 data sets; 1 of 9 after Holm.

| data set | Mc | GLc | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.110 | 0.110 | -0.000 | -0.016 | 0.014 | 1.000 |
| malawi_oaf_2020 | 0.287 | 0.293 | 0.005 | -0.033 | 0.039 | 1.000 |
| malawi_2022 | 0.200 | 0.372 | 0.172 | 0.054 | 0.289 | 0.027 |
| malawi_2023 | 0.201 | 0.368 | 0.167 | -0.017 | 0.390 | 0.640 |
| zimbabwe_2024 | 0.165 | 0.211 | 0.046 | -0.013 | 0.102 | 0.861 |
| zimbabwe_lacuna | 0.372 | 0.384 | 0.012 | -0.026 | 0.048 | 1.000 |
| tanzania_oaf | 0.095 | 0.115 | 0.020 | -0.035 | 0.079 | 1.000 |
| zambia_oaf | 0.269 | 0.303 | 0.033 | -0.034 | 0.103 | 1.000 |
| rwanda_oaf | 0.074 | 0.120 | 0.046 | -0.063 | 0.151 | 1.000 |

| data set | A1c | GLc | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.098 | 0.110 | 0.011 | -0.002 | 0.025 | 0.648 |
| malawi_oaf_2020 | 0.297 | 0.293 | -0.004 | -0.084 | 0.061 | 1.000 |
| malawi_2022 | 0.381 | 0.372 | -0.009 | -0.078 | 0.068 | 1.000 |
| malawi_2023 | 0.331 | 0.368 | 0.037 | -0.043 | 0.124 | 1.000 |
| zimbabwe_2024 | 0.182 | 0.211 | 0.029 | -0.022 | 0.078 | 1.000 |
| zimbabwe_lacuna | 0.357 | 0.384 | 0.027 | -0.000 | 0.054 | 0.385 |
| tanzania_oaf | 0.095 | 0.115 | 0.020 | -0.035 | 0.074 | 1.000 |
| zambia_oaf | 0.192 | 0.303 | 0.110 | 0.049 | 0.178 | 0.018 |
| rwanda_oaf | 0.015 | 0.120 | 0.105 | 0.020 | 0.194 | 0.088 |

## 5 Does a z-score help?

- `GLz` above `GL` in 8 of 9 data sets; 5 of 9 after Holm.
- `Mz` above `M` in 6 of 9 data sets; 1 of 9 after Holm.
- `A1z` above `A1` in 8 of 9 data sets; 4 of 9 after Holm.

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
| kenya_oaf | 0.077 | 0.097 | 0.020 | 0.008 | 0.033 | 0.018 |
| malawi_oaf_2020 | 0.130 | 0.136 | 0.006 | -0.041 | 0.046 | 1.000 |
| malawi_2022 | 0.132 | 0.116 | -0.016 | -0.111 | 0.074 | 1.000 |
| malawi_2023 | 0.122 | 0.167 | 0.045 | -0.020 | 0.113 | 1.000 |
| zimbabwe_2024 | 0.134 | 0.152 | 0.018 | -0.012 | 0.048 | 1.000 |
| zimbabwe_lacuna | 0.272 | 0.287 | 0.015 | -0.008 | 0.038 | 1.000 |
| tanzania_oaf | 0.093 | 0.093 | -0.000 | -0.035 | 0.034 | 1.000 |
| zambia_oaf | 0.161 | 0.209 | 0.048 | 0.006 | 0.086 | 0.248 |
| rwanda_oaf | 0.081 | 0.074 | -0.007 | -0.064 | 0.044 | 1.000 |

| data set | A1 | A1z | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.084 | 0.100 | 0.016 | 0.009 | 0.023 | 0.009 |
| malawi_oaf_2020 | 0.240 | 0.276 | 0.036 | 0.007 | 0.056 | 0.085 |
| malawi_2022 | 0.275 | 0.340 | 0.065 | 0.026 | 0.110 | 0.009 |
| malawi_2023 | 0.255 | 0.326 | 0.071 | 0.017 | 0.116 | 0.048 |
| zimbabwe_2024 | 0.067 | 0.099 | 0.032 | 0.014 | 0.052 | 0.014 |
| zimbabwe_lacuna | 0.314 | 0.327 | 0.013 | 0.000 | 0.025 | 0.150 |
| tanzania_oaf | 0.085 | 0.084 | -0.001 | -0.025 | 0.022 | 1.000 |
| zambia_oaf | 0.167 | 0.200 | 0.033 | 0.004 | 0.066 | 0.120 |
| rwanda_oaf | 0.033 | 0.040 | 0.007 | -0.024 | 0.040 | 1.000 |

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
| kenya_oaf | 0.088 | 0.088 | 0.104 | 0.062 | 0.062 | 0.107 | 0.074 | 0.073 | 0.106 |
| malawi_oaf_2020 | 0.260 | 0.259 | 0.271 | 0.334 | 0.334 | 0.341 | 0.358 | 0.358 | 0.351 |
| malawi_2022 | 0.351 | 0.350 | 0.354 | 0.425 | 0.424 | 0.395 | 0.300 | 0.301 | 0.352 |
| malawi_2023 | 0.392 | 0.397 | 0.367 | 0.340 | 0.341 | 0.346 | 0.277 | 0.281 | 0.182 |
| zimbabwe_2024 | 0.227 | 0.228 | 0.221 | 0.226 | 0.227 | 0.261 | 0.210 | 0.211 | 0.236 |
| zimbabwe_lacuna | 0.314 | 0.313 | 0.349 | 0.338 | 0.336 | 0.388 | 0.345 | 0.344 | 0.404 |
| tanzania_oaf | 0.078 | 0.078 | 0.057 | 0.062 | 0.061 | 0.065 | 0.047 | 0.047 | 0.078 |
| zambia_oaf | 0.169 | 0.169 | 0.203 | 0.195 | 0.195 | 0.229 | 0.247 | 0.248 | 0.253 |
| rwanda_oaf | -0.052 | -0.052 | 0.006 | -0.061 | -0.061 | -0.012 | 0.048 | 0.048 | 0.039 |

- `GLc` above `GL` in 6 of 9 data sets; 2 of 9 after Holm.
- `Mc` above `M` in 8 of 9 data sets; 2 of 9 after Holm.
- `A1c` above `A1` in 6 of 9 data sets; 1 of 9 after Holm.
- `GLc` above `Mc` in 5 of 9 data sets; 0 of 9 after Holm.

Inside one data set a z-score is tonnes on another scale, so `GLz` must rank like `GL` there. It does: the largest difference of their ranks is 0.0044.

## 8 Side check: boxes of 2 km in place of villages (held-out country)

| data_set | GL | GLc | Mc | A1c |
|---|---|---|---|---|
| kenya_oaf | 0.076 | 0.099 | 0.111 | 0.098 |
| malawi_oaf_2020 | 0.176 | 0.279 | 0.272 | 0.254 |
| malawi_2022 | 0.300 | 0.391 | 0.138 | 0.434 |
| malawi_2023 | 0.177 | 0.266 | 0.133 | 0.200 |
| zimbabwe_2024 | 0.149 | 0.158 | 0.214 | 0.161 |
| zimbabwe_lacuna | 0.285 | 0.326 | 0.332 | 0.301 |
| tanzania_oaf | 0.023 | 0.069 | 0.036 | 0.063 |
| zambia_oaf | 0.289 | 0.360 | 0.311 | 0.261 |
| rwanda_oaf | 0.055 | 0.030 | 0.055 | -0.070 |

## 9 The leak test: shuffled yields

- Largest rank inside villages of any model: 0.2465.
- Highest R2 of a head on tonnes: 0.0014.
- Scores beyond the limit of chance: 0 of 414.

