# Receipt of piece 7: the frozen foundation models and their stacks

**Result: PASS (5 checks).**

- PASS: each model was scored on all open fields of its data set, in each run
- PASS: old rules: each prediction of 22 Nov comes back (largest difference below 1e-6 t/ha)
- PASS: the models that the paper compares have a value in each re-draw
- PASS: real data (malawi_2023, fold 2): no prediction moves when a yield outside its training rows changes
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)

Data gate of the newer countries: open. Data sets in this run: 9.

## What this piece does

- Each foundation model (Presto, Galileo, OlmoEarth, AlphaEarth, TESSERA) and the random features of MOSAIKS turned each field's pictures into one stored vector. The models stay as they were trained.
- A Ridge head learns the yield from the vectors, with the repaired inner folds.
- The stacks add these models to the place model that knows the year and to the simple picture models.
- Not here: the fine-tuned models. They need a run on the GPU with the repaired folds.

## Fields with a vector

AlphaEarth and TESSERA are products of the calendar year. They do not exist before 2017, and they also hold months after the harvest. A field with no vector gets the median vector of the training fields. It gets no flag: on 22 Nov a flag 'no vector' was an input, and it told a picture model the year 2016. The median vector still marks these fields a little (they all share one input): see the section on the fields that have a vector.

| data_set | AE | GB | GL | MK | OE | P | TS |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 13,080 | 15,327 | 15,327 | 15,326 | 15,327 | 15,327 | 13,080 |
| malawi_oaf_2020 | 1,390 | 1,390 | 1,390 | 1,390 | 1,390 | 1,390 | 1,390 |
| malawi_2022 | 416 | 416 | 416 | 416 | 416 | 416 | 416 |
| malawi_2023 | 205 | 205 | 205 | 205 | 205 | 205 | 205 |
| zimbabwe_2024 | 1,944 | 1,944 | 1,944 | 1,944 | 1,944 | 1,944 | 1,944 |
| zimbabwe_lacuna | 1,720 | 1,720 | 1,720 | 1,720 | 1,720 | 1,720 | 1,720 |
| tanzania_oaf | 1,580 | 1,580 | 1,580 | 0 | 1,580 | 1,580 | 1,575 |
| zambia_oaf | 1,037 | 1,037 | 1,037 | 0 | 1,037 | 1,037 | 1,037 |
| rwanda_oaf | 681 | 995 | 995 | 0 | 995 | 995 | 663 |

## The stamp of each stored vector

What each vector table was made from, and the files that the data file names as its source (name and the start of the SHA-256). A run whose pictures are not those of the data file may not use the first five; this script then refuses, or runs with a warning (`--old-pictures`).

| model | table | made from | source files |
|---|---|---|---|
| P | emb_presto | our pictures: the clearest pass of each season month (monthly_clearest), ten bands | presto_v3.parquet 127119e9b3; presto_v3.parquet 1c6b75abf6 |
| GL | emb_galileo_tiny | our pictures: the clearest pass of each season month, ten bands, one pixel | galileo_tiny_v3.parquet 2612d9b1eb; galileo_tiny_v3.parquet 55c7c63830 |
| GB | emb_galileo_base | our pictures: the clearest pass of each season month, ten bands, one pixel | galileo_base_v3.parquet bf642a0b95; galileo_base_v3.parquet 6045b392ea |
| OE | emb_olmoearth | our pictures: the passes of the pass archive, twelve bands | olmoearth_tiny_v3.parquet 20cb90cc5e; olmoearth_tiny_v3.parquet 9891828f71 |
| AE | emb_alphaearth | an outside product of the calendar year (Google Satellite Embedding) | alphaearth_all_v3.parquet aee861d37e |
| TS | emb_tessera | an outside product of the calendar year (TESSERA v1.1) | tessera_all_v3.parquet 5cdf14f19d |
| MK | emb_mosaiks | our pictures: Sentinel-2 windows of the pass archive, ten bands | mosaiks_season_v3.parquet 0820ddd681 |

## Old number, new number: the old rules give the old predictions

The same code, with the rules of 22 Nov. Largest difference between a prediction of this run and the saved prediction of 22 Nov (179,574 predictions), in t/ha. A dash = the archive saved no such prediction (MOSAIKS exists for the six older data sets only; the stacks S5b to S7b were saved for the newer countries only):

| data_set | P | GL | GB | OE | AE | TS | MK | S5b | S6b | S7b |
|---|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | - | - | - |
| malawi_oaf_2020 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | - | - | - |
| malawi_2022 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | - | - | - |
| malawi_2023 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | - | - | - |
| zimbabwe_2024 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | - | - | - |
| zimbabwe_lacuna | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | - | - | - |
| tanzania_oaf | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | - | 0.000000000 | 0.000000000 | 0.000000000 |
| zambia_oaf | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | - | 0.000000000 | 0.000000000 | 0.000000000 |
| rwanda_oaf | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | - | 0.000000000 | 0.000000000 | 0.000000000 |

So the stored vectors of the open copy are the vectors of 22 Nov, and the code is the old code where nothing was to change.

## The single models: R2 of each frozen model with a Ridge head (new rules)

M = Ridge on monthly bands, G = trees on monthly bands (from piece 4, for comparison). A dash = the model does not exist for this data set.

| data_set | M | G | P | GL | GB | OE | AE | TS | MK |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.095 | 0.105 | 0.075 | 0.099 | 0.111 | 0.108 | 0.109 | 0.105 | 0.092 |
| malawi_oaf_2020 | 0.220 | 0.135 | 0.091 | 0.216 | 0.226 | 0.221 | 0.152 | 0.269 | 0.136 |
| malawi_2022 | 0.520 | 0.524 | 0.387 | 0.422 | 0.458 | 0.522 | 0.456 | 0.454 | 0.431 |
| malawi_2023 | 0.058 | 0.044 | -0.019 | 0.075 | 0.139 | 0.061 | -0.004 | 0.129 | -0.041 |
| zimbabwe_2024 | 0.193 | 0.174 | 0.182 | 0.195 | 0.210 | 0.206 | 0.208 | 0.218 | 0.216 |
| zimbabwe_lacuna | 0.297 | 0.300 | 0.308 | 0.295 | 0.323 | 0.311 | 0.309 | 0.303 | 0.258 |
| tanzania_oaf | 0.066 | 0.080 | 0.067 | 0.099 | 0.090 | 0.126 | 0.187 | 0.159 | - |
| zambia_oaf | 0.117 | 0.124 | 0.090 | 0.169 | 0.207 | 0.151 | 0.131 | 0.242 | - |
| rwanda_oaf | -0.015 | -0.005 | 0.014 | 0.012 | -0.000 | 0.020 | 0.002 | -0.004 | - |

Rank inside villages of the same models:

| data_set | M | G | P | GL | GB | OE | AE | TS | MK |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.062 | 0.062 | 0.063 | 0.074 | 0.087 | 0.087 | 0.059 | 0.093 | 0.091 |
| malawi_oaf_2020 | 0.334 | 0.281 | 0.280 | 0.358 | 0.376 | 0.369 | 0.247 | 0.393 | 0.275 |
| malawi_2022 | 0.425 | 0.356 | 0.272 | 0.300 | 0.356 | 0.385 | 0.260 | 0.359 | 0.249 |
| malawi_2023 | 0.340 | 0.276 | 0.163 | 0.277 | 0.351 | 0.325 | 0.283 | 0.379 | 0.193 |
| zimbabwe_2024 | 0.226 | 0.168 | 0.210 | 0.210 | 0.226 | 0.220 | 0.249 | 0.240 | 0.233 |
| zimbabwe_lacuna | 0.338 | 0.330 | 0.333 | 0.345 | 0.351 | 0.353 | 0.265 | 0.299 | 0.286 |
| tanzania_oaf | 0.062 | 0.015 | 0.030 | 0.047 | 0.035 | 0.055 | 0.105 | 0.071 | - |
| zambia_oaf | 0.195 | 0.198 | 0.171 | 0.247 | 0.280 | 0.204 | 0.177 | 0.290 | - |
| rwanda_oaf | -0.061 | 0.076 | 0.070 | 0.048 | 0.045 | 0.137 | 0.045 | 0.014 | - |

## The question: do the foundation models add to the simple picture models?

`S1+` = the place model that knows the year, with Ridge on indices, Ridge on monthly bands and trees. `S6+` = the same, plus Presto, Galileo-tiny, Galileo-base, MOSAIKS (where it exists) and AlphaEarth. `RMSE change %` below 0 = the foundation models help. Holm over the nine data sets.

| data set | R2 S1+ | R2 S6+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.198 | 0.200 | -0.125 | -0.274 | 0.025 | 0.470 | 0.014 |
| malawi_oaf_2020 | 0.232 | 0.255 | -1.534 | -2.836 | -0.344 | 0.064 | 0.045 |
| malawi_2022 | 0.557 | 0.558 | -0.115 | -1.653 | 1.444 | 0.890 | 0.002 |
| malawi_2023 | 0.178 | 0.160 | 1.065 | 0.038 | 2.143 | 0.246 | -0.017 |
| zimbabwe_2024 | 0.286 | 0.295 | -0.601 | -1.629 | 0.509 | 0.738 | 0.021 |
| zimbabwe_lacuna | 0.347 | 0.356 | -0.690 | -1.649 | 0.327 | 0.724 | 0.005 |
| tanzania_oaf | 0.240 | 0.254 | -0.940 | -2.562 | 0.764 | 0.738 | 0.030 |
| zambia_oaf | 0.199 | 0.237 | -2.419 | -3.673 | -1.239 | 0.018 | 0.055 |
| rwanda_oaf | 0.158 | 0.151 | 0.386 | 0.046 | 0.808 | 0.168 | -0.004 |

After Holm the foundation models lower the RMSE in 1 of 9 data sets (zambia_oaf), and raise it in 0.

One number over the data sets (the mean of the RMSE change, villages re-drawn inside each data set):

| data sets | RMSE change % | low | high | p |
|---|---|---|---|---|
| the six older ones | -0.33 | -0.79 | 0.09 | 0.125 |
| all nine | -0.55 | -0.93 | -0.17 | 0.007 |

Old number, quoted from the report of 22 Nov and not computed here (six older data sets, stack S6 against S1): -0.13 % [-0.84, 0.58], and 0 of 6 data sets after Holm; of the three newer countries, Zambia. The old S6 also held the fine-tuned Presto and had no year arms, so the two numbers do not measure the same thing: the new one asks what the FROZEN models add when the place model knows the year.

The steps of the stack, each against the one before:

`S5+` against `S1+` (Presto, Galileo-tiny, Galileo-base, MOSAIKS):

| data set | R2 S1+ | R2 S5+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.198 | 0.201 | -0.169 | -0.301 | -0.042 | 0.098 | 0.014 |
| malawi_oaf_2020 | 0.232 | 0.258 | -1.726 | -2.907 | -0.727 | 0.009 | 0.042 |
| malawi_2022 | 0.557 | 0.553 | 0.363 | -0.522 | 1.110 | 0.561 | -0.010 |
| malawi_2023 | 0.178 | 0.160 | 1.062 | 0.071 | 2.187 | 0.222 | -0.016 |
| zimbabwe_2024 | 0.286 | 0.295 | -0.604 | -1.446 | 0.253 | 0.561 | 0.010 |
| zimbabwe_lacuna | 0.347 | 0.354 | -0.516 | -1.387 | 0.354 | 0.561 | -0.004 |
| tanzania_oaf | 0.240 | 0.237 | 0.176 | -0.006 | 0.372 | 0.285 | -0.010 |
| zambia_oaf | 0.199 | 0.236 | -2.366 | -3.475 | -1.219 | 0.009 | 0.054 |
| rwanda_oaf | 0.158 | 0.152 | 0.361 | -0.011 | 0.799 | 0.285 | -0.007 |

`S7+` against `S6+` (OlmoEarth and TESSERA on top):

| data set | R2 S6+ | R2 S7+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.200 | 0.201 | -0.035 | -0.083 | 0.010 | 0.903 | 0.004 |
| malawi_oaf_2020 | 0.255 | 0.291 | -2.451 | -3.964 | -1.023 | 0.040 | 0.034 |
| malawi_2022 | 0.558 | 0.558 | -0.049 | -3.500 | 3.242 | 1.000 | 0.000 |
| malawi_2023 | 0.160 | 0.089 | 4.158 | -1.147 | 9.830 | 1.000 | -0.006 |
| zimbabwe_2024 | 0.295 | 0.299 | -0.325 | -0.842 | 0.229 | 1.000 | 0.002 |
| zimbabwe_lacuna | 0.356 | 0.358 | -0.128 | -0.729 | 0.524 | 1.000 | 0.008 |
| tanzania_oaf | 0.254 | 0.254 | -0.012 | -0.176 | 0.140 | 1.000 | 0.001 |
| zambia_oaf | 0.237 | 0.272 | -2.349 | -3.864 | -0.721 | 0.018 | 0.028 |
| rwanda_oaf | 0.151 | 0.151 | 0.017 | -0.168 | 0.190 | 1.000 | 0.021 |

`S6+` against `S0+` (all pictures against the place model that knows the year):

| data set | R2 S0+ | R2 S6+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.188 | 0.200 | -0.798 | -1.178 | -0.431 | 0.009 | 0.071 |
| malawi_oaf_2020 | 0.116 | 0.255 | -8.204 | -11.254 | -5.696 | 0.009 | 0.398 |
| malawi_2022 | 0.268 | 0.558 | -22.261 | -32.243 | -13.292 | 0.009 | 0.429 |
| malawi_2023 | -0.036 | 0.160 | -9.975 | -15.675 | -5.011 | 0.009 | 0.391 |
| zimbabwe_2024 | 0.187 | 0.295 | -6.831 | -9.627 | -4.033 | 0.009 | 0.265 |
| zimbabwe_lacuna | 0.227 | 0.356 | -8.698 | -12.223 | -4.561 | 0.009 | 0.381 |
| tanzania_oaf | 0.224 | 0.254 | -1.937 | -4.078 | 0.088 | 0.177 | 0.089 |
| zambia_oaf | 0.177 | 0.237 | -3.698 | -8.063 | 1.759 | 0.336 | 0.210 |
| rwanda_oaf | 0.155 | 0.151 | 0.216 | -0.268 | 0.686 | 0.336 | 0.019 |

## The models of a calendar year, on the fields that have their vector

AlphaEarth (`AE`) and TESSERA (`TS`) have no vector before 2017. A field with no vector gets the median vector of the training fields, and no flag. But all such fields then share one input, and they are the fields of 2016. A head can learn a level for that one input, and that is a part of the year. So read the single-model numbers of these two models on the fields with a vector:

| data set | model | fields | with a vector | R2, all fields | R2, fields with a vector | rank inside, all fields | rank inside, fields with a vector |
|---|---|---|---|---|---|---|---|
| kenya_oaf | AE | 15,328 | 13,080 | 0.109 | 0.123 | 0.059 | 0.065 |
| rwanda_oaf | AE | 1,000 | 681 | 0.002 | -0.054 | 0.045 | 0.036 |
| kenya_oaf | TS | 15,328 | 13,080 | 0.105 | 0.118 | 0.093 | 0.104 |
| rwanda_oaf | TS | 1,000 | 663 | -0.004 | -0.059 | 0.014 | 0.009 |
| tanzania_oaf | TS | 1,580 | 1,575 | 0.159 | 0.159 | 0.071 | 0.072 |

The stack test (`S6+` against `S1+`) is less at risk: both stacks hold the season mean, so both know the year. Here it is again on the fields that have an AlphaEarth vector (p without Holm: a side check):

| data set | fields | with a vector | RMSE change % | low | high | p |
|---|---|---|---|---|---|---|
| kenya_oaf | 15,328 | 13,080 | -0.104 | -0.270 | 0.058 | 0.220 |
| rwanda_oaf | 1,000 | 681 | 0.034 | -0.388 | 0.531 | 0.841 |

## The leak test: shuffled yields

- Highest R2 of any model in any data set: 0.0072.
- Largest rank inside villages: 0.1869.
- Scores beyond the limit of chance: 0 of 228.


## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 3 | "RISK (plausible): filling missing vectors with the median puts the year back in." | Taken in part, as the reviewer's first option: each number of AlphaEarth and TESSERA is given a second time on the fields that have a vector, and so is the stack test. Not taken: to change the fits. Reason: any rule for a field with no vector marks the fields of 2016, and both stacks of the main test already know the year. |
| 3 | "Old results are typed in by hand, not computed: piece 7 line 242 (-0.13 % [-0.84, 0.58])" | Fixed. The sentence says that the number is quoted from the report of 22 Nov and not computed here. |

Second author: 722 tests with pieces 6 and 7 (the vector tables, the head on vectors, the stacks that hold them).

## Made from

Pictures of this season: the data file (monthly_clearest: the clearest pass of each season month), 12 bands.

Code `e691ea3b48dc` (all files under `src/cropyield`), script `run_piece07_fm_ladder.py` `22772642fea0`, data file `6cfc588697c6`, cleaning table: none. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
