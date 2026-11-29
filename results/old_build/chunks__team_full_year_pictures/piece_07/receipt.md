# Receipt of piece 7: the frozen foundation models and their stacks

**Result: PASS (4 checks).**

- PASS: each model was scored on all open fields of its data set, in each run
- PASS: the models that the paper compares have a value in each re-draw
- PASS: real data (malawi_2023, fold 2): no prediction moves when a yield outside its training rows changes
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)

**WARNING: this piece mixes two sets of pictures.** The cleaning table `team_full_year_pictures.parquet` brings other pictures than the data file (compared on the calendar months of the season year: 2,390,567 values differ, 170,610 months are only in the cleaning table, 92 only in the data file; 36,938 more clear season months of the data file lie in another calendar year and have no month in the cleaning table), and the stored vectors of the foundation models come from the pictures of the data file. Its numbers are for a first look only (flag `--old-pictures`).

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

## The single models: R2 of each frozen model with a Ridge head (new rules)

M = Ridge on monthly bands, G = trees on monthly bands (from piece 4, for comparison). A dash = the model does not exist for this data set.

| data_set | M | G | P | GL | GB | OE | AE | TS | MK |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.097 | 0.114 | 0.075 | 0.099 | 0.111 | 0.108 | 0.109 | 0.105 | 0.092 |
| malawi_oaf_2020 | 0.165 | 0.115 | 0.091 | 0.216 | 0.226 | 0.221 | 0.152 | 0.269 | 0.136 |
| malawi_2022 | 0.471 | 0.459 | 0.387 | 0.422 | 0.458 | 0.522 | 0.456 | 0.454 | 0.431 |
| malawi_2023 | 0.091 | 0.026 | -0.019 | 0.075 | 0.139 | 0.061 | -0.004 | 0.129 | -0.041 |
| zimbabwe_2024 | 0.168 | 0.142 | 0.182 | 0.195 | 0.210 | 0.206 | 0.208 | 0.218 | 0.216 |
| zimbabwe_lacuna | 0.275 | 0.245 | 0.308 | 0.295 | 0.323 | 0.311 | 0.309 | 0.303 | 0.258 |
| tanzania_oaf | 0.086 | 0.168 | 0.067 | 0.099 | 0.090 | 0.126 | 0.187 | 0.159 | - |
| zambia_oaf | 0.136 | 0.129 | 0.090 | 0.169 | 0.207 | 0.151 | 0.131 | 0.242 | - |
| rwanda_oaf | -0.006 | -0.094 | 0.014 | 0.012 | -0.000 | 0.020 | 0.002 | -0.004 | - |

Rank inside villages of the same models:

| data_set | M | G | P | GL | GB | OE | AE | TS | MK |
|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.061 | 0.073 | 0.063 | 0.074 | 0.087 | 0.087 | 0.059 | 0.093 | 0.091 |
| malawi_oaf_2020 | 0.282 | 0.239 | 0.280 | 0.358 | 0.376 | 0.369 | 0.247 | 0.393 | 0.275 |
| malawi_2022 | 0.347 | 0.271 | 0.272 | 0.300 | 0.356 | 0.385 | 0.260 | 0.359 | 0.249 |
| malawi_2023 | 0.449 | 0.331 | 0.163 | 0.277 | 0.351 | 0.325 | 0.283 | 0.379 | 0.193 |
| zimbabwe_2024 | 0.219 | 0.200 | 0.210 | 0.210 | 0.226 | 0.220 | 0.249 | 0.240 | 0.233 |
| zimbabwe_lacuna | 0.326 | 0.328 | 0.333 | 0.345 | 0.351 | 0.353 | 0.265 | 0.299 | 0.286 |
| tanzania_oaf | 0.030 | 0.092 | 0.030 | 0.047 | 0.035 | 0.055 | 0.105 | 0.071 | - |
| zambia_oaf | 0.198 | 0.192 | 0.171 | 0.247 | 0.280 | 0.204 | 0.177 | 0.290 | - |
| rwanda_oaf | -0.005 | -0.058 | 0.070 | 0.048 | 0.045 | 0.137 | 0.045 | 0.014 | - |

## The question: do the foundation models add to the simple picture models?

`S1+` = the place model that knows the year, with Ridge on indices, Ridge on monthly bands and trees. `S6+` = the same, plus Presto, Galileo-tiny, Galileo-base, MOSAIKS (where it exists) and AlphaEarth. `RMSE change %` below 0 = the foundation models help. Holm over the nine data sets.

| data set | R2 S1+ | R2 S6+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.200 | 0.202 | -0.082 | -0.221 | 0.047 | 0.792 | 0.011 |
| malawi_oaf_2020 | 0.211 | 0.250 | -2.457 | -4.293 | -0.618 | 0.081 | 0.087 |
| malawi_2022 | 0.505 | 0.527 | -2.314 | -4.136 | -0.297 | 0.168 | 0.022 |
| malawi_2023 | 0.160 | 0.146 | 0.822 | -0.513 | 2.026 | 0.792 | -0.028 |
| zimbabwe_2024 | 0.277 | 0.297 | -1.400 | -2.662 | -0.107 | 0.222 | 0.023 |
| zimbabwe_lacuna | 0.328 | 0.354 | -2.022 | -3.614 | -0.303 | 0.128 | 0.022 |
| tanzania_oaf | 0.250 | 0.262 | -0.807 | -2.095 | 0.542 | 0.792 | 0.031 |
| zambia_oaf | 0.226 | 0.250 | -1.532 | -3.637 | 0.783 | 0.792 | 0.052 |
| rwanda_oaf | 0.146 | 0.141 | 0.320 | 0.015 | 0.693 | 0.230 | -0.001 |

After Holm the foundation models lower the RMSE in 0 of 9 data sets, and raise it in 0.

One number over the data sets (the mean of the RMSE change, villages re-drawn inside each data set):

| data sets | RMSE change % | low | high | p |
|---|---|---|---|---|
| the six older ones | -1.24 | -1.85 | -0.66 | 0.001 |
| all nine | -1.05 | -1.55 | -0.57 | 0.001 |

Old number, quoted from the report of 22 Nov and not computed here (six older data sets, stack S6 against S1): -0.13 % [-0.84, 0.58], and 0 of 6 data sets after Holm; of the three newer countries, Zambia. The old S6 also held the fine-tuned Presto and had no year arms, so the two numbers do not measure the same thing: the new one asks what the FROZEN models add when the place model knows the year.

The steps of the stack, each against the one before:

`S5+` against `S1+` (Presto, Galileo-tiny, Galileo-base, MOSAIKS):

| data set | R2 S1+ | R2 S5+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.200 | 0.202 | -0.125 | -0.249 | -0.004 | 0.252 | 0.011 |
| malawi_oaf_2020 | 0.211 | 0.251 | -2.543 | -4.209 | -0.997 | 0.009 | 0.081 |
| malawi_2022 | 0.505 | 0.508 | -0.369 | -1.721 | 0.776 | 1.000 | 0.008 |
| malawi_2023 | 0.160 | 0.150 | 0.555 | -0.776 | 1.697 | 1.000 | -0.021 |
| zimbabwe_2024 | 0.277 | 0.298 | -1.445 | -2.622 | -0.311 | 0.084 | 0.011 |
| zimbabwe_lacuna | 0.328 | 0.353 | -1.879 | -3.261 | -0.486 | 0.064 | 0.016 |
| tanzania_oaf | 0.250 | 0.249 | 0.024 | -0.036 | 0.093 | 1.000 | -0.000 |
| zambia_oaf | 0.226 | 0.247 | -1.367 | -2.801 | 0.260 | 0.444 | 0.045 |
| rwanda_oaf | 0.146 | 0.141 | 0.324 | 0.014 | 0.698 | 0.252 | -0.001 |

`S7+` against `S6+` (OlmoEarth and TESSERA on top):

| data set | R2 S6+ | R2 S7+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.202 | 0.202 | -0.014 | -0.049 | 0.018 | 1.000 | 0.003 |
| malawi_oaf_2020 | 0.250 | 0.291 | -2.765 | -4.129 | -1.433 | 0.018 | 0.039 |
| malawi_2022 | 0.527 | 0.541 | -1.448 | -4.042 | 0.949 | 1.000 | 0.037 |
| malawi_2023 | 0.146 | 0.071 | 4.254 | -1.257 | 10.293 | 1.000 | -0.022 |
| zimbabwe_2024 | 0.297 | 0.301 | -0.294 | -0.832 | 0.271 | 1.000 | 0.004 |
| zimbabwe_lacuna | 0.354 | 0.355 | -0.013 | -0.612 | 0.654 | 1.000 | 0.004 |
| tanzania_oaf | 0.262 | 0.261 | 0.013 | -0.042 | 0.066 | 1.000 | -0.000 |
| zambia_oaf | 0.250 | 0.283 | -2.257 | -3.500 | -0.830 | 0.018 | 0.025 |
| rwanda_oaf | 0.141 | 0.141 | -0.006 | -0.173 | 0.145 | 1.000 | 0.010 |

`S6+` against `S0+` (all pictures against the place model that knows the year):

| data set | R2 S0+ | R2 S6+ | RMSE change % | low | high | p (Holm) | rank inside, change |
|---|---|---|---|---|---|---|---|
| kenya_oaf | 0.188 | 0.202 | -0.872 | -1.267 | -0.500 | 0.009 | 0.074 |
| malawi_oaf_2020 | 0.116 | 0.250 | -7.878 | -10.785 | -5.471 | 0.009 | 0.391 |
| malawi_2022 | 0.268 | 0.527 | -19.643 | -29.000 | -11.158 | 0.009 | 0.362 |
| malawi_2023 | -0.036 | 0.146 | -9.202 | -14.431 | -4.804 | 0.009 | 0.454 |
| zimbabwe_2024 | 0.187 | 0.297 | -6.991 | -9.743 | -4.068 | 0.009 | 0.262 |
| zimbabwe_lacuna | 0.227 | 0.354 | -8.595 | -12.125 | -4.511 | 0.009 | 0.381 |
| tanzania_oaf | 0.224 | 0.262 | -2.459 | -4.882 | -0.204 | 0.072 | 0.126 |
| zambia_oaf | 0.177 | 0.250 | -4.504 | -8.449 | -0.020 | 0.072 | 0.226 |
| rwanda_oaf | 0.155 | 0.141 | 0.834 | 0.105 | 1.695 | 0.057 | 0.034 |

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
| kenya_oaf | 15,328 | 13,080 | -0.083 | -0.230 | 0.066 | 0.254 |
| rwanda_oaf | 1,000 | 681 | 0.019 | -0.349 | 0.450 | 0.886 |

## The leak test: shuffled yields

- Highest R2 of any model in any data set: 0.0035.
- Largest rank inside villages: 0.2064.
- Scores beyond the limit of chance: 0 of 228.


## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 3 | "RISK (plausible): filling missing vectors with the median puts the year back in." | Taken in part, as the reviewer's first option: each number of AlphaEarth and TESSERA is given a second time on the fields that have a vector, and so is the stack test. Not taken: to change the fits. Reason: any rule for a field with no vector marks the fields of 2016, and both stacks of the main test already know the year. |
| 3 | "Old results are typed in by hand, not computed: piece 7 line 242 (-0.13 % [-0.84, 0.58])" | Fixed. The sentence says that the number is quoted from the report of 22 Nov and not computed here. |

Second author: 722 tests with pieces 6 and 7 (the vector tables, the head on vectors, the stacks that hold them).

## Made from

Pictures of this season: the cleaning table team_full_year_pictures.parquet, 10 bands, 12 calendar months of the season year (month 1 = January; the data file has months of the season) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run. 36,938 clear season months of the data file, on 12,111 fields, lie in another calendar year (the start of a season that begins in the year before): the cleaning table has no month for them, and it has the months after the harvest. So "the peak of the season" of a model on indices is here the peak of the calendar year.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece07_fm_ladder.py` `22772642fea0`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
