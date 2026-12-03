# Receipt of piece 8: the wrong year, and two cuts of one field

**Result: PASS (5 checks).**

- PASS: each field of the test has one line per model, in each run and data set
- PASS: each rank has a value in each re-draw
- PASS: real data (malawi_2023, fold 2): no prediction moves when a yield outside its training rows changes
- PASS: shuffled yields: no rank is farther from zero than chance allows (4 sigma)
- PASS: two cuts: the reliability of 22 Nov comes back (fields, r, reliability and its interval)

**WARNING: this piece mixes two sets of pictures.** The cleaning table `team_full_year_pictures.parquet` brings other pictures than the data file (compared on the calendar months of the season year: 2,390,567 values differ, 170,610 months are only in the cleaning table, 92 only in the data file; 36,938 more clear season months of the data file lie in another calendar year and have no month in the cleaning table), and the pictures of both years in the wrong-year test (no cleaning table holds the year before) come from the pictures of the data file. Its numbers are for a first look only (flag `--old-pictures`).

## What this piece does

- It asks if a model needs this season's pictures, or if last season's pictures of the same field do as well. If they do, the model reads the land, not the crop.
- It asks how well the label repeats when a field is cut twice.
- Both tests can rule a reason out. Neither names the cause of what is left.

## 1 The wrong year

The score is the rank inside villages. `true` = this season's pictures. `wrong` = the pictures of the same months one year earlier, same fields, same yields. `shuffle` = the true predictions dealt at random inside each village-season: the zero line.

Fields in the test (a field needs a month that is clear in both years; Kenya 2016 and Rwanda 2016 have no earlier pictures):

| data_set | open_fields | in_the_test | months_used |
|---|---|---|---|
| kenya_oaf | 15,328 | 13,079 | 1 2 3 4 5 6 7 8 |
| malawi_oaf_2020 | 1,390 | 1,390 | 4 5 6 7 8 9 |
| malawi_2022 | 416 | 416 | 4 5 6 7 8 9 |
| malawi_2023 | 205 | 205 | 4 5 6 7 8 9 |
| zimbabwe_2024 | 1,944 | 1,944 | 4 5 6 7 8 9 |
| zimbabwe_lacuna | 1,720 | 1,720 | 4 5 6 7 8 9 |
| tanzania_oaf | 1,580 | 1,580 | 1 2 3 4 5 6 7 8 9 |
| zambia_oaf | 1,037 | 1,037 | 4 5 6 7 8 9 |
| rwanda_oaf | 1,000 | 660 | 1 2 3 4 5 6 7 |

### Does the model need this season's pictures? (`true` minus `wrong`)

Ridge on monthly bands (`M`):

| data set | wrong | true | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.027 | 0.062 | 0.035 | 0.011 | 0.058 | 0.035 |
| malawi_oaf_2020 | 0.061 | 0.326 | 0.265 | 0.200 | 0.336 | 0.009 |
| malawi_2022 | 0.138 | 0.363 | 0.225 | 0.120 | 0.340 | 0.009 |
| malawi_2023 | -0.000 | 0.391 | 0.392 | 0.194 | 0.552 | 0.009 |
| zimbabwe_2024 | 0.175 | 0.211 | 0.036 | -0.024 | 0.102 | 0.783 |
| zimbabwe_lacuna | 0.070 | 0.333 | 0.263 | 0.192 | 0.326 | 0.009 |
| tanzania_oaf | 0.031 | 0.052 | 0.021 | -0.032 | 0.074 | 0.904 |
| zambia_oaf | 0.050 | 0.185 | 0.135 | 0.009 | 0.243 | 0.156 |
| rwanda_oaf | -0.035 | -0.051 | -0.016 | -0.149 | 0.079 | 0.904 |

Trees on monthly bands (`G`):

| data set | wrong | true | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.053 | 0.069 | 0.016 | -0.008 | 0.039 | 1.000 |
| malawi_oaf_2020 | 0.110 | 0.268 | 0.158 | 0.100 | 0.209 | 0.009 |
| malawi_2022 | 0.063 | 0.277 | 0.214 | 0.072 | 0.373 | 0.014 |
| malawi_2023 | 0.201 | 0.387 | 0.186 | 0.039 | 0.320 | 0.096 |
| zimbabwe_2024 | 0.131 | 0.182 | 0.051 | -0.030 | 0.133 | 1.000 |
| zimbabwe_lacuna | 0.124 | 0.290 | 0.166 | 0.095 | 0.232 | 0.009 |
| tanzania_oaf | 0.026 | 0.038 | 0.011 | -0.061 | 0.087 | 1.000 |
| zambia_oaf | 0.114 | 0.145 | 0.031 | -0.097 | 0.142 | 1.000 |
| rwanda_oaf | 0.102 | 0.033 | -0.069 | -0.205 | 0.067 | 1.000 |

- This season's pictures rank better than last season's, after Holm: Ridge in 5 of 9 data sets (kenya_oaf, malawi_oaf_2020, malawi_2022, malawi_2023, zimbabwe_lacuna); trees in 3 (malawi_oaf_2020, malawi_2022, zimbabwe_lacuna); with both models in 3 (malawi_2022, malawi_oaf_2020, zimbabwe_lacuna).

### Do last season's pictures say anything? (`wrong` minus `shuffle`)

Ridge:

| data set | shuffle | wrong | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.005 | 0.027 | 0.022 | 0.004 | 0.041 | 0.140 |
| malawi_oaf_2020 | -0.007 | 0.061 | 0.068 | 0.021 | 0.120 | 0.048 |
| malawi_2022 | -0.001 | 0.138 | 0.138 | 0.021 | 0.248 | 0.140 |
| malawi_2023 | 0.006 | -0.000 | -0.006 | -0.156 | 0.171 | 1.000 |
| zimbabwe_2024 | -0.006 | 0.175 | 0.181 | 0.122 | 0.242 | 0.009 |
| zimbabwe_lacuna | 0.011 | 0.070 | 0.059 | -0.004 | 0.117 | 0.345 |
| tanzania_oaf | 0.004 | 0.031 | 0.027 | -0.032 | 0.090 | 1.000 |
| zambia_oaf | 0.016 | 0.050 | 0.034 | -0.032 | 0.101 | 1.000 |
| rwanda_oaf | -0.001 | -0.035 | -0.034 | -0.139 | 0.108 | 1.000 |

Trees:

| data set | shuffle | wrong | difference | low | high | p (Holm) |
|---|---|---|---|---|---|---|
| kenya_oaf | 0.004 | 0.053 | 0.049 | 0.030 | 0.069 | 0.009 |
| malawi_oaf_2020 | -0.003 | 0.110 | 0.113 | 0.064 | 0.164 | 0.009 |
| malawi_2022 | -0.012 | 0.063 | 0.075 | -0.063 | 0.198 | 0.562 |
| malawi_2023 | 0.004 | 0.201 | 0.198 | 0.031 | 0.354 | 0.115 |
| zimbabwe_2024 | -0.005 | 0.131 | 0.136 | 0.070 | 0.206 | 0.009 |
| zimbabwe_lacuna | 0.003 | 0.124 | 0.121 | 0.059 | 0.178 | 0.009 |
| tanzania_oaf | 0.013 | 0.026 | 0.013 | -0.041 | 0.067 | 0.601 |
| zambia_oaf | 0.009 | 0.114 | 0.104 | 0.017 | 0.182 | 0.115 |
| rwanda_oaf | -0.010 | 0.102 | 0.112 | -0.001 | 0.244 | 0.168 |

- Last season's pictures rank better than chance, after Holm: Ridge in 2 of 9 data sets, trees in 4. Where they do, a part of the signal is a lasting trait of the land, not this season's crop.

Old result, quoted from the paper draft of 25 Nov and not computed here (22 Nov, six older data sets, old inner folds, Holm over six): this season's pictures won with both models in 3 of 6 (Malawi 2020, Malawi 2022, Zimbabwe Lacuna); with one model only in Kenya (Ridge) and Malawi 2023 (trees).

## The leak test: shuffled yields

The yields of each data set were dealt at random to its fields, and both models were fitted again on this season's and on last season's pictures. No model can rank the fields then.

- Largest rank inside villages with this season's pictures: 0.1788.
- Largest rank with last season's pictures: 0.1385.
- Ranks beyond the limit of chance: 0 of 36.

## 2 Two cuts of one field: how well does the label repeat?

`r` = the correlation of the two measures of a field. `reliability` = the share of the spread of the label that a second measurement would give again. `inside` = after the village-season means are taken out, village-seasons of three or more fields.

| data_set | scope | fields | label | r | reliability | reliability_low | reliability_high |
|---|---|---|---|---|---|---|---|
| zimbabwe_2024 | all | 1,906 | mean of both measures | 0.8668 | 0.9287 | 0.9133 | 0.9404 |
| zimbabwe_2024 | inside | 1,176 | mean of both measures | 0.7744 | 0.8729 | 0.8350 | 0.9031 |
| malawi_2023 | all | 205 | the first measure alone | 0.9004 | 0.9004 | 0.8722 | 0.9275 |
| malawi_2023 | inside | 183 | the first measure alone | 0.8883 | 0.8883 | 0.8571 | 0.9165 |

Old number: the same table of 22 Nov. It comes back to four decimals (the fields, r, the reliability and its interval).

How much of what can be explained do the stacks explain? `share` = R2 / reliability.

| data_set | scope | arm | r2 | reliability | share | share_low | share_high |
|---|---|---|---|---|---|---|---|
| zimbabwe_2024 | all | S1+ | 0.274 | 0.929 | 0.296 | 0.240 | 0.343 |
| zimbabwe_2024 | all | S6+ | 0.295 | 0.929 | 0.317 | 0.255 | 0.368 |
| zimbabwe_2024 | inside | S1+ | 0.061 | 0.873 | 0.069 | -0.006 | 0.132 |
| zimbabwe_2024 | inside | S6+ | 0.086 | 0.873 | 0.099 | 0.016 | 0.167 |
| malawi_2023 | all | S1+ | 0.160 | 0.900 | 0.177 | 0.062 | 0.276 |
| malawi_2023 | all | S6+ | 0.146 | 0.900 | 0.162 | 0.039 | 0.267 |
| malawi_2023 | inside | S1+ | 0.185 | 0.888 | 0.208 | 0.136 | 0.298 |
| malawi_2023 | inside | S6+ | 0.179 | 0.888 | 0.202 | 0.118 | 0.293 |

`S1+` = place that knows the year and simple pictures (piece 4). `S6+` = with the frozen foundation models (piece 7), where that piece has run.

What this rules out, in these 2 data sets: random error between two cuts is not why the skill inside villages is small. Inside villages the reliability of the label is at least 0.84 (the lowest lower bound), and no stack explains more than 0.30 of what repeats (the highest upper bound). The rule for this sentence was set in the code: a reliability above 0.5 and a share below 0.5.

What it does not rule out: a position that is 10 to 30 m off, the difference between a small cut and the whole field, and the 20 m pixels of six bands. Two boxes in one field share all three.

Malawi 2023: the second cut lies inside the first one, so its reliability is probably too high.


## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 3 | "Two old-anchor checks pass when new rows are missing (confirmed)." | Fixed. Each saved line of the data sets must be made again. |
| 3 | "Piece 8 lines 272-276 always say "random error between two cuts is not why ... the models explain a small share", whatever the ceiling table shows." | Fixed. The sentence is made from the numbers, with a rule that the receipt states. |
| 3 | "Old results are typed in by hand, not computed: [...] piece 8 lines 244-246" | Fixed. The sentence says that it is quoted and not computed here. |
| 4 | "Shuffled runs: pieces 05, 05b, 05c, 07b and 08 all score against the shuffled `y` that their fits saw." | Nothing to do. |

Second author: 84 tests of pieces 8 and 9 (the matched months, the wrong-year run and its leak rule, the two-cut table).

## Made from

Pictures of this season: the cleaning table team_full_year_pictures.parquet, 10 bands, 12 calendar months of the season year (month 1 = January; the data file has months of the season) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run. 36,938 clear season months of the data file, on 12,111 fields, lie in another calendar year (the start of a season that begins in the year before): the cleaning table has no month for them, and it has the months after the harvest. So "the peak of the season" of a model on indices is here the peak of the calendar year.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece08_why.py` `8942b63b44cc`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
