# Receipt of piece 05c: a year that the model never saw (Kenya)

**Result: PASS (5 checks).**

- PASS: each open field of Kenya has one prediction per model
- PASS: each field was predicted by the fit that held out its own year
- PASS: the two stacks have a value in each re-draw
- PASS: real data (each 10th field): no prediction moves when a yield of the test year changes
- PASS: shuffled yields: no score is farther from zero than chance allows (4 sigma)

## What this part does

- Each season year of Kenya (2016 to 2020) is held out in turn. The other years train.
- No gap in space: a field of the test year can have a training field at the same spot, from another year. The place is known. The year is not.
- The models are those of piece 4. The inner folds also hold out whole years.
- In a year that no fit saw, the season mean (`SY`) and the nearest fields of the same season have nothing to say: they give the mean of the training rows. So `S0+` is close to `S0` here.
- There is no old number: this step was never made in this form.

## All of Kenya: each field predicted for its own unseen year

R2 over all fields with its 95 % interval, and the rank inside villages. For comparison the same models on unseen villages (piece 4), where the year is known.

| model | R2, unseen year | low | high | rank inside, unseen year | R2, unseen villages | rank inside, unseen villages |
|---|---|---|---|---|---|---|
| R1 | -0.092 | -0.145 | -0.039 | 0.002 | 0.057 | 0.003 |
| SY | -0.007 | -0.011 | -0.005 | - | 0.014 | 0.014 |
| S0 | 0.089 | 0.071 | 0.106 | 0.028 | 0.158 | 0.036 |
| S0+ | 0.089 | 0.071 | 0.106 | 0.028 | 0.188 | 0.026 |
| A1 | 0.040 | 0.027 | 0.052 | 0.093 | 0.051 | 0.092 |
| M | 0.039 | 0.022 | 0.056 | 0.030 | 0.097 | 0.061 |
| G | 0.041 | 0.019 | 0.063 | 0.057 | 0.114 | 0.073 |
| S1 | 0.108 | 0.087 | 0.129 | 0.098 | 0.183 | 0.099 |
| S1+ | 0.108 | 0.087 | 0.129 | 0.098 | 0.200 | 0.089 |

## What the pictures add when the year is new

Paired on the same fields and the same re-draws of villages. Below 0 = model `a` is better than `b`. One data set, so no Holm.

| a | b | RMSE change % | low | high | p | rank inside, change |
|---|---|---|---|---|---|---|
| S1+ | S0+ | -1.050 | -1.457 | -0.665 | 0.001 | 0.070 |
| S1 | S0 | -1.050 | -1.457 | -0.665 | 0.001 | 0.070 |
| M | S0+ | 2.704 | 1.894 | 3.583 | 0.001 | 0.002 |

## Year by year

`bias` = prediction minus truth, t/ha: how far the level of a new year is missed. Point values.

| year | fields | R2 S0+ | R2 M | R2 S1+ | bias S0+ | bias S1+ |
|---|---|---|---|---|---|---|
| 2016 | 2,248 | 0.082 | 0.033 | 0.115 | 0.401 | 0.354 |
| 2017 | 2,442 | 0.029 | -0.027 | 0.049 | -0.514 | -0.478 |
| 2018 | 2,857 | 0.010 | -0.037 | 0.005 | 0.002 | 0.108 |
| 2019 | 3,691 | 0.165 | 0.086 | 0.189 | 0.029 | 0.042 |
| 2020 | 4,090 | 0.043 | 0.026 | 0.067 | 0.079 | 0.041 |

## The leak test: shuffled yields

The yields of Kenya were dealt at random to its fields, and each year was held out again. No model can have skill then.

- Highest R2 of any model: -0.0001.
- Largest rank inside villages: 0.0207.
- Scores beyond the limit of chance: 0 of 9.

## How to read it

- A model with no picture cannot know if a new year is good or bad. Its bias per year shows this.
- If the pictures lower the bias of a year, they see the season. That is the use of a picture model in time, even where it adds little inside a known year.
- This is one country and five years. The year-by-year numbers are point values with no interval.

## Who checked this piece, and what they found

Checked by an independent reviewer (an Opus agent that read the code; it wrote none of it) and by a second author (an Opus agent that wrote the tests in `tests/acceptance/` from the contract pages only, without reading the code). Codex could not review: its model names are refused for this account. The reports are in `docs/review/`, word for word. Below: each finding that concerns this piece, in the reviewer's words, and what was done.

| Round | The reviewer said | What was done |
|---|---|---|
| 4 | "Year folds: test = one year; the inner folds by year never see the test year; "each field predicted by the fit that held out its own year" is a real check." | Nothing to do. |

Second author: 40 tests of the extra steps (the year folds, the inner folds by year and their leak rule).

## Made from

Pictures of this season: the cleaning table team_full_year_pictures.parquet, 10 bands, 12 calendar months of the season year (month 1 = January; the data file has months of the season) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run. 36,938 clear season months of the data file, on 12,111 fields, lie in another calendar year (the start of a season that begins in the year before): the cleaning table has no month for them, and it has the months after the harvest. So "the peak of the season" of a model on indices is here the peak of the calendar year.

Code `a159a9a2394f` (all files under `src/cropyield`), script `run_piece05c_year.py` `39971ff02515`, data file `6cfc588697c6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
