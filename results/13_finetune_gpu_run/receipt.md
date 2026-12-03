# Receipt of piece 11: fine-tuning of Presto, with the search over the settings and the loss curves

**Result: PASS (8 checks).**

- PASS: each arm was scored on all open fields of its data set
- PASS: each of the nine data sets has run to its end with the code, the plan, the cuts and the pictures of now
- PASS: the plan is the recorded one
- PASS: real data (malawi_2023, fold 2): no prediction moves when a yield outside the rows of its fit changes (outer fit and inner fit), and each moves with a training yield
- PASS: shuffled yields: no score of the network, of the stack with it or of the stack without it is farther from zero than chance allows (4 sigma)
- PASS: the fine-tuned arm has the three seeds in each data set
- PASS: each curve has a line for each epoch
- PASS: the stack S1+ made here equals the S1+ of piece 4 of this run (largest difference below 1e-6 t/ha)

Data sets in this receipt: 9 of 9 (malawi_2023, malawi_2022, rwanda_oaf, zambia_oaf, malawi_oaf_2020, tanzania_oaf, zimbabwe_lacuna, zimbabwe_2024, kenya_oaf). Device: NVIDIA RTX 5000 Ada Generation. Cuts of the plan: none. Parts 11b (Galileo) and 11c (TabICL): not run.

## What this piece does

- `P0`: the Presto network as it was pre-trained (frozen), with a ridge head on its vectors. `PF`: the same network fine-tuned end to end from that start, on the pictures of the run (ten bands per month, no position). So `P0` is `PF` with no training step.
- Each fit chooses its setting and its number of epochs on the inner folds of its own training rows (the frozen folds one level down, with the 2 km gap), then fits again on all its rows with three seeds. It may choose no step at all.
- A stack gets inner predictions of `PF` from fits that never saw the row, also not while they chose.
- All numbers are on folds 1 to 4 (exploratory). Fold 0 is not touched.

## The main test: does fine-tuning beat the frozen network?

`PF` has the lower RMSE in 1 of 9 data sets and the higher in 0 (Holm p below 0.05); mean change -0.36 %.

| data_set | RMSE change % | low | high | p (Holm) |
|---|---|---|---|---|
| kenya_oaf | -0.49 | -1.14 | 0.13 | 0.86 |
| malawi_2022 | 0.81 | -3.67 | 5.19 | 1.00 |
| malawi_2023 | -2.81 | -6.13 | 0.76 | 0.86 |
| malawi_oaf_2020 | -3.41 | -4.86 | -1.86 | 0.01 |
| rwanda_oaf | 0.96 | -0.36 | 2.20 | 0.86 |
| tanzania_oaf | 0.88 | -1.79 | 3.88 | 1.00 |
| zambia_oaf | 2.46 | -1.72 | 6.49 | 1.00 |
| zimbabwe_2024 | -0.86 | -1.86 | 0.14 | 0.80 |
| zimbabwe_lacuna | -0.82 | -2.46 | 0.88 | 1.00 |

Rank inside villages, fine-tuned minus frozen:

| data_set | rank difference | low | high | p (Holm) |
|---|---|---|---|---|
| kenya_oaf | 0.011 | -0.003 | 0.026 | 0.735 |
| malawi_2022 | -0.040 | -0.090 | 0.011 | 0.780 |
| malawi_2023 | 0.086 | 0.010 | 0.160 | 0.252 |
| malawi_oaf_2020 | 0.025 | -0.001 | 0.057 | 0.512 |
| rwanda_oaf | 0.018 | -0.029 | 0.060 | 1.000 |
| tanzania_oaf | 0.006 | -0.027 | 0.044 | 1.000 |
| zambia_oaf | 0.006 | -0.027 | 0.041 | 1.000 |
| zimbabwe_2024 | 0.002 | -0.021 | 0.026 | 1.000 |
| zimbabwe_lacuna | 0.003 | -0.011 | 0.018 | 1.000 |

## R2 of each model (unseen villages)

| data_set | M | P0 | PF | S1+ | S1+P0 | S1+PF |
|---|---|---|---|---|---|---|
| malawi_2023 | 0.091 | 0.027 | 0.081 | 0.160 | 0.155 | 0.144 |
| malawi_2022 | 0.471 | 0.418 | 0.409 | 0.505 | 0.505 | 0.500 |
| rwanda_oaf | -0.006 | 0.010 | -0.009 | 0.146 | 0.146 | 0.146 |
| zambia_oaf | 0.136 | 0.145 | 0.102 | 0.226 | 0.229 | 0.227 |
| malawi_oaf_2020 | 0.165 | 0.106 | 0.166 | 0.212 | 0.209 | 0.213 |
| tanzania_oaf | 0.086 | 0.138 | 0.123 | 0.249 | 0.250 | 0.250 |
| zimbabwe_lacuna | 0.275 | 0.285 | 0.296 | 0.328 | 0.328 | 0.338 |
| zimbabwe_2024 | 0.168 | 0.185 | 0.199 | 0.277 | 0.277 | 0.277 |
| kenya_oaf | 0.097 | 0.087 | 0.096 | 0.200 | 0.200 | 0.200 |

Rank inside villages:

| data_set | M | P0 | PF |
|---|---|---|---|
| malawi_2023 | 0.449 | 0.327 | 0.412 |
| malawi_2022 | 0.347 | 0.311 | 0.271 |
| rwanda_oaf | -0.005 | 0.023 | 0.041 |
| zambia_oaf | 0.198 | 0.196 | 0.202 |
| malawi_oaf_2020 | 0.282 | 0.250 | 0.276 |
| tanzania_oaf | 0.030 | 0.038 | 0.044 |
| zimbabwe_lacuna | 0.326 | 0.318 | 0.321 |
| zimbabwe_2024 | 0.219 | 0.227 | 0.229 |
| kenya_oaf | 0.061 | 0.070 | 0.081 |

## Does the network add to the stack of place and simple pictures?

`S1+PF` has the lower RMSE in 0 of 9 data sets and the higher in 0 (Holm p below 0.05); mean change +0.04 %.

| data_set | RMSE change % | low | high | p (Holm) |
|---|---|---|---|---|
| kenya_oaf | 0.00 | -0.05 | 0.05 | 1.00 |
| malawi_2022 | 0.42 | -0.23 | 1.08 | 1.00 |
| malawi_2023 | 0.92 | -0.19 | 2.12 | 0.86 |
| malawi_oaf_2020 | -0.10 | -0.71 | 0.60 | 1.00 |
| rwanda_oaf | 0.00 | 0.00 | 0.00 | 1.00 |
| tanzania_oaf | -0.11 | -0.44 | 0.22 | 1.00 |
| zambia_oaf | -0.02 | -0.36 | 0.32 | 1.00 |
| zimbabwe_2024 | 0.03 | -0.41 | 0.44 | 1.00 |
| zimbabwe_lacuna | -0.80 | -1.52 | -0.13 | 0.22 |

The frozen network in the stack: `S1+P0` has the lower RMSE in 0 of 9 data sets and the higher in 0 (Holm p below 0.05); mean change +0.01 %.

## Against Ridge on the monthly bands

`PF` has the lower RMSE in 1 of 9 data sets and the higher in 0 (Holm p below 0.05); mean change +0.31 %.

| data_set | RMSE change % | low | high | p (Holm) |
|---|---|---|---|---|
| kenya_oaf | 0.05 | -0.67 | 0.77 | 1.00 |
| malawi_2022 | 5.66 | 0.02 | 11.58 | 0.40 |
| malawi_2023 | 0.51 | -5.48 | 5.99 | 1.00 |
| malawi_oaf_2020 | -0.09 | -1.99 | 2.10 | 1.00 |
| rwanda_oaf | 0.13 | -1.43 | 1.59 | 1.00 |
| tanzania_oaf | -2.05 | -7.11 | 2.56 | 1.00 |
| zambia_oaf | 1.96 | -2.50 | 6.46 | 1.00 |
| zimbabwe_2024 | -1.88 | -3.02 | -0.73 | 0.02 |
| zimbabwe_lacuna | -1.49 | -4.06 | 1.18 | 1.00 |

## What the settings do (validation error on inner folds, never on test rows)

Validation error at its best epoch against the frozen network (no step), in percent (below 0 = fine-tuning helps on the inner folds):

| config | varies | malawi_2023 | malawi_2022 | rwanda_oaf | zambia_oaf | malawi_oaf_2020 | tanzania_oaf | zimbabwe_lacuna | zimbabwe_2024 | kenya_oaf |
|---|---|---|---|---|---|---|---|---|---|---|
| g01 | the base | -5.1 | -6.4 | -0.1 | 0.0 | -9.8 | -0.5 | -4.6 | -0.7 | -1.7 |
| g02 | no weight decay | -5.1 | -6.0 | -0.1 | 0.0 | -9.4 | -0.3 | -4.6 | -0.7 | -1.7 |
| g03 | weak weight decay | -5.1 | -6.0 | -0.1 | 0.0 | -9.6 | -0.3 | -4.6 | -0.7 | -1.8 |
| g04 | strong weight decay | -5.0 | -9.6 | -0.1 | 0.0 | -9.7 | -0.3 | -4.7 | -0.7 | -1.8 |
| g05 | very strong weight decay | -4.9 | -7.4 | -0.1 | 0.0 | -11.0 | -2.0 | -4.8 | -0.6 | -2.1 |
| g06 | no dropout | -4.0 | -4.4 | -0.0 | 0.0 | -6.2 | -1.4 | -0.3 | -0.3 | -0.9 |
| g07 | more dropout | -4.8 | 0.0 | 0.0 | 0.0 | -7.1 | -0.6 | -4.9 | 0.0 | -0.5 |
| g08 | much dropout | 0.0 | 0.0 | -0.3 | 0.0 | -1.7 | 0.0 | -0.7 | 0.0 | 0.0 |
| g09 | L2 in place of decoupled decay | -5.8 | -4.5 | 0.0 | 0.0 | -9.3 | -4.3 | -3.8 | -2.4 | -0.3 |
| g10 | strong L2 | -5.2 | 0.0 | 0.0 | 0.0 | 0.0 | -2.3 | -2.5 | -0.2 | 0.0 |
| g11 | lower learning rate | -5.8 | 0.0 | 0.0 | 0.0 | -8.4 | -1.5 | -5.7 | -0.5 | -1.1 |
| g12 | higher learning rate | -4.5 | -7.2 | 0.0 | -1.4 | -9.2 | -1.0 | -2.0 | 0.0 | -1.7 |

The same against the base setting g01, in percent (below 0 = better than the base):

| config | varies | malawi_2023 | malawi_2022 | rwanda_oaf | zambia_oaf | malawi_oaf_2020 | tanzania_oaf | zimbabwe_lacuna | zimbabwe_2024 | kenya_oaf |
|---|---|---|---|---|---|---|---|---|---|---|
| g01 | the base | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| g02 | no weight decay | 0.0 | 0.4 | 0.0 | 0.0 | 0.5 | 0.1 | -0.0 | 0.0 | 0.0 |
| g03 | weak weight decay | 0.0 | 0.4 | 0.0 | 0.0 | 0.2 | 0.1 | -0.0 | 0.0 | -0.1 |
| g04 | strong weight decay | 0.1 | -3.4 | -0.0 | 0.0 | 0.1 | 0.2 | -0.1 | -0.0 | -0.1 |
| g05 | very strong weight decay | 0.2 | -1.0 | -0.0 | 0.0 | -1.3 | -1.5 | -0.2 | 0.1 | -0.4 |
| g06 | no dropout | 1.2 | 2.2 | 0.1 | 0.0 | 4.0 | -0.9 | 4.5 | 0.4 | 0.8 |
| g07 | more dropout | 0.3 | 6.9 | 0.1 | 0.0 | 3.1 | -0.2 | -0.3 | 0.7 | 1.2 |
| g08 | much dropout | 5.4 | 6.9 | -0.2 | 0.0 | 9.0 | 0.5 | 4.1 | 0.7 | 1.7 |
| g09 | L2 in place of decoupled decay | -0.7 | 2.1 | 0.1 | 0.0 | 0.6 | -3.9 | 0.8 | -1.7 | 1.5 |
| g10 | strong L2 | -0.1 | 6.9 | 0.1 | 0.0 | 10.9 | -1.8 | 2.2 | 0.6 | 1.7 |
| g11 | lower learning rate | -0.7 | 6.9 | 0.1 | 0.0 | 1.6 | -1.0 | -1.1 | 0.2 | 0.6 |
| g12 | higher learning rate | 0.7 | -0.8 | 0.1 | -1.4 | 0.7 | -0.6 | 2.7 | 0.7 | -0.0 |

The curves of each setting (training loss and validation error per epoch) are in `curves_summary.csv` and as 9 figures in `figures/`. `adam` with a weight decay is an L2 penalty in the gradient: it is not the same strength as the decoupled decay of `adamw` with that number.

## What the fits chose

| arm | level | config | fits | median_epochs | at_the_cap | no_step |
|---|---|---|---|---|---|---|
| PF | outer | g09 | 10 | 32.500 | 1 | 0 |
| PF | outer | g12 | 8 | 25.000 | 0 | 0 |
| PF | outer | g05 | 5 | 36.000 | 1 | 0 |
| PF | outer | g06 | 4 | 5.500 | 0 | 0 |
| PF | outer | g07 | 3 | 37.000 | 0 | 0 |
| PF | outer | g08 | 2 | 14.500 | 0 | 0 |
| PF | outer | g11 | 2 | 21.000 | 0 | 0 |
| PF | outer | g01 | 1 | 16.000 | 0 | 0 |
| PF | outer | g04 | 1 | 4.000 | 0 | 0 |

`at_the_cap` = fits whose number of epochs is the cap; `no_step` = fits that chose the frozen network.

## The seeds

| data_set | arm | seeds | rmse_lowest | rmse_highest | r2_lowest | r2_highest | rmse_of_the_mean | r2_of_the_mean |
|---|---|---|---|---|---|---|---|---|
| kenya_oaf | PF | 3 | 1.620 | 1.682 | 0.028 | 0.099 | 1.623 | 0.096 |
| malawi_2022 | PF | 3 | 1.510 | 1.657 | 0.314 | 0.430 | 1.538 | 0.409 |
| malawi_2023 | PF | 3 | 1.468 | 1.495 | 0.059 | 0.093 | 1.477 | 0.081 |
| malawi_oaf_2020 | PF | 3 | 1.276 | 1.298 | 0.131 | 0.161 | 1.272 | 0.166 |
| rwanda_oaf | PF | 3 | 2.300 | 2.322 | -0.032 | -0.013 | 2.296 | -0.009 |
| tanzania_oaf | PF | 3 | 1.654 | 1.757 | 0.026 | 0.137 | 1.668 | 0.123 |
| zambia_oaf | PF | 3 | 1.498 | 1.723 | -0.152 | 0.129 | 1.521 | 0.102 |
| zimbabwe_2024 | PF | 3 | 0.898 | 0.907 | 0.188 | 0.204 | 0.901 | 0.199 |
| zimbabwe_lacuna | PF | 3 | 1.708 | 1.726 | 0.276 | 0.291 | 1.701 | 0.296 |

## Shuffled yields (the leak test)

| data_set | arm | n_fields | r2 | rank_inside | r2_limit | rank_limit | flag |
|---|---|---|---|---|---|---|---|
| kenya_oaf | M_shuffled | 15,328 | -0.000 | -0.012 | 0.001 | 0.041 | NO |
| kenya_oaf | PF_shuffled | 15,328 | -0.001 | -0.010 | 0.001 | 0.041 | NO |
| kenya_oaf | S1+PF_shuffled | 15,328 | -0.000 | -0.023 | 0.001 | 0.041 | NO |
| kenya_oaf | S1+_shuffled | 15,328 | -0.000 | -0.022 | 0.001 | 0.041 | NO |
| malawi_2022 | M_shuffled | 416 | 0.000 | 0.043 | 0.038 | 0.247 | NO |
| malawi_2022 | PF_shuffled | 416 | -0.009 | 0.059 | 0.038 | 0.247 | NO |
| malawi_2022 | S1+PF_shuffled | 416 | -0.012 | 0.032 | 0.038 | 0.247 | NO |
| malawi_2022 | S1+_shuffled | 416 | -0.012 | 0.032 | 0.038 | 0.247 | NO |
| malawi_2023 | M_shuffled | 205 | -0.008 | -0.036 | 0.078 | 0.362 | NO |
| malawi_2023 | PF_shuffled | 205 | -0.012 | -0.052 | 0.078 | 0.362 | NO |
| malawi_2023 | S1+PF_shuffled | 205 | -0.033 | -0.089 | 0.078 | 0.362 | NO |
| malawi_2023 | S1+_shuffled | 205 | -0.026 | -0.099 | 0.078 | 0.362 | NO |
| malawi_oaf_2020 | M_shuffled | 1,390 | -0.002 | -0.003 | 0.012 | 0.132 | NO |
| malawi_oaf_2020 | PF_shuffled | 1,390 | -0.003 | 0.003 | 0.012 | 0.132 | NO |
| malawi_oaf_2020 | S1+PF_shuffled | 1,390 | -0.001 | -0.013 | 0.012 | 0.132 | NO |
| malawi_oaf_2020 | S1+_shuffled | 1,390 | -0.001 | -0.005 | 0.012 | 0.132 | NO |
| rwanda_oaf | M_shuffled | 1,000 | -0.003 | -0.024 | 0.016 | 0.172 | NO |
| rwanda_oaf | PF_shuffled | 1,000 | -0.008 | -0.055 | 0.016 | 0.172 | NO |
| rwanda_oaf | S1+PF_shuffled | 1,000 | -0.006 | 0.001 | 0.016 | 0.172 | NO |
| rwanda_oaf | S1+_shuffled | 1,000 | -0.006 | 0.001 | 0.016 | 0.172 | NO |
| tanzania_oaf | M_shuffled | 1,580 | -0.005 | 0.011 | 0.010 | 0.126 | NO |
| tanzania_oaf | PF_shuffled | 1,580 | -0.006 | -0.022 | 0.010 | 0.126 | NO |
| tanzania_oaf | S1+PF_shuffled | 1,580 | -0.010 | -0.003 | 0.010 | 0.126 | NO |
| tanzania_oaf | S1+_shuffled | 1,580 | -0.010 | -0.003 | 0.010 | 0.126 | NO |
| zambia_oaf | M_shuffled | 1,037 | -0.006 | 0.018 | 0.015 | 0.160 | NO |
| zambia_oaf | PF_shuffled | 1,037 | -0.005 | 0.011 | 0.015 | 0.160 | NO |
| zambia_oaf | S1+PF_shuffled | 1,037 | -0.009 | 0.042 | 0.015 | 0.160 | NO |
| zambia_oaf | S1+_shuffled | 1,037 | -0.009 | 0.042 | 0.015 | 0.160 | NO |
| zimbabwe_2024 | M_shuffled | 1,944 | -0.002 | -0.020 | 0.008 | 0.141 | NO |
| zimbabwe_2024 | PF_shuffled | 1,944 | -0.003 | 0.010 | 0.008 | 0.141 | NO |
| zimbabwe_2024 | S1+PF_shuffled | 1,944 | -0.001 | 0.021 | 0.008 | 0.141 | NO |
| zimbabwe_2024 | S1+_shuffled | 1,944 | -0.001 | 0.021 | 0.008 | 0.141 | NO |
| zimbabwe_lacuna | M_shuffled | 1,720 | -0.003 | -0.027 | 0.009 | 0.125 | NO |
| zimbabwe_lacuna | PF_shuffled | 1,720 | -0.003 | -0.062 | 0.009 | 0.125 | NO |
| zimbabwe_lacuna | S1+PF_shuffled | 1,720 | -0.000 | -0.012 | 0.009 | 0.125 | NO |
| zimbabwe_lacuna | S1+_shuffled | 1,720 | -0.000 | -0.012 | 0.009 | 0.125 | NO |

## Time

| data_set | device | gpu | fields | P0_minutes | PF_minutes | PF_runs_made | PF_runs_from_the_store | torn_lines | shuffled_minutes | stacks_minutes |
|---|---|---|---|---|---|---|---|---|---|---|
| kenya_oaf | cuda | NVIDIA RTX 5000 Ada Generation | 15,328 | 0.060 | 45.500 | 336 | 144 | 0 | 3.400 | 1.200 |
| malawi_2022 | cuda | NVIDIA RTX 5000 Ada Generation | 416 | 0.000 | 0.000 | 0 | 480 | 0 | 0.000 | 0.300 |
| malawi_2023 | cuda | NVIDIA RTX 5000 Ada Generation | 205 | 0.000 | 0.000 | 0 | 480 | 0 | 0.000 | 0.200 |
| malawi_oaf_2020 | cuda | NVIDIA RTX 5000 Ada Generation | 1,390 | 0.020 | 9.000 | 336 | 144 | 0 | 0.700 | 0.600 |
| rwanda_oaf | cuda | NVIDIA RTX 5000 Ada Generation | 1,000 | 0.000 | 0.000 | 0 | 480 | 0 | 0.000 | 0.700 |
| tanzania_oaf | cuda | NVIDIA RTX 5000 Ada Generation | 1,580 | 0.030 | 12.500 | 336 | 144 | 0 | 0.900 | 0.700 |
| zambia_oaf | cuda | NVIDIA RTX 5000 Ada Generation | 1,037 | 0.000 | 0.100 | 8 | 472 | 0 | 0.600 | 0.600 |
| zimbabwe_2024 | cuda | NVIDIA RTX 5000 Ada Generation | 1,944 | 0.030 | 12.300 | 336 | 144 | 0 | 0.900 | 0.700 |
| zimbabwe_lacuna | cuda | NVIDIA RTX 5000 Ada Generation | 1,720 | 0.020 | 9.200 | 336 | 144 | 0 | 0.700 | 0.700 |

## Files

`metrics.csv`, `paired.csv`, `choices.csv`, `chosen.csv`, `curves_summary.csv`, `best_per_setting.csv`, `seeds.csv`, `shuffle_flags.csv`, `timing.csv`, `figures/`; row-level (not in git): `predictions.parquet`, `curves.parquet`, `parts/` (with the inner predictions and the vectors of the frozen network), `cache/`, `run.log`.

## Made from

Pictures of this season: the cleaning table team_full_year_pictures.parquet, 10 bands, 12 calendar months of the season year (month 1 = January; the data file has months of the season) (OTHER months or values than the data file). So the models on monthly bands get 10 bands, not the twelve of the plain run. 36,938 clear season months of the data file, on 12,111 fields, lie in another calendar year (the start of a season that begins in the year before): the cleaning table has no month for them, and it has the months after the harvest. So "the peak of the season" of a model on indices is here the peak of the calendar year.

Code `a159a9a2394f` (all files under `src/cropyield`), script `None` `None`, data file `f3fa0c9813f6`, cleaning table: team_full_year_pictures.parquet. `python scripts/run_all.py --status` says if these are still the files of today; if not, this receipt is stale.
