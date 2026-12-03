# Which file holds which number

Each number of the paper must come from a file below. Folder: `results/chunks/piece_NN/`. A receipt
(`receipt.md`) shows the same numbers with words; a manifest (`manifest.json`) says what ran, on which data
and with which result of each check. Row-level files (`predictions.parquet`, `folds.parquet`) hold the
yield of each open field: they stay on the laptop and do not enter git.

In each table: `run` = `new` is the build (repaired rules). `old` only shows that the old numbers come
back. `shuffled` is the leak test. Use `new` for the paper.

Before you take a number: `python scripts/run_all.py --status` (or `STATUS.md` in this folder) says for
each piece if its tables are fresh. A stale table was made by other code or other inputs than those of
today: run the piece again first.

## By research question

| Question | What | File | Lines and columns |
|---|---|---|---|
| RQ1 Place | Pictures against the place model that knows the year, unseen villages | `piece_04/paired.csv` | `a` = `S1+`, `b` = `S0+`: `rmse_change_percent`, `_low`, `_high`, `rmse_p_holm` |
| RQ1 Place | What the year adds to the place model | `piece_04/paired.csv` | `a` = `S0+`, `b` = `S0` |
| RQ1 Place | Old rules against new rules, each model | `piece_04/old_new.csv` | one line per data set and model: `r2_old`, `r2_new`, `rmse_change_percent` |
| RQ1 Place | The steps random, village, region | `piece_05/ladder.csv` | one line per data set and step; `median_km_to_train` |
| RQ1 Place | The country step | `piece_05/country_step.csv` | `a` = a picture head (`A1`, `M`, `GL`), `b` = `R0` (the mean of the other countries) |
| RQ1 Place | A wider gap, with its size control | `piece_05b/metrics.csv`, `distance.csv`, `pictures.csv`, `kept.csv` | `split_type` = `gap_5km`, `size_5km`, ... |
| RQ1 Place | A new year in Kenya | `piece_05c/metrics.csv`, `paired.csv`, `by_year.csv` | |
| RQ1 Place | Distance from test to training fields | `piece_02/split_audit.csv` | `median_km_to_train` per data set and split |
| RQ2 Where | The exact split of R2, old predictions (22 Nov) | `piece_03/metrics.csv` | `s`, `r2_between`, `r2_inside`, `part_between`, `part_inside`, `share_in_large_cells` |
| RQ2 Where | The exact split, new stacks | `piece_04/metrics.csv` (`S0+`, `S1+`), `piece_07/metrics.csv` (`S6+`) | `run` = `new`; the same columns |
| RQ2 Where | Do the frozen foundation models add? | `piece_07/paired.csv` | `a` = `S6+`, `b` = `S1+` |
| RQ2 Where | The single foundation models | `piece_07/metrics.csv`, `with_a_vector.csv` | `arm` = `P`, `GL`, `GB`, `MK`, `AE`, `OE`, `TS`; AlphaEarth and TESSERA: read the fields with a vector |
| RQ2 Where | Do more inputs add? | `piece_07b/paired.csv`, `metrics.csv` | `a` = `S1x+`, `b` = `S1+` |
| RQ3 Why | The wrong-year test | `piece_08/wrong_year.csv`, `pairs.csv` | `true`, `wrong`, `shuffle` per data set and model |
| RQ3 Why | Two cuts of one field | `piece_08/ceiling.csv` | `scope` = `all`, `inside`; `reliability`, `share` |
| RQ3 Why, RQ4 Travel | Three targets times three inputs | `piece_06/ranks.csv`, `families.csv` | `setting` = `country` (held out) or `village`; main test `a` = `GLc`, `b` = `GL` |
| RQ4 Travel | Against the models with no picture | `piece_06/controls.csv` | `beats_every_control`, `p_holm` |
| RQ4 Travel | Boxes of 2 km in place of villages | `piece_06/boxes.csv` | point values |
| RQ4 Travel | The level in a new country | `piece_06/ranks.csv` | `arm` = `A1`, `M`, `GL`, `setting` = `country`: `r2`, `bias` |
| RQ5 Use | Visit lists, 10 to 50 % | `piece_09/visits.csv` | `setting`, `scope` (`whole`, `inside`), `visit`, `found`, `chance` |
| RQ5 Use | Lists against each other, a fifth visited | `piece_09/visit_pairs.csv`, `against_controls.csv` | |
| RQ5 Use | Local cuts | `piece_09/kshot.csv`, `kshot_pairs.csv` | `k` = 1, 2, 5, 10; `method` = `baseline`, `zero_shot`, `shifted` |

## By table and figure of the draft (`report/draft_v3` in the archive)

| Draft item | File |
|---|---|
| Table 3, the data sets | `piece_01/dataset_counts.csv` |
| Funnel (appendix B) | `piece_01/cleaning_funnel.csv` |
| Table 5, the ladder on village folds | `piece_04/metrics.csv`, `piece_04/paired.csv`, `piece_07/metrics.csv`, `piece_07/paired.csv` |
| Table 7 and Figure 7, the exact split | `piece_03/metrics.csv` (old predictions), `piece_04/metrics.csv` and `piece_07/metrics.csv` (new) |
| Table 8, two cuts | `piece_08/ceiling.csv` |
| Table 9, a new country | `piece_06/ranks.csv`, `piece_09/kshot.csv`, `piece_09/kshot_pairs.csv` |
| Table 10, heads on differences | `piece_06/ranks.csv`, `piece_06/families.csv`, `piece_06/controls.csv` |
| Table 11, the weakest fifth | `piece_09/visits.csv` (`visit` = 0.2), `piece_09/against_controls.csv` |
| Figure 4, the splits | `piece_02/split_audit.csv`, `piece_02/inner_audit.csv` |
| Figure 5, the steps of RQ1 | `piece_05/ladder.csv`, `piece_05/country_step.csv`, `piece_05b/metrics.csv` |
| Figure 6, the ladder with intervals | `piece_04/metrics.csv`, `piece_07/metrics.csv` (`r2_low`, `r2_high`) |
| Figure 8, the wrong year | `piece_08/wrong_year.csv` |
| Figure 9, three targets | `piece_06/ranks.csv` |
| Figure 10, visit curves | `piece_09/visits.csv` |
| Appendix E, extra inputs | `piece_07b/paired.csv` |
| Appendix E, 2 km boxes | `piece_06/boxes.csv` |
| Appendix, village-seasons in two folds | `piece_04/two_folds.csv` |

## The leak tests of each piece

| Piece | Shuffled yields | The direct probe (a yield outside the training rows must move no prediction) |
|---|---|---|
| 4, 7, 7b | `shuffle_flags.csv` | a village fold of Malawi 2023 |
| 5 | `shuffle_flags.csv` (random and region split; the village step is piece 4's) | one random fold and one region fold of Malawi 2023 |
| 5b | `shuffle_flags.csv` | a fold of Zambia with a 5 km gap |
| 5c | `shuffle_flags.csv` | one test year, on each 10th field of Kenya |
| 6 | `shuffle_flags.csv` | Rwanda held out; a village fold of Malawi 2023 |
| 8 | `shuffle_flags.csv` | a village fold of Malawi 2023 |
| 2 | - | distances: `split_audit.csv`, `inner_audit.csv` |

## What a file of the plan is called here

The plan of 25 Nov named `bootstrap_ci.csv` and `holm_tests.csv` for each piece. Here the intervals are
columns of `metrics.csv` (`*_low`, `*_high`), and the paired tests with Holm are `paired.csv` (or the
file named above). `distance_curve.csv` is `piece_05b/metrics.csv`; `visit_curves.csv` is
`piece_09/visits.csv`; `k_shot_curves.csv` is `piece_09/kshot.csv` with `kshot_pairs.csv`.
