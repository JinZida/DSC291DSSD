# How the code works

One question: **can satellite pictures tell the maize yield of a small field in Africa, better than
a map of where the field is?** Nine data sets, about 25,000 fields with a measured yield (t/ha).

## 1. The files

| File | What it does |
|---|---|
| `crop/data.py` | Loads the fields (one SQL query) and the pictures. Drops the locked fields. |
| `crop/features.py` | Makes the inputs of the picture models: `M` (bands and indices of each month) and `A1` (peak and mean of each index). |
| `crop/splits.py` | The train/test splits: village folds with a 2 km gap, regions, random, countries. |
| `crop/models.py` | The models: 6 place models, Ridge, boosted trees, the stack. |
| `crop/ladder.py` | The loop that fits every model on one split, then the stacks. |
| `crop/scores.py` | R2, RMSE, the split of R2 (between / inside villages), the rank inside villages, intervals, p values. |
| `crop/extra.py` | Terrain, soil and weather of each field. |
| `crop/finetune.py` | Presto with a small head, fine-tuned on our yields (needs a GPU). |
| `experiments/NN_*.py` | One script per piece of the paper. Each one reads top to bottom. |
| `notebook/walkthrough.ipynb` | The whole method on one small data set and one fold, line by line. Start here. |
| `checks/compare_with_old.py` | Proof: the new code gives the numbers of the old build (`results/COMPARISON.md`). |
| `tests/test_basics.py` | Five checks: the lock, the 2 km gap, the split of R2, a test yield never reaches a prediction, shuffled yields give no skill. |

## 2. The data: two files, never anything else

- `data/team_data_open_v1.duckdb`: the **open copy** of the team's data file. Fields, yields, folds,
  positions, stored vectors. The yields of the locked fields are not in it.
- `data/clean/team_full_year_pictures.parquet`: the team's pictures (10 bands x 12 months). No yield.

**The lock.** Fold 0 (a fifth of the villages) and each field within 2 km of it (10,584 fields) are
kept for one final test. `load_fields()` drops them. No model, no tuning and no score sees them.

## 3. The split

Villages were dealt once into 5 folds (frozen in the data file). Fold 0 is locked. For k = 1, 2, 3, 4:

    test  = the fields of fold k
    train = the fields of the other folds, minus each field within 2 km of a test field

A field near a test field could copy its neighbour's yield. That is why the 2 km gap exists.
Settings (the Ridge penalty, the stack weights) are chosen with the same rule one level down,
inside the train rows only ("inner folds").

## 4. The models

| Name | What it is |
|---|---|
| R0, R1, D, RG, SY, R1S | Place models, no picture: the mean yield of all, the 10 nearest, the district, the region, the season, the 10 nearest of the season |
| A1, M | Ridge on the season numbers / on the monthly bands and indices |
| G | Boosted trees on the monthly bands and indices |
| S0+ | Stack of the place models (a weighted sum, weights 0 or more) |
| S1+ | S0+ and the picture models: **S1+ against S0+ is the main question** |
| P, GL, GB, OE, AE, TS, MK | Frozen foundation models (stored vectors) with a Ridge head |

## 5. The scores

`R2 = s x R2_between + (1 - s) x R2_inside`: does a model find the good and the bad villages
(between), and does it order the fields of one village (inside)? Intervals come from 2,000 re-draws
of whole villages. Holm's rule corrects the p values for the 9 data sets.

## 6. How to run

From the repository folder, with Python 3.12 and `requirements.txt`:

    python run_all.py            # every experiment, in order (some hours)
    python run_all.py 04         # one experiment
    python -m pytest tests       # the five checks
    python checks/compare_with_old.py

To run one script by hand, PowerShell: `$env:PYTHONPATH = "."; python experiments/04_ladder.py`.

## 7. Where each number of the paper comes from

| Question | Experiment | File |
|---|---|---|
| Table 3, the data sets | 01 | `results/01_data/dataset_counts.csv` |
| Figure 4, the splits | 02 | `results/02_folds/split_audit.csv` |
| RQ1: do pictures add to place? (Table 5) | 04 | `results/04_ladder/paired.csv` (`a` = S1+, `b` = S0+) |
| RQ1: random, village, region, country | 05 | `results/05_steps/ladder.csv`, `country_step.csv` |
| RQ1: a wider gap | 05b | `results/05b_distance/metrics.csv` |
| RQ1: a new year (Kenya) | 05c | `results/05c_new_year/metrics.csv` |
| RQ2: the split of R2 (Table 7) | 03, 04, 07 | `results/03_old_scores/metrics.csv`, `results/04_ladder/metrics.csv`, `results/07_foundation_models/metrics.csv` |
| RQ2: do foundation models add? | 07 | `results/07_foundation_models/paired.csv` (`a` = S6+, `b` = S1+) |
| RQ2: do weather, soil, radar add? | 07b | `results/07b_extra_inputs/paired.csv` |
| RQ3/RQ4: three targets (Tables 9, 10) | 06 | `results/06_targets/ranks.csv`, `families.csv`, `controls.csv` |
| RQ3: the wrong year, two cuts (Table 8) | 08 | `results/08_why/wrong_year.csv`, `ceiling.csv` |
| RQ5: visit lists, local cuts (Table 11) | 09 | `results/09_use/visits.csv`, `kshot.csv` |
| Fine-tuned Presto | 11 | `results/11_finetune/metrics.csv` |

The old build (all its code, reviews and receipts) is in the git-ignored folder `archive/` and in
`C:\Dev\_graveyard\DSC291DSSD-clean-build-code-20261128.zip`. Its results are in `results/old_build/`.
