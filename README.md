# Between villages or inside them?

What satellite pictures can tell us about smallholder maize yield in Africa (DSC 291 final project).

This repository holds the code that makes the paper, the saved results, and the paper itself.
The numbered pipeline uses the supplied inputs in `data/` and the outputs in `results/`. The historical archive in `old/` is optional.

## Where things are

```
src/cropyield/      the functions: data, features, splits, models, ladder, scores, extra, finetune
scripts/            the experiments of the paper, one folder per stage (see the map below)
results/            what each script wrote; the folder name = the name of the script
report/             the paper: main.tex, sections/, generated/ (tables), figures/, main.pdf
tests/              fast tests: the lock, the 2 km gap, the score math, the layout
notebook/           curate_dataset.ipynb (the cleaning, with text), walkthrough.ipynb (one data set, step by step),
                    check_by_hand.py (the lock, the split, the stack and the scores, made again with plain numpy),
                    my_tests.py (a set-up on two small data sets, for your own tests of the RQ3 and RQ4 code)
data/               the data files (not in git)
old/                historical experiments, reports and notes (optional for every active stage)
run_all.py          runs the scripts in order
```

## The numbers

The number at the start of a script name = the digit of its stage + its step. The order of the numbers is the
order of the run, and the stage digit follows the sections of the paper:

| Digit | Folder | Paper |
|---|---|---|
| 0x | `scripts/0_data` | Section 3, Data |
| 1x | `scripts/1_rq1_value` | Section 5.1, RQ1 Value |
| 2x | `scripts/2_rq2_where` | Section 5.2, RQ2 Where |
| 3x | `scripts/3_rq3_travel` | Section 5.3, RQ3 Travel |
| 4x | `scripts/4_rq4_use` | Section 5.4, RQ4 Use |
| 5x | `scripts/5_figures` | every figure |
| 6x | `scripts/6_tables` | every generated table |

A results folder has the name of its script (`scripts/2_rq2_where/22_where.py` writes `results/22_where/`).
A chart has the number of the script that draws it (`54_why_centring.png` comes from `54_why_figures.py`).
The text of the code says "piece 22" for the script with number 22.

**Hard rule: every number in the PDF comes from a script in `scripts/`.** That is a saved result in `results/`
that a script writes (or prints), a table that a `6x` script writes into `report/generated/`, a chart that a `5x`
script draws, or a setting in the code (`scripts/`, `src/cropyield/`). Exempt: the mathematical derivations and their
toy examples, and numbers quoted from cited papers. A number with no such source leaves the paper; `old/` is not a
source. `tests/test_layout.py` checks the tables and the charts of the paper; the numbers in the text are checked by
hand against the printed output of the scripts.

## The map: script -> results -> paper

| Script (`scripts/`) | Writes (`results/`) | In the paper |
|---|---|---|
| `0_data/05_data.py` | `05_data` | counts of fields and locked fields, harvest years, open fields per season: **Table 2** (through piece 66) |
| `0_data/06_folds.py` | `06_folds` | the four splits, km to the nearest training field (Sections 3, 4) |
| `1_rq1_value/11_first_ladder.py` | `11_first_ladder` | place, then place + pictures; pieces 14 and 21 read it |
| `1_rq1_value/12_foundation_models.py` | `12_foundation_models` | frozen foundation models; pieces 14 and 21 read it |
| `1_rq1_value/13_finetune.py` (GPU) | `13_finetune` | the fine-tuned network PF (see “Fine-tuning inputs” below) |
| `1_rq1_value/14_ladder.py` | `14_ladder` | the ladder L0-L4: **Table 5**, **Figures 3, 9**; the scores in Tables 3, 6 |
| `1_rq1_value/15_finetune_facts.py` (GPU) | `15_finetune_facts` | the network and its training: **Figures 1, 4**, **Tables 3, 9** |
| `2_rq2_where/21_why.py` | `21_why` | the wrong-year test: **Table 10**, Figure 5 (panel c) |
| `2_rq2_where/22_where.py` | `22_where` | between/inside split: **Table 6**, **Figure 5**; two cuts of one field: **Table 11** |
| `3_rq3_travel/31_targets.py` | `31_targets` | the 8 linear heads x 3 targets and their stack, at home and abroad (the predictions of RQ3; piece 41 reads them); the stack per survey: **Figure 6** (panel b), **Table 13**; the stack weights: **Table 14** |
| `3_rq3_travel/32_transfer_split.py` | `32_transfer_split` | rank of village means and rank inside villages, the three targets, home and abroad for the stack and each head: **Figures 6 and 7**, **Tables 7 and 13**; [Figure 7](report/figures/54_three_targets.png) |
| `3_rq3_travel/33_why_centring.py` | `33_why_centring` | why village centring may help, on each of the 8 heads (which side to centre, where the inputs vary, a country classifier): **Figure 10** |
| `3_rq3_travel/34_tuning_checks.py` | `34_tuning_checks` | earlier label construction, source-country folds for penalties or weights, and all 17 fixed penalties under both weight rules (Appendix G.3) |
| `3_rq3_travel/35_cluster_check.py` | `35_cluster_check` | same historic open fields and target definitions, five spatial cluster folds for local predictions, penalties and stack weights (Appendix G.3) |
| `4_rq4_use/41_visit_lists.py` | `41_visit_lists` | visit lists in a held-out country (the RQ3 stack on tonnes and centred; chance; the same stack in local buffered spatial folds): **Figure 8**, **Table 12**, the numbers of Section 5.4 |

The figures and tables are made from these saved results. No model is fitted.

| Script (`scripts/`) | Makes |
|---|---|
| `5_figures/51_ladder_figures.py` | Figures 3, 9 |
| `5_figures/52_finetune_figures.py` | Figures 1, 4 |
| `5_figures/53_where_figures.py` | Figure 5 |
| `5_figures/54_why_figures.py` | Figures 2, 6, 7, 10 and 11 (pooling illustration, transfer scores, eight-head comparison, centring checks and ridge-penalty sensitivity) |
| `5_figures/55_visit_figure.py` | Figure 8 (two paired recall comparisons) |
| `6_tables/61_make_model_tables.py` | Tables 3, 9 |
| `6_tables/62_make_rq1_table.py` | Table 5 |
| `6_tables/63_make_rq2_tables.py` | Tables 6, 10, 11 |
| `6_tables/64_make_rq3_table.py` | Tables 7, 13, 14 |
| `6_tables/65_make_rq4_table.py` | Table 12 |
| `6_tables/66_make_data_table.py` | Table 2 |

Chart scripts write to `results/figures/paper/`. The runner copies the charts cited in the manuscript to `report/figures/`.
The tables go to `report/generated/`. Tables 1, 4 and 8 are written by hand in `report/sections/`.

Two helper files under the stage directories have no number:

- `scripts/0_data/curation_optics.py`: the band math of the cleaning (piece 01 and the notebook load it).
- `scripts/5_figures/figure_style.py`: colours and fonts of the charts (pieces 54 and 55 load it; 51, 52, 53 load 54).

The pieces behind each method of the paper:

- **Spatial folds, lock, 2 km gap:** `src/cropyield/splits.py`, `scripts/0_data/06_folds.py`, `scripts/0_data/04_spatial_folds.py`.
- **Bootstrap (village blocks) and all scores:** `src/cropyield/scores.py`.
- **Village centring (the centred target):** `scripts/3_rq3_travel/31_targets.py` (`centre_in_cells`, `make_targets`, `target_values`).
  Piece 33 loads these functions. Piece 32 reads the saved predictions of piece 31.
- **Models and the stack:** `src/cropyield/models.py`, `src/cropyield/ladder.py`.
- **Fine-tuning of Presto:** `src/cropyield/finetune.py` (the upstream network is `presto_single_file.py`).

## The data chain

```
Sentinel-2 download      scripts/0_data/sentinel2_download/        -> two pass archives (kept for reference, not re-run)
(old project)                                                      -> data/team_data_full_v1.duckdb   (the team's data file)
01_clean_dataset.py      the cleaning (same code as the notebook)  -> full_year.parquet; a copy is data/clean/full_year.parquet
02_open_copy.py          blanks the yield of each locked field     -> data/team_data_open_v1.duckdb
03_pictures_table.py     the pictures of the kept fields, no yield -> data/clean/team_full_year_pictures.parquet
04_spatial_folds.py      --check: folds, lock and 2 km gap agree with the data file
```

Zida's all-year spatial partition (commit `b8ab8a0`) is available for the fold sensitivity check.
From the repository root, run `python -m cropyield.spatial_cluster_folds` with `PYTHONPATH=src`.
It builds or checks `data/evaluation/all_year_spatial_clusters/folds.parquet` using the retained
coordinates and identifiers. Fields linked by a chain of distances up to 2 km stay together
across seasons and surveys. On the 36,232 retained records this produces 2,530 clusters and a
minimum distance of 2.000391 km between fields in different folds.

For a development fit, `spatial_cluster_folds.attach(data.load_fields())` keeps the 25,648
historically open records in their original order and adds `cluster_fold`. All five values
(0 through 4) of this new column can serve as test folds on that cohort. The original
`fold`, lock and buffers determine which labels are open. The full manifest includes
coordinates for 10,584 historically locked records to join chains across the survey area.
The largest cluster can make the new folds unequal in size. Piece 35 uses this second partition for the
transfer and visit-list sensitivity. The published RQ1 Presto run and its downstream ladder use the original
four buffered folds. All 36 archived survey-by-fold test sets match the primary assignments exactly,
and their out-of-fold weight inputs cover the corresponding training rows. The five-fold partition has
different test memberships in every survey. A fine-tuning result on it would require training and
selecting epochs on those folds.

The experiments read `data/team_data_open_v1.duckdb` and `data/clean/team_full_year_pictures.parquet`
(see `src/cropyield/data.py`). The fine-tuning (pieces 13 and 15) also reads the Presto weights
`data/models/presto/default_model.pt`.

Pieces 01–03 can be rebuilt into separate output paths to verify the supplied inputs. In the release check,
piece 02 reproduced all 26 open tables apart from the build timestamp. Piece 03 reproduced the supplied
picture file byte for byte from the supplied curated table. Starting one step earlier with piece 01 gave the
same field IDs and missingness, with a maximum absolute optical difference of 5.96 × 10⁻⁸. The reported
model fits use the supplied picture file. Piece 01 writes into the folder of `--out`
(default `data/curated/pamely_felix`); 02 needs `--overwrite` and 03 needs `--force` to replace a file.
The runner lists these input-building steps separately. With only the team's full database supplied,
the following commands build the inputs in order from the repository root.

```sh
python scripts/0_data/01_clean_dataset.py
python scripts/0_data/02_open_copy.py
python scripts/0_data/03_pictures_table.py data/curated/pamely_felix/full_year.parquet --months calendar
python scripts/0_data/04_spatial_folds.py --check
```

With the supplied open database and picture file already present, begin with `python run_all.py`.

## How to run

From the repository folder. `run_all.py` and `pytest` find the functions by themselves. For one script alone,
set `PYTHONPATH=src` (or install the package once: `pip install -e .`; extras `gpu`, `download`, `test`).

```
python run_all.py --list         # the order, and nothing else
python run_all.py paper          # paper figures and tables from the saved aggregate results
python run_all.py talk           # the presentation versions in results/figures/talk/
python run_all.py rq2            # one stage: data, rq1, rq2, rq3, rq4, figures, tables
python run_all.py 22             # one piece
python run_all.py                # every laptop step, including the nested tuning checks
python run_all.py gpu            # only the GPU steps: pieces 13 and 15
python run_all.py all            # every step in order, the GPU steps too
python -m pytest                 # the tests (about 30 seconds)
```

The GPU steps need Python with `torch`. The laptop pipeline uses saved fine-tuning outputs in `results/`.
All paper figures and generated tables can be rebuilt from the committed aggregate outputs with `python run_all.py paper`.
`python -m pytest tests/test_paper_rebuild.py` exercises the paper and talk entry points in a fresh directory
containing only source files and public aggregate results. The model and split tests also use the supplied data.
One script alone: `PYTHONPATH=src python scripts/2_rq2_where/22_where.py`.
The paper: in `report/`, run `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main`.

## Rebuild the transfer and visit analyses

Run `python run_all.py 31 32 33 34 35 41 54 55 64 65` from the repository folder with the open data and stored
embeddings. This refits the models and rebuilds the RQ3/4 outputs. The fit in piece 34 can take longer than
the other checks because it repeats the nested fits. To redraw from the aggregate tables already on disk,
use `python run_all.py 54 55 64 65` and rebuild the PDF.

Piece 31 retains spatial folds for tuning ridge penalties and generating predictions to fit the stack weights.
It rebuilds the transformed response from the fitting rows after each split and its buffer. The final
per-head choices are in `results/31_targets/alphas.csv`. Piece 34 reads the primary country predictions
and reruns the earlier version with fixed outer labels, [Felix's five-country penalty rule](https://github.com/JinZida/DSC291DSSD/commit/e8a27a3ca72a23a92ba9a27503b5e5e1b6e08760), a separate
seven-country rule for the weight predictions, and the 17 fixed penalties. Both stack scores and
paired differences are in `results/34_tuning_checks/protocols.csv` and `fixed_lambda.csv`. The
`change_from_primary` columns compare procedures on the same fields and village draws. These are
exploratory checks on the development folds. No held-out result selects a configuration.

Piece 35 joins [Zida’s all-year spatial cluster manifest](https://github.com/JinZida/DSC291DSSD/commit/b8ab8a0540a328ee646a213c5eac9113f73e8040) by field-season ID to the original open fields.
It retains the historical lock and uses the five new cluster IDs, including zero, for development.
The six outer test countries are unchanged. Alongside the six foreign fits, it refits within each survey
to test local transfer differences on the same fields. See `results/35_cluster_check/comparison.csv`
for the three targets, both evaluation settings and paired changes from the primary procedure.
The adjacent `fold_counts.csv` gives per-survey counts in the original open cohort and lock for each new fold.

For a complete second set of head and penalty outputs under Felix's rule, set
`CROPYIELD_COUNTRY_INNER=country` **for pieces 31 and 33 only**. They write to the respective
`country_inner/` subdirectories. This optional run is independent of piece 34. In PowerShell use
`$env:CROPYIELD_COUNTRY_INNER = 'country'`, run `python run_all.py 31 33`, then
`Remove-Item Env:CROPYIELD_COUNTRY_INNER`. Local fits retain the spatial rule.
To score the saved predictions of piece 34 again, set `PYTHONPATH=src` and run
`python scripts/3_rq3_travel/34_tuning_checks.py --score-only`.

## The lock

Fold 0 and its 2 km buffer are excluded from the current fits and scores. An earlier evaluation
included some fields in the current lock. See the [history of the holdout](old/research_notes/What%20transfers%20across%20maize%20fields/questions.md).
The open copy of the data file has no yield for these fields, so the experiments cannot read one.
The full data file `data/team_data_full_v1.duckdb` and the curated table `data/clean/full_year.parquet`
do hold these yields: do not compute a number over all their rows.

## Check it yourself

`notebook/check_by_hand.py` makes four things again with plain numpy, pandas and scipy, with no function of this
repository: the lock, the split with its 2 km rule, the weights of the top stack, and the scores. Each number must
be equal to the saved one.

```
python notebook/check_by_hand.py                    # malawi_2023, test fold 1
python notebook/check_by_hand.py kenya_oaf 3        # any data set and fold
python -m pytest tests/test_basics.py               # the probe: change every yield outside the training rows; no prediction moves
python scripts/0_data/04_spatial_folds.py --check   # the lock and the 2 km gaps, rebuilt from folds and positions
```

`notebook/walkthrough.ipynb` goes through one data set and one fold step by step, with the functions of `src/cropyield`.

How the folds were made. The column `fold` of the data file is frozen; the column `fold_rule` says which rule gave it.
A "village" is a group of fields chained by gaps under 2 km. 9,104 fields keep the fold of the first deal: the groups
were shuffled with a fixed seed, then the largest group went first into the smallest of 5 folds. 14,926 later fields
took the fold of the nearest of those fields within 2 km, 3,033 the most common fold of their group, and 9,169 fields
of whole new groups were dealt by the same rule. Only positions and group sizes enter: no yield. The code of that
deal is in the old project (file `folds_v3.py` of its `prep` package); this repository holds the result and the checks.
A village-season can have fields in two folds (232 of 1,801 in Kenya). The 2 km rule protects the test, not the name
of the village: no training field lies within 2 km of a test field.

## Fine-tuning inputs and run provenance

- **Fine-tuned network (PF).** The publication numbers use the saved GPU run in `results/13_finetune_gpu_run/`.
  Its receipt uses the earlier step number 11. Pieces 14, 15, 52 and 61 use a new run in `results/13_finetune/`
  when that directory exists and otherwise select the saved GPU run. Set `CROPYIELD_FINETUNE_SOURCE` to
  `current` or `archive` to select one explicitly. Pieces 14, 15 and 22 each save a small
  `finetune_source.json` identifying the run they used. After replacing a fine-tuning run, use a Python with
  `torch` to run `python run_all.py 14 15 22`, then `python run_all.py paper talk`. Figures and tables check
  these records before combining results. Rebuilding piece 14 requires the private per-field outer and inner
  predictions from the same run. The
  saved GPU layout stores the inner predictions in `parts/`. A new run of piece 13 creates them in the
  current layout. The printed figures use the public aggregate summaries.
- **The team's data file.** `data/team_data_full_v1.duckdb` was built in the old project from the two
  pass archives. The download code is here to read; it was not run in this repository
  (`scripts/0_data/sentinel2_download/README.md`).
- **Row-level results.** Git holds the tables of `results/` (csv, json). It does not hold the `*.parquet`
  files (one prediction per field) and the logs. A script that reads the predictions of an earlier piece
  needs these files on disk, or a new run of that piece.
- **The Presto weights** `data/models/presto/default_model.pt` are not in git (`data/` is ignored).

## The numbers before 3 December

The scripts had other numbers before (the order in which they were written). Notes, reports and logs in
`old/` use those numbers. `old/RENUMBERED.csv` lists each file that moved.

| Before | Now | | Before | Now | | Before | Now |
|---|---|---|---|---|---|---|---|
| 00b | 01 | | 08 | 21 | | 28 | 41 |
| 00c | 02 | | 30 | 22 | | 09 | `visit_rules.py` (historical) |
| 00d | 03 | | 06 | 31 | | 27 | 51 |
| 00e | 04 | | 20 | 32 | | 33 | 52 |
| 01 | 05 | | 23 | 33 | | 31 | 53 |
| 02 | 06 | | 22 | 34 | | 25 | 54 |
| 04 | 11 | | 15 | 35 | | 29 | 55 |
| 07 | 12 | | 21 | 36 | | `make_*` tables | 61 to 65 |
| 11 | 13 | | 24 | 37 | | | |
| 26 | 14 | | | | | | |
| 32 | 15 | | | | | | |

In four saved check tables (`reproduce.csv` of pieces 14, 34, 35 and 36) a column name or a folder name held
an old number. These names were changed to the new numbers. No number in these tables changed.

## Historical materials

The optional `old/` directory contains earlier code and results, the December 3 proofs, and research notes.
Its `MOVED.csv` and `RENUMBERED.csv` record the earlier reorganisation. The old plotting scripts and their
talk figures describe earlier versions of the analysis. The current paper and talk figures come from
`scripts/5_figures/`.

Earlier RQ3 analyses varied the source-country pool, matched sample sizes, compared nonlinear heads
and tested alternative objectives. Earlier RQ4 analyses used a range of visit quotas. The scripts,
tables and figures from that revision remain available in the [pre-consolidation source tree](https://github.com/JinZida/DSC291DSSD/tree/e8a27a3ca72a23a92ba9a27503b5e5e1b6e08760).
The current pieces 34 and 35 run the penalty and spatial-fold checks described above.
