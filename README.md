# Between villages or inside them?

What satellite pictures can tell us about smallholder maize yield in Africa (DSC 291 final project).

This repository holds the code that makes the paper, the saved results, and the paper itself.
Everything that the paper does not use is in `old/` (nothing was deleted; `old/MOVED.csv` says what went where).

## Where things are

```
src/cropyield/      the functions: data, features, splits, models, ladder, scores, extra, finetune
scripts/            the experiments of the paper, one folder per stage (see the map below)
results/            what each script wrote; the folder name = the name of the script
report/             the paper: main.tex, sections/, generated/ (tables), figures/, main.pdf
tests/              fast tests: the lock, the 2 km gap, the score math, the layout
notebook/           curate_dataset.ipynb (the cleaning, with text) and walkthrough.ipynb
data/               the data files (not in git)
old/                everything else: earlier experiments, reports, notes, the code before the clean-up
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
A chart has the number of the script that draws it (`54_bend.png` comes from `54_why_figures.py`).
The text of the code says "piece 22" for the script with number 22.

## The map: script -> results -> paper

| Script (`scripts/`) | Writes (`results/`) | In the paper |
|---|---|---|
| `0_data/05_data.py` | `05_data` | counts of fields and locked fields (Section 3) |
| `0_data/06_folds.py` | `06_folds` | the four splits, km to the nearest training field (Sections 3, 4) |
| `1_rq1_value/11_first_ladder.py` | `11_first_ladder` | place, then place + pictures; pieces 14 and 21 read it |
| `1_rq1_value/12_foundation_models.py` | `12_foundation_models` | frozen foundation models; pieces 14 and 21 read it |
| `1_rq1_value/13_finetune.py` (GPU) | `13_finetune` | the fine-tuned network PF (see "Not rebuilt here") |
| `1_rq1_value/14_ladder.py` | `14_ladder` | the ladder L0-L4: **Table 5**, **Figures 3, 9**; the scores in Tables 3, 6 |
| `1_rq1_value/15_finetune_facts.py` (GPU) | `15_finetune_facts` | the network and its training: **Figures 1, 4**, **Tables 3, 10** |
| `2_rq2_where/21_why.py` | `21_why` | the wrong-year test: **Table 11**, Figure 5 (panel c) |
| `2_rq2_where/22_where.py` | `22_where` | between/inside split: **Table 6**, **Figure 5**; two cuts of one field: **Table 12** |
| `3_rq3_travel/31_targets.py` | `31_targets` | the three targets, at home and abroad: **Table 7**, Figure 12 |
| `3_rq3_travel/32_transfer_split.py` | `32_transfer_split` | the three targets in a held-out country: **Table 7**, **Figures 10, 12** |
| `3_rq3_travel/33_why_centring.py` | `33_why_centring` | why village centring works: **Figures 6, 7, 11, 13**, Table 8 |
| `3_rq3_travel/34_pool_heterogeneity.py` | `34_pool_heterogeneity` | numbers in the text: the training pool |
| `3_rq3_travel/35_size_matched.py` | `35_size_matched` | Appendix G.9: local fields against foreign fields |
| `3_rq3_travel/36_objective_everywhere.py` | `36_objective_everywhere` | numbers in the text: every representation, the stack of ten |
| `3_rq3_travel/37_nonlinear_heads.py` (GPU) | `37_nonlinear_heads` | trees and networks: **Table 8**, **Figures 14, 15** |
| `4_rq4_use/41_visit_lists.py` | `41_visit_lists` | visit lists: **Figure 8**, numbers of Section 5.4 |

The figures and tables are made from these saved results. No model is fitted.

| Script (`scripts/`) | Makes |
|---|---|
| `5_figures/51_ladder_figures.py` | Figures 3, 9 |
| `5_figures/52_finetune_figures.py` | Figures 1, 4 |
| `5_figures/53_where_figures.py` | Figure 5 |
| `5_figures/54_why_figures.py` | Figures 2, 6, 7, 10, 11, 12, 13, 14, 15 (Figure 2 is a drawing, no data) |
| `5_figures/55_visit_figures.py` | Figure 8 |
| `6_tables/61_make_model_tables.py` | Tables 3, 10 |
| `6_tables/62_make_rq1_table.py` | Table 5 |
| `6_tables/63_make_rq2_tables.py` | Tables 6, 11, 12 |
| `6_tables/64_make_rq3_table.py` | Table 7 |
| `6_tables/65_make_rq3_family_table.py` | Table 8 |

The charts go to `results/figures/paper/`; `run_all.py` copies those that the paper includes to `report/figures/`.
The tables go to `report/generated/`. Tables 1, 4 and 9 are written by hand in `report/sections/`.
Tables 2, 13 and 14: see "Not rebuilt here".

Four files have no number. A script loads them; they are not steps of the run:

- `scripts/0_data/curation_optics.py`: the band math of the cleaning (piece 01 and the notebook load it).
- `scripts/3_rq3_travel/ordinal_target.py`: the rank target (piece 36 loads it).
- `scripts/4_rq4_use/visit_rules.py`: the rules of the visit lists (pieces 33 and 41 load them).
- `scripts/5_figures/figure_style.py`: colours and fonts of the charts (piece 54 loads it; 51, 52, 53, 55 load 54).

The pieces behind each method of the paper:

- **Spatial folds, lock, 2 km gap:** `src/cropyield/splits.py`, `scripts/0_data/06_folds.py`, `scripts/0_data/04_spatial_folds.py`.
- **Bootstrap (village blocks) and all scores:** `src/cropyield/scores.py`.
- **Village centring (the centred target):** `scripts/3_rq3_travel/31_targets.py` (`centre_in_cells`, `make_targets`).
  Pieces 33, 34, 36 and 37 load these functions. Piece 35 has its own copy of them. Piece 32 reads the saved
  predictions of piece 31.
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

The experiments read `data/team_data_open_v1.duckdb` and `data/clean/team_full_year_pictures.parquet`
(see `src/cropyield/data.py`). The fine-tuning (pieces 13 and 15) also reads the Presto weights
`data/models/presto/default_model.pt`.

Pieces 01, 02 and 03 were each run once into a temporary folder. The output was equal to the file on disk
(for 02: 25 of 26 tables; the last table holds the time of the run). Piece 01 writes into the folder of `--out`
(default `data/curated/pamely_felix`); 02 needs `--overwrite` and 03 needs `--force` to replace a file.
So `run_all.py` lists these steps and does not run them.

## How to run

From the repository folder. `run_all.py` and `pytest` find the functions by themselves. For one script alone,
set `PYTHONPATH=src` (or install the package once: `pip install -e .`; extras `gpu`, `download`, `test`).

```
python run_all.py --list         # the order, and nothing else
python run_all.py paper          # all figures and tables from the saved results (about 1 minute)
python run_all.py rq2            # one stage: data, rq1, rq2, rq3, rq4, figures, tables
python run_all.py 22             # one piece
python run_all.py                # every laptop step, in order (about 8 hours)
python run_all.py gpu            # only the GPU steps: pieces 13, 15 and 37
python run_all.py all            # every step in order, the GPU steps too
python -m pytest                 # the tests (about 30 seconds)
```

The GPU steps need a Python with `torch` and `lightgbm`: start `run_all.py` with that Python. Without them, the
laptop steps read the saved results of the GPU steps.
One script alone: `PYTHONPATH=src python scripts/2_rq2_where/22_where.py`.
The paper: in `report/`, run `pdflatex main`, `bibtex main`, `pdflatex main`, `pdflatex main` (20 pages).

## The lock

Fold 0, and each field within 2 km of it, is the final test set. No model and no score sees it.
The open copy of the data file has no yield for these fields, so the experiments cannot read one.
The full data file `data/team_data_full_v1.duckdb` and the curated table `data/clean/full_year.parquet`
do hold these yields: do not compute a number over all their rows.

## Not rebuilt here (say this in the audit)

- **Fine-tuned network (PF).** The PF numbers of the paper come from one saved GPU run,
  `results/13_finetune_gpu_run/`. It was made with the earlier build of the code
  (`old/archive/clean_build_28nov/`), where the piece had the number 11: its logs and its receipt say "piece 11".
  `scripts/1_rq1_value/13_finetune.py` with `src/cropyield/finetune.py` is the short rewrite of that code.
  The rewrite was not run again in full.
- **Three tables.** `report/generated/tab_data.tex` (Table 2), `tab_country.tex` (Table 13) and
  `tab_weakest.tex` (Table 14) were made by the old project. No script in this repository writes them.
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
| 00c | 02 | | 30 | 22 | | 09 | `visit_rules.py` |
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

## What is in `old/`

A text that names "old piece" 03, 05, 05b, 05c, 07b, 09, 12-14 or 16-19 means a script in `old/experiments/`
(piece 09 lives on as `visit_rules.py`).

| Folder | What |
|---|---|
| `old/experiments`, `old/results` | old pieces 03, 05, 05b, 05c, 07b, 12-14, 16-19 and their results; the tables of old piece 09; the talk versions of the charts; run logs: not in the paper |
| `old/code_before_cleanup_3dec` | the code as it was before this clean-up |
| `old/archive` | the earlier build (28 Nov) and older scripts |
| `old/docs` | CODE.md, GLOSSARY.md, THEORY.md, TRANSFER_PRINCIPLE.md, the old README and run_all.py |
| `old/paper_full_proofs_3dec`, `old/paper_unused` | the long proofs of Appendix G; parts of the paper that are not used (two tables, and the chart `54_every_family.png` of a figure that is commented out) |
| `old/reports`, `old/report_results_pdf_30nov`, `old/research_notes`, `old/checks` | earlier reports, notes and checks |
