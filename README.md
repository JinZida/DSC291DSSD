# Between villages or inside them?

What satellite pictures can tell us about smallholder maize yield in Africa (DSC 291 final project).

Download the [paper](report/main.pdf). The [editable sections](report/sections) and [figures](report/figures) accompany it.
The [frozen-model submission](report/submission_before_presto.pdf) covers the four-rung model comparison
and the complete RQ3 and RQ4 analyses. Rebuild that edition from its frozen aggregates with `python run_all.py interim`.
The full build adds fine-tuned Presto after the common-split audit and records the run in `results/unified_run.json`.

## Reproduce the paper

Run from the repository root with the shared team database at `data/team_data_full_v1.duckdb` and the pretrained Presto weights at `data/models/presto/default_model.pt`. The frozen field assignment is included in the repository. Python 3.11 or later, the project dependencies, a CUDA-enabled PyTorch installation for the GPU run, and pdfLaTeX and BibTeX are used for the complete build. A database at a different path can be supplied with `CROPYIELD_DATA`. The loader checks its SHA-256 against the exact release.

```sh
python -m pip install -e ".[gpu,test]"
python run_all.py --list
python run_all.py all
```

The complete build prepares the development data, refits the models, draws the paper and talk figures, generates tables and numerical text, verifies the prediction files, and compiles [the paper](report/main.pdf). Running `python run_all.py` selects the same build. The optical features, embeddings, repeated crop cuts, outcomes, weather, and terrain all come from the same full database. Calendar imagery is cached locally after extraction. Each model stage works with the development rows alone. The historical archive under `old/` is optional.

## The lock

Zida's algorithm links field locations at most 2 km apart into connected groups across surveys and years. It assigns each group to one of five folds. The hash of the uncompressed CSV of field IDs, component IDs and fold IDs is `ec1063d62cda4a7d8903760213c0dbf59eb9591e6c03129cb2f0852cfd52bfdd`. The source database's SHA-256 is `17fe82d849c7afff71ff20152fff42b912458ffecc75dec1f54d2d67e6149fd9`. The release checks both. [Frozen assignments](protocol/zida_folds.csv.gz) · [Zida's implementation](https://github.com/JinZida/DSC291DSSD/commit/b8ab8a0540a328ee646a213c5eac9113f73e8040)

| Fold | Field-seasons | Use in this run |
|---:|---:|---|
| 0 | 4,509 | Sealed throughout |
| 1 | 4,508 | Development |
| 2 | 16,097 | Development |
| 3 | 6,594 | Development |
| 4 | 4,524 | Development |

The 36,232 retained field-seasons form 2,530 spatial groups. The closest pair in different folds is 2.000391 km apart. Keeping entire groups together results in unequal fold sizes. Of the 31,723 development field-seasons, 30,682 contribute to the nine scored surveys. Burundi and Uganda provide the other 1,041 for cross-country training. The village used for within-village ranking is the survey's village identifier. The spatial component can join several such villages across years or surveys. [Survey counts](results/05_data/dataset_counts.csv) · [Spatial audit](results/06_folds/split_audit.csv)

The database stores the original outcomes. The modelling loader first restricts the ID relation to folds 1–4 and joins those IDs inside DuckDB before returning yield values or repeated crop cuts. The same IDs select calendar imagery and model inputs. Fold 0 contributes locations to the spatial geometry. The paper reports development evaluations.

### Prior use of the sealed fields

Fold 0 was sealed for this unified run. Its full membership has previous modelling exposure. The audit joins the frozen map to the earlier development membership and the available historical cohort crosswalk. An ID-only SHA-256 check reconstructs exactly the 24,620 IDs in the previous release's scored predictions. The audit reads no sealed outcomes. The four rows below are mutually exclusive. [Field-level audit](results/06_folds/holdout_field_history.csv.gz) · [Counts by survey](results/06_folds/holdout_history.csv)

| Evidence for the 4,509 sealed field-seasons | Count |
|---|---:|
| In saved development predictions from the preceding release | 3,261 |
| Previously available as training-only source fields | 252 |
| Excluded by the previous release and linked to older cohorts with documented exposure | 366 |
| Excluded by the previous release, with no identified modelling use in the reviewed records | 630 |

The last category records the limit of the available history. It does not certify first-ever use of those fields. Earlier records include cohort-level evaluations and label summaries that cannot all be assigned to individual rows. No final-test score is reported here. [Preceding release](https://github.com/JinZida/DSC291DSSD/tree/10f5213309d75269c43218ad3dd8f4c4df79fd82) · [Historical notes](old/research_notes/What%20transfers%20across%20maize%20fields/questions.md)

An identifier-only review of 63 earlier prediction files located individual prediction records for 198 of the 366 legacy-linked fields. For the remaining 168, the available evidence establishes cohort membership. Each individual match records the source file, identifier type and a digest of the source key set. [Individual matches](protocol/earlier_prediction_witnesses.csv) · [Source inventory](protocol/historical_prediction_sources.csv)

## Walkthrough

1. **Build the development data.** Stage 01 exports the team's development-only curated full-year and pre-harvest tables. Stage 03 reconstructs the ten optical bands for each of twelve calendar months from the raw satellite records in the same database. Stage 04 independently reconstructs Zida's assignments from positions. Stages 05–06 count fields and audit geometry and exposure. [Curation notebook](notebook/curate_dataset.ipynb)
2. **Compare models on identical fields.** Within each scored survey, folds 1–4 take turns as the local test set. The other spatial folds supply training and inner validation. The ridge penalties, Presto configurations and epochs, and out-of-fold stack inputs use only those training rows. Stage 13 creates both the outer test predictions and the inner predictions needed to learn the weights. It records the split digest. Stages 14, 15 and 22 verify that they consume the same completed run. [Model walkthrough](notebook/walkthrough.ipynb)
3. **Test transfer to a country.** RQ3 evaluates six target countries. All surveys of the target country leave training together. The other countries' development fields retain their spatial IDs for penalty selection and the predictions used to learn the primary stack weights. In these data every spatial component lies in one country. The three target definitions are tonnes per hectare, a survey z-score, and the field's deviation from its village-season mean. Each primary fit forms its response from its own fitting rows. Stage 34 checks target timing and 17 fixed penalties. A separate comparison holds out each source country when learning stack weights, tunes every ridge head on spatial folds within its training sources, and reuses the primary destination head predictions. The script's `--country-weights-only` option reruns that comparison. [RQ3 fits](scripts/3_rq3_travel/31_targets.py) · [Tuning analysis](scripts/3_rq3_travel/34_tuning_checks.py)
4. **Translate predictions into visits.** RQ4 uses the saved out-of-sample predictions from RQ3 to rank fields inside a village-season. It measures how often the visit list reaches the lowest-yielding fields at a fixed visit budget. Stage 35 checks the IDs covered by each RQ3 prediction comparison. [Coverage audit](results/35_cluster_check/coverage.csv) · [Visit lists](scripts/4_rq4_use/41_visit_lists.py)
5. **Trace a number in the paper.** Model stages write the aggregate results. Stages 51–55 render plots from those aggregates, stages 61–66 generate tables, and stage 67 supplies the numerical text in the manuscript. The PDF uses the generated tables and the figures in `report/figures/`. [Numerical text](scripts/6_tables/67_paper_numbers.py) · [By-hand checks](notebook/check_by_hand.py)

## The stage map

| Script under `scripts/` | Output or role |
|---|---|
| `0_data/01_clean_dataset.py` | Full-year and pre-harvest curated tables in `data/curated/zida_development/` |
| `0_data/03_pictures_table.py` | Development-only calendar imagery in `data/evaluation/all_year_spatial_clusters/` |
| `0_data/04_spatial_folds.py` | Checks the frozen assignment against the full location data |
| `0_data/05_data.py` | Survey counts and cleaning funnel |
| `0_data/06_folds.py` | Spatial distances, fold roles and holdout history |
| `1_rq1_value/11_first_ladder.py` | Place, calendar and spectral baselines |
| `1_rq1_value/12_foundation_models.py` | Frozen foundation models and stacks |
| `1_rq1_value/13_finetune.py` | Presto fine-tuning and inner and outer predictions |
| `1_rq1_value/14_ladder.py` | Full model ladder including the new fine-tuned Presto |
| `1_rq1_value/15_finetune_facts.py` | Network training descriptions and summaries |
| `2_rq2_where/21_why.py` | Matched wrong-year imagery and crop-cut repeatability |
| `2_rq2_where/22_where.py` | Between-village and within-village prediction quality |
| `3_rq3_travel/31_targets.py` | Eight heads and their stack for each target, locally and abroad |
| `3_rq3_travel/32_transfer_split.py` | Ranking within and between villages |
| `3_rq3_travel/33_why_centring.py` | Centring the response or inputs and classifying country from imagery |
| `3_rq3_travel/34_tuning_checks.py` | Target timing, fixed penalties and source-country stack weights |
| `3_rq3_travel/35_cluster_check.py` | Prediction membership, duplicates, component separation and eligibility |
| `4_rq4_use/41_visit_lists.py` | Recall at the field-visit budget |
| `5_figures/51_ladder_figures.py` | Model ladder |
| `5_figures/52_finetune_figures.py` | Presto architecture and training |
| `5_figures/53_where_figures.py` | Within-village and between-village skill |
| `5_figures/54_why_figures.py` | Transfer, three targets, centring and penalty sensitivity |
| `5_figures/55_visit_figure.py` | Field-visit comparisons |
| `6_tables/61_make_model_tables.py` | Model and training tables |
| `6_tables/62_make_rq1_table.py` | RQ1 table |
| `6_tables/63_make_rq2_tables.py` | RQ2 tables |
| `6_tables/64_make_rq3_table.py` | RQ3 tables |
| `6_tables/65_make_rq4_table.py` | RQ4 table |
| `6_tables/66_make_data_table.py` | Data table |
| `6_tables/67_paper_numbers.py` | Numerical claims used in the paper |

The modelling stages write to `results/<script stem>/`. Git holds aggregate tables, receipts, figures and the ID-only freeze and exposure audit. Per-field outcomes and predictions remain local. The two stage helpers are `scripts/0_data/curation_optics.py` and `scripts/5_figures/figure_style.py`. The project’s archived Sentinel-2 acquisition code is in `scripts/0_data/sentinel2_download/`. The full database supplies its released pass records to this pipeline.

## Selected commands

The [submission before fine-tuning](report/submission_before_presto.pdf) includes four model rungs and
the complete country-transfer and visit-list results. To regenerate it from the published aggregates,
run `python run_all.py interim`. To regenerate its supporting estimates from the database after
installing the project, use the following sequence.

```sh
python run_all.py data 11 12 31 32 33 34 35 41
python scripts/2_rq2_where/21_why.py --wrong-year-only
python scripts/2_rq2_where/22_where.py --frozen-only
python scripts/1_rq1_value/14_ladder.py --frozen-members
python run_all.py interim
```

The [seasonal and annual representation comparisons](results/12_foundation_models/frozen_only/14_ladder/side_pooled.csv) use the same fields as the main ladder in all nine surveys.

To prepare the current coauthor manuscript for Overleaf, run `python report/export_overleaf.py`.
It compiles a clean extraction of the upload ZIP. The PDF, editable project, separate TeX and figure ZIPs, and both the fixed-penalty and source-country weight estimates appear in `output/overleaf/`.
The project opens at `main.tex`. The `florian/` folder holds the RQ3/RQ4 results, methods and appendix; the other contributors' sections retain their own files.

The full build writes `report/main.pdf`.
Once stages 13–15 and 22 complete, `python run_all.py finalize` checks the split and new Presto receipt,
regenerates the full manuscript numbers and both sets of figures, and publishes the full PDF.
Before publication it independently reconstructs the stack weights and field predictions for Malawi 2023
fold 1, the survey's five ladder scores, and its transferred Galileo ranks.

```sh
python run_all.py data
python run_all.py rq3 rq4
python run_all.py paper talk
python run_all.py pdf
python run_all.py audit
python -m pytest -q
python notebook/check_by_hand.py malawi_2023 1
```

The model stages can also be selected by number. From a clean output directory, run the dependencies in stage order. The paper, figures and talk variants can be regenerated separately from the committed public aggregates. The full audit needs the local row-level predictions. [Code for the audit](src/cropyield/verify_run.py)

## Presto handoff

The canonical GPU command is `python run_all.py 13` after stage 03. The producer writes its run to `results/13_finetune/`. It can resume matching fits under `results/13_finetune/checkpoints/`. An optional separate worker can precompute a survey using `python scripts/1_rq1_value/13_finetune.py kenya_oaf --checkpoints-only` with `PYTHONPATH=src`. It writes checkpoints for the same producer. Stage 13 requires the pretrained weights and the common database described above.

**Prompt for Claude**

> Build a Colab notebook that runs this checkout's existing Presto producer on a CUDA runtime. Use the shared team database, the pretrained Presto checkpoint and the committed `protocol/zida_folds.csv.gz`. Verify the database and fold digests against `cropyield.data`. Run `python run_all.py 03 04 13`. Keep fold 0 sealed throughout. Use the shipped code for all inner folds, tuning, epoch selection, stack inputs and output receipts. Persist the split-bound checkpoints for resume, and return the complete `results/13_finetune/` outputs. Show the nine scored survey names, 36 outer survey-fold pairs and zero sealed IDs before reporting success.
