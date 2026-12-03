# Glossary: the shared language of this project

Use these words, and only these. One term = one meaning. If a word is not here, explain it in one line or do not use it.

## Data

| Term | Meaning |
|---|---|
| **field** | One maize field in one season (in the code: a *field-season*, `field_season_id`). |
| **yield** | Measured maize yield in **t/ha**, from a crop cut. |
| **crop cut** | A small box in a field that was harvested and weighed. Some fields have two (**two cuts**). |
| **data set** | One survey (9 scored, e.g. `malawi_2023`; 2 train-only: Burundi, Uganda). |
| **country** | 6 scored countries. One country can hold several data sets (Malawi 3, Zimbabwe 2). |
| **village** | A village of the survey. |
| **cell** | One village in one season (**village-season**). "Inside villages" always means inside cells. |
| **region** | District or survey region of a data set. **Region-season** = region + year + season. |
| **open copy** | `data/team_data_open_v1.duckdb`: the only data file the code reads. It holds no locked yield. |
| **lock / fold 0** | One fifth of the villages, plus every field within 2 km of them, sealed for ONE final test. Never loaded. Earlier partial looks are documented in the old repository. |
| **folds 1–4** | The open folds. Every result so far comes from them. |

## Splits (how we test)

| Term | Meaning |
|---|---|
| **village split** | Test = one fold of villages; train = the other folds minus the **2 km gap**. The main test. |
| **2 km gap** | A training field within 2 km of a test field is removed from training (it could copy its neighbour). |
| **inner folds** | The same rule inside the training fields, used to choose settings (Ridge penalty, stack weights). |
| **random / region / country split** | Random fields (too easy, a diagnostic) / whole regions held out / one whole country held out. |
| **in-country** (= village setting) | Train and test in the same data set. "**Home**". |
| **new country** (= country setting, LOCO) | Train on all other countries, test on one country. "**Abroad**". |

## Inputs and models

| Term | Meaning |
|---|---|
| **place model** | A model with no picture: R0 (mean), R1 (10 nearest fields), D (district), RG (region), SY (season), R1S (10 nearest of the season). |
| **A1** | 10 season numbers: peak and mean of 5 vegetation indices. |
| **M** | Monthly bands and indices (10 bands + 5 indices × 12 calendar months = 180 numbers). |
| **G** | Boosted trees on M. |
| **foundation model (FM)** | A large pre-trained network that turns pictures into a vector, used **frozen** with a Ridge head: P (Presto), GL (Galileo-tiny), GB (Galileo-base), OE (OlmoEarth), MK (MOSAIKS), AE (AlphaEarth†), TS (TESSERA†). † = a calendar-year product: it can contain months after the harvest. |
| **head** | The Ridge regression on top of an input (A1, M, GL, …). |
| **stack** | A weighted sum of models (weights ≥ 0), learned on inner-fold predictions. |
| **S0+** | Stack of place models that know the year (**place + year**). The bar to beat. |
| **S1+** | S0+ plus A1, M, G (**place + year + pictures**). The main model. |
| **S5+ / S6+** | S1+ plus in-season FMs / plus AlphaEarth too. |
| **S1x+** | S1+ plus weather, soil, terrain, radar. |
| **PF / P0** | Presto fine-tuned on our yields / Presto frozen with a Ridge head. |

## Targets (what a head learns)

| Term | Meaning |
|---|---|
| **tonnes** | The yield itself. |
| **z** | The yield as a z-score inside its data set (suffix `z`, e.g. `GLz`). |
| **centred** (suffix `c`, e.g. `GLc`) | The yield minus the mean of its **cell**; the inputs are centred the same way. It learns only "better or worse than its neighbours". |
| **centring level** | Which mean is taken out: country, data set, region, region-season, cell. |

## Scores

| Term | Meaning |
|---|---|
| **R²** | Share of the yield spread that the model explains (1 = perfect, 0 = no better than the mean). |
| **R² between** | R² of the **cell means**: does the model find the good and the bad villages? |
| **R² inside** | R² of each field minus its cell mean: does the model order the fields **of one village**? |
| **s** | Share of the yield spread that lies between cells **in this sample** (η²). Not the ICC. R² = s·R² between + (1−s)·R² inside, exactly. |
| **rank inside** (ρ_in) | One Spearman rank correlation over all fields of cells with ≥ 3 fields, after taking the cell mean out of yield and prediction. **The main score for ranking.** |
| **Δρ** | A difference in rank inside (report this, never "+150 %"). |
| **re-draws** | 2,000 random re-draws of whole villages, to get 95 % **intervals**. |
| **paired difference** | Model A minus model B on the same fields and the same re-draws. |
| **Holm / clear** | A correction for testing 9 data sets. "**Clear**" = Holm p < 0.05. |
| **pooled** | One mean over the 9 data sets, with its own interval. |
| **shuffled run** | The same run with yields dealt at random: every score must be ≈ 0 (the **leak test**). |

## Tests

| Term | Meaning |
|---|---|
| **wrong-year test** | The same fields and yields, but the pictures of the year before. |
| **two-cut reliability** | How well two crop cuts of one field agree. |
| **identical pixels** | Fields whose pictures are exactly the same as a neighbour's (one pixel for both). |
| **visit list** | Visit the X % of fields with the lowest prediction; how many of the truly weakest do we find? |
| **local cuts** (k-shot) | k measured fields per village + the model. |
| **exchange rate** | How many foreign training fields are worth one local field (at equal size). |

## Words we do not use

"first" (say "to our knowledge, the first systematic test"), "proves" (for results from folds 1–4), "invariant",
"ICC" (for *s*), "+150 %", "within-village slopes are the same everywhere".
