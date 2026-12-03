EXPERIMENT 13: HOW FINE THE CENTRING IS (country setting, inputs A1, M, GL). The run finished. I wrote nothing in the repo (see the collision note at the end).

FILES
- Script: C:\Users\flori\AppData\Local\Temp\claude\44c598d555ba2a3f\3e76c3ad-3b34-4de9-9e74-8305e2bb576c\scratchpad\exp13_a1cd65\13_centring_scale.py
- Results: C:\Users\flori\AppData\Local\Temp\claude\44c598d555ba2a3f\3e76c3ad-3b34-4de9-9e74-8305e2bb576c\scratchpad\exp13_a1cd65\results\13_centring_scale\ (predictions.parquet, fits.csv, check_06.csv, ranks.csv, paired.csv, pooled.csv, order.csv, levels.csv)
- Log: C:\Users\flori\AppData\Local\Temp\claude\44c598d555ba2a3f\3e76c3ad-3b34-4de9-9e74-8305e2bb576c\scratchpad\exp13_a1cd65\run.log
- The scratchpad can be cleared. To adopt the script, copy it to experiments\ and change the OUT line back to Path("results/13_centring_scale").

PROTOCOL (same as 06 country setting)
- Train on all open fields of the other countries, Burundi and Uganda included. Ridge penalty from splits.inner_folds of the rows that train. Predict the whole held-out country.
- 06 centres X for c (over all fields of the cell; train and test). So every centred target here also centres X in the same groups, train and test. Tonnes and z keep raw X, as in 06.
- A centred target trains only on groups with 3 or more train fields (06's rule for c).
- Groups:
  - country
  - data set
  - region = data_set|region. Region names repeat across data sets.
  - box = 06 box_labels: 2 km, data set, year, season
  - cell = 06 cell
- Side heads:
  - dataset_xraw: data-set target, raw X
  - dataset_season and region_season
  - region_slope and box_slope: trained the same way, but test X centred in cells
- Score: rank inside villages (cells of 3+ fields) per data set, 2,000 village re-draws (seed SEED), Holm over the 9 data sets.
- Pooled value = mean over the 9 data sets, on the same re-draws. This differs from pooled_effect, which gives each data set its own seed.

REPRODUCTION OF 06: EXACT
For tonnes, z and cell with A1, M and GL (9 heads), against results/06_targets:
- All 24,620 fields match. Largest |p difference| = 0.0.
- Largest rank difference ≤ 9.7e-17, largest interval difference ≤ 9.7e-17.
- Medians match 06: tonnes/z/c = A1 0.179/0.227/0.237, M 0.077/0.114/0.204, GL 0.199/0.221/0.293.

POOLED MEAN RANK INSIDE VILLAGES
| head | A1 | M | GL |
|---|---|---|---|
| tonnes | 0.173 | 0.103 | 0.185 |
| country | 0.195 | 0.137 | 0.204 |
| data set | 0.207 | 0.146 | 0.211 |
| z | 0.213 | 0.151 | 0.211 |
| region | 0.226 | 0.148 | 0.234 |
| region_season | 0.227 | 0.177 | 0.243 |
| box | 0.194 | 0.130 | 0.182 |
| box_slope | 0.236 | 0.152 | 0.231 |
| cell | 0.229 | 0.173 | 0.253 |

95 % intervals: tonnes A1 [0.143, 0.201]; cell A1 [0.202, 0.256], M [0.143, 0.202], GL [0.222, 0.283].

THE NESTED CHAIN: tonnes -> country -> data set -> region -> cell
Pooled step, (p), and how many of 9 data sets have a clear Holm win:
| input | tonnes->country | country->data set | data set->region | region->cell |
|---|---|---|---|---|
| A1 | +0.023 (0.001) | +0.012 (0.006) | +0.019 (0.001) | +0.003 (0.42), 5/9 above 0, 0 clear |
| GL | +0.019 (0.001) | +0.007 (0.089) | +0.023 (0.001) | +0.019 (0.005), 8/9 above, 0 clear |
| M | +0.034 (0.012) | +0.010 (0.22) | +0.002 (0.79) | +0.025 (0.021), 0 clear |

- In the pooled means, every step of the chain rises for all three inputs. So the ordering holds on average.
- It is weak per data set. All 4 steps rise in only 3/9 data sets for A1, 4/9 for GL and 0/9 for M. Single steps almost never pass Holm: data set->region is clear only for A1 Zimbabwe 2024 (+0.061) and GL Zambia (+0.051); region->cell has 0 clear wins for any input.
- For A1, the region already gives all the gain: cell minus region = +0.003, p 0.42.
- Kenya stays low under every centring: A1 0.069–0.096, GL 0.080–0.110, M −0.021 to −0.006.
- Against tonnes:
  - cell: A1 +0.056 (9/9 above 0, 3 clear), M +0.070 (7/9, 1 clear), GL +0.068 (9/9, 5 clear)
  - region: A1 +0.054 (9/9, 4 clear), GL +0.049 (9/9, 3 clear), M +0.045 (8/9, 0 clear)
  - No centred head has a clear loss against tonnes.

LARGEST STEP VS "WHERE THE SLOPE CHANGES MOST"
I measure slope change as the within-cell Pearson correlation of the two heads' centred test predictions, averaged over data sets. Lower means the slope changed more.
- GL: holds. The largest step (data set->region, +0.023) is also the largest slope change (agreement 0.899).
- A1: partly holds. The largest step is tonnes->country (+0.023, agreement 0.937). The largest change is data set->region (0.917, second-largest step). The two smallest changes are the two smallest steps.
- M: not supported at one step. Data set->region changes the slope strongly (0.790) but gains only +0.002. The largest change is region->cell (0.749, +0.025), but the largest step is tonnes->country (+0.034).
- This measure only shows how much the learned slope moves. It does not estimate the between-group slope on its own.

BOX: THE THEORY'S PLACE FOR THE 2 KM BOX DOES NOT FIT THESE DATA
- A box holds 2.8 fields on average; a village-season holds 7.1. Most villages span several boxes: 13,345 of 15,328 Kenya fields are in such cells.
- The box target also trains on fewer rows: 16,214 against 21,466 for cell when Malawi (MWI) is held out.
- With the consistent rule (X centred in boxes at test too), box is worse than region: A1 −0.033 (p 0.001), GL −0.052 (p 0.002), M −0.019 (p 0.22). GL box (0.182) falls below GL tonnes (p 0.88).
- The damage comes from centring the test X in boxes. box_slope (same fit, test X centred in cells) beats box: A1 +0.043, GL +0.048, M +0.022 (all p < 0.03).
- For A1, box_slope is the best head, above cell by +0.007 (p 0.005). For GL and M it is below cell by 0.022 (p 0.001).
- So "region < box < village" does NOT hold as stated.

TIME VS PLACE
- Data set + season against data set: A1 −0.008 (p 0.001, 0/9 above 0, 4 clear losses), GL +0.001 (p 0.78), M −0.002 (p 0.74). Removing year means at data-set level does not help.
- Region + season against region: A1 +0.000 (p 0.93), GL +0.010 (p 0.048), M +0.029 (p 0.001).
- For M, region_season (0.177) matches cell (0.173); cell minus region_season = −0.004 (p 0.56).
- So M's gain from region to cell is a season effect. This fits the review note: M uses calendar months, and seasons such as Rwanda A and B fall in different months.

X CENTRING AND SCALING
- Centring X at data-set level against raw X: A1 −0.0035 (p 0.087), GL −0.004 (p 0.23), M +0.0015 (p 0.89). No clear effect.
- z against data set with raw X (the scaling only): A1 +0.002, GL −0.004, M +0.006. Tiny.
- So z's gain over tonnes comes from taking out the data-set mean, not from the scaling.
- region_slope against region: |difference| ≤ 0.002, p ≥ 0.38. Cells that cross regions do not matter.

WHERE THE SPREAD SITS (all open fields; inputs filled and scaled as in models.prepare)
| level | yield | A1 | M | GL |
|---|---|---|---|---|
| between countries | 0.081 | 0.281 | 0.332 | 0.224 |
| data sets inside a country | 0.057 | | | |
| seasons | 0.021 | | | |
| regions inside a season | 0.213 | | | |
| villages inside a region | 0.146 | | | |
| fields inside a village | 0.481 | | | |

The pictures vary 3–4 times more between countries than the yields do. This fits tonnes->country being the largest step for A1 and M, and M (calendar months, between-country share 0.332) transferring worst on tonnes.

VERDICT
- Supported: finer centring helps on average along the nested chain for all three inputs.
- Not supported as a clean law:
  - it fails per data set
  - several steps are not significant (A1 region->cell; M country->data set and data set->region)
  - box breaks the order
  - season centring does not help at data-set level
- Most of the gain is between country/data set and region, plus a season effect for M. The village adds clearly only for GL in the pooled mean (+0.019, p 0.005, 0 clear single data sets).

RUNTIME AND COLLISION
- Run time was 3,904 s (65 min; fits 2,735 s). M is included. The machine was at about 98 % CPU from about 10 other Python jobs, so this is over the 40-minute guide.
- I did not write C:\Dev\DSC291DSSD\experiments\13_centring_scale.py or results/13_centring_scale/. Another agent (session b41593d3) created that file at 07:10, edited it at 07:30, and was running it from 07:36. Its heads are "", ct, ds, z, rg, rs, bx, c, d0, c0. Its results can cross-check mine; please choose one version.
- I did not edit crop/ or any other experiment, and fold 0 was never loaded (load_fields only).

## Verification — VERIFIED
- Tests: N/A; built-in check against 06 — PASS (|Δp| = 0.0, |Δrank| ≤ 1e-16)
- Checks: consistency checks — PASS (pooled = mean of data sets, difference = rank_a − rank_b, level shares sum to 1, each field once per arm)
- Runtime: full run exit 0 in 3,904 s, all 8 output files written
- Remaining: script is in the scratchpad, not at the repo path (path held by another agent)