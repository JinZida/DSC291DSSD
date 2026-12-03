# Receipt of piece 07b: more inputs: weather, soil, terrain, radar

**Result: PASS (5 checks).**

- PASS: each model has one prediction for each open field of its data set, in each run
- PASS: old rules: each saved prediction of 22 Nov comes back (largest difference below 1e-6 t/ha)
- PASS: real data (malawi_2023, fold 2): no prediction moves when a yield outside its training rows changes
- PASS: the two stacks have a value in each re-draw
- PASS: the stack S1+ of this run is the one of piece 4 (to 1e-6 t/ha)

## What this part does

- Four blocks of inputs beside the pictures: weather of each season month (AgERA5 temperature and rain, CHIRPS rain), 14 soil layers (SoilGrids, 250 m), terrain (elevation, slope, relief) and Sentinel-1 radar of each season month (VV, VH).
- Six models: a Ridge head on each block, and Ridge and trees on the monthly bands with all blocks.
- They join the stack of place and simple pictures. The test is the stack with them against the stack without them, on the same fields.
- Weather and soil change slowly in space, so they also tell where a field lies. A gain is a gain over place and pictures. It is no proof of a cause.
- Radar: in the two Zimbabwe data sets few fields have a valid value (see the memory of the archive: Sentinel-1 covers them badly). A missing value has a flag.

## Old number, new number: the old rules give the old predictions

The six single models with the rules of 22 Nov (old penalty folds, old stop rule of the trees). Largest difference to the saved prediction of that day (1,230 predictions, the six older data sets), in t/ha:

| data_set | W | SO | TR | SR | XR | XG |
|---|---|---|---|---|---|---|
| malawi_2023 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 | 0.000000000 |

So the weather, soil, terrain and radar tables of the open copy are those of 22 Nov. The archive has no such models for the three newer countries.

## The single models (new rules)

R2 of each model alone. `M`, `G` = Ridge and trees on the monthly bands (piece 4), for comparison. `W` = weather; `SO` = soil; `TR` = terrain; `SR` = radar; `XR` = bands and all blocks, Ridge; `XG` = bands and all blocks, trees.

| data_set | M | G | W | SO | TR | SR | XR | XG |
|---|---|---|---|---|---|---|---|---|
| malawi_2023 | 0.058 | 0.044 | -0.013 | -0.057 | -0.027 | 0.008 | 0.029 | -0.029 |

Rank inside villages of the same models:

| data_set | M | G | W | SO | TR | SR | XR | XG |
|---|---|---|---|---|---|---|---|---|
| malawi_2023 | 0.340 | 0.276 | -0.013 | 0.030 | -0.178 | 0.051 | 0.339 | 0.246 |

## The question: do the more inputs add to place and simple pictures?

`S1+` = the place model that knows the year, with the simple picture models (piece 4). `S1x+` = the same, plus the six models above. `RMSE change %` below 0 = the more inputs help. Holm over the nine data sets. `part between` and `part inside` = the two parts of the exact split of R2: where a change sits.

| data set | R2 S1+ | R2 S1x+ | RMSE change % | low | high | p (Holm) | part between, change | part inside, change |
|---|---|---|---|---|---|---|---|---|
| malawi_2023 | 0.178 | 0.172 | 0.323 | -0.170 | 0.773 | 1.000 | -0.004 | -0.001 |

After Holm the more inputs lower the RMSE in 0 of 1 data sets, and raise it in 0.

One number over the data sets (the mean of the RMSE change): 0.32 % [-0.17, 0.81], p = 0.189.

Old result, quoted from the meeting pack of 22 Nov and not computed here (six older data sets, the stack with all models and no year in the place model, old inner folds): the more inputs helped in Kenya only, and there between villages. The new test has the year in the place model, so it asks less of the weather: a weather value of a season also tells the year.

