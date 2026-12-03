# Main results (village folds 1-4, 2 km gap; fold 0 stays locked)

## Table 1. R² of each data set, and the exact split of R² (stack S1+)

| Data set | Fields | R² place + year (S0+) | R² + pictures (S1+) | R² + foundation models (S6+) | part between | part inside | rank inside villages |
|---|---|---|---|---|---|---|---|
| Kenya | 15,328 | 0.188 | **0.200** | 0.202 | 0.199 | 0.002 | 0.089 |
| Malawi 2020 | 1,390 | 0.116 | **0.211** | 0.250 | 0.141 | 0.071 | 0.288 |
| Malawi 2022 | 416 | 0.268 | **0.505** | 0.527 | 0.462 | 0.043 | 0.353 |
| Malawi 2023 | 205 | -0.036 | **0.160** | 0.146 | 0.050 | 0.109 | 0.456 |
| Zimbabwe 2024 | 1,944 | 0.187 | **0.277** | 0.297 | 0.259 | 0.018 | 0.229 |
| Zimbabwe Lacuna | 1,720 | 0.227 | **0.328** | 0.354 | 0.271 | 0.057 | 0.347 |
| Tanzania | 1,580 | 0.224 | **0.250** | 0.262 | 0.245 | 0.005 | 0.105 |
| Zambia | 1,037 | 0.177 | **0.226** | 0.250 | 0.191 | 0.035 | 0.224 |
| Rwanda | 1,000 | 0.155 | **0.146** | 0.141 | 0.149 | -0.003 | 0.042 |

## Table 2. RQ1: what pictures add to the place-and-year model (S1+ minus S0+)

| Data set | RMSE change % | 95 % interval | Holm p | R² gain | rank-inside gain |
|---|---|---|---|---|---|
| Kenya | -0.8 | -1.1 to -0.5 | 0.009 **clear** | +0.013 | +0.063 |
| Malawi 2020 | -5.6 | -7.7 to -3.8 | 0.009 **clear** | +0.096 | +0.304 |
| Malawi 2022 | -17.7 | -26.3 to -10.0 | 0.009 **clear** | +0.237 | +0.339 |
| Malawi 2023 | -9.9 | -14.6 to -6.0 | 0.009 **clear** | +0.196 | +0.482 |
| Zimbabwe 2024 | -5.7 | -7.7 to -3.6 | 0.009 **clear** | +0.090 | +0.239 |
| Zimbabwe Lacuna | -6.7 | -9.7 to -3.4 | 0.009 **clear** | +0.100 | +0.359 |
| Tanzania | -1.7 | -3.2 to -0.2 | 0.069 | +0.026 | +0.094 |
| Zambia | -3.0 | -6.1 to 0.1 | 0.112 | +0.049 | +0.174 |
| Rwanda | 0.5 | -0.1 to 1.2 | 0.112 | -0.009 | +0.035 |

## Table 3. Every main test in one line (clear = Holm p < 0.05)

| Question | Test | Clear wins |
|---|---|---|
| RQ1 | pictures on top of place + year (S1+ vs S0+) | **6 of 9** |
| RQ1 | the same in a new year, Kenya (05c) | 1 of 1 (RMSE -1.1 %) |
| RQ2 | in-season foundation models on top (S5+ = Presto, Galileo, MOSAIKS, vs S1+) | 1 of 9 alone; **all 9 together -0.76 % (95 % interval -1.16 to -0.39), p = 0.001** |
| RQ2 | + AlphaEarth (S6+ vs S1+; AlphaEarth covers the whole calendar year, also after the harvest) | 0 of 9 alone; **all 9 together -1.05 % (-1.55 to -0.57), p = 0.001**; AlphaEarth adds -0.30 % (-0.56 to -0.01) over S5+ |
| RQ2 | weather, soil, terrain, radar on top (S1x+ vs S1+) | 0 of 9 (together: -0.1 %, not clear) |
| RQ3 | this season's pictures rank better than last year's | **8 of 18** (2 models x 9) |
| RQ3 | two crop cuts of one field agree | reliability 0.87 to 0.93: label noise is not the limit |
| RQ4 | head on difference from village beats head on tonnes, new country | **5 of 9** (median rank 0.29 vs 0.20) |
| RQ4 | the same inside a country | 2 of 9 |
| RQ5 | 20 % visits find the weakest fifth (S1+, whole area) | median 46 % found (chance 20 %) |
| RQ5 | a single picture head (A1, M, GL, GLc) beats the BEST of 14 no-picture models in a visit list (20 % visits) | 1 of 144 (2 settings x 9 data sets x 4 heads x 2 scopes) |
| Fine-tuning | fine-tuned Presto beats frozen Presto | 1 of 9 (mean -0.4 %) |
| Fine-tuning | fine-tuned Presto adds to the stack | 0 of 9 |
