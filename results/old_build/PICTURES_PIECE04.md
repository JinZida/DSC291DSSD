# Piece 4 on three picture tables (folds 1-4, 29 Nov 2026)

Same fields in all three runs (n_fields equal in every row). Same old code. Only the picture table changes.

- own: our season-month pictures (`old_build/chunks/piece_04`)
- team calendar: the team's `full_year.parquet`, 12 calendar months (`old_build/chunks__team_full_year_pictures/piece_04`; the new code uses this table)
- team season: the team's cleaning rule applied to season months (`old_build/chunks__team_rule_season_months/piece_04`)

R2 of the stack S1+ (pictures + place):

| data set | own | team calendar | team season |
|---|---|---|---|
| kenya_oaf | 0.198 | 0.200 | 0.198 |
| malawi_2022 | 0.557 | 0.505 | 0.514 |
| malawi_2023 | 0.178 | 0.160 | 0.187 |
| malawi_oaf_2020 | 0.232 | 0.211 | 0.236 |
| rwanda_oaf | 0.158 | 0.146 | 0.155 |
| tanzania_oaf | 0.240 | 0.250 | 0.240 |
| zambia_oaf | 0.199 | 0.226 | 0.227 |
| zimbabwe_2024 | 0.286 | 0.277 | 0.278 |
| zimbabwe_lacuna | 0.347 | 0.328 | 0.346 |
| **mean** | **0.266** | **0.256** | **0.264** |

Pictures alone (A1) mean: 0.138 / 0.139 / 0.135. S1 mean: 0.255 / 0.245 / 0.254.
The place model D (no pictures) is the same in all three (mean 0.128): a check that only the pictures changed.

Reading: calendar months cost about 0.01 R2 of the stack. The team's cleaning rule on season months costs almost
nothing (0.002). Malawi 2022 loses in both team tables (about -0.04), so there the team's cleaning itself costs.
Zambia gains in both team tables (+0.03).

Made from the three metrics.csv files (rows with run = new); no yield value was read.
