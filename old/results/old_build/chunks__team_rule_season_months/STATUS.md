# State of the build

Written by `scripts/run_all.py` at 2026-11-29T03:27:43+00:00 (UTC).
Results folder: `results/chunks__team_rule_season_months`. Cleaning table: team_rule_season_months.parquet.

**Each piece of this call ran to its end.**

## Each piece

`result` = what its receipt says. `fresh` = its tables were made by the code and the inputs of now; `NO` = it must run again before a number of it is used.

| piece | what | result | checks | minutes | made | fresh |
|---|---|---|---|---|---|---|
| 01 | the data and the lock | pass | 5 of 5 | - | 2026-11-29T03:09 | NO: the code under src/cropyield changed; its script changed |
| 02 | the folds | pass | 7 of 7 | - | 2026-11-29T03:09 | NO: the code under src/cropyield changed; its script changed |
| 03 | the scores, on the saved predictions of 22 Nov | - | - | - | - | NO: it has not run |
| 04 | place models, simple picture models, stacks | pass | 4 of 4 | 17.5 | 2026-11-29T03:27 | NO: the code under src/cropyield changed; its script changed |
| 07 | frozen foundation models | - | - | - | - | NO: it has not run |
| 06 | three targets times three inputs, held-out country | - | - | - | - | NO: it has not run |
| 08 | the wrong year, two cuts of one field | - | - | - | - | NO: it has not run |
| 05 | the steps of RQ1: random, village, region, country | - | - | - | - | NO: it has not run |
| 09 | visit lists and local cuts | - | - | - | - | NO: it has not run |
| 05b | a wider gap around the test fields | - | - | - | - | NO: it has not run |
| 07b | more inputs: weather, soil, terrain, radar | - | - | - | - | NO: it has not run |
| 05c | a new year in Kenya | - | - | - | - | NO: it has not run |

## This call

| piece | result | minutes | log |
|---|---|---|---|
| 01 | pass | 0.1 | results/chunks__team_rule_season_months/piece_01/run.log |
| 02 | pass | 0.3 | results/chunks__team_rule_season_months/piece_02/run.log |
| 04 | pass | 17.7 | results/chunks__team_rule_season_months/piece_04/run.log |

## Not built

Piece 10 (the final check on fold 0) is not built and no code can open fold 0: it needs the owner. No model is fine-tuned (`docs/protocol/FINE_TUNING_RULES.md`).
