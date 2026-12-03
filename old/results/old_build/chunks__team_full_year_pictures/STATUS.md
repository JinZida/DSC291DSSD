# State of the build

Written by `scripts/run_all.py` at 2026-11-29T03:09:27+00:00 (UTC).
Results folder: `results/chunks__team_full_year_pictures`. Cleaning table: team_full_year_pictures.parquet.

**Each piece of this call ran to its end.**

## Each piece

`result` = what its receipt says. `fresh` = its tables were made by the code and the inputs of now; `NO` = it must run again before a number of it is used.

| piece | what | result | checks | minutes | made | fresh |
|---|---|---|---|---|---|---|
| 01 | the data and the lock | pass | 5 of 5 | - | 2026-11-28T21:10 | yes |
| 02 | the folds | pass | 7 of 7 | - | 2026-11-28T21:11 | yes |
| 03 | the scores, on the saved predictions of 22 Nov | pass | 7 of 7 | - | 2026-11-27T02:33 | yes |
| 04 | place models, simple picture models, stacks | pass | 4 of 4 | 18.8 | 2026-11-27T02:52 | yes |
| 07 | frozen foundation models | pass | 4 of 4 | 48.5 | 2026-11-27T03:41 | yes |
| 06 | three targets times three inputs, held-out country | incomplete | 6 of 7 | 35.1 | 2026-11-27T04:16 | yes |
| 08 | the wrong year, two cuts of one field | pass | 5 of 5 | 12.8 | 2026-11-27T04:29 | yes |
| 05 | the steps of RQ1: random, village, region, country | pass | 7 of 7 | 82.2 | 2026-11-28T22:34 | yes |
| 09 | visit lists and local cuts | pass | 7 of 7 | 19.2 | 2026-11-28T22:54 | yes |
| 05b | a wider gap around the test fields | pass | 7 of 7 | 162.9 | 2026-11-29T01:37 | yes |
| 07b | more inputs: weather, soil, terrain, radar | incomplete | 5 of 6 | 83.5 | 2026-11-29T03:01 | yes |
| 05c | a new year in Kenya | pass | 5 of 5 | 8.1 | 2026-11-29T03:09 | yes |

## This call

| piece | result | minutes | log |
|---|---|---|---|
| 05 | pass | 82.4 | results/chunks__team_full_year_pictures/piece_05/run.log |
| 09 | pass | 19.5 | results/chunks__team_full_year_pictures/piece_09/run.log |
| 05b | pass | 163.1 | results/chunks__team_full_year_pictures/piece_05b/run.log |
| 07b | incomplete | 83.7 | results/chunks__team_full_year_pictures/piece_07b/run.log |
| 05c | pass | 8.3 | results/chunks__team_full_year_pictures/piece_05c/run.log |

## Review findings that concern the build as a whole

The independent reviewer's round 4 (25 Nov 2026), in its words, and what was done. The full report is
`reviewer_round_4_extra_parts.md`.

| The reviewer said | What was done |
|---|---|
| "RISK, confirmed by reading: a re-score with `--reuse-predictions` looks fresh after the model code changed." | Fixed. A manifest keeps what its predictions were FITTED from (`fitted_from`). A piece that was only scored again is stale when the code or an input changed since that fit. |
| "RISK, confirmed: a stray `CROPYIELD_CLEANING` writes a cleaning run into `results/chunks`." | Fixed. A piece refuses to start when a cleaning table is set and the results folder is the main one. |
| "RISK, confirmed: `--cleaning` turns on `--allow-incomplete` for every check that did not run." | Fixed. With `--cleaning` the queue goes on only when each check that did not run is a check on old numbers. |
| "NOTE: a cleaning that drops a field also takes its pictures away as a test field." | Fixed, by the reviewer's second option: a field that the cleaning table does not list keeps the pictures of the data file. The manifest counts these fields. |
| "NOTE: `docs/STATUS.md` is out of date." | Rewritten at the end of the work. |
| On not scoring under the owner's cleaning table: "I agree it is the right call. [...] A score under it would only measure dropping B1 and B9, and the build plan says a cleaning must not be chosen by fold 1-4 scores." | Kept. `READ_ME_FIRST.md` says it, and each receipt of a run under that table says that the monthly-band models get 10 bands. |

Also checked by the reviewer in round 4 and found sound: "Each shuffled run shuffles the yields the fits see,
and is scored against those same shuffled yields. Each new probe can fail, because it also demands that a
changed training yield moves a prediction." "A cleaning cannot add a fold, a yield or a locked training row
[...], and it never changes which fields are tested."

Second author, round 5: 33 tests of the rerun parts (the pictures of a cleaning table, the record of what a
result was made from, the guard for stored vectors). One gap of the contract was found and closed (how a
cleaning table without pictures is marked).

Not reviewed by a person, and not by another model family: Codex could not run on this account.

## Round 5 (27 Nov 2026): pictures in calendar months, from the team's curated table

The independent reviewer (an Opus agent that read the code and ran its own scripts), in its words, and
what was done. The full report is `reviewer_round_5_calendar_months.md`. The check of the table itself
(11 Opus agents) is `team_table_check_27_nov.md`.

| The reviewer said | What was done |
|---|---|
| "BLOCKER (the mix is silent in two receipts). Pieces 05 and 09 mix the two sets of pictures, and they print no warning." | Fixed. Pieces 5 and 9 ask the same guard as 6, 7 and 8: without `--old-pictures` they refuse, with it their receipt has the warning line. `run_all.py --old-pictures` gives the flag to all five. Each manifest records the mix (`pictures_mix`). |
| "MAJOR (one model input gets both kinds of month, with no guard). Part 7b puts calendar-month bands and season-month weather and radar side by side in one model input." | Taken in part. The receipt of part 7b now says it in a bold line. It is not refused: each column keeps one meaning inside a data set, and each model is fitted inside one data set. The three texts that said "never mix in one run" now say what is true: never in one table of pictures. |
| "MAJOR (what the months mean changes, and the counts hide it). [...] 36,938 clear data-file months on 12,111 fields (season months of Y-1) are excluded from the comparison." | Fixed. The build counts them itself (`season_months_outside_the_season_year`, `fields_with_such_months`). The warning line and the `Made from` section of each receipt give the number and say that "the peak of the season" is here the peak of the calendar year. |
| "MINOR. Receipts of pieces that fit no picture model still say 'Pictures of this season: the cleaning table ...'." | Fixed. Pieces 1, 2 and 3 say that they fit no picture model. |
| "MINOR. Piece 01 always reports data/clean/florian_01_project_rules.parquet as 'The cleaning table', also in the team run." | Fixed. It reports the table of the run, and says when it shows the team's first table only for information. |
| "MINOR. months_are() defaults to 'season'. [...] A calendar table cut to months 1 to 9, or saved again by pandas and cut, passes silently as season months." | Taken in part. Not changed: a table that says nothing is read as season months (the team's first table says nothing, and the contract tests rest on it). Done: the limit is written in the code and in the protocol, the tool that makes a calendar table writes the word into the file, each receipt names the kind of month, and a test shows that the word decides, not the number of months. |
| "NOTE. curated.py:69 guards against reading the yield with a bare `assert`, which disappears under python -O." | Fixed (an `if` with `raise`). |
| "NOTE. load_monthly calls cleaning_pictures twice." | Fixed. |
| "TESTS (H). [...] A wrong mapping would still pass [...]. Missing: a calendar table built from the data file's own clear passes (month, year = season_year), which must give values_that_differ == 0." | Added: that test (it found that the counts left out a listed field with no picture; now each listed field counts), a test that the flag reaches pieces 5, 6, 7, 8 and 9 and no other, a test of the receipt text, and a test of a calendar table with nine months. |

Also checked by the reviewer in round 5 and found sound: "no path reads a yield from the curated or the
pictures table"; "load_fields(cleaning=pictures table) equals the plain run on all columns but train_ok.
That is 25,648 rows, the same folds and yields"; "wide = 36,231 x 180 (12 months x 15). [...] No code selects
by position or by the count 153"; "The cleaning sha256 is in each manifest, and a changed table makes each
piece stale."

Not checked by the reviewer: a full run of a piece, lint, and whether the team's monthly medians use the
same scenes as the pass archive. (The builder made 414 fields again with the team's helper from the source
database: each of 41,481 values the same.)

Second author, round 9 (27 Nov 2026), full report in `second_author_9_calendar_months.md`: "After:
test_rerun.py has 122 tests (86 new) and all 122 pass. Whole folder tests\acceptance: 968 tests, 968 pass."
"Disagreements between the page and the code: None found." Four tests of the earlier second author had
asserted the old rule (a column `b02_m10` is ignored); the second author moved them to the new page (the
column to ignore is now `b02_m13`) and noted that two other old tests "passed for the wrong reason" with the
old helper and now "test what they say". The second author named seven places where the page said too
little; the builder wrote four of them into the page (the order of the band columns, that `kept` takes no
row away, a cohort flag that is empty, a `months` that is no text). Not tested by the second author, because
they need the real data file: `load_monthly`, `picture_source`, `write_pictures_table`, the manifest and
the runner. The builder tests these in `tests/test_curated.py`, `tests/test_cleaning.py` and
`tests/test_run_all.py`.

## Round 6 (27 Nov 2026): the fine-tuning stage (piece 11), before its plan was frozen

The independent reviewer (an Opus agent that read the plan and the code and ran its own scripts), in its
words, and what was done. The full report is `reviewer_round_6_finetune.md`.

| The reviewer said | What was done |
|---|---|
| "BLOCKER: the fine-tuned arm still uses dropout in evaluation mode. Validation curves and test predictions are noisy." (Upstream's attention passes its dropout rate to a fast function that applies it also in evaluation.) | Fixed. The network takes the other path of the same class, which turns dropout off in evaluation. A test holds it: the same output twice with dropout 0.5, equal to the output with dropout 0, and noisy only in training. |
| "BLOCKER for the main test: P0h gets fewer optimizer steps than PF, and in small data sets its head is far from trained after 40 epochs. [...] PF minus P0h measures the step budget, not fine-tuning." | Fixed by a change of the design. The head of each run now starts at the ridge solution on the frozen vectors of its training rows. A run with no step is then the frozen network with a ridge head: that is the frozen arm `P0`. The fine-tuned arm starts from the same point and may choose no step. The head trained by Adam is no longer an arm. |
| "MAJOR: the shuffled control covers only part of the procedure. [...] The table names the arm 'PF' [...] so a score stage that joins the parts would mix them." | Fixed. The shuffled control runs the whole way of the base setting, with inner predictions and stacks, under its own names (`PF_shuffled`, `S1+PF_shuffled`, `S1+_shuffled`, `M_shuffled`). The plan says what it covers and what not (the choice among twelve settings is not repeated). |
| "MAJOR: the store and a restart. A torn last line [...] makes json.loads raise at the next start [...]. Nothing stops two run processes at once. A raise in stacks_with for one data set ends the loop." | Fixed. A line that cannot be read is left out and counted; a lock file with a heartbeat refuses a second run; an error in one data set is written to `errors.log` and the next data set goes on. |
| "MINOR: the plan says the code records something it does not." | The plan now says: curves of the runs that choose; mean over the fields. |
| "MINOR: some saved results are hard to score later." | The outer and inner tables carry the field id. The inner predictions of single seeds are not kept (not needed for a stack). |
| "MINOR: the bench and the cost. [...] run reads cuts from any bench.json." | The speed test is tied to the code, the pictures and the device; the cost counts the shuffled control and the runs that the store gives twice; it is stated as an upper bound without the stacks. |
| "MINOR: run does not require a passed probe.json [...]. The probe only tests the outer FIT." | A run refuses without a passed probe of the same code and pictures. The probe now also tests one inner fit. With the ridge start a changed training yield moves the head, not only the mean. |
| "MINOR: FINE_TUNING_RULES are kept only in part" (stamp of the vectors, a log, the times in a file). | Added: a stamp file beside the saved vectors, `run.log`, a timing file per data set. |
| "NOTE, science" (epochs chosen on fewer rows than the final fit; unweighted mean over inner folds; noisy choices in the smallest data set; stack weights from smaller inner models). | Written into the plan as "Known limits of the design", before the run. |
| "NOTE: g09 and g10 (Adam + L2) do not have the 'same strength' as AdamW decay." | Written into the plan and into the receipt. |
| "NOTE: plan line 140, 'the right sign'." | The plan now gives the sign of each family. |

Also checked by the reviewer in round 6 and found sound: "No yield of a test, gap, locked or not-train_ok
row reaches a fit or a choice"; the cache key ("reuse across other yields, another validation set, shuffled
versus real, CPU versus GPU, or a changed plan cannot happen"); the short way through the network against
the upstream forward; "stacks_with against ladder.run_data_set [...]: M and S1+ are identical".

Second author, round 10 (full report in `second_author_10_finetune.md`): 131 tests of the stage from the
contract page, all pass; "Disagreements between the page and the code: None found." The second author's
test of rule 2 writes down every call of a made-up trainer and finds no predicted row in a fit or in a run
that chose for it, with gap rows at both levels.

## Not built

Piece 10 (the final check on fold 0) is not built and no code can open fold 0: it needs the owner. No model is fine-tuned (`docs/protocol/FINE_TUNING_RULES.md`).
