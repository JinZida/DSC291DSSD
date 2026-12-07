"""Check the quantities and safeguards behind the numbers written into the manuscript."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/6_tables/67_paper_numbers.py"
spec = importlib.util.spec_from_file_location("paper_numbers", SCRIPT)
paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paper)


def test_rq1_rounded_zero_has_no_direction_in_prose_or_in_the_table():
    import runpy

    table = runpy.run_path(str(SCRIPT.with_name("62_make_rq1_table.py")))
    assert paper.number(-.001337, 2, signed=True) == r"\ensuremath{0.00}"
    assert paper.number(.001337, 2, signed=True) == r"\ensuremath{0.00}"
    assert table["percent_interval"](-.001337, -.115073, .117987) == "0.0 [$-$0.1, +0.1]"


def write(root, name, table):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def test_cohort_counts_coverage_and_prior_exposure(tmp_path):
    counts = pd.DataFrame({"data_set": ["kenya_oaf", "b"], "role": ["scored", "train only"],
                           "kept": [10, 5], "locked": [2, 1], "open": [8, 4]})
    write(tmp_path, "05_data/dataset_counts.csv", counts)
    folds = pd.DataFrame([dict(data_set=name, fold=fold, retained=n, development=n * (fold > 0),
                               sealed=n * (fold == 0), minimum_separation_km=2.123456, clusters=1,
                               rank_fields=n * (fold > 0), visit_fields=n * (fold == 1))
                          for name, n in [("kenya_oaf", 2), ("b", 1)] for fold in range(5)])
    write(tmp_path, "35_cluster_check/fold_counts.csv", folds)
    history = pd.DataFrame([dict(sealed=3, prior_development=1, prior_scored=1, prior_training_only=0,
                                 historically_locked=2, legacy_linked=1, earlier_prediction_confirmed=1,
                                 legacy_cohort_evidence_only=0, no_identified_prior_use=1)])
    write(tmp_path, "06_folds/holdout_history.csv", history)
    coverage = pd.DataFrame([dict(stage=stage, setting=setting, run=run, expected_fields=8, observed_fields=8,
                                  sealed_fields=0, duplicate_rows=0, missing_rows=0, unexpected_rows=0)
                             for stage in [31, 33, 34]
                             for setting in (["country"] if stage == 34 else ["country", "village"])
                             for run in {31: ["new", "shuffled"], 33: ["new"], 34: ["new", "country_weights"]}[stage]])
    path = "35_cluster_check/coverage.csv"
    write(tmp_path, path, coverage)
    values = paper.cohort_numbers(tmp_path)
    assert [values[key] for key in ("kept", "sealed", "open", "scored", "trainOnly")] == ["15", "3", "12", "8", "4"]
    assert values["separation"] == r"\ensuremath{2.12346}"
    assert values["unidentified"] == "1"
    assert values["rankFields"] == "8" and values["eligibleVisits"] == "2"
    assert values["kenyaFold"] == "2" and values["kenyaShare"] == r"\ensuremath{25.0}"
    for bad in [coverage.iloc[:-1], coverage.assign(sealed_fields=1), coverage.assign(observed_fields=7)]:
        write(tmp_path, path, bad)
        with pytest.raises(ValueError, match="coverage audit"):
            paper.cohort_numbers(tmp_path)
    write(tmp_path, path, coverage)
    write(tmp_path, "06_folds/holdout_history.csv", history.assign(legacy_linked=2))
    with pytest.raises(ValueError, match="Historical membership"):
        paper.cohort_numbers(tmp_path)


def test_tuning_reports_no_selected_grid_point_and_preserves_scale(tmp_path):
    base = "34_tuning_checks/"
    protocols = pd.DataFrame([dict(data_set="pooled", metric="rank_inside", arm="C-T", protocol=name, value=v)
                              for name, v in [("spatial", .021234), ("original", .0191254)]])
    write(tmp_path, base + "protocols.csv", protocols)
    rows = pd.DataFrame([dict(data_set="pooled", metric=metric, arm="C-T", alpha=alpha, weight_rule="spatial",
                              value=i/100, low=(i-2)/100, high=(i+2)/100)
                         for metric in ["rank_inside", "recall"] for i, alpha in enumerate(np.logspace(-3, 5, 17))])
    write(tmp_path, base + "fixed_lambda.csv", rows)
    values = paper.tuning_numbers(tmp_path)
    assert values == {"innerFormed": r"\ensuremath{0.02123}", "outerFormed": r"\ensuremath{0.01913}",
                      "gridLow": r"\ensuremath{0.000}", "gridHigh": r"\ensuremath{0.160}",
                      "gridClear": "14", "gridRecallZero": "3"}
    write(tmp_path, base + "fixed_lambda.csv", rows.drop(index=0))
    with pytest.raises(ValueError, match="fixed penalties"):
        paper.tuning_numbers(tmp_path)
    assert paper.interval({"difference": -.0554, "low": -.085, "high": -.003}, "difference", 1, 100) == (
        r"\ensuremath{-5.5} (\ensuremath{-8.5} to \ensuremath{-0.3})")


def test_country_weight_numbers_require_the_same_main_and_use_the_paired_change_interval(tmp_path):
    path = "34_tuning_checks/"
    rows = pd.DataFrame([dict(protocol="spatial", data_set="pooled", metric="rank_inside", arm=arm,
                              value=value, low=value - .02, high=value + .02)
                         for arm, value in [("T", .2), ("C", .25), ("C-T", .05)]])
    alternate = rows.copy().assign(protocol="country_weights", change_from_primary=[-.03, .01, .04],
                                   change_low=[-.05, -.01, .015], change_high=[-.01, .03, .062])
    for col in ["value", "low", "high"]:
        alternate[col] += alternate.change_from_primary
    rows = pd.concat([rows, rows.assign(metric="recall")], ignore_index=True)
    alternate = pd.concat([alternate, alternate.assign(metric="recall")], ignore_index=True)
    write(tmp_path, path + "protocols.csv", rows)
    write(tmp_path, path + "country_weights.csv", pd.concat([rows, alternate]))
    values = paper.country_weight_numbers(tmp_path)
    assert values["countryWeightGain"] == r"\ensuremath{+0.090} (\ensuremath{0.070} to \ensuremath{0.110})"
    assert values["countryWeightChange"] == r"\ensuremath{+0.040} (\ensuremath{0.015} to \ensuremath{0.062})"
    assert values["countryWeightTonnesMove"] == r"\ensuremath{-0.030}"
    assert values["countryWeightCentredMove"] == r"\ensuremath{+0.0100}"
    assert values["countryWeightRecallGain"] == r"\ensuremath{+9.0} (\ensuremath{7.0} to \ensuremath{11.0})"
    write(tmp_path, path + "protocols.csv", rows.assign(value=.3))
    with pytest.raises(ValueError, match="spatial comparator"):
        paper.country_weight_numbers(tmp_path)
