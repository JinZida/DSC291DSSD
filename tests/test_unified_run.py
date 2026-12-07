"""A prediction can have the right survey and row count while using the wrong fold."""
import pandas as pd
import pytest

from cropyield.verify_run import check_prediction_keys, check_transfer_coverage


def test_release_audit_checks_outer_ids_and_all_inner_training_memberships(tmp_path):
    scored = pd.DataFrame({"field_season_id": list("abcd"), "fold": [1, 2, 3, 4], "data_set": "survey"})
    expected = scored.set_index("field_season_id")
    path = tmp_path / "predictions.parquet"
    scored.to_parquet(path, index=False)
    assert check_prediction_keys(path, "outer", expected)["field_seasons"] == 4
    outer = scored.copy()
    outer.loc[[0, 1], "fold"] = [2, 1]
    outer.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Outer predictions"):
        check_prediction_keys(path, "outer", expected)
    scored.assign(field_season_id=list("abcx")).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="cohort"):
        check_prediction_keys(path, "outer", expected)
    inner = pd.concat([scored[scored.fold != k].assign(fold=k) for k in range(1, 5)], ignore_index=True)
    inner.to_parquet(path, index=False)
    assert check_prediction_keys(path, "inner", expected)["prediction_rows"] == 12
    inner.iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="three eligible"):
        check_prediction_keys(path, "inner", expected)
    pd.concat([inner, scored.iloc[[0]]]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="three eligible"):
        check_prediction_keys(path, "inner", expected)


def test_prediction_union_cannot_conceal_missing_or_duplicate_rows_for_one_model(tmp_path):
    rows = pd.DataFrame({"field_season_id": list("abcd"), "fold": [1, 2, 3, 4], "data_set": "survey"})
    truth = rows.set_index("field_season_id")
    complete = pd.concat([rows.assign(arm="a"), rows.assign(arm="b")], ignore_index=True)
    path = tmp_path / "model_predictions.parquet"
    complete.to_parquet(path, index=False)
    assert check_prediction_keys(path, "outer", truth)["prediction_rows"] == 8
    complete.iloc[1:].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Incomplete model"):
        check_prediction_keys(path, "outer", truth)
    pd.concat([complete, complete.iloc[[0]]]).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="Duplicate prediction"):
        check_prediction_keys(path, "outer", truth)


def test_every_published_transfer_comparison_must_cover_the_full_cohort():
    cases = [(31, "country", "new"), (31, "country", "shuffled"), (31, "village", "new"),
             (31, "village", "shuffled"), (33, "country", "new"), (33, "village", "new"), (34, "country", "new"),
             (34, "country", "country_weights")]
    coverage = pd.DataFrame(cases, columns=["stage", "setting", "run"]).assign(
        expected_fields=9, observed_fields=9, sealed_fields=0, duplicate_rows=0, missing_rows=0, unexpected_rows=0)
    check_transfer_coverage(coverage, 9)
    for mismatch in (pd.concat([coverage.iloc[1:], coverage.iloc[[1]]]),
                     coverage.assign(expected_fields=8, observed_fields=8), coverage.assign(sealed_fields=1)):
        with pytest.raises(ValueError, match="Incomplete transfer coverage"):
            check_transfer_coverage(mismatch, 9)
