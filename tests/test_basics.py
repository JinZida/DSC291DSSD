"""Checks of the rules that protect the results. Run from the repository folder:

    python -m pytest tests -q          (about 1 minute)
"""
import importlib.util
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cropyield import data, features, ladder, scores, splits


def test_the_lock():
    """No locked field is in the table, and every field has a yield."""
    df = data.load_fields()
    assert set(df.fold) == {1, 2, 3, 4}                      # fold 0 is not there
    assert df.yield_t_ha.notna().all()
    frozen = data.fold_manifest()
    sealed = set(frozen.loc[frozen.fold.eq(0), "field_season_id"])
    assert len(sealed) == 4_509 and len(df) == 31_723
    assert set(df.field_season_id) == set(frozen.field_season_id) - sealed
    assert df.set_index("field_season_id").fold.equals(
        frozen.loc[frozen.fold.ne(0)].set_index("field_season_id").fold)


def test_no_training_field_within_2_km_of_a_test_field():
    df = data.load_fields()
    for data_set in data.SCORED:
        part = df[df.data_set == data_set].reset_index(drop=True)
        points = splits.xyz(part)
        for k in splits.OPEN_FOLDS:
            train, test = splits.village_split(part, k)
            assert len(np.intersect1d(train, test)) == 0
            assert not splits.near(points[train], points[test], 2.0).any()
            for inner_train, inner_test in splits.inner_folds(part, train):
                assert np.isin(inner_train, train).all() and np.isin(inner_test, train).all()
                assert not splits.near(points[inner_train], points[inner_test], 2.0).any()


def test_the_split_of_r2_adds_up():
    rng = np.random.default_rng(0)
    y, p = rng.normal(2, 1, 500), rng.normal(2, 1, 500)
    cells = rng.integers(0, 60, 500).astype(str)
    part = scores.split_r2(y, p, cells)
    assert abs(scores.r2(y, p) - part["part_between"] - part["part_inside"]) < 1e-12
    assert abs(part["part_between"] - part["s"] * part["r2_between"]) < 1e-12


def test_a_test_yield_never_reaches_a_prediction():
    """The probe: change every yield outside the training rows. No prediction may move."""
    df = data.load_fields()
    df = df[df.data_set == "malawi_2023"].reset_index(drop=True)
    monthly = features.monthly_table(data.load_pictures())
    M = monthly.reindex(df.field_season_id).to_numpy()
    A1 = features.season_table(monthly).reindex(df.field_season_id).to_numpy()
    train, test = splits.village_split(df, 1)
    folds = [(1, train, test)]
    y = df.yield_t_ha.to_numpy()
    y_changed = y.copy()
    outside = np.setdiff1d(np.arange(len(df)), train)
    y_changed[outside] = 99.0
    inputs = dict(ridge_inputs={"A1": A1, "M": M}, tree_inputs={"G": M}, folds=folds)
    before = ladder.run_folds(df, y, **inputs)
    after = ladder.run_folds(df, y_changed, **inputs)
    assert np.array_equal(before.p.to_numpy(), after.p.to_numpy())


def test_a_test_yield_never_reaches_a_head_of_rq3():
    """The same probe for the three targets of RQ3 (tonnes, z-score, village-centred): once inside one data set
    (village fold 1), once with a held-out country. Change every yield outside the training rows. No prediction
    of the 24 heads and the 3 stacks may move."""
    spec = importlib.util.spec_from_file_location("piece31", "scripts/3_rq3_travel/31_targets.py")
    piece31 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(piece31)
    fields = data.load_fields()
    for names in [["malawi_2023"], ["malawi_2023", "zimbabwe_lacuna"]]:
        df = fields[fields.data_set.isin(names)].reset_index(drop=True)
        train, test = splits.village_split(df, 1) if len(names) == 1 else splits.country_split(df, "MWI")
        inputs, centred = piece31.picture_inputs(df)
        y = df.yield_t_ha.to_numpy()
        y_changed = y.copy()
        y_changed[np.setdiff1d(np.arange(len(df)), train)] = 99.0
        before, _ = piece31.fit_all(df, y, inputs, centred, {}, train, test)
        after, _ = piece31.fit_all(df, y_changed, inputs, centred, {}, train, test)
        for head in piece31.HEADS + list(piece31.STACKS):
            assert np.isfinite(before[head]).all() and np.array_equal(before[head], after[head]), (names, head)


@pytest.mark.parametrize(("args", "expected"), [
    (["--inspect-start"], data.SCORED),
    (["malawi_2023,kenya_oaf", "--inspect-start"], ["malawi_2023", "kenya_oaf"]),
])
def test_rq3_preview_prints_surveys_without_accessing_data(args, expected, monkeypatch, capsys, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/3_rq3_travel/31_targets.py"

    def unexpected_load():
        pytest.fail("The preview should exit before loading fields")

    monkeypatch.setattr(data, "load_fields", unexpected_load)
    monkeypatch.setattr(sys, "argv", [str(script), *args])
    monkeypatch.chdir(tmp_path)

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(script), run_name="__main__")

    assert exit_info.value.code in (None, 0)
    assert capsys.readouterr().out.strip() == f"data_sets ({len(expected)} surveys) = {expected}"
    assert not (tmp_path / "results").exists()


def test_rq3_walkthrough_writes_pipeline_outputs_to_a_fresh_folder(monkeypatch, capsys, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/3_rq3_travel/31_targets.py"
    main = runpy.run_path(str(script))["main"]
    piece = main.__globals__
    rng = np.random.default_rng(31)
    fields = pd.DataFrame([
        {"field_season_id": f"{country}-{fold}-{i}", "data_set": survey, "country_iso3": country,
         "village": f"{country}-{fold}", "cell": f"{country}-{fold}-2023", "season_year": 2023, "season": "A",
         "latitude": -13.0, "longitude": 34.0 + 0.03 * fold + 0.001 * i, "fold": fold,
         "yield_t_ha": rng.uniform(1, 6)}
        for country, survey in [("MWI", "malawi_2023"), ("KEN", "kenya_oaf")]
        for fold in range(1, 5) for i in range(3)
    ])
    for fold in range(1, 5):
        fields[f"gap_{fold}"] = False
    raw = {arm: rng.normal(size=(len(fields), 2)) for arm in piece["PICTURES"]}
    centred = {arm: piece["centre_in_cells"](X, fields.cell.to_numpy()) for arm, X in raw.items()}
    controls = {arm: raw["A1"] for arm in piece["CONTROLS"] if arm != "ZERO"}
    monkeypatch.setattr(data, "load_fields", lambda: fields)
    monkeypatch.setitem(piece, "picture_inputs", lambda df: (raw, centred))
    monkeypatch.setitem(piece, "control_tables", lambda df: controls)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.chdir(tmp_path)

    saved = Path("results/31_targets")
    saved.mkdir(parents=True)
    (saved / "ranks.csv").write_text("saved ranks", encoding="utf-8")
    main(["--walkthrough", "malawi_2023"])

    output_line = capsys.readouterr().out.splitlines()[0]
    assert output_line.startswith("Walkthrough outputs: ")
    out = Path(output_line.removeprefix("Walkthrough outputs: "))
    assert out.parent == tmp_path
    assert {file.name for file in out.iterdir()} == {
        "predictions.parquet", "weights.csv", "alphas.csv", "ranks.csv", "families.csv", "controls.csv", "boxes.csv", "shuffle_flags.csv",
    }
    predictions = pd.read_parquet(out / "predictions.parquet")
    assert set(predictions.setting) == {"country", "village"}
    assert set(predictions.run) == {"new", "shuffled"}
    assert not predictions.empty
    weights = pd.read_csv(out / "weights.csv")
    assert set(weights["stack"]) == {"S", "Sz", "Sc"}
    assert set(weights.input) == set(piece["PICTURES"])
    penalties = pd.read_csv(out / "alphas.csv")
    assert not penalties.duplicated(["setting", "fold", "arm"]).any()
    assert set(piece["HEADS"]) <= set(penalties.arm)
    assert [file.name for file in saved.iterdir()] == ["ranks.csv"]
    assert (saved / "ranks.csv").read_text(encoding="utf-8") == "saved ranks"


def test_rq3_rejects_a_mistyped_walkthrough_flag(monkeypatch, capsys, tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/3_rq3_travel/31_targets.py"
    main = runpy.run_path(str(script))["main"]

    def unexpected_load():
        pytest.fail("Invalid options should exit before loading fields")

    monkeypatch.setattr(data, "load_fields", unexpected_load)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        main(["malawi_2023", "--walkthroug"])

    assert exit_info.value.code == 2
    assert "unrecognized arguments" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_shuffled_yields_give_no_skill():
    """Leak test of the main table: with the yields dealt at random, no score is far from 0."""
    flags = pd.read_csv("results/11_first_ladder/shuffle_flags.csv")
    assert not flags.flag.any()
