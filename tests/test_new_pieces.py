"""Checks of pieces 14, 15, 22, 31, 41, 52 on made-up data (no data file is read). Run from the repository folder:

    python -m pytest tests/test_new_pieces.py -q          (a few seconds)

The check of the recipe of piece 15 needs torch (the GPU Python); with another Python it is
skipped.
"""
import importlib.util

import numpy as np
import pandas as pd
import pytest

from cropyield import scores


def load(name, path):
    """Load a script as a module (its name starts with a number)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_centring_one_side_keeps_the_within_cross_product():
    """Property P3 of the paper, with the centring functions of the code:
    sum x~ y  =  sum x~ y~  =  sum x y~     (x~, y~ = minus the mean of the village-season)."""
    piece31 = load("piece31", "scripts/3_rq3_travel/31_targets.py")
    rng = np.random.default_rng(0)
    cells = rng.integers(0, 40, 300).astype(str)
    code = pd.factorize(cells)[0]
    X = rng.normal(size=(300, 5)) + 3 * rng.normal(size=(40, 5))[code]      # a large part between the cells
    y = rng.normal(size=300) + 2 * rng.normal(size=40)[code]
    Xw, yw = piece31.centre_in_cells(X, cells), scores.centred(y, cells)
    assert np.allclose(Xw.T @ y, Xw.T @ yw, atol=1e-5)
    assert np.allclose(X.T @ yw, Xw.T @ yw, atol=1e-5)
    assert not np.allclose(X.T @ y, Xw.T @ yw, atol=1.0)                     # tonnes on raw inputs is another thing


def test_a_list_with_no_order_finds_chance_and_a_perfect_list_finds_all():
    """Piece 41: 30 village-seasons of 10 fields. The weakest fifth = 2 fields per village-season."""
    piece41 = load("piece41", "scripts/4_rq4_use/41_visit_lists.py")
    rng = np.random.default_rng(1)
    cells = np.repeat(np.arange(30), 10).astype(str)
    y = rng.normal(2.5, 1.0, 300)
    part = pd.DataFrame({"village": cells, "cell": cells, "y": y,
                         "S abroad": np.zeros(300), "Sc abroad": y, "Sc home": -y})   # no order, perfect, upside down
    found = piece41.recall(part, seed=0)
    assert np.allclose(found["chance"], 0.2)                                 # 2 visits of 10, 2 weakest of 10
    assert np.allclose(found["S abroad"], found["chance"])                   # equal predictions share their places
    assert np.allclose(found["Sc abroad"], 1.0)                              # every weakest field is found
    assert np.allclose(found["Sc home"], 0.0)                                # the best fields are visited
    assert [piece41.number_of(0.2, n) for n in (3, 5, 7, 8, 12)] == [1, 1, 1, 2, 2]   # half up, at least 1


def test_the_variance_split_of_piece_33_adds_up_and_finds_each_level():
    """Piece 33, panel (b) of the why chart: the four shares add up to 1, and a column that varies at one level only
    puts all of its spread there (2 countries x 2 surveys x 3 village-seasons x 4 fields)."""
    piece33 = load("piece33", "scripts/3_rq3_travel/33_why_centring.py")
    df = pd.DataFrame({"country_iso3": np.repeat(["A", "B"], 24), "data_set": np.repeat(["a1", "a2", "b1", "b2"], 12),
                       "cell": np.repeat(np.arange(12), 4).astype(str)})
    inside = np.tile([1.0, -1.0, 2.0, -2.0], 12)                              # mean 0 in every village-season
    country = np.repeat([5.0, -5.0], 24)
    noise = np.random.default_rng(2).normal(size=48)
    shares = piece33.variance_shares(np.column_stack([inside, country, noise]), df)
    assert np.isclose(shares.sum(axis=1).iloc[0], 1.0)
    one = piece33.variance_shares(inside[:, None], df).iloc[0]
    assert np.isclose(one["inside villages"], 1.0)
    one = piece33.variance_shares(country[:, None], df).iloc[0]
    assert np.isclose(one["between countries"], 1.0)


def test_the_stack_and_the_combiners_of_piece_26():
    piece14 = load("piece14", "scripts/1_rq1_value/14_ladder.py")
    rng = np.random.default_rng(2)
    P_inner, P_test = rng.normal(size=(400, 3)), rng.normal(size=(50, 3))
    y = 1.0 + 2.0 * P_inner[:, 0] + 0.5 * P_inner[:, 1] + rng.normal(0, 0.01, 400)
    truth = 1.0 + 2.0 * P_test[:, 0] + 0.5 * P_test[:, 1]
    assert np.allclose(piece14.combine("OLS", P_inner, y, P_test), truth, atol=0.01)
    for name in piece14.COMBINERS:
        p = piece14.combine(name, P_inner, y, P_test)
        assert p.shape == (50,) and np.isfinite(p).all()
        assert np.corrcoef(p, truth)[0, 1] > 0.8                            # each one learns the simple rule

    preds = {name: P_test[:, j] for j, name in enumerate("abc")}
    inner = {name: P_inner[:, j].copy() for j, name in enumerate("abc")}
    inner["c"][0] = np.nan                                                   # member c has a missing inner prediction
    p, weights, _, _ = piece14.stack_of(["a", "b", "c", "d"], preds, inner, y, np.arange(400))
    assert set(weights) == {"a", "b"} and min(weights.values()) >= 0          # c and d are left out; weights >= 0
    assert np.allclose(p, truth, atol=0.01)


def test_the_pooled_split_of_piece_30_adds_up_and_twins_are_found():
    """Piece 22: in every re-draw the two parts of R2 add up to R2, for each data set and for their mean;
    "large only" drops the fields of village-seasons with fewer than 3 fields; a model that only knows the
    village has no part inside; two fields with the same pictures in one village-season are twins."""
    piece22 = load("piece22", "scripts/2_rq2_where/22_where.py")
    rng = np.random.default_rng(4)
    tables = []
    for data_set, villages in [("a_set", 30), ("b_set", 12)]:
        village = np.repeat(np.arange(villages), 6)
        village = np.append(village, [villages, villages + 1])               # two village-seasons of one field
        y = rng.normal(2.0, 1.0, len(village)) + rng.normal(0, 1.0, villages + 2)[village]
        meta = pd.DataFrame({"field_season_id": [f"{data_set}_{i}" for i in range(len(y))], "data_set": data_set,
                             "y": y, "village": village.astype(str), "cell": village.astype(str)})
        tables.append(meta.assign(arm="good", p=y + rng.normal(0, 0.7, len(y))))
        tables.append(meta.assign(arm="village", p=scores.cell_mean(y, meta.cell.to_numpy())))
    pred = pd.concat(tables, ignore_index=True)

    found, sizes = piece22.split_in_draws(pred, ["good", "village"], draws=40)
    for arm in ["good", "village"]:
        for drawn in [found["a_set"][arm], found["b_set"][arm]]:
            assert np.allclose(drawn["part_between"] + drawn["part_inside"], drawn["r2"])
        mean = {score: piece22.mean_of_data_sets(found, arm, score) for score in ["r2", "part_between", "part_inside"]}
        assert np.allclose(mean["part_between"] + mean["part_inside"], mean["r2"])
    assert np.allclose(found["a_set"]["village"]["part_inside"], 0) and np.all(found["a_set"]["village"]["rank_inside"] == 0)
    assert np.allclose(found["a_set"]["village"]["r2_between"], 1)
    assert sizes["a_set"] == {"fields": 182, "cells": 32}

    _, large = piece22.split_in_draws(pred, ["good"], large_only=True, draws=5)
    assert large["a_set"] == {"fields": 180, "cells": 30}

    steps = piece22.pooled_steps(found, [("good", "village")]).set_index("score")
    assert steps.loc["part_inside", "value"] > 0 and steps.loc["part_inside", "low"] > 0     # only "good" ranks fields

    fields = pd.DataFrame({"field_season_id": list("abcde"), "data_set": "a_set", "cell": ["v1", "v1", "v1", "v2", "v2"]})
    pictures = pd.DataFrame({"b1": [0.1, 0.1, 0.3, 0.1, np.nan], "b2": [0.5, 0.5, 0.5, 0.5, np.nan]}, index=list("abcde"))
    twins = piece22.same_pictures(fields, pictures).iloc[0]
    assert twins.fields == 5 and twins.twins == 2                            # a and b; d equals them in another village


def test_promised_and_delivered_of_piece_32_and_the_agreement_of_two_members():
    """Piece 15: the validation gain is the RMSE change from epoch 0 (the frozen network) to the chosen point,
    as the mean of the final fits; the test gain is PF against P0. Two members that differ only by a shift
    per village agree fully inside villages and less over all fields."""
    piece15 = load("piece15", "scripts/1_rq1_value/15_finetune_facts.py")
    lines = []
    for fold, zero in [(1, 4.0), (2, 1.0)]:                                  # epoch 0 is the same for each setting
        for inner_fold in [0, 1]:
            for config in ["g01", "g02"]:
                for epoch, error in [(0, zero + inner_fold), (1, 0.5 * zero)]:
                    lines.append({"data_set": "a_set", "fold": fold, "level": "outer", "inner_fold": inner_fold,
                                  "config": config, "epoch": epoch, "val_mse": error})
    lines.append({"data_set": "a_set", "fold": 1, "level": "inner 0", "inner_fold": 0, "config": "g01", "epoch": 0,
                  "val_mse": 99.0})                                          # a curve of an inner fit: not used
    curves = pd.DataFrame(lines)
    choices = pd.DataFrame({"data_set": "a_set", "fold": [1, 2, 1], "level": ["outer", "outer", "inner"],
                            "val_mse": [0.81 * 4.5, 0.64 * 1.5, 50.0]})      # RMSE x 0.9 and x 0.8
    paired = pd.DataFrame({"data_set": ["a_set", "a_set"], "a": ["PF", "S1+PF"], "b": ["P0", "S1+"],
                           "rmse_change_percent": [-1.0, 9.0], "rmse_change_percent_low": [-2.0, 8.0],
                           "rmse_change_percent_high": [0.5, 10.0], "rmse_p_holm": [0.3, 0.9]})
    table = piece15.promised(curves, choices, paired)
    row = table.iloc[0]
    assert row.fits == 2 and np.isclose(row.validation, -15.0)
    assert np.isclose(row.validation_min, -20.0) and np.isclose(row.validation_max, -10.0)
    assert (row.test, row.test_low, row.test_high) == (-1.0, -2.0, 0.5)
    mean = piece15.with_the_mean(table, {"percent": -1.0, "low": -2.0, "high": 0.5, "p": 0.3}).iloc[-1]
    assert mean.data_set == "pooled" and np.isclose(mean.validation, -15.0)

    rng = np.random.default_rng(5)
    cell = np.repeat(np.arange(20), 5)
    first = rng.normal(size=100)
    meta = pd.DataFrame({"field_season_id": np.arange(100), "data_set": "a_set", "cell": cell.astype(str)})
    pred = pd.concat([meta.assign(arm="GL", p=first), meta.assign(arm="TS", p=first + rng.normal(0, 2, 20)[cell])])
    alike = piece15.agreement(pred, ["GL", "TS", "OE"]).iloc[0]              # OE has no predictions: left out
    assert (alike.a, alike.b, alike.fields) == ("GL", "TS", 100)
    assert np.isclose(alike.r_inside, 1.0) and alike.r < 0.9


def test_the_charts_of_piece_33_draw_what_the_tables_say(tmp_path):
    """The curves chart draws 1 - R2 of the validation folds and marks the setting with the lowest mean validation
    error. The network chart takes each number from recipe.json: with another recipe it shows the other numbers."""
    import json

    import matplotlib
    matplotlib.use("Agg")
    piece52 = load("piece52", "scripts/5_figures/52_finetune_figures.py")
    summary = pd.DataFrame({"data_set": "a_set", "config": ["g01", "g01", "g02", "g02"], "epoch": [0, 1, 0, 1],
                            "val_r2": [0.1, 0.3, 0.1, 0.2], "train_loss": [np.nan, 0.8, np.nan, 0.9]})
    best = pd.DataFrame({"data_set": "a_set", "config": ["g01", "g02"], "best_epoch": [1, 1], "val_mse": [1.4, 1.6]})
    error, loss, top = piece52.curve_lines(summary, best, "a_set")
    assert top.config == "g01" and np.allclose(error["g01"], [0.9, 0.7]) and loss.loc[1, "g02"] == 0.9

    setting = {"optimizer": "adamw", "lr": 0.001, "weight_decay": 0.5, "dropout": 0.2, "varies": "the base"}
    recipe = {"width": 96, "blocks": 3, "heads": 4, "mlp_width": 384, "band_groups": {"a": 3, "b": 1},
              "code_widths": {"month": 24, "band_group": 24, "place_in_series": 48}, "encoder_numbers": 1_230_000,
              "head_lr_factor": 5.0, "grad_clip": 2.0, "epochs": 17, "seeds": [1, 2],
              "batch_size": {"default": 32, "more_than_5000_fields": 128}, "base": setting,
              "grid": {"g01": setting, "g02": setting}}
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    pd.DataFrame({"months_median": [10.0, 10.0], "months_least": [7, 4]}).to_csv(tmp_path / "steps.csv", index=False)
    fig = piece52.fig_network(tmp_path)
    shown = " | ".join(text.get_text() for text in fig.axes[0].texts)
    for words in ["1.23 M parameters", "transformer block 3", "4 heads", "96 → 384 → 96", "linear 96 → 1",
                  "at most 17 epochs; 2 settings; 2 seeds", "weight decay 0.5", "$10^{-3}$ (encoder), 0.005 (head)",
                  "dropout 0.2; gradient clipped to length 2", "batches of 32 fields (Kenya: 128)",
                  "c is 4 to 12 months (median 10)", "21 tokens for a field with 10 months"]:
        assert words in shown, words
    assert "transformer block 4" not in shown


def test_the_recipe_of_piece_32_is_the_network_of_the_code():
    """Piece 15 with torch: the parts of the network add up to the encoder, the two fixed tables are not
    trained, and the recipe holds the constants of src/cropyield/finetune.py."""
    pytest.importorskip("torch")
    from cropyield import finetune
    piece15 = load("piece15", "scripts/1_rq1_value/15_finetune_facts.py")
    parts, model = piece15.network(finetune)
    recipe = piece15.recipe(finetune, model, parts)
    encoder = sum(p.numel() for p in model.encoder.parameters())
    fixed = parts.numbers[parts.part.isin(["month_embed", "pos_embed"])].sum()
    assert recipe["encoder_numbers"] == encoder and recipe["encoder_trained"] == encoder - fixed
    assert parts.trained[parts.part.isin(["month_embed", "pos_embed"])].sum() == 0
    assert (recipe["width"], recipe["blocks"], recipe["epochs"]) == (128, len(model.encoder.blocks), finetune.EPOCHS)
    assert recipe["grid"] == finetune.GRID and recipe["head_numbers"] == 129
    assert sum(recipe["code_widths"].values()) == recipe["width"]


def test_learning_curve_labels_use_only_the_training_counts_of_inner_fits(tmp_path, monkeypatch):
    """The paper-only build has the public per-fit choices and no field or epoch Parquet files."""
    piece52 = load("piece52", "scripts/5_figures/52_finetune_figures.py")
    monkeypatch.setattr(piece52, "R", tmp_path)
    monkeypatch.setattr(piece52.F, "ORDER", ["kenya_oaf"])
    monkeypatch.delenv("CROPYIELD_FINETUNE_SOURCE", raising=False)
    piece = tmp_path / "13_finetune"
    piece.mkdir()
    pd.DataFrame(dict(data_set="kenya_oaf", config=np.repeat(["g01", "g02", "g03"], 3), epoch=[0, 1, 2] * 3,
                      val_r2=[0.2, 0.3, 0.25, 0.2, -2, 0.25, 0.2, -1, -5.4],
                      train_loss=[1, 1.6, 0.8] * 3)).to_csv(piece / "curves_summary.csv", index=False)
    pd.DataFrame([dict(data_set="kenya_oaf", config="g01", best_epoch=1, val_mse=0.7)]).to_csv(
        piece / "best_per_setting.csv", index=False)
    pd.DataFrame(dict(data_set="kenya_oaf", level=["outer", "inner", "inner", "inner"],
                      n_fit=[1700, 900, 1200, 1], arm=["PF", "PF", "PF", "other"])).to_csv(
        piece / "choices.csv", index=False)
    pd.DataFrame(dict(data_set=["kenya_oaf", "pooled"], validation=0.04, validation_min=-2., validation_max=1.,
                      test=-0.025, test_low=-1., test_high=1., test_p_holm=1.)).to_csv(tmp_path / "promised.csv", index=False)
    fig = piece52.fig_curves(facts=tmp_path)
    try:
        curve, effects = fig.axes
        assert curve.get_title(loc="right") == "n = 1,050"
        upper = curve.get_ylim()[1]
        assert 1.6 < upper < 3.0
        assert set(curve.texts[0].get_text().splitlines()) == {"g02  3.00 (ep. 1)", "g03  6.40 (ep. 2)"}
        assert set(map(tuple, curve.collections[0].get_offsets())) == {(1, upper), (2, upper)}
        labels = [text.get_text() for text in effects.texts]
        assert labels.count("0.0") == 4 and "+0.0" not in labels and "−0.0" not in labels
    finally:
        piece52.plt.close(fig)


@pytest.mark.parametrize(("piece", "upstream"), [
    ("51", "14"), ("52", "15"), ("53", "14 22"), ("54", "22"),
    ("61", "14 15"), ("62", "14"), ("63", "14 22"),
])
def test_paper_entry_points_stop_before_mixing_fine_tuning_runs(piece, upstream, tmp_path, monkeypatch):
    import json
    from pathlib import Path
    import runpy
    import shutil

    root = Path(__file__).resolve().parents[1]
    for folder in ["5_figures", "6_tables"]:
        shutil.copytree(root / "scripts" / folder, tmp_path / "scripts" / folder, ignore=shutil.ignore_patterns("__pycache__"))
    results = tmp_path / "results"
    from cropyield import data

    model_run = results / "13_finetune"
    model_run.mkdir(parents=True)
    receipt = {"source": "13_finetune", "sha256": "a" * 64,
               "fold_protocol": data.FOLD_PROTOCOL, "fold_sha256": data.FOLD_SHA256}
    (model_run / "finetune_source.json").write_text(json.dumps(receipt))
    for name in ["chosen.csv", "choices.csv", "curves_summary.csv", "best_per_setting.csv"]:
        (model_run / name).touch()
    for name in ["14_ladder", "15_finetune_facts", "22_where"]:
        folder = results / name
        folder.mkdir()
        (folder / "finetune_source.json").write_text(json.dumps({**receipt, "sha256": "b" * 64}))
    script = next((tmp_path / "scripts").glob(f"*/{piece}_*.py"))
    monkeypatch.setenv("CROPYIELD_FINETUNE_SOURCE", "current")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=f"python run_all.py {upstream}'"):
        runpy.run_path(str(script), run_name="__main__")
    assert not (results / "figures").exists() and not (tmp_path / "report/generated").exists()
def test_signed_r2_contributions_are_visible_and_shares_use_net_skill(monkeypatch):
    chart = load("components", "scripts/5_figures/53_where_figures.py")
    names = ["kenya_oaf", "malawi_2022"]
    monkeypatch.setattr(chart.F, "ORDER", names)
    survey = pd.DataFrame(dict(data_set=names, arm="L4", part_between=[.3, -.4], part_inside=[-.1, .1], s=.4))
    pooled = pd.DataFrame(dict(data_set=["pooled"], scope="all fields", arm="L4", part_between=-.05,
                               part_inside=0., s=.4))
    ladder = pd.DataFrame([dict(arm=arm, score=score, value=v, scope="all fields")
                           for arm in chart.STEPS for score, v in (("part_between", .7), ("part_inside", -.4),
                                                                   ("r2", .3))])
    fig, (left, right) = chart.plt.subplots(1, 2)
    try:
        chart.panel_ladder(left, ladder)
        chart.panel_data_sets(right, survey, pooled)
        assert [p.get_height() for p in left.containers[1]] == [-.4] * 5
        assert all(p.get_y() == 0 for p in left.containers[1])
        assert left.get_ylim()[0] < -.4 < .7 < left.get_ylim()[1]
        np.testing.assert_allclose([p.get_width() for p in right.patches[:4]], [.3, -.1, -.4, .1])
        assert right.get_xlim()[0] < -.4 < .3 < right.get_xlim()[1]
        assert "150 %" in {label.get_text() for label in right.texts}
        assert "—" in {label.get_text() for label in right.texts}
    finally:
        chart.plt.close(fig)
