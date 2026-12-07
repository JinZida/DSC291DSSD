"""Pair transfer comparisons on identical fields and bootstrap draws."""
import importlib.util
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parents[1]


def load_script(path):
    spec = importlib.util.spec_from_file_location("script", ROOT / path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.fixture
def transfer():
    return load_script("scripts/3_rq3_travel/32_transfer_split.py")


def test_interaction_pairs_surveys_and_draws_before_pooling(transfer):
    # In country holdouts, centring adds 0.1 and 0.3 in the two surveys. At home it
    # adds 0.0 and 0.2. Shared noise shifts both gains together across draws.
    noise = np.array([0, 0.125, -0.125, -0.0625])
    draws = {}
    for setting, gains in [("country", [0.1, 0.3]), ("village", [0.0, 0.2])]:
        baseline = [np.array([0.40, 0.35, 0.45, 0.30]), np.array([0.15, 0.20, 0.08, 0.05])]
        draws[(setting, "S", "tonnes")] = [(None, rank) for rank in baseline]
        draws[(setting, "S", "z")] = [(None, rank + 0.15 + noise) for rank in baseline]
        draws[(setting, "S", "c")] = [(None, rank + gain + noise) for rank, gain in zip(baseline, gains)]
    results = pd.DataFrame(transfer.stack_contrasts(draws)).set_index(["setting", "model"])
    for key, expected in [(("abroad - home", "c - tonnes"), 0.1),
                          (("country", "c - z"), 0.05), (("village", "c - z"), -0.05)]:
        row = results.loc[key]
        np.testing.assert_allclose([row["mean"], row.low, row.high], expected, atol=1e-14)
        assert row.input == "S" and row.score == "rank_inside"


def small_survey():
    base = pd.DataFrame({"field_season_id": [23, 11], "y": [1.5, 3.0],
                         "village": ["x", "y"], "cell": ["x1", "y1"], "p": [0.5, -1.0]})
    return pd.concat([base.assign(setting=s, arm=a) for s in ["village", "country"] for a in ["S", "Sz", "Sc"]],
                     ignore_index=True).sample(frac=1, random_state=11)


def test_arms_are_paired_by_id_despite_arbitrary_row_order(transfer, monkeypatch):
    monkeypatch.setattr(transfer, "INPUTS", ["S"])
    result = list(transfer.matched_heads(small_survey()))
    assert len(result) == 6
    assert all(rows.field_season_id.tolist() == [11, 23] for _, _, _, rows in result)


@pytest.mark.parametrize("bad_col,bad_value", [("field_season_id", 77), ("village", "z"), ("cell", "z2"),
                                               ("y", 7.0), ("p", np.nan), ("field_season_id", 11)])
def test_mismatched_or_missing_data_cannot_silently_enter_paired_result(transfer, monkeypatch, bad_col, bad_value):
    monkeypatch.setattr(transfer, "INPUTS", ["S"])
    survey = small_survey()
    loc = (survey.setting == "country") & (survey.arm == "Sc") & (survey.field_season_id == 23)
    survey.loc[loc, bad_col] = bad_value
    with pytest.raises(ValueError):
        list(transfer.matched_heads(survey))


def test_sensitivity_visit_columns_share_main_tie_and_quota_rule():
    visits = load_script("scripts/4_rq4_use/41_visit_lists.py")
    # Seven fields give one visit. At a tie for the two lowest predicted fields, the
    # weakest field gets half a visit. A constant predictor reaches chance exactly.
    part = pd.DataFrame({"cell": ["c"] * 7, "village": ["v"] * 7, "y": np.arange(7),
                         "alternate": [0, 0, 1, 2, 3, 4, 5], "tied": [1] * 7})
    result = visits.recall(part, seed=41, lists=("alternate", "tied"))
    assert set(result) == {"alternate", "tied", "chance"}
    np.testing.assert_allclose(result["alternate"], 0.5)
    np.testing.assert_allclose(result["tied"], 1/7)
    np.testing.assert_allclose(result["chance"], 1/7)


def test_the_same_field_must_have_the_same_crop_cut_in_all_lists(tmp_path):
    visits = load_script("scripts/4_rq4_use/41_visit_lists.py")
    fields = pd.DataFrame({"run": "new", "data_set": "sample", "cell": "c", "village": "v",
                           "field_season_id": np.arange(5), "y": np.arange(5), "p": np.arange(5)})
    pred = pd.concat([fields.assign(arm=a, setting=s) for a,s in [("S","country"),("Sc","country"),("Sc","village")]],
                     ignore_index=True)
    path = tmp_path / "pred.parquet"
    pred.to_parquet(path, index=False)
    assert len(visits.read_lists(path)) == 5
    pred.loc[0, "y"] = 5
    pred.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="disagree"):
        visits.read_lists(path)


def test_local_contrast_weights_cells_then_surveys_and_handles_ties(transfer):
    # Two eligible seasons of village A in survey 1 have gains of 2 and -1
    # (a constant centred prediction counts as 0). Survey 2 has one with gain
    # of 1 (a constant tonnes prediction counts as 0). Resampling whole villages
    # keeps the two seasons together. Pooled gain is ((2 - 1)/2 + 1)/2 = 0.75.
    parts = []
    for group, cell, village, n, shape in [
        ("s1", "a1", "a", 3, (1, -1, 1)), ("s1", "a2", "a", 6, (1, 1, 0)),
        ("s2", "b1", "b", 5, (1, 0, 1)), ("s2", "b2", "c", 4, (0, 1, -1)),
        ("s2", "b3", "d", 2, (1, 1, -1)),
    ]:
        x = np.arange(n)
        for arm, slope in zip(["S", "Sc"], shape[1:]):
            parts.append(pd.DataFrame({"data_set": group, "setting": "country", "village": village, "cell": cell,
                                       "field_season_id": [f"{cell}{i}" for i in x], "y": x * shape[0],
                                       "p": slope * x, "arm": arm}))
    result = transfer.local_order(pd.concat(parts, ignore_index=True)).set_index("data_set")
    row = result.loc["pooled"]
    np.testing.assert_allclose([row.difference, row.low, row.high], 0.75)
    assert row.eligible_cells == 3 and row.constant_y == 1
    assert row.constant_tonnes == 1 and row.constant_centred == 1


def test_aggregating_all_visit_slots_weights_rounded_quotas():
    visits = load_script("scripts/4_rq4_use/41_visit_lists.py")
    # 2 lists of 8 fields give a quota of 4, and one list of 16 fields gives 3.
    quota = visits.total_visits(pd.DataFrame({"cell": ["a"] * 8 + ["b"] * 8}))
    assert quota == 4
    table = pd.DataFrame({"data_set": ["x", "y", "pooled"], "list": ["chance"] * 3,
                          "recall": [0.25, 3/16, (0.25 + 3/16)/2], "visits": [quota, 3, 7],
                          "fields": [16, 16, 32], "lists": [2, 1, 3]})
    row = visits.all_visits(table).iloc[0]
    assert row["list"] == "chance"
    assert row.visits == 7 and row.lists == 3 and row.fields == 32
    assert row.recall == pytest.approx((1 + 9/16)/7)


def test_visit_figure_shows_paired_differences_in_points_on_equal_scales():
    m = load_script("scripts/5_figures/55_visit_figure.py")
    names = m.F.ORDER + ["pooled"]
    recall = pd.DataFrame({"list": "Sc abroad", "data_set": names, "lists": 83})
    pairs = pd.DataFrame([dict(data_set=d, a="Sc abroad", b=b, difference=g, low=g-0.015, high=g+0.015, p_holm=1)
                          for d in names for b, g in [("chance", 0.11), ("S abroad", -0.005), ("Sc home", 0.8)]])
    f = m.contrast_figure(pairs.sample(frac=1, random_state=4), recall)
    try:
        left, right = f.axes
        assert left.get_xlim() == right.get_xlim()
        labels = [a.get_text() for a in left.texts]
        assert labels.count("83") == 9
        for axis, expected in [(left, 11), (right, -0.5)]:
            for segments in axis.collections[0].get_segments():
                np.testing.assert_allclose(segments[:, 0], [expected-1.5, expected+1.5])
            np.testing.assert_allclose(axis.collections[1].get_offsets()[:, 0], expected)
    finally:
        m.plt.close(f)


def test_three_targets_plots_the_score_and_interval_for_every_head_and_stack(monkeypatch):
    m = load_script("scripts/5_figures/54_why_figures.py")
    saved = []
    monkeypatch.setattr(m, "save", lambda fig, *_: saved.append(fig))
    monkeypatch.setattr(m, "PAPER", True)
    rows = []
    for s, setting in enumerate(["village", "country"]):
        for i, inp in enumerate(["S", *m.INPUTS]):
            for k, model in enumerate(["tonnes", "z", "c"]):
                mean = 0.2 + s * 0.03 - i * 0.008 + k * 0.004
                rows.append(dict(setting=setting, input=inp, model=model, score="rank_inside",
                                 mean=mean, low=mean-0.014, high=mean+0.009))
    scores = pd.DataFrame(rows)
    distractors = pd.concat([scores.assign(score="rank_between", mean=0.8), scores.assign(model="c - tonnes", mean=0.4)])
    m.fig_three_targets(pd.concat([scores, distractors]).sample(frac=1, random_state=9))
    fig, = saved
    try:
        for axis, setting in zip(fig.axes, ["village", "country"]):
            actual = axis.collections
            for j, row in enumerate(scores[scores.setting == setting].itertuples()):
                [segment] = actual[2 * j].get_segments()
                np.testing.assert_allclose(segment[:, 0], [row.low, row.high])
                np.testing.assert_allclose(actual[2 * j + 1].get_offsets()[0, 0], row.mean)
        assert "Buffered" in fig.axes[0].get_title(loc="left")
        assert "Held-out country" in fig.axes[1].get_title(loc="left")
        assert fig.axes[0].get_xlim() == fig.axes[1].get_xlim()
        fig.canvas.draw()
        titles = [ax._left_title.get_window_extent(fig.canvas.get_renderer()) for ax in fig.axes]
        assert titles[0].x1 < titles[1].x0
    finally:
        m.plt.close(fig)


def test_talk_heading_and_note_clear_the_entire_plotted_area(tmp_path, monkeypatch):
    style = load_script("scripts/5_figures/figure_style.py")
    monkeypatch.setattr(style, "OUT", tmp_path / "talk")
    fig, ax = style.plt.subplots(figsize=(4, 2))
    ax.plot([1, 2], [3, 4])
    ax.set_xlabel("Held-out country score")
    ax.set_title("Per-survey estimates", pad=24)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    plotted = fig.get_tightbbox(renderer).transformed(fig.dpi_scale_trans)
    style.save(fig, "example.png", "A heading that needs an extra line on this narrow chart", "One note.")
    assert fig._suptitle.get_window_extent(renderer).y0 > plotted.y1
    assert fig.texts[-1].get_window_extent(renderer).y1 < plotted.y0
    assert (style.OUT / "example.png").is_file()


def test_tuning_figure_keeps_absolute_scores_and_complete_penalty_paths():
    m = load_script("scripts/5_figures/54_why_figures.py")
    def row(value, **labels):
        return dict(data_set="pooled", value=value, low=value-0.01, high=value+0.01, **labels)

    metrics = ["rank_inside", "recall"]
    protocols = pd.DataFrame([row(value, protocol=key, metric=metric, arm=arm)
                              for key in ["spatial", "original", "felix", "country_weights"]
                              for metric in metrics for arm, value in [("T", 0.215), ("C", 0.305), ("C-T", 0.09)]])
    alphas = np.logspace(-3, 5, 17)
    grid = pd.DataFrame([row(delta, weight_rule=rule, alpha=alpha, metric=metric, arm="C-T")
                         for rule, delta in [("spatial", -0.01), ("country", 0.03)]
                         for alpha in alphas for metric in metrics])
    f = m.tuning_figure(grid.sample(frac=1, random_state=1), protocols)
    try:
        table, ranks, recall = f.axes
        text = {a.get_text() for a in table.texts}
        assert {"0.215", "0.305", "21.5", "30.5"} <= text
        for axis, expected in [(ranks, [-0.01, 0.03]), (recall, [-1, 3])]:
            for line, gain in zip(axis.lines[:2], expected):
                np.testing.assert_array_equal(line.get_xdata(), alphas)
                np.testing.assert_allclose(line.get_ydata(), gain)
    finally:
        m.plt.close(f)
    with pytest.raises(ValueError, match="Incomplete"):
        m.tuning_figure(grid.iloc[1:], protocols)
    base = protocols[protocols.protocol == "spatial"].drop(columns="protocol")
    clusters = pd.concat([base.assign(setting="abroad"), base.assign(setting="local", value=0.123),
                          base.assign(data_set="s1", setting="abroad", value=0.333)])
    new = m.include_clusters(protocols, clusters)
    assert len(new[new.protocol == "clusters"]) == len(base)
    f = m.tuning_figure(grid, new)
    try:
        text = {a.get_text() for a in f.axes[0].texts}
        assert "Five spatial cluster folds" in text and "0.123" not in text and "0.333" not in text
    finally:
        m.plt.close(f)


def test_table_separates_the_three_rank_scores_from_paired_contrasts(tmp_path, monkeypatch):
    table = load_script("scripts/6_tables/64_make_rq3_table.py")
    monkeypatch.setattr(table, "OUT", tmp_path)
    monkeypatch.setattr(table, "INPUTS", {})
    rows = [("country", "tonnes", 0.19), ("country", "z", 0.207), ("country", "c", 0.281),
            ("country", "z - tonnes", 0.017), ("country", "c - tonnes", 0.091), ("village", "c - tonnes", -0.007)]
    scores = pd.DataFrame([dict(setting=s, model=m, input="S", score="rank_inside", mean=v, low=v-0.03, high=v+0.03)
                           for s, m, v in rows]).set_index(["setting", "input", "model", "score"])
    table.targets_table(scores)
    tex = (tmp_path / "tab_rq3.tex").read_text(encoding="utf-8")
    assert "0.190 & 0.207 & 0.281 & +0.017" in tex
    assert r"\textbf{+0.091 [+0.061, +0.121]}" in tex


def test_visit_table_distinguishes_survey_and_slot_weighting(tmp_path, monkeypatch):
    table = load_script("scripts/6_tables/65_make_rq4_table.py")
    monkeypatch.setattr(table, "RESULTS", tmp_path)
    monkeypatch.setattr(table, "OUT", tmp_path / "table.tex")
    monkeypatch.setattr(table, "NAMES", {"pooled": "Mean of 9"})
    survey = pd.DataFrame({"data_set": "pooled", "list": ["chance", "S abroad", "Sc abroad", "Sc home"],
                           "lists": 55, "recall": [0.20, 0.27, 0.30, 0.32]})
    survey.to_csv(tmp_path / "recall.csv", index=False)
    survey.assign(recall=[0.205, 0.25, 0.26, 0.28], visits=157).to_csv(tmp_path / "all_visits.csv", index=False)
    pairs = pd.DataFrame([dict(data_set="pooled", a="Sc abroad", b="chance", difference=0.1, low=0.07, high=0.14)])
    pairs.to_csv(tmp_path / "paired.csv", index=False)
    table.main()
    tex = table.OUT.read_text(encoding="utf-8")
    assert "Mean of 9 & --- & 20.0 & 27.0 & 30.0 & 32.0" in tex
    assert "All visits & 55 & 20.5 & 25.0 & 26.0 & 28.0 & +5.5" in tex
    assert "157 visit slots" in tex
