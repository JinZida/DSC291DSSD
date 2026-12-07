"""Check the data displayed in the coauthors' four-panel charts against the common-fold aggregates."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cropyield import author_figures as charts


RESULTS = Path(__file__).resolve().parents[1] / "results"
FROZEN = RESULTS / "12_foundation_models/frozen_only"
RUNGS = ["L0", "L1", "L2", "L3"]


def test_rq1_draws_observed_scores_and_side_comparisons():
    base = FROZEN / "14_ladder"
    metrics = pd.read_csv(base / "metrics.csv")
    steps = pd.read_csv(base / "steps.csv")
    side = pd.read_csv(base / "side_pooled.csv")
    heads = pd.read_csv(RESULTS / "12_foundation_models/metrics.csv").query("run == 'new'")
    names = {s: s for s in metrics.data_set.unique()}
    fig = charts.rq1(metrics, steps, pd.read_csv(base / "pooled.csv"), side, heads, RUNGS, names)
    try:
        a, b, c, d = fig.axes
        np.testing.assert_allclose(a.lines[-1].get_ydata(), metrics.groupby("arm").r2.median().loc[RUNGS])
        added = steps.query("a == 'L2' and b == 'L1'").set_index("data_set").loc[list(names)]
        np.testing.assert_allclose([line.get_xdata()[0] for line in b.lines[1:]], added.rmse_change_percent)
        assert [line.get_markerfacecolor() != "white" for line in b.lines[1:]] == (added.rmse_p_holm < .05).tolist()
        subgroups = side[side.b == "L2"].set_index("a").loc[["L3s", "L3a"]]
        np.testing.assert_allclose([line.get_xdata()[0] for line in c.lines[-2:]], subgroups.percent)
        labels = {s.get_text() for s in d.get_yticklabels()}
        assert "Random filters (6)" in labels and "Tuned Presto" not in labels
    finally:
        plt.close(fig)


def test_rq2_preserves_signed_contributions_and_uses_matching_crop_cut_scores():
    metrics = pd.read_csv(FROZEN / "14_ladder/metrics.csv")
    parts = pd.read_csv(FROZEN / "22_where/pooled.csv")
    wrong = pd.read_csv(RESULTS / "21_why/wrong_year.csv")
    ceiling = pd.read_csv(FROZEN / "22_where/ceiling.csv")
    names = {s: s for s in metrics.data_set.unique()}
    fig = charts.rq2(metrics, parts, wrong, ceiling, RUNGS, names)
    try:
        a, b, c, d = fig.axes
        bars = np.asarray([[p.get_height() for p in group] for group in a.containers])
        score = parts.query("scope == 'all fields' and score == 'r2'").set_index("arm").loc[RUNGS]
        np.testing.assert_allclose(bars.sum(axis=0), score.value)
        assert bars[1, 0] < 0 and a.containers[1][0].get_y() == 0
        ranks = wrong[wrong.model == "M"].set_index("data_set").loc[list(names)]
        np.testing.assert_allclose(c.collections[-3].get_offsets()[:, 0], ranks.true)
        np.testing.assert_allclose(c.collections[-2].get_offsets()[:, 0], ranks.wrong)
        assert len(b.get_yticklabels()) == len(ranks) == 9
        boxes = ceiling.query("data_set == 'zimbabwe_2024' and arm == 'L3'").set_index("scope").loc[["all", "inside"]]
        np.testing.assert_allclose([p.get_height() for p in d.containers[0]], boxes.reliability)
        np.testing.assert_allclose([p.get_height() for p in d.containers[1]], boxes.r2)
        assert [t.get_text() for t in d.texts] == [f"{100 * share:.0f}%" for share in boxes.share]
    finally:
        plt.close(fig)
