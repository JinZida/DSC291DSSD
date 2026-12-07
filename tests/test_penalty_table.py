"""The appendix reports every spatial-grid survey, including heterogeneous and small gains."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


path = Path(__file__).resolve().parents[1] / "scripts/6_tables/64_make_rq3_table.py"
spec = importlib.util.spec_from_file_location("rq3_tables", path)
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


def test_all_surveys_and_threshold_on_the_same_spatial_grid(tmp_path, monkeypatch):
    monkeypatch.setattr(tables, "OUT", tmp_path)
    grid = np.logspace(-3, 5, 17)
    rows = pd.DataFrame([
        dict(data_set=key, alpha=penalty, value=(i - 3) / 100 + j / 100,
             weight_rule="spatial", metric="rank_inside", arm="C-T")
        for i, key in enumerate(tables.NAMES) for j, penalty in enumerate(grid)
    ])
    pooled = rows.groupby("alpha", as_index=False).value.mean().assign(data_set="pooled",
             weight_rule="spatial", metric="rank_inside", arm="C-T")
    spatial = pd.concat([rows, pooled], ignore_index=True)
    values = spatial[spatial.alpha == grid[0]][["data_set", "metric", "arm", "value"]]
    weights = pd.concat([values.assign(protocol="spatial"),
                         values.assign(protocol="country_weights", value=values.value + .05)])
    decoy = spatial.assign(weight_rule="country", value=1.)
    tables.penalty_table(pd.concat([decoy, spatial]).sample(frac=1, random_state=7), weights)
    tex = (tmp_path / "tab_penalty_by_survey.tex").read_text(encoding="utf-8")
    assert r"Kenya & $-$0.030 & +0.130 & $10^{5}$ & 3/17 & $-$0.030 & +0.020" in tex
    assert r"Mean of nine & +0.010 & +0.170" in tex
    for name in tables.NAMES.values():
        assert tex.count(name + " &") == 1
    with pytest.raises(ValueError, match="all 17"):
        tables.penalty_table(spatial.iloc[1:], weights)
    with pytest.raises(ValueError, match="equal weight"):
        tables.penalty_table(pd.concat([rows, pooled.assign(value=1.)]), weights)
    with pytest.raises(ValueError, match="duplicate"):
        tables.penalty_table(pd.concat([spatial, spatial.iloc[:1]]), weights)
    with pytest.raises(ValueError, match="both tuned"):
        tables.penalty_table(spatial, weights.iloc[1:])
