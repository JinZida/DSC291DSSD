"""Exploratory comparison of ordinal versus measured yield-deviation training.

Piece 36 (36_objective_everywhere.py) loads this file for the rank target: local_ranks, ordinal_fit, pair_accuracy.
Copied from old/research_notes/What transfers across maize fields/ordinal_target.py; only the import lines changed.

Run from the repository root. Use --self-test for rank and leakage checks.
Only open folds are read. The target definition is fixed; Ridge regularisation
is selected by inner source folds using their ordinal labels.
"""
import argparse
from importlib import import_module
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))      # the scripts of this folder (pieces 31 and 35)
from cropyield import data, models, scores, splits

centre_inputs = import_module("31_targets").centre_in_cells
ranks_in_draws = import_module("35_size_matched").ranks_in_draws


def local_ranks(cells, y, rows):
    """Midrank/(n+1) minus one half, rebuilt using only the supplied partition."""
    labels = pd.Series(y[rows])
    groups = labels.groupby(cells[rows])
    counts = groups.transform("size").to_numpy()
    eligible = counts >= scores.MIN_CELL
    ordinal = groups.rank(method="average").to_numpy() / (counts + 1) - 0.5
    return rows[eligible], ordinal[eligible]


def ordinal_fit(fields, x, y, train, test):
    cells = fields.cell.to_numpy()
    rows, ordinal = local_ranks(cells, y, train)
    errors = np.zeros_like(models.ALPHAS)
    for inner_train, inner_val in splits.inner_folds(fields, rows):
        src, labels = local_ranks(cells, y, inner_train)
        val, truth = local_ranks(cells, y, inner_val)
        if not len(src) or not len(val):
            raise ValueError("Inner source split contains no eligible ranking cells.")
        pred = models.ridge_predict(x[src], labels, x[val], models.ALPHAS)
        errors += np.mean((pred - truth) ** 2, axis=1)
    penalty = models.ALPHAS[np.argmin(errors)]
    return models.ridge_predict(x[rows], ordinal, x[test], [penalty])[0], penalty


def pair_accuracy(y, cells, predictions):
    """Equal-cell concordance on the same strictly ordered pairs for all heads."""
    rates = []
    for rows in pd.Series(cells).groupby(cells).indices.values():
        if len(rows) < scores.MIN_CELL:
            continue
        left, right = np.triu_indices(len(rows), k=1)
        a, b = rows[left], rows[right]
        truth = np.sign(y[a] - y[b])
        picks = np.sign(predictions[a] - predictions[b])
        keep = (truth != 0) & (picks != 0).all(axis=1)
        if keep.any():
            rates.append((picks[keep] == truth[keep, None]).mean(axis=0))
    return np.mean(rates, axis=0)


def self_test():
    cell = np.array(["a"] * 4 + ["b"] * 3 + ["c"] * 2)
    y = np.array([2., 2., 20., -1., 2., 1., 3., 4., 5.])
    rows = np.array([0, 1, 2, 4, 5, 6, 7, 8])
    keep, target = local_ranks(cell, y, rows)
    np.testing.assert_array_equal(keep, [0, 1, 2, 4, 5, 6])
    np.testing.assert_allclose(target, [-.125, -.125, .25, 0, -.25, .25])
    transformed = np.where(cell == "a", np.exp(y / 10), 8 * y - 17)
    transformed[3] = 1000.
    np.testing.assert_allclose(local_ranks(cell, transformed, rows)[1], target)
    ordered = np.array([1., 1., 2.])
    preds = np.column_stack((ordered, -ordered, np.array([0., 3., 1.])))
    np.testing.assert_allclose(pair_accuracy(ordered, np.repeat("a", 3), preds), [1., 0., .5])
    print("Ties, small groups, excluded outcomes, group-specific monotone transforms and concordance passed.")


def save_figure(results, path):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    labels = ["Kenya", "Malawi 2020", "Malawi 2022", "Malawi 2023", "Zimbabwe 2024",
              "Zimbabwe Lacuna", "Tanzania", "Zambia", "Rwanda", "Dataset mean"]
    plot = results.loc[data.SCORED, ["raw", "centred", "ordinal"]].copy()
    plot.loc["Mean"] = plot.mean()
    fig, ax = plt.subplots(figsize=(8.2, 5.8))
    fig.subplots_adjust(top=.79, left=.23, right=.96, bottom=.15)
    for i, values in enumerate(plot.to_numpy()):
        ax.plot([values.min(), values.max()], [i, i], color="#a2aeb5", lw=1.6, zorder=1)
    styles = [("raw", "o", "#5a6772", "Absolute yield", .0),
              ("centred", "s", "#137267", "Yield deviation", -.10),
              ("ordinal", "D", "#af511b", "Local rank only", .10)]
    handles = []
    for name, marker, color, label, offset in styles:
        ax.scatter(plot[name], np.arange(len(plot)) + offset, color=color, s=34, marker=marker, zorder=3)
        handles.append(Line2D([], [], color=color, marker=marker, ls="", label=label))
    fig.suptitle("What if the model learns only the local order of fields?", x=.04, y=.98,
                 ha="left", fontsize=15, weight="bold")
    fig.text(.04, .905, "Galileo  ·  held-out countries  ·  exploratory development folds", fontsize=10)
    ax.legend(handles=handles, bbox_to_anchor=(0, 1.01), loc="lower left", borderaxespad=0,
              ncol=3, frameon=False, fontsize=9, columnspacing=1.2, handletextpad=.3)
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.get_yticklabels()[-1].set_weight("bold")
    ax.invert_yaxis()
    ax.set_xlim(0, .41)
    ax.set_xlabel("Pooled within-village-season rank correlation", labelpad=7)
    ax.axhline(8.5, lw=.8, color="#a2aeb5")
    ax.grid(axis="x", lw=.5, color="#d3d9db")
    ax.set_axisbelow(True)
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    fig.text(.04, .035, "Each point uses the same target fields. Dataset scores receive equal weight in the mean.", fontsize=9)
    fig.savefig(path, dpi=180, facecolor="white")
    plt.close(fig)


def main(figure):
    if Path(data.DATA_FILE).resolve() != (ROOT / "data/team_data_open_v1.duckdb").resolve():
        raise ValueError("This pilot uses data/team_data_open_v1.duckdb.")
    fields = data.load_fields()
    assert fields.fold.isin([1, 2, 3, 4]).all()
    y = fields.yield_t_ha.to_numpy()
    cells = fields.cell.to_numpy()
    x = centre_inputs(data.load_vectors("GL", fields.field_season_id), cells)
    saved = pd.read_parquet(ROOT / "results/31_targets/predictions.parquet", filters=[
        ("run", "=", "new"), ("setting", "=", "country"), ("arm", "in", ["GL", "GLc"])])
    wide = saved.pivot(index="field_season_id", columns="arm", values="p")
    rows_out, draws = [], []
    dataset_order = sorted(data.SCORED)
    for country in sorted(saved.fold.unique()):
        train, test = splits.country_split(fields, country)
        ordinal, penalty = ordinal_fit(fields, x, y, train, test)
        baseline = wide.loc[fields.field_season_id.iloc[test]]
        for name, local in fields.iloc[test].reset_index(drop=True).groupby("data_set").indices.items():
            rows = test[local]
            row = dict(country=country, dataset=name, penalty=penalty)
            heads = dict(raw=baseline.GL.to_numpy(), centred=baseline.GLc.to_numpy(), ordinal=ordinal)
            for arm, p in heads.items():
                row[arm] = scores.rank_inside(y[rows], p[local], cells[rows])
            accuracies = pair_accuracy(y[rows], cells[rows], np.column_stack([p[local] for p in heads.values()]))
            row.update({f"pairs_{arm}": a for arm, a in zip(heads, accuracies)})
            draw = ranks_in_draws(y[rows], {a: p[local] for a, p in heads.items()}, cells[rows],
                                  fields.village.to_numpy()[rows], [scores.SEED, dataset_order.index(name)])
            for arm in heads:
                np.testing.assert_allclose(draw[arm][0], row[arm], atol=1e-12)
            draws.append(draw)
            rows_out.append(row)
    results = pd.DataFrame(rows_out).set_index("dataset")
    original = pd.read_csv(ROOT / "results/31_targets/ranks.csv").query("setting == 'country'")
    for name, arm in [("raw", "GL"), ("centred", "GLc")]:
        expected = original.query("arm == @arm").set_index("data_set").loc[results.index, "rank_inside"]
        np.testing.assert_allclose(results[name], expected, atol=1e-12, rtol=0)
    print(results.round(5).to_string())
    print("Equal-dataset means:\n" + results[["raw", "centred", "ordinal"]].mean().round(5).to_string())
    print("Equal-cell then equal-dataset pair accuracy:\n" + results.filter(like="pairs_").mean().round(5).to_string())
    for comparator in ["raw", "centred"]:
        paired_draws = np.mean([d["ordinal"] - d[comparator] for d in draws], axis=0)
        print(f"Ordinal minus {comparator}: {paired_draws[0]:.5f}, fixed-survey 95% interval {scores.interval(paired_draws)}")
    if figure:
        save_figure(results, figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--figure", type=Path, help="Optional output image path.")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.self_test:
            self_test()
        else:
            main(args.figure)
