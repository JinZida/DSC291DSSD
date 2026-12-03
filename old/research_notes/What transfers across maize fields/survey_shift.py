"""Open-fold Galileo survey-offset diagnostic. Run from the repository root.

python "research_notes/What transfers across maize fields/survey_shift.py" --self-test
python "research_notes/What transfers across maize fields/survey_shift.py"

Each source dataset can move independently by up to epsilon t/ha. Features,
rows and the original raw Ridge penalty are held fixed. Pair-specific worst
cases may require different offsets. Only the open database is used.
"""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from crop import data, models, splits


def fit_offset_responses(x, y, groups, target, penalty):
    """Return raw predictions and the response to a unit shift of each survey."""
    train, test = models.prepare(x, target)
    indicators = pd.get_dummies(groups, dtype=float).to_numpy()
    rhs = np.column_stack([y, indicators])
    means = rhs.mean(axis=0)
    gram = train.T @ train + penalty * np.eye(train.shape[1])
    slopes = np.linalg.solve(gram, train.T @ (rhs - means))
    fitted = test @ slopes + means
    return fitted[:, 0], fitted[:, 1:]


def pair_counts(y, raw, centred, responses):
    """One village-season. Compare strict pairs and give every eligible pair equal weight."""
    left, right = np.triu_indices(len(y), k=1)
    true_gap = y[left] - y[right]
    raw_gap = raw[left] - raw[right]
    centred_gap = centred[left] - centred[right]
    keep = (true_gap != 0) & (raw_gap != 0) & (centred_gap != 0)
    if not keep.any():
        return None
    left, right = left[keep], right[keep]
    true_gap, raw_gap, centred_gap = true_gap[keep], raw_gap[keep], centred_gap[keep]
    correct_raw = np.sign(raw_gap) == np.sign(true_gap)
    correct_c = np.sign(centred_gap) == np.sign(true_gap)
    disagree = correct_raw != correct_c
    leverage = np.abs(responses[left] - responses[right]).sum(axis=1)
    radius = np.divide(np.abs(raw_gap), leverage, out=np.full(len(leverage), np.inf), where=leverage > 0)
    changed = correct_c.astype(float) - correct_raw
    susceptible = radius < 0.5
    row = dict(n=len(radius), raw=correct_raw.mean(), centred=correct_c.mean(),
               disagree=disagree.mean(), c_wins=(disagree & correct_c).mean(),
               gain_susceptible=(changed * susceptible).mean(),
               gain_other=(changed * ~susceptible).mean())
    for budget in (0.1, 0.25, 0.5, 1.0):
        row[f"under_{budget}"] = (radius < budget).mean()
    return row, np.abs(raw_gap), changed


def gain_on_smallest_gaps(pair_details, coverage):
    """Mean gain on the closest raw predictions at the same weighted coverage.

    Each cell has unit weight, divided evenly among its strict pairs. Average
    tied gaps together and use a fractional last block to match exactly.
    """
    margins = np.concatenate([m for m, _ in pair_details])
    gains = np.concatenate([g for _, g in pair_details])
    weights = np.concatenate([np.full(len(m), 1 / len(m)) for m, _ in pair_details])
    _, codes = np.unique(margins, return_inverse=True)
    mass = np.bincount(codes, weights=weights)
    net_gain = np.bincount(codes, weights=weights * gains)
    remaining = coverage * mass.sum() - (mass.cumsum() - mass)
    fraction = np.clip(remaining / mass, 0., 1.)
    return np.dot(fraction, net_gain) / mass.sum()


def paired_interval(cells):
    """Bootstrap whole villages within fixed datasets, preserving cell weights."""
    rng = np.random.default_rng(42173)
    replicates = []
    for _, dataset in cells.groupby("dataset"):
        change = dataset.assign(gain=dataset.centred - dataset.raw).groupby("village").gain
        cluster_totals = change.agg(["sum", "count"]).to_numpy()
        count = len(cluster_totals)
        draws = rng.multinomial(count, np.full(count, 1 / count), size=2000)
        total = draws @ cluster_totals
        replicates.append(total[:, 0] / total[:, 1])
    return np.quantile(np.mean(replicates, axis=0), [0.025, 0.975])


def self_test():
    # The eight corners cover independent offsets in three training surveys.
    x = np.array([[0, 0], [1, 0], [2, 1], [3, 0], [4, 1], [5, 1.]], dtype=float)
    y = np.array([3, 5, 1, 2, 5, 4.])
    groups = np.repeat(np.arange(3), 2)
    target = np.array([[1., 1.], [3., 0.]])
    p, response = fit_offset_responses(x, y, groups, target, 2.)
    np.testing.assert_allclose(response.sum(axis=1), 1.)
    observed = []
    for corner in product((-0.5, 0.5), repeat=3):
        offsets = np.asarray(corner)
        shifted = models.ridge_predict(x, y + offsets[groups], target, [2.])[0]
        np.testing.assert_allclose(shifted, p + response @ offsets, atol=1e-12)
        observed.append(shifted[1] - shifted[0])
    half_width = 0.5 * np.abs(response[1] - response[0]).sum()
    np.testing.assert_allclose([min(observed), max(observed)], np.diff(p) + [-half_width, half_width])
    # Only two pairs have distinct outcomes, one of which the centred head reverses correctly.
    outcome = np.array([1., 1., 2.])
    stats, _, _ = pair_counts(outcome, np.array([0., 3., 1.]), outcome, np.zeros((3, 2)))
    assert stats["n"] == 2 and stats["raw"] == 0.5 and stats["centred"] == 1.
    assert stats["disagree"] == stats["c_wins"] == 0.5 and stats["under_1.0"] == 0.
    assert pair_counts(outcome, np.ones(3), outcome, np.zeros((3, 2))) is None
    blocks = [(np.array([1., 1.]), np.array([1., -1.])), (np.array([2.]), np.array([1.]))]
    np.testing.assert_allclose(gain_on_smallest_gaps(blocks, 0.25), 0.)
    np.testing.assert_allclose(gain_on_smallest_gaps(blocks, 0.75), 0.25)
    fixed = pd.DataFrame(dict(dataset=["a", "a", "b"], village=["v", "v", "w"],
                              centred=[0.7, 0.5, 0.8], raw=[0.3, 0.3, 0.6]))
    np.testing.assert_allclose(paired_interval(fixed), [0.25, 0.25])
    print("Ridge corner refits, global shifts, strict pairs, ties, margin matching and bootstrap passed.")


def main():
    if Path(data.DATA_FILE).resolve() != (ROOT / "data/team_data_open_v1.duckdb").resolve():
        raise ValueError("This audit uses data/team_data_open_v1.duckdb.")
    fields = data.load_fields()
    assert fields.fold.isin([1, 2, 3, 4]).all()
    vectors = data.load_vectors("GL", fields.field_season_id)
    predictions = pd.read_parquet(ROOT / "results/06_targets/predictions.parquet", filters=[
        ("run", "=", "new"), ("setting", "=", "country"), ("arm", "in", ["GL", "GLc"])])
    wide = predictions.pivot(index="field_season_id", columns="arm", values="p")
    assert len(wide) == 24620 and wide.notna().all().all()
    penalties = pd.read_csv(ROOT / "results/17_artefacts/penalty_chosen.csv")
    original = penalties.query("setting == 'country' and arm == 'GL' and variant == '06'").set_index("fold")
    all_cells, errors, gaps_by_dataset = [], [], {}
    for country, fit in original.iterrows():
        train, test = splits.country_split(fields, country)
        target = fields.iloc[test].reset_index(drop=True)
        p, response = fit_offset_responses(vectors[train], fields.yield_t_ha.to_numpy()[train],
                                           fields.data_set.to_numpy()[train], vectors[test], fit.penalty)
        saved = wide.loc[target.field_season_id]
        errors.append(np.max(np.abs(p - saved.GL.to_numpy())))
        np.testing.assert_allclose(p, saved.GL, atol=1e-9, rtol=0)
        np.testing.assert_allclose(response.sum(axis=1), 1., atol=1e-9)
        for (dataset, cell), idx in target.groupby(["data_set", "cell"]).indices.items():
            if len(idx) < 3:
                continue
            comparison = pair_counts(target.yield_t_ha.to_numpy()[idx], saved.GL.to_numpy()[idx],
                                     saved.GLc.to_numpy()[idx], response[idx])
            if comparison is not None:
                stats, gap, gain = comparison
                all_cells.append(dict(dataset=dataset, village=target.village.iloc[idx[0]],
                                      cell=cell, country=country, **stats))
                gaps_by_dataset.setdefault(dataset, []).append((gap, gain))
    cells = pd.DataFrame(all_cells)
    result = cells.groupby("dataset").mean(numeric_only=True).drop(columns="n")
    result["gain_smallest_gaps"] = [gain_on_smallest_gaps(gaps_by_dataset[name], row["under_0.5"])
                                    for name, row in result.iterrows()]
    summary = result.mean()
    print(f"{len(errors)} held-out fits; max raw prediction error {max(errors):.2g}; "
          f"{len(cells)} eligible cells; {cells.n.sum():,} distinct-order field pairs")
    print(result.round(4).to_string())
    print("Equal-dataset means:\n" + summary.round(5).to_string())
    print("Centred correct given disagreement:", summary.c_wins / summary.disagree)
    print("Conditional gains for radius below/above 0.5:",
          summary.gain_susceptible / summary["under_0.5"], summary.gain_other / (1 - summary["under_0.5"]))
    print("Gain on smallest raw margins at matched coverage:", summary.gain_smallest_gaps / summary["under_0.5"])
    print("Paired 95% interval for total gain (villages within fixed datasets):", paired_interval(cells))
    np.testing.assert_allclose(result.centred - result.raw, result.c_wins * 2 - result.disagree, atol=1e-13)
    np.testing.assert_allclose(result.centred - result.raw, result.gain_susceptible + result.gain_other, atol=1e-13)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.self_test:
            self_test()
        else:
            main()
