"""The village bootstrap should match ranking every copy of every sampled field."""
import numpy as np
import pytest

from cropyield import scores


def repeated(a, b, counts):
    return np.array([scores.spearman(np.repeat(a, row), np.repeat(b, row)) for row in counts.astype(int)])


@pytest.mark.parametrize("a,b", [
    ([4, 2, 2, 1, 1], [0, 1, 1, 1, 2]),
    ([0, 2, 4, 1, 3], [3, 1, 0, 4, 2]),
    ([1, 1, 1, 1, 1], [1, 3, 2, 4, 2]),
    ([1, 3, 2, 4, 2], [0, 0, 0, 0, 0]),
    ([np.nan, 2, 2, 3, 4], [1, 3, 2, 4, 1]),
    ([3, 2, 2, 1, 4], [0, np.nan, 2, 0, 1]),
])
def test_resampled_spearman_matches_expanded_draws(a, b):
    counts = np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 0], [0, 0, 0, 3, 0],
                       [0, 1, 4, 0, 0], [4, 0, 2, 0, 1], [0, 1, 3, 0, 2]], dtype=float)
    np.testing.assert_allclose(scores.spearman_in_draws(a, b, counts), repeated(a, b, counts), atol=1e-15)


def test_within_cell_rank_uses_original_eligibility_and_means():
    rng = np.random.default_rng(94)
    cells = np.repeat(np.arange(5), [3, 5, 3, 2, 1])
    village = cells // 2                       # one village can contribute multiple seasons
    y, p = rng.integers(4, size=(2, len(cells)))
    counts = scores.village_draws(village, draws=40)
    keep = cells < 3
    expected = repeated(scores.centred(y[keep], cells[keep]), scores.centred(p[keep], cells[keep]), counts[:, keep])
    np.testing.assert_allclose(scores.rank_inside_in_draws(y, p, cells, counts), expected, atol=1e-15)
    empty = scores.rank_inside_in_draws(y[~keep], p[~keep], cells[~keep], counts[:, ~keep])
    assert np.isnan(empty).all()
