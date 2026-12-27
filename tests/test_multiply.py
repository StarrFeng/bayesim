import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from bayesim.pmf import Pmf


def make_pmf(k, log_probs):
    pmf = Pmf()
    k = np.asarray(k, dtype=float)

    pmf.params = [SimpleNamespace(name='k')]
    pmf.points = pd.DataFrame({
        'k': k,
        'k_min': k - 1,
        'k_max': k + 1,
        'log_prob': log_probs,
    })
    pmf.is_empty = False

    return pmf


def test_multiply_basic():
    prior = make_pmf([30, 38, 46], np.log([0.5, 0.3, 0.2]))
    lkl = make_pmf([30, 38, 46], np.log([0.6, 0.3, 0.1]))

    prior.multiply(lkl)

    expected = np.array([30, 9, 2]) / 41

    np.testing.assert_allclose(
        prior.points['log_prob'],
        np.log(expected),
        rtol=1e-13,
        atol=1e-14,
    )


def test_multiply_partial_zero():
    prior = make_pmf([30, 38, 46], np.log([0.5, 0.3, 0.2]))
    lkl = make_pmf(
        [30, 38, 46],
        [np.log(0.8), np.log(0.2), -np.inf],
    )

    prior.multiply(lkl)

    expected = np.array([0.4, 0.06, 0]) / 0.46

    np.testing.assert_allclose(
        np.exp(prior.points['log_prob']),
        expected,
    )

    assert np.isneginf(prior.points['log_prob'].iloc[2])


def test_multiply_extreme_likelihood():
    prior = make_pmf([30, 38], np.log([0.6, 0.4]))
    lkl = make_pmf([30, 38], [-1e16, -1e16])

    prior.multiply(lkl)

    np.testing.assert_allclose(
        prior.points['log_prob'],
        np.log([0.6, 0.4]),
        atol=1e-14,
        rtol=1e-13,
    )


def test_multiply_shuffled_hypotheses():
    prior = make_pmf([30, 38, 46], np.log([0.5, 0.3, 0.2]))
    lkl = make_pmf([46, 30, 38], np.log([0.1, 0.6, 0.3]))

    prior.points.index = [7, 12, 25]
    lkl.points.index = [100, 200, 300]

    original_lkl = lkl.points.copy(deep=True)

    prior.multiply(lkl)

    expected = np.array([30, 9, 2]) / 41

    np.testing.assert_allclose(
        np.exp(prior.points['log_prob']),
        expected,
    )

    assert prior.points.index.tolist() == [7, 12, 25]
    assert prior.points['k'].tolist() == [30, 38, 46]

    pd.testing.assert_frame_equal(lkl.points, original_lkl)


def test_multiply_disjoint_support():
    prior = make_pmf([30, 38], [0, -np.inf])
    lkl = make_pmf([30, 38], [-np.inf, 0])

    original = prior.points.copy(deep=True)

    with pytest.raises(ValueError):
        prior.multiply(lkl)

    pd.testing.assert_frame_equal(prior.points, original)


@pytest.mark.parametrize('bad_grid', [
    [30, 40, 46],
    [30, 30, 46],
    [30, 38],
])
def test_multiply_invalid_grid(bad_grid):
    prior = make_pmf([30, 38, 46], np.log([0.5, 0.3, 0.2]))
    lkl = make_pmf(bad_grid, np.zeros(len(bad_grid)))

    original = prior.points.copy(deep=True)

    with pytest.raises(ValueError):
        prior.multiply(lkl)

    pd.testing.assert_frame_equal(prior.points, original)


def test_multiply_mismatched_bounds():
    prior = make_pmf([30, 38], np.log([0.6, 0.4]))
    lkl = make_pmf([30, 38], np.log([0.5, 0.5]))

    lkl.points.loc[0, 'k_max'] = 32

    with pytest.raises(ValueError):
        prior.multiply(lkl)


@pytest.mark.parametrize('invalid', [np.nan, np.inf])
def test_multiply_invalid_log_probs(invalid):
    prior = make_pmf([30, 38], np.log([0.6, 0.4]))
    lkl = make_pmf([30, 38], [0, invalid])

    original = prior.points.copy(deep=True)

    with pytest.raises(ValueError):
        prior.multiply(lkl)

    pd.testing.assert_frame_equal(prior.points, original)