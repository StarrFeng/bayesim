"""
Regression tests for Bayesian updates in Pmf.multiply().

Each row represents one hypothesis about the parameter k. For an
observation D, the posterior mass of hypothesis i is

    w_i = prior_i * P(D | k_i)
    posterior_i = w_i / sum_j(w_j)

Bayesim stores natural logarithms of these weights. The tests use
small examples with known answers so that the expected results are
independent of Bayesim's own normalization and alignment code.
"""

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from bayesim.pmf import Pmf


def make_pmf(k, log_probs):
    """Build a one-parameter PMF with explicit cell centers and log weights.

    Pass log_probs directly so tests can supply exact zeros as -np.inf,
    extreme finite values, and deliberately invalid inputs.
    """
    pmf = Pmf()

    # Convert a list of centers to an array so k - 1 and k + 1
    # compute the lower and upper bounds for every cell at once.
    k = np.asarray(k, dtype=float)

    # Pmf.param_names() reads the name attribute of each parameter.
    # SimpleNamespace supplies that attribute without requiring us to
    # construct a full parameter grid for every test.
    pmf.params = [SimpleNamespace(name='k')]

    # Give each cell a width of 2. These bounds let us test whether
    # multiply() distinguishes cells that share a center but differ
    # in the range of parameter values they represent.
    pmf.points = pd.DataFrame({
        'k': k,
        'k_min': k - 1,
        'k_max': k + 1,
        'log_prob': log_probs,
    })

    # Pmf() starts empty. We populated its rows manually.
    pmf.is_empty = False

    return pmf


def test_multiply_basic():
    """Check each posterior mass against a hand-calculated result."""
    prior = make_pmf([30, 38, 46], np.log([0.5, 0.3, 0.2]))
    lkl = make_pmf([30, 38, 46], np.log([0.6, 0.3, 0.1]))

    # multiply() updates the prior in place. Read the posterior from
    # the same object after the call.
    prior.multiply(lkl)

    # The three unnormalized masses are
    #     0.5 * 0.6 = 0.30
    #     0.3 * 0.3 = 0.09
    #     0.2 * 0.1 = 0.02
    # Their sum is 0.41. Multiplying numerator and denominator by
    # 100 gives the exact fractions 30/41, 9/41, and 2/41.
    expected = np.array([30, 9, 2]) / 41

    # Compare in the representation stored by Bayesim. The tolerances
    # allow small rounding errors from logarithms and normalization.
    np.testing.assert_allclose(
        prior.points['log_prob'],
        np.log(expected),
        rtol=1e-13,
        atol=1e-14,
    )


def test_multiply_partial_zero():
    """A zero likelihood rules out one hypothesis while others update."""
    prior = make_pmf([30, 38, 46], np.log([0.5, 0.3, 0.2]))

    # The observation is impossible for k = 46. Writing -np.inf
    # directly avoids the divide-by-zero warning from np.log(0).
    lkl = make_pmf(
        [30, 38, 46],
        [np.log(0.8), np.log(0.2), -np.inf],
    )

    prior.multiply(lkl)

    # The remaining hypotheses have positive total mass, so the
    # posterior is well defined. Skipping the update would leave
    # k = 46 with its original probability of 0.2.
    expected = np.array([0.4, 0.06, 0]) / 0.46

    np.testing.assert_allclose(
        np.exp(prior.points['log_prob']),
        expected,
    )

    # A very negative finite log weight can also exponentiate to zero
    # in float64. Check the stored value to distinguish an exact zero
    # from numerical underflow.
    assert np.isneginf(prior.points['log_prob'].iloc[2])


def test_multiply_extreme_likelihood():
    """Equal likelihoods must preserve the prior odds, even at -1e16."""
    prior = make_pmf([30, 38], np.log([0.6, 0.4]))

    # In float64, adding -1e16 to either log(0.6) or log(0.4) rounds
    # both sums to -1e16. Normalizing those rounded sums gives a
    # spurious 50/50 posterior. Removing the common offset before
    # addition preserves the original 60/40 split.
    lkl = make_pmf([30, 38], [-1e16, -1e16])

    prior.multiply(lkl)

    np.testing.assert_allclose(
        prior.points['log_prob'],
        np.log([0.6, 0.4]),
        atol=1e-14,
        rtol=1e-13,
    )


def test_multiply_shuffled_hypotheses():
    """Match hypotheses by their parameter values and cell bounds."""
    prior = make_pmf([30, 38, 46], np.log([0.5, 0.3, 0.2]))

    # Reorder the likelihood from the basic test. The likelihood for
    # k = 30 is still 0.6, but it now appears in the second row.
    lkl = make_pmf([46, 30, 38], np.log([0.1, 0.6, 0.3]))

    # Use disjoint index labels as well. This catches accidental
    # pandas index alignment, while the shuffle catches accidental
    # pairing by row position.
    prior.points.index = [7, 12, 25]
    lkl.points.index = [100, 200, 300]

    # A deep copy keeps an independent record of the likelihood
    # even if multiply() modifies its DataFrame in place.
    original_lkl = lkl.points.copy(deep=True)

    prior.multiply(lkl)

    # Matching by position would produce masses [0.05, 0.18, 0.06].
    # Those masses can also be normalized to sum to one, so we must
    # check the probability assigned to each hypothesis.
    expected = np.array([30, 9, 2]) / 41

    np.testing.assert_allclose(
        np.exp(prior.points['log_prob']),
        expected,
    )

    # The posterior must retain the prior's row labels and order.
    assert prior.points.index.tolist() == [7, 12, 25]
    assert prior.points['k'].tolist() == [30, 38, 46]

    # The likelihood is an input that the caller may reuse.
    pd.testing.assert_frame_equal(lkl.points, original_lkl)


def test_multiply_disjoint_support():
    """Reject an undefined posterior and leave the prior unchanged."""

    # In log space, 0 represents a weight of 1 and -np.inf a weight
    # of 0. The prior allows only k = 30, and the likelihood allows
    # only k = 38. Their elementwise product is [0, 0].
    prior = make_pmf([30, 38], [0, -np.inf])
    lkl = make_pmf([30, 38], [-np.inf, 0])

    original = prior.points.copy(deep=True)

    # Normalization would divide both masses by zero. pytest.raises
    # fails if the call succeeds or raises an unexpected exception.
    with pytest.raises(ValueError):
        prior.multiply(lkl)

    # Raising the error is only half the requirement. A failed update
    # must also preserve the last valid distribution.
    pd.testing.assert_frame_equal(prior.points, original)


# pytest runs this test once per grid, reporting each case separately.
@pytest.mark.parametrize('bad_grid', [
    [30, 40, 46],  # Same size, but 40 replaces 38.
    [30, 30, 46],  # Duplicate 30 leaves the match ambiguous.
    [30, 38],  # Missing the last hypothesis.
])
def test_multiply_invalid_grid(bad_grid):
    """Require exactly one likelihood row for every prior hypothesis."""
    prior = make_pmf([30, 38, 46], np.log([0.5, 0.3, 0.2]))

    # Each log weight of 0 means a likelihood of 1. These valid,
    # constant weights isolate the grid mismatch as the failure case.
    lkl = make_pmf(bad_grid, np.zeros(len(bad_grid)))

    original = prior.points.copy(deep=True)

    with pytest.raises(ValueError):
        prior.multiply(lkl)

    pd.testing.assert_frame_equal(prior.points, original)


def test_multiply_mismatched_bounds():
    """Equal cell centers alone do not identify an adaptive grid cell."""
    prior = make_pmf([30, 38], np.log([0.6, 0.4]))
    lkl = make_pmf([30, 38], np.log([0.5, 0.5]))

    # The first prior cell spans [29, 31]. Changing only the upper
    # bound makes the likelihood cell span [29, 32]. Both rows still
    # carry the same k value, so matching on k alone misses the error.
    lkl.points.loc[0, 'k_max'] = 32

    with pytest.raises(ValueError):
        prior.multiply(lkl)


@pytest.mark.parametrize('invalid', [np.nan, np.inf])
def test_multiply_invalid_log_probs(invalid):
    """Reject invalid log weights before they can corrupt the prior."""

    # NaN has no defined weight. Positive infinity represents an
    # infinite weight. Negative infinity is valid and is covered
    # separately by test_multiply_partial_zero().
    prior = make_pmf([30, 38], np.log([0.6, 0.4]))
    lkl = make_pmf([30, 38], [0, invalid])

    original = prior.points.copy(deep=True)

    with pytest.raises(ValueError):
        prior.multiply(lkl)

    # Check the entire DataFrame, including the grid and row labels.
    pd.testing.assert_frame_equal(prior.points, original)
