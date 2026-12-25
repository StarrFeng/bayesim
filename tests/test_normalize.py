"""
Contract tests for log probability masses in Pmf.normalize().
"""

import math
import unittest

# Decimal supports arbitrary-precision decimal arithmetic.
# localcontext allows us to temporarily change the precision.
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd

from bayesim.pmf import Pmf


def make_pmf(values):
    """
    Construct a minimal Pmf object from given log-probabilities.

    Each row represents one hypothesis (parameter combination).
    """

    pmf = Pmf()

    # Manually construct the points DataFrame so that we can
    # precisely control the inputs to normalize().
    #
    # x: arbitrary parameter values identifying each hypothesis.
    # log_prob: unnormalized log probability masses.
    #
    # Use a deliberately nonstandard, reversed DataFrame index
    # to detect accidental index resetting or row misalignment.
    pmf.points = pd.DataFrame(
        {"x": np.arange(len(values)), "log_prob": np.asarray(values)},
        index=np.arange(len(values))[::-1] + 10,
    )

    return pmf


# Inheriting from unittest.TestCase gives us access to assertion
# methods such as assertAlmostEqual() and assertRaises().
#
# Methods beginning with "test_" are automatically discovered
# and executed by unittest and pytest.
class TestLogNormalize(unittest.TestCase):

    def check_result(self, values, expected):
        """
        Shared helper for testing valid input distributions.

        values:   unnormalized log-probabilities
        expected: mathematically expected normalized log-probabilities
        """

        # Construct a PMF using the supplied inputs.
        pmf = make_pmf(values)

        # Save the original parameter column.
        # We use copy() so subsequent modifications to the PMF
        # do not also modify our saved reference.
        original_x = pmf.points["x"].copy()

        # Execute the function being tested.
        pmf.normalize()

        # CHECK 1: Normalization should preserve parameter values,
        # their order, their index, and their data type.
        pd.testing.assert_series_equal(pmf.points["x"], original_x)

        # Extract the normalized log-probabilities as a NumPy array.
        got = pmf.points["log_prob"].to_numpy()

        # CHECK 2: Compare every computed log-probability against
        # its independently determined expected value.
        #
        # rtol: relative tolerance
        # atol: absolute tolerance
        # equal_nan=False: NaN should never count as a correct result.
        np.testing.assert_allclose(
            got, expected,
            rtol=2e-15,
            atol=1e-12,
            equal_nan=False
        )

        # CHECK 3: Convert log-probabilities back to probability
        # space and verify that their sum is approximately 1.
        #
        # map(math.exp, got) applies exp() to every element.
        # math.fsum() performs accurate floating-point summation.
        # delta specifies the maximum allowed absolute error.
        self.assertAlmostEqual(
            math.fsum(map(math.exp, got)),
            1.0,
            delta=1e-12
        )

        return got

    def test_weights(self):
        """
        Test ordinary normalization with known weights.

        Original weights:   [1, 2, 3, 4]
        Total weight:       10
        Expected masses:    [0.1, 0.2, 0.3, 0.4]
        """

        self.check_result(
            np.log([1, 2, 3, 4]),
            np.log([.1, .2, .3, .4])
        )

    def test_zero_mass_among_valid_cells(self):
        """
        Test that a zero-probability hypothesis remains impossible
        after normalization.

        Original weights:   [1, 0, 3]
        Total weight:       4
        Expected masses:    [0.25, 0, 0.75]

        Recall that log(0) = -infinity.
        """

        self.check_result(
            [0, -np.inf, math.log(3)],
            [math.log(.25), -np.inf, math.log(.75)]
        )

    def test_log_tail_survives(self):
        """
        Test that extremely small but nonzero probability masses
        retain their finite log-probabilities.

        exp(-1000) underflows to zero in float64 arithmetic.

        However, its logarithm can still be represented as -1000.
        Normalization should preserve this information.

        The exact normalization correction is log(1 + exp(-1000)),
        which is too small to represent in float64.
        """

        self.check_result(
            [0., -1000.],
            [0., -1000.]
        )

    def test_only_one_possible_cell(self):
        """
        Test a distribution with exactly one possible hypothesis.

        Original weights: [0, exp(-10000)]

        Regardless of how small the second weight is,
        it must receive all the probability mass.

        Expected probabilities: [0, 1]
        Expected log-probs:     [-infinity, 0]
        """

        self.check_result(
            [-np.inf, -1e4],
            [-np.inf, 0.]
        )

    def test_extreme_common_offset(self):
        """
        Regression test for the numerical precision issue
        identified during our normalization audit.

        Both hypotheses have identical weights, so each must
        receive probability 0.5.

        The original implementation loses the log(2) correction
        when computing -1e16 + log(2) in float64.

        Shifting by the maximum before normalization fixes this.
        """

        self.check_result(
            [-1e16, -1e16],
            [-math.log(2)] * 2
        )

    def test_float32_input(self):
        """
        Test normalization when the input uses float32.

        float32 has less precision than float64, so the same
        rounding problem occurs at a smaller magnitude.

        The expected answer is still [0.5, 0.5] in probability space.
        The tight tolerance also checks the accuracy of the result.
        """

        self.check_result(
            np.array([-1e8, -1e8], dtype=np.float32),
            [-math.log(2)] * 2
        )

    def test_against_high_precision_reference(self):
        """
        Compare Bayesim's normalization against an independent
        reference calculation using high-precision arithmetic.

        This allows us to test distributions whose expected
        answers would be inconvenient to calculate by hand.
        """

        # Create a random number generator with a fixed seed.
        # Using the same seed makes the test reproducible.
        rng = np.random.default_rng(17)

        # Temporarily create a separate Decimal arithmetic context.
        # The original precision is restored when this block ends.
        with localcontext() as ctx:

            # Use 80 significant decimal digits of precision.
            # float64 typically provides about 15-17 significant digits.
            ctx.prec = 80

            # Test 16 different randomly generated distributions.
            for i in range(16):

                # Generate 8 random log-weights between -1100 and 1100.
                #
                # This range includes values that would cause
                # underflow or overflow during ordinary float64
                # exponentiation.
                values = rng.uniform(-1100, 1100, size=8)

                # Convert each float to its exact Decimal representation
                # and exponentiate using high-precision arithmetic.
                #
                # Mathematically: w_i = exp(q_i)
                weights = [
                    Decimal.from_float(float(v)).exp()
                    for v in values
                ]

                # Calculate the normalization constant directly
                # in ordinary probability space.
                #
                # Z = sum(w_i)
                total = sum(weights)

                # Treat each random distribution as a separate subtest.
                # If one fails, unittest identifies its iteration
                # and continues testing the remaining distributions.
                with self.subTest(i=i):

                    # Calculate the expected normalized log-probabilities:
                    #
                    # log(p_i) = log(w_i / Z)
                    #
                    # Perform division and logarithm in Decimal arithmetic,
                    # then convert the final result back to float for comparison.
                    self.check_result(
                        values,
                        [float((w / total).ln()) for w in weights]
                    )

    def test_idempotence(self):
        """
        Test that normalizing an already normalized distribution
        does not meaningfully change it.

        Mathematically: N(N(q)) = N(q)
        """

        pmf = make_pmf([-1000., -1002., -np.inf])

        # Normalize for the first time.
        pmf.normalize()

        # Save an independent copy of the first result.
        # copy=True prevents the saved values from changing
        # if the underlying DataFrame is modified later.
        once = pmf.points["log_prob"].to_numpy(copy=True)

        # Normalize the same distribution again.
        pmf.normalize()

        # The second result should equal the first result
        # within a small absolute floating-point tolerance.
        np.testing.assert_allclose(
            pmf.points["log_prob"],
            once,
            rtol=0,
            atol=1e-12,
            equal_nan=False
        )

    def expect_invalid(self, values):
        """
        Shared helper for testing invalid distributions.

        We require two behaviors:
        1. normalize() must raise ValueError.
        2. The original DataFrame must remain unchanged.
        """

        pmf = make_pmf(values)

        # Save the entire DataFrame before attempting normalization.
        before = pmf.points.copy(deep=True)

        # The test passes this check only if normalize()
        # raises ValueError (or a subclass of ValueError).
        #
        # If no exception is raised, the test fails.
        # If an unexpected exception is raised, the test errors.
        with self.assertRaises(ValueError):
            pmf.normalize()

        # Verify that the failed normalization did not corrupt
        # or partially modify the original PMF.
        pd.testing.assert_frame_equal(pmf.points, before)

    def test_zero_total_mass(self):
        """
        Every hypothesis has zero probability.

        The normalization constant is zero, making normalization
        mathematically undefined because it requires division by zero.
        """

        self.expect_invalid([-np.inf, -np.inf])

    def test_nan(self):
        """
        NaN indicates an undefined or invalid numerical value.

        It must be detected before it propagates through inference.
        """

        self.expect_invalid([0., np.nan])

    def test_positive_infinity(self):
        """
        Positive infinity represents an infinite unnormalized weight.

        Under our proposed input policy, this is invalid and should
        raise an exception.
        """

        self.expect_invalid([0., np.inf])

    def test_empty(self):
        """
        An empty PMF contains no hypotheses and therefore cannot
        represent a normalized probability distribution.
        """

        self.expect_invalid([])


# If this file is executed directly as a Python script,
# discover and run all unittest test methods.
#
# This block is skipped when pytest imports the file.
if __name__ == "__main__":
    unittest.main()