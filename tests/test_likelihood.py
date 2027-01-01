"""Regression tests for Pmf.likelihood on the Bayesim log_space branch.

Run from the repository root with python -m pytest tests/test_likelihood_commented.py -q.
These tests use synthetic data and cover Pmf.likelihood and its interaction
with Pmf.multiply. They do not exercise Model.run or require FDTR data.
"""
import unittest

import numpy as np
import pandas as pd

from bayesim.params import Param_list
from bayesim.pmf import Pmf


class TestLikelihood(unittest.TestCase):
    def setUp(self):
        # Each test gets a fresh grid. Expected arrays always follow k = 30, 38, 46.
        params = Param_list()
        params.add_fit_param(name="k", vals=[30., 38., 46.], spacing="linear")
        self.pmf = Pmf(params=params.fit_params)
        # A uniform prior would hide a bug that squares the prior on every skip.
        self.prior = np.array([.6, .3, .1])
        self.pmf.points["log_prob"] = np.log(self.prior)
        # With the default measurement, the predictions are 0, 2 and 40
        # standard deviations away. The last one probes float64 underflow.
        self.model = pd.DataFrame({
            "k": [30., 38., 46.],
            "phase": [0., 2., 40.],
            "uncertainty": [.25, .25, .25],
        })

    def likelihood(self, frame=None, y=0., error=.75):
        # Return the likelihood and three diagnostics, in order:
        # model errors above the measurement error, NaN predictions, skip flag.
        return self.pmf.likelihood(
            meas={"phase": y, "uncertainty": error},
            model_at_ec=self.model if frame is None else frame,
            output_col="phase",
        )

    def check_logs(self, pmf, expected):
        # Compare logs directly. In float64, exp(-800) and exp(-inf) both
        # give zero, even though only the finite log weight can recover.
        # Use the same absolute tolerance near zero and deep in the tail.
        np.testing.assert_allclose(
            pmf.points["log_prob"].to_numpy(), expected,
            atol=1e-12, rtol=0, equal_nan=False,
        )

    def check_skip(self, frame, missing):
        before = self.pmf.points.copy(deep=True)
        # Repeated skips must leave the original prior unchanged. Returning
        # the current prior as the likelihood would square it at each update.
        for _ in range(3):
            lkl, delta_count, nan_count, skip_count = self.likelihood(frame)
            self.assertEqual((delta_count, nan_count, skip_count), (0, missing, 1))
            # Each hypothesis gets a factor of 1/3. That common factor cancels
            # when multiply() normalizes the posterior.
            self.check_logs(lkl, np.full(3, -np.log(3.)))
            self.pmf.multiply(lkl)
            self.check_logs(self.pmf, before["log_prob"].to_numpy())

    def test_missing_row_is_neutral(self):
        # A row-count mismatch triggers a skip before any NaNs are counted.
        self.check_skip(self.model.iloc[:2], 0)

    def test_extra_row_is_neutral(self):
        # An extra prediction also prevents a one-to-one match with the grid.
        extra = self.model.iloc[[0]].assign(k=54.)
        self.check_skip(pd.concat([self.model, extra]), 0)

    def test_missing_prediction_skips_whole_observation(self):
        # Skip the measurement for all k values. Giving only the missing
        # prediction a fixed weight would distort the likelihood ratios.
        self.check_skip(self.model.assign(phase=[0., 2., np.nan]), 1)

    def test_multiple_missing_predictions_counted(self):
        # Two missing predictions still correspond to one skipped observation.
        self.check_skip(self.model.assign(phase=[np.nan, 2., np.nan]), 2)

    def test_finite_tail_and_linear_uncertainty_sum(self):
        # This branch adds uncertainties linearly, so sigma = 0.75 + 0.25 = 1.
        # The common Gaussian prefactor cancels. The terms -0.5 * (y - phase)**2
        # give [0, -2, -800]. The contribution of exp(-800) to the normalizer
        # is negligible, but the individual log weight must remain finite.
        lkl, delta, missing, skipped = self.likelihood()
        self.assertEqual((delta, missing, skipped), (0, 0, 0))
        self.check_logs(lkl, np.array([0., -2., -800.]) - np.log1p(np.exp(-2.)))

    def test_recovery_after_extreme_observations(self):
        # Start with equal odds so only the three measurements affect the result.
        # The first observation strongly disfavors k=46. The next two make it
        # the most likely hypothesis, provided its first log weight stayed finite.
        self.pmf.uniformize()
        for y in (0., 40., 40.):
            lkl, _, _, skipped = self.likelihood(y=y)
            self.assertEqual(skipped, 0)
            self.pmf.multiply(lkl)
        # Sum 0.5 * (y - phase)**2 over the three measurements for each k.
        # The penalties are [1600, 1446, 800]. Negate them and subtract the
        # best log weight (-800). The remaining log normalizer is below 1e-12.
        self.check_logs(self.pmf, [-800., -646., 0.])

    def test_permuted_rows_and_arbitrary_index_labels(self):
        # Only k identifies a hypothesis. Shuffling rows breaks positional
        # matching, and duplicate index labels expose reliance on pandas indices.
        shuffled = self.model.iloc[[2, 0, 1]].copy()
        shuffled.index = [8, 8, 3]
        before = shuffled.copy(deep=True)
        prior = self.pmf.points.copy(deep=True)
        lkl, *_ = self.likelihood(shuffled)
        self.check_logs(lkl, np.array([0., -2., -800.]) - np.log1p(np.exp(-2.)))
        # Computing a likelihood must leave both inputs untouched.
        pd.testing.assert_frame_equal(shuffled, before)
        pd.testing.assert_frame_equal(self.pmf.points, prior)

    def test_density_prefactor_with_unequal_scales(self):
        # All predictions match y=0, so only the Gaussian 1/sigma factor
        # distinguishes them. Scales [0.5, 1, 2] give weights in the ratio 4:2:1.
        model = self.model.assign(phase=0., uncertainty=[0., .5, 1.5])
        lkl, delta, _, skipped = self.likelihood(model, error=.5)
        # Only 1.5 strictly exceeds the measurement error of 0.5.
        self.assertEqual((delta, skipped), (1, 0))
        self.check_logs(lkl, np.log(np.array([4., 2., 1.]) / 7))

    def test_missing_uncertainty_fallback(self):
        # A missing model error falls back to the measurement error (0.5).
        # The combined scales are [1, 0.5, 1], giving relative weights [1, 2, 1].
        model = self.model.assign(phase=0., uncertainty=[np.nan, 0., .5])
        lkl, *_ = self.likelihood(model, error=.5)
        self.check_logs(lkl, np.log([.25, .5, .25]))

    def test_degrees_and_radians_give_same_posterior(self):
        # Check both a real update and a skipped observation. Converting
        # angles and errors together rescales every Gaussian density by
        # the same factor, which cancels when the posterior is normalized.
        for missing in (False, True):
            with self.subTest(missing=missing):
                posteriors = []
                for factor in (1., np.pi / 180):
                    # Compare two descriptions of one experiment from the same prior.
                    self.pmf.points["log_prob"] = np.log(self.prior)
                    frame = self.model.copy()
                    frame["phase"] = np.array([9., 11., np.nan if missing else 12.]) * factor
                    frame["uncertainty"] = np.array([.2, .4, .6]) * factor
                    lkl, _, _, skip = self.likelihood(frame, 10. * factor, .3 * factor)
                    self.assertEqual(skip, int(missing))
                    self.pmf.multiply(lkl)
                    posteriors.append(self.pmf.points["log_prob"].to_numpy(copy=True))
                np.testing.assert_allclose(*posteriors, atol=1e-12, rtol=0, equal_nan=False)
                if missing:
                    self.check_logs(self.pmf, np.log(self.prior))

    def test_grid_mismatch_or_duplicate(self):
        # These grids have the right length but contain an unexpected k,
        # a duplicate k, or a missing coordinate. Each is an input error.
        for grid in ([30., 40., 46.], [30., 30., 46.], [30., 38., np.nan]):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                self.likelihood(self.model.assign(k=grid))

    def test_invalid_measurement(self):
        # The measured phase must be finite and its uncertainty finite
        # and nonnegative. Each subtest identifies the offending pair.
        for y, error in [(np.nan, .3), (np.inf, .3), (0., -.1), (0., np.nan)]:
            with self.subTest(y=y, error=error), self.assertRaises(ValueError):
                self.likelihood(y=y, error=error)

    def test_invalid_scale_or_model_value(self):
        # Set measurement error to zero so the first case has zero total
        # scale. The other cases isolate negative or infinite model error
        # and an infinite prediction, respectively.
        for frame in (self.model.assign(uncertainty=0.),
                      self.model.assign(uncertainty=-.1),
                      self.model.assign(uncertainty=np.inf),
                      self.model.assign(phase=np.inf)):
            with self.subTest(row=frame.iloc[0].to_dict()), self.assertRaises(ValueError):
                self.likelihood(frame, error=0.)
        # A failed likelihood calculation must preserve the original prior.
        self.check_logs(self.pmf, np.log(self.prior))


if __name__ == "__main__":
    unittest.main()
