"""Regression tests for the initial prior in Model.run(prob_relax=...).

Run from the repository root with python -m pytest -q tests/test_mixture.py.
Each test stops at the first likelihood call, before an observation can change
the prior. No HDF5 files or external simulation data are needed.
"""
import unittest
import warnings
from unittest.mock import patch

import numpy as np
import pandas as pd

from bayesim.model import Model
from bayesim.params import Param_list
from bayesim.pmf import Pmf


class FirstObservation(Exception):
    """Stop Model.run once it has installed the starting PMF."""


class TestMixture(unittest.TestCase):
    def initial_logs(self, logs, **options):
        params = Param_list()
        params.add_fit_param(name="k", vals=[30., 38., 46.], spacing="linear")
        params.add_ec(name="omega")
        model = Model(params=params, output_var="phase")
        prior = model.probs
        prior.points["log_prob"] = np.asarray(logs, dtype=np.float64)
        prior.points.index = [40, 10, 20]
        before = prior.points.copy(deep=True)

        # Supply one complete condition. Force one iteration even when the
        # default minimum number of measurements would round down to zero.
        model.obs_data = pd.DataFrame({"omega": [1.], "phase": [0.], "uncertainty": [1.]})
        model.model_data = pd.DataFrame({
            "omega": [1.] * 3, "k": [30., 38., 46.],
            "phase": [0.] * 3, "uncertainty": [0.] * 3,
        })
        model.model_data_ecgrps = model.model_data.groupby("omega")
        model.needs_new_model_data = False

        with patch.object(
            Pmf,
            "likelihood",
            autospec=True,
            side_effect=FirstObservation,
        ) as mocked, warnings.catch_warnings(), \
                np.errstate(divide="raise", invalid="raise"):

            warnings.simplefilter("error", RuntimeWarning)

            with self.assertRaises(FirstObservation):
                model.run(min_num_pts=1, save_step=-1, **options)

        # Retrieve the PMF that received the likelihood call.
        active_pmf = mocked.call_args[0][0]

        # Initialization must preserve the original PMF.
        pd.testing.assert_frame_equal(prior.points, before)

        # Verify grid coordinates and row ordering.
        pd.testing.assert_frame_equal(
            active_pmf.points.drop(columns="log_prob"),
            before.drop(columns="log_prob"),
        )

        got = active_pmf.points["log_prob"].to_numpy()

        self.assertTrue(np.issubdtype(got.dtype, np.floating))
        self.assertAlmostEqual(
            np.exp(got).sum(), 1., delta=1e-13
        )

        return got

    def setUp(self):
        self.old = [np.log(.8), np.log(.2), -np.inf]
        self.uniform = np.full(3, -np.log(3.))

    def check(self, actual, expected):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-13, equal_nan=False)

    def test_default_with_zero_mass(self):
        self.check(self.initial_logs(self.old), self.uniform)

    def test_zero_with_zero_mass(self):
        self.check(self.initial_logs(self.old, prob_relax=0.), self.uniform)

    def test_one_preserves_zero_mass(self):
        self.check(self.initial_logs(self.old, prob_relax=1.), self.old)

    def test_one_preserves_finite_log_tail(self):
        self.check(self.initial_logs([0., -800., -900.], prob_relax=1.), [0., -800., -900.])

    def test_half_restores_zero_mass(self):
        # Half of [4/5, 1/5, 0] plus half of [1/3, 1/3, 1/3].
        expected = np.log(np.array([17., 8., 5.]) / 30.)
        self.check(self.initial_logs(self.old, prob_relax=.5), expected)

    def test_unequal_weights_without_zeros(self):
        # A geometric average also sums to one after normalization.
        # Check every value against an independent linear-space calculation.
        p = np.array([.6, .3, .1])
        for r in (.1, .25, .75, .9):
            with self.subTest(rel=r):
                expected = np.log(r * p + (1. - r) / 3.)
                self.check(self.initial_logs(np.log(p), prob_relax=r), expected)

    def test_near_one_retains_small_uniform_contribution(self):
        r = np.nextafter(1., 0.)
        expected = np.log(r * np.array([.8, .2, 0.]) + (1. - r) / 3.)
        self.check(self.initial_logs(self.old, prob_relax=r), expected)

    def test_tiny_positive_weight(self):
        self.check(self.initial_logs(self.old, prob_relax=1e-17), self.uniform)

    def test_uniform_is_fixed_point(self):
        self.check(self.initial_logs(self.uniform, prob_relax=.35), self.uniform)


if __name__ == "__main__":
    unittest.main()
