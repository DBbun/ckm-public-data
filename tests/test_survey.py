"""Tests for ckm_public_data.survey on SYNTHETIC data (invented; not NHANES, not evidence).
Run: python -m unittest tests.test_survey -v

Ported from DBbun/kidneyx-nhanes (tests/test_survey.py, commit e57f484bf414) on 2026-12-16; imports updated.

AI disclosure: written by Claude Code (Anthropic), model claude-sonnet-5-5.
"""
import unittest

import numpy as np

from ckm_public_data import survey


class TestProportion(unittest.TestCase):
    def test_simple_random_sample_matches_closed_form(self):
        # One stratum, every observation its own PSU, equal weights: var = p(1-p)/(n-1)
        n = 40
        y = np.array([1] * 10 + [0] * 30, dtype=bool)
        r = survey.proportion(y, np.full(n, 5.0), np.ones(n), np.arange(n))
        self.assertAlmostEqual(r["p"], 0.25)
        self.assertAlmostEqual(r["se"] ** 2, 0.25 * 0.75 / (n - 1), places=10)
        self.assertEqual(r["df"], n - 1)
        self.assertLess(r["ci_low"], 0.25)
        self.assertGreater(r["ci_high"], 0.25)

    def test_weights_enter_the_point_estimate(self):
        y = np.array([1, 0, 0, 0], dtype=bool)
        w = np.array([3.0, 1.0, 1.0, 1.0])
        r = survey.proportion(y, w, np.ones(4), np.arange(4))
        self.assertAlmostEqual(r["p"], 0.5)

    def test_domain_and_missing_outcome_are_excluded(self):
        y = np.array([True, False, None, True, False, True], dtype=object)
        dom = np.array([True, True, True, True, False, False])
        r = survey.proportion(y, np.ones(6), np.ones(6), np.arange(6), dom)
        self.assertEqual(r["n"], 3)
        self.assertAlmostEqual(r["p"], 2 / 3)

    def test_design_df_counts_only_domain_psus_and_strata(self):
        strata = np.array([1, 1, 2, 2, 3, 3])
        psu = np.array([1, 2, 1, 2, 1, 2])
        dom = np.array([True, True, True, False, False, False])
        self.assertEqual(survey.design_df(strata, psu, dom), 3 - 2)

    def test_variance_with_two_strata(self):
        # stratum 1: PSUs (1,0) ; stratum 2: PSUs (1,1) ; equal weights, p = 0.75
        y = np.array([True, False, True, True])
        r = survey.proportion(y, np.ones(4), np.array([1, 1, 2, 2]), np.array([1, 2, 1, 2]))
        # z = (y - .75)/4 ; stratum1 PSU totals .0625, -.1875 -> mean -.0625 -> 2*(.125^2)*... n/(n-1)=2
        # deviations from the stratum mean are +/-0.125, sum of squares 0.03125, times n/(n-1)=2 -> 0.0625; stratum 2 -> 0
        self.assertAlmostEqual(r["se"] ** 2, 0.0625, places=10)

    def test_all_events_not_estimable_and_unreliable(self):
        r = survey.proportion(np.ones(20, dtype=bool), np.ones(20), np.ones(20), np.arange(20))
        self.assertEqual(r["p"], 1.0)
        self.assertFalse(r["reliable"])

    def test_empty_domain(self):
        r = survey.proportion(np.ones(5, dtype=bool), np.ones(5), np.ones(5), np.arange(5), np.zeros(5, dtype=bool))
        self.assertEqual(r["n"], 0)
        self.assertFalse(r["reliable"])


class TestReliability(unittest.TestCase):
    base = dict(p=0.2, ci_low=0.15, ci_high=0.25, events=50, df=20, n_eff=100.0)

    def test_passes(self):
        self.assertTrue(survey.reliability(self.base)[0])

    def test_wide_absolute_ci(self):
        self.assertFalse(survey.reliability({**self.base, "ci_low": 0.05, "ci_high": 0.40})[0])

    def test_wide_relative_ci(self):
        # width 8 points on p = 5%: relative 160%
        self.assertFalse(survey.reliability({**self.base, "p": 0.05, "ci_low": 0.01, "ci_high": 0.09})[0])

    def test_small_width_ignores_relative_rule(self):
        # width 4 points on p = 2%: relative 200% but width <= 5, so only the other conditions apply
        self.assertTrue(survey.reliability({**self.base, "p": 0.02, "ci_low": 0.0, "ci_high": 0.04})[0])

    def test_df_events_neff(self):
        self.assertFalse(survey.reliability({**self.base, "df": 7})[0])
        self.assertFalse(survey.reliability({**self.base, "events": 0})[0])
        self.assertFalse(survey.reliability({**self.base, "n_eff": 29.0})[0])


if __name__ == "__main__":
    unittest.main()
