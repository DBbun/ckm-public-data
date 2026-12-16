"""Unit tests for ckm_public_data.egfr (CKD-EPI 2021). Run from the repository root:
    python -m unittest tests.test_egfr -v

Reference values below were computed with an independent piecewise implementation of the published tables
(female <= 0.7 / > 0.7 mg/dL; male <= 0.9 / > 0.9 mg/dL), then rounded to 4 decimals. They test the code, not the
equation itself. NKF_CASES is for values you read from the National Kidney Foundation's online calculator (2021
equation) to close the loop against a second source; leave it empty to skip that check.

Ported from DBbun/kidneyx-nhanes (tests/test_egfr.py, commit e57f484bf414) on 2026-12-16; imports updated.

AI disclosure: written by Claude Code (Anthropic), model claude-sonnet-5-5.
"""
import unittest

import numpy as np

from ckm_public_data.egfr import egfr_ckdepi2021

# (female, age, creatinine mg/dL, expected eGFR)
REFERENCE = [
    (True, 60, 1.0, 64.4950),
    (False, 50, 0.9, 104.0490),    # male at k: both terms equal 1
    (False, 50, 1.5, 56.3663),
    (True, 35, 0.6, 119.9686),     # female below k
    (False, 75, 2.0, 34.1639),
    (True, 20, 0.7, 126.8962),     # female at k
    (True, 80, 3.5, 12.6656),
    (False, 40, 0.6, 125.1491),    # male below k
]

# Fill with (female, age, creatinine, eGFR from the NKF online calculator, 2021 equation). Empty = check skipped.
NKF_CASES = []


class TestEgfr(unittest.TestCase):
    def test_reference_values(self):
        for female, age, scr, expected in REFERENCE:
            with self.subTest(female=female, age=age, scr=scr):
                self.assertAlmostEqual(egfr_ckdepi2021(scr, age, female), expected, places=3)

    def test_array_matches_scalar(self):
        fem = np.array([c[0] for c in REFERENCE])
        age = np.array([c[1] for c in REFERENCE])
        scr = np.array([c[2] for c in REFERENCE])
        got = egfr_ckdepi2021(scr, age, fem)
        want = np.array([c[3] for c in REFERENCE])
        np.testing.assert_allclose(got, want, atol=1e-3)

    def test_exponent_is_2021_not_2009(self):
        # At Scr/k = 2 the 2009 exponent (-1.209) would lower eGFR by about 0.6%; 2021 uses -1.200.
        k = 0.9
        got = egfr_ckdepi2021(2 * k, 50, False)
        expected = 142 * 2 ** -1.200 * 0.9938 ** 50
        self.assertAlmostEqual(got, expected, places=6)
        wrong = 142 * 2 ** -1.209 * 0.9938 ** 50
        self.assertGreater(abs(got - wrong), 0.1)

    def test_continuous_at_kappa(self):
        for female, k in [(True, 0.7), (False, 0.9)]:
            lo = egfr_ckdepi2021(k - 1e-9, 50, female)
            hi = egfr_ckdepi2021(k + 1e-9, 50, female)
            self.assertAlmostEqual(lo, hi, places=4)

    def test_monotone_decreasing_in_creatinine(self):
        grid = np.linspace(0.3, 6.0, 200)
        for female in (True, False):
            v = egfr_ckdepi2021(grid, 55, female)
            self.assertTrue(np.all(np.diff(v) < 0))

    def test_decreases_with_age(self):
        self.assertGreater(egfr_ckdepi2021(1.1, 30, True), egfr_ckdepi2021(1.1, 70, True))

    def test_female_factor_above_kappa(self):
        # Same Scr/k ratio, so female/male differ only by the 1.012 factor (and alpha, which is inert above k).
        f = egfr_ckdepi2021(1.4, 50, True)        # ratio 2.0 for women
        m = egfr_ckdepi2021(1.8, 50, False)       # ratio 2.0 for men
        self.assertAlmostEqual(f / m, 1.012, places=9)

    def test_invalid_inputs_give_nan(self):
        self.assertTrue(np.isnan(egfr_ckdepi2021(np.nan, 50, True)))
        self.assertTrue(np.isnan(egfr_ckdepi2021(0.0, 50, True)))
        self.assertTrue(np.isnan(egfr_ckdepi2021(-1.0, 50, False)))
        self.assertTrue(np.isnan(egfr_ckdepi2021(1.0, np.nan, False)))
        self.assertTrue(np.isnan(egfr_ckdepi2021(1.0, -5, False)))

    @unittest.skipUnless(NKF_CASES, "no NKF calculator values entered")
    def test_nkf_calculator_cases(self):
        for female, age, scr, expected in NKF_CASES:
            with self.subTest(female=female, age=age, scr=scr):
                self.assertAlmostEqual(egfr_ckdepi2021(scr, age, female), expected, delta=0.6)


if __name__ == "__main__":
    unittest.main()
