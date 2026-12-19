"""Tests for ckm_public_data.medicaid. The snapshot tests check the built-in public dates; the CSV tests use a
SYNTHETIC file (invented states' dates; not real policy data). No network access.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import tempfile
import unittest
from pathlib import Path

from ckm_public_data import medicaid


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        self.df = medicaid.load()

    def test_counts(self):
        self.assertEqual(len(self.df), 51)
        self.assertEqual(int(self.df["adopted"].sum()), 41)
        self.assertEqual(self.df["state_fips"].nunique(), 51)

    def test_cohort_year(self):
        by = self.df.set_index("state")
        self.assertEqual(by.loc["California", "cohort_year"], 2014)
        self.assertFalse(by.loc["California", "partial_year"])
        self.assertEqual(by.loc["Michigan", "cohort_year"], 2015)       # April 2014 start
        self.assertTrue(by.loc["Michigan", "partial_year"])
        self.assertEqual(by.loc["Virginia", "cohort_year"], 2019)
        self.assertEqual(by.loc["North Carolina", "cohort_year"], 2024)  # December 2023 start
        self.assertTrue(by.loc["Texas", "cohort_year"] is medicaid.pd.NA)

    def test_ballot(self):
        ballot = set(self.df.loc[self.df["ballot_initiative"], "state"])
        self.assertEqual(ballot, {"Idaho", "Maine", "Missouri", "Nebraska", "Oklahoma", "South Dakota", "Utah"})

    def test_panel(self):
        p = medicaid.state_year_panel(range(2013, 2025)).set_index(["state", "year"])
        self.assertEqual(len(p), 51 * 12)
        self.assertFalse(p.loc[("Michigan", 2014), "expanded"])
        self.assertTrue(p.loc[("Michigan", 2014), "partial"])
        self.assertTrue(p.loc[("Michigan", 2015), "expanded"])
        self.assertFalse(p.loc[("California", 2013), "expanded"])
        self.assertTrue(p.loc[("California", 2014), "expanded"])
        self.assertFalse(p.loc[("California", 2014), "partial"])
        self.assertFalse(p.loc[("Texas", 2024), "expanded"])


class CsvTest(unittest.TestCase):
    def _write(self, text):
        d = tempfile.mkdtemp()
        path = Path(d) / "synthetic_expansion.csv"
        path.write_text(text, encoding="utf-8")
        return path

    def test_csv(self):
        path = self._write("state,implementation_date,ballot_initiative\n"
                           "Alabama,2099-07-01,Yes (November 2098)\nAlaska,,\nArizona,2099-01-01,No\n")
        df = medicaid.load(path).set_index("state")
        self.assertEqual(df.loc["Alabama", "cohort_year"], 2100)
        self.assertTrue(df.loc["Alabama", "ballot_initiative"])
        self.assertFalse(df.loc["Alaska", "adopted"])
        self.assertEqual(df.loc["Arizona", "cohort_year"], 2099)
        self.assertFalse(df.loc["Arizona", "ballot_initiative"])

    def test_bad_state(self):
        path = self._write("state,implementation_date\nAtlantis,2099-01-01\n")
        with self.assertRaises(ValueError):
            medicaid.load(path)


if __name__ == "__main__":
    unittest.main()
