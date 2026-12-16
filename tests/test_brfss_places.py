"""Tests for ckm_public_data.brfss and ckm_public_data.places on SYNTHETIC rows (invented; not BRFSS or PLACES data,
not evidence). No network access: PLACES requests go to a fake session.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import unittest

import numpy as np
import pandas as pd

from ckm_public_data import brfss, places

NAN = np.nan


class TestBrfssHarmonize(unittest.TestCase):
    def frame(self, **cols):
        n = len(next(iter(cols.values())))
        base = dict(_STATE=[25] * n, _LLCPWT=[100.0] * n, _STSTR=[1] * n, _PSU=[1] * n, SEXVAR=[1] * n)
        base.update(cols)
        return pd.DataFrame(base)

    def test_diabetes_codes(self):
        h, _ = brfss.harmonize(self.frame(DIABETE4=[1, 2, 3, 4, 7, 9, NAN]))
        self.assertEqual(h["diabetes"].tolist()[:4], [True, False, False, False])
        self.assertTrue(h["diabetes"].iloc[4:].isna().all())
        self.assertEqual(h["prediabetes"].tolist()[:4], [False, False, False, True])

    def test_kidney_and_cvd(self):
        h, _ = brfss.harmonize(self.frame(CHCKDNY2=[1, 2, 7], CVDINFR4=[2, 1, 9], CVDCRHD4=[1, 2, 2], CVDSTRK3=[2, 2, 1]))
        self.assertEqual(h["kidney_disease"].tolist()[:2], [True, False])
        self.assertTrue(pd.isna(h["kidney_disease"].iloc[2]))
        self.assertEqual(h["mi"].tolist()[:2], [False, True])
        self.assertEqual(h["stroke"].tolist(), [False, False, True])

    def test_high_bp_pregnancy_only_is_no(self):
        h, _ = brfss.harmonize(self.frame(BPHIGH6=[1, 2, 3, 9]))
        self.assertEqual(h["high_bp"].tolist()[:3], [True, False, False])

    def test_race_variable_name_changes_by_year(self):
        h22, c22 = brfss.harmonize(self.frame(_RACE1=[8, 2, 9]))
        h24, c24 = brfss.harmonize(self.frame(_RACE=[8, 2, 9]))
        self.assertEqual(h22["race_eth"].tolist()[:2], ["Hispanic", "NH Black"])
        self.assertEqual(h22["race_eth"].tolist()[:2], h24["race_eth"].tolist()[:2])
        self.assertTrue(pd.isna(h24["race_eth"].iloc[2]))
        src = lambda c: c.set_index("variable").loc["race_eth", "source"]
        self.assertEqual((src(c22), src(c24)), ("_RACE1", "_RACE"))

    def test_insurance_prefers_newer_name(self):
        h, c = brfss.harmonize(self.frame(_HLTHPL2=[1, 2, 9]))
        self.assertEqual(h["insured"].tolist()[:2], [True, False])
        self.assertTrue(pd.isna(h["insured"].iloc[2]))

    def test_missing_source_reported(self):
        h, c = brfss.harmonize(self.frame(DIABETE4=[1]))
        row = c.set_index("variable").loc["high_bp"]
        self.assertEqual((row["source"], row["non_missing"]), ("not in file", 0))
        self.assertTrue(h["high_bp"].isna().all())

    def test_other_recodes(self):
        h, _ = brfss.harmonize(self.frame(_AGEG5YR=[1, 13, 14], _BMI5=[2753, NAN, 3000], CHECKUP1=[1, 8, 7],
                                          _SMOKER3=[2, 3, 9], _TOTINDA=[2, 1, 9], _URBSTAT=[2, 1, NAN],
                                          SDHFOOD1=[3, 4, 7], _EDUCAG=[1, 4, 9], _INCOMG1=[1, 7, 9]))
        self.assertEqual(h["age_group"].tolist()[:2], ["18-24", "80+"])
        self.assertTrue(pd.isna(h["age_group"].iloc[2]))
        self.assertAlmostEqual(h["bmi"].iloc[0], 27.53)
        self.assertEqual(h["checkup_1yr"].tolist()[:2], [True, False])
        self.assertEqual(h["smoker_current"].tolist()[:2], [True, False])
        self.assertEqual(h["no_leisure_pa"].tolist()[:2], [True, False])
        self.assertEqual(h["rural"].tolist()[:2], [True, False])
        self.assertEqual(h["food_not_last"].tolist()[:2], [True, False])
        self.assertTrue(pd.isna(h["food_not_last"].iloc[2]))
        self.assertTrue(pd.isna(h["food_not_last_code"].iloc[2]))
        self.assertEqual(h["education"].tolist()[:2], ["<HS", "College graduate"])
        self.assertEqual(h["income_group"].tolist()[:2], ["<15k", ">=200k"])
        self.assertEqual(h["sex"].iloc[0], "Male")


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class FakeSession:
    """Serves `rows` in pages according to $offset/$limit, and records the parameters it was called with."""

    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params)))
        o, n = int(params.get("$offset", 0)), int(params["$limit"])
        return FakeResponse(self.rows[o:o + n])


def places_rows():
    rows = []
    for loc, dia, kid in [("1001", "12.5", "3.1"), ("25017", "8.0", "2.4"), ("6037", "10.2", "2.9")]:
        for m, v in (("DIABETES", dia), ("KIDNEY", kid)):
            rows.append(dict(year="2021", stateabbr="XX", locationid=loc, locationname="Synthetic", measureid=m,
                             datavaluetypeid="CrdPrv", data_value=v, low_confidence_limit="1.0",
                             high_confidence_limit="20.0", totalpopulation="1000", totalpop18plus="800",
                             measure="ignored"))
    return rows


class TestPlaces(unittest.TestCase):
    def test_dataset_ids(self):
        self.assertEqual(places.dataset_id("county", 2025), "swc5-untb")
        self.assertEqual(places.dataset_id("tract", 2023), "em5e-5hvn")
        with self.assertRaises(KeyError):
            places.dataset_id("county", 1999)

    def test_where_clause(self):
        w = places._where(["DIABETES", "KIDNEY"], "CrdPrv", ["MA"])
        self.assertEqual(w, "measureid in('DIABETES','KIDNEY') AND datavaluetypeid='CrdPrv' AND stateabbr in('MA')")

    def test_fetch_pages_and_tidies(self):
        s = FakeSession(places_rows())
        df = places.fetch("county", 2023, ["DIABETES", "KIDNEY"], page=4, session=s)
        self.assertEqual(len(df), 6)
        self.assertEqual(len(s.calls), 2)                      # 4 rows, then 2 (< page) -> stop
        self.assertEqual(s.calls[1][1]["$offset"], 4)
        self.assertIn("h3ej-a9ec", s.calls[0][0])
        self.assertEqual(sorted(df["locationid"].unique()), ["01001", "06037", "25017"])  # zero-padded FIPS
        self.assertEqual(df["data_value"].dtype.kind, "f")
        self.assertNotIn("measure", df.columns)

    def test_wide(self):
        df = places.fetch("county", 2023, page=100, session=FakeSession(places_rows()))
        w = places.wide(df, ci=True).set_index("locationid")
        self.assertAlmostEqual(w.loc["25017", "DIABETES"], 8.0)
        self.assertAlmostEqual(w.loc["01001", "KIDNEY_hi"], 20.0)
        self.assertEqual(int(w.loc["06037", "DIABETES_year"]), 2021)
        self.assertEqual(w.loc["06037", "totalpopulation"], 1000)

    def test_national_row_dropped_by_default(self):
        rows = places_rows() + [dict(places_rows()[0], stateabbr="US", locationid="59")]
        self.assertNotIn("00059", set(places.fetch("county", 2023, page=100, session=FakeSession(rows))["locationid"]))
        kept = places.fetch("county", 2023, page=100, session=FakeSession(rows), keep_national=True)
        self.assertIn("00059", set(kept["locationid"]))

    def test_wide_refuses_duplicates(self):
        rows = places_rows() + [dict(places_rows()[0], datavaluetypeid="AgeAdjPrv")]
        df = places.fetch("county", 2023, value_type=None, page=100, session=FakeSession(rows))
        with self.assertRaises(ValueError):
            places.wide(df)

    def test_cache(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            s = FakeSession(places_rows())
            a = places.fetch("county", 2023, ["DIABETES"], page=100, session=s, cache_dir=d)
            b = places.fetch("county", 2023, ["DIABETES"], page=100, session=s, cache_dir=d)
            self.assertEqual(len(s.calls), 1)                  # second call served from the cache
            pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


if __name__ == "__main__":
    unittest.main()
