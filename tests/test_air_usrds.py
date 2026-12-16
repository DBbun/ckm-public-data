"""Tests for ckm_public_data.epa_air and ckm_public_data.usrds on SYNTHETIC values (invented; not EPA or USRDS data,
not evidence). No network access.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ckm_public_data import epa_air, usrds


def faqsd_file(path, pollutant, rows):
    head = {"pm25": "pm25_daily_average(ug/m3),pm25_daily_average_stderr(ug/m3)",
            "ozone": "ozone_daily_8hour_maximum(ppb),ozone_daily_8hour_maximum_stderr(ppb)"}[pollutant]
    with gzip.open(path, "wt") as f:
        f.write(f"Date,FIPS,Longitude,Latitude,{head}\n")
        for d, fips, v, se in rows:
            f.write(f"{d},{fips},-086.49007,032.47718,{v:09.3f},{se:010.4f}\n")


class TestEpaAir(unittest.TestCase):
    def test_file_names(self):
        self.assertEqual(epa_air.file_name("pm25", 2022), ("2022_pm25_daily_average.txt.gz", 2020))
        self.assertEqual(epa_air.file_name("ozone", 2021, 2010),
                         ("2021_ozone_daily_8hour_maximum_2010_census.txt.gz", 2010))
        self.assertEqual(epa_air.file_name("pm25", 2019), ("2019_pm25_daily_average.txt.gz", 2010))
        for bad in (("pm25", 2019, 2020), ("pm25", 2023, None), ("no2", 2020, None)):
            with self.assertRaises(KeyError):
                epa_air.file_name(*bad)

    def test_pm25_annual(self):
        rows = [("2022/01/01", "01001020100", 10.0, 2.0), ("2022/01/02", "01001020100", 40.0, 4.0),
                ("2022/07/01", "01001020100", 7.0, 3.0), ("2022/01/01", "25017310100", 5.0, 1.0)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.txt.gz"
            faqsd_file(p, "pm25", rows)
            a = epa_air.annual("pm25", 2022, path=p, chunksize=2).set_index("geoid")   # chunks split a tract
            s = epa_air.annual("pm25", 2022, path=p, months=[7]).set_index("geoid")
        self.assertEqual(a.loc["01001020100", "n_days"], 3)
        self.assertAlmostEqual(a.loc["01001020100", "pm25_mean"], 19.0)
        self.assertEqual(a.loc["01001020100", "pm25_days_over"], 1)          # only 40 > 35
        self.assertAlmostEqual(a.loc["01001020100", "pm25_max"], 40.0)
        self.assertAlmostEqual(a.loc["01001020100", "pm25_se_mean"], 3.0)
        self.assertEqual(a.loc["25017310100", "tract_vintage"], 2020)
        self.assertNotIn("ozone_4th_max", a.columns)
        self.assertAlmostEqual(s.loc["01001020100", "pm25_mean"], 7.0)
        self.assertNotIn("25017310100", s.index)
        self.assertEqual(s["months"].iloc[0], "7")

    def test_ozone_4th_highest_across_chunks(self):
        vals = [50, 72, 65, 80, 71, 40, 69]                                  # sorted: 80 72 71 69 -> 4th = 69
        rows = [(f"2021/06/{i + 1:02d}", "06037101110", v, 5.0) for i, v in enumerate(vals)]
        rows += [("2021/06/01", "06037101120", 60.0, 5.0)]                   # fewer than 4 days -> missing
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "o.txt.gz"
            faqsd_file(p, "ozone", rows)
            a = epa_air.annual("ozone", 2021, path=p, chunksize=3).set_index("geoid")
        self.assertAlmostEqual(a.loc["06037101110", "ozone_4th_max"], 69.0)
        self.assertEqual(a.loc["06037101110", "ozone_days_over"], 3)        # 72, 80, 71 > 70
        self.assertTrue(np.isnan(a.loc["06037101120", "ozone_4th_max"]))


def usrds_sheet():
    """Layout copied from the ADR state sheets: title rows, a year header in row 4, then one row per area."""
    return pd.DataFrame([
        ["Table X.8", None, None, None],
        ["Synthetic counts by state/territory", None, None, None],
        ["Synthetic subtitle", None, None, None],
        [None, None, None, None],
        [None, 2023, 2022, 2021],
        ["All", 1000, 990, 980],
        [None, " ", " ", " "],
        ["Alabama", 20, "* ", 18],
        ["Wyoming", ".", "<11", 3],
        [" ", None, None, None],
        ["Foreign", ". ", ". ", 1],
    ])


class TestUsrds(unittest.TestCase):
    def test_parse_sheet(self):
        df = usrds.parse_sheet(usrds_sheet())
        g = df.set_index(["area", "year"])
        self.assertEqual(len(df), 12)
        self.assertEqual(g.loc[("All", 2023), "state_fips"], "US")
        self.assertEqual(g.loc[("Alabama", 2023), "value"], 20)
        self.assertTrue(g.loc[("Alabama", 2022), "suppressed"])
        self.assertTrue(np.isnan(g.loc[("Alabama", 2022), "value"]))
        self.assertEqual(g.loc[("Wyoming", 2023), "value"], 0)               # "." means zero
        self.assertEqual(g.loc[("Wyoming", 2022), "ceiling"], 11)
        self.assertEqual(g.loc[("Wyoming", 2021), "state_fips"], "56")
        self.assertTrue(pd.isna(g.loc[("Foreign", 2021), "state_fips"]))

    def test_unknown_area_is_an_error(self):
        raw = usrds_sheet()
        raw.iat[7, 0] = "Atlantis"
        with self.assertRaises(ValueError):
            usrds.parse_sheet(raw)

    def test_load_from_workbook(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "w.xlsx"
            with pd.ExcelWriter(p) as w:
                usrds_sheet().to_excel(w, sheet_name="B.9(2)", header=False, index=False)
            df = usrds.load("prevalence", "rate", "diabetes", path=p)
        self.assertEqual((df["sheet"].iloc[0], df["group"].iloc[0]), ("B.9(2)", "diabetes"))
        self.assertEqual(df.set_index(["area", "year"]).loc[("All", 2021), "value"], 980)


if __name__ == "__main__":
    unittest.main()
