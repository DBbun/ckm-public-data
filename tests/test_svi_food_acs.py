"""Tests for ckm_public_data.svi, food_access and acs on SYNTHETIC rows (invented; not SVI, USDA or Census data, not
evidence). No network access: files are written to a temporary folder and API calls go to a fake session.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ckm_public_data import acs, food_access, geo, svi


class TestSvi(unittest.TestCase):
    def test_urls(self):
        self.assertTrue(svi.url("county", 2022).endswith("category=states_counties&name=SVI_2022_US_COUNTY"))
        self.assertTrue(svi.url("tract", 2020).endswith("category=states&name=SVI_2020_US"))
        self.assertTrue(svi.url("zcta", 2022).endswith("name=SVI_2022_US_ZCTA"))
        for bad in (("zcta", 2020), ("county", 2019), ("block", 2022)):
            with self.assertRaises(KeyError):
                svi.url(*bad)

    def test_load_bom_padding_missing(self):
        csv = ("﻿ST,STATE,ST_ABBR,FIPS,LOCATION,E_TOTPOP,EP_POV150,RPL_THEMES,RPL_THEME1\n"
               "01,Alabama,AL,1001,\"Autauga County, Alabama\",58761,12.1,0.43,-999\n"
               "35,New Mexico,NM,35013,\"Doña Ana County, New Mexico\",219561,-999,0.91,0.95\n")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.csv"
            p.write_bytes(csv.encode("utf-8"))
            df = svi.load("county", 2022, path=p)
        self.assertIn("ST", df.columns)                                   # BOM not glued to the first name
        self.assertEqual(df["geoid"].tolist(), ["01001", "35013"])
        self.assertTrue(np.isnan(df.loc[0, "svi_socioeconomic"]))         # -999 -> missing
        self.assertTrue(np.isnan(df.loc[1, "EP_POV150"]))
        self.assertAlmostEqual(df.loc[1, "svi_overall"], 0.91)
        self.assertIn("Doña", df.loc[1, "LOCATION"])
        self.assertEqual(df["svi_year"].iloc[0], 2022)

    def test_tract_and_zcta_width(self):
        t = svi.tidy(pd.DataFrame({"FIPS": ["1001020100"], "RPL_THEMES": [0.5]}), "tract", 2022)
        z = svi.tidy(pd.DataFrame({"FIPS": [1001], "RPL_THEMES": [0.5]}), "zcta", 2022)
        self.assertEqual((t["geoid"].iloc[0], z["geoid"].iloc[0]), ("01001020100", "01001"))


def fake_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in members.items():
            z.writestr(name, text)


class TestFoodAccess(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.sram = d / "sram.zip"
        fake_zip(self.sram, {
            "SRAM General Tract Characteristics Data.csv":
                "CensusTract20,State,County20,County24,Urban,POP2020,LowIncomeTracts\n"
                "1001020100,Alabama,Autauga County,Autauga County,1,1775,0\n"
                "25017310100,Massachusetts,Middlesex County,Middlesex County,1,4000,1\n",
            "SRAM Straight Line Distance Data.csv":
                "CensusTract20,State,County20,County24,SD_SRAM_LILATracts_1And10,SD_SRAM_lapop1share\n"
                "01001020100,Alabama,Autauga County,Autauga County,0,\n"
                "25017310100,Massachusetts,Middlesex County,Middlesex County,1,0.62\n",
            "SRAM Driving Distance Data.csv":
                "CensusTract20,State,County20,County24,DD_SRAM_LILATracts_1And10\n"
                "01001020100,Alabama,Autauga County,Autauga County,0\n"
                "25017310100,Massachusetts,Middlesex County,Middlesex County,1\n"})
        self.lram = d / "lram.zip"
        fake_zip(self.lram, {"Food Access Research Atlas.csv":
                             "CensusTract,State,County,Urban,Pop2010,LILATracts_1And10\n"
                             "1001020100,Alabama,Autauga County,1,1912,0\n"})

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_tables(self):
        g = food_access.load("sram", "general", path=self.sram)
        self.assertEqual(g["geoid"].tolist(), ["01001020100", "25017310100"])
        self.assertEqual((g["tract_vintage"].iloc[0], g["data_year"].iloc[0]), (2020, 2025))
        s = food_access.load("sram", path=self.sram)                      # default table: straight-line
        self.assertIn("SD_SRAM_LILATracts_1And10", s.columns)
        self.assertTrue(np.isnan(s.loc[0, "SD_SRAM_lapop1share"]))        # blank -> missing
        lr = food_access.load("lram", path=self.lram)
        self.assertEqual((lr["geoid"].iloc[0], lr["tract_vintage"].iloc[0]), ("01001020100", 2010))

    def test_sram_join(self):
        j = food_access.sram(path=self.sram)
        self.assertEqual(len(j), 2)
        self.assertEqual(j.set_index("geoid").loc["25017310100", ["LowIncomeTracts", "SD_SRAM_LILATracts_1And10",
                                                                "DD_SRAM_LILATracts_1And10"]].tolist(), [1, 1, 1])
        self.assertEqual(sum(c == "State" for c in j.columns), 1)


class FakeResponse:
    def __init__(self, data, url="https://api.census.gov/data/x", text=None):
        self.data, self.url, self.text = data, url, text if text is not None else "[]"

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


class FakeCensus:
    """Answers each request with the requested variables for two areas; values are invented."""

    def __init__(self):
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append(dict(params))
        get = params["get"].split(",")
        if get == ["group(B99999)"]:
            get = ["GEO_ID", "NAME", "B99999_001E", "B99999_001EA", "B99999_001M", "B99999_001MA"]
        geo = params["for"].split(":")[0]
        st = params.get("in", "state:25").split(":")[1]
        rows = [get + (["state", "county"] if geo == "county" else ["state", "county", "tract"] if geo == "tract"
                       else [geo])]
        for i, area in enumerate(["001", "017"]):
            vals = ["-666666666" if (v == "B19013_001E" and i == 1) else str(100 + i) for v in get]
            ids = [st, area] if geo == "county" else [st, area, "310100"] if geo == "tract" else [area.zfill(5)]
            rows.append(vals + ids)
        return FakeResponse(rows)


class TestAcs(unittest.TestCase):
    def test_requires_key(self):
        import os
        old = os.environ.pop("CENSUS_API_KEY", None)
        try:
            with self.assertRaises(acs.MissingKey):
                acs.fetch(level="county", session=FakeCensus())
        finally:
            if old is not None:
                os.environ["CENSUS_API_KEY"] = old

    def test_html_answer_is_an_error(self):
        class Html(FakeCensus):
            def get(self, url, params=None, timeout=None):
                return FakeResponse(None, url="https://api.census.gov/data/missing_key.html", text="<html>")
        with self.assertRaises(acs.MissingKey):
            acs.fetch(level="county", key="k", session=Html())

    def test_county_names_sentinels_geoid(self):
        s = FakeCensus()
        df = acs.fetch({"B01003_001E": "pop_total", "B19013_001E": "median_household_income"}, level="county",
                       states=["25"], key="k", session=s)
        self.assertEqual(df["geoid"].tolist(), ["25001", "25017"])
        self.assertEqual(df["pop_total"].tolist(), [100, 101])
        self.assertTrue(np.isnan(df["median_household_income"].iloc[1]))  # -666666666 -> missing
        self.assertEqual(s.calls[0]["in"], "state:25")
        self.assertEqual(s.calls[0]["key"], "k")

    def test_chunking_moe_and_groups(self):
        s = FakeCensus()
        codes = [f"B01001_{i:03d}E" for i in range(1, 50)]                  # 49 estimates + 49 MOEs = 2 chunks
        df = acs.fetch(codes, level="county", states=["25"], moe=True, groups=["B99999"], key="k", session=s)
        self.assertEqual(len(s.calls), 3)
        self.assertTrue(all(len(c["get"].split(",")) <= acs.MAX_VARS for c in s.calls))
        self.assertIn("B01001_049M", df.columns)
        self.assertIn("B99999_001E", df.columns)
        self.assertFalse(any(c.endswith(("EA", "MA")) for c in df.columns))
        self.assertEqual(len(df), 2)

    def test_tract_loops_over_states(self):
        s = FakeCensus()
        df = acs.fetch(["B01003_001E"], level="tract", states=["25", "44"], key="k", session=s)
        self.assertEqual(len(s.calls), 2)
        self.assertEqual(sorted(df["geoid"]), ["25001310100", "25017310100", "44001310100", "44017310100"])
        self.assertEqual(df["acs_year"].iloc[0], acs.LATEST)


class TestGeo(unittest.TestCase):
    def test_ct_crosswalk_skips_water_tracts(self):
        old = ["09001010101", "09001990000", "09009990000"]                # 9900.00 repeats across counties
        new = ["09190010101", "09120990000", "09170990000"]
        x = geo.ct_tract_crosswalk(old, new)
        self.assertEqual(x.values.tolist(), [["09001010101", "09190010101"]])

    def test_ct_crosswalk(self):
        old = ["09001010101", "09003500100", "25017310100"]
        new = ["09190010101", "09110500100", "25017310100"]
        x = geo.ct_tract_crosswalk(old, new)
        self.assertEqual(dict(zip(x.geoid_2020, x.geoid_2022)), {"09001010101": "09190010101",
                                                                 "09003500100": "09110500100"})
        df = geo.ct_to_2022(pd.DataFrame({"geoid": old}), x)
        self.assertEqual(df["geoid"].tolist(), new)

    def test_ct_crosswalk_refuses_unmatched(self):
        with self.assertRaises(ValueError):
            geo.ct_tract_crosswalk(["09001010101", "09001010102"], ["09190010101"])


if __name__ == "__main__":
    unittest.main()
