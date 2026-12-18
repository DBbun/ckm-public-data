"""Tests for ckm_public_data.hrsa on SYNTHETIC rows (invented; not HRSA data, not evidence). No network access.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ckm_public_data import hrsa

HEADER = ("HPSA Name,HPSA ID,Designation Type,HPSA Score,HPSA Status,HPSA Component Type Description,"
          "HPSA Geography Identification Number,State and County Federal Information Processing Standard Code,"
          "HPSA Population Type,HPSA Designation Population,Rural Status,Extra Column\n")
ROWS = [
    "A,1,HPSA Geographic,18,Designated,Single County,,01001,Geographic Population,5000,Rural,x",
    "B,2,HPSA Population,12,Designated,Census Tract,01003010100,01003,Low Income Population HPSA,900,Non-Rural,x",
    "B,2,HPSA Population,12,Designated,Census Tract,01003010200,01003,Low Income Population HPSA,900,Non-Rural,x",
    "C,3,HPSA Geographic High Needs,21,Designated,Census Tract,01003010200,01003,Geographic Population,700,Rural,x",
    "D,4,Rural Health Clinic,15,Designated,Unknown,,01005,Unknown,300,Rural,x",
    "E,5,HPSA Geographic,25,Withdrawn,Single County,,01007,Geographic Population,100,Rural,x",
    "F,6,Federally Qualified Health Center,13,Designated,Unknown,,XXXXX,Unknown,1000,Unknown,x",
]


class TestHrsa(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / hrsa.FILE
        self.path.write_text(HEADER + "\n".join(ROWS) + "\n", encoding="utf-8")

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_keeps_designated_and_maps_kinds(self):
        df = hrsa.load(path=self.path)
        self.assertNotIn("5", df["hpsa_id"].tolist())                       # withdrawn row dropped
        self.assertEqual(len(hrsa.load(path=self.path, designated_only=False)), 7)
        kinds = dict(zip(df["hpsa_id"], df["area_kind"]))
        self.assertEqual(kinds["1"], "geographic")
        self.assertEqual(kinds["3"], "geographic_high_needs")
        self.assertEqual(kinds["2"], "population")
        self.assertTrue(pd.isna(kinds["4"]))                                # facility: not an area
        self.assertTrue(df.loc[df.hpsa_id == "6", "county_geoid"].isna().all())   # XXXXX -> missing
        self.assertNotIn("Extra Column", df.columns)

    def test_tract_summary(self):
        t = hrsa.tract_summary(hrsa.load(path=self.path)).set_index("geoid")
        self.assertEqual(sorted(t.index), ["01003010100", "01003010200"])
        self.assertFalse(t.loc["01003010100", "hpsa_geographic"])
        self.assertTrue(t.loc["01003010200", "hpsa_geographic"])             # high-needs geographic covers it
        self.assertTrue(t.loc["01003010200", "hpsa_population_group"])
        self.assertEqual(t.loc["01003010200", "hpsa_max_score"], 21)

    def test_county_summary_and_merge(self):
        s = hrsa.county_summary(hrsa.load(path=self.path))
        counties = pd.DataFrame({"geoid": ["01001", "01003", "01005", "01007"]})
        m = hrsa.merge_counties(counties, s).set_index("geoid")
        self.assertTrue(m.loc["01001", "hpsa_whole_county"])
        self.assertFalse(m.loc["01003", "hpsa_whole_county"])
        self.assertTrue(m.loc["01003", "hpsa_any_area"])
        self.assertEqual(m.loc["01003", "hpsa_tracts"], 2)
        self.assertEqual(m.loc["01003", "hpsa_max_score"], 21)
        for g in ("01005", "01007"):                                         # facility only; withdrawn only
            self.assertFalse(m.loc[g, "hpsa_any_area"])
            self.assertEqual(m.loc[g, "hpsa_tracts"], 0)
            self.assertTrue(np.isnan(m.loc[g, "hpsa_max_score"]))


if __name__ == "__main__":
    unittest.main()
