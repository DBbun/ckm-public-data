"""Tests for ckm_public_data.sahie on SYNTHETIC rows (invented; not Census data, not evidence). No network access.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import tempfile
import unittest
import zipfile
from pathlib import Path

from ckm_public_data import sahie

PREAMBLE = "Filename:  sahie_2099.csv\n  Description: synthetic test file\n    year, ...\n \n"
HEADER = ("year,version,statefips,countyfips,geocat,agecat,racecat,sexcat,iprcat,NIPR,nipr_moe,NUI,nui_moe,NIC,"
          "nic_moe,PCTUI,pctui_moe,PCTIC,pctic_moe,PCTELIG,pctelig_moe,PCTLIIC,pctliic_moe,state_name,county_name,\n")


def row(state, county, geocat, age, race, sex, ipr, pct, moe):
    return (f"2099,        ,{state},{county},{geocat},{age},{race},{sex},{ipr}, 1000, 0, 100, 0, 900, 0,"
            f" {pct}, {moe}, 90.0, 0.1, 10.0, 0.1, 90.0, 0.1,Statename   ,County   ,")


ROWS = [
    row("01", "000", 40, 1, 0, 0, 0, 12.0, 0.3),        # state row: excluded from county table
    row("01", "001", 50, 1, 0, 0, 0, 10.5, 1.2),
    row("01", "001", 50, 1, 0, 0, 3, 20.1, 3.4),
    row("01", "001", 50, 0, 0, 0, 0, 9.0, 1.0),
    row("01", "001", 50, 1, 0, 1, 0, 13.0, 1.9),        # male only: excluded
    row("15", "005", 50, 1, 0, 0, 0, 0.0, 0.0),         # Kalawao: excluded
    row("02", "013", 50, 1, 0, 0, 0, 25.0, 4.0),        # no <=138% row: missing value
]


class TestSahie(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.text = PREAMBLE + HEADER + "\n".join(ROWS) + "\n"

    def tearDown(self):
        self.tmp.cleanup()

    def test_reads_past_preamble_and_builds_geoid(self):
        df = sahie.read_text(self.text)
        self.assertEqual(len(df), len(ROWS))
        self.assertEqual(df["geoid"].iloc[1], "01001")
        self.assertEqual(df["state_name"].iloc[0], "Statename")
        self.assertAlmostEqual(df["PCTUI"].iloc[2], 20.1)

    def test_county_table(self):
        t = sahie.county_table(sahie.read_text(self.text)).set_index("geoid")
        self.assertEqual(sorted(t.index), ["01001", "02013"])
        self.assertAlmostEqual(t.loc["01001", "uninsured_18_64"], 10.5)
        self.assertAlmostEqual(t.loc["01001", "uninsured_18_64_le138"], 20.1)
        self.assertAlmostEqual(t.loc["01001", "uninsured_18_64_le138_moe90"], 3.4)
        self.assertAlmostEqual(t.loc["01001", "uninsured_under65"], 9.0)
        self.assertTrue(t["uninsured_18_64_le138"].isna()["02013"])

    def test_load_from_zip(self):
        p = Path(self.tmp.name) / "sahie-2099-csv.zip"
        with zipfile.ZipFile(p, "w") as z:
            z.writestr("sahie_2099.csv", self.text)
        self.assertEqual(len(sahie.load(path=p)), len(ROWS))


if __name__ == "__main__":
    unittest.main()
