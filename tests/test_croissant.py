"""Tests for ckm_public_data.croissant. The table is a small synthetic example, not clinical data."""
import importlib.util
import os
import tempfile
import unittest

import pandas as pd

from ckm_public_data import croissant as C
from ckm_public_data import readiness as R

DICTIONARY = pd.DataFrame([
    {"variable": "id", "role": "id", "type": "id", "definition": "Record number"},
    {"variable": "egfr", "type": "numeric", "unit": "mL/min/1.73m2", "definition": "eGFR", "cde": True,
     "code_system": "LOINC", "code": "98979-8"},
    {"variable": "sex", "type": "categorical", "allowed": "Female;Male", "definition": "Sex", "cde": True,
     "ccde": "rGEh0ckdmr", "ccde_match": "partial", "ccde_note": "sex, not sex at birth"},
    {"variable": "smoker", "type": "boolean", "definition": "Current smoker"},
])
TABLE = pd.DataFrame({"id": ["1", "2", "3"], "egfr": [90.5, None, 55.0], "sex": ["Female", "Male", "Female"],
                      "smoker": [True, False, None]})
PROPS = {"url": "https://github.com/DBbun/ckm-public-data", "creator": {"@type": "sc:Organization", "name": "DBbun LLC"},
         "license": "https://spdx.org/licenses/MIT", "datePublished": "2026-12-20", "version": "0.1.0"}


class TestCroissant(unittest.TestCase):
    def record(self, folder, **props):
        path = os.path.join(folder, "t.csv")
        TABLE.to_csv(path, index=False)
        return C.build("demo", "Synthetic demo", DICTIONARY, "t.csv", R.file_sha256(path),
                       [{"name": "SRC", "url": "https://example.org/a.xpt", "sha256": "0" * 64}],
                       {k: "described" for k in R.RAI_FIELDS}, {**PROPS, **props})

    def test_build_scores_ready(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.record(d)
        self.assertEqual(R.metadata(r, run_validator=False)["status"], R.READY)
        f = {x["name"]: x for x in r["recordSet"][0]["field"]}
        self.assertEqual(f["records/smoker"]["dataType"], "sc:Boolean")
        self.assertIn("LOINC 98979-8", f["records/egfr"]["description"])
        self.assertIn("rGEh0ckdmr (partial: sex, not sex at birth)", f["records/sex"]["description"])

    def test_unknown_values_are_left_out(self):
        with tempfile.TemporaryDirectory() as d:
            r = self.record(d, datePublished=None, license="")
        self.assertNotIn("datePublished", r)
        limits = {"croissant datePublished": "not released", "croissant license": "not decided"}
        self.assertEqual(R.metadata(r, run_validator=False, known_limits=limits)["status"], R.CAVEATS)
        with self.assertRaises(ValueError):
            C.build("x", "x", DICTIONARY, "t.csv", "0" * 64, rai={"rai:madeUp": "x"})

    @unittest.skipUnless(importlib.util.find_spec("mlcroissant"), "mlcroissant not installed")
    def test_validator_and_records(self):
        import mlcroissant
        with tempfile.TemporaryDirectory() as d:
            r = self.record(d)
            res = R.metadata(r)
            self.assertTrue({i["item"]: i for i in res["items"]}["mlcroissant validator"]["ok"], res["items"][-1])
            C.to_file(r, os.path.join(d, "croissant.json"))
            rows = list(mlcroissant.Dataset(os.path.join(d, "croissant.json")).records("records"))
        self.assertEqual(len(rows), 3)


if __name__ == "__main__":
    unittest.main()
