"""Tests for ckm_public_data.readiness. All tables here are small synthetic examples, not clinical data."""
import copy
import json
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from ckm_public_data import readiness as R


def _dictionary():
    return pd.DataFrame([
        {"variable": "seqn", "role": "id", "type": "id"},
        {"variable": "age", "role": "feature", "type": "numeric", "unit": "years", "definition": "Age at exam",
         "min": 20, "max": 80},
        {"variable": "egfr", "role": "feature", "type": "numeric", "unit": "mL/min/1.73m2",
         "definition": "CKD-EPI 2021", "min": 0, "max": 200, "cde": True, "code_system": "LOINC", "code": "98979-8",
         "derived_from": "creatinine;age"},
        {"variable": "sex", "role": "subgroup", "type": "categorical", "allowed": "Female;Male",
         "definition": "Sex"},
        {"variable": "county", "role": "geography", "type": "categorical", "cde": True, "code_system": "FIPS",
         "code": "county", "definition": "County FIPS"},
        {"variable": "kidney_abn", "role": "outcome", "type": "boolean", "definition": "eGFR<60 or ACR>=30",
         "derived_from": "egfr;acr"},
    ])


def _table(n=400, seed=1):
    rng = np.random.default_rng(seed)
    t = pd.DataFrame({"seqn": np.arange(n), "age": rng.integers(20, 81, n).astype(float),
                      "egfr": rng.normal(90, 20, n), "sex": rng.choice(["Female", "Male"], n),
                      "county": rng.choice(["25017", "25025"], n), "kidney_abn": rng.random(n) < 0.2})
    return t


class TestCheckDigits(unittest.TestCase):
    def test_loinc(self):
        for c in ["2160-0", "14682-9", "98979-8", "9318-7"]:
            self.assertTrue(R.check_code("LOINC", c)[0], c)
        for c in ["2160-1", "98979-7", "2160", "abc-0"]:
            self.assertFalse(R.check_code("LOINC", c)[0], c)

    def test_snomed(self):
        for c in ["73211009", "44054006", "38341003", "709044004"]:
            self.assertTrue(R.check_code("SNOMED CT", c)[0], c)
        for c in ["73211008", "44054007", "123"]:
            self.assertFalse(R.check_code("SNOMED CT", c)[0], c)

    def test_icd_fips_other(self):
        self.assertTrue(R.check_code("ICD-10-CM", "E11.9")[0])
        self.assertTrue(R.check_code("ICD-10-CM", "N18.31")[0])
        self.assertFalse(R.check_code("ICD-10-CM", "E1")[0])
        self.assertFalse(R.check_code("ICD-10-CM", "U07.1")[0])   # U codes are not in ICD-10-CM's letter range here
        self.assertTrue(R.check_code("FIPS", "county")[0])
        self.assertFalse(R.check_code("FIPS", "zip")[0])
        self.assertFalse(R.check_code("MadeUp", "1")[0])


class TestStatusRule(unittest.TestCase):
    def it(self, ok, strict=False, name=None):
        return R._item(name or str(np.random.rand()), ok, strict=strict)

    def test_rule(self):
        self.assertEqual(R.status_of([]), R.NOT_ASSESSED)
        self.assertEqual(R.status_of([self.it(None)]), R.NOT_ASSESSED)
        self.assertEqual(R.status_of([self.it(True)] * 3), R.READY)
        self.assertEqual(R.status_of([self.it(True)] * 9 + [self.it(False)]), R.CAVEATS)
        self.assertEqual(R.status_of([self.it(True)] * 8 + [self.it(False)] * 2), R.NOT_READY)
        self.assertEqual(R.status_of([self.it(True)] * 20 + [self.it(False, strict=True)]), R.NOT_READY)
        items = [self.it(True), self.it(False, name="pm25")]
        self.assertEqual(R.status_of(items, {"pm25": "modeled, not measured"}), R.CAVEATS)
        self.assertEqual(items[1]["known_limit"], "modeled, not measured")


class TestCompletenessQuality(unittest.TestCase):
    def test_completeness(self):
        t = _table()
        t.loc[t.index[:100], "age"] = np.nan                        # 25% missing overall: fails
        fem = t.index[t["sex"] == "Female"]
        t.loc[fem[:60], "egfr"] = np.nan                             # missing concentrated in women: gap > 10 points
        d = R.completeness(t, _dictionary(), subgroups=["sex"])
        items = {i["item"]: i for i in d["items"]}
        self.assertFalse(items["age"]["ok"])
        self.assertAlmostEqual(items["age"]["value"], 0.25)
        self.assertFalse(items["egfr"]["ok"])
        self.assertEqual(items["egfr"]["worst_subgroup"], "sex=Female")
        self.assertTrue(items["county"]["ok"])
        self.assertNotIn("seqn", items)                              # ids are not judged
        self.assertTrue(any(r["variable"] == "egfr" and r["level"] == "Female" for r in d["subgroups"]))

    def test_quality(self):
        t = _table()
        t.loc[t.index[:2], "age"] = 150                              # 2 of 400 out of range: 99.5% pass
        t.loc[t.index[2], "sex"] = "F"                               # not an allowed value
        t.loc[t.index[3:13], "egfr"] = -5                            # 10 of 400: 97.5% pass, fails
        consistency = ("egfr low implies kidney_abn", lambda x: (~(x["egfr"] < 60) | x["kidney_abn"])
                       .astype("boolean").where(x["egfr"].notna(), pd.NA))
        d = R.quality(t, _dictionary(), rules=[consistency], subgroups=["sex"])
        items = {i["item"]: i for i in d["items"]}
        self.assertTrue(items["age: range [20.0, 80.0]"]["ok"])
        self.assertEqual(items["age: range [20.0, 80.0]"]["failures"], 2)
        self.assertFalse(items["egfr: range [0.0, 200.0]"]["ok"])
        self.assertEqual(items["sex: allowed values"]["failures"], 1)
        self.assertIn("egfr low implies kidney_abn", items)
        self.assertTrue(items["sex: allowed values"]["ok"])                 # 1 of 400 fails: 99.75% pass
        self.assertFalse(items["egfr low implies kidney_abn"]["ok"])        # random synthetic outcome
        self.assertEqual(d["status"], R.NOT_READY)                          # 3 of 8 items fail


class TestInteropRepresentation(unittest.TestCase):
    def test_interoperability(self):
        d = R.interoperability(_dictionary(), _table())
        self.assertEqual(d["status"], R.READY)
        dd = _dictionary()
        dd.loc[dd["variable"] == "egfr", "code"] = "98979-7"
        t = _table()
        t.loc[0, "county"] = "2501"
        d = R.interoperability(dd, t)
        self.assertEqual(d["summary"]["mapped_share"], 0.0)
        self.assertEqual(d["status"], R.NOT_READY)

    def test_schare_ccde(self):
        self.assertTrue(R.check_ccde("rGEh0ckdmr", "Female [C16576]; Male [C20197]")[0])
        self.assertTrue(R.check_ccde("hbgYw7HPpXW", "High cholesterol [C369 : C25227]")[0])
        self.assertFalse(R.check_ccde("notAnId", "")[0])
        self.assertFalse(R.check_ccde("rGEh0ckdmr", "Female")[0])          # value without its NCI code
        self.assertFalse(R.check_ccde("", "")[0])
        self.assertTrue(R.check_code("SCHARE CDE", "LakF0YkywC")[0])
        self.assertFalse(R.check_code("SCHARE CDE", "LakF0Ykyw")[0])
        self.assertEqual(len(R.SCHARE_CCDES), 28)

        dd = _dictionary()
        dd.loc[dd["variable"] == "sex", ["cde", "ccde", "ccde_value", "ccde_match"]] = \
            [True, "rGEh0ckdmr", "Female [C16576]; Male [C20197]", "exact"]
        d = R.interoperability(dd, _table())
        self.assertEqual(d["status"], R.READY)
        self.assertEqual((d["summary"]["schare_ccdes"], d["summary"]["schare_ccde_exact"]), (1, 1))

        dd.loc[dd["variable"] == "sex", ["ccde_match", "ccde_note"]] = ["partial", "sex, not sex at birth"]
        d = R.interoperability(dd, _table())
        self.assertEqual(d["status"], R.CAVEATS)                            # partial mapping: a caveat, not a pass
        self.assertIn("sex, not sex at birth", {i["item"]: i for i in d["items"]}["sex"]["detail"])

        dd.loc[dd["variable"] == "egfr", ["ccde"]] = ["notAnId"]           # standard code passes, CCDE id does not
        d = R.interoperability(dd, _table())
        self.assertFalse({i["item"]: i for i in d["items"]}["egfr"]["ok"])

        with self.assertRaises(ValueError):
            R.load_dictionary(dd.assign(ccde_match="close"))

    def test_not_assessed_without_cdes(self):
        dd = _dictionary().assign(cde=False)
        self.assertEqual(R.interoperability(dd)["status"], R.NOT_ASSESSED)

    def test_representation(self):
        t = pd.DataFrame({"g": ["a"] * 60 + ["b"] * 40, "w": [1.0] * 100})
        d = R.representation(t, "g", "w", {"a": 0.59, "b": 0.41})
        self.assertEqual(d["status"], R.READY)
        d = R.representation(t, "g", "w", {"a": 0.50, "b": 0.50})
        self.assertEqual(d["status"], R.NOT_READY)
        self.assertAlmostEqual(d["items"][0]["gap"], 0.10)


class TestBias(unittest.TestCase):
    def test_one_failing_subgroup_is_not_ready(self):
        # synthetic: risk separates outcomes in 19 groups and is noise in one, so 95% of the items pass
        rng = np.random.default_rng(1)
        y = np.tile(np.repeat([0.0, 1.0], 1000), 20)
        g = np.repeat([f"g{i:02}" for i in range(20)], 2000)
        lp = np.where(g == "g00", 0.0, 1.0) * (y * 2 - 1) + rng.normal(0, 1.4, len(y))
        d = R.bias(y, 1 / (1 + np.exp(-lp)), pd.DataFrame({"g": g}), threshold=0.5)
        self.assertEqual([i["item"] for i in d["items"] if i["ok"] is False], ["g=g00"])
        self.assertEqual(d["status"], R.NOT_READY)
        old = {**R.THRESHOLDS, "bias": {**R.THRESHOLDS["bias"], "subgroup_failure_is_strict": False}}
        self.assertEqual(R.bias(y, 1 / (1 + np.exp(-lp)), pd.DataFrame({"g": g}), 0.5, thresholds=old)["status"], R.CAVEATS)

    def test_auc_matches_pairwise(self):
        rng = np.random.default_rng(3)
        y = rng.random(60) < 0.4
        s = np.round(rng.random(60), 1)                              # ties on purpose
        w = rng.random(60) + 0.5
        num = den = 0.0
        for i in np.where(y)[0]:
            for j in np.where(~y)[0]:
                num += w[i] * w[j] * (1.0 if s[i] > s[j] else 0.5 if s[i] == s[j] else 0.0)
                den += w[i] * w[j]
        self.assertAlmostEqual(R.weighted_auc(y, s, w), num / den, places=12)

    def test_calibration_slope(self):
        rng = np.random.default_rng(4)
        p = expit(rng.normal(-1, 1, 200_000))
        y = rng.random(p.size) < p
        self.assertAlmostEqual(R.calibration_slope(y, p), 1.0, delta=0.03)
        self.assertAlmostEqual(R.calibration_slope(y, expit(2 * logit(p))), 0.5, delta=0.02)

    def test_subgroup_failure_found(self):
        rng = np.random.default_rng(5)
        n = 20_000
        grp = rng.choice(["young", "old"], n)
        x = rng.normal(0, 1, n)
        true_p = expit(-1 + np.where(grp == "young", 2.0, 0.2) * x)  # the score carries little signal in "old"
        y = rng.random(n) < true_p
        risk = expit(-1 + 2.0 * x)
        d = R.bias(y, risk, pd.DataFrame({"age": grp}), threshold=0.5)
        items = {i["item"]: i for i in d["items"]}
        self.assertTrue(items["age=young"]["ok"])
        self.assertFalse(items["age=old"]["ok"])
        self.assertEqual(d["status"], R.NOT_READY)
        share = d["summary"]["share_population_acceptable"]["age"]
        self.assertAlmostEqual(share, float((grp == "young").mean()), places=6)
        lo, hi = items["age=old"]["tpr_difference"][1:]
        self.assertLess(lo, hi)

    def test_small_groups_not_judged(self):
        y = np.array([0, 1] * 20)
        d = R.bias(y, np.linspace(0.1, 0.9, 40), pd.DataFrame({"g": ["a"] * 40}), threshold=0.5)
        self.assertIsNone(d["items"][0]["ok"])
        self.assertEqual(d["status"], R.NOT_ASSESSED)


class TestFeatureUsability(unittest.TestCase):
    def test_documentation_and_leakage(self):
        dd = _dictionary()
        d = R.feature_usability(dd)
        self.assertEqual(d["status"], R.READY)
        dd = pd.concat([dd, pd.DataFrame([{"variable": "ckd_flag", "role": "feature", "type": "boolean",
                                           "definition": "copy of the outcome", "derived_from": "kidney_abn"}])])
        d = R.feature_usability(dd)
        self.assertEqual(d["status"], R.NOT_READY)
        self.assertTrue(any(i.get("strict") for i in d["items"] if i["ok"] is False))

    def test_input_of_outcome_is_not_leakage(self):
        items = R.feature_usability(_dictionary())["items"]
        self.assertFalse(any("not derived from" in i["item"] for i in items))   # age feeds eGFR; that is allowed

    def test_empirical_separation(self):
        t = _table()
        t["egfr"] = np.where(t["kidney_abn"], 40.0, 95.0)
        d = R.feature_usability(_dictionary(), t)
        self.assertTrue(any("separates" in i["item"] and i["ok"] is False for i in d["items"]))


class TestMetadataProvenanceRepro(unittest.TestCase):
    CROISSANT = {"@context": {"@vocab": "https://schema.org/"}, "@type": "sc:Dataset",
                 "conformsTo": ["http://mlcommons.org/croissant/1.0", "http://mlcommons.org/croissant/RAI/1.0"],
                 "name": "ckm-demo", "description": "synthetic demo", "license": "https://spdx.org/licenses/MIT",
                 "url": "https://github.com/DBbun/ckm-public-data", "creator": {"@type": "Organization",
                                                                                "name": "DBbun LLC"},
                 "datePublished": "2026-12-20",
                 "distribution": [{"@type": "cr:FileObject", "name": "t.parquet", "sha256": "0" * 64}],
                 **{k: "described" for k in R.RAI_FIELDS}}

    def test_metadata(self):
        d = R.metadata(self.CROISSANT, run_validator=False)
        self.assertEqual(d["status"], R.READY)
        m = copy.deepcopy(self.CROISSANT)
        del m["license"], m["rai:dataBiases"]
        d = R.metadata(m, run_validator=False)
        failed = {i["item"] for i in d["items"] if i["ok"] is False}
        self.assertEqual(failed, {"croissant license", "rai:dataBiases"})

    def test_provenance(self):
        rec = R.provenance_record("nhanes_adults", [{"url": "https://wwwn.cdc.gov/x.xpt", "sha256": "a" * 64}],
                                  "0d05119", {"cycle": "2021-2023"})
        self.assertIn("wasGeneratedBy", rec["prov"])
        d = R.provenance({"nhanes_adults": rec}, tables=["nhanes_adults", "places_county"])
        self.assertEqual([i["ok"] for i in d["items"]], [True, False])
        bad = R.provenance_record("t", [{"url": "u", "sha256": "short"}], "abc")
        self.assertFalse(R.provenance({"t": bad})["items"][0]["ok"])

    def test_reproducibility(self):
        t = _table()
        ref = R.table_checksum(t)
        shuffled = t.sample(frac=1, random_state=0)[list(reversed(t.columns))]
        self.assertEqual(R.table_checksum(shuffled), ref)
        self.assertEqual(R.reproducibility({"t": shuffled}, {"t": ref})["status"], R.READY)
        changed = t.copy()
        changed.loc[0, "egfr"] += 0.001
        d = R.reproducibility({"t": changed}, {"t": ref})
        self.assertEqual(d["status"], R.NOT_READY)


class TestScorecard(unittest.TestCase):
    def test_assemble_and_serialize(self):
        t = _table()
        res = {"completeness": R.completeness(t, _dictionary(), ["sex"]),
               "fitness_for_purpose": R.fitness_for_purpose([
                   {"task": "small-area", "metric": "correlation", "value": 0.85, "op": ">=", "target": 0.8},
                   {"task": "small-area", "metric": "mae_pp", "value": None, "op": "<", "target": 1.5}])}
        card = R.scorecard("demo (synthetic)", "0.0.1", res)
        self.assertEqual(set(card["statuses"]), set(R.DIMENSION_LABELS.values()))
        self.assertEqual(card["statuses"]["Bias"], R.NOT_ASSESSED)
        self.assertEqual(card["statuses"]["Fitness for purpose"], R.READY)
        self.assertFalse(card["thresholds_modified"])
        back = json.loads(R.to_json(card))
        self.assertEqual(back["thresholds_hash"], R.thresholds_hash())
        md = R.summary_markdown(card)
        for label in R.DIMENSION_LABELS.values():
            self.assertIn(f"| {label} |", md)

    def test_modified_thresholds_flagged(self):
        th = copy.deepcopy(R.THRESHOLDS)
        th["completeness"]["max_missing"] = 0.5
        self.assertTrue(R.scorecard("d", "r", {}, thresholds=th)["thresholds_modified"])

    def test_small_area_agreement(self):
        e = pd.Series([10.0, 12.0, 9.0, 15.0], index=list("abcd"))
        r = pd.Series([11.0, 12.5, 9.5, 14.0, 7.0], index=list("abcde"))
        out = R.small_area_agreement(e, r)
        self.assertEqual(out["n_areas"], 4)
        self.assertAlmostEqual(out["mae"], 0.75)


if __name__ == "__main__":
    unittest.main()
