"""Tests for ckm_public_data.nhanes (derive, load, files) on SYNTHETIC rows (invented to exercise each rule; not NHANES
data, not evidence). Run from the repository root:  python -m pytest -q

Adapted from DBbun/kidneyx-nhanes (tests/test_cohort.py, commit e57f484bf414) on 2026-12-16: the derivation tests carry
over; the KidneyX eligibility-flow test stayed there. New tests cover KDIGO categories, liver, FLI, food security,
optional components, file availability and LOINC classification.

AI disclosure: written by Claude Code (Anthropic), models claude-sonnet-5-5 (original) and claude-opus-5-5 (port).
"""
import math
import unittest

import numpy as np
import pandas as pd

from ckm_public_data import loinc
from ckm_public_data.nhanes import derive, files, load

NAN = np.nan


def base_row(cycle="2017-2020", **over):
    """A healthy 50-year-old man with no risk factors; override fields per test."""
    r = dict(SEQN=1, RIDAGEYR=50, RIAGENDR=1, RIDEXPRG=NAN, RIDRETH3=3, INDFMPIR=2.0, DMDEDUC2=4, HIQ011=1,
             SDMVSTRA=1, SDMVPSU=1, LBXSCR=0.9, URDACT=10.0, URXUMA=10.0, URXUCR=100.0, LBXGH=5.2,
             KIQ022=2, KIQ025=NAN, DIQ010=2, DIQ050=NAN, DIQ070=NAN,
             BPQ020=2, BPQ040A=NAN, BPQ050A=NAN, BPQ150=NAN,
             BMXBMI=24.0, BMXWAIST=90.0, SMQ020=2, SMQ040=NAN,
             WTMEC2YR=1000.0, WTMECPRP=1000.0, WTPH2YR=1000.0)
    for c in "BCDEF":
        r[f"MCQ160{c}"] = 2
    if files.BP_FILE[cycle] == "BPX":
        for i in (1, 2, 3, 4):
            r[f"BPXSY{i}"] = 115.0 if i < 4 else NAN
            r[f"BPXDI{i}"] = 70.0 if i < 4 else NAN
    else:
        for i in (1, 2, 3):
            r[f"BPXOSY{i}"] = 115.0
            r[f"BPXODI{i}"] = 70.0
    r.update(over)
    return r


def frame(rows):
    df = pd.DataFrame(rows)
    df["SEQN"] = range(1, len(df) + 1)
    return df


class TestDerive(unittest.TestCase):
    def d(self, cycle="2017-2020", **over):
        return derive.derive(frame([base_row(cycle, **over)]), cycle).iloc[0]

    def test_healthy_adult(self):
        r = self.d()
        self.assertFalse(bool(r.ckm_risk))
        self.assertFalse(bool(r.kidney_abn))
        self.assertEqual((r.gfr_cat, r.acr_cat), ("G1", "A1"))

    def test_acr_threshold(self):
        self.assertTrue(bool(self.d(URDACT=30.0).kidney_abn))
        self.assertFalse(bool(self.d(URDACT=29.9).kidney_abn))

    def test_kdigo_categories(self):
        cats = derive.kdigo_gfr([95, 90, 89.9, 60, 59.9, 45, 44.9, 30, 29.9, 15, 14.9]).astype(str).tolist()
        self.assertEqual(cats, ["G1", "G1", "G2", "G2", "G3a", "G3a", "G3b", "G3b", "G4", "G4", "G5"])
        self.assertEqual(list(derive.kdigo_acr([29.9, 30, 300, 300.1])), ["A1", "A2", "A2", "A3"])
        self.assertTrue(pd.isna(list(derive.kdigo_acr([NAN]))[0]))
        r = self.d(LBXSCR=2.0, URDACT=350.0)
        self.assertEqual(r.acr_cat, "A3")
        self.assertIn(r.gfr_cat, ("G3b", "G4"))

    def test_ckd_awareness_and_dialysis(self):
        self.assertFalse(bool(self.d(KIQ022=2).ckd_aware))
        self.assertTrue(pd.isna(self.d(KIQ022=9).ckd_aware))
        self.assertFalse(bool(self.d().dialysis_past_year))      # skipped follow-up = no
        self.assertTrue(bool(self.d(KIQ025=1).dialysis_past_year))

    def test_diabetes_rules(self):
        self.assertTrue(bool(self.d(DIQ010=1).diabetes))
        self.assertTrue(bool(self.d(LBXGH=6.5).diabetes))
        self.assertTrue(bool(self.d(DIQ070=1).diabetes))
        self.assertFalse(bool(self.d(DIQ010=3).diabetes))  # borderline is not diabetes by itself
        self.assertFalse(bool(self.d(DIQ010=2).diabetes))  # skipped follow-ups count as no

    def test_refused_diabetes_answer_is_missing_unless_other_evidence(self):
        self.assertTrue(pd.isna(self.d(DIQ010=9).diabetes))
        self.assertTrue(bool(self.d(DIQ010=9, LBXGH=7.0).diabetes))

    def test_bp_excludes_first_reading(self):
        r = self.d(BPXOSY1=170.0, BPXOSY2=120.0, BPXOSY3=118.0)
        self.assertAlmostEqual(r.sbp_mean, 119.0)
        self.assertFalse(bool(r.bp_single_reading))
        self.assertFalse(bool(r.hypertension))

    def test_bp_auscultatory_uses_up_to_four_readings(self):
        r = self.d("2015-2016", BPXSY1=150.0, BPXSY2=120.0, BPXSY3=126.0, BPXSY4=132.0)
        self.assertAlmostEqual(r.sbp_mean, 126.0)

    def test_single_reading_is_used_and_flagged(self):
        r = self.d(BPXOSY1=135.0, BPXOSY2=NAN, BPXOSY3=NAN)
        self.assertAlmostEqual(r.sbp_mean, 135.0)
        self.assertTrue(bool(r.bp_single_reading))
        self.assertTrue(bool(r.hypertension))

    def test_first_reading_only_option(self):
        row = base_row(BPXOSY1=170.0, BPXOSY2=120.0, BPXOSY3=118.0)
        r = derive.derive(frame([row]), "2017-2020", bp_first_only=True).iloc[0]
        self.assertAlmostEqual(r.sbp_mean, 170.0)
        self.assertTrue(bool(r.hypertension))

    def test_diastolic_zero_option(self):
        row = base_row("2015-2016", BPXDI2=0.0, BPXDI3=84.0, BPXDI4=NAN)
        default = derive.derive(frame([row]), "2015-2016").iloc[0]
        self.assertAlmostEqual(default.dbp_mean, 84.0)
        self.assertTrue(bool(default.hypertension))
        alt = derive.derive(frame([row]), "2015-2016", dbp_zero_missing=False).iloc[0]
        self.assertAlmostEqual(alt.dbp_mean, 42.0)
        self.assertFalse(bool(alt.hypertension))

    def test_all_diastolic_readings_zero(self):
        row = base_row("2015-2016", BPXDI1=0.0, BPXDI2=0.0, BPXDI3=0.0, BPXDI4=NAN)
        r = derive.derive(frame([row]), "2015-2016").iloc[0]
        self.assertTrue(pd.isna(r.dbp_mean))
        self.assertFalse(pd.isna(r.sbp_mean))

    def test_hypertension_by_diastolic_threshold(self):
        self.assertTrue(bool(self.d(BPXODI2=82.0, BPXODI3=80.0).hypertension))

    def test_bp_medication_variables_by_cycle(self):
        self.assertTrue(bool(self.d("2017-2020", BPQ040A=1).hypertension))
        self.assertTrue(bool(self.d("2021-2023", BPQ150=1).hypertension))
        self.assertFalse(bool(self.d("2021-2023", BPQ040A=1).hypertension))  # old variable ignored in 2021-2023

    def test_kleene_logic_for_ckm_risk(self):
        self.assertTrue(bool(self.d(DIQ010=9, BMXBMI=32.0).ckm_risk))
        self.assertTrue(pd.isna(self.d(DIQ010=9).ckm_risk))

    def test_cvd_and_obesity(self):
        self.assertTrue(bool(self.d(MCQ160E=1).cvd))
        self.assertTrue(bool(self.d(BMXBMI=30.0).obesity))
        self.assertFalse(bool(self.d(BMXBMI=29.9).obesity))

    def test_smoking(self):
        self.assertTrue(bool(self.d(SMQ020=1, SMQ040=1).smoker_current))
        self.assertFalse(bool(self.d(SMQ020=1, SMQ040=3).smoker_current))
        self.assertFalse(bool(self.d(SMQ020=2).smoker_current))

    def test_weights_by_cycle(self):
        self.assertEqual(self.d("2013-2014", WTMEC2YR=5.0).wt_mec, 5.0)
        self.assertEqual(self.d("2017-2020", WTMECPRP=7.0).wt_mec, 7.0)
        r = self.d("2021-2023", WTPH2YR=9.0, WTMEC2YR=4.0)
        self.assertEqual((r.wt_lab, r.wt_mec), (9.0, 4.0))

    def test_subgroups(self):
        r = self.d(RIAGENDR=2, RIDAGEYR=62, RIDRETH3=4, INDFMPIR=1.0, DMDEDUC2=2, HIQ011=2)
        self.assertEqual((r.sex, str(r.age_band), r.race_eth, str(r.income_band), r.education),
                         ("Female", "60+", "NH Black", "<1.3", "<HS"))
        self.assertFalse(bool(r.insured))

    def test_acr_bridging(self):
        # albumin 60 ug/mL (new method) -> -1.643 + 1.189 * 60 = 69.697 mg/L; creatinine 100 mg/dL -> ACR 69.697 mg/g
        self.assertAlmostEqual(derive.acr_bridged(60.0, 100.0), 69.697, places=3)
        self.assertAlmostEqual(self.d("2021-2023", URXUMA=60.0, URXUCR=100.0).acr_bridged, 69.697, places=3)

    def test_acr_bridging_never_negative(self):
        # albumin 1.0 -> -0.454 mg/L before the floor; 2.0 -> 0.735 mg/L, ACR 0.735 mg/g
        self.assertEqual(self.d("2021-2023", URXUMA=1.0, URXUCR=100.0).acr_bridged, 0.0)
        self.assertAlmostEqual(self.d("2021-2023", URXUMA=2.0, URXUCR=100.0).acr_bridged, 0.735, places=3)
        self.assertTrue(pd.isna(self.d("2021-2023", URXUMA=NAN, URXUCR=100.0).acr_bridged))

    # ----- added in the port -----
    def test_optional_components_absent(self):
        r = self.d()
        for col in ("food_insecure", "cap_median", "fli", "phq9_total"):
            self.assertNotIn(col, r.index)

    def test_food_security(self):
        self.assertTrue(bool(self.d(FSDAD=3).food_insecure))
        self.assertTrue(bool(self.d(FSDAD=4).food_insecure))
        self.assertFalse(bool(self.d(FSDAD=2).food_insecure))
        self.assertEqual(self.d(FSDAD=1).food_security, "full")
        self.assertTrue(pd.isna(self.d(FSDAD=NAN).food_insecure))

    def test_phq9(self):
        def d(*items):
            return self.d(**{c: v for c, v in zip(derive.PHQ9_ITEMS, items)})
        r = d(1, 1, 1, 1, 1, 1, 1, 1, 1)
        self.assertEqual(r.phq9_total, 9)
        self.assertFalse(bool(r.depressive_symptoms))
        r = d(2, 1, 1, 1, 1, 1, 1, 1, 1)
        self.assertEqual(r.phq9_total, 10)
        self.assertTrue(bool(r.depressive_symptoms))
        # one item missing (or refused / don't know): no total; yes/no only if the other items settle it
        for miss in (NAN, 7, 9):
            r = d(0, 0, 0, 0, 0, 0, 0, 0, miss)
            self.assertTrue(np.isnan(r.phq9_total))
            self.assertFalse(bool(r.depressive_symptoms))                      # at most 3
            self.assertTrue(bool(d(3, 3, 3, 1, 0, 0, 0, 0, miss).depressive_symptoms))  # already 10
            self.assertTrue(pd.isna(d(3, 3, 2, 0, 0, 0, 0, 0, miss).depressive_symptoms))   # 8 to 11
        self.assertTrue(pd.isna(d(*[NAN] * 9).depressive_symptoms))

    def test_liver_values_only_when_exam_complete(self):
        r = self.d(LUAXSTAT=1, LUXCAPM=290.0, LUXSMED=6.1, LUXSIQRM=0.2)
        self.assertEqual((r.cap_median, r.lsm_median, r.lsm_iqr_ratio), (290.0, 6.1, 0.2))
        r = self.d(LUAXSTAT=2, LUXCAPM=290.0, LUXSMED=6.1, LUXSIQRM=0.2)
        self.assertTrue(np.isnan(r.cap_median))

    def test_fatty_liver_index(self):
        tg, bmi, ggt, waist = 150.0, 30.0, 40.0, 100.0
        y = 0.953 * math.log(tg) + 0.139 * bmi + 0.718 * math.log(ggt) + 0.053 * waist - 15.745
        want = 100 * math.exp(y) / (1 + math.exp(y))
        self.assertAlmostEqual(derive.fatty_liver_index(tg, bmi, ggt, waist), want, places=9)
        r = self.d(LBXSTR=tg, BMXBMI=bmi, LBXSGTSI=ggt, BMXWAIST=waist)
        self.assertAlmostEqual(r.fli, want, places=9)
        self.assertTrue(np.isnan(derive.fatty_liver_index(0.0, bmi, ggt, waist)))
        self.assertTrue(np.isnan(derive.fatty_liver_index(tg, NAN, ggt, waist)))
        lo, hi = derive.fatty_liver_index([50.0, 400.0], [20.0, 40.0], [10.0, 200.0], [70.0, 130.0])
        self.assertLess(lo, 30)     # lean, normal labs: low score
        self.assertGreater(hi, 60)  # high on every input: high score


class TestLoad(unittest.TestCase):
    def test_fix_tiny_zeros(self):
        df = pd.DataFrame({"a": [5.397605346934028e-79, 1.0, 0.0, NAN], "b": ["x", "y", "z", "w"]})
        out = load.fix_tiny_zeros(df.copy())
        self.assertEqual(out["a"].iloc[0], 0.0)
        self.assertEqual(out["a"].iloc[1], 1.0)
        self.assertTrue(np.isnan(out["a"].iloc[3]))
        self.assertEqual(list(out["b"]), ["x", "y", "z", "w"])

    def test_long_format_refused(self):
        with self.assertRaises(ValueError):
            load.load_cycle("nowhere", "2021-2023", ["DEMO", "RXQ_RX"])


class TestFiles(unittest.TestCase):
    def test_names_and_urls(self):
        self.assertEqual(files.file_name("LUX", "2017-2020"), "P_LUX")
        self.assertEqual(files.file_name("FSQ", "2021-2023"), "FSQ_L")
        self.assertEqual(files.url("GHB", "2013-2014"),
                         "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles/GHB_H.xpt")

    def test_availability(self):
        self.assertFalse(files.available("LUX", "2015-2016"))
        self.assertTrue(files.available("LUX", "2021-2023"))
        self.assertFalse(files.available("BPXO", "2013-2014"))
        self.assertFalse(files.available("HSCRP", "2013-2014"))
        with self.assertRaises(KeyError):
            files.available("NOPE", "2013-2014")

    def test_wanted_skips_unavailable(self):
        got = {(c, comp) for c, comp, _, _ in files.wanted(["LUX", "BPX"], files.ALL_CYCLES)}
        self.assertEqual(got, {("2017-2020", "LUX"), ("2021-2023", "LUX"), ("2013-2014", "BPX"), ("2015-2016", "BPX")})


class TestLoinc(unittest.TestCase):
    def test_kinds(self):
        self.assertEqual(loinc.kind("98979-8"), "egfr")
        self.assertEqual(loinc.kind("88293-6"), "egfr_race")
        self.assertEqual(loinc.kind("2160-0"), "creatinine")
        self.assertEqual(loinc.kind("9318-7"), "acr")
        self.assertEqual(loinc.kind("UACR"), "acr")
        self.assertEqual(loinc.kind("12345-6"), "unknown_loinc")
        self.assertEqual(loinc.kind("hello"), "other")

    def test_units(self):
        self.assertEqual(loinc.acr_factor("mg/g creat"), 1.0)
        self.assertAlmostEqual(loinc.acr_factor("mg/mmol"), 8.84)
        self.assertAlmostEqual(loinc.creatinine_factor("umol/L"), 1 / 88.4)
        self.assertIsNone(loinc.acr_factor("furlongs"))


if __name__ == "__main__":
    unittest.main()
