"""Derived CKM (cardiovascular-kidney-metabolic) variables for NHANES adults, from a merged cycle frame.

Conventions (from KidneyX; see that repository's CLARIFICATIONS.md for the reasoning and checks)
  - Codes 7 (refused) and 9 (don't know) are recoded to missing.
  - Yes/no items asked of every adult (DIQ010, BPQ020, MCQ160B-F, KIQ022, HIQ011) stay missing when missing.
  - Follow-up items asked only after a screening answer (DIQ050, DIQ070, BPQ040A, BPQ050A, BPQ150, KIQ025) are treated
    as "no" when skipped (system missing) and as missing when answered 7 or 9.
  - Derived yes/no variables use pandas nullable booleans (three-valued logic: True or NA = True; False or NA = NA).
  - Mean blood pressure = mean of all readings except the first; the first reading alone only if nothing else exists
    (flagged in bp_single_reading). A diastolic reading of 0 (mercury cycles) is left out of the mean, as in
    NCHS's own average (NHANES 1999-2000 BPX documentation); if every reading is 0 the mean is missing here, where NCHS
    gives 0. dbp_zero_missing=False keeps zeros as numbers.

Kidney: CKD-EPI 2021 race-free eGFR (Inker LA et al., N Engl J Med 2021; PMID 34554658) and urine ACR, with KDIGO GFR
categories G1-G5 and albuminuria categories A1-A3 (KDIGO 2024 CKD guideline, Kidney Int 2024; PMID 38490803).
Liver (2017-2020 and 2021-2023 only): median CAP (LUXCAPM, dB/m), median liver stiffness (LUXSMED, kPa), IQR/median
ratio (LUXSIQRM) and exam status (LUAXSTAT 1 = complete). No steatosis or fibrosis cut-offs are applied here: thresholds
vary across studies and are a documented analysis choice, not a library default.
Fatty Liver Index (Bedogni G et al., BMC Gastroenterol 2006; PMID 17081293; formula checked against the paper's text
on 2026-12-16): FLI = 100 * expit(0.953 ln TG + 0.139 BMI + 0.718 ln GGT + 0.053 waist - 15.745), TG mg/dL, GGT U/L,
waist cm. Here TG is the biochemistry-panel value (LBXSTR, all participants, not necessarily fasting); the original
used fasting values, so pass fasting TG (TRIGLY: LBXTR, or LBXTLG in 2021-2023) for a closer match.
Food security: USDA adult food security category (FSDAD, 1 full, 2 marginal, 3 low, 4 very low; codes checked in the
2021-2023 codebook on 2026-12-16); food_insecure = low or very low.

Depressive symptoms: PHQ-9 total (DPQ010-DPQ090, each 0-3; Kroenke K et al., J Gen Intern Med 2001; PMID 11556941),
given only when all nine items were answered, and depressive_symptoms = total of 10 or more (Levis B et al., BMJ 2019;
PMID 30967483). When items are missing, the yes/no value is still set if the answered items already settle it. This is a
screening questionnaire about the past two weeks, not a diagnosis. Answers to single items are not derived.

Ported from DBbun/kidneyx-nhanes (kidneyx/cohort.py: recoding helpers, mean_bp, acr_bridged, derive; commit
e57f484bf414) on 2026-12-16. Changes: the KidneyX eligibility rules and outcome (unrecognized kidney abnormality,
at-risk flow table) were left in that repository; weights now come from nhanes.files; KDIGO categories, liver, FLI and
food-security variables were added; optional components are derived only when their columns are present.

AI disclosure: written by Claude Code (Anthropic), models claude-sonnet-5-5 (original) and claude-opus-5-5 (port);
PHQ-9, the diastolic-0 default and the floor of the bridged ACR (2026-12-24) added with claude-opus-5-6.
"""
import operator
from functools import reduce

import numpy as np
import pandas as pd
from scipy.special import expit

from ckm_public_data.egfr import egfr_ckdepi2021
from ckm_public_data.nhanes import files

RACE = {1: "Mexican American", 2: "Other Hispanic", 3: "NH White", 4: "NH Black", 6: "NH Asian", 7: "Other/multiracial"}
# CDC bridging equation for urine albumin (mg/L), 2021-2023 LC-MS/MS -> earlier immunoassay (backward equation)
BRIDGE_INTERCEPT, BRIDGE_SLOPE = -1.643, 1.189
FOOD_SECURITY = {1: "full", 2: "marginal", 3: "low", 4: "very low"}
PHQ9_ITEMS = [f"DPQ0{i}0" for i in range(1, 10)]
PHQ9_CUT = 10
GFR_BINS = [-np.inf, 15, 30, 45, 60, 90, np.inf]
GFR_LABELS = ["G5", "G4", "G3b", "G3a", "G2", "G1"]
ACR_LABELS = ["A1", "A2", "A3"]


# ---------- small helpers ----------
def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _boolean(index, true=None, false=None):
    out = pd.Series(pd.NA, index=index, dtype="boolean")
    if true is not None:
        out[true] = True
    if false is not None:
        out[false] = False
    return out


def yn(s):
    """1 = yes, 2 = no, anything else (7, 9, missing) = missing."""
    s = _num(s)
    return _boolean(s.index, s == 1, s == 2)


def yn_skip_false(s):
    """Follow-up item: 1 = yes; 2 or skipped (missing) = no; 7 or 9 = missing."""
    s = _num(s)
    return _boolean(s.index, s == 1, (s == 2) | s.isna())


def ge(s, threshold):
    s = _num(s)
    return _boolean(s.index, s >= threshold, s < threshold)


def any_of(*parts):
    return reduce(operator.or_, parts)


def _has(d, *cols):
    return all(c in d.columns for c in cols)


# ---------- measures ----------
def mean_bp(df, cycle, first_only=False, dbp_zero_missing=True):
    """Mean systolic and diastolic BP over readings 2.. (reading 1 only if nothing else), plus a single-reading flag.
    first_only=True uses the first reading alone. A recorded diastolic of 0 is missing unless
    dbp_zero_missing=False."""
    if files.BP_FILE[cycle] == "BPX":
        sy = [f"BPXSY{i}" for i in (1, 2, 3, 4)]
        di = [f"BPXDI{i}" for i in (1, 2, 3, 4)]
    else:
        sy = [f"BPXOSY{i}" for i in (1, 2, 3)]
        di = [f"BPXODI{i}" for i in (1, 2, 3)]
    sbp = df[sy].apply(_num)
    dbp = df[di].apply(_num)
    if dbp_zero_missing:
        dbp = dbp.mask(dbp == 0)
    if first_only:
        return sbp.iloc[:, 0], dbp.iloc[:, 0], pd.Series(False, index=df.index)
    later_s, later_d = sbp.iloc[:, 1:].mean(axis=1), dbp.iloc[:, 1:].mean(axis=1)
    sbp_m = later_s.fillna(sbp.iloc[:, 0])
    dbp_m = later_d.fillna(dbp.iloc[:, 0])
    single = later_s.isna() & sbp.iloc[:, 0].notna()
    return sbp_m, dbp_m, single


def acr_bridged(urxuma_ug_ml, urxucr_mg_dl):
    """ACR (mg/g) after CDC's backward bridging of 2021-2023 albumin to the immunoassay scale.
    URXUMA is ug/mL (= mg/L); URXUCR is mg/dL; ACR mg/g = 100 x albumin / creatinine.
    The equation has a negative intercept, so albumin below about 1.4 mg/L would come out negative: it is set to 0. A 0 means
    "very low", not "none"; add a small constant or use a category before taking a logarithm."""
    alb_old = np.maximum(BRIDGE_INTERCEPT + BRIDGE_SLOPE * _num(urxuma_ug_ml), 0)
    return 100.0 * alb_old / _num(urxucr_mg_dl)


def fatty_liver_index(tg_mg_dl, bmi, ggt_u_l, waist_cm):
    """Fatty Liver Index (0-100), Bedogni 2006. NaN if any input is missing or TG/GGT is not positive."""
    tg, bmi, ggt, waist = (np.asarray(_num(pd.Series(np.atleast_1d(x))), dtype=float) for x in
                           (tg_mg_dl, bmi, ggt_u_l, waist_cm))
    ok = (tg > 0) & (ggt > 0) & np.isfinite(bmi) & np.isfinite(waist)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = 0.953 * np.log(tg) + 0.139 * bmi + 0.718 * np.log(ggt) + 0.053 * waist - 15.745
    out = np.where(ok, 100.0 * expit(y), np.nan)
    return float(out[0]) if np.ndim(tg_mg_dl) == 0 else out


def phq9(items):
    """PHQ-9 total (missing unless all nine items are 0-3) and total >= 10 (known whenever the answered items settle it).
    Codes 7 (refused) and 9 (don't know) count as missing."""
    v = items[PHQ9_ITEMS].apply(_num)
    v = v.where(v.isin([0, 1, 2, 3]))
    low = v.sum(axis=1)                             # missing items at their minimum (0)
    high = low + 3 * v.isna().sum(axis=1)           # missing items at their maximum (3)
    return low.where(v.notna().all(axis=1)), _boolean(v.index, low >= PHQ9_CUT, high < PHQ9_CUT)


def kdigo_gfr(egfr):
    return pd.cut(_num(pd.Series(egfr)), GFR_BINS, right=False, labels=GFR_LABELS)


def kdigo_acr(acr):
    """KDIGO albuminuria category: A1 < 30, A2 30-300 (300 included), A3 > 300 mg/g."""
    a = _num(pd.Series(acr))
    cat = np.select([a < 30, a <= 300, a > 300], ACR_LABELS, default="")
    return pd.Categorical(np.where(a.isna(), None, cat), categories=ACR_LABELS)


# ---------- derived variables ----------
def derive(df, cycle, bp_first_only=False, dbp_zero_missing=True, fli_tg="LBXSTR"):
    """Add derived CKM variables to a frame from load_cycle(). Core KidneyX components must be present; FSQ, DPQ, LUX
    and the FLI inputs are derived only if their columns exist."""
    d = df.copy()
    idx = d.index
    d["age"] = _num(d["RIDAGEYR"])
    d["female"] = (_num(d["RIAGENDR"]) == 2)
    d["wt_mec"] = _num(d[files.MEC_WEIGHT[cycle]])
    d["wt_lab"] = _num(d[files.LAB_WEIGHT[cycle]]) if files.LAB_WEIGHT[cycle] in d else d["wt_mec"]

    # kidney
    d["egfr"] = egfr_ckdepi2021(_num(d["LBXSCR"]), d["age"], d["female"])
    d["acr"] = _num(d["URDACT"])
    if cycle == "2021-2023" and _has(d, "URXUMA", "URXUCR"):
        d["acr_bridged"] = acr_bridged(d["URXUMA"], d["URXUCR"])
    d["gfr_cat"] = kdigo_gfr(d["egfr"]).to_numpy()
    d["acr_cat"] = np.asarray(kdigo_acr(d["acr"]))
    low_egfr = _boolean(idx, d["egfr"] < 60, d["egfr"] >= 60)
    high_acr = _boolean(idx, d["acr"] >= 30, d["acr"] < 30)
    d["kidney_abn"] = low_egfr | high_acr
    if "KIQ022" in d:
        d["ckd_aware"] = yn(d["KIQ022"])
    if "KIQ025" in d:
        d["dialysis_past_year"] = yn_skip_false(d["KIQ025"])

    # cardiometabolic risk factors
    dm10 = _num(d["DIQ010"])
    dm_self = _boolean(idx, dm10 == 1, dm10.isin([2, 3]))       # 3 = borderline: not diabetes by this item
    d["diabetes"] = any_of(dm_self, ge(d["LBXGH"], 6.5), yn_skip_false(d["DIQ050"]), yn_skip_false(d["DIQ070"]))
    if cycle == "2021-2023":
        bp_med = yn_skip_false(d["BPQ150"])
    else:
        bp_med = yn_skip_false(d["BPQ040A"]) | yn_skip_false(d["BPQ050A"])
    d["bp_med"] = bp_med
    sbp, dbp, single = mean_bp(d, cycle, bp_first_only, dbp_zero_missing)
    d["sbp_mean"], d["dbp_mean"], d["bp_single_reading"] = sbp, dbp, single
    bp_high = ge(sbp, 130) | ge(dbp, 80)
    d["hypertension"] = any_of(yn(d["BPQ020"]), bp_med, bp_high)
    d["obesity"] = ge(d["BMXBMI"], 30)
    d["cvd"] = any_of(*[yn(d[f"MCQ160{c}"]) for c in "BCDEF"])
    d["ckm_risk"] = any_of(d["diabetes"], d["hypertension"], d["obesity"], d["cvd"])
    s20, s40 = _num(d["SMQ020"]), _num(d["SMQ040"])
    d["smoker_current"] = _boolean(idx, s40.isin([1, 2]), (s20 == 2) | (s40 == 3))

    # liver
    if "LUAXSTAT" in d:
        d["lux_complete"] = _num(d["LUAXSTAT"]) == 1
        d["cap_median"] = _num(d["LUXCAPM"]).where(d["lux_complete"])
        d["lsm_median"] = _num(d["LUXSMED"]).where(d["lux_complete"])
        d["lsm_iqr_ratio"] = _num(d["LUXSIQRM"]).where(d["lux_complete"])
    if _has(d, fli_tg, "BMXBMI", "LBXSGTSI", "BMXWAIST"):
        d["fli"] = fatty_liver_index(d[fli_tg], d["BMXBMI"], d["LBXSGTSI"], d["BMXWAIST"])

    # food security
    if "FSDAD" in d:
        fs = _num(d["FSDAD"])
        d["food_security"] = fs.map(FOOD_SECURITY)
        d["food_insecure"] = _boolean(idx, fs.isin([3, 4]), fs.isin([1, 2]))

    # depressive symptoms
    if _has(d, *PHQ9_ITEMS):
        d["phq9_total"], d["depressive_symptoms"] = phq9(d)

    # subgroups
    d["sex"] = np.where(d["female"], "Female", "Male")
    d["age_band"] = pd.cut(d["age"], [20, 40, 60, 200], right=False, labels=["20-39", "40-59", "60+"])
    d["race_eth"] = _num(d["RIDRETH3"]).map(RACE)
    pir = _num(d["INDFMPIR"])
    d["income_band"] = pd.cut(pir, [-np.inf, 1.3, 3.5, np.inf], right=False, labels=["<1.3", "1.3-<3.5", ">=3.5"])
    ins = _num(d["HIQ011"])
    d["insured"] = _boolean(idx, ins == 1, ins == 2)
    edu = _num(d["DMDEDUC2"])
    d["education"] = pd.Series(pd.NA, index=idx, dtype="object")
    d.loc[edu.isin([1, 2]), "education"] = "<HS"
    d.loc[edu == 3, "education"] = "HS"
    d.loc[edu.isin([4, 5]), "education"] = ">HS"
    return d
