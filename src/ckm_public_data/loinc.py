"""LOINC codes and unit conversions for kidney laboratory tests (eGFR, serum creatinine, urine ACR).

Every code was checked on loinc.org on 2026-12-02 (names as published there). Kinds:
  egfr         race-free eGFR (CKD-EPI 2021, or cystatin C)
  egfr_older   eGFR from an older equation or unspecified method, no race group named
  egfr_nonrace "non-Black population" eGFR (no race multiplier)
  egfr_race    "Black population" eGFR: should not be used (the race multiplier inflates it)
  creatinine   serum/plasma/blood creatinine (use it to compute CKD-EPI 2021 eGFR)
  acr          urine albumin-creatinine ratio, mass ratio (mg/g)
  acr_molar    urine albumin-creatinine ratio, molar ratio (mg/mmol)

Ported from DBbun/kidneyx-nhanes (worklist/codes.py, commit e57f484bf414) on 2026-12-16: the code table, unit tables
and classifier only. The worklist-specific normalize_labs() was not ported.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import re

LOINC = {
    # eGFR
    "98979-8": ("egfr", "eGFR creatinine, CKD-EPI 2021"),
    "98980-6": ("egfr", "eGFR creatinine and cystatin C, CKD-EPI 2021"),
    "50210-4": ("egfr", "eGFR cystatin C"),
    "62238-1": ("egfr_older", "eGFR creatinine, CKD-EPI (2009)"),
    "94677-2": ("egfr_older", "eGFR creatinine and cystatin C, CKD-EPI (2012)"),
    "33914-3": ("egfr_older", "eGFR creatinine, MDRD (serum or plasma)"),
    "77147-7": ("egfr_older", "eGFR creatinine, MDRD"),
    "50044-7": ("egfr_older", "eGFR creatinine, MDRD, female population"),
    "69405-9": ("egfr_older", "eGFR, method not specified"),
    "48642-3": ("egfr_nonrace", "eGFR creatinine, MDRD, non-Black population"),
    "88294-4": ("egfr_nonrace", "eGFR creatinine, CKD-EPI, non-Black population"),
    "48643-1": ("egfr_race", "eGFR creatinine, MDRD, Black population"),
    "88293-6": ("egfr_race", "eGFR creatinine, CKD-EPI, Black population"),
    # serum creatinine
    "2160-0": ("creatinine", "creatinine, serum or plasma (mg/dL)"),
    "38483-4": ("creatinine", "creatinine, blood (mg/dL)"),
    "14682-9": ("creatinine", "creatinine, serum or plasma (umol/L)"),
    "59826-8": ("creatinine", "creatinine, blood (umol/L)"),
    "35203-9": ("creatinine", "creatinine, serum or plasma (mass or moles: unit needed)"),
    # urine albumin-creatinine ratio
    "9318-7": ("acr", "urine albumin/creatinine, mass ratio"),
    "14959-1": ("acr", "urine microalbumin/creatinine, mass ratio"),
    "32294-1": ("acr", "urine albumin/creatinine, ratio"),
    "30000-4": ("acr", "urine microalbumin/creatinine, ratio"),
    "89998-9": ("acr", "urine microalbumin/creatinine, ratio (detection limit <= 3.0 mg/L)"),
    "13705-9": ("acr", "24-hour urine albumin/creatinine, mass ratio"),
    "14958-3": ("acr", "24-hour urine microalbumin/creatinine, mass ratio"),
    "44292-1": ("acr", "12-hour urine microalbumin/creatinine, mass ratio"),
    "59159-4": ("acr", "24-hour urine microalbumin/creatinine, ratio"),
    "76401-9": ("acr", "24-hour urine albumin/creatinine, ratio"),
    "14585-4": ("acr_molar", "urine albumin/creatinine, molar ratio"),
}

PLAIN_NAMES = {"egfr": "egfr", "acr": "acr", "uacr": "acr", "urine acr": "acr",
               "creatinine": "creatinine", "scr": "creatinine", "serum creatinine": "creatinine"}
LOINC_PATTERN = re.compile(r"^\d{1,7}-\d$")

MG_MMOL_TO_MG_G = 8.84          # albumin/creatinine: 1 mg/mmol = 8.84 mg/g
UMOL_L_PER_MG_DL = 88.4         # creatinine: 1 mg/dL = 88.4 umol/L
ACR_UNITS = {"mg/g": 1.0, "mg/g{creat}": 1.0, "mg/gcreat": 1.0, "mg/gcreatinine": 1.0, "ug/mg": 1.0,
             "mcg/mg": 1.0, "µg/mg": 1.0, "ug/mg{creat}": 1.0, "mg/mg": 1000.0,
             "mg/mmol": MG_MMOL_TO_MG_G, "mg/mmol{creat}": MG_MMOL_TO_MG_G, "g/mol": MG_MMOL_TO_MG_G}
CREATININE_UNITS = {"mg/dl": 1.0, "umol/l": 1 / UMOL_L_PER_MG_DL, "µmol/l": 1 / UMOL_L_PER_MG_DL,
                    "micromol/l": 1 / UMOL_L_PER_MG_DL}
CREATININE_DEFAULT_UNIT = {"2160-0": "mg/dl", "38483-4": "mg/dl", "14682-9": "umol/l", "59826-8": "umol/l"}


def kind(code_or_name):
    """Classify a LOINC code or plain test name: one of the kinds above, 'unknown_loinc' or 'other'."""
    t = str(code_or_name).strip().lower()
    if t in PLAIN_NAMES:
        return PLAIN_NAMES[t]
    if LOINC_PATTERN.match(t):
        return LOINC.get(t, ("unknown_loinc", ""))[0]
    return "other"


def acr_factor(unit):
    """Multiplier that converts a urine ACR in `unit` to mg/g, or None if the unit is not recognized."""
    return ACR_UNITS.get(str(unit).strip().lower().replace(" ", ""))


def creatinine_factor(unit):
    """Multiplier that converts a creatinine in `unit` to mg/dL, or None if the unit is not recognized."""
    return CREATININE_UNITS.get(str(unit).strip().lower().replace(" ", ""))
