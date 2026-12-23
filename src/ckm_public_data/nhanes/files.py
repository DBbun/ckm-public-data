"""NHANES public-use file names and availability by cycle.

Cycle naming (verified against CDC pages on 2026-11-11 for the kidneyx-nhanes components and on 2026-12-16 for the rest):
  2013-2014 -> suffix _H   2015-2016 -> suffix _I   2017-March 2020 (pre-pandemic) -> prefix P_   2021-2023 -> suffix _L

Availability was checked on 2026-12-16 by requesting each XPT file from wwwn.cdc.gov. Notes:
  - BPX (auscultatory BP) exists only for 2013-2016; BPXO (oscillometric BP) only for 2017-2023.
  - LUX (liver transient elastography: CAP and stiffness) exists only for 2017-2020 and 2021-2023 in these cycles.
    The 2017-2018 file LUX_J is a subset of P_LUX and is not used separately.
  - HSCRP (high-sensitivity CRP) is not available for 2013-2014.
  - TRIGLY, GLU and INS are fasting-subsample files with their own weights (WTSAF2YR / WTSAFPRP).

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5. The cycle table and the KidneyX components
come from DBbun/kidneyx-nhanes (tools/download_nhanes.py, commit e57f484bf414).
"""
BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/{year}/DataFiles/{name}.xpt"

CYCLES = {                      # label: (URL year folder, prefix, suffix)
    "2013-2014": ("2013", "", "_H"),
    "2015-2016": ("2015", "", "_I"),
    "2017-2020": ("2017", "P_", ""),
    "2021-2023": ("2021", "", "_L"),
}
ALL_CYCLES = tuple(CYCLES)

# component: (description, cycles where available; None = all four)
COMPONENTS = {
    # demographics, exam, questionnaires
    "DEMO": ("Demographics, survey design variables, MEC weights", None),
    "BMX": ("Body measures (BMI, waist)", None),
    "BPX": ("Blood pressure, auscultatory", ("2013-2014", "2015-2016")),
    "BPXO": ("Blood pressure, oscillometric", ("2017-2020", "2021-2023")),
    "BPQ": ("Blood pressure and cholesterol questionnaire", None),
    "DIQ": ("Diabetes questionnaire", None),
    "MCQ": ("Medical conditions (CVD history)", None),
    "KIQ_U": ("Kidney conditions (awareness, dialysis)", None),
    "SMQ": ("Smoking", None),
    "ALQ": ("Alcohol use", None),
    "HIQ": ("Health insurance", None),
    "FSQ": ("Food security (FSDAD adult category, SNAP, WIC)", None),
    "DPQ": ("Depression screener (PHQ-9 items)", None),
    "PAQ": ("Physical activity questionnaire", None),
    "RXQ_RX": ("Prescription medications (30 days)", None),
    "DR1TOT": ("Dietary interview, day 1 total nutrients", None),
    # laboratory
    "BIOPRO": ("Standard biochemistry (creatinine, GGT, ALT, AST, triglycerides)", None),
    "ALB_CR": ("Urine albumin and creatinine (ACR)", None),
    "GHB": ("Glycohemoglobin (HbA1c)", None),
    "TCHOL": ("Total cholesterol", None),
    "HDL": ("HDL cholesterol", None),
    "TRIGLY": ("Triglycerides and LDL, fasting subsample", None),
    "GLU": ("Fasting plasma glucose, fasting subsample", None),
    "INS": ("Insulin, fasting subsample", None),
    "HSCRP": ("High-sensitivity C-reactive protein", ("2015-2016", "2017-2020", "2021-2023")),
    # liver
    "LUX": ("Liver ultrasound transient elastography (CAP, stiffness)", ("2017-2020", "2021-2023")),
}

KIDNEYX_COMPONENTS = ("DEMO", "BIOPRO", "ALB_CR", "GHB", "BMX", "BPX", "BPXO", "BPQ", "DIQ", "MCQ", "KIQ_U", "SMQ",
                      "HIQ")
CKM_COMPONENTS = tuple(COMPONENTS)

# Blood pressure file and MEC examination weight by cycle
BP_FILE = {"2013-2014": "BPX", "2015-2016": "BPX", "2017-2020": "BPXO", "2021-2023": "BPXO"}
MEC_WEIGHT = {"2013-2014": "WTMEC2YR", "2015-2016": "WTMEC2YR", "2017-2020": "WTMECPRP", "2021-2023": "WTMEC2YR"}
# Weight for analyses of blood/urine laboratory results. Before 2021 this is the MEC weight; for 2021-2023 KidneyX used
# the phlebotomy weight WTPH2YR (pre-registered), with WTMEC2YR as a sensitivity analysis. Choose the weight that
# matches the variables analyzed; see the NHANES 2021-2023 analytic guidance.
LAB_WEIGHT = {**MEC_WEIGHT, "2021-2023": "WTPH2YR"}


def available(component, cycle):
    if component not in COMPONENTS:
        raise KeyError(f"unknown component {component!r}")
    cycles = COMPONENTS[component][1]
    return cycles is None or cycle in cycles


def file_name(component, cycle):
    _, pre, suf = CYCLES[cycle]
    return f"{pre}{component}{suf}"


def url(component, cycle):
    year = CYCLES[cycle][0]
    return BASE_URL.format(year=year, name=file_name(component, cycle))


def wanted(components=CKM_COMPONENTS, cycles=ALL_CYCLES):
    """Yield (cycle, component, file name, URL) for every available component in the cycles requested."""
    for cycle in cycles:
        for comp in components:
            if available(comp, cycle):
                yield cycle, comp, file_name(comp, cycle), url(comp, cycle)
