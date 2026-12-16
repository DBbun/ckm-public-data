"""BRFSS annual combined landline and cell phone (LLCP) files: download, load selected columns, harmonize across years.

Files: https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}XPT.zip (listed on the annual data pages for
2021-2025; checked 2026-12-16). Each zip holds one SAS transport file (about 1 GB unpacked), so load() reads it in chunks
and keeps only the columns asked for.

Geography: the public file has state (_STATE, a FIPS code) and urban/rural county status (_URBSTAT), not county.
Metropolitan areas are in the separate SMART BRFSS files (not handled here).

Harmonized variables. Names, answer codes and the years each source variable exists were checked in the 2021-2025
variable layouts and the 2022, 2023 and 2024 codebooks on 2026-12-16. Codes 7 (don't know), 9 (refused or missing)
and blank are set to missing.
  state_fips, weight (_LLCPWT), strata (_STSTR), psu (_PSU), year
  sex          SEXVAR: 1 Male, 2 Female
  age_group    _AGEG5YR: 1-13 (18-24 ... 80+); 14 = missing
  race_eth     _RACE (2021, 2023-2025) or _RACE1 (2022): 1 NH White, 2 NH Black, 3 NH AI/AN, 4 NH Asian, 5 NH NHPI,
               6 NH other, 7 NH multiracial, 8 Hispanic; 9 missing
  education    _EDUCAG: 1 < HS, 2 HS, 3 some college, 4 college graduate; 9 missing
  income_group _INCOMG1: 1 < $15k ... 7 >= $200k; 9 missing
  bmi          _BMI5 / 100 (two implied decimals)
  diabetes     DIABETE4: 1 yes; 2 (pregnancy only), 3 no, 4 prediabetes/borderline = no; prediabetes = code 4
  kidney_disease CHCKDNY2: 1 yes, 2 no ("not including kidney stones, bladder infection or incontinence")
  mi, chd, stroke  CVDINFR4, CVDCRHD4, CVDSTRK3: 1 yes, 2 no
  high_bp      BPHIGH6: 1 yes; 2 (pregnancy only), 3 no = no. Rotating core: asked in odd years (2021, 2023, 2025).
  insured      _HLTHPL1 (2023) or _HLTHPL2 (2024-2025): 1 yes, 2 no. Not found in the 2021-2022 layouts.
  checkup_1yr  CHECKUP1: 1 within the past year = yes; 2, 3, 4, 8 (never) = no
  smoker_current _SMOKER3: 1, 2 = yes; 3 former, 4 never = no
  no_leisure_pa  _TOTINDA: 2 = yes (no leisure-time activity in 30 days), 1 = no
  rural        _URBSTAT: 2 rural county = yes, 1 urban = no
  food_not_last  SDHFOOD1 (2022-2025 social determinants module): 1 always, 2 usually, 3 sometimes = yes;
               4 rarely, 5 never = no. This cut-off is our choice and is documented as such; the raw code is kept
               in food_not_last_code.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import hashlib
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}XPT.zip"
YEARS = (2021, 2022, 2023, 2024, 2025)
XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD"

RACE = {1: "NH White", 2: "NH Black", 3: "NH American Indian/Alaska Native", 4: "NH Asian",
        5: "NH Native Hawaiian/Pacific Islander", 6: "NH Other", 7: "NH Multiracial", 8: "Hispanic"}
EDUCATION = {1: "<HS", 2: "HS", 3: "Some college", 4: "College graduate"}
INCOME = {1: "<15k", 2: "15-<25k", 3: "25-<35k", 4: "35-<50k", 5: "50-<100k", 6: "100-<200k", 7: ">=200k"}
AGE_GROUP = {i + 1: lab for i, lab in enumerate(
    ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54", "55-59", "60-64", "65-69", "70-74", "75-79",
     "80+"])}

# harmonized name: candidate source variables, in order of preference
SOURCES = {
    "state_fips": ["_STATE"], "weight": ["_LLCPWT"], "strata": ["_STSTR"], "psu": ["_PSU"],
    "sex": ["SEXVAR"], "age_group": ["_AGEG5YR"], "race_eth": ["_RACE", "_RACE1"], "education": ["_EDUCAG"],
    "income_group": ["_INCOMG1"], "bmi": ["_BMI5"], "diabetes": ["DIABETE4"], "kidney_disease": ["CHCKDNY2"],
    "mi": ["CVDINFR4"], "chd": ["CVDCRHD4"], "stroke": ["CVDSTRK3"], "high_bp": ["BPHIGH6"],
    "insured": ["_HLTHPL2", "_HLTHPL1"], "checkup_1yr": ["CHECKUP1"], "smoker_current": ["_SMOKER3"],
    "no_leisure_pa": ["_TOTINDA"], "rural": ["_URBSTAT"], "food_not_last": ["SDHFOOD1"],
}
SOURCE_COLUMNS = sorted({c for cands in SOURCES.values() for c in cands})


def default_raw_dir():
    root = os.environ.get("CKM_DATA_DIR")
    return Path(root) / "brfss" / "raw" if root else Path("data") / "brfss" / "raw"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(year, raw_dir=None, force=False):
    """Download and unpack one year's LLCP file. Returns the path of the XPT file; appends to MANIFEST.tsv."""
    raw = Path(raw_dir) if raw_dir else default_raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    zpath = raw / f"LLCP{year}XPT.zip"
    if force or not zpath.exists():
        url = URL.format(year=year)
        print(f"downloading {url}")
        with requests.get(url, timeout=300, stream=True) as r:
            r.raise_for_status()
            tmp = zpath.with_suffix(".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.replace(zpath)
        with open(raw / "MANIFEST.tsv", "a", encoding="utf-8") as f:
            f.write(f"{year}\t{zpath.name}\t{zpath.stat().st_size}\t{_sha256(zpath)}\t{url}\n")
    xpt = raw / f"LLCP{year}.XPT"
    if force or not xpt.exists():
        with zipfile.ZipFile(zpath) as z:
            members = [m for m in z.namelist() if m.strip().upper().endswith(".XPT")]
            if len(members) != 1:
                raise ValueError(f"expected one XPT file in {zpath.name}, found {members}")
            with z.open(members[0]) as src, open(xpt, "wb") as dst:   # member names may end in a space
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    dst.write(chunk)
    with open(xpt, "rb") as f:
        if f.read(len(XPT_MAGIC)) != XPT_MAGIC:
            raise ValueError(f"{xpt} is not a SAS transport file")
    return xpt


def load(year, raw_dir=None, columns=SOURCE_COLUMNS, chunksize=100_000):
    """Read the year's XPT file, keeping only `columns` that exist in that year. Adds a 'year' column."""
    raw = Path(raw_dir) if raw_dir else default_raw_dir()
    xpt = raw / f"LLCP{year}.XPT"
    want = {c.upper() for c in columns}
    parts = []
    with pd.read_sas(xpt, format="xport", chunksize=chunksize) as reader:
        for chunk in reader:
            chunk.columns = [c.upper() for c in chunk.columns]
            parts.append(chunk[[c for c in chunk.columns if c in want]])
    df = pd.concat(parts, ignore_index=True)
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask((df[num] != 0) & (df[num].abs() < 1e-70), 0.0)   # XPT exact zeros read as ~5.4e-79
    return df.assign(year=year)


# ---------- harmonization ----------
def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _bool(s, true, false):
    s = _num(s)
    out = pd.Series(pd.NA, index=s.index, dtype="boolean")
    out[s.isin(true)] = True
    out[s.isin(false)] = False
    return out


def _pick(df, name):
    for c in SOURCES[name]:
        if c in df.columns:
            return c
    return None


RECODE = {
    "state_fips": lambda s: _num(s).astype("Int64"),
    "weight": _num, "strata": _num, "psu": _num,
    "sex": lambda s: _num(s).map({1: "Male", 2: "Female"}),
    "age_group": lambda s: _num(s).map(AGE_GROUP),
    "race_eth": lambda s: _num(s).map(RACE),
    "education": lambda s: _num(s).map(EDUCATION),
    "income_group": lambda s: _num(s).map(INCOME),
    "bmi": lambda s: _num(s) / 100.0,
    "diabetes": lambda s: _bool(s, [1], [2, 3, 4]),
    "kidney_disease": lambda s: _bool(s, [1], [2]),
    "mi": lambda s: _bool(s, [1], [2]),
    "chd": lambda s: _bool(s, [1], [2]),
    "stroke": lambda s: _bool(s, [1], [2]),
    "high_bp": lambda s: _bool(s, [1], [2, 3]),
    "insured": lambda s: _bool(s, [1], [2]),
    "checkup_1yr": lambda s: _bool(s, [1], [2, 3, 4, 8]),
    "smoker_current": lambda s: _bool(s, [1, 2], [3, 4]),
    "no_leisure_pa": lambda s: _bool(s, [2], [1]),
    "rural": lambda s: _bool(s, [2], [1]),
    "food_not_last": lambda s: _bool(s, [1, 2, 3], [4, 5]),
}


def harmonize(df):
    """Return (harmonized frame, coverage table). Variables whose source is absent in a year are all-missing and are
    listed in the coverage table with source 'not in file'."""
    out = pd.DataFrame(index=df.index)
    cov = []
    for name in SOURCES:
        src = _pick(df, name)
        if src is None:
            out[name] = pd.NA
            cov.append((name, "not in file", 0))
            continue
        out[name] = RECODE[name](df[src])
        cov.append((name, src, int(out[name].notna().sum())))
    if "DIABETE4" in df:
        out["prediabetes"] = _bool(df["DIABETE4"], [4], [1, 2, 3])
    if "SDHFOOD1" in df:
        out["food_not_last_code"] = _num(df["SDHFOOD1"]).where(_num(df["SDHFOOD1"]).isin([1, 2, 3, 4, 5]))
    if "year" in df:
        out["year"] = df["year"]
    cov = pd.DataFrame(cov, columns=["variable", "source", "non_missing"])
    return out, cov
