"""USRDS Annual Data Report reference tables: kidney failure (ESRD) incidence and prevalence by state.

Public USRDS aggregates go down to state level (also ESRD network); there is no public county file. The data query
tools (https://www.niddk.nih.gov/about-niddk/strategic-plans-reports/usrds/data-query-tools) are interactive and also
stop at state. Reference tables download as Excel from the ADR API (checked 2026-12-16, 2025 ADR, data 2003-2023):
  https://usrds-adr-api.niddk.nih.gov/api/referenceTables?year=2025&referenceTable=ESRD_Ref_A_Incidence_2025
  https://usrds-adr-api.niddk.nih.gov/api/referenceTables?year=2025&referenceTable=ESRD_Ref_B_Prevalence_2025

Sheets used (2025 ADR):
  A.8 / A.8(2) / A.8(3)  incident counts by state: all, diabetes as primary cause, other causes
  A.9 / A.9(2) / A.9(3)  incidence per million (ADR table of contents: adjusted)
  B.8 / B.8(2) / B.8(3)  prevalent counts on December 31: all, diabetes, non-diabetes
  B.9 / B.9(2) / B.9(3)  prevalence per million, adjusted for age, sex and race/ethnicity
Adjusted rates are standardized to the 2020 US population (ADR footnotes). Cell codes: "*" suppressed for small
numbers (kept as missing, suppressed=True), "." zero, "<n" suppressed with a ceiling (missing, ceiling kept).
Rate tables cover the 50 states and DC; count tables also include territories, "Foreign" and "Unknown" (state_fips missing).

Citation: United States Renal Data System. 2025 USRDS Annual Data Report. NIH, NIDDK, Bethesda, MD, 2025.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import hashlib
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests

API = "https://usrds-adr-api.niddk.nih.gov/api/referenceTables?year={adr}&referenceTable={table}"
LATEST_ADR = 2025
WORKBOOK = {"incidence": "ESRD_Ref_A_Incidence_{adr}", "prevalence": "ESRD_Ref_B_Prevalence_{adr}"}
SHEET = {("incidence", "count"): "A.8", ("incidence", "rate"): "A.9",
         ("prevalence", "count"): "B.8", ("prevalence", "rate"): "B.9"}
GROUP_SUFFIX = {"all": "", "diabetes": "(2)", "non_diabetes": "(3)"}
STATE_FIPS = {
    "Alabama": "01", "Alaska": "02", "Arizona": "04", "Arkansas": "05", "California": "06", "Colorado": "08",
    "Connecticut": "09", "Delaware": "10", "District of Columbia": "11", "Florida": "12", "Georgia": "13",
    "Hawaii": "15", "Idaho": "16", "Illinois": "17", "Indiana": "18", "Iowa": "19", "Kansas": "20", "Kentucky": "21",
    "Louisiana": "22", "Maine": "23", "Maryland": "24", "Massachusetts": "25", "Michigan": "26", "Minnesota": "27",
    "Mississippi": "28", "Missouri": "29", "Montana": "30", "Nebraska": "31", "Nevada": "32", "New Hampshire": "33",
    "New Jersey": "34", "New Mexico": "35", "New York": "36", "North Carolina": "37", "North Dakota": "38",
    "Ohio": "39", "Oklahoma": "40", "Oregon": "41", "Pennsylvania": "42", "Rhode Island": "44",
    "South Carolina": "45", "South Dakota": "46", "Tennessee": "47", "Texas": "48", "Utah": "49", "Vermont": "50",
    "Virginia": "51", "Washington": "53", "West Virginia": "54", "Wisconsin": "55", "Wyoming": "56",
    "American Samoa": "60", "Guam": "66", "North Mariana Islands": "69", "Puerto Rico": "72", "Virgin Islands": "78",
    "All": "US", "Foreign": None, "Unknown": None,
}


def default_raw_dir():
    root = os.environ.get("CKM_DATA_DIR")
    return Path(root) / "usrds" / "raw" if root else Path("data") / "usrds" / "raw"


def download(measure="prevalence", adr=LATEST_ADR, raw_dir=None, force=False):
    raw = Path(raw_dir) if raw_dir else default_raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    table = WORKBOOK[measure].format(adr=adr)
    dest = raw / f"{table}.xlsx"
    if force or not dest.exists():
        u = API.format(adr=adr, table=table)
        print(f"downloading {u}")
        r = requests.get(u, timeout=300)
        r.raise_for_status()
        if r.content[:2] != b"PK":
            raise ValueError(f"{table}: response is not an Excel file ({r.headers.get('Content-Type')})")
        dest.write_bytes(r.content)
        with open(raw / "MANIFEST.tsv", "a", encoding="utf-8") as f:
            f.write(f"{table}\t{dest.name}\t{len(r.content)}\t{hashlib.sha256(r.content).hexdigest()}\t{u}\n")
    return dest


def parse_sheet(raw):
    """Parse one state-by-year sheet (read with header=None) into long format."""
    hdr = next(i for i in range(len(raw)) if pd.to_numeric(raw.iloc[i, 1:], errors="coerce").between(1990, 2100).sum() >= 2)
    years = pd.to_numeric(raw.iloc[hdr, 1:], errors="coerce")
    rows = []
    for i in range(hdr + 1, len(raw)):
        name = raw.iat[i, 0]
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        for j, y in years.items():
            if pd.isna(y):
                continue
            v, sup, ceil = raw.iat[i, j], False, np.nan
            if isinstance(v, str):
                s = v.strip()
                if s == ".":
                    v = 0.0
                elif s.startswith("*"):
                    v, sup = np.nan, True
                elif s.startswith("<"):
                    v, sup, ceil = np.nan, True, float(re.sub(r"[^\d.]", "", s) or "nan")
                else:
                    v = pd.to_numeric(s.replace(",", ""), errors="coerce")
            rows.append((name, int(y), v, sup, ceil))
    df = pd.DataFrame(rows, columns=["area", "year", "value", "suppressed", "ceiling"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df.insert(1, "state_fips", df["area"].map(STATE_FIPS))
    unknown = sorted(set(df.loc[~df["area"].isin(STATE_FIPS), "area"]))
    if unknown:
        raise ValueError(f"unrecognized area names: {unknown}")
    return df


def load(measure="prevalence", kind="rate", group="all", adr=LATEST_ADR, raw_dir=None, path=None):
    """measure: incidence|prevalence; kind: count|rate (per million, adjusted); group: all|diabetes|non_diabetes."""
    sheet = SHEET[(measure, kind)] + GROUP_SUFFIX[group]
    p = Path(path) if path else download(measure, adr, raw_dir)
    raw = pd.read_excel(p, sheet_name=sheet, header=None)
    df = parse_sheet(raw)
    df["measure"], df["kind"], df["group"], df["adr"], df["sheet"] = measure, kind, group, adr, sheet
    return df
