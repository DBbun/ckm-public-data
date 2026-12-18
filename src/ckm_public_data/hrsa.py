"""HRSA Health Professional Shortage Areas (HPSA), primary care: download, load, and county and tract summaries.

Source: HRSA Data Warehouse download "BCD_HPSA_FCT_DET_PC.csv" (primary care HPSA detail; one row per HPSA component),
  https://data.hrsa.gov/DataDownload/DD_Files/BCD_HPSA_FCT_DET_PC.csv
Checked 2026-12-18: 81,289 rows, 66 columns; 22,407 rows with status "Designated" (the rest "Withdrawn" or "Proposed
For Withdrawal"); designation updates through 2026-12-16. The file is a current snapshot, not a time series: keep the
downloaded copy (download() writes a SHA-256 manifest) and record the download date.

Designation types (column "Designation Type"):
  area designations   - "HPSA Geographic", "HPSA Geographic High Needs" (whole population of the area short of primary
                        care) and "HPSA Population" (a population group, mostly low-income or Medicaid-eligible people,
                        short of care); the file also has one row spelled "Geographic HPSA".
  facility designations - health centers, rural health clinics, tribal and correctional facilities. They are points,
                        not areas, and are left out of the area summaries.
Each area designation lists its components ("HPSA Component Type Description"): "Single County", "Census Tract" or
"County Subdivision". For census tracts, "HPSA Geography Identification Number" holds the 11-digit tract FIPS code.
"HPSA Score" runs 0-25 for primary care (higher = greater need).

Summaries here are descriptions of designations, not measured access: an area without a designation may simply not
have applied. Tract codes follow the geography of each designation (mostly 2020 tracts).

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://data.hrsa.gov/DataDownload/DD_Files/BCD_HPSA_FCT_DET_PC.csv"
FILE = "BCD_HPSA_FCT_DET_PC.csv"
AREA_TYPES = {"HPSA Geographic": "geographic", "Geographic HPSA": "geographic",
              "HPSA Geographic High Needs": "geographic_high_needs", "HPSA Population": "population"}
COLUMNS = {"HPSA ID": "hpsa_id", "Designation Type": "designation_type", "HPSA Status": "status",
           "HPSA Score": "score", "HPSA Component Type Description": "component_type",
           "HPSA Geography Identification Number": "component_geoid",
           "State and County Federal Information Processing Standard Code": "county_geoid",
           "HPSA Population Type": "population_type", "HPSA Designation Population": "designation_population",
           "Rural Status": "rural_status", "HPSA Designation Date": "designation_date",
           "HPSA Designation Last Update Date": "last_update"}


def default_raw_dir():
    root = os.environ.get("CKM_DATA_DIR")
    return Path(root) / "hrsa" / "raw" if root else Path("data") / "hrsa" / "raw"


def download(raw_dir=None, force=False):
    raw = Path(raw_dir) if raw_dir else default_raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / FILE
    if force or not dest.exists():
        print(f"downloading {URL} (about 50 MB)")
        r = requests.get(URL, timeout=600)
        r.raise_for_status()
        if not r.content[:100].decode("latin-1").startswith("HPSA Name,"):
            raise ValueError(f"HPSA download is not the expected CSV ({r.headers.get('Content-Type')})")
        dest.write_bytes(r.content)
        h = hashlib.sha256(r.content).hexdigest()
        with open(raw / "MANIFEST.tsv", "a", encoding="utf-8") as f:
            f.write(f"{pd.Timestamp.now():%Y-%m-%d}\t{FILE}\t{len(r.content)}\t{h}\t{URL}\n")
    return dest


def load(raw_dir=None, path=None, designated_only=True):
    """Read the primary care HPSA file with short column names. By default keep only status 'Designated'."""
    p = Path(path) if path else download(raw_dir)
    df = pd.read_csv(p, dtype=str, usecols=lambda c: c in COLUMNS, encoding="utf-8-sig", encoding_errors="replace")
    return tidy(df, designated_only)


def tidy(df, designated_only=True):
    df = df.rename(columns=COLUMNS).copy()
    for c in df.columns:
        df[c] = df[c].str.strip()
    if designated_only:
        df = df[df["status"] == "Designated"]
    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["designation_population"] = pd.to_numeric(df["designation_population"], errors="coerce")
    df["area_kind"] = df["designation_type"].map(AREA_TYPES)                 # NaN for facility designations
    ok = df["county_geoid"].str.fullmatch(r"\d{5}", na=False)
    df["county_geoid"] = df["county_geoid"].where(ok)                       # "XXXXX" (multi-county) -> missing
    return df.reset_index(drop=True)


def tract_summary(df):
    """One row per designated census tract: whether any area designation covers it, the kinds, and the top score."""
    t = df[df["area_kind"].notna() & (df["component_type"] == "Census Tract")].copy()
    t = t[t["component_geoid"].str.fullmatch(r"\d{11}", na=False)]
    g = t.groupby("component_geoid")
    out = pd.DataFrame({"hpsa_geographic": g["area_kind"].agg(lambda s: s.str.startswith("geographic").any()),
                        "hpsa_population_group": g["area_kind"].agg(lambda s: (s == "population").any()),
                        "hpsa_max_score": g["score"].max()})
    return out.rename_axis("geoid").reset_index()


def county_summary(df):
    """One row per county with any area designation.

    hpsa_whole_county: a geographic designation covers the whole county (component "Single County").
    hpsa_any_area: any area designation (geographic or population group) covers all or part of the county.
    hpsa_tracts: number of distinct designated tracts in the county. hpsa_max_score: highest score among them.
    Counties absent from the result have no current area designation (fill with 0/False after a merge).
    """
    a = df[df["area_kind"].notna() & df["county_geoid"].notna()].copy()
    a["whole_geo"] = (a["component_type"] == "Single County") & a["area_kind"].str.startswith("geographic")
    a["tract"] = a["component_geoid"].where((a["component_type"] == "Census Tract")
                                            & a["component_geoid"].str.fullmatch(r"\d{11}", na=False))
    g = a.groupby("county_geoid")
    out = pd.DataFrame({"hpsa_whole_county": g["whole_geo"].any(), "hpsa_any_area": True,
                        "hpsa_tracts": g["tract"].nunique(), "hpsa_max_score": g["score"].max()})
    return out.rename_axis("geoid").reset_index()


def merge_counties(counties, summary, on="geoid"):
    """Left-join county_summary() onto a county table, filling counties without a designation with 0/False."""
    m = counties.merge(summary, on=on, how="left")
    for c in ("hpsa_whole_county", "hpsa_any_area"):
        m[c] = m[c].astype("boolean").fillna(False).astype(bool)
    m["hpsa_tracts"] = m["hpsa_tracts"].fillna(0).astype(int)
    m["hpsa_max_score"] = m["hpsa_max_score"].astype(float)                   # stays NaN: no score without a designation
    return m
