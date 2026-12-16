"""USDA ERS Food Access Research Atlas (FARA): tract-level food access.

Since July 2026 FARA has two parts (ERS "Download the Data" page, read 2026-12-16):
  SRAM  SNAP-authorized Retailer Access Map, 2025 data, 2020 census tracts. Access to any SNAP-authorized store
        (except farmers markets and delivery routes), by straight-line ("SD_") and driving ("DD_") distance. Three
        tables: general tract characteristics, straight-line distance, driving distance.
  LRAM  Large Retailer Access Map (formerly "the" Food Access Research Atlas), 2019 data, 2010 census tracts.
        Access to supermarkets, supercenters and large grocery stores; straight-line distance.
Blank cells mean not available or not applicable. Tract IDs are stored without the leading zero in some files and are
zero-padded to 11 digits here ('geoid').

SRAM uses 2020 tracts, so Connecticut tracts carry the old county codes (09001-09015); use
geo.ct_tract_crosswalk() to join with 2022-geography sources (SVI 2022, ACS 2022+). LRAM uses 2010 tracts and needs a
2010-to-2020 tract relationship file for any join with 2020 geography.

Key flags (1 = yes): LowIncomeTracts; LILATracts_1And10 (low income and low access at 1 mile urban / 10 miles rural),
LILATracts_halfAnd10, LILATracts_1And20, LILATracts_Vehicle; HUNVFlag (many households without a vehicle). Shares
such as lapop1share give the share of the tract population beyond the distance. In SRAM the same names carry an
"SD_SRAM_" or "DD_SRAM_" prefix. See the variable lookup files inside each zip.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import hashlib
import os
import zipfile
from pathlib import Path

import pandas as pd
import requests

BASE = "https://www.ers.usda.gov"
ZIPS = {
    "sram": "/media/29395/2025-snap-authorized-retailer-access-map-sram-data.zip",
    "lram": "/media/5627/2019-large-retailer-access-map-lram-formerly-known-as-the-food-access-research-atlas-fara-data.zip",
}
TABLES = {
    ("sram", "general"): "SRAM General Tract Characteristics Data.csv",
    ("sram", "straight"): "SRAM Straight Line Distance Data.csv",
    ("sram", "driving"): "SRAM Driving Distance Data.csv",
    ("lram", "all"): "Food Access Research Atlas.csv",
}
TRACT_COL = {"sram": "CensusTract20", "lram": "CensusTract"}
TRACT_VINTAGE = {"sram": 2020, "lram": 2010}
DATA_YEAR = {"sram": 2025, "lram": 2019}


def default_raw_dir():
    root = os.environ.get("CKM_DATA_DIR")
    return Path(root) / "food_access" / "raw" if root else Path("data") / "food_access" / "raw"


def download(product="sram", raw_dir=None, force=False):
    raw = Path(raw_dir) if raw_dir else default_raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    path = ZIPS[product]
    dest = raw / Path(path).name
    if force or not dest.exists():
        print(f"downloading {BASE}{path}")
        r = requests.get(BASE + path, timeout=600, headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        dest.write_bytes(r.content)
        with open(raw / "MANIFEST.tsv", "a", encoding="utf-8") as f:
            f.write(f"{product}\t{dest.name}\t{len(r.content)}\t{hashlib.sha256(r.content).hexdigest()}\t"
                    f"{BASE + path}\n")
    return dest


def load(product="sram", table=None, raw_dir=None, path=None):
    """Read one table from the product's zip. table: 'general', 'straight' or 'driving' for SRAM (default
    'straight'); ignored for LRAM. Adds 'geoid' (11-digit tract), 'tract_vintage' and 'data_year'."""
    table = table or ("straight" if product == "sram" else "all")
    z = Path(path) if path else download(product, raw_dir)
    with zipfile.ZipFile(z) as zf, zf.open(TABLES[(product, table)]) as fh:
        df = pd.read_csv(fh, dtype={TRACT_COL[product]: str}, encoding="latin-1", low_memory=False)
    return tidy(df, product)


def tidy(df, product):
    df = df.copy()
    df.insert(0, "geoid", df[TRACT_COL[product]].astype(str).str.strip().str.zfill(11))
    df["tract_vintage"] = TRACT_VINTAGE[product]
    df["data_year"] = DATA_YEAR[product]
    return df


def sram(raw_dir=None, path=None, tables=("general", "straight", "driving")):
    """All SRAM tables joined on geoid (distance columns already carry SD_/DD_ prefixes)."""
    out = None
    for t in tables:
        d = load("sram", t, raw_dir, path)
        if out is None:
            out = d
        else:
            keep = ["geoid"] + [c for c in d.columns if c not in out.columns]
            out = out.merge(d[keep], on="geoid", how="outer", validate="one_to_one")
    return out
