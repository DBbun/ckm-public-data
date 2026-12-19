"""Census Small Area Health Insurance Estimates (SAHIE): download, load, and a county table of uninsured rates.

Source: U.S. Census Bureau, SAHIE program, county and state CSV files,
  https://www2.census.gov/programs-surveys/sahie/datasets/time-series/estimates-acs/sahie-{year}-csv.zip
Checked 2026-12-18: the latest file is 2024 (released August 2026, "sahie_2024.csv"). Each file opens with a text
header describing the layout; the data start at the line beginning "year,".

Estimates are model-based (ACS survey data combined with administrative records), not direct counts. Margins of
error are published at the 90% confidence level. County rows (geocat 50) exist only for all races (racecat 0).
Categories used here:
  agecat  0 under 65, 1 18-64, 2 40-64, 3 50-64, 4 under 19, 5 21-64
  iprcat  0 all incomes, 1 <= 200% of poverty, 2 <= 250%, 3 <= 138% (the Medicaid expansion income limit),
          4 <= 400%, 5 138-400%
  sexcat  0 both, 1 male, 2 female
PCTUI = percent uninsured in the group; pctui_moe = its 90% margin of error. Kalawao County, HI (15005) is N/A.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import hashlib
import io
import os
import zipfile
from pathlib import Path

import pandas as pd
import requests

URL = "https://www2.census.gov/programs-surveys/sahie/datasets/time-series/estimates-acs/sahie-{year}-csv.zip"
LATEST = 2024
KEEP = ["year", "statefips", "countyfips", "geocat", "agecat", "racecat", "sexcat", "iprcat", "NIPR", "NUI",
        "PCTUI", "pctui_moe", "state_name", "county_name"]


def default_raw_dir():
    root = os.environ.get("CKM_DATA_DIR")
    return Path(root) / "sahie" / "raw" if root else Path("data") / "sahie" / "raw"


def download(year=LATEST, raw_dir=None, force=False):
    raw = Path(raw_dir) if raw_dir else default_raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / f"sahie-{year}-csv.zip"
    if force or not dest.exists():
        url = URL.format(year=year)
        print(f"downloading {url} (about 14 MB)")
        r = requests.get(url, timeout=600)
        r.raise_for_status()
        if not zipfile.is_zipfile(io.BytesIO(r.content)):
            raise ValueError(f"SAHIE download is not a zip file ({r.headers.get('Content-Type')})")
        dest.write_bytes(r.content)
        h = hashlib.sha256(r.content).hexdigest()
        with open(raw / "MANIFEST.tsv", "a", encoding="utf-8") as f:
            f.write(f"{pd.Timestamp.now():%Y-%m-%d}\t{dest.name}\t{len(r.content)}\t{h}\t{url}\n")
    return dest


def read_text(text):
    """Parse the SAHIE CSV text: skip the layout header, keep the columns in KEEP, strip padding."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith("year,"))
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])), dtype=str, skipinitialspace=True)
    df = df[[c for c in KEEP if c in df.columns]].copy()
    for c in df.columns:
        df[c] = df[c].str.strip()
    for c in ("geocat", "agecat", "racecat", "sexcat", "iprcat"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    for c in ("NIPR", "NUI", "PCTUI", "pctui_moe"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["geoid"] = df["statefips"].str.zfill(2) + df["countyfips"].str.zfill(3)
    return df


def load(year=LATEST, raw_dir=None, path=None):
    """All rows of one SAHIE year (states and counties), with a 5-digit 'geoid' (state rows end in 000)."""
    p = Path(path) if path else download(year, raw_dir)
    if zipfile.is_zipfile(p):
        with zipfile.ZipFile(p) as z:
            name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
            text = z.read(name).decode("latin-1")
    else:
        text = Path(p).read_text(encoding="latin-1")
    return read_text(text)


GROUPS = {"uninsured_18_64": (1, 0), "uninsured_18_64_le138": (1, 3), "uninsured_under65": (0, 0)}


def county_table(df):
    """One row per county: percent uninsured (and 90% MOE) for adults 18-64, adults 18-64 at or below 138% of
    poverty, and everyone under 65. Both sexes, all races. Kalawao, HI is dropped."""
    c = df[(df["geocat"] == 50) & (df["racecat"] == 0) & (df["sexcat"] == 0) & (df["geoid"] != "15005")]
    out = pd.DataFrame(index=pd.Index(sorted(c["geoid"].unique()), name="geoid"))
    for name, (age, ipr) in GROUPS.items():
        g = c[(c["agecat"] == age) & (c["iprcat"] == ipr)].set_index("geoid")
        out[name] = g["PCTUI"]
        out[name + "_moe90"] = g["pctui_moe"]
    return out.reset_index()
