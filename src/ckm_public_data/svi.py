"""CDC/ATSDR Social Vulnerability Index (SVI): download and load the national CSV files.

Download URL pattern (read from the ATSDR SVI download page's form on 2026-12-16):
  https://svi2.cdc.gov/webapi/Documents/download?year={year}&type=csv&category={category}&name={name}
  county: category states_counties, name SVI_{year}_US_COUNTY
  tract:  category states,          name SVI_{year}_US
  zcta:   category zcta,            name SVI_{year}_US_ZCTA   (2022 only)
Checked for 2020 and 2022 (county and tract) and 2022 (ZCTA). 2022 is the latest release (2018-2022 ACS).

"United States" files rank every county (or tract) against all others in the nation; state files (not handled here)
rank within a state. Key fields: FIPS (county 5, tract 11 digits; the ZCTA in ZCTA files), ST_ABBR, E_TOTPOP, RPL_THEMES (overall percentile
ranking, 0-1), RPL_THEME1-4 (socioeconomic; household characteristics; racial and ethnic minority status; housing type
and transportation), EP_* (percent estimates, for example EP_POV150, EP_UNINSUR, EP_NOVEH), F_* flags. -999 means not
available and is set to missing. Percentile rankings are not comparable across SVI years (ATSDR guidance).

SVI 2022 uses 2022 geography: Connecticut counties are the 9 planning regions (09110-09190), so Connecticut tracts
do not match 2020-geography sources such as USDA SRAM until linked with geo.ct_tract_crosswalk().

The ATSDR site carries a court-order restoration notice saying content may be modified or removed: keep the
downloaded files (download() writes a SHA-256 manifest).

Citation: Flanagan BE et al. A Social Vulnerability Index for Disaster Management. J Homeland Secur Emerg Manag
2011; doi 10.2202/1547-7355.1792.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://svi2.cdc.gov/webapi/Documents/download?year={year}&type=csv&category={category}&name={name}"
FILES = {"county": ("states_counties", "SVI_{year}_US_COUNTY"), "tract": ("states", "SVI_{year}_US"),
         "zcta": ("zcta", "SVI_{year}_US_ZCTA")}
YEARS = (2020, 2022)
LATEST = 2022
ID_WIDTH = {"county": 5, "tract": 11, "zcta": 5}
THEMES = {"RPL_THEMES": "svi_overall", "RPL_THEME1": "svi_socioeconomic", "RPL_THEME2": "svi_household",
          "RPL_THEME3": "svi_minority_language", "RPL_THEME4": "svi_housing_transport"}
MISSING = -999


def default_raw_dir():
    root = os.environ.get("CKM_DATA_DIR")
    return Path(root) / "svi" / "raw" if root else Path("data") / "svi" / "raw"


def url(level="county", year=LATEST):
    if (level, year) == ("zcta", 2020) or year not in YEARS or level not in FILES:
        raise KeyError(f"no national SVI file for level {level!r}, year {year}")
    category, name = FILES[level]
    return URL.format(year=year, category=category, name=name.format(year=year))


def download(level="county", year=LATEST, raw_dir=None, force=False):
    raw = Path(raw_dir) if raw_dir else default_raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    dest = raw / f"SVI_{year}_{level}.csv"
    if force or not dest.exists():
        u = url(level, year)
        print(f"downloading {u}")
        r = requests.get(u, timeout=300)
        r.raise_for_status()
        if not r.content[:200].decode("latin-1").count(","):
            raise ValueError(f"SVI download did not return CSV ({r.headers.get('Content-Type')})")
        dest.write_bytes(r.content)
        h = hashlib.sha256(r.content).hexdigest()
        with open(raw / "MANIFEST.tsv", "a", encoding="utf-8") as f:
            f.write(f"{level}\t{year}\t{dest.name}\t{len(r.content)}\t{h}\t{u}\n")
    return dest


def load(level="county", year=LATEST, raw_dir=None, path=None):
    """Read an SVI CSV, set -999 to missing, zero-pad the ID into 'geoid', and add readable theme names."""
    p = Path(path) if path else download(level, year, raw_dir)
    df = pd.read_csv(p, dtype={"FIPS": str, "STCNTY": str, "ST": str, "STATE": str}, encoding="utf-8-sig",
                     encoding_errors="replace", low_memory=False)          # files start with a UTF-8 BOM
    return tidy(df, level, year)


def tidy(df, level, year):
    df = df.copy()
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num] == MISSING, np.nan)
    df = df.copy()                                                         # consolidate after the column-wise mask
    extra = {name: df[src] for src, name in THEMES.items() if src in df}
    extra["svi_year"] = year
    geoid = df["FIPS"].astype(str).str.strip().str.zfill(ID_WIDTH[level]).rename("geoid")   # FIPS holds the ZCTA too
    return pd.concat([geoid, df, pd.DataFrame(extra, index=df.index)], axis=1)
