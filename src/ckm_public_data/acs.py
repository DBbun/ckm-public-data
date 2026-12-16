"""American Community Survey 5-year estimates from the Census Data API.

The API now requires a key for every data request (requests without one are redirected to a "Missing Key" page;
checked 2026-12-16). Get a free key at https://api.census.gov/data/key_signup.html and set CENSUS_API_KEY. Variable
metadata (variables/*.json) does not need a key. The latest 5-year release on the API is 2024 (2020-2024 data); 2025
was not yet published on 2026-12-16.

Geographies: state, county, tract (fetched one state at a time), zcta (national). Up to 50 variables per request, so
longer lists are split. Census "annotation" sentinels (-666666666, -999999999, -888888888, -555555555, -333333333,
-222222222) are set to missing. Margins of error are the same names with 'M' in place of the final 'E'.

DEFAULT_VARS are general place descriptors; POSTSTRAT_GROUPS are the tables used as population margins for MRP and
synthetic cohorts (B01001 sex by age; B03002 Hispanic or Latino origin by race).

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import os
import re

import numpy as np
import pandas as pd
import requests

API = "https://api.census.gov/data/{year}/acs/acs5"
LATEST = 2024
MAX_VARS = 50
STATE_FIPS = ["01", "02", "04", "05", "06", "08", "09", "10", "11", "12", "13", "15", "16", "17", "18", "19", "20",
              "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "33", "34", "35", "36", "37",
              "38", "39", "40", "41", "42", "44", "45", "46", "47", "48", "49", "50", "51", "53", "54", "55", "56"]
DEFAULT_VARS = {
    "B01003_001E": "pop_total",
    "B19013_001E": "median_household_income",
    "B17001_001E": "poverty_universe",
    "B17001_002E": "pop_below_poverty",
    "B08201_001E": "households",
    "B08201_002E": "households_no_vehicle",
}
POSTSTRAT_GROUPS = ("B01001", "B03002")


class MissingKey(RuntimeError):
    pass


def _key(key):
    k = key or os.environ.get("CENSUS_API_KEY")
    if not k:
        raise MissingKey("The Census Data API requires a key: set CENSUS_API_KEY "
                         "(free: https://api.census.gov/data/key_signup.html)")
    return k


def _request(year, get, geo_for, geo_in, key, session):
    params = {"get": ",".join(get), "for": geo_for, "key": key}
    if geo_in:
        params["in"] = geo_in
    r = (session or requests).get(API.format(year=year), params=params, timeout=120)
    r.raise_for_status()
    if "missing_key" in getattr(r, "url", "") or r.text.lstrip().startswith("<"):
        raise MissingKey("Census API returned an HTML page instead of data: check CENSUS_API_KEY")
    rows = r.json()
    return pd.DataFrame(rows[1:], columns=rows[0])


def _geo(level, state):
    if level == "state":
        return "state:*", None
    if level == "county":
        return "county:*", (f"state:{state}" if state else None)
    if level == "tract":
        return "tract:*", f"state:{state}"
    if level == "zcta":
        return "zip code tabulation area:*", None
    raise ValueError(f"unknown level {level!r}")


def fetch(variables=DEFAULT_VARS, level="county", year=LATEST, states=None, groups=(), moe=False, key=None,
          session=None):
    """ACS 5-year estimates as one row per area. variables: list or {code: friendly name}. groups: table IDs fetched
    whole with group(...). Adds 'geoid' (state 2, county 5, tract 11, zcta 5 digits) and 'acs_year'."""
    key = _key(key)
    names = dict(variables) if isinstance(variables, dict) else {v: v for v in variables}
    codes = list(names)
    if moe:
        codes += [c[:-1] + "M" for c in codes if c.endswith("E")]
    chunks = [codes[i:i + MAX_VARS] for i in range(0, len(codes), MAX_VARS)] + [[f"group({g})"] for g in groups]
    loop = (states or STATE_FIPS) if level == "tract" else (states or [None])
    frames = []
    for st in loop:
        geo_for, geo_in = _geo(level, st)
        part = None
        for ch in chunks:
            d = _request(year, ch, geo_for, geo_in, key, session)
            d = d.loc[:, ~d.columns.str.endswith(("EA", "MA"))]          # drop annotation columns of groups
            geo_cols = [c for c in d.columns if c in ("state", "county", "tract", "zip code tabulation area")]
            d = d.drop(columns=[c for c in ("GEO_ID", "NAME") if c in d and part is not None])
            part = d if part is None else part.merge(d, on=geo_cols, how="outer")
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    return tidy(df, level, year, names)


def tidy(df, level, year, names=None):
    df = df.copy()
    if level == "state":
        df.insert(0, "geoid", df["state"].str.zfill(2))
    elif level == "county":
        df.insert(0, "geoid", df["state"].str.zfill(2) + df["county"].str.zfill(3))
    elif level == "tract":
        df.insert(0, "geoid", df["state"].str.zfill(2) + df["county"].str.zfill(3) + df["tract"].str.zfill(6))
    elif level == "zcta":
        df.insert(0, "geoid", df["zip code tabulation area"].str.zfill(5))
    est = [c for c in df.columns if re.fullmatch(r"[A-Z]\d{5}[A-Z]{0,2}_\d{3}[EM]", c)]
    if est:
        v = df[est].apply(pd.to_numeric, errors="coerce")
        df[est] = v.mask(v <= -222222222, np.nan)                       # Census annotation sentinels
    df = df.copy()
    if names:
        df = df.rename(columns={k: v for k, v in names.items() if k != v})
    df["acs_year"] = year
    return df


def variable_label(code, year=LATEST, session=None):
    """Label of an ACS variable from the API's metadata (no key needed)."""
    r = (session or requests).get(f"{API.format(year=year)}/variables/{code}.json", timeout=60)
    r.raise_for_status()
    return r.json()["label"]
