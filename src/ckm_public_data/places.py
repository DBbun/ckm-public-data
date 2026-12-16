"""CDC PLACES (model-based small-area estimates from BRFSS) via the data.cdc.gov Socrata API.

Dataset IDs for each release (data year in the 'year' field; usually 2 years earlier) and geography level were taken
from the data.cdc.gov catalog on 2026-12-16. Fields in every row: year, stateabbr, locationid (county FIPS, tract
GEOID, ZCTA or place code), locationname, measureid, measure, data_value, low/high_confidence_limit,
data_value_type / datavaluetypeid (CrdPrv crude prevalence; AgeAdjPrv age-adjusted, county and place only),
totalpopulation, totalpop18plus. Tract rows also carry countyfips.

Kidney disease: measure KIDNEY ("chronic kidney disease among adults") is in the 2023 release and earlier, and is not
in the 2024 or 2025 releases (checked 2026-12-16). Social-needs measures (FOODINSECU, HOUSINSECU, LACKTRPT, ...) are in
the 2024-2025 releases. Use measures_in() to check a release before relying on a measure.

County files also contain a national row (stateabbr "US", locationid "59"); fetch() drops it unless
keep_national=True. Social-needs measures come from an optional BRFSS module, so they cover only the states that ran it
(FOODINSECU: 41 states in the 2025 county release, checked 2026-12-16).

Estimates are model-based (multilevel regression and poststratification; Zhang X et al., Am J Epidemiol 2014;
PMID 24598867), not direct survey estimates: neighboring areas share information, which matters when they are used as
exposures or outcomes in further models.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import os
from pathlib import Path

import pandas as pd
import requests

API = "https://data.cdc.gov/resource/{id}.json"
DATASETS = {   # (release year, level): Socrata dataset id
    (2020, "county"): "dv4u-3x3q", (2020, "tract"): "4ai3-zynv", (2020, "zcta"): "fbbf-hgkc", (2020, "place"): "q8xq-ygsk",
    (2021, "county"): "pqpp-u99h", (2021, "tract"): "373s-ayzu", (2021, "zcta"): "s85h-9xpy", (2021, "place"): "q8ig-wwk9",
    (2022, "county"): "duw2-7jbt", (2022, "tract"): "nw2y-v4gm", (2022, "zcta"): "gd4x-jyhw", (2022, "place"): "epbn-9bv3",
    (2023, "county"): "h3ej-a9ec", (2023, "tract"): "em5e-5hvn", (2023, "zcta"): "9umn-c3jf", (2023, "place"): "krqc-563j",
    (2024, "county"): "fu4u-a9bh", (2024, "tract"): "ai6z-tcin", (2024, "zcta"): "4r2x-hcfq", (2024, "place"): "sd8v-uq83",
    (2025, "county"): "swc5-untb", (2025, "tract"): "cwsq-ngmh", (2025, "zcta"): "qnzd-25i4", (2025, "place"): "eav7-hnsx",
}
LATEST = 2025
ID_WIDTH = {"county": 5, "tract": 11, "zcta": 5}
CKM_MEASURES = ["DIABETES", "BPHIGH", "CHD", "STROKE", "KIDNEY", "OBESITY", "HIGHCHOL", "CSMOKING", "LPA", "ACCESS2",
                "CHECKUP", "BPMED", "FOODINSECU", "FOODSTAMP", "HOUSINSECU", "LACKTRPT"]
KEEP = ["year", "stateabbr", "locationid", "locationname", "countyfips", "measureid", "datavaluetypeid", "data_value",
        "low_confidence_limit", "high_confidence_limit", "totalpopulation", "totalpop18plus"]
NUMERIC = ["data_value", "low_confidence_limit", "high_confidence_limit", "totalpopulation", "totalpop18plus"]


def dataset_id(level="county", release=LATEST):
    try:
        return DATASETS[(release, level)]
    except KeyError:
        raise KeyError(f"no PLACES dataset for release {release}, level {level!r}") from None


def _where(measures=None, value_type="CrdPrv", states=None):
    parts = []
    if measures:
        parts.append("measureid in(" + ",".join(f"'{m}'" for m in measures) + ")")
    if value_type:
        parts.append(f"datavaluetypeid='{value_type}'")
    if states:
        parts.append("stateabbr in(" + ",".join(f"'{s}'" for s in states) + ")")
    return " AND ".join(parts)


def _get(url, params, token, session):
    headers = {"X-App-Token": token} if token else {}
    r = (session or requests).get(url, params=params, headers=headers, timeout=120)
    r.raise_for_status()
    return r.json()


def measures_in(level="county", release=LATEST, token=None, session=None):
    """Measure IDs present in a release (one small grouped query)."""
    rows = _get(API.format(id=dataset_id(level, release)),
                {"$select": "measureid", "$group": "measureid", "$limit": 1000},
                token or os.environ.get("SOCRATA_APP_TOKEN"), session)
    return sorted(r["measureid"] for r in rows)


def fetch(level="county", release=LATEST, measures=None, value_type="CrdPrv", states=None, page=50_000,
          token=None, session=None, cache_dir=None, keep_national=False):
    """Long-format PLACES rows (one row per area and measure), numeric columns parsed, IDs zero-padded.

    value_type: 'CrdPrv' (crude; all levels) or 'AgeAdjPrv' (county and place only); None for both.
    Set SOCRATA_APP_TOKEN (free) to avoid throttling on large tract downloads. With cache_dir, results are saved as
    CSV and reused."""
    token = token or os.environ.get("SOCRATA_APP_TOKEN")
    cache = None
    if cache_dir:
        key = f"places_{release}_{level}_{value_type}_{'-'.join(measures or ['all'])}_{'-'.join(states or ['US'])}.csv.gz"
        cache = Path(cache_dir) / key
        if cache.exists():
            return tidy(pd.read_csv(cache, dtype=str), level, keep_national)
    url = API.format(id=dataset_id(level, release))
    params = {"$where": _where(measures, value_type, states), "$order": ":id", "$limit": page}
    rows, offset = [], 0
    while True:
        batch = _get(url, {**params, "$offset": offset}, token, session)
        rows.extend(batch)
        if len(batch) < page:
            break
        offset += page
    df = pd.DataFrame(rows)
    df = df[[c for c in KEEP if c in df.columns]]
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, index=False, compression="gzip")
    return tidy(df, level, keep_national)


def tidy(df, level, keep_national=False):
    df = df.copy()
    if not keep_national and "stateabbr" in df:
        df = df[df["stateabbr"] != "US"]
    for c in NUMERIC:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    width = ID_WIDTH.get(level)
    if width and "locationid" in df:
        df["locationid"] = df["locationid"].astype(str).str.strip().str.zfill(width)
    if "countyfips" in df:
        df["countyfips"] = df["countyfips"].astype(str).str.strip().str.zfill(5)
    if "year" in df:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
    return df


def wide(df, ci=False):
    """One row per area, one column per measure (percent). With ci=True, adds <MEASURE>_lo and <MEASURE>_hi.
    The data year of each measure is in columns <MEASURE>_year (measures in one release can differ in data year)."""
    if df.duplicated(["locationid", "measureid"]).any():
        raise ValueError("more than one row per area and measure: filter to one value_type first")
    attrs = [c for c in ("stateabbr", "locationname", "countyfips", "totalpopulation", "totalpop18plus") if c in df]
    parts = [df.pivot(index="locationid", columns="measureid", values="data_value")]
    if ci:
        parts.append(df.pivot(index="locationid", columns="measureid", values="low_confidence_limit").add_suffix("_lo"))
        parts.append(df.pivot(index="locationid", columns="measureid", values="high_confidence_limit").add_suffix("_hi"))
    res = pd.concat(parts, axis=1)
    res.columns.name = None
    res = df.drop_duplicates("locationid").set_index("locationid")[attrs].join(res).reset_index()
    for m, y in df.groupby("measureid")["year"].first().items():
        res[f"{m}_year"] = y
    return res
