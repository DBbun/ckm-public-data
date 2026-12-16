"""EPA Fused Air Quality Surface using Downscaling (FAQSD): daily PM2.5 and ozone at census-tract centroids,
reduced to annual tract values.

Source page (read 2026-12-16): https://www.epa.gov/hesc/rsig-related-downloadable-data-files (section "FAQSD").
A Bayesian space-time downscaler fuses monitor data (NAMS/SLAMS) with 12-km CMAQ model output. Contiguous US only.
Files (gzip text, about 450-540 MB each):
  {year}_pm25_daily_average.txt.gz             24-hour average PM2.5, ug/m3
  {year}_ozone_daily_8hour_maximum.txt.gz      daily maximum 8-hour ozone, ppb
  2002-2019: 2010 census tracts. 2020-2022: 2020 census tracts, plus "_2010_census" files on 2010 tracts.
Columns: Date (YYYY/MM/DD), FIPS (11-digit tract), Longitude, Latitude, value, value standard error.

annual() streams a file in chunks and returns one row per tract: days with data, mean, maximum, days above the
daily standard (PM2.5 24-hour NAAQS 35 ug/m3; ozone 8-hour NAAQS 70 ppb), mean standard error, and for ozone the
4th-highest daily maximum (the statistic in the ozone standard; a single-year value, not a 3-year design value).
These are modeled estimates, not monitor readings.
Connecticut tracts in the 2020-tract files carry the 2020 county codes (09001-09015); use geo.ct_tract_crosswalk()
before joining to 2022-geography sources (SVI 2022, ACS 2022+). Checked on the 2022 PM2.5 file: 83,776 tracts, 365
days each, read and reduced in about 11 seconds after a 24-minute download.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = "https://ofmpub.epa.gov/rsig/rsigserver?data/FAQSD/outputs/"
POLLUTANTS = {"pm25": "pm25_daily_average", "ozone": "ozone_daily_8hour_maximum"}
UNITS = {"pm25": "ug/m3", "ozone": "ppb"}
DAILY_STANDARD = {"pm25": 35.0, "ozone": 70.0}
YEARS = range(2002, 2023)
TRACTS_2020_FROM = 2020


def default_raw_dir():
    root = os.environ.get("CKM_DATA_DIR")
    return Path(root) / "epa_faqsd" / "raw" if root else Path("data") / "epa_faqsd" / "raw"


def file_name(pollutant, year, tracts=None):
    """tracts: 2010 or 2020. Default: 2020 from 2020 on, else 2010."""
    if pollutant not in POLLUTANTS or year not in YEARS:
        raise KeyError(f"no FAQSD file for {pollutant!r}, {year}")
    tracts = tracts or (2020 if year >= TRACTS_2020_FROM else 2010)
    if tracts == 2020 and year < TRACTS_2020_FROM:
        raise KeyError(f"FAQSD {year} is available on 2010 tracts only")
    suffix = "_2010_census" if (tracts == 2010 and year >= TRACTS_2020_FROM) else ""
    return f"{year}_{POLLUTANTS[pollutant]}{suffix}.txt.gz", tracts


def download(pollutant, year, tracts=None, raw_dir=None, force=False):
    raw = Path(raw_dir) if raw_dir else default_raw_dir()
    raw.mkdir(parents=True, exist_ok=True)
    name, _ = file_name(pollutant, year, tracts)
    dest = raw / name
    if force or not dest.exists():
        print(f"downloading {BASE}{name} (about 500 MB)")
        h, n, tmp = hashlib.sha256(), 0, dest.with_suffix(".part")
        with requests.get(BASE + name, stream=True, timeout=600) as r, open(tmp, "wb") as f:
            r.raise_for_status()
            for ch in r.iter_content(1 << 20):
                f.write(ch)
                h.update(ch)
                n += len(ch)
        with open(tmp, "rb") as f:
            if f.read(2) != b"\x1f\x8b":
                tmp.unlink()
                raise ValueError(f"{name}: download is not a gzip file")
        tmp.replace(dest)
        with open(raw / "MANIFEST.tsv", "a", encoding="utf-8") as f:
            f.write(f"{pollutant}\t{year}\t{name}\t{n}\t{h.hexdigest()}\t{BASE + name}\n")
    return dest


def annual(pollutant, year, tracts=None, raw_dir=None, path=None, months=None, chunksize=2_000_000):
    """Annual (or selected-months, e.g. months=range(5, 10) for May-September) values per tract."""
    name, vintage = file_name(pollutant, year, tracts)
    p = Path(path) if path else download(pollutant, year, tracts, raw_dir)
    thr = DAILY_STANDARD[pollutant]
    sums, tops, coords = [], [], []
    reader = pd.read_csv(p, compression="gzip", usecols=[0, 1, 2, 3, 4, 5], header=0,
                         names=["date", "geoid", "lon", "lat", "value", "se"],
                         dtype={"date": str, "geoid": str}, chunksize=chunksize)
    for ch in reader:
        if months is not None:
            ch = ch[ch["date"].str[5:7].astype(int).isin(list(months))]
        ch = ch[ch["value"].notna()]
        g = ch.assign(over=ch["value"] > thr).groupby("geoid")
        sums.append(pd.DataFrame({"n_days": g.size(), "sum": g["value"].sum(), "max": g["value"].max(),
                                  "days_over": g["over"].sum(), "se_sum": g["se"].sum()}))
        coords.append(g[["lon", "lat"]].first())
        if pollutant == "ozone":
            tops.append(ch.sort_values("value", ascending=False).groupby("geoid").head(4)[["geoid", "value"]])
    s = pd.concat(sums).groupby(level=0).agg({"n_days": "sum", "sum": "sum", "max": "max", "days_over": "sum",
                                              "se_sum": "sum"})
    out = pd.DataFrame({"n_days": s["n_days"].astype(int), f"{pollutant}_mean": s["sum"] / s["n_days"],
                        f"{pollutant}_max": s["max"], f"{pollutant}_days_over": s["days_over"].astype(int),
                        f"{pollutant}_se_mean": s["se_sum"] / s["n_days"]})
    if pollutant == "ozone":                     # each chunk kept its top 4 per tract; the 4th of the union is exact
        top = pd.concat(tops).sort_values("value", ascending=False)
        top["rank"] = top.groupby("geoid").cumcount()
        out["ozone_4th_max"] = top[top["rank"] == 3].set_index("geoid")["value"].reindex(out.index)
    c = pd.concat(coords)
    out = out.join(c[~c.index.duplicated()])
    out.index.name = "geoid"
    out = out.reset_index()
    out["year"], out["tract_vintage"], out["months"] = year, vintage, "all" if months is None else \
        ",".join(str(m) for m in months)
    return out
