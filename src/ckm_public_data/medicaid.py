"""State Medicaid expansion under the Affordable Care Act: status and implementation date by state, for the
staggered-adoption (difference-in-differences) analyses of the design.

Source: KFF, "Status of State Medicaid Expansion Decisions" and the state indicator "State Activity Around Expanding
Medicaid Under the Affordable Care Act", decisions as of November 2026, saved 2026-12-17:
  https://www.kff.org/health-reform/state-indicator/state-activity-around-expanding-medicaid-under-the-affordable-care-act/
The dates are public facts; they are kept here as a dated table (SNAPSHOT) rather than scraped, so results do not change
when the web page does. To use a newer list, pass a CSV with the same columns to load(path=...).

Coding notes:
- 41 jurisdictions (40 states and DC) adopted; 10 states had not as of the snapshot.
- implementation_date is when expanded coverage began. Maine's coverage was later made retroactive to July 2, 2018;
  the table keeps the KFF implementation date (January 10, 2019).
- cohort_year (for staggered designs) is the first calendar year with expanded coverage for the whole year: the
  implementation year if coverage began on January 1, otherwise the next year. Partial years can be dropped or coded
  as treated in sensitivity analyses (column partial_year).
- Caveats for causal use: several states covered some low-income adults before 2014 through waivers or early
  options (for example California, Connecticut, DC, Minnesota, New Jersey and Washington), and Wisconsin did not
  expand but covers adults up to 100% of poverty. Treat these as sensitivity exclusions.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
from pathlib import Path

import pandas as pd

from .usrds import STATE_FIPS

SNAPSHOT = "2026-11"
SOURCE_URL = ("https://www.kff.org/health-reform/state-indicator/"
              "state-activity-around-expanding-medicaid-under-the-affordable-care-act/")

# state: (implementation date as YYYY-MM-DD or None if not adopted, adopted by ballot initiative)
EXPANSION = {
    "Alabama": (None, False), "Alaska": ("2015-09-01", False), "Arizona": ("2014-01-01", False),
    "Arkansas": ("2014-01-01", False), "California": ("2014-01-01", False), "Colorado": ("2014-01-01", False),
    "Connecticut": ("2014-01-01", False), "Delaware": ("2014-01-01", False),
    "District of Columbia": ("2014-01-01", False), "Florida": (None, False), "Georgia": (None, False),
    "Hawaii": ("2014-01-01", False), "Idaho": ("2020-01-01", True), "Illinois": ("2014-01-01", False),
    "Indiana": ("2015-02-01", False), "Iowa": ("2014-01-01", False), "Kansas": (None, False),
    "Kentucky": ("2014-01-01", False), "Louisiana": ("2016-07-01", False), "Maine": ("2019-01-10", True),
    "Maryland": ("2014-01-01", False), "Massachusetts": ("2014-01-01", False), "Michigan": ("2014-04-01", False),
    "Minnesota": ("2014-01-01", False), "Mississippi": (None, False), "Missouri": ("2021-10-01", True),
    "Montana": ("2016-01-01", False), "Nebraska": ("2020-10-01", True), "Nevada": ("2014-01-01", False),
    "New Hampshire": ("2014-08-15", False), "New Jersey": ("2014-01-01", False), "New Mexico": ("2014-01-01", False),
    "New York": ("2014-01-01", False), "North Carolina": ("2023-12-01", False), "North Dakota": ("2014-01-01", False),
    "Ohio": ("2014-01-01", False), "Oklahoma": ("2021-07-01", True), "Oregon": ("2014-01-01", False),
    "Pennsylvania": ("2015-01-01", False), "Rhode Island": ("2014-01-01", False), "South Carolina": (None, False),
    "South Dakota": ("2023-07-01", True), "Tennessee": (None, False), "Texas": (None, False),
    "Utah": ("2020-01-01", True), "Vermont": ("2014-01-01", False), "Virginia": ("2019-01-01", False),
    "Washington": ("2014-01-01", False), "West Virginia": ("2014-01-01", False), "Wisconsin": (None, False),
    "Wyoming": (None, False),
}
COLUMNS = ["state", "state_fips", "adopted", "implementation_date", "ballot_initiative"]


def _snapshot_frame():
    rows = [(s, STATE_FIPS[s], d is not None, d, b) for s, (d, b) in EXPANSION.items()]
    return pd.DataFrame(rows, columns=COLUMNS)


def load(path=None):
    """One row per state and DC: adoption, implementation date, cohort year.

    path: optional CSV with columns state, implementation_date (empty if not adopted) and optionally
    ballot_initiative, to replace the built-in snapshot.
    """
    if path is None:
        df = _snapshot_frame()
    else:
        df = pd.read_csv(Path(path), dtype=str, keep_default_na=False)
        missing = {"state", "implementation_date"} - set(df.columns)
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        df["state"] = df["state"].str.strip()
        unknown = sorted(set(df["state"]) - set(STATE_FIPS))
        if unknown:
            raise ValueError(f"{path}: unknown state names {unknown}")
        df["state_fips"] = df["state"].map(STATE_FIPS)
        df["implementation_date"] = df["implementation_date"].str.strip().replace("", None)
        df["adopted"] = df["implementation_date"].notna()
        b = df["ballot_initiative"] if "ballot_initiative" in df else pd.Series("", index=df.index)
        df["ballot_initiative"] = b.astype(str).str.strip().str.lower().isin(["true", "yes", "1"]) | \
            b.astype(str).str.lower().str.startswith("yes")
        df = df[COLUMNS]
    df = df.copy()
    df["implementation_date"] = pd.to_datetime(df["implementation_date"])
    d = df["implementation_date"]
    jan1 = (d.dt.month == 1) & (d.dt.day == 1)
    df["partial_year"] = df["adopted"] & ~jan1
    df["cohort_year"] = (d.dt.year + (~jan1).astype(int)).astype("Int64")
    if df["state_fips"].duplicated().any():
        raise ValueError("duplicate states")
    return df.sort_values("state_fips").reset_index(drop=True)


def state_year_panel(years, df=None):
    """State-by-year panel for staggered designs.

    expanded: coverage in effect for the whole year (year >= cohort_year); partial: expansion began during the year.
    Never-adopting states have cohort_year missing (the never-treated comparison group).
    """
    df = load() if df is None else df
    panel = df[["state", "state_fips", "cohort_year", "implementation_date"]].merge(
        pd.DataFrame({"year": list(years)}), how="cross")
    cy = panel["cohort_year"]
    panel["expanded"] = (cy.notna() & (panel["year"] >= cy.fillna(10**6))).astype(bool)
    iy = panel["implementation_date"].dt.year
    panel["partial"] = (iy == panel["year"]) & (panel["implementation_date"].dt.dayofyear > 1)
    return panel.drop(columns="implementation_date")
