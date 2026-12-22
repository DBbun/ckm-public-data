"""Geography helpers.

Connecticut: in 2022 the Census Bureau replaced Connecticut's 8 counties (09001-09015) with 9 planning regions
(09110-09190) as county equivalents. Sources built on 2022+ geography (SVI 2022, ACS 2022 and later) use the new
county codes; sources that keep 2020 geography (USDA SRAM, CensusTract20) use the old ones. The 6-digit tract code is
the same in both: checked on 2026-12-16, all 879 Connecticut tracts in SVI 2022 and SRAM 2025 match one-to-one on it.
ct_tract_crosswalk() builds the link from the two ID sets and stops if any match is not one-to-one.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5.
"""
import pandas as pd

CT = "09"


def ct_tract_crosswalk(geoids_2020, geoids_2022):
    """Link Connecticut tract GEOIDs between 2020 county-based and 2022 planning-region-based codes. Water-only tracts
    (codes 99xxxx, no residents) are left out: their codes repeat across counties, so they cannot be linked by code."""
    def land(geoids):
        return pd.Series(sorted({g for g in geoids if str(g).startswith(CT) and str(g)[5:7] != "99"}), dtype=str)
    old, new = land(geoids_2020), land(geoids_2022)
    a = pd.DataFrame({"geoid_2020": old, "tract": old.str[5:]})
    b = pd.DataFrame({"geoid_2022": new, "tract": new.str[5:]})
    if a["tract"].duplicated().any() or b["tract"].duplicated().any():
        raise ValueError("Connecticut tract codes are not unique within the state: cannot link by tract code")
    x = a.merge(b, on="tract", how="outer", indicator=True)
    unmatched = x[x["_merge"] != "both"]
    if len(unmatched):
        raise ValueError(f"{len(unmatched)} Connecticut tracts have no match, e.g. {unmatched.head(3).to_dict('records')}")
    return x[["geoid_2020", "geoid_2022"]]


def ct_to_2022(df, crosswalk, col="geoid"):
    """Replace 2020 Connecticut tract GEOIDs in df[col] with 2022 ones; other states unchanged."""
    m = dict(zip(crosswalk["geoid_2020"], crosswalk["geoid_2022"]))
    out = df.copy()
    out[col] = out[col].map(lambda g: m.get(g, g))
    return out
