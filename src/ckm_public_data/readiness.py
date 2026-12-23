"""AI-readiness scorecard: measures, by code, whether a table is ready for AI and analysis use.

Implements the readiness framework of DBbun's SCHARE Data Integration plan (Section 1.5): a status for each of
ten dimensions (Ready, Ready with caveats, Not ready; Not assessed when the inputs a dimension needs were not given),
broken down by subgroup where that applies, with thresholds fixed in advance (THRESHOLDS, versioned and hashed into every
scorecard so a changed threshold is visible). There is deliberately no single overall score.

Inputs
  table       a pandas DataFrame, one row per record.
  dictionary  a data dictionary (DataFrame or CSV path), one row per variable, with the columns in DICTIONARY_COLUMNS.
              Only "variable" is required; the others are used by the dimensions that need them. infer_dictionary()
              drafts one from a table.
  The other dimensions take optional inputs (benchmark predictions, reference shares, Croissant metadata, provenance
  records, published checksums, benchmark-task results). A dimension whose inputs are missing is reported as
  "Not assessed", never as Ready.

Status rule (the same for every dimension; published with the thresholds)
  Each dimension checks a list of items (variables, rules, codes, subgroups, tables). An item passes, fails, or is not
  assessed (for example a subgroup too small to judge).
  - Ready: every assessed item passes.
  - Ready with caveats: every failure is a documented known limit, or at least CAVEAT_SHARE of assessed items pass.
  - Not ready: otherwise, or any failure of a strict item (a leakage test, a checksum mismatch, or,
    since thresholds 0.2.0, a subgroup in which the Bias benchmark fails: groups that pass must not outvote it).
  - Not assessed: no assessable items.
  Known limits (known_limits={item: reason}) are listed in the scorecard; they turn a failure into a caveat, never
  into a pass. One addition for Interoperability: a SCHARE Core CDE mapping marked partial passes its item, but makes a
  dimension that would otherwise be Ready "Ready with caveats".

Croissant fields: the required dataset properties are those in the "Required" table of the Croissant 1.0 specification
(docs.mlcommons.org/croissant/docs/croissant-spec.html, read 2026-12-20), plus distribution, which the specification
says it requires. The Croissant RAI 1.0 vocabulary marks no property as required; RAI_FIELDS is the subset this
project requires of itself, and can be changed.
Code checks: LOINC codes are checked for format and their mod-10 (Luhn) check digit, SNOMED CT identifiers for length
and their Verhoeff check digit, ICD-10-CM codes and FIPS values for format only. PhenX and NIH CDE Repository
identifiers are checked for presence only. None of these checks looks a code up in its code system.
SCHARE Core Common Data Elements: a dictionary row can also name the SCHARE/PhenX Core CDE(s) it maps to (column ccde,
NIH CDE Repository tinyIds), the permissible value(s) it corresponds to with their NCI Thesaurus codes (ccde_value,
e.g. "Diabetes (Type II) [C26747]"), whether the mapping is exact or partial (ccde_match) and how it differs
(ccde_note). tinyIds are checked against SCHARE_CCDES, the 28 elements listed under steward NIMHD (read 2026-12-21);
NCI Thesaurus codes are checked for format only.

AI disclosure: written by Claude Code (Anthropic), model claude-opus-5-5, 2026-12-20; strict
subgroup rule for Bias added with claude-opus-5-6, 2026-12-23.
"""
import datetime as _dt
import hashlib
import json
import re
from importlib.metadata import version as _pkg_version

import numpy as np
import pandas as pd
from scipy import stats

from ckm_public_data import survey

SCORECARD_VERSION = "0.1.0"
THRESHOLDS_VERSION = "0.2.0 (2026-12-23)"
READY, CAVEATS, NOT_READY, NOT_ASSESSED = "Ready", "Ready with caveats", "Not ready", "Not assessed"
CAVEAT_SHARE = 0.90

THRESHOLDS = {
    "completeness": {"max_missing": 0.20, "max_subgroup_gap": 0.10, "min_subgroup_n": 30},
    "quality": {"min_pass_rate": 0.99},
    "interoperability": {"min_mapped_share": 1.0},
    "representation": {"max_share_gap": 0.02, "require_nchs_reliable": True},
    "bias": {"min_concordance": 0.70, "calibration_slope": [0.7, 1.3], "min_n": 100, "min_events": 10,
             "subgroup_failure_is_strict": True},
    "feature_usability": {"min_documented_share": 1.0, "max_single_feature_auc": 0.99},
    "metadata": {"min_required_share": 1.0},
    "provenance": {"min_complete_share": 1.0},
    "reproducibility": {"checksums_match": True},
    "fitness_for_purpose": {},
    "status_rule": {"caveat_share": CAVEAT_SHARE},
}

DIMENSIONS = ["completeness", "quality", "interoperability", "representation", "bias", "feature_usability",
              "metadata", "provenance", "reproducibility", "fitness_for_purpose"]
DIMENSION_LABELS = {"completeness": "Completeness", "quality": "Quality", "interoperability": "Interoperability",
                    "representation": "Representation", "bias": "Bias", "feature_usability": "Feature usability",
                    "metadata": "Metadata completeness", "provenance": "Provenance",
                    "reproducibility": "Reproducibility", "fitness_for_purpose": "Fitness for purpose"}

DICTIONARY_COLUMNS = ["variable", "label", "definition", "unit", "type", "min", "max", "allowed", "code_system", "code",
                      "cde", "role", "derived_from", "ccde", "ccde_value", "ccde_match", "ccde_note"]
CCDE_MATCHES = {"", "exact", "partial"}

# SCHARE/PhenX Core Common Data Elements: NIH CDE Repository (cde.nlm.nih.gov), search "ScHARe", steward NIMHD,
# 28 elements, all "Qualified", read 2026-12-21. Keys are repository tinyIds (deView?tinyId=...).
SCHARE_CCDE_SOURCE = "NIH CDE Repository, SCHARE/PhenX Core CDEs (steward NIMHD, 28 elements), read 2026-12-21"
SCHARE_CCDES = {
    "PDjBiGXjO": "Age", "GNVoEdFQR0": "Age Units", "rGEh0ckdmr": "Sex at Birth",
    "LakF0YkywC": "Race/Ethnicity Self-Identification", "_N_myh18QM": "Annual Household Income Range",
    "lZGFdiacDE": "Household Member Size", "E8BIucWzGm": "Education", "RME88_Wg_hV": "Employment Status",
    "IgHZ_AAb1KD": "Employment Status - Specify", "C6SezX_mKG": "Marital Status", "e4Dng_5sU66": "Health Insurance",
    "SJJj11APDaz": "Usual Place of Care", "3Uu0O02eiJe": "Self-Reported Health", "0md12WGtZXE": "Disabilities",
    "ieG5_WJXb9": "English Proficiency", "0qP44x2oX": "Birthplace - US",
    "_qZuIkipzA": "Birthplace - Country Outside US", "eT7V_ETn_6": "Postal Zip Code",
    "imJYgqzrA4B": "Economic Stability – Social Needs",
    "tgsrkHoM1Zv": "Economic Stability – Social Needs - Specify Other",
    "hbgYw7HPpXW": "Health Conditions - Disease Disorders",
    "34PoOaDoTP8": "Health Conditions - Disease Disorders - Specify Other",
    "mJEKBtpuQDH": "Health Conditions - Medication or Other Treatments",
    "1K_P0m4U0U_": "Health Conditions - Medication or Other Treatments - Specify Other",
    "fUVW2vFkLJD": "Health Disparity Outcomes (Project Level)",
    "KsdDdpJAeN4": "Minority Health and Health Disparities Research - Research Area (Project Level)",
    "pJK7wEubIsN": "NIMHD Minority Health and Health Disparities Research Framework - Domains of Influence "
                   "(Project Level)",
    "tBwqVw7eYym": "NIMHD Minority Health and Health Disparities Research Framework - Levels of Influence "
                   "(Project Level)",
}
_NCIT_VALUE = re.compile(r"^.+\[\s*C\d+(\s*:\s*C\d+)*\s*\]$")
ROLES = {"feature", "outcome", "subgroup", "id", "weight", "design", "geography", "other"}

CROISSANT_CONFORMS = "http://mlcommons.org/croissant/1.0"
RAI_CONFORMS = "http://mlcommons.org/croissant/RAI/1.0"
CROISSANT_REQUIRED = ["@context", "@type", "conformsTo", "name", "description", "license", "url", "creator",
                      "datePublished", "distribution"]
RAI_FIELDS = ["rai:dataCollection", "rai:dataCollectionMissingData", "rai:dataPreprocessingProtocol",
              "rai:dataBiases", "rai:dataLimitations", "rai:personalSensitiveInformation", "rai:dataUseCases",
              "rai:dataReleaseMaintenancePlan"]
PROVENANCE_REQUIRED = ["sources", "code_version", "parameters", "generated"]


def thresholds_hash(thresholds=None):
    """SHA-256 of the thresholds as canonical JSON (first 16 hex digits)."""
    t = THRESHOLDS if thresholds is None else thresholds
    return hashlib.sha256(json.dumps(t, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------- status helpers

def _item(name, ok, value=None, detail="", strict=False, **extra):
    """One checked item. ok: True, False, or None (not assessed)."""
    d = {"item": str(name), "ok": None if ok is None else bool(ok), "value": _jsonable(value), "detail": detail}
    if strict:
        d["strict"] = True
    d.update({k: _jsonable(v) for k, v in extra.items()})
    return d


def _jsonable(v):
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else round(float(v), 6)
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if v is pd.NA:
        return None
    return str(v)


def status_of(items, known_limits=None, caveat_share=CAVEAT_SHARE):
    """Status from checked items under the published rule (module docstring). Marks known limits on the items."""
    known_limits = known_limits or {}
    assessed = [i for i in items if i["ok"] is not None]
    if not assessed:
        return NOT_ASSESSED
    failed = [i for i in assessed if not i["ok"]]
    for i in failed:
        if i["item"] in known_limits:
            i["known_limit"] = known_limits[i["item"]]
    if not failed:
        return READY
    if any(i.get("strict") for i in failed):
        return NOT_READY
    if all("known_limit" in i for i in failed):
        return CAVEATS
    if (len(assessed) - len(failed)) / len(assessed) >= caveat_share:
        return CAVEATS
    return NOT_READY


def _dimension(name, items, known_limits=None, summary=None, subgroups=None, note=""):
    d = {"dimension": DIMENSION_LABELS[name], "status": status_of(items, known_limits), "summary": summary or {},
         "items": items}
    if subgroups is not None:
        d["subgroups"] = subgroups
    if note:
        d["note"] = note
    return d


def not_assessed(name, reason):
    return {"dimension": DIMENSION_LABELS[name], "status": NOT_ASSESSED, "summary": {}, "items": [], "note": reason}


# ------------------------------------------------------------------------------------------------------- dictionary

def load_dictionary(dictionary):
    """Normalize a data dictionary (DataFrame, CSV path, or list of dicts) to the DICTIONARY_COLUMNS layout."""
    if isinstance(dictionary, str):
        dd = pd.read_csv(dictionary, dtype=str, keep_default_na=False)
    elif isinstance(dictionary, pd.DataFrame):
        dd = dictionary.copy()
    else:
        dd = pd.DataFrame(list(dictionary))
    if "variable" not in dd:
        raise ValueError("the data dictionary needs a 'variable' column")
    if dd["variable"].duplicated().any():
        raise ValueError("duplicate variables in the data dictionary: "
                         + ", ".join(dd.loc[dd["variable"].duplicated(), "variable"].astype(str)))
    for c in DICTIONARY_COLUMNS:
        if c not in dd:
            dd[c] = ""
    for c in ["label", "definition", "unit", "type", "allowed", "code_system", "code", "role", "derived_from", "ccde",
              "ccde_value", "ccde_match", "ccde_note"]:
        dd[c] = dd[c].fillna("").astype(str).str.strip()
    dd["ccde_match"] = dd["ccde_match"].str.lower()
    bad = sorted(set(dd["ccde_match"]) - CCDE_MATCHES)
    if bad:
        raise ValueError(f"unknown ccde_match value(s): {bad}; allowed: exact, partial or blank")
    for c in ["min", "max"]:
        dd[c] = pd.to_numeric(dd[c].replace("", np.nan), errors="coerce")
    dd["cde"] = dd["cde"].map(lambda v: str(v).strip().lower() in {"true", "1", "yes", "y"} if v is not None else False)
    dd["role"] = dd["role"].str.lower().replace("", "feature")
    bad = sorted(set(dd["role"]) - ROLES)
    if bad:
        raise ValueError(f"unknown role(s) in the data dictionary: {bad}; allowed: {sorted(ROLES)}")
    dd["type"] = dd["type"].str.lower()
    return dd.reset_index(drop=True)


def infer_dictionary(table, roles=None):
    """Draft a data dictionary from a table: type from dtype, everything else blank, to be completed by hand.
    roles: optional {variable: role}."""
    roles = roles or {}
    rows = []
    for c in table.columns:
        s = table[c]
        if pd.api.types.is_bool_dtype(s) or str(s.dtype) == "boolean":
            t = "boolean"
        elif pd.api.types.is_numeric_dtype(s):
            t = "numeric"
        else:
            t = "categorical"
        rows.append({"variable": c, "type": t, "role": roles.get(c, "feature")})
    return load_dictionary(pd.DataFrame(rows))


def _split(s):
    return [x.strip() for x in str(s).split(";") if x.strip()]


def lineage(dictionary, variable):
    """All variables that `variable` is derived from, directly or through other derived variables."""
    dd = load_dictionary(dictionary)
    parents = {r.variable: set(_split(r.derived_from)) for r in dd.itertuples()}
    seen, todo = set(), list(parents.get(variable, ()))
    while todo:
        v = todo.pop()
        if v in seen:
            continue
        seen.add(v)
        todo.extend(parents.get(v, ()))
    return seen


# ----------------------------------------------------------------------------------------------------- completeness

def _is_missing(s):
    m = s.isna()
    if s.dtype == object:
        m = m | s.astype(str).str.strip().isin(["", "nan", "None", "<NA>"])
    return m


def completeness(table, dictionary, subgroups=(), known_limits=None, thresholds=None):
    """Percent missing per variable, overall and per subgroup level; gap between each level and the overall rate.
    Variables with role id, weight or design are skipped. Levels with fewer than min_subgroup_n rows are reported but
    not judged."""
    th = (thresholds or THRESHOLDS)["completeness"]
    dd = load_dictionary(dictionary)
    vars_ = [v for v, r in zip(dd["variable"], dd["role"]) if r not in {"id", "weight", "design"}]
    items, sub_rows = [], []
    for v in vars_:
        if v not in table:
            items.append(_item(v, False, None, "variable in the dictionary but not in the table"))
            continue
        miss = _is_missing(table[v])
        overall = float(miss.mean()) if len(miss) else np.nan
        worst_gap, worst = 0.0, ""
        for g in subgroups:
            if g == v or g not in table:
                continue
            for lvl, m in miss.groupby(table[g].astype("object"), dropna=True):
                n = int(len(m))
                rate = float(m.mean())
                judged = n >= th["min_subgroup_n"]
                sub_rows.append({"variable": v, "subgroup": g, "level": lvl, "n": n, "missing": rate,
                                 "gap": rate - overall, "judged": judged})
                if judged and rate - overall > worst_gap:
                    worst_gap, worst = rate - overall, f"{g}={lvl}"
        ok = overall <= th["max_missing"] and worst_gap <= th["max_subgroup_gap"]
        detail = []
        if overall > th["max_missing"]:
            detail.append(f"{overall:.1%} missing")
        if worst_gap > th["max_subgroup_gap"]:
            detail.append(f"{worst} is {worst_gap * 100:.1f} points worse")
        items.append(_item(v, ok, overall, "; ".join(detail), worst_subgroup=worst, worst_gap=worst_gap))
    assessed = [i for i in items if i["value"] is not None]
    complete_rows = float((~pd.concat([_is_missing(table[v]) for v in vars_ if v in table], axis=1).any(axis=1)).mean()) \
        if assessed else np.nan
    summary = {"variables": len(items), "passing": sum(bool(i["ok"]) for i in items),
               "complete_case_share": complete_rows,
               "mean_missing": float(np.mean([i["value"] for i in assessed])) if assessed else None}
    return _dimension("completeness", items, known_limits, _jsonable(summary), _jsonable(sub_rows))


# ---------------------------------------------------------------------------------------------------------- quality

def dictionary_rules(dictionary):
    """Range, allowed-value and type rules implied by the data dictionary: [(name, function(table) -> Series)].
    Each function returns True (pass), False (fail) or NA (not applicable, e.g. a missing value)."""
    dd = load_dictionary(dictionary)
    rules = []
    for r in dd.itertuples():
        v = r.variable
        if r.type == "numeric" or not (pd.isna(r.min) and pd.isna(r.max)):
            def numeric(t, v=v):
                raw = t[v]
                num = pd.to_numeric(raw, errors="coerce")
                out = pd.Series(pd.NA, index=t.index, dtype="boolean")
                present = ~_is_missing(raw)
                out[present] = num[present].notna()
                return out
            rules.append((f"{v}: numeric", numeric, v))
        if not pd.isna(r.min) or not pd.isna(r.max):
            lo, hi = r.min, r.max

            def in_range(t, v=v, lo=lo, hi=hi):
                num = pd.to_numeric(t[v], errors="coerce")
                ok = pd.Series(True, index=t.index)
                if not pd.isna(lo):
                    ok &= num >= lo
                if not pd.isna(hi):
                    ok &= num <= hi
                return ok.astype("boolean").where(num.notna(), pd.NA)
            rules.append((f"{v}: range [{'' if pd.isna(lo) else lo}, {'' if pd.isna(hi) else hi}]", in_range, v))
        if r.allowed:
            allowed = set(_split(r.allowed))

            def in_set(t, v=v, allowed=allowed):
                s = t[v]
                ok = s.astype("object").map(lambda x: _norm_value(x) in allowed)
                return ok.astype("boolean").where(~_is_missing(s), pd.NA)
            rules.append((f"{v}: allowed values", in_set, v))
    return rules


def _norm_value(x):
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return str(int(x))
    return str(x)


def quality(table, dictionary=None, rules=(), subgroups=(), known_limits=None, thresholds=None, max_examples=5):
    """Pass rate of every rule over the rows it applies to (item threshold: min_pass_rate), plus the share of records
    that pass every rule. rules: extra [(name, function(table) -> boolean Series with NA = not applicable)], for unit
    and consistency checks. Every failure is counted, with up to max_examples row labels."""
    th = (thresholds or THRESHOLDS)["quality"]
    all_rules = [(n, f) for n, f, _ in dictionary_rules(dictionary)] if dictionary is not None else []
    all_rules += [(r[0], r[1]) for r in rules]
    items, record_ok = [], pd.Series(True, index=table.index)
    for name, f in all_rules:
        try:
            res = pd.Series(f(table), index=table.index).astype("boolean")
        except KeyError as e:
            items.append(_item(name, False, None, f"column missing: {e}"))
            continue
        applies = res.notna()
        n = int(applies.sum())
        fails = applies & ~res.fillna(True)
        record_ok &= ~fails
        if n == 0:
            items.append(_item(name, None, None, "no rows to check"))
            continue
        rate = 1 - float(fails.sum()) / n
        items.append(_item(name, rate >= th["min_pass_rate"], rate, "" if not fails.any() else
                           f"{int(fails.sum())} of {n} rows fail", failures=int(fails.sum()), checked=n,
                           examples=[str(i) for i in table.index[fails.to_numpy(dtype=bool)][:max_examples]]))
    rec_rate = float(record_ok.mean()) if len(table) else np.nan
    items.append(_item("records passing every rule", None if not all_rules else rec_rate >= th["min_pass_rate"],
                        rec_rate))
    sub_rows = []
    for g in subgroups:
        if g in table:
            for lvl, s in record_ok.groupby(table[g].astype("object"), dropna=True):
                sub_rows.append({"subgroup": g, "level": lvl, "n": int(len(s)), "records_passing": float(s.mean())})
    summary = {"rules": len(all_rules), "records": int(len(table)), "records_passing_share": rec_rate}
    return _dimension("quality", items, known_limits, _jsonable(summary), _jsonable(sub_rows))


# ------------------------------------------------------------------------------------------------- interoperability

_VERHOEFF_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
               [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
               [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
               [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
               [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
               [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(number):
    c = 0
    for i, ch in enumerate(reversed(str(number))):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def luhn_ok(number):
    total = 0
    for i, ch in enumerate(reversed(str(number))):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


_FIPS = {"state": r"\d{2}", "county": r"\d{5}", "tract": r"\d{11}", "block group": r"\d{12}"}
_ICD10CM = re.compile(r"^[A-TV-Z][0-9][0-9A-Z](\.[0-9A-Z]{1,4})?$")


def check_code(code_system, code):
    """(ok, how) for one code. how says which check was applied."""
    cs, code = str(code_system).strip().upper().replace("-", " "), str(code).strip()
    if not code:
        return False, "no code"
    if cs == "LOINC":
        m = re.fullmatch(r"(\d{1,7})-(\d)", code)
        return (bool(m) and luhn_ok(m.group(1) + m.group(2))), "LOINC format and check digit"
    if cs in {"SNOMED CT", "SNOMED", "SNOMEDCT"}:
        return (code.isdigit() and 6 <= len(code) <= 18 and verhoeff_ok(code)), "SNOMED CT length and check digit"
    if cs in {"ICD 10 CM", "ICD10CM"}:
        return bool(_ICD10CM.match(code)), "ICD-10-CM format"
    if cs == "FIPS":
        return code.lower() in _FIPS, "FIPS level named (values checked on the table)"
    if cs == "SCHARE CDE":
        return code in SCHARE_CCDES, "listed among the SCHARE Core CDEs"
    if cs in {"PHENX", "NIH CDE", "CDE"}:
        return True, "identifier present (not looked up)"
    return False, f"unrecognized code system {code_system!r}"


def check_ccde(ccde, ccde_value=""):
    """(ok, detail) for a SCHARE Core CDE mapping: every tinyId in ccde (';'-separated) must be one of SCHARE_CCDES,
    and every value in ccde_value (';'-separated) must end in bracketed NCI Thesaurus code(s), e.g. 'Obesity [C3283]'."""
    ids = [s.strip() for s in str(ccde).split(";") if s.strip()]
    if not ids:
        return False, "no SCHARE CCDE"
    unknown = [i for i in ids if i not in SCHARE_CCDES]
    if unknown:
        return False, f"not a SCHARE Core CDE tinyId: {', '.join(unknown)}"
    values = [s.strip() for s in str(ccde_value).split(";") if s.strip()]
    badv = [v for v in values if not _NCIT_VALUE.match(v)]
    if badv:
        return False, f"value without an NCI Thesaurus code in brackets: {', '.join(badv)}"
    names = "; ".join(SCHARE_CCDES[i] for i in ids)
    return True, f"SCHARE CCDE {names}" + (f" = {'; '.join(values)}" if values else "")


def interoperability(dictionary, table=None, known_limits=None, thresholds=None):
    """Share of common data elements (dictionary column cde = true) mapped to a recognized standard: a code that passes
    its format check (code_system, code), a SCHARE Core CDE (ccde), or both. A mapping that is given but fails its check
    counts as not mapped. With a table, FIPS-coded variables also have their values checked against the FIPS pattern.
    The summary reports how many variables map to SCHARE Core CDEs and how many of those mappings are partial; a
    dimension that would be Ready but has partial SCHARE CCDE mappings is Ready with caveats."""
    th = (thresholds or THRESHOLDS)["interoperability"]
    dd = load_dictionary(dictionary)
    cdes = dd[dd["cde"]]
    if cdes.empty:
        return not_assessed("interoperability", "no variable is marked as a common data element (cde = true)")
    items = []
    n_std = n_ccde = n_exact = n_partial = 0
    for r in cdes.itertuples():
        std_ok = ccde_ok = None
        parts, value = [], []
        if r.code_system or r.code:
            std_ok, how = check_code(r.code_system, r.code)
            if std_ok and r.code_system.strip().upper() == "FIPS" and table is not None and r.variable in table:
                vals = table[r.variable].dropna().astype(str)
                bad = ~vals.str.fullmatch(_FIPS[r.code.strip().lower()])
                if bad.any():
                    std_ok, how = False, f"{int(bad.sum())} values do not match the FIPS {r.code} pattern"
            parts.append(how)
            value.append(f"{r.code_system} {r.code}".strip())
            n_std += bool(std_ok)
        if r.ccde:
            ccde_ok, how = check_ccde(r.ccde, r.ccde_value)
            if ccde_ok and r.ccde_match:
                how += f" ({r.ccde_match}{': ' + r.ccde_note if r.ccde_note else ''})"
            parts.append(how)
            value.append(f"SCHARE CCDE {r.ccde}")
            if ccde_ok:
                n_ccde += 1
                n_exact += r.ccde_match == "exact"
                n_partial += r.ccde_match == "partial"
        if std_ok is None and ccde_ok is None:
            ok, parts = False, ["no code and no SCHARE CCDE"]
        else:
            ok = std_ok is not False and ccde_ok is not False
        items.append(_item(r.variable, ok, "; ".join(value), "; ".join(parts), ccde_match=r.ccde_match or None))
    share = sum(i["ok"] for i in items) / len(items)
    for i in items:
        if share < th["min_mapped_share"] and not i["ok"]:
            i["detail"] = (i["detail"] + "; not mapped").strip("; ")
    summary = {"cdes": len(items), "mapped_share": share, "standard_codes": n_std, "schare_ccdes": n_ccde,
               "schare_ccde_exact": n_exact, "schare_ccde_partial": n_partial, "schare_ccde_source": SCHARE_CCDE_SOURCE}
    d = _dimension("interoperability", items, known_limits, summary)
    if d["status"] == READY and n_partial:
        d["status"] = CAVEATS      # a partial mapping is usable but not equivalent: say so in the status
        d["note"] = (f"every common data element is mapped; {n_partial} of {n_ccde} SCHARE Core CDE mappings are "
                     "partial (the item details say how each differs)")
    return d


# --------------------------------------------------------------------------------------------------- representation

def representation(table, subgroup, weight, reference_shares, design=None, known_limits=None, thresholds=None):
    """Weighted share of each level of `subgroup` against a reference share (for example ACS), and, with a survey
    design (strata, psu column names), whether that share meets the NCHS reliability standards (survey.reliability).
    reference_shares: {level: share}, shares on the 0-1 scale."""
    th = (thresholds or THRESHOLDS)["representation"]
    w = pd.to_numeric(table[weight], errors="coerce").fillna(0).to_numpy(dtype=float)
    g = table[subgroup].astype("object")
    known = g.notna().to_numpy() & (w > 0)
    total = w[known].sum()
    items = []
    for lvl, ref in reference_shares.items():
        in_lvl = (g == lvl).to_numpy() & known
        share = w[in_lvl].sum() / total if total > 0 else np.nan
        n = int(in_lvl.sum())
        n_eff = (w[in_lvl].sum() ** 2 / (w[in_lvl] ** 2).sum()) if n else 0.0
        ok = abs(share - ref) <= th["max_share_gap"]
        detail = [] if ok else [f"share {share:.1%} vs reference {ref:.1%}"]
        reliable = None
        if design is not None:
            r = survey.proportion(pd.Series(in_lvl.astype(float)).where(known), w, table[design[0]], table[design[1]])
            reliable = bool(r["reliable"])
            if th["require_nchs_reliable"] and not reliable:
                ok = False
                detail.append(f"not NCHS-reliable ({r['note']})")
        items.append(_item(f"{subgroup}={lvl}", ok, share, "; ".join(detail), reference=ref, gap=share - ref, n=n,
                           n_effective=n_eff, nchs_reliable=reliable))
    other = sorted(set(g.dropna().unique()) - set(reference_shares), key=str)
    note = f"levels without a reference share (not judged): {other}" if other else ""
    return _dimension("representation", items, known_limits, {"subgroup": subgroup, "levels": len(items)}, note=note)


# ------------------------------------------------------------------------------------------------------------- bias

def weighted_auc(y, score, w=None):
    """Concordance (area under the ROC curve) with optional weights; ties count one half."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(score, dtype=float)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    df = pd.DataFrame({"s": s, "pos": w * y, "neg": w * (1 - y)}).groupby("s", sort=True)[["pos", "neg"]].sum()
    neg_below = df["neg"].cumsum() - df["neg"]
    den = df["pos"].sum() * df["neg"].sum()
    return float((df["pos"] * (neg_below + 0.5 * df["neg"])).sum() / den) if den > 0 else np.nan


def calibration_slope(y, p, w=None, iters=50):
    """Slope of a logistic regression of the outcome on logit(predicted risk), weighted IRLS. 1 = well calibrated
    spread; below 1 = predictions too extreme."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    w = np.ones_like(y) if w is None else np.asarray(w, dtype=float)
    X = np.column_stack([np.ones_like(p), np.log(p / (1 - p))])
    beta = np.zeros(2)
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-X @ beta))
        W = w * mu * (1 - mu)
        H = X.T @ (W[:, None] * X)
        if np.linalg.cond(H) > 1e12:
            return np.nan
        step = np.linalg.solve(H, X.T @ (w * (y - mu)))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return float(beta[1])


def _rate(mask, cond, w):
    den = w[cond].sum()
    if den <= 0:
        return np.nan, 0.0
    n_eff = den ** 2 / (w[cond] ** 2).sum()
    return float(w[cond & mask].sum() / den), float(n_eff)


def _diff(a, b, alpha=0.05):
    (p1, n1), (p2, n2) = a, b
    if not (n1 > 0 and n2 > 0) or np.isnan(p1) or np.isnan(p2):
        return np.nan, np.nan, np.nan
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = float(stats.norm.ppf(1 - alpha / 2))
    return p1 - p2, p1 - p2 - z * se, p1 - p2 + z * se


def bias(y, risk, groups, threshold, weights=None, known_limits=None, thresholds=None):
    """Subgroup evaluation of a benchmark model. y: 0/1 outcomes; risk: predicted probabilities; groups: DataFrame of
    subgroup columns (same rows); threshold: decision threshold on risk.
    For each subgroup level: concordance and calibration slope (judged against the thresholds), and, against the rest
    of the population, differences in positive-prediction rate (statistical parity difference), true positive rate and
    true negative rate, with 95% Wald intervals on Kish effective sample sizes. Levels with too few rows or events are
    reported but not judged. One judged level that fails makes the dimension Not ready. Also reports, per subgroup variable, the share of the population in levels where the
    model works acceptably."""
    th = (thresholds or THRESHOLDS)["bias"]
    y = pd.Series(np.asarray(y, dtype=float))
    risk = pd.Series(np.asarray(risk, dtype=float))
    w = np.ones(len(y)) if weights is None else np.nan_to_num(np.asarray(weights, dtype=float))
    groups = groups.reset_index(drop=True)
    ok_rows = (y.notna() & risk.notna()).to_numpy() & (w > 0)
    yv, rv = y.fillna(0).to_numpy(), risk.fillna(0).to_numpy()
    flag, pos = rv >= threshold, yv == 1
    items, acceptable = [], {}
    overall = {"concordance": weighted_auc(yv[ok_rows], rv[ok_rows], w[ok_rows]),
               "calibration_slope": calibration_slope(yv[ok_rows], rv[ok_rows], w[ok_rows])}
    lo_s, hi_s = th["calibration_slope"]
    for g in groups.columns:
        col = groups[g].astype("object")
        w_ok, w_all = 0.0, 0.0
        for lvl in sorted(col.dropna().unique(), key=str):
            inl = (col == lvl).to_numpy() & ok_rows
            rest = ~(col == lvl).to_numpy() & ok_rows & col.notna().to_numpy()
            n, ev = int(inl.sum()), int((inl & pos).sum())
            judged = n >= th["min_n"] and ev >= th["min_events"] and (n - ev) >= th["min_events"]
            c = weighted_auc(yv[inl], rv[inl], w[inl]) if judged else np.nan
            sl = calibration_slope(yv[inl], rv[inl], w[inl]) if judged else np.nan
            ok = (c >= th["min_concordance"] and lo_s <= sl <= hi_s) if judged else None
            spd = _diff(_rate(flag, inl, w), _rate(flag, rest, w))
            tpr = _diff(_rate(flag, inl & pos, w), _rate(flag, rest & pos, w))
            tnr = _diff(_rate(~flag, inl & ~pos, w), _rate(~flag, rest & ~pos, w))
            detail = "too few rows or events to judge" if not judged else "; ".join(
                x for x in [f"concordance {c:.2f}" if c < th["min_concordance"] else "",
                            f"calibration slope {sl:.2f}" if not lo_s <= sl <= hi_s else ""] if x)
            items.append(_item(f"{g}={lvl}", ok, c, detail, strict=th.get("subgroup_failure_is_strict", False),
                               calibration_slope=sl, n=n, events=ev,
                               parity_difference=list(spd), tpr_difference=list(tpr), tnr_difference=list(tnr)))
            if judged:
                w_all += w[inl].sum()
                w_ok += w[inl].sum() if ok else 0.0
        acceptable[g] = w_ok / w_all if w_all > 0 else None
    summary = {"overall": overall, "threshold": threshold, "share_population_acceptable": acceptable}
    return _dimension("bias", items, known_limits, _jsonable(summary))


# ------------------------------------------------------------------------------------------------ feature usability

def feature_usability(dictionary, table=None, known_limits=None, thresholds=None):
    """Every feature and outcome documented (definition; unit for numeric variables), and leakage tests for every
    outcome: no feature may be derived from the outcome (strict; from the dictionary's derived_from lineage), and, with
    a table and a 0/1 outcome, no single feature may separate the outcome almost perfectly (concordance at or above
    max_single_feature_auc, either direction; reported as possible leakage)."""
    th = (thresholds or THRESHOLDS)["feature_usability"]
    dd = load_dictionary(dictionary)
    use = dd[dd["role"].isin(["feature", "outcome"])]
    items = []
    for r in use.itertuples():
        missing = [k for k, v in [("definition", r.definition), ("unit", r.unit if r.type == "numeric" else "n/a")]
                   if not v]
        items.append(_item(f"{r.variable}: documented", not missing, None,
                           "missing: " + ", ".join(missing) if missing else ""))
    outcomes = list(dd.loc[dd["role"] == "outcome", "variable"])
    features = list(dd.loc[dd["role"] == "feature", "variable"])
    for o in outcomes:
        for f in features:
            if o in lineage(dd, f) or f == o:
                items.append(_item(f"{f}: not derived from {o}", False, None, f"{f} is derived from the outcome {o}",
                                   strict=True))
        if table is not None and o in table:
            yo = pd.Series(table[o]).astype("float")
            for f in features:
                if f not in table or not pd.api.types.is_numeric_dtype(table[f]):
                    continue
                x = pd.to_numeric(table[f], errors="coerce")
                m = yo.notna() & x.notna()
                if m.sum() < 30 or yo[m].nunique() < 2:
                    continue
                a = weighted_auc(yo[m], x[m])
                a = max(a, 1 - a)
                if a >= th["max_single_feature_auc"]:
                    items.append(_item(f"{f}: separates {o}", False, a,
                                       f"{f} alone separates {o} (concordance {a:.3f}): possible leakage"))
    n_doc = sum(1 for i in items if i["item"].endswith(": documented"))
    summary = {"variables_checked": n_doc, "outcomes": outcomes,
               "documented_share": (sum(i["ok"] for i in items if i["item"].endswith(": documented")) / n_doc)
               if n_doc else None}
    return _dimension("feature_usability", items, known_limits, _jsonable(summary))


# --------------------------------------------------------------------------------------------------------- metadata

def _filled(v):
    if v is None:
        return False
    if isinstance(v, str):
        return bool(v.strip())
    if isinstance(v, (list, dict)):
        return len(v) > 0
    return True


def _conforms(meta):
    c = meta.get("conformsTo", meta.get("dct:conformsTo"))
    return [c] if isinstance(c, str) else list(c or [])


def metadata(croissant, rai_fields=None, run_validator=True, known_limits=None, thresholds=None):
    """Croissant 1.0 required fields filled, conformsTo declared, each distribution file with a sha256 checksum
    (strongly recommended by the specification for versioned datasets), the project's chosen RAI fields filled, and,
    when the mlcroissant package is installed, its validator. croissant: dict (JSON-LD) or path to a JSON file."""
    if isinstance(croissant, str):
        with open(croissant, encoding="utf-8") as fh:
            croissant = json.load(fh)
    rai_fields = RAI_FIELDS if rai_fields is None else rai_fields
    items = []
    for k in CROISSANT_REQUIRED:
        v = croissant.get(k, croissant.get("dct:" + k) if k == "conformsTo" else None)
        items.append(_item(f"croissant {k}", _filled(v), None, "" if _filled(v) else "missing"))
    t = croissant.get("@type", "")
    items.append(_item("croissant @type is Dataset", str(t) in {"sc:Dataset", "Dataset", "schema:Dataset",
                                                                  "https://schema.org/Dataset",
                                                                  "http://schema.org/Dataset"}, t))
    items.append(_item("conforms to Croissant 1.0", CROISSANT_CONFORMS in _conforms(croissant), None))
    for f in croissant.get("distribution") or []:
        if isinstance(f, dict) and f.get("@type") in {"cr:FileObject", "FileObject"}:
            items.append(_item(f"sha256: {f.get('name', f.get('@id', '?'))}", _filled(f.get("sha256")), None))
    for k in rai_fields:
        items.append(_item(k, _filled(croissant.get(k)), None, "" if _filled(croissant.get(k)) else "missing"))
    if rai_fields:
        items.append(_item("conforms to Croissant RAI 1.0", RAI_CONFORMS in _conforms(croissant), None))
    note = ""
    if run_validator:
        try:
            import mlcroissant  # optional dependency
        except ImportError:
            items.append(_item("mlcroissant validator", None, None, "mlcroissant not installed"))
            note = "validator not run: pip install mlcroissant"
        else:
            try:
                mlcroissant.Dataset(jsonld=croissant)
                items.append(_item("mlcroissant validator", True, None, f"mlcroissant {_pkg_version('mlcroissant')}"))
            except Exception as e:  # the validator raises its own error types
                items.append(_item("mlcroissant validator", False, None, str(e)[:300]))
    filled = [i for i in items if i["ok"] is not None]
    summary = {"required_share": sum(i["ok"] for i in filled if i["item"].startswith("croissant "))
               / len(CROISSANT_REQUIRED)}
    return _dimension("metadata", items, known_limits, _jsonable(summary), note=note)


# ------------------------------------------------------------------------------------------------------- provenance

def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def provenance_record(table_name, sources, code_version, parameters=None, generated=None):
    """Lineage record for one table: sources [{"url": ..., "sha256": ...}], the code version (for example a git commit),
    the parameters, and the time it was generated, with the same content as a W3C PROV-JSON document under "prov"."""
    generated = generated or _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    parameters = parameters or {}
    act = f"ckm:build/{table_name}"
    prov = {"prefix": {"ckm": "https://github.com/DBbun/ckm-public-data#"},
            "entity": {f"ckm:table/{table_name}": {"prov:type": "ckm:Table"}},
            "activity": {act: {"prov:endTime": generated, "ckm:codeVersion": code_version,
                               "ckm:parameters": json.dumps(parameters, sort_keys=True)}},
            "wasGeneratedBy": {"_:g1": {"prov:entity": f"ckm:table/{table_name}", "prov:activity": act}},
            "used": {}}
    for k, s in enumerate(sources, 1):
        src = f"ckm:source/{k}"
        prov["entity"][src] = {"prov:location": s.get("url", ""), "ckm:sha256": s.get("sha256", "")}
        prov["used"][f"_:u{k}"] = {"prov:activity": act, "prov:entity": src}
    return {"table": table_name, "sources": list(sources), "code_version": code_version, "parameters": parameters,
            "generated": generated, "prov": prov}


def provenance(records, tables=None, known_limits=None, thresholds=None):
    """Each table has a complete lineage record: every required field, and a URL and a 64-hex sha256 for every source.
    records: {table name: record from provenance_record()}; tables: optional list of table names that must have one."""
    items = []
    names = list(tables) if tables is not None else list(records)
    for name in names:
        r = records.get(name)
        if r is None:
            items.append(_item(name, False, None, "no provenance record"))
            continue
        gaps = [k for k in PROVENANCE_REQUIRED if k not in r or (k != "parameters" and not _filled(r[k]))]
        for s in r.get("sources") or []:
            if not _filled(s.get("url")) or not re.fullmatch(r"[0-9a-f]{64}", str(s.get("sha256", ""))):
                gaps.append(f"source without url or sha256: {s.get('url', '?')}")
        items.append(_item(name, not gaps, None, "; ".join(gaps)))
    if not items:
        return not_assessed("provenance", "no tables or provenance records given")
    return _dimension("provenance", items, known_limits,
                      {"tables": len(items), "complete_share": sum(i["ok"] for i in items) / len(items)})


# -------------------------------------------------------------------------------------------------- reproducibility

def table_checksum(table, sort_rows=True):
    """SHA-256 of a table in a canonical text form: columns in name order, rows sorted by every column (unless
    sort_rows=False), missing values empty, floats with 12 significant digits. Equal content gives an equal checksum
    whatever the file format."""
    t = table.reindex(sorted(table.columns, key=str), axis=1).copy()
    for c in t.columns:
        s = t[c]
        if pd.api.types.is_float_dtype(s):
            t[c] = s.map(lambda x: "" if pd.isna(x) else format(float(x), ".12g"))
        else:
            t[c] = s.astype("object").map(lambda x: "" if (x is None or x is pd.NA or (isinstance(x, float) and
                                                                                         np.isnan(x))) else str(x))
    if sort_rows and len(t.columns):
        t = t.sort_values(list(t.columns), kind="mergesort")
    text = t.to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def reproducibility(tables, published, known_limits=None, thresholds=None):
    """Rebuilt tables match their published checksums. tables: {name: DataFrame rebuilt from the release};
    published: {name: sha256 from table_checksum() at release}. Any mismatch is strict (Not ready)."""
    items = []
    for name, ref in published.items():
        if name not in tables:
            items.append(_item(name, False, None, "table not rebuilt", strict=True))
            continue
        got = table_checksum(tables[name])
        items.append(_item(name, got == ref, got[:16], "" if got == ref else "checksum differs", strict=True))
    if not items:
        return not_assessed("reproducibility", "no published checksums given")
    return _dimension("reproducibility", items, known_limits, {"tables": len(items)})


# ---------------------------------------------------------------------------------------------- fitness for purpose

_OPS = {">=": np.greater_equal, ">": np.greater, "<=": np.less_equal, "<": np.less, "==": np.equal}


def fitness_for_purpose(tasks, known_limits=None, thresholds=None):
    """Pre-specified benchmark tasks: [{"task", "metric", "value", "op", "target"}], each judged as value op target.
    A task whose value is missing is not assessed."""
    items = []
    for t in tasks:
        v = t.get("value")
        ok = None if v is None or (isinstance(v, float) and np.isnan(v)) else bool(_OPS[t["op"]](v, t["target"]))
        items.append(_item(f"{t['task']}: {t['metric']}", ok, v, f"target {t['op']} {t['target']}",
                           target=t["target"]))
    if not items:
        return not_assessed("fitness_for_purpose", "no benchmark task results given")
    return _dimension("fitness_for_purpose", items, known_limits, {"tasks": len(items)})


def small_area_agreement(estimate, reference):
    """Correlation and mean absolute error (in the units of the inputs) between small-area estimates and a reference
    (for example CDC PLACES), over areas present in both. Inputs: Series indexed by area."""
    both = pd.concat([pd.Series(estimate, name="e"), pd.Series(reference, name="r")], axis=1).dropna()
    if len(both) < 3:
        return {"n_areas": len(both), "correlation": np.nan, "mae": np.nan}
    return {"n_areas": int(len(both)), "correlation": float(both["e"].corr(both["r"])),
            "mae": float((both["e"] - both["r"]).abs().mean())}


# -------------------------------------------------------------------------------------------------------- scorecard

def scorecard(dataset, release, results, thresholds=None):
    """Assemble dimension results ({dimension key: result}) into a scorecard. Dimensions not given are listed as Not
    assessed. Records the thresholds, their version and hash, and whether they differ from the published ones."""
    th = thresholds or THRESHOLDS
    dims = {}
    for k in DIMENSIONS:
        dims[k] = results.get(k) or not_assessed(k, "not run for this release")
    return {"scorecard_version": SCORECARD_VERSION, "dataset": dataset, "release": release,
            "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "thresholds_version": THRESHOLDS_VERSION, "thresholds_hash": thresholds_hash(th),
            "thresholds_modified": thresholds_hash(th) != thresholds_hash(THRESHOLDS), "thresholds": th,
            "status_rule": __doc__.split("Status rule")[1].split("Croissant fields")[0].strip(),
            "statuses": {DIMENSION_LABELS[k]: dims[k]["status"] for k in DIMENSIONS},
            "dimensions": dims}


def to_json(card, path=None):
    text = json.dumps(_jsonable(card), indent=2, ensure_ascii=False)
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return text


def summary_markdown(card, max_items=3):
    """One-page human-readable summary for the data card: the status of each dimension and its main findings."""
    lines = [f"# Readiness summary: {card['dataset']} ({card['release']})", "",
             f"Scorecard {card['scorecard_version']}; thresholds {card['thresholds_version']} "
             f"(hash {card['thresholds_hash']}{', MODIFIED' if card['thresholds_modified'] else ''}); "
             f"created {card['created']}.", "", "| Dimension | Status | Main findings |", "|---|---|---|"]
    for k in DIMENSIONS:
        d = card["dimensions"][k]
        fails = [i for i in d["items"] if i["ok"] is False]
        found = "; ".join(f"{i['item']}" + (f" ({i['detail']})" if i["detail"] else "") +
                          (f" [known limit: {i['known_limit']}]" if "known_limit" in i else "")
                          for i in fails[:max_items])
        if len(fails) > max_items:
            found += f"; and {len(fails) - max_items} more"
        if not found:
            found = d.get("note", "") or ("all checks pass" if d["status"] == READY else "")
        lines.append(f"| {d['dimension']} | {d['status']} | {found.replace('|', '/')} |")
    lines += ["", "There is no overall score: a dimension that fails is not averaged away. Full results, by item and "
              "subgroup, are in the JSON scorecard."]
    return "\n".join(lines) + "\n"
