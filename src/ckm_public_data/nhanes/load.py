"""Load and merge NHANES XPT files for one cycle (one row per participant, keyed on SEQN).

Ported from DBbun/kidneyx-nhanes (kidneyx/cohort.py: load_cycle, fix_tiny_zeros; commit e57f484bf414) on 2026-12-16.
Changes: the component list is a parameter; components not fielded in a cycle are skipped; long-format files (one row
per item, such as RXQ_RX prescriptions) are refused here because merging them would duplicate participants.

AI disclosure: written by Claude Code (Anthropic), models claude-sonnet-5-5 (original) and claude-opus-5-5 (port).
"""
from pathlib import Path

import pandas as pd

from ckm_public_data.nhanes import files

LONG_FORMAT = {"RXQ_RX"}
TINY = 1e-70  # pandas reads exact zeros in SAS transport files as 5.397605e-79; see fix_tiny_zeros


def fix_tiny_zeros(df):
    """Replace the tiny non-zero values (about 5.4e-79) that pandas returns for exact zeros in XPT files with 0.0.
    Seen in the KidneyX audit (2026-11-12) for RIDAGEYR (age < 1), INDFMPIR (no income) and BPXDI (diastolic 0)."""
    num = df.select_dtypes("number").columns
    vals = df[num]
    df[num] = vals.mask((vals != 0) & (vals.abs() < TINY), 0.0)
    return df


def read_xpt(raw_dir, cycle, component):
    d = pd.read_sas(Path(raw_dir) / cycle / f"{files.file_name(component, cycle)}.xpt", format="xport")
    d.columns = [c.upper() for c in d.columns]
    return fix_tiny_zeros(d)


def load_cycle(raw_dir, cycle, components=files.KIDNEYX_COMPONENTS):
    """Merge the cycle's component files on SEQN (left join from DEMO; duplicate columns keep the first copy).

    DEMO is always loaded first. Components not available in the cycle (for example LUX before 2017) are skipped.
    The cycle label is stored in a 'cycle' column."""
    bad = LONG_FORMAT.intersection(components)
    if bad:
        raise ValueError(f"long-format components cannot be merged one row per person: {sorted(bad)}; "
                         "read them with read_xpt() and aggregate first")
    order = ["DEMO"] + [c for c in components if c != "DEMO"]
    df = None
    for comp in order:
        if not files.available(comp, cycle):
            continue
        d = read_xpt(raw_dir, cycle, comp)
        if df is None:
            df = d
        else:
            keep = ["SEQN"] + [c for c in d.columns if c != "SEQN" and c not in df.columns]
            df = df.merge(d[keep], on="SEQN", how="left")
    return df.assign(cycle=cycle).copy()  # copy() de-fragments the frame after many merges
