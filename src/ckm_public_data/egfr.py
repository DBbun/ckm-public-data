"""CKD-EPI 2021 race-free creatinine equation (Inker LA et al., N Engl J Med 2021; PMID 34554658).

eGFR = 142 x min(Scr/k, 1)^a x max(Scr/k, 1)^-1.200 x 0.9938^age x 1.012 (if female)
Scr in mg/dL; k = 0.7 (female) or 0.9 (male); a = -0.241 (female) or -0.302 (male).
Coefficients were checked against the printed piecewise tables in two open-access papers (PMC11667110, PMC13616069).
Note: the exponent on the max() term is -1.200 in 2021 (-1.209 was the 2009 equation).

Accepts scalars or numpy/pandas arrays. Returns NaN where creatinine or age is missing, or creatinine <= 0 or age < 0.
Sex is passed as a boolean 'female'. NHANES RIAGENDR codes 1 = male, 2 = female: convert before calling.

Ported from DBbun/kidneyx-nhanes (kidneyx/egfr.py, commit e57f484bf414) on 2026-12-16; code unchanged.

AI disclosure: written by Claude Code (Anthropic), model claude-sonnet-5-5.
"""
import numpy as np

K_FEMALE, K_MALE = 0.7, 0.9
A_FEMALE, A_MALE = -0.241, -0.302
EXPONENT_HIGH = -1.200
INTERCEPT = 142.0
AGE_BASE = 0.9938
FEMALE_FACTOR = 1.012


def egfr_ckdepi2021(scr_mg_dl, age_years, female):
    scr = np.asarray(scr_mg_dl, dtype=float)
    age = np.asarray(age_years, dtype=float)
    fem = np.asarray(female, dtype=bool)
    kappa = np.where(fem, K_FEMALE, K_MALE)
    alpha = np.where(fem, A_FEMALE, A_MALE)
    valid = np.isfinite(scr) & np.isfinite(age) & (scr > 0) & (age >= 0)
    ratio = np.where(valid, scr / kappa, 1.0)
    out = (INTERCEPT * np.minimum(ratio, 1.0) ** alpha * np.maximum(ratio, 1.0) ** EXPONENT_HIGH
           * AGE_BASE ** np.where(valid, age, 0.0) * np.where(fem, FEMALE_FACTOR, 1.0))
    out = np.where(valid, out, np.nan)
    return float(out) if out.ndim == 0 else out
