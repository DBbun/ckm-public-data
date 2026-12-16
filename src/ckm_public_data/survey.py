"""Design-based estimation for NHANES (plan v1.0, Section 5, Q1 and the reliability rule).

Weighted proportion in a domain (subpopulation) with Taylor series linearization variance, stratified two-stage design
(SDMVSTRA strata, SDMVPSU primary sampling units, PSUs sampled with replacement).

Method notes
  - The whole eligible sample stays in the design and the domain is an indicator, so PSUs with no domain members still
    count toward the variance and the degrees of freedom are not distorted.
  - Estimator: p = sum(w*d*y) / sum(w*d). Linearized value z_i = w_i*d_i*(y_i - p) / sum(w*d). Variance: within each
    stratum, n_h/(n_h-1) times the sum of squared deviations of PSU totals of z from their stratum mean.
  - Degrees of freedom: PSUs that contain at least one domain member, minus strata that contain at least one
    (CDC variance-estimation guidance for subpopulations).
  - Confidence interval: logit-transformed Wald interval with a t quantile on the design degrees of freedom. The plan
    says "Taylor series linearization" and "95% confidence intervals" without naming the interval form; the logit form
    keeps limits inside 0-1 and is the Stata default for proportions. This is a clarification, to be reported openly.
  - Reliability: NCHS proportion standards as written in the plan (Section 5, item 6).

Ported from DBbun/kidneyx-nhanes (kidneyx/survey.py, commit e57f484bf414) on 2026-12-16; code unchanged. 'plan v1.0' refers to the KidneyX pre-registered plan (osf.io/efvjw).

AI disclosure: written by Claude Code (Anthropic), model claude-sonnet-5-5.
"""
import numpy as np
import pandas as pd
from scipy import stats


def _linearized_variance(z, strata, psu):
    """Variance of the total of z under with-replacement PSU sampling within strata."""
    df = pd.DataFrame({"z": z, "h": strata, "p": psu})
    psu_tot = df.groupby(["h", "p"], sort=False)["z"].sum().reset_index()
    var = 0.0
    for _, g in psu_tot.groupby("h", sort=False):
        n = len(g)
        if n > 1:
            var += n / (n - 1) * float(((g["z"] - g["z"].mean()) ** 2).sum())
    return var


def design_df(strata, psu, domain):
    """PSUs with at least one domain member minus strata with at least one."""
    m = np.asarray(domain, dtype=bool)
    if not m.any():
        return 0
    sub = pd.DataFrame({"h": np.asarray(strata)[m], "p": np.asarray(psu)[m]})
    return int(sub.drop_duplicates().shape[0] - sub["h"].nunique())


def proportion(y, w, strata, psu, domain=None, alpha=0.05):
    """Weighted proportion of boolean y in the domain, with variance, CI and reliability fields.

    y, w, strata, psu, domain: equal-length array-likes covering the whole eligible sample. Rows with missing y are
    treated as outside the domain (complete-case)."""
    y = pd.Series(y).astype("boolean")
    n_all = len(y)
    w = np.asarray(w, dtype=float)
    strata, psu = np.asarray(strata), np.asarray(psu)
    d = np.ones(n_all, dtype=bool) if domain is None else np.asarray(pd.Series(domain).fillna(False), dtype=bool)
    d = d & y.notna().to_numpy() & (w > 0)
    yv = y.fillna(False).to_numpy(dtype=float)
    out = dict(n=int(d.sum()), events=int((yv[d] > 0).sum()), p=np.nan, se=np.nan, ci_low=np.nan, ci_high=np.nan,
               df=design_df(strata, psu, d), n_eff=np.nan, reliable=False, note="")
    wd = w * d
    tot = wd.sum()
    if out["n"] == 0 or tot <= 0:
        out["note"] = "empty domain"
        return out
    p = float((wd * yv).sum() / tot)
    z = wd * (yv - p) / tot
    var = _linearized_variance(z, strata, psu)
    se = float(np.sqrt(var))
    out.update(p=p, se=se)
    if out["df"] >= 1:
        t = stats.t.ppf(1 - alpha / 2, out["df"])
        if 0 < p < 1 and se > 0:
            s = t * se / (p * (1 - p))
            lo = 1 / (1 + np.exp(-(np.log(p / (1 - p)) - s)))
            hi = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + s)))
            out.update(ci_low=float(lo), ci_high=float(hi))
        if se > 0 and 0 < p < 1:
            out["n_eff"] = float(min(out["n"], p * (1 - p) / var))
    out["reliable"], out["note"] = reliability(out)
    return out


def _ci(est_log, se_log, df, alpha=0.05):
    if df < 1 or not np.isfinite(se_log):
        return np.nan, np.nan
    t = stats.t.ppf(1 - alpha / 2, df)
    return float(np.exp(est_log - t * se_log)), float(np.exp(est_log + t * se_log))


def ratio(a, b, w, strata, psu, domain, kind="log"):
    """Ratio of weighted totals R = sum(w*a)/sum(w*b) with Taylor variance and a t-based CI.

    a, b: per-row numeric arrays (already zero outside the domain). domain: rows used for the design df.
    kind "log": CI exp(log R +/- t*se/R). kind "logit": logit-scale CI, for ratios that are proportions in (0, 1)."""
    a, b, w = (np.asarray(x, dtype=float) for x in (a, b, w))
    ta, tb = (w * a).sum(), (w * b).sum()
    out = dict(est=np.nan, se=np.nan, lo=np.nan, hi=np.nan, df=design_df(strata, psu, domain))
    if tb <= 0 or ta <= 0:
        return out
    r = ta / tb
    se = float(np.sqrt(_linearized_variance(w * (a - r * b) / tb, strata, psu)))
    out.update(est=float(r), se=se)
    if se > 0 and out["df"] >= 1:
        if kind == "logit" and r < 1:
            t = stats.t.ppf(0.975, out["df"])
            s = t * se / (r * (1 - r))
            lg = np.log(r / (1 - r))
            out["lo"], out["hi"] = (float(1 / (1 + np.exp(-(lg + k * s)))) for k in (-1, 1))
        else:
            out["lo"], out["hi"] = _ci(np.log(r), se / r, out["df"])
    return out


def log_contrast(plus, minus, w, strata, psu, domain):
    """exp(sum log T(plus) - sum log T(minus)) where T(x) = sum(w*x); delta-method CI on the log scale.
    Used for lift = (found share) / (tested share)."""
    w = np.asarray(w, dtype=float)
    z = np.zeros(len(w))
    logest = 0.0
    out = dict(est=np.nan, se=np.nan, lo=np.nan, hi=np.nan, df=design_df(strata, psu, domain))
    for sign, group in ((1, plus), (-1, minus)):
        for x in group:
            x = np.asarray(x, dtype=float)
            t = (w * x).sum()
            if t <= 0:
                return out
            logest += sign * np.log(t)
            z += sign * w * x / t
    se = float(np.sqrt(_linearized_variance(z, strata, psu)))
    out.update(est=float(np.exp(logest)), se=se)
    if se > 0:
        out["lo"], out["hi"] = _ci(logest, se, out["df"])
    return out


def ratio_proportion(a, b, w, strata, psu, dom):
    """Ratio of totals that is a proportion (a within b), with the NCHS reliability fields.
    n = rows in the denominator, events = rows in the numerator, n_eff = p(1-p)/variance capped at n."""
    a, b, w = (np.asarray(x, dtype=float) for x in (a, b, w))
    r = ratio(a, b, w, strata, psu, np.asarray(dom, dtype=bool), "logit")
    n, events = int(((b > 0) & (w > 0)).sum()), int(((a > 0) & (w > 0)).sum())
    p, var = r["est"], r["se"] ** 2
    n_eff = float(min(n, p * (1 - p) / var)) if np.isfinite(var) and var > 0 and 0 < p < 1 else np.nan
    out = dict(p=p, se=r["se"], ci_low=r["lo"], ci_high=r["hi"], df=r["df"], n=n, events=events, n_eff=n_eff)
    out["reliable"], out["note"] = reliability(out)
    return out


def ratio_difference(a1, b1, a2, b2, w, strata, psu, dom):
    """Difference of two ratios of totals, R1 - R2, over (possibly overlapping-PSU) domains, with a t-based Wald CI.
    The linearized values are combined before the variance is taken, so shared PSUs are handled."""
    a1, b1, a2, b2, w = (np.asarray(x, dtype=float) for x in (a1, b1, a2, b2, w))
    out = dict(est=np.nan, se=np.nan, lo=np.nan, hi=np.nan, df=design_df(strata, psu, np.asarray(dom, dtype=bool)))
    t1, t2 = (w * b1).sum(), (w * b2).sum()
    if t1 <= 0 or t2 <= 0:
        return out
    r1, r2 = (w * a1).sum() / t1, (w * a2).sum() / t2
    z = w * (a1 - r1 * b1) / t1 - w * (a2 - r2 * b2) / t2
    se = float(np.sqrt(_linearized_variance(z, strata, psu)))
    out.update(est=float(r1 - r2), se=se)
    if out["df"] >= 1:
        t = stats.t.ppf(0.975, out["df"])
        out["lo"], out["hi"] = out["est"] - t * se, out["est"] + t * se
    return out


def rao_wu_weights(w, strata, psu, rng):
    """One Rao-Wu rescaled bootstrap replicate: within each stratum draw n_h - 1 of its n_h PSUs with replacement and
    rescale weights by n_h/(n_h - 1) times the draw count. Strata with a single PSU keep their weights."""
    w = np.asarray(w, dtype=float)
    new = w.copy()
    key = pd.DataFrame({"h": np.asarray(strata), "p": np.asarray(psu)})
    key["i"] = np.arange(len(w))
    for _, g in key.groupby("h", sort=False):
        units = g["p"].unique()
        n = len(units)
        if n < 2:
            continue
        draw = rng.choice(units, size=n - 1, replace=True)
        counts = pd.Series(draw).value_counts()
        mult = g["p"].map(counts).fillna(0).to_numpy() * n / (n - 1)
        new[g["i"].to_numpy()] = w[g["i"].to_numpy()] * mult
    return new


def reliability(r):
    """NCHS proportion standards as in plan v1.0 Section 5 item 6. r: dict from proportion(). Returns (ok, reason)."""
    if np.isnan(r["ci_low"]) or np.isnan(r["ci_high"]) or np.isnan(r["p"]):
        return False, "CI not estimable"
    width = (r["ci_high"] - r["ci_low"]) * 100
    if width >= 30:
        return False, "absolute CI width >= 30 points"
    if width > 5 and r["p"] > 0 and width / (r["p"] * 100) > 1.30:
        return False, "relative CI width > 130%"
    if r["events"] == 0:
        return False, "no events"
    if r["df"] < 8:
        return False, "design df < 8"
    if np.isnan(r["n_eff"]) or r["n_eff"] < 30:
        return False, "effective sample size < 30"
    return True, ""
