"""Nested t test (Prism: NESTED_T_TEST) and nested one-way ANOVA
(ONE_WAY_NESTED_ANOVA): REML with a random nested factor (the subcolumns
of each group), with Prism's result keys (verified against Prism 11.1:
tools/nested_parity.py).

groups[g][s] = values of subcolumn s of group (data set) g.
Denominator df: nested subcolumns - groups (Prism's legacy rule).

Values that do not vary within any subcolumn leave REML without an interior optimum (its likelihood grows
without bound as the residual variance goes to 0). Every value of each group equal: Prism 11.1 reports a
PERFECT_FIT with undefined tests (E-audit6), as Refract. Subcolumns constant but different: Refract takes
the limit, residual variance 0 and the analysis of the subcolumn means (their pooled variance is the
nested variance), with an undefined nesting test; Prism stops its optimiser at a residual variance of
about 1e-15 and reports a t that depends on where it stopped (KNOWN, tools/audit_parity.py).
"""

from __future__ import annotations

import math

import numpy as np

from ._scipy import stats
from .mixed import Reml, _effect, _p, _wald
from .numeric import no_spread, reference, stored


def _boundary(y, gi, si, keys, k):
    """The fit when no subcolumn varies: (kind, fit) with kind "perfect" (no subcolumn differs from the
    others of its group either) or "boundary" (residual variance 0; the subcolumn means analysed by least
    squares, their residual variance the nested variance)."""
    means = np.array([y[[i for i, s in enumerate(si) if s == key]][0] for key in keys])  # constant: exact
    g = np.array([key[0] for key in keys])
    xm = np.hstack([np.ones((len(keys), 1)), _effect(g, k)])
    ref = reference(means)
    beta, *_ = np.linalg.lstsq(xm, means - ref, rcond=None)
    resid = means - ref - xm @ beta
    beta[0] += ref
    perfect = all(no_spread(means[g == j]) for j in range(k))
    tau2 = 0.0 if perfect else float(resid @ resid) / (len(keys) - k)
    cov = tau2 * np.linalg.inv(xm.T @ xm)
    return ("perfect" if perfect else "boundary"), {"g": np.array([math.inf]), "s2": 0.0, "tau2": tau2,
                                                     "beta": beta, "cov": cov, "nll": -math.inf}


def _fit(groups):
    ys, gi, si = [], [], []
    for g, subs in enumerate(groups):
        for s, vals in enumerate(subs):
            for v in vals:
                if v is not None and math.isfinite(v):
                    ys.append(float(v))
                    gi.append(g)
                    si.append((g, s))
    y, gi = np.array(ys), np.array(gi)
    n, k = len(y), len(groups)
    if k < 2 or len(set(gi.tolist())) < k:
        raise ValueError("nested analysis: needs at least two groups, each with values")
    keys = sorted(set(si))
    if len(keys) <= k:
        raise ValueError("nested analysis: each group needs at least two subcolumns with values "
                         "(with one, the subcolumns' variance cannot be separated)")
    x = np.hstack([np.ones((n, 1)), _effect(gi, k)])
    if all(no_spread([y[i] for i, s in enumerate(si) if s == key]) for key in keys):
        kind, fit = _boundary(y, gi, si, keys, k)
        return y, x, {**fit, "kind": kind}, None, len(keys), k
    z = np.zeros((n, len(keys)))
    for i, s in enumerate(si):
        z[i, keys.index(s)] = 1.0
    try:
        full = Reml(y, x, [z]).fit()
        null = Reml(y, x, []).fit()
    except np.linalg.LinAlgError:
        raise ValueError("nested analysis: the values do not vary within the subcolumns, so the "
                         "variance components cannot be estimated") from None
    return y, x, full, null, len(keys), k


def _common(groups, alpha):
    y, x, f, null, n_sub, k = _fit(groups)
    s2 = f["s2"]
    if "kind" in f:  # no variation within the subcolumns: no likelihood-ratio test of the nesting
        tau2 = f["tau2"]
        random_effects = {"nestedFactor": {"sd": math.sqrt(tau2), "variance": tau2},
                          "residual": {"sd": 0.0, "variance": 0.0}}
        nesting = {"status": "UNDEFINED"}
    else:
        g = float(f["g"][0])
        chi = 2 * (null["nll"] - f["nll"])
        random_effects = {"nestedFactor": {"sd": math.sqrt(g * s2), "variance": g * s2},
                          "residual": {"sd": math.sqrt(s2), "variance": s2}}
        nesting = {"status": "VALID", "chiSquared": float(chi), "df": 1.0, "pValue": _p(stats.chi2.sf(chi, 1), alpha)}
    summary = {"treatmentCount": k, "matchedCount": n_sub, "pointCount": len(y)}
    return y, x, f, n_sub, k, random_effects, nesting, summary


def nested_t(params: dict, groups) -> dict:
    if len(groups) != 2:
        raise ValueError("a nested t test needs exactly two groups")
    opt = params.get("options", {})
    alpha = opt.get("significanceLevel", 0.05)
    y, x, f, n_sub, k, re_, nesting, summary = _common(groups, alpha)
    df = n_sub - k
    beta, cov = f["beta"], f["cov"]
    m = [float(beta[0] + beta[1]), float(beta[0] - beta[1])]
    se = 2 * math.sqrt(cov[1, 1])
    diff = 2 * float(beta[1])  # (the intercept, which may carry a large baseline, cancels)
    if opt.get("swapDirection", True):  # second minus first (verified)
        m, diff = [m[1], m[0]], -diff
    n = len(y)
    if f.get("kind") == "perfect":  # every value of each group equal (Prism 11.1, E-audit6)
        und = {"status": "UNDEFINED"}
        model = {"status": "VALID", "fitStatus": "PERFECT_FIT",
                 "fixedEffects": {"colFactor": {"tTest": dict(und), "fTest": dict(und)}},
                 "randomEffects": re_,
                 "differenceOfMeans": {"mean1": m[0], "mean2": m[1], "difference": diff, "stdErrorOfDifference": 0.0},
                 "nestingTest": nesting,
                 "goodnessOfFit": {"df": float(n - x.shape[1] - 2), "remlCriterion": 0.0},
                 "dataSummary": summary}
        return {"status": {"error": "PERFECT_FIT", "warning": []}, "tTestModel": model}
    t = diff / se
    fstat = t * t
    tc = stats.t.ppf(1 - alpha / 2, df)
    p = float(2 * stats.t.sf(abs(t), df))
    level = 100 * (1 - alpha)
    model = {"status": "VALID", "fitStatus": "CONVERGED",
             "fixedEffects": {"colFactor": {"tTest": {"status": "VALID", "t": abs(t), "df": float(df), "pValue": _p(p, alpha)},
                                            "fTest": {"status": "VALID", "f": fstat, "dfNumerator": 1.0,
                                                      "dfDenominator": float(df), "pValue": _p(p, alpha)}}},
             "randomEffects": re_,
             "differenceOfMeans": {"mean1": m[0], "mean2": m[1], "difference": diff, "stdErrorOfDifference": se,
                                   "confidenceIntervalOfDifference": {"lower": diff - tc * se, "upper": diff + tc * se,
                                                                      "level": level}},
             "nestingTest": nesting,
             "goodnessOfFit": {"df": float(n - x.shape[1] - 2),
                               "remlCriterion": stored(f["nll"] + (n - x.shape[1]) / 2 * math.log(2 * math.pi))},
             "dataSummary": summary}
    return {"status": {"error": "VALID", "warning": []}, "tTestModel": model}


def nested_one_way(params: dict, groups) -> dict:
    alpha = 0.05
    _, _, f, n_sub, k, re_, nesting, summary = _common(groups, alpha)
    df = n_sub - k
    if f.get("kind") == "perfect":  # every value of each group equal (as the nested t test, E-audit6)
        model = {"status": "VALID", "fitStatus": "PERFECT_FIT", "fixedEffects": {"colFactor": {"fTest": {"status": "UNDEFINED"}}},
                 "randomEffects": re_, "nestingTest": nesting, "dataSummary": summary}
        return {"status": {"error": "PERFECT_FIT", "warning": []}, "anovaModel": model}
    fstat = _wald(f["beta"], f["cov"], list(range(1, k)))
    model = {"status": "VALID", "fitStatus": "CONVERGED",
             "fixedEffects": {"colFactor": {"fTest": {"status": "VALID", "f": fstat, "dfNumerator": float(k - 1),
                                                      "dfDenominator": float(df),
                                                      "pValue": _p(stats.f.sf(fstat, k - 1, df), alpha)}}},
             "randomEffects": re_, "nestingTest": nesting, "dataSummary": summary}
    return {"status": {"error": "VALID", "warning": []}, "anovaModel": model}
