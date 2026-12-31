"""Multiple linear regression (Prism: MULTIPLE_LINEAR_REGRESSION) and multiple
logistic regression (MULTIPLE_LOGISTIC_REGRESSION) on a multiple-variables
table, with Prism's result keys (verified against a Prism-made sample and
tools/multreg_parity.py).
"""

from __future__ import annotations

import math

import numpy as np

from . import normality as NT
from ._scipy import optimize, special, stats
from .cox import _level, design
from .logistic import newton_weights, odds


def _p(value: float, alpha: float = 0.05) -> dict:
    return {"value": float(value), "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


def _term_labels(titles, comps, reserved=()) -> list[str]:
    """The titles used to label the model's predictors: a title shared by two predictor columns gets
    " (2)", " (3)", ... on its later columns (the first keeps the title), so terms, coefficients and
    the ANOVA components stay distinct. A suffixed label never takes a name that is already in use:
    the titles of the model's predictors keep their own names, so predictors titled X, X and X (2) are
    labelled X, X (3) and X (2) (fourth external review H03); `reserved` names (the "Intercept" of a
    model with one) count as used by an earlier term. Other titles are unchanged."""
    labels = list(titles)
    cols = [c["variables"][0]["col"]["idx"] for c in comps]
    taken = {titles[i] for i in cols} | set(reserved)
    first: set[str] = set(reserved)
    for i in cols:
        t = titles[i]
        if t not in first:
            first.add(t)
            continue
        k = 2
        while f"{t} ({k})" in taken:
            k += 1
        labels[i] = f"{t} ({k})"
        taken.add(labels[i])
    return labels


def _matrix(params, columns, titles, extra_cols=()):
    m = params["model"]
    comps = [c for c in m["modelDef"] if c.get("componentType") != "INTERCEPT"]
    intercept = any(c.get("componentType") == "INTERCEPT" for c in m["modelDef"])
    yi = m["dependentVariable"]["col"]["idx"]
    used = [yi, *(c["variables"][0]["col"]["idx"] for c in comps)]
    if not all(isinstance(i, int) and 0 <= i < len(columns) for i in used):  # (-1 must not wrap to the last column)
        raise ValueError("a variable of this regression is not in the table: change the parameters to choose again")
    titles = _term_labels(titles, comps, ("Intercept",) if intercept else ())
    xcols, names = design(columns, titles, m.get("variableInfo", []), comps)
    keep = [r for r in range(len(columns[yi])) if columns[yi][r] not in (None, "")
            and all(c[r] is not None for c in xcols) and all(columns[i][r] not in (None, "") for i in extra_cols)]
    x = np.array([[c[r] for c in xcols] for r in keep], float).reshape(len(keep), len(xcols))
    if intercept:
        x = np.hstack([np.ones((len(keep), 1)), x])
        names = ["Intercept", *names]
    # one component per model term, mapped to its design columns by the term's own variable (a
    # categorical spans one column per non-reference level), never by matching names
    comp_cols, pos = [], 1 if intercept else 0
    for c in comps:
        i = c["variables"][0]["col"]["idx"]
        n_c = len(design(columns, titles, m.get("variableInfo", []), [c])[0])
        comp_cols.append((titles[i], list(range(pos, pos + n_c))))
        pos += n_c
    return x, names, keep, yi, intercept, comp_cols


def _aicc(fit_term, n: int, k: int):
    """AICc = fit term (-2 log L up to a constant) + 2k + 2k(k + 1) / (n - k - 1); "undefined" when
    n <= k + 1 (the small-sample correction has no finite value) or the fit is exact (log of zero),
    as nonlinear fits report it.  Every other result of the fit stays."""
    if fit_term is None or n - k - 1 <= 0:
        return "undefined"
    return fit_term + 2 * k + 2 * k * (k + 1) / (n - k - 1)


def _vif(x, intercept):
    out_vif, out_r2 = {}, {}
    p = x.shape[1]
    for j in range(p):
        key = f"β{j}" if intercept else f"β{j + 1}"
        if intercept and j == 0:
            out_vif[key], out_r2[key] = "undefined", "undefined"
            continue
        others = np.delete(x, j, axis=1)
        coef, *_ = np.linalg.lstsq(others, x[:, j], rcond=None)
        res = x[:, j] - others @ coef
        tot = x[:, j] - x[:, j].mean() if intercept else x[:, j]
        r2 = float(1 - (res @ res) / (tot @ tot))
        out_r2[key], out_vif[key] = r2, 1 / (1 - r2)
    return {"vif": out_vif, "r2": out_r2}


def _standardize(x, intercept: bool):
    """The design in a well-conditioned parametrisation: with an intercept (column 0) the other columns
    are centred on their means, and every column is scaled to unit RMS (the intercept column stays 1).
    Centring a column is a change of parametrisation only when the model has an intercept, so a model
    without one is scaled only (fourth external review H08). Returns (z, t) with b = t @ gamma for the
    coefficients gamma of z: each slope gamma_j / scale_j, the intercept gamma_0 - sum(shift_j * slope_j);
    the fitted values z @ gamma equal x @ b, whatever constant was added to a predictor (H06)."""
    n, p = x.shape
    shift = np.zeros(p)
    if intercept and n:
        shift[1:] = x[:, 1:].mean(axis=0)
    z = x - shift
    scale = np.sqrt((z * z).mean(axis=0)) if n else np.ones(p)
    scale[~(scale > 0)] = 1.0
    if intercept:
        scale[0] = 1.0
    z = z / scale
    t = np.diag(1 / scale)
    if intercept:
        t[0, 1:] = -shift[1:] / scale[1:]
    return z, t


def _least_squares(x, y, intercept: bool):
    """Least squares of y on design x, solved stably on the standardized design (_standardize) by QR;
    the coefficients and their unscaled covariance ((X'X)^-1) are transformed back. Returns (the
    centred-scaled design z, coefficients, residuals, unscaled covariance, whether the fit is stable).
    Raises ValueError for collinear predictors."""
    n, p = x.shape
    z, t = _standardize(x, intercept)
    sv = np.linalg.svd(z, compute_uv=False)
    if sv.size < p or sv[-1] <= sv[0] * max(n, p) * np.finfo(float).eps:
        raise ValueError("multiple linear regression cannot be fitted: a predictor is constant or a combination "
                         "of the others (or there are fewer rows than parameters)")
    q, r = np.linalg.qr(z)
    gamma = np.linalg.solve(r, q.T @ y)
    res = y - z @ gamma
    rinv = np.linalg.solve(r, np.eye(p))
    b = t @ gamma
    cov = t @ (rinv @ rinv.T) @ t.T
    stable = bool(sv[0] / sv[-1] < 1 / math.sqrt(np.finfo(float).eps))
    return z, b, res, cov, stable


def multiple_linear(params: dict, columns, titles) -> dict:
    conf, diag = params.get("confidence", {}), params.get("diagnostics", {})
    level, alpha = conf.get("confidenceLevel", 95.0), diag.get("alpha", 0.05)
    x, names, keep, yi, intercept, comp_cols = _matrix(params, columns, titles)
    y = np.array([float(columns[yi][r]) for r in keep])
    n, p = x.shape
    # Keep the same response origin for QR, total SS and every reduced model.
    # Subtract an observed value first so a large offset cannot round away the mean.
    origin = y[0] if intercept and n else 0.0
    y = y - origin
    if p <= int(intercept):
        raise ValueError("regression needs at least one predictor")
    z, b, res, unscaled_cov, stable = _least_squares(x, y, intercept)
    if intercept:
        b[0] += origin
    ss = float(res @ res)
    df = n - p
    if df <= 0:
        raise ValueError("regression needs more complete observations than parameters for residual degrees of freedom")
    if not np.any(y):
        raise ValueError("the response has no variation. Regression significance and R squared are undefined.")
    if ss <= (np.finfo(float).eps * max(n, p)) ** 2 * float(y @ y):
        raise ValueError("the fit is exact within numerical precision. Residual variance and significance tests "
                         "cannot be estimated reliably.")
    ms = ss / df
    cov = unscaled_cov * ms
    se = np.sqrt(np.diag(cov))
    tc = stats.t.ppf(1 - (1 - level / 100) / 2, df)
    keys = [f"β{j}" if intercept else f"β{j + 1}" for j in range(p)]
    wald = conf.get("ciMethod", "PROFILE_LIKELIHOOD") != "PROFILE_LIKELIHOOD"
    pars = {}
    for j, k in enumerate(keys):
        t = b[j] / se[j]
        pars[k] = {"variableName": names[j], "estimate": float(b[j]), "se": float(se[j]) if wald else "undefined",
                   "ci": {"lower": float(b[j] - tc * se[j]), "upper": float(b[j] + tc * se[j]), "level": level}}
        if diag.get("parSignificanceTest", True):
            pars[k]["significanceTest"] = {"status": "VALID", "statistic": float(abs(t)),
                                           "pValue": _p(2 * stats.t.sf(abs(t), df), alpha)}
    model = {"status": "COMPLETED", "fitStatus": "CONVERGED", "isFitStable": stable, "parameters": pars}
    if diag.get("parMulticollinearity"):
        model["multcollinearity"] = _vif(z, intercept)  # centring and scaling leave each R² unchanged
    if diag.get("parCorrelation"):
        sd = np.sqrt(np.diag(cov))
        corr = cov / np.outer(sd, sd)
        model["covariance"] = {a: {c: float(corr[ia, ic]) for ic, c in enumerate(keys)} for ia, a in enumerate(keys)}
    ybar = y.mean() if intercept else 0.0
    sst = float(((y - ybar) ** 2).sum())
    ssr = max(0.0, sst - ss)
    df_reg = p - (1 if intercept else 0)
    f = (ssr / df_reg) / ms
    comps = {}
    for name, cols_ in comp_cols:
        xr = np.delete(z, cols_, axis=1)  # spans the same space as the reduced design
        br, *_ = np.linalg.lstsq(xr, y, rcond=None)
        rr = y - xr @ br
        ssc = max(0.0, float(rr @ rr) - ss)
        dfc = len(cols_)
        fc = (ssc / dfc) / ms
        comps[name] = {"ss": ssc, "ms": ssc / dfc,
                       "fStatistic": {"f": fc, "dfNumerator": float(dfc), "dfDenominator": float(df),
                                      "pValue": _p(stats.f.sf(fc, dfc, df), alpha)}}
    anova = {"regression": {"ss": ssr, "ms": ssr / df_reg,
                            "fStatistic": {"f": f, "dfNumerator": float(df_reg), "dfDenominator": float(df),
                                           "pValue": _p(stats.f.sf(f, df_reg, df), alpha)}},
             "componentList": comps, "residual": {"ss": ss, "df": float(df), "ms": ms},
             "total": {"ss": sst, "df": float(n - (1 if intercept else 0))}}
    r2 = max(0.0, 1 - ss / sst)
    k = p + 1
    gof = {"df": float(df), "multipleR": math.sqrt(max(r2, 0.0)), "r2": r2,
           "adjR2": 1 - (1 - r2) * (n - (1 if intercept else 0)) / df, "ss": ss, "syx": math.sqrt(ms),
           "rmse": math.sqrt(ss / (n - 1)), "aicc": _aicc(n * math.log(ss / n) if ss > 0 else None, n, k)}
    out = {"equation": "", "anovaTable": anova, "model": model, "goodnessOfFit": gof}
    nt = {}
    fewest = {name: nmin for _, name, _, nmin in NT.TESTS}  # the residuals: the same minimum sizes (E-audit4)
    for flag, key, fn in (("normalityTestDP", "dAgostinoPearsonTest", NT.dagostino_pearson),
                          ("normalityTestAD", "andersonDarlingTest", NT.anderson_darling),
                          ("normalityTestSW", "shapiroWilkTest", NT.shapiro_wilk),
                          ("normalityTestKS", "kolmogorovSmirnovTest", NT.kolmogorov_smirnov)):
        if diag.get(flag):
            nt[key] = {"status": "TOO_FEW_POINTS"} if len(res) < fewest[key] else fn(res, alpha)
    if nt:
        out["normalityTests"] = nt
    total = len(columns[yi])
    summary = {"rowsTotal": total, "rowsSkipped": total - n, "rowsAnalyzed": n, "parTotal": p, "casesParRatio": n / p}
    warn = []
    if params.get("interpolation", {}).get("fromData"):
        xi = {v["col"]["idx"] for c in params["model"]["modelDef"] for v in c.get("variables", [])}
        nrows = max(len(c) for c in columns)
        unknown = [r for r in range(nrows) if (r >= len(columns[yi]) or columns[yi][r] in (None, ""))
                   and all(r < len(columns[i]) and columns[i][r] not in (None, "") for i in xi)]
        if not unknown:  # nothing to interpolate (verified)
            warn.append("INTERPOLATION_UNDEFINED_VARIABLE")
    return {"status": {"error": "VALID", "warning": warn}, "models": {"Model 1": out}, "dataSummary": summary}


# --------------------------------------------------------------- logistic
def _loglik(b, x, y):
    eta = x @ b
    return float(np.sum(y * eta - np.logaddexp(0, eta)))


def _fit_logit(x, y, fixed=None, start=None):
    p = x.shape[1]
    b = np.zeros(p) if start is None else np.array(start, float)
    free = [i for i in range(p) if not fixed or i not in fixed]
    if fixed:
        for i, v in fixed.items():
            b[i] = v
    for _ in range(200):
        pr = special.expit(x @ b)
        g = x.T @ (y - pr)
        h = (x * newton_weights(pr)[:, None]).T @ x
        if not free:
            break
        step = np.linalg.solve(h[np.ix_(free, free)], g[free])
        cur = _loglik(b, x, y)
        nb = b.copy()
        nb[free] += step
        while _loglik(nb, x, y) < cur - 1e-12 and np.abs(step).max() > 1e-15:
            step /= 2
            nb = b.copy()
            nb[free] += step
        b = nb
        if np.abs(step).max() < 1e-13 * (1 + np.abs(b).max()):
            break
    pr = special.expit(x @ b)
    h = (x * (pr * (1 - pr))[:, None]).T @ x
    return b, _loglik(b, x, y), h


def separation(x, y) -> bool:
    """Whether the outcomes are completely or quasi-completely separated by the design x: some
    coefficient vector b != 0 has x_i b >= 0 for every event and x_i b <= 0 for every non-event. Then
    the likelihood keeps rising along b and there is no finite maximum-likelihood fit. Decided by a
    linear programme (as in Konis's detection): maximise the summed signed margins with b in [-1, 1];
    a positive optimum means separation. The columns are scaled first, and centred only when the
    design has a constant (intercept) column: centring a column of a model without an intercept would
    test a different model (X 1..6 against 000111 is separated by X - 3.5 but not by any multiple of
    X: fourth external review H08)."""
    z = x.astype(float).copy()
    spread = np.ptp(z, axis=0) > 0 if len(z) else np.zeros(z.shape[1], bool)
    has_constant = bool(len(z)) and any(not spread[j] and z[0, j] != 0 for j in range(z.shape[1]))
    for j in range(z.shape[1]):
        c = z[:, j]
        if spread[j]:
            c = c - c.mean() if has_constant else c
            z[:, j] = c / math.sqrt(float((c * c).mean()))
    s = np.where(y > 0.5, 1.0, -1.0)
    a = -(s[:, None] * z)  # -s_i x_i b <= 0
    res = optimize.linprog(a.sum(axis=0), A_ub=a, b_ub=np.zeros(len(y)), bounds=[(-1, 1)] * z.shape[1],
                           method="highs")
    return bool(res.status == 0 and -res.fun > 1e-7 * len(y))


def hosmer_lemeshow(p, y, groups: int = 10):
    """Hosmer-Lemeshow: groups bounded by the deciles of the predicted
    probabilities (Weibull quantiles, (n+1)p; tied probabilities stay
    together), group i holding q_i < p <= q_(i+1); chi2 with groups - 2 df
    (verified on a Prism sample with ties and 4 Prism runs without: only this
    quantile rule fits all)."""
    q = np.quantile(p, np.linspace(0, 1, groups + 1), method="weibull")
    chi, used = 0.0, 0
    for i in range(groups):
        sel = (p > q[i]) if i else (p >= q[0])
        idx = np.where(sel & (p <= q[i + 1]))[0]
        if not len(idx):
            continue
        used += 1
        o, e, m = y[idx].sum(), p[idx].sum(), len(idx)
        chi += (o - e) ** 2 / (e * (1 - e / m)) if 0 < e < m else 0.0
    if used < 3:  # fewer than three groups of predicted probabilities: Prism's INVALID (E-audit4)
        return None, groups - 2
    return float(chi), groups - 2


def multiple_logistic(params: dict, columns, titles) -> dict:
    from .logistic import _mw_p, roc_area_groups

    m = params["model"]
    conf, diag = params.get("confidence", {}), params.get("diagnostics", {})
    level, alpha = conf.get("confidenceLevel", 95.0), diag.get("alpha", 0.05)
    x, names, keep, yi, intercept, _ = _matrix(params, columns, titles)
    # outcomes compared as text: a numeric outcome column holds 1.0 where the parameters say "1"
    ylab = [_level(columns[yi][r]) for r in keep]
    info = {v["variable"]["col"]["idx"]: v for v in m.get("variableInfo", [])}
    levels = list(dict.fromkeys(_level(v) for v in columns[yi] if v not in (None, "")))
    if len(levels) != 2:
        raise ValueError("multiple logistic regression needs an outcome with exactly two values (such as 0 and 1); "
                         f"{titles[yi]!r} has {len(levels)}" + (f": {', '.join(levels[:5])}" if levels else ""))
    yinfo = info.get(yi, {})
    o0, o1 = (_level((m.get(k) or {}).get("value", "")) for k in ("outcome0", "outcome1"))
    if o0 in levels and o1 in levels and o0 != o1:  # the model's coding wins (verified)
        ref = o0
    elif yinfo.get("referenceLevelType", "AUTO_FIRST_LEVEL") == "AUTO_FIRST_LEVEL":
        ref = levels[0]
    else:
        ref = _level(yinfo.get("referenceLevelValue", levels[0]))
        ref = ref if ref in levels else levels[0]
    other = next(v for v in levels if v != ref)
    y = np.array([0.0 if v == ref else 1.0 for v in ylab])
    n, p = x.shape
    total = len(columns[yi])
    k1 = int(y.sum())
    summary = {"outcome0Label": ref, "outcome1Label": other, "rowsTotal": total, "rowsSkipped": total - n,
               "rowsAnalyzed": n, "outcome0Count": n - k1, "outcome1Count": k1, "parTotal": p,
               "observationsParRatio": n / p, "observations0ParRatio": (n - k1) / p, "observations1ParRatio": k1 / p}
    keys = [f"β{j}" if intercept else f"β{j + 1}" for j in range(p)]
    if separation(x, y):
        return _logistic_interrupted(keys, names, n, p, level, diag, summary)
    # fitted on the standardized design (_standardize: predictors centred when there is an intercept,
    # scaled): the coefficients and predictions do not depend on a constant added to a predictor (H06)
    zx, tr = _standardize(x, intercept)
    g, ll, hz = _fit_logit(zx, y)
    b = tr @ g
    cov = tr @ np.linalg.inv(hz) @ tr.T
    se = np.sqrt(np.diag(cov))
    p0 = y.mean()
    ll0 = float(n * (p0 * math.log(p0) + (1 - p0) * math.log(1 - p0)))
    z = stats.norm.ppf(1 - (1 - level / 100) / 2)
    profile = conf.get("ciMethod", "PROFILE_LIKELIHOOD") == "PROFILE_LIKELIHOOD"
    crit = stats.chi2.ppf(level / 100, 1)
    # a slope is one coordinate of the standardized fit (b_j = g_j / scale_j); the intercept (at every
    # predictor 0) is profiled in the design scaled but not centred, where it is one coordinate too
    scale = 1 / np.diag(tr)
    raw = np.sqrt((x * x).mean(axis=0))
    raw[~(raw > 0)] = 1.0
    if intercept:
        raw[0] = 1.0
    xs = x / raw
    cis = []
    for j in range(p):
        if not profile:
            cis.append((b[j] - z * se[j], b[j] + z * se[j]))
            continue

        def gfun(v, j=j):
            if intercept and j == 0:
                return _fit_logit(xs, y, {0: v}, start=b * raw)[1] - (ll - crit / 2)
            return _fit_logit(zx, y, {j: v * scale[j]}, start=g)[1] - (ll - crit / 2)

        ends = []
        for sgn in (-1, 1):
            a_, step = b[j], se[j]
            bb = a_ + sgn * step
            for _ in range(60):
                if gfun(bb) < 0:
                    break
                a_, step = bb, step * 2
                bb = b[j] + sgn * step
            ends.append(optimize.brentq(gfun, min(a_, bb), max(a_, bb), xtol=1e-14, rtol=1e-14))
        cis.append(tuple(ends))
    se_out = ["undefined"] * p if profile else [float(s) for s in se]
    pars, ors = {}, {}
    for j, k in enumerate(keys):
        pars[k] = {"variableName": names[j], "estimate": float(b[j]), "se": se_out[j],
                   "ci": {"lower": float(cis[j][0]), "upper": float(cis[j][1]), "level": level}}
        orv = odds(b[j])
        ors[k] = {"variableName": names[j], "estimate": orv,
                  "se": "undefined" if profile or isinstance(orv, str) else float(orv * se[j]),
                  "ci": {"lower": odds(cis[j][0]), "upper": odds(cis[j][1]), "level": level}}
        if diag.get("parSignificanceTest"):
            zz = b[j] / se[j]
            pars[k]["significanceTest"] = {"status": "VALID", "statistic": float(abs(zz)),
                                           "pValue": _p(2 * stats.norm.sf(abs(zz)), alpha)}
    model = {"status": "COMPLETED", "fitStatus": "CONVERGED", "isFitStable": True, "parameters": pars}
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    model["covariance"] = {a: {c: float(corr[ia, ic]) for ic, c in enumerate(keys)} for ia, a in enumerate(keys)}
    if diag.get("parMulticollinearity"):
        model["multcollinearity"] = _vif(zx, intercept)  # centring and scaling leave each R² unchanged
    out = {"equation": "", "model": model}
    if diag.get("oddsRatio", True):
        out["oddsRatios"] = ors

    def aicc(ll_, k):
        return _aicc(-2 * ll_, n, k)

    out["modelDiagnostics"] = {
        "nullModel": {"df": float(n - 1), "aicc": aicc(ll0, 1), "logLikelihood": -ll0, "deviance": -2 * ll0},
        "selectedModel": {"df": float(n - p), "aicc": aicc(ll, p), "logLikelihood": -ll, "deviance": -2 * ll}}
    pr = special.expit(zx @ g)
    if diag.get("roc", True):
        a, sa = roc_area_groups(pr[y == 1], pr[y == 0])
        out["rocAnalysis"] = {"status": "VALID", "area": a, "se": sa,
                              "ci": {"lower": max(0.0, a - z * sa), "upper": min(1.0, a + z * sa), "level": level},
                              "pValue": _p(_mw_p(pr, y), alpha)}
    if diag.get("classificationTable", True):
        cut = diag.get("classificationCutoff", 0.5)
        pred = pr >= cut
        tab = {}
        for lab, obs in (("observed0", 0.0), ("observed1", 1.0)):
            sel = y == obs
            p1 = int((pred & sel).sum())
            tot = int(sel.sum())
            tab[lab] = {"predicted0": tot - p1, "predicted1": p1, "total": tot,
                        "percentCorrect": 100 * ((tot - p1) if obs == 0 else p1) / tot}
        out["classificationTable"] = tab
    lr = 2 * (ll - ll0)
    cs = 1 - math.exp(-lr / n)
    out["r2"] = {"r2TJ": float(pr[y == 1].mean() - pr[y == 0].mean()), "r2MF": 1 - ll / ll0, "r2CS": cs,
                 "r2NA": cs / (1 - math.exp(2 * ll0 / n))}
    ht = {}
    if diag.get("hlTest"):
        chi, dfh = hosmer_lemeshow(pr, y)
        ht["hlTest"] = {"status": "INVALID"} if chi is None else \
            {"status": "VALID", "statistic": chi, "pValue": _p(stats.chi2.sf(chi, dfh), alpha)}
    if diag.get("likelihoodRatioTest"):
        ht["likelihoodRatioTest"] = {"status": "VALID", "statistic": lr, "pValue": _p(stats.chi2.sf(lr, p - 1), alpha)}
    if ht:
        out["hypothesisTests"] = ht
    return {"status": {"error": "VALID", "warning": []}, "models": {"Model 1": out}, "dataSummary": summary}


def _logistic_interrupted(keys, names, n, p, level, diag, summary) -> dict:
    """Prism's results when the outcomes are separated (no finite maximum-likelihood fit): the fit
    INTERRUPTED, every estimate and model statistic "undefined", the ROC and Hosmer-Lemeshow tests
    INVALID, no classification table (verified, Prism 11.1, third external review probe: complete
    separation by one continuous predictor). The likelihood-ratio test, when asked for, is taken as
    INVALID too (not probed)."""
    u = "undefined"

    def coef(j):
        return {"variableName": names[j], "estimate": u, "se": u, "ci": {"lower": u, "upper": u, "level": level}}

    model = {"status": "INTERRUPTED", "fitStatus": "INTERRUPTED", "isFitStable": False,
             "parameters": {k: coef(j) for j, k in enumerate(keys)}}
    out = {"equation": "", "model": model}
    if diag.get("oddsRatio", True):
        out["oddsRatios"] = {k: coef(j) for j, k in enumerate(keys)}
    out["modelDiagnostics"] = {m: {"df": float(df), "aicc": u, "logLikelihood": u, "deviance": u}
                               for m, df in (("nullModel", n - 1), ("selectedModel", n - p))}
    if diag.get("roc", True):
        out["rocAnalysis"] = {"status": "INVALID"}
    out["r2"] = {"r2TJ": u, "r2MF": u, "r2CS": u, "r2NA": u}
    ht = {t: {"status": "INVALID"} for t in ("hlTest", "likelihoodRatioTest") if diag.get(t)}
    if ht:
        out["hypothesisTests"] = ht
    return {"status": {"error": "VALID", "warning": []}, "models": {"Model 1": out}, "dataSummary": summary}
