"""Cox proportional-hazards regression (Prism: MULTIPLE_COX_REGRESSION) on a
multiple-variables table, with Prism's result keys (verified against Prism
11.1: tools/cox_parity.py).

Tied event times by Efron, Breslow or exactly; Newton-Raphson on the partial
log-likelihood; Wald or profile-likelihood intervals; categorical
covariates as indicators against the reference (first) level.
"""

from __future__ import annotations

import math

import numpy as np

from . import terms as TM
from ._scipy import optimize, stats
from .logistic import odds

TIES = ("EFRON", "BRESLOW", "EXACT")  # model.tiesMethod
# the exact likelihood's integral over s = e^z, by the trapezium rule: the integrand falls off double
# exponentially to the right and as e^((m+1) z) to the left, so the rule is exact to rounding
_Z = np.linspace(-40.0, 6.6, 467)
_S = np.exp(_Z)


def _exact_term(er, ev, xr, grad: bool):
    """The exact share of one time with several events: the probability that they all come before the
    survivors, over every order the times hidden behind the tie may have had (Kalbfleisch and Prentice):
    the integral over s > 0 of e^-s times the product over the events of 1 - exp(-s w_i / W), with W the
    survivors' summed weight. As Prism computes it (E-reg). -> (log-likelihood, gradient, Hessian)"""
    p = xr.shape[1]
    zero = (0.0, np.zeros(p), np.zeros((p, p)))
    if ev.all():
        return zero  # nobody is left to compare them with
    left = ~ev
    top = float(er[left].max())
    w = np.exp(er[left] - top)
    total = w.sum()
    ly = np.minimum((er[ev] - top - math.log(total))[:, None] + _Z, 6.5)  # ln(s w / W); from 665 on, e^-y is 0
    y = np.exp(ly)
    small = ly < -36
    with np.errstate(divide="ignore", under="ignore"):
        g = np.where(small, ly, np.log(-np.expm1(-y))).sum(axis=0) - _S + _Z
    high = g.max()
    f = np.exp(g - high)
    ll = float(high + math.log(f.sum() * (_Z[1] - _Z[0])))
    if not grad:
        return ll, None, None
    y = np.where(small, 1e-16, y)
    a = y / np.expm1(y)  # d log(1 - e^-y) / d log y
    c = a + y * a / np.expm1(-y)  # its derivative
    f /= f.sum()
    mean = (w[:, None] * xr[left]).sum(axis=0) / total
    centred = xr[left] - mean
    spread = (centred.T * w) @ centred / total
    dev = xr[ev] - mean
    slopes = a.T @ dev  # at each s, the gradient of the integrand's logarithm
    gradient = f @ slopes
    off = slopes - gradient
    hess = (dev.T * (c @ f)) @ dev - float((a @ f).sum()) * spread + (off.T * f) @ off
    return ll, gradient, hess


def _p(value: float, alpha: float = 0.05) -> dict:
    return {"value": float(value), "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


def partial_loglik(beta, t, d, x, grad: bool = False, ties: str = "EFRON"):
    """Partial log-likelihood (and gradient, Hessian). The weights exp(x b) of each risk set are
    taken relative to the largest one in it (log-sum-exp), so a covariate far from 0 (an offset of 2000:
    fourth external review H07) cannot overflow them; the ratios, and so the likelihood, are unchanged."""
    eta = x @ beta
    ll = 0.0
    p = x.shape[1]
    g = np.zeros(p)
    h = np.zeros((p, p))
    for tt in np.unique(t[d == 1]):
        risk = t >= tt
        ev = (t[risk] == tt) & (d[risk] == 1)
        xr, er = x[risk], eta[risk]
        top = float(er.max())
        w = np.exp(er - top)
        m = int(ev.sum())
        if m > 1 and ties == "EXACT":
            part = _exact_term(er, ev, xr, grad)
            ll += part[0]
            if grad:
                g += part[1]
                h += part[2]
            continue
        s0r, s1r = w.sum(), (w[:, None] * xr).sum(axis=0)
        s2r = (xr.T * w) @ xr
        s0e, s1e = w[ev].sum(), (w[ev, None] * xr[ev]).sum(axis=0)
        s2e = (xr[ev].T * w[ev]) @ xr[ev]
        ll += float(er[ev].sum())
        g += xr[ev].sum(axis=0)
        for k in range(m):
            f = 0.0 if ties == "BRESLOW" else k / m  # Efron's share of the tied events (Breslow: none)
            s0 = s0r - f * s0e
            s1 = s1r - f * s1e
            s2 = s2r - f * s2e
            ll -= math.log(s0) + top
            mu = s1 / s0
            g -= mu
            h -= s2 / s0 - np.outer(mu, mu)
    return (ll, g, h) if grad else ll


def fit(t, d, x, fixed: dict | None = None, start=None, ties: str = "EFRON"):
    p = x.shape[1]
    b = np.zeros(p) if start is None else np.array(start, float)
    free = [i for i in range(p) if not fixed or i not in fixed]
    if fixed:
        for i, v in fixed.items():
            b[i] = v
    ll, g, h = partial_loglik(b, t, d, x, True, ties)
    for it in range(100):
        if not free:
            break
        try:
            step = np.linalg.solve(-h[np.ix_(free, free)], g[free])
        except np.linalg.LinAlgError:
            if not it:  # singular at the start: a constant or duplicated covariate
                raise
            break  # the information vanished on the way: a coefficient running off to infinity
        nb = b.copy()
        nb[free] += step
        nll = partial_loglik(nb, t, d, x, ties=ties)
        while nll < ll - 1e-12 and np.abs(step).max() > 1e-15:
            step /= 2
            nb = b.copy()
            nb[free] += step
            nll = partial_loglik(nb, t, d, x, ties=ties)
        b = nb
        ll, g, h = partial_loglik(b, t, d, x, True, ties)
        if np.abs(step).max() < 1e-12 * (1 + np.abs(b).max()):
            break
    return b, ll, h


def harrell_c(t, d, risk):
    """Harrell's C: an event at t_i is comparable with every later time and
    with censored observations at the same time; tied risks count 1/2
    (verified)."""
    num = den = 0.0
    n = len(t)
    for i in range(n):
        if not d[i]:
            continue
        for j in range(n):
            if j != i and (t[j] > t[i] or (t[j] == t[i] and not d[j])):
                den += 1
                num += 1.0 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
    return num / den if den else math.nan


def harrell_se(t, d, risk) -> float:
    """The standard error of Harrell's C: C as a ratio of two U-statistics (over the pairs: +1 or -1 where
    the risks order them rightly or wrongly; 1 where they are comparable), with their unbiased variances
    and the delta method (Kang et al., Stat Med 2015); Prism's to every digit (E-reg)."""
    n = len(t)
    after = (d[:, None] == 1) & ((t[None, :] > t[:, None]) | ((t[None, :] == t[:, None]) & (d[None, :] == 0)))
    np.fill_diagonal(after, False)
    sign = np.sign(risk[:, None] - risk[None, :]) * after
    a, r = sign + sign.T, (after | after.T).astype(float)
    if n < 4 or not r.any():
        return math.nan

    def cov(u, v):
        return (4 * float(u.sum(axis=1) @ v.sum(axis=1)) - 2 * float((u * v).sum())
                - 2 * (2 * n - 3) / (n * (n - 1)) * float(u.sum() * v.sum())) / (n * (n - 1) * (n - 2) * (n - 3))

    top, low = float(a.sum()) / (n * (n - 1)), float(r.sum()) / (n * (n - 1))
    var = (cov(a, a) / low**2 - 2 * top / low**3 * cov(a, r) + top**2 / low**4 * cov(r, r)) / 4
    return math.sqrt(var) if var > 0 else math.nan


def _level(v) -> str:
    """An outcome as text: 1.0 and "1" alike (a numeric event column)."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v).strip()


def _coded_rows(events, zero, one) -> set[int]:
    """Rows whose outcome is one of the two coded values (outcome0: censored,
    outcome1: the event).  Prism skips a row holding any other value (a 2 in a
    0/1 column: rowsSkipped, verified), so it is neither an event nor censored.
    Without a configured outcome0 (older parameters) every non-event counts
    as censored."""
    allowed = {_level(one), _level(zero)} if _level(zero) else None
    return {r for r, v in enumerate(events) if v not in (None, "") and (allowed is None or _level(v) in allowed)}


def _subjects(m: dict, columns, titles, model_def=None, also=()):
    """The rows a fit uses: (times, events 0/1, covariates, row numbers, covariate names, all rows, terms),
    or None when there are none. also: the terms of the model compared with, whose variables must have a
    value too."""
    ti, di = m["timeVariable"]["col"]["idx"], m["dependentVariable"]["col"]["idx"]
    if not all(isinstance(i, int) and 0 <= i < len(columns) for i in (ti, di)):
        # no time (or outcome) variable: Prism stores the reference as idx -1 when the time column is
        # empty, and reports INVALID_DATA (Prism 11.1, E-audit6); -1 must not wrap to the last column
        return None
    one = m.get("outcome1", {}).get("value", "1")
    comps = TM.predictors(m["modelDef"] if model_def is None else model_def)
    info = m.get("variableInfo", [])
    used = TM.used([*comps, *TM.predictors(also)])
    n_total = len(columns[ti])
    coded = _coded_rows(columns[di], m.get("outcome0", {}).get("value", ""), one)
    keep = [r for r in range(n_total) if r in coded and all(columns[i][r] not in (None, "") for i in (ti, *used))]
    if not keep:  # no row with a time, an outcome and every covariate (Prism 11.1, E-audit6: every time blank)
        return None
    rows = set(keep)  # a term needs a value in the rows analysed only; a categorical variable keeps its levels
    data = [[v if r in rows else None for r, v in enumerate(c)] if i in used and TM.coding(i, columns, info) is None else c
            for i, c in enumerate(columns)]
    xcols, names = TM.design(data, titles, info, comps)
    t = np.array([float(columns[ti][r]) for r in keep])
    d = np.array([1 if _level(columns[di][r]) == _level(one) else 0 for r in keep])
    x_raw = np.array([[c[r] for c in xcols] for r in keep], float).reshape(len(keep), len(xcols))
    return t, d, x_raw, keep, names, n_total, comps


def _cox_model(params: dict, got) -> tuple[dict, dict]:
    """One fitted model's results, and its side of a comparison (multiple_regression.compare)."""
    conf, diag = params.get("confidence", {}), params.get("diagnostics", {})
    level, alpha = conf.get("confidenceLevel", 95.0), diag.get("alpha", 0.05)
    t, d, x_raw, _keep, names, _n_total, _comps = got
    # the partial likelihood compares subjects within risk sets, so a constant added to a covariate
    # cancels: fitted on covariates centred on their means (the same coefficients, no overflow; H07)
    x = x_raw - x_raw.mean(axis=0)
    p = x.shape[1]
    ties = params["model"].get("tiesMethod", "EFRON")
    if ties not in TIES:
        raise NotImplementedError(f"Cox regression with ties handled by {ties}")
    if not p:
        raise ValueError("Cox regression needs at least one covariate")
    if not d.sum():
        raise ValueError("Cox regression needs at least one event")
    singular = ("Cox regression cannot be fitted: a covariate is constant, duplicates another, "
                "or has no events at one of its levels")
    size = np.linalg.norm(x, axis=0)
    sv = np.linalg.svd(x / np.where(size > 0, size, 1.0), compute_uv=False)
    if len(x) < p or sv[-1] <= sv[0] * max(x.shape) * np.finfo(float).eps:
        raise ValueError(singular)
    try:
        b, ll, h = fit(t, d, x, ties=ties)
    except np.linalg.LinAlgError:
        raise ValueError(singular) from None
    # hazards e^25 apart (the coefficients of a year and of its square are large, and cancel)
    if not np.all(np.isfinite(b)) or (x @ b).std() > 25:
        raise ValueError("Cox regression has no finite estimate: a covariate (or one of its levels) separates the "
                         "subjects with events from the others, so its coefficient runs off to infinity")
    try:
        cov = np.linalg.inv(-h)
    except np.linalg.LinAlgError:
        raise ValueError(singular) from None
    se = np.sqrt(np.diag(cov))
    ll0 = partial_loglik(np.zeros(p), t, d, x, ties=ties)
    z = stats.norm.ppf(1 - (1 - level / 100) / 2)
    keys = [f"β{j + 1}" for j in range(p)]
    calc_ci = conf.get("calcCI", True)
    profile = conf.get("ciMethod", "PROFILE_LIKELIHOOD") == "PROFILE_LIKELIHOOD"
    cis = []
    if calc_ci and profile:
        crit = stats.chi2.ppf(level / 100, 1)
        for j in range(p):
            along = cov[:, j] / cov[j, j]  # how the others follow it: where the search for them starts

            def gfun(v, j=j, along=along):
                return fit(t, d, x, {j: v}, start=b + (v - b[j]) * along, ties=ties)[1] - (ll - crit / 2)

            ends = []
            for sgn in (-1, 1):
                a_, step = b[j], se[j]
                bb = a_ + sgn * step
                for _ in range(60):
                    if gfun(bb) < 0 or not math.isfinite(bb):
                        break
                    a_, step = bb, step * 2
                    bb = b[j] + sgn * step
                if not gfun(bb) < 0:
                    raise ValueError(f"the profile-likelihood interval of {names[j]} has no end on one side: "
                                     "choose the Wald intervals, or remove the term")
                ends.append(optimize.brentq(gfun, min(a_, bb), max(a_, bb), xtol=1e-13, rtol=1e-13))
            cis.append(tuple(ends))
    elif calc_ci:
        cis = [(b[j] - z * se[j], b[j] + z * se[j]) for j in range(p)]
    se_out = ["undefined"] * p if profile or not conf.get("calcSE", True) else [float(s) for s in se]
    # per-parameter test: Wald z with Wald intervals (or none), likelihood ratio (drop the term) with profile ones
    tests = []
    for j in range(p):
        if profile and calc_ci:
            stat = 2 * (ll - fit(t, d, x, {j: 0.0}, start=b - b[j] * cov[:, j] / cov[j, j], ties=ties)[1])
            tests.append({"status": "VALID", "statistic": float(stat), "pValue": _p(stats.chi2.sf(stat, 1), alpha)})
        else:
            zz = b[j] / se[j]
            tests.append({"status": "VALID", "statistic": float(abs(zz)), "pValue": _p(2 * stats.norm.sf(abs(zz)), alpha)})

    def entry(j, estimate, error, end):
        return {"variableName": names[j], "estimate": estimate, "se": error,
                **({"ci": {"lower": end(cis[j][0]), "upper": end(cis[j][1]), "level": level}} if cis else {}),
                **({"significanceTest": tests[j]} if diag.get("parSignificanceTest") else {})}

    pars = {k: entry(j, float(b[j]), se_out[j], float) for j, k in enumerate(keys)}
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    model = {"status": "COMPLETED", "fitStatus": "CONVERGED", "isFitStable": True, "parameters": pars}
    # the parameters' correlations: Prism reports them whatever parCorrelation says (corpus: cox_try, cx0)
    model["covariance"] = {a: {c: float(corr[ia, ic]) for ic, c in enumerate(keys)} for ia, a in enumerate(keys)}
    if diag.get("parMulticollinearity") and p == 1:
        model["multcollinearity"] = {"vif": {keys[0]: 1.0}, "r2": {keys[0]: 0.0}}
    elif diag.get("parMulticollinearity"):
        # R2 of each regressor on the others, without intercept (uncentred; verified), VIF = 1 / (1 - R2)
        r2 = {}
        for j, k in enumerate(keys):
            others = np.delete(x_raw, j, axis=1)
            coef, *_ = np.linalg.lstsq(others, x_raw[:, j], rcond=None)
            res = x_raw[:, j] - others @ coef
            r2[k] = float(1 - (res @ res) / (x_raw[:, j] @ x_raw[:, j]))
        model["multcollinearity"] = {"vif": {k: 1 / (1 - v) for k, v in r2.items()}, "r2": r2}
    out_model: dict = {"equation": "", "model": model, "tiesMethod": ties}
    if diag.get("hazardRatio", True):
        out_model["hazardRatios"] = {k: entry(j, odds(b[j]), "undefined" if "undefined" in (se_out[j], odds(b[j])) else
                                              float(odds(b[j]) * se[j]), odds) for j, k in enumerate(keys)}
    n = len(t)
    lr = 2 * (ll - ll0)
    aic = float(-2 * ll + 2 * p)
    nm, sm = {"parameterCount": float(n - 1)}, {"parameterCount": float(n - p)}
    if diag.get("aic", True):
        nm["aic"], sm["aic"] = float(-2 * ll0), aic
    if diag.get("logLikelihood"):  # Prism reports minus the log partial likelihood
        nm["logLikelihood"], sm["logLikelihood"] = float(-ll0), float(-ll)
    if diag.get("neg2logLikelihood"):
        nm["neg2logLikelihood"], sm["neg2logLikelihood"] = float(-2 * ll0), float(-2 * ll)
    if diag.get("pseudoR2"):  # Cox-Snell
        nm["pseudoR2"], sm["pseudoR2"] = 0.0, float(1 - math.exp(-lr / n))
    out_model["modelDiagnostics"] = {"nullModel": nm, "selectedModel": sm}
    ht = {}
    if diag.get("likelihoodRatioTest"):
        ht["likelihoodRatioTest"] = {"status": "VALID", "statistic": float(lr), "pValue": _p(stats.chi2.sf(lr, p), alpha)}
    if diag.get("waldTest"):
        w = float(b @ np.linalg.solve(cov, b))
        ht["waldTest"] = {"status": "VALID", "statistic": w, "pValue": _p(stats.chi2.sf(w, p), alpha)}
    if diag.get("scoreTest"):
        _, g0, h0 = partial_loglik(np.zeros(p), t, d, x, True, ties)
        sc = float(g0 @ np.linalg.solve(-h0, g0))
        ht["scoreTest"] = {"status": "VALID", "statistic": sc, "pValue": _p(stats.chi2.sf(sc, p), alpha)}
    if ht:
        out_model["hypothesisTests"] = ht
    if diag.get("harrellC"):
        c, sc = harrell_c(t, d, x @ b), z * harrell_se(t, d, x @ b)
        ci = {"lower": c - sc, "upper": c + sc} if math.isfinite(sc) else {"lower": "undefined", "upper": "undefined"}
        out_model["concordanceProbability"] = {"harrellC": {"value": c, "ci": {**ci, "level": 1.0}}}
    # the comparison by AIC (not AICc) repeats the log-likelihood of the model without covariates (E-reg)
    side = {"free": p, "score": float(-ll), "df": n - p, "aicc": aic,
            "test": {"logLikelihood": float(-ll), "parameterCount": p},
            "aic": {"logLikelihood": float(-ll0), "parameterCount": p, "aic": aic}}
    return out_model, side


def cox_from_params(params: dict, columns, titles) -> dict:
    from .multiple_regression import compare, compared_model, preferred

    m = params["model"]
    own, other = m["modelDef"], compared_model(params)
    if other == []:
        return {"status": {"error": "INVALID_EQUATION", "warning": []}}
    got = _subjects(m, columns, titles, own, other or ())
    if got is None:
        return {"status": {"error": "INVALID_DATA", "warning": []}}
    model, side = _cox_model(params, got)
    models, comparison = {"Model 1": model}, {}
    if other:
        second = _subjects(m, columns, titles, other, own)
        models["Model 2"], side2 = _cox_model(params, second)
        comparison = {"modelComparison": compare(params["modelComparison"], side, side2, "lrTest")}
        if preferred(comparison) == "Model 2":  # what follows describes the model preferred
            got = second
    t, d, x_raw, keep, _names, n_total, comps = got
    n, p, events = len(t), x_raw.shape[1], int(d.sum())
    # events sharing their time with another event (verified)
    ties = int(sum(int(((t == tt) & (d == 1)).sum()) for tt in np.unique(t[d == 1]) if ((t == tt) & (d == 1)).sum() > 1))
    summary = {"rowsTotal": n_total, "rowsSkipped": n_total - n, "rowsAnalyzed": n, "tiesCount": ties,
               "censoredCount": n - events, "eventsCount": events, "parTotal": p,
               "censoredEventsRatio": (n - events) / events if events else math.inf,
               "censoredObservationsRatio": (n - events) / n, "eventsParRatio": events / p}
    out = {"status": {"error": "VALID", "warning": []}, **comparison, "models": models, "dataSummary": summary}
    got_tables = _survival_tables(params, columns, titles, got, _estimates(out))
    if not any(r[0] == "Input data table" for r in got_tables.get("Predictions", {}).get("rows", [])) and \
            not any(c not in keep for c in _unknown(m, columns, comps)):
        out["status"]["warning"] = ["INTERPOLATION_UNDEFINED_VARIABLE"]
    out["_tables"] = got_tables
    return out


def _unknown(m: dict, columns, comps) -> list[int]:
    """The rows Prism interpolates: every covariate, but no outcome (a blank, or neither of the two coded
    values: E-audit4). A row that lacks only the time is not one (E-reg)."""
    di, used = m["dependentVariable"]["col"]["idx"], TM.used(comps)
    coded = _coded_rows(columns[di], m.get("outcome0", {}).get("value", ""), m.get("outcome1", {}).get("value", "1"))
    n = max((len(columns[i]) for i in used), default=0)
    return [r for r in range(n) if r not in coded and all(r < len(columns[i]) and columns[i][r] not in (None, "") for i in used)]


def _exp(v: float) -> float:
    return math.exp(v) if v < 709 else math.inf


def _baseline(t, d, risk) -> tuple[list[float], list[float], np.ndarray, np.ndarray]:
    """The baseline functions of Kalbfleisch and Prentice: (times, alphas, cumulative hazard, survival).
    When the last subjects all die, alpha is 0 and Prism leaves hazard and survival where they were."""
    times, alphas, hazards = [0.0], [1.0], [0.0]
    for u in np.unique(t[d == 1]):
        dead, pool = risk[(t == u) & (d == 1)], float(risk[t >= u].sum())
        if math.isclose(float(dead.sum()), pool, rel_tol=1e-12):  # the last subjects all die
            step = math.inf
        elif len(dead) == 1:
            step = -math.log1p(-dead[0] / pool) / dead[0]
        else:  # sum of dead / (1 - alpha^dead) = pool, solved for step = -ln(alpha)
            def excess(lg, dead=dead, pool=pool):
                return float((dead / -np.expm1(-dead * math.exp(lg))).sum()) - pool

            lo = hi = math.log(len(dead) / pool)
            while excess(lo) < 0:
                lo -= 1.0
            while excess(hi) > 0:
                hi += 1.0
            step = math.exp(optimize.brentq(excess, lo, hi, xtol=1e-15, rtol=1e-15)) if hi > lo else math.exp(lo)
        times.append(float(u))
        alphas.append(math.exp(-step))
        hazards.append(hazards[-1] + (step if math.isfinite(step) else 0.0))
    return times, alphas, np.array(hazards), np.exp(-np.array(hazards))


def _survival_tables(params: dict, columns, titles, got, b) -> dict:
    """Prism's sheets "Individual values", "Predictions" and "Estimated Survival" (E-reg)."""
    from .multiple_regression import _table, entered, point_design, predict_rows

    m, info = params["model"], params["model"].get("variableInfo", [])
    t, d, x, keep, _names, n_total, comps = got
    ti = m["timeVariable"]["col"]["idx"]
    lp = x @ b
    middle = float(lp.mean())  # hazards from it, not from covariates of 0: those may be past any number
    times, _alphas, hazard, _surv = _baseline(t, d, np.exp(lp - middle))

    def at(when) -> float:
        return float(hazard[np.searchsorted(times, float(when), side="right") - 1]) if float(when) >= 0 else 0.0

    def curve(v: float, name) -> list[list]:
        """Cumulative hazard and survival at each event time, of a linear predictor."""
        return [[u, float(h) * _exp(v - middle), math.exp(-float(h) * _exp(v - middle)), name] for u, h in
                zip(times, hazard, strict=True)]

    time = titles[ti]
    individual: list[list] = [[None] * 5 for _ in range(n_total)]
    for r, when, v in zip(keep, t, lp, strict=True):
        hz = at(when) * _exp(v - middle)
        individual[r] = [float(when), float(v), _exp(v), hz, math.exp(-hz)]
    out = {"Individual values": _table([time, "Linear predictor", "Hazard ratio", "Cumulative hazard", "Cumulative survival"],
                                       individual)}
    unknown = set(_unknown(m, columns, comps))
    body = []
    points = predict_rows(params, columns, titles, comps, unknown.__contains__, ti)
    for where, name, values, row in points:
        v, when = float(row @ b), values.get(ti)
        body.append([where, name, None if when in (None, "") else math.exp(-at(when) * _exp(v - middle)), _exp(v), v, when,
                     *(q for i, q in values.items() if i != ti)])
    if body:
        out["Predictions"] = _table(["Point defined in", "Row/Name", "Cumulative survival (Interpolated)",
                                     "Hazard ratio (Interpolated)", "Linear predictor (Interpolated)", time,
                                     *(titles[i] for i in sorted(TM.used(comps)) if i != ti)], body)
    # the survival curve of each point entered: S0(t) ^ exp(linear predictor)
    graph = params.get("graph") or {}
    named = [(name or f"Point {i + 1}", float(row @ b)) for i, (where, name, _v, row) in enumerate(points) if where == "Dialog"]
    curves = [row for name, v in named for row in curve(v, name)]
    if curves:
        out["Survival at entered points"] = _table([time, "Cumulative hazard", "Cumulative survival", "Point"], curves)

    def groups(defs):
        """(title, linear predictor) of the sets of values a graph asks for."""
        return [(str(g.get("title") or ""), float(point_design(entered(g.get("values"), comps, columns, info), comps, columns,
                                                               titles, info) @ b)) for g in defs or []]

    rows = []
    for wanted in graph.get("survivalCurves") or []:
        each = groups(wanted.get("groups")) or [("", 0.0)]
        if wanted.get("baseline"):
            each.append(("Baseline", 0.0))
        rows += [row for name, v in each for row in curve(v, name or None)]
    if rows:
        out["Estimated Survival"] = _table([time, "Cumulative hazard", "Cumulative survival", ""], rows)
    return out


def residuals(params: dict, columns, titles, results: dict) -> dict[str, list[tuple[str, list]]]:
    """What Prism's graphs of a Cox regression plot (E-mv-results, every stored value to 1e-12): the baseline
    survival (Kalbfleisch-Prentice), martingale and deviance residuals from it, and Schoenfeld residuals,
    also scaled by the number of events and the estimates' covariance; of the model preferred."""
    from .multiple_regression import compared_model, preferred

    m = params["model"]
    own, other = m.get("modelDef"), compared_model(params) or ()
    if preferred(results) == "Model 2":
        own, other = other, own
    got = _subjects(m, columns, titles, own, other)
    if got is None:
        raise ValueError("no rows to analyse")
    t, d, x, keep, names, n_total, comps = got
    b = _estimates(results)
    if len(b) != x.shape[1]:
        raise ValueError("the current data give no fit")
    lp = x @ b
    middle = float(lp.mean())
    risk = np.exp(lp - middle)
    times, alphas, hazard, surv = _baseline(t, d, risk)
    mart = d - hazard[np.searchsorted(times, t, side="right") - 1] * risk
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = np.sign(mart) * np.sqrt(np.maximum(0.0, -2 * (mart + np.where(d == 1, np.log(np.where(d == 1, d - mart, 1.0)), 0.0))))

    def spread(vals):
        out: list = [None] * n_total
        for r, v in zip(keep, vals, strict=True):
            out[r] = float(v) if math.isfinite(v) else None
        return out

    numeric = [(titles[i], spread([float(columns[i][r]) for r in keep])) for i in TM.used(comps)
               if TM.coding(i, columns, m.get("variableInfo", [])) is None]
    events = sorted((j for j in range(len(t)) if d[j]), key=lambda j: (t[j], j))
    schoen = np.zeros((len(events), len(b)))
    for i, j in enumerate(events):  # the plain risk-set mean, also where the fit averages ties (Efron)
        w = risk * (t >= t[j])
        schoen[i] = x[j] - (w @ x) / w.sum()
    h = fit(t, d, x - x.mean(axis=0), ties=m.get("tiesMethod", "EFRON"))[2]
    scaled = len(events) * schoen @ np.linalg.inv(-h)

    def by_time(res):
        return [("Time", [float(t[j]) for j in events]), ("Row number", [float(keep[j] + 1) for j in events]),
                *((f"β{k + 1}: {name}", [float(v) for v in res[:, k]]) for k, name in enumerate(names))]

    back = _exp(-middle)  # the baseline is that of covariates of 0
    alphas, hazard, surv = [a ** back for a in alphas], hazard * back, surv ** back
    by_risk = [("Linear predictor", spread(lp)), ("Hazard ratio", spread([_exp(v) for v in lp]))]
    return {
        "baseline": [("Time", times), ("Alpha", alphas), ("Baseline cumulative hazard", [float(v) for v in hazard]),
                     ("Baseline cumulative survival", [float(v) for v in surv])],
        "hazard": [*by_risk, ("Deviance residuals", spread(dev))],
        "covariate": [("Deviance residuals", spread(dev)), *numeric],
        "martingale": [*by_risk, ("Martingale residuals", spread(mart))],
        "martingale covariate": [("Martingale residuals", spread(mart)), *numeric],
        "schoenfeld": by_time(scaled), "schoenfeld plain": by_time(schoen)}


def _estimates(results: dict) -> np.ndarray:
    """The coefficients of the model preferred, inside an analysis's results."""
    from .multiple_regression import preferred

    models = results.get("models") or {}
    pars = _parameters(models.get(preferred(results)) or results)
    return np.array([v.get("estimate") for v in pars.values()], float)


def _parameters(o) -> dict:
    """The fitted parameters inside an analysis's results."""
    if isinstance(o, dict):
        if isinstance(o.get("parameters"), dict):
            return o["parameters"]
        for v in o.values():
            found = _parameters(v)
            if found:
                return found
    return {}
