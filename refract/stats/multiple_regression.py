"""Multiple linear regression (Prism: MULTIPLE_LINEAR_REGRESSION) and multiple
logistic regression (MULTIPLE_LOGISTIC_REGRESSION) on a multiple-variables
table, with Prism's result keys (verified against a Prism-made sample and
tools/multreg_parity.py).
"""

from __future__ import annotations

import math

import numpy as np

from . import normality as NT
from . import terms as TM
from ._scipy import linalg, optimize, special, stats
from .cox import _level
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
    cols = TM.used(comps)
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


def _matrix(params, columns, titles, model_def=None, also=()):
    """The design of a model (`model.modelDef`, or another one given): (matrix, column names, rows used,
    outcome variable, whether it has an intercept, [(term, its columns)]). `also`: the terms of the model
    it is compared with, whose variables must have a value in every row used too (Prism fits both models
    to the same rows, E-reg)."""
    m = params["model"]
    model_def = m["modelDef"] if model_def is None else model_def
    comps, others = TM.predictors(model_def), TM.predictors(also)
    intercept = TM.has_intercept(model_def)
    info = m.get("variableInfo", [])
    yi = m["dependentVariable"]["col"]["idx"]
    used = TM.used([*comps, *others])
    if not all(isinstance(i, int) and 0 <= i < len(columns) for i in [yi, *used]):  # (-1 must not wrap to the last column)
        raise ValueError("a variable of this regression is not in the table: change the parameters to choose again")
    titles = _term_labels(titles, [*comps, *others], ("Intercept",) if intercept else ())
    keep = [r for r in range(len(columns[yi])) if all(columns[i][r] not in (None, "") for i in [yi, *used])]
    data = _only(columns, keep, TM.used(comps), info)
    # one component per model term, mapped to its design columns by the term itself (a categorical spans
    # one column per non-reference level), never by matching names
    xcols, names, comp_cols = [], [], []
    for c in comps:
        at = len(xcols) + (1 if intercept else 0)
        for name, col in TM.term_columns(c, data, titles, info):
            names.append(name)
            xcols.append(col)
        comp_cols.append((TM.label(c, titles), list(range(at, len(xcols) + (1 if intercept else 0)))))
    x = np.array([[c[r] for c in xcols] for r in keep], float).reshape(len(keep), len(xcols))
    if intercept:
        x = np.hstack([np.ones((len(keep), 1)), x])
        names = ["Intercept", *names]
    return x, names, keep, yi, intercept, comp_cols


def _only(columns, keep, used, info):
    """The table with the values of the rows not analysed blanked in continuous variables: a transform
    without a value there (the logarithm of 0) is no reason to refuse the fit. Categorical variables
    keep every row, which decides their order of levels."""
    kept, cat = set(keep), {i for i in used if TM.coding(i, columns, info) is not None}
    return [[v if r in kept else None for r, v in enumerate(c)] if i in used and i not in cat else c
            for i, c in enumerate(columns)]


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


def _least_squares(x, y, intercept: bool, weights=None):
    """(Weighted) least squares of y on design x, solved stably on the standardized design (_standardize) by QR;
    the coefficients and their unscaled covariance ((X'X)^-1) are transformed back. Returns (the
    centred-scaled design z, coefficients, residuals, unscaled covariance, whether the fit is stable).
    Raises ValueError for collinear predictors. With weights, z and the residuals are multiplied by
    their square roots."""
    n, p = x.shape
    z, t = _standardize(x, intercept)
    if weights is not None:
        root = np.sqrt(weights)
        z, y = z * root[:, None], y * root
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


WEIGHTS = {"Y": 1.0, "Y2": 2.0}  # model.weighting.type: 1/Y, 1/Y^2; "YK": 1/Y^k
WEIGHT_STEP = 1.5e-6  # Prism stops reweighting when no coefficient moves by more than this (E-reg)


def _weight_power(m: dict) -> float | None:
    w = m.get("weighting") or {}
    kind = w.get("type", "NO_WEIGHTING")
    if kind == "NO_WEIGHTING":
        return None
    if kind == "YK":
        return float(w.get("k", 2.0))
    if kind not in WEIGHTS:
        raise NotImplementedError(f"multiple regression with weighting ({kind})")
    return WEIGHTS[kind]


def _prediction_weights(x, b, power: float):
    pred = np.abs(x @ b)
    if not np.all(pred > 0):
        raise ValueError("weighting by Y needs predicted values other than 0: fit without weighting")
    return pred ** -power


def _weighted(x, y, intercept: bool, power: float):
    """Coefficients with weights 1/|predicted Y|^k: from the ordinary fit on, each fit is weighted by what
    the one before predicts, until the coefficients settle (as Prism does, E-reg)."""
    b = _least_squares(x, y, intercept)[1]
    for _ in range(200):
        last, b = b, _least_squares(x, y, intercept, _prediction_weights(x, b, power))[1]
        if np.abs(b - last).max() < WEIGHT_STEP:
            break
    return b


def _keys(p: int, intercept: bool) -> list[str]:
    return [f"β{j}" if intercept else f"β{j + 1}" for j in range(p)]


def _correlations(cov, keys) -> dict:
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    return {a: {c: float(corr[ia, ic]) for ic, c in enumerate(keys)} for ia, a in enumerate(keys)}


class _Fit:
    """One fitted model: its results (`out`), and what comparisons and predictions need."""

    def __init__(self, out, b, cov, df, score, aicc, comps, link=None, residuals=None, predicted=None):
        self.out, self.b, self.cov, self.df = out, b, cov, df
        self.score, self.aicc = score, aicc  # score: SS, or minus the log-likelihood
        self.comps, self.link, self.residuals, self.predicted = comps, link, residuals, predicted


def _linear_model(params, columns, titles, model_def, also) -> tuple[_Fit, list[int]]:
    conf, diag = params.get("confidence", {}), params.get("diagnostics", {})
    level, alpha = conf.get("confidenceLevel", 95.0), diag.get("alpha", 0.05)
    x, names, keep, yi, intercept, comp_cols = _matrix(params, columns, titles, model_def, also)
    y = np.array([float(columns[yi][r]) for r in keep])
    n, p = x.shape
    power = _weight_power(params["model"])
    # Keep the same response origin for QR, total SS and every reduced model.
    # Subtract an observed value first so a large offset cannot round away the mean.
    origin = y[0] if intercept and n and power is None else 0.0
    y = y - origin
    if p <= int(intercept):
        raise ValueError("regression needs at least one predictor")
    root = np.ones(n)
    if power is None:
        z, b, res, unscaled_cov, stable = _least_squares(x, y, intercept)
    else:
        b = _weighted(x, y, intercept, power)
        w = _prediction_weights(x, b, power)  # the statistics: with the weights of the final predictions
        root = np.sqrt(w)
        z, _b, _res, unscaled_cov, stable = _least_squares(x, y, intercept, w)
        res = (y - x @ b) * root
    if intercept:
        b[0] += origin
    ss = float(res @ res)
    df = n - p
    if df <= 0:
        raise ValueError("regression needs more complete observations than parameters for residual degrees of freedom")
    if not np.any(y):
        raise ValueError("the response has no variation. Regression significance and R squared are undefined.")
    yw = y * root
    if ss <= (np.finfo(float).eps * max(n, p)) ** 2 * float(yw @ yw):
        raise ValueError("the fit is exact within numerical precision. Residual variance and significance tests "
                         "cannot be estimated reliably.")
    ms = ss / df
    cov = unscaled_cov * ms
    se = np.sqrt(np.diag(cov))
    tc = stats.t.ppf(1 - (1 - level / 100) / 2, df)
    keys = _keys(p, intercept)
    wald = conf.get("ciMethod", "PROFILE_LIKELIHOOD") != "PROFILE_LIKELIHOOD" and conf.get("calcSE", True)
    pars = {}
    for j, k in enumerate(keys):
        t = b[j] / se[j]
        pars[k] = {"variableName": names[j], "estimate": float(b[j]), "se": float(se[j]) if wald else "undefined"}
        if conf.get("calcCI", True):
            pars[k]["ci"] = {"lower": float(b[j] - tc * se[j]), "upper": float(b[j] + tc * se[j]), "level": level}
        if diag.get("parSignificanceTest", True):
            pars[k]["significanceTest"] = {"status": "VALID", "statistic": float(abs(t)),
                                           "pValue": _p(2 * stats.t.sf(abs(t), df), alpha)}
    model = {"status": "COMPLETED", "fitStatus": "CONVERGED", "isFitStable": stable, "parameters": pars}
    if diag.get("parMulticollinearity"):
        # centring and scaling leave each R² unchanged
        model["multcollinearity"] = _vif(z if power is None else _standardize(x, intercept)[0], intercept)
    model["covariance"] = _correlations(cov, keys)  # Prism keeps it whatever parCorrelation says (E-reg)
    centre = (yw @ root) / (root @ root) if intercept else 0.0  # the (weighted) mean
    dev = (y - centre) * root
    sst = float(dev @ dev)
    ssr = max(0.0, sst - ss)
    df_reg = p - (1 if intercept else 0)
    f = (ssr / df_reg) / ms
    comps = {}
    # no F test per term when a term multiplies two categorical variables, as in Prism (E-reg)
    terms = TM.predictors(model_def)
    for name, cols_ in [] if TM.crossed_categories(terms, params["model"].get("variableInfo")) else comp_cols:
        if power is None:
            xr = np.delete(z, cols_, axis=1)  # spans the same space as the reduced design
            br, *_ = np.linalg.lstsq(xr, yw, rcond=None)
            rr = yw - xr @ br
            ssc = max(0.0, float(rr @ rr) - ss)
        else:  # from the coefficients (Wald), which reweighting has not brought to the exact optimum (E-reg)
            ssc = float(b[cols_] @ np.linalg.solve(unscaled_cov[np.ix_(cols_, cols_)], b[cols_]))
        dfc = len(cols_)
        if not dfc:  # a categorical variable with one level: no column of its own
            continue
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
    tail = "" if power is None else "Weighted"
    gof = {"df": float(df), "multipleR": math.sqrt(max(r2, 0.0)), f"r2{tail}": r2,
           f"adjR2{tail}": 1 - (1 - r2) * (n - (1 if intercept else 0)) / df, f"ss{tail}": ss, "syx": math.sqrt(ms),
           "rmse": math.sqrt(ss / (n - 1)), "aicc": _aicc(n * math.log(ss / n) if ss > 0 else None, n, p + 1)}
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
    return _Fit(out, b, cov, df, ss, gof["aicc"], terms, residuals=res, predicted=x @ b), keep


# --------------------------------------------------------------- Poisson
class NotCounts(ValueError):
    """Poisson regression of values that are not counts (Prism: INVALID_DATA_POISSON)."""


def _newton_step(x, w, g) -> np.ndarray:
    """(X'WX)^-1 g by the QR decomposition of W^1/2 X with unit columns: right for predictors that are nearly
    a combination of each other (a height in cm and in inches; a year and its square), where X'WX itself
    is singular to rounding. LinAlgError: they are one."""
    root = np.sqrt(w)[:, None] * x
    d = np.linalg.norm(root, axis=0)
    if not np.all(np.isfinite(d)) or not np.all(d > 0):
        raise np.linalg.LinAlgError("Singular matrix")
    r = np.linalg.qr(root / d, mode="r")
    own = np.abs(np.diag(r))
    if len(root) < len(d) or own.min() <= own.max() * max(root.shape) * np.finfo(float).eps:
        raise np.linalg.LinAlgError("Singular matrix")
    scaled = (g.T / d).T
    return (linalg.solve_triangular(r, linalg.solve_triangular(r, scaled, trans="T")).T / d).T


def _poisson_loglik(eta, y) -> float:
    with np.errstate(over="ignore"):
        return float(np.sum(y * eta - np.exp(eta)) - special.gammaln(y + 1).sum())


def _fit_poisson(x, y, fixed=None, start=None):
    """Maximum likelihood of log(mean) = x b (Newton-Raphson with step halving); fixed = {index: value}
    holds a coefficient. -> (coefficients, log-likelihood, expected counts)"""
    p = x.shape[1]
    if start is None:  # the least-squares fit of the logarithms: near the optimum whatever Y's size
        start = np.linalg.lstsq(x, np.log(np.maximum(y, 0.5)), rcond=None)[0]
    b = np.array(start, float)
    for i, v in (fixed or {}).items():
        b[i] = v
    free = [i for i in range(p) if not fixed or i not in fixed]
    cur = _poisson_loglik(x @ b, y)
    for _ in range(200 if free else 0):
        mu = np.exp(x @ b)
        step = _newton_step(x[:, free], mu, (x.T @ (y - mu))[free])
        if not np.all(np.isfinite(step)) or not np.isfinite(cur):
            raise np.linalg.LinAlgError("no finite step")
        while True:
            nb = b.copy()
            nb[free] += step
            new = _poisson_loglik(x @ nb, y)
            if new >= cur - 1e-12 * (1 + abs(cur)) or np.abs(step).max() < 1e-15:
                break
            step = step / 2
        b, cur = nb, new
        if np.abs(step).max() < 1e-13 * (1 + np.abs(b).max()):
            break
    return b, cur, np.exp(x @ b)


def _profile_designs(x, tr, intercept: bool):
    """For profiles: the scale of each standardized slope (b_j = g_j / scale_j), and the design scaled but
    not centred with its scales, where the intercept (at every predictor 0) is one coordinate too."""
    raw = np.sqrt((x * x).mean(axis=0))
    raw[~(raw > 0)] = 1.0
    if intercept:
        raw[0] = 1.0
    return 1 / np.diag(tr), x / raw, raw


def _along(g, cov, j: int, v: float) -> np.ndarray:
    """Where the search with coefficient j held at v starts: the others moved as they follow it near the
    optimum (with nearly equal predictors a start without that is hopelessly far off)."""
    return g + (v - g[j]) * cov[:, j] / cov[j, j]


def _profile_ends(change, est: float, se: float, level: float) -> tuple[float, float]:
    """The profile-likelihood interval: where the best log-likelihood with the coefficient held at a value
    is chi-square(level; 1) / 2 below the fit's; change(v): held minus fitted log-likelihood."""
    drop = stats.chi2.ppf(level / 100, 1) / 2
    ends = []
    for sgn in (-1, 1):
        a, step = est, se
        b = a + sgn * step
        for _ in range(60):
            if change(b) + drop < 0:
                break
            a, step = b, step * 2
            b = est + sgn * step
        ends.append(optimize.brentq(lambda v: change(v) + drop, min(a, b), max(a, b), xtol=1e-14, rtol=1e-14))
    return ends[0], ends[1]


def _poisson_model(params, columns, titles, model_def, also) -> tuple[_Fit, list[int]]:
    """Poisson regression (model.regressionType POISSON): log(mean Y) = the model (E-reg)."""
    conf, diag = params.get("confidence", {}), params.get("diagnostics", {})
    level, alpha = conf.get("confidenceLevel", 95.0), diag.get("alpha", 0.05)
    x, names, keep, yi, intercept, _ = _matrix(params, columns, titles, model_def, also)
    y = np.array([float(columns[yi][r]) for r in keep])
    n, p = x.shape
    if np.any(y < 0) or np.any(y != np.round(y)):
        raise NotCounts("Poisson regression needs counts: whole numbers of 0 or more")
    if p <= int(intercept):
        raise ValueError("regression needs at least one predictor")
    if n <= p:
        raise ValueError("regression needs more complete observations than parameters for residual degrees of freedom")
    infinite = ("Poisson regression has no finite estimate: the counts are 0 throughout a level (or a range) "
                "of a predictor, so its coefficient runs off to infinity")
    if not np.any(y):
        raise ValueError("Poisson regression has no finite estimate: every count is 0")
    z, tr = _standardize(x, intercept)
    sv = np.linalg.svd(z, compute_uv=False)
    if sv[-1] <= sv[0] * max(n, p) * np.finfo(float).eps:
        raise ValueError("Poisson regression cannot be fitted: a predictor is constant or a combination of the others")
    try:
        g, ll, mean = _fit_poisson(z, y)
        inner = _newton_step(z, mean, np.eye(p))
        cov = tr @ inner @ tr.T
    except np.linalg.LinAlgError:
        raise ValueError(infinite) from None
    if not np.all(np.isfinite(g)) or np.ptp(z @ g) > 25:  # expected counts e^25 apart
        raise ValueError(infinite)
    b = tr @ g
    se = np.sqrt(np.diag(cov))
    # without intervals nothing is profiled, and the tests are Wald's too (E-reg)
    profile = conf.get("ciMethod", "PROFILE_LIKELIHOOD") == "PROFILE_LIKELIHOOD"
    lr_test = profile and conf.get("calcCI", True)
    zc = stats.norm.ppf(1 - (1 - level / 100) / 2)
    scale, xs, raw = _profile_designs(x, tr, intercept)

    def held(j, v):  # the best log-likelihood with coefficient j at v
        if intercept and j == 0:
            return _fit_poisson(xs, y, {0: v}, start=(b + (v - b[0]) * cov[:, 0] / cov[0, 0]) * raw)[1]
        return _fit_poisson(z, y, {j: v * scale[j]}, start=_along(g, inner, j, v * scale[j]))[1]

    keys, pars = _keys(p, intercept), {}
    for j, k in enumerate(keys):
        pars[k] = {"variableName": names[j], "estimate": float(b[j]),
                   "se": float(se[j]) if not profile and conf.get("calcSE", True) else "undefined"}
        if conf.get("calcCI", True):
            lo, hi = _profile_ends(lambda v, j=j: held(j, v) - ll, b[j], se[j], level) if profile else \
                (b[j] - zc * se[j], b[j] + zc * se[j])
            pars[k]["ci"] = {"lower": float(lo), "upper": float(hi), "level": level}
        if diag.get("parSignificanceTest", True):
            stat = max(0.0, 2 * (ll - held(j, 0.0))) if lr_test else abs(b[j] / se[j])
            pars[k]["significanceTest"] = {"status": "VALID", "statistic": float(stat), "pValue": _p(
                stats.chi2.sf(stat, 1) if lr_test else 2 * stats.norm.sf(stat), alpha)}
    model = {"status": "COMPLETED", "fitStatus": "CONVERGED", "isFitStable": True, "parameters": pars}
    if diag.get("parMulticollinearity"):
        model["multcollinearity"] = _vif(z, intercept)
    model["covariance"] = _correlations(cov, keys)  # Prism keeps it whatever parCorrelation says (E-reg)
    mu = np.exp(x @ b)
    dev = 2 * (special.xlogy(y, y / mu) - (y - mu))  # each point's share of the deviance
    null = 2 * float((special.xlogy(y, y / y.mean()) - (y - y.mean())).sum())
    gof = {"df": float(n - p), "pseudoR2": 1 - float(dev.sum()) / null if null > 0 else "undefined", "lfv": -ll,
           "deviance": float(dev.sum()), "dispersion": float(((y - mu) ** 2 / mu).sum() / (n - p)),
           "aicc": _aicc(-2 * ll, n, p)}
    out = {"equation": "", "model": model, "goodnessOfFit": gof}
    return _Fit(out, b, cov, n - p, -ll, gof["aicc"], TM.predictors(model_def), math.exp,
                np.sign(y - mu) * np.sqrt(np.maximum(dev, 0.0)), mu), keep


# --------------------------------------------------------------- comparing two models
def compared_model(params: dict) -> list | None:
    """The terms of the model the analysis's own is compared with (None: no comparison)."""
    mc = params.get("modelComparison") or {}
    return (mc.get("modelToCompare") or []) if mc.get("method", "NO") in ("STAT_TEST", "AIC_TEST") else None


def compare(mc: dict, first: dict, second: dict, test: str) -> dict:
    """Prism's modelComparison of "Model 1" (the analysis's own) and "Model 2" (E-reg). first, second:
    {"free": parameters fitted, "score": SS or minus the log-likelihood, "df", "aicc", "test" and "aic":
    more fields of the entry}. test: "fTest" (least squares) or "lrTest" (likelihood ratio). The simple
    model is the one with fewer parameters, Model 1 when both have as many."""
    alpha = float(mc.get("alpha", 0.05))
    named = [("Model 1", first), ("Model 2", second)]
    (sn, simple), (cn, full) = named if first["free"] <= second["free"] else named[::-1]

    def entry(name, more):
        return {"status": "REGULAR", "name": name, "key": name, **more}

    def result(key, status, best, a, c, summary):
        return {"Model 1 : Model 2": {key: {"status": status, "isRun": True, "preferredModelName": best,
                                            "preferredModelKey": best, "simpleModel": entry(sn, a),
                                            "complexModel": entry(cn, c), "summary": summary}}}

    if "undefined" in (simple["score"], full["score"]):  # one of them has no finite fit: the other is preferred
        key = "aicTest" if mc["method"] == "AIC_TEST" else test
        best = cn if simple["score"] == "undefined" else sn
        out = result(key, "COMPLETED_VS_NOT_CONVERGED", best, *(({}, {}) if key == "aicTest" else (simple["test"], full["test"])), {})
        got = out["Model 1 : Model 2"][key]
        got["isRun"] = False
        got["simpleModel"]["status"] = got["complexModel"]["status"] = "UNKNOWN"
        del got["summary"]
        return out
    if mc["method"] == "AIC_TEST":
        if isinstance(simple["aicc"], str) or isinstance(full["aicc"], str):
            raise ValueError("too few rows to compare the models by AICc: one of them has nearly as many parameters")
        delta = simple["aicc"] - full["aicc"]
        pc = float(special.expit(delta / 2))
        ps = 1 - pc
        ratio = max(pc, ps) / min(pc, ps) if 0 < pc < 1 else math.exp(min(abs(delta) / 2, 700.0))
        return result("aicTest", "CALCULATED", cn if delta > 0 else sn,
                      {**simple.get("aic", {}), "probability": ps},
                      {**full.get("aic", {}), "probability": pc},
                      {"aicDifference": delta, "probabilitiesRatio": ratio})
    more = full["free"] - simple["free"]
    gain = simple["score"] - full["score"]
    status, stat = "CALCULATED", "undefined"
    p = {"value": "undefined", "level": alpha, "isSignificant": False, "state": "P_VALUE_EQUAL"}
    if more == 0:
        status, best = "MODELS_EQUAL_DF", cn if gain > 0 else sn
    elif gain < 0:
        status, best = "SIMPLE_MODEL_FITS_BETTER", sn
    else:
        stat = (gain / more) / (full["score"] / full["df"]) if test == "fTest" else 2 * gain
        p = _p(stats.f.sf(stat, more, full["df"]) if test == "fTest" else stats.chi2.sf(stat, more), alpha)
        best = cn if p["isSignificant"] else sn
    summary = {"f": stat, "dfNumerator": float(more), "dfDenominator": float(full["df"]), "pValue": p} \
        if test == "fTest" else {"likelihoodRatio": stat, "pValue": p}
    return result(test, status, best, simple["test"], full["test"], summary)


def preferred(results: dict) -> str:
    """The model a comparison prefers ("Model 1" without one)."""
    test = next(iter((results.get("modelComparison") or {}).get("Model 1 : Model 2", {}).values()), {})
    return test.get("preferredModelKey", "Model 1")


# --------------------------------------------------------------- predictions
def entered_value(d: dict, i: int, columns, info):
    """One variable's value at an entered point ({valueType, value}): MANUAL, the value typed; AUTO_MEAN,
    AUTO_MIN, AUTO_MAX, of the variable's values; AUTO, 0; of a categorical variable AUTO_FIRST_LEVEL and
    AUTO_LAST_LEVEL, that level."""
    kind, text = d.get("valueType", "AUTO"), d.get("value", "")
    vals = [v for v in columns[i] if v not in (None, "")]
    if TM.coding(i, columns, info) is not None:
        levels = list(dict.fromkeys(vals))
        if not levels or kind != "MANUAL":
            return levels[-1 if kind == "AUTO_LAST_LEVEL" else 0] if levels else None
        found = next((lv for lv in levels if _level(lv) == _level(text)), None)
        if found is None:
            raise ValueError(f"entered value {text!r} is not a level of its variable ({', '.join(map(_level, levels[:8]))})")
        return found
    if kind in ("AUTO_MEAN", "AUTO_MIN", "AUTO_MAX"):
        return float({"AUTO_MEAN": np.mean, "AUTO_MIN": np.min, "AUTO_MAX": np.max}[kind](np.array(vals, float)))
    if kind != "MANUAL":
        return 0.0
    try:
        return float(str(text).replace(",", "."))
    except ValueError:
        raise ValueError(f"entered value {text!r} is not a number") from None


def entered(defs, comps, columns, info) -> dict:
    """{variable: value} of the model's variables at a point (a list of {variable, valueType, value})."""
    given = {((d.get("variable") or {}).get("col") or {}).get("idx"): d for d in defs or []}
    return {i: entered_value(given.get(i) or {}, i, columns, info) for i in sorted(TM.used(comps))}


def point_design(values: dict, comps, columns, titles, info) -> np.ndarray:
    """The design row (without the intercept) of one point: the terms at a row added below the table."""
    data = []
    for i, c in enumerate(columns):
        rest = c if i in values and TM.coding(i, columns, info) is not None else [None] * len(c)
        data.append([*rest, values.get(i)])
    return np.array([col[-1] for c in comps for _, col in TM.term_columns(c, data, titles, info)], float)


def predict_rows(params: dict, columns, titles, comps, unknown, time: int | None = None) -> list[tuple]:
    """What to predict: (where defined, name, {variable: value}, design row) of the points entered in the
    dialog, then of the table's rows with every predictor for which unknown(row). time: a variable whose
    value goes with each point too (Cox regression), first."""
    ip, info = params.get("interpolation") or {}, params["model"].get("variableInfo", [])
    used = sorted(TM.used(comps))  # in the order of the table
    points = []
    if ip.get("fromList"):
        extra = [] if time is None else [{"componentType": "ADDITIVE", "variables": [{"col": {"idx": time}}]}]
        points = [("Dialog", str(q.get("title") or ""), entered(q.get("pointDef"), [*comps, *extra], columns, info))
                  for q in ip.get("pointsList") or []]
    if ip.get("fromData"):
        points += [("Input data table", f"Row {r + 1}", {i: columns[i][r] if r < len(columns[i]) else None for i in
                                                         sorted({*used, *([] if time is None else [time])})})
                   for r in range(max(len(c) for c in columns))
                   if all(r < len(columns[i]) and columns[i][r] not in (None, "") for i in used) and unknown(r)]
    out = []
    for where, name, values in points:
        try:
            x = point_design(values, comps, columns, titles, info)
        except ValueError:
            if where == "Dialog":
                raise
            continue  # a row where a term has no value (the logarithm of 0)
        out.append((where, name, values, x))
    return out


def _table(columns, rows) -> dict:
    return {"columns": columns, "rows": rows, "row_titles": None}


def _prediction_table(params, columns, titles, fit: _Fit, yi: int, intercept: bool) -> dict | None:
    """Prism's sheet "Interpolation": the predictions and, when asked for and with least squares, the
    confidence interval of the mean at each."""
    rows = predict_rows(params, columns, titles, fit.comps,
                        lambda r: r >= len(columns[yi]) or columns[yi][r] in (None, ""))
    if not rows:
        return None
    ci = bool((params.get("interpolation") or {}).get("calcCI")) and fit.link is None
    tc = stats.t.ppf(0.5 + (params.get("confidence") or {}).get("confidenceLevel", 95.0) / 200, fit.df)
    body = []
    for where, name, values, x in rows:
        x = np.concatenate([[1.0], x]) if intercept else x
        v = float(x @ fit.b)
        half = float(tc * math.sqrt(x @ fit.cov @ x))
        body.append([where, name, fit.link(v) if fit.link else v, *([v - half, v + half] if ci else []), *values.values()])
    y = titles[yi]
    return _table(["Point defined in", "Row/Name", f"{y} (Interpolated)",
                   *([f"{y} Lower Limit", f"{y} Upper Limit"] if ci else []), *(titles[i] for i in sorted(TM.used(fit.comps)))], body)


def multiple_linear(params: dict, columns, titles) -> dict:
    """Multiple linear regression (least squares, plain or weighted) or Poisson regression, its comparison
    with a second model, and predictions."""
    m = params["model"]
    kind = m.get("regressionType", "LS")
    if kind not in ("LS", "POISSON"):
        raise NotImplementedError(f"multiple regression with the {kind} fitting method")
    poisson = kind == "POISSON"
    build = _poisson_model if poisson else _linear_model
    own, other = m["modelDef"], compared_model(params)
    if other == []:
        return {"status": {"error": "INVALID_EQUATION", "warning": []}}  # nothing to compare with (E-reg)
    try:
        fit, keep = build(params, columns, titles, own, other or ())
        second = build(params, columns, titles, other, own)[0] if other else None
    except NotCounts:
        return {"status": {"error": "INVALID_DATA_POISSON", "warning": []}}
    yi = m["dependentVariable"]["col"]["idx"]
    n, p, total = len(keep), len(fit.b), len(columns[yi])
    models, comparison = {"Model 1": fit.out}, {}
    if second is not None:
        models["Model 2"] = second.out
        sides = [{"free": len(q.b), "score": q.score, "df": q.df, "aicc": q.aicc,
                  "test": {"logLikelihood" if poisson else "ss": float(q.score), "df": float(q.df)}} for q in (fit, second)]
        comparison = {"modelComparison": compare(params["modelComparison"], *sides, "lrTest" if poisson else "fTest")}
        if preferred(comparison) == "Model 2":  # what follows describes the model preferred, as in Prism (E-reg)
            fit, own, p = second, other, len(second.b)
    warn, tables = [], {}
    predicted = _prediction_table(params, columns, titles, fit, yi, TM.has_intercept(own))
    if predicted is not None:
        tables["Interpolation"] = predicted
    elif (params.get("interpolation") or {}).get("fromData"):  # nothing to interpolate (verified)
        warn.append("INTERPOLATION_UNDEFINED_VARIABLE")
    what = "Deviance residual" if poisson else "Residual" if _weight_power(m) is None else "Weighted residual"
    tables["Predicted values and residuals"] = _table(
        ["Row", "Actual Y", "Predicted Y", what],
        [[r + 1, float(columns[yi][r]), float(a), float(e)] for r, a, e in
         zip(keep, fit.predicted, fit.residuals, strict=True)])
    summary = {"rowsTotal": total, "rowsSkipped": total - n, "rowsAnalyzed": n, "parTotal": p, "casesParRatio": n / p}
    return {"status": {"error": "VALID", "warning": warn}, **comparison, "models": models, "dataSummary": summary,
            "_tables": tables}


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
        if not free:
            break
        step = _newton_step(x[:, free], newton_weights(pr), g[free])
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
    return b, _loglik(b, x, y), pr * (1 - pr)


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


def _outcome(params, columns, titles):
    """(the outcome's two values, the reference one first, as text)."""
    m = params["model"]
    yi = m["dependentVariable"]["col"]["idx"]
    # outcomes compared as text: a numeric outcome column holds 1.0 where the parameters say "1"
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
    return ref, next(v for v in levels if v != ref)


def _logistic_model(params, columns, titles, model_def, also, ref) -> tuple[_Fit, list[int], np.ndarray]:
    from .logistic import _mw_p, roc_area_groups

    conf, diag = params.get("confidence", {}), params.get("diagnostics", {})
    level, alpha = conf.get("confidenceLevel", 95.0), diag.get("alpha", 0.05)
    x, names, keep, yi, intercept, _ = _matrix(params, columns, titles, model_def, also)
    y = np.array([0.0 if _level(columns[yi][r]) == ref else 1.0 for r in keep])
    n, p = x.shape
    keys = _keys(p, intercept)
    comps = TM.predictors(model_def)
    if separation(x, y):
        out = _logistic_interrupted(keys, names, n, p, level, diag)
        if diag.get("parMulticollinearity"):  # of the predictors alone
            out["model"]["multcollinearity"] = _vif(_standardize(x, intercept)[0], intercept)
        return _Fit(out, None, None, n - p, "undefined", "undefined", comps), keep, y
    # fitted on the standardized design (_standardize: predictors centred when there is an intercept,
    # scaled): the coefficients and predictions do not depend on a constant added to a predictor (H06)
    zx, tr = _standardize(x, intercept)
    sv = np.linalg.svd(zx, compute_uv=False)
    if sv[-1] <= sv[0] * max(n, p) * np.finfo(float).eps:
        raise ValueError("logistic regression cannot be fitted: a predictor is constant or a combination of the others")
    g, ll, w = _fit_logit(zx, y)
    b = tr @ g
    inner = _newton_step(zx, w, np.eye(p))
    cov = tr @ inner @ tr.T
    se = np.sqrt(np.diag(cov))
    p0 = y.mean()
    ll0 = float(n * (p0 * math.log(p0) + (1 - p0) * math.log(1 - p0)))
    z = stats.norm.ppf(1 - (1 - level / 100) / 2)
    # without intervals nothing is profiled, and the tests are Wald's too (E-reg)
    profile = conf.get("ciMethod", "PROFILE_LIKELIHOOD") == "PROFILE_LIKELIHOOD"
    lr_test = profile and conf.get("calcCI", True)
    # a slope is one coordinate of the standardized fit; the intercept (at every predictor 0) is
    # profiled in the design scaled but not centred, where it is one coordinate too
    scale, xs, raw = _profile_designs(x, tr, intercept)

    def held(j, v):  # the best log-likelihood with coefficient j at v
        if intercept and j == 0:
            return _fit_logit(xs, y, {0: v}, start=(b + (v - b[0]) * cov[:, 0] / cov[0, 0]) * raw)[1]
        return _fit_logit(zx, y, {j: v * scale[j]}, start=_along(g, inner, j, v * scale[j]))[1]

    calc_se = not profile and conf.get("calcSE", True)
    pars, ors = {}, {}
    for j, k in enumerate(keys):
        orv = odds(b[j])
        pars[k] = {"variableName": names[j], "estimate": float(b[j]), "se": float(se[j]) if calc_se else "undefined"}
        ors[k] = {"variableName": names[j], "estimate": orv,
                  "se": float(orv * se[j]) if calc_se and not isinstance(orv, str) else "undefined"}
        if conf.get("calcCI", True):
            lo, hi = _profile_ends(lambda v, j=j: held(j, v) - ll, b[j], se[j], level) if profile else \
                (b[j] - z * se[j], b[j] + z * se[j])
            pars[k]["ci"] = {"lower": float(lo), "upper": float(hi), "level": level}
            ors[k]["ci"] = {"lower": odds(lo), "upper": odds(hi), "level": level}
        if diag.get("parSignificanceTest"):  # Wald, or the likelihood ratio with profile intervals (E-reg)
            stat = max(0.0, 2 * (ll - held(j, 0.0))) if lr_test else abs(b[j] / se[j])
            for o in (pars[k], ors[k]):
                o["significanceTest"] = {"status": "VALID", "statistic": float(stat), "pValue": _p(
                    stats.chi2.sf(stat, 1) if lr_test else 2 * stats.norm.sf(stat), alpha)}
    model = {"status": "COMPLETED", "fitStatus": "CONVERGED", "isFitStable": True, "parameters": pars}
    model["covariance"] = _correlations(cov, keys)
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
    a, sa = roc_area_groups(pr[y == 1], pr[y == 0])  # Prism keeps it whatever the switch says (E-reg)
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
    fit = _Fit(out, b, cov, n - p, -ll, aicc(ll, p), comps, lambda v: float(special.expit(v)), predicted=pr)
    return fit, keep, y


def multiple_logistic(params: dict, columns, titles) -> dict:
    """Multiple logistic regression, its comparison with a second model, and each row's prediction."""
    m = params["model"]
    ref, other_level = _outcome(params, columns, titles)
    own, other = m["modelDef"], compared_model(params)
    if other == []:
        return {"status": {"error": "INVALID_EQUATION", "warning": []}}
    fit, keep, y = _logistic_model(params, columns, titles, own, other or (), ref)
    models, comparison = {"Model 1": fit.out}, {}
    if other:
        second = _logistic_model(params, columns, titles, other, own, ref)[0]
        models["Model 2"] = second.out
        if fit.b is not None or second.b is not None:
            sides = [{"free": len(q.out["model"]["parameters"]), "score": q.score, "df": q.df, "aicc": q.aicc,
                      "test": {"logLikelihood": q.score, "df": float(q.df)}} for q in (fit, second)]
            comparison = {"modelComparison": compare(params["modelComparison"], *sides, "lrTest")}
            if preferred(comparison) == "Model 2":  # what follows describes the model preferred
                fit, own = second, other
    n, total = len(keep), len(columns[m["dependentVariable"]["col"]["idx"]])
    p, k1 = len(fit.out["model"]["parameters"]), int(y.sum())
    summary = {"outcome0Label": ref, "outcome1Label": other_level, "rowsTotal": total, "rowsSkipped": total - n,
               "rowsAnalyzed": n, "outcome0Count": n - k1, "outcome1Count": k1, "parTotal": p,
               "observationsParRatio": n / p, "observations0ParRatio": (n - k1) / p, "observations1ParRatio": k1 / p}
    out = {"status": {"error": "VALID", "warning": []}, **comparison, "models": models, "dataSummary": summary}
    if fit.b is not None and params.get("diagnostics", {}).get("rowClassification"):
        out["_tables"] = {"Row prediction": _row_predictions(params, columns, titles, fit, TM.has_intercept(own), ref,
                                                            TM.used(TM.predictors([*m["modelDef"], *(other or ())])))}
    return out


def _row_predictions(params, columns, titles, fit: _Fit, intercept: bool, ref: str, used) -> dict:
    """Prism's sheet "Row prediction": the outcome entered (0 or 1) and the probability predicted, also in
    the rows without an outcome, wherever the variables of both models (`used`) have a value."""
    yc = columns[params["model"]["dependentVariable"]["col"]["idx"]]
    info = params["model"].get("variableInfo", [])
    n = max(len(yc), *(len(columns[i]) for i in used)) if used else len(yc)
    rows = [r for r in range(n) if all(r < len(columns[i]) and columns[i][r] not in (None, "") for i in used)]
    cols = [c for q in fit.comps for _, c in TM.term_columns(q, _only(columns, rows, used, info), titles, info)]
    body, full = [], set(rows)
    for r in range(n):
        v = yc[r] if r < len(yc) else None
        eta = float(np.dot([*([1.0] if intercept else []), *(c[r] for c in cols)], fit.b)) if r in full else None
        body.append([None if v in (None, "") else 0.0 if _level(v) == ref else 1.0,
                     None if eta is None else fit.link(eta)])
    return _table(["Actual outcome", "Predicted probability"], body)


def _logistic_interrupted(keys, names, n, p, level, diag) -> dict:
    """Prism's results when the outcomes are separated (no finite maximum-likelihood fit): the fit
    INTERRUPTED, every estimate and model statistic "undefined", the ROC and Hosmer-Lemeshow tests
    INVALID, no classification table (verified, Prism 11.1, third external review probe: complete
    separation by one continuous predictor), every test asked for INVALID (E-reg)."""
    u = "undefined"

    def coef(j):
        return {"variableName": names[j], "estimate": u, "se": u, "ci": {"lower": u, "upper": u, "level": level},
                **({"significanceTest": {"status": "INVALID"}} if diag.get("parSignificanceTest") else {})}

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
    return out
