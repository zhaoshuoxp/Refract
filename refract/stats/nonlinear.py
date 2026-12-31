"""Nonlinear regression (Prism: NONLINEAR_REGRESSION), least squares, one fit
per data set, with Prism's result keys.

The model comes from parameters.json (`model.equation.definition`, Prism's
equation language, refract.stats.equation); initial values from
`model.initialValues` (the values Prism stored) or the equation's rules;
constraints CONST / GREATER / LESS; confidence intervals WALD (asymptotic)
or PROFILE_LIKELIHOOD; transforms from `equation.transforms`.
"""

from __future__ import annotations

import math

import numpy as np

from ._scipy import optimize, stats
from .equation import Model, expression
from .numeric import stored


# ------------------------------------------------------------------ helpers
def inv_jtj(j: np.ndarray) -> np.ndarray:
    """(J'J)^-1 with the columns of J scaled to unit length first: parameters of very different
    size (Kd in mol/L next to Bmax in counts) would otherwise make pinv's relative cutoff drop
    the small singular values and report SEs of ~0."""
    d = np.linalg.norm(j, axis=0)
    d = np.where(d > 0, d, 1.0)
    js = j / d
    # from the singular values of J itself, not of J'J: forming J'J squares the condition number, and
    # nearly collinear columns (a line's intercept and slope with X on an offset of 1e8) then lose every
    # digit (slope variance 3e-18 for the exact 1/Sxx = 0.0238, fourth external review)
    _, s, vt = np.linalg.svd(js, full_matrices=False)
    keep = s > np.finfo(float).eps * max(js.shape) * (s[0] if len(s) else 0.0)
    inv = (vt[keep].T / s[keep] ** 2) @ vt[keep]
    return inv / np.outer(d, d)


def null_directions(j: np.ndarray) -> np.ndarray:
    """The directions in parameter space along which the fit does not change at all (J v = 0), as
    columns (k x m; m = 0 for a fit whose parameters are all determined). They exist when the data
    cannot separate the parameters: a line through points that share one X, a 4PL through three
    distinct X values (rows of J at the same X are equal, so its rank is at most the number of
    distinct X). Same scaling and cutoff as inv_jtj."""
    d = np.linalg.norm(j, axis=0)
    d = np.where(d > 0, d, 1.0)
    js = j / d
    _, s, vt = np.linalg.svd(js, full_matrices=True)
    s = np.concatenate([s, np.zeros(vt.shape[0] - len(s))])
    null = s <= np.finfo(float).eps * max(js.shape) * (s[0] if len(s) else 0.0)
    v = vt[null].T / d[:, None]  # back to the parameters' own units
    return v / np.maximum(np.linalg.norm(v, axis=0), 1e-300)


def undetermined(null: np.ndarray, grad: np.ndarray) -> bool:
    """Whether a quantity with this gradient (in the free parameters) changes along a null direction:
    it then has no unique value from the data (not estimable)."""
    if not null.shape[1]:
        return False
    g = np.asarray(grad, float)
    scale = float(np.linalg.norm(g))
    return scale > 0 and float(np.abs(g @ null).max()) > 1e-6 * scale


def x_limits(params: dict) -> tuple:
    """The fitted X range of the analysis (data.range minX / maxX when enabled)."""
    rng = params.get("data", {}).get("range", {})
    return (rng.get("minX", {}).get("value") if rng.get("minX", {}).get("enabled") else None,
            rng.get("maxX", {}).get("value") if rng.get("maxX", {}).get("enabled") else None)


def _points(x, subs, rng=None, individual=True, ids=None):
    """ids: a list that receives (row, subcolumn) of every point (individual)."""
    xs, ys, skipped = [], [], 0
    # a subcolumn's length is up to its last value: blank cells below it are not skipped values
    # (Prism, E-audit6 probe nl_too_few: [2, blank, blank] counts 1 X and 0 skipped)
    ends = [max((r + 1 for r, v in enumerate(s) if v is not None), default=0) for s in subs]
    for r, xv in enumerate(x):
        if xv is None or not math.isfinite(xv):
            continue
        if rng and ((rng[0] is not None and xv < rng[0]) or (rng[1] is not None and xv > rng[1])):
            continue
        vals = [s[r] for s in subs if r < len(s)]
        good = [v for v in vals if v is not None and math.isfinite(v)]
        skipped += sum(1 for s, e in zip(subs, ends, strict=True) if r < e and s[r] is None) if individual else 0
        if not good:
            continue
        if individual:
            xs.extend([float(xv)] * len(good))
            ys.extend(good)
            if ids is not None:
                ids.extend((r, si) for si, s in enumerate(subs)
                           if r < len(s) and s[r] is not None and math.isfinite(s[r]))
        else:
            xs.append(float(xv))
            ys.append(float(np.mean(good)))
    return np.array(xs), np.array(ys), skipped


def has_points(params: dict, x, subs, data_format: str = "y_replicates") -> bool:
    """Whether a data set has a point to fit (a finite X inside the fitted range with a finite Y).
    Prism leaves a data set without one out of the models (verified, Prism 11.1, third external review
    probe: an empty data set beside a straight line and a 4PL fit); a table with none at all reports
    INVALID_DATA (verified: 17 Prism-saved corpus analyses whose cells hold no numbers)."""
    if data_format not in ("y_single", "y_replicates"):
        subs = subs[:1]
    return len(_points(x, subs, x_limits(params), False)[0]) > 0


def _rule_value(rule: str, value: float, xs: np.ndarray, ys: np.ndarray) -> float:
    """Prism initial-value rules: "*YMAX" = value * YMAX, "/X_AT_YMID" =
    value / X_AT_YMID, "VALUE", or an expression in YMIN, YMAX, XMIN, XMAX,
    XMID, YMID, X_AT_YMID, YatXMin, YatXMax (and SIGN())."""
    order = np.argsort(xs)
    env = {"ymin": ys.min(), "ymax": ys.max(), "xmin": xs.min(), "xmax": xs.max(), "xmid": (xs.min() + xs.max()) / 2,
           "ymid": (ys.min() + ys.max()) / 2, "yatxmin": ys[order[0]], "yatxmax": ys[order[-1]]}
    env["x_at_ymid"] = float(xs[np.argmin(np.abs(ys - env["ymid"]))])
    r = rule.strip()
    if r.upper() == "VALUE":
        return value
    op = None
    if r[:1] in "*/":
        op, r = r[0], r[1:]
    names = list(env)
    f = expression(r, names)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v = float(f(np.array([env[k] for k in names])))
    out = value * v if op == "*" else (value / v if v else math.nan) if op == "/" else v
    # a rule that has no value for these data (a slope rule over X values that are all equal: a
    # division by XMAX - XMIN = 0) falls back to the rule's plain value
    return out if math.isfinite(out) else (value if math.isfinite(value) else 1.0)


def _initial(params: dict, eq: dict, names: list[str], ds_idx: int, xs, ys) -> list[float]:
    stored = params.get("model", {}).get("initialValues", {})
    rules = eq.get("initialValueRules", {})
    out = []
    for p in names:
        entries = stored.get(p) or []
        e = next((e for e in entries if e.get("dataSet", {}).get("col", {}).get("idx") == ds_idx), None)
        # an automatic initial value (isAuto) comes from the equation's rule, not the stored value
        if e is not None and isinstance(e.get("value"), (int, float)) and not (e.get("isAuto") and p in rules):
            out.append(float(e["value"]))
        elif p in rules:
            out.append(_rule_value(rules[p]["rule"], rules[p].get("value", 1.0), xs, ys))
        else:
            out.append(1.0)
    return out


PROFILE_TOL = 1e-12  # profile refits: only the SS level matters
PROFILE_MAX_SE = 6.0  # Prism: defined limits seen up to 4.3 SE, undefined from 9.6 SE (verified)


# ---------------------------------------------------------------------- fit
class Fit:
    def __init__(self, model: Model, names: list[str], xs, ys, p0, constraints: dict):
        self.model, self.names, self.xs, self.ys = model, names, xs, ys
        self.fixed = {i: float(constraints[n]["value"]) for i, n in enumerate(names)
                      if constraints.get(n, {}).get("type") == "CONST"}
        self.free = [i for i in range(len(names)) if i not in self.fixed]
        lo, hi = [], []
        for i in self.free:
            c = constraints.get(names[i], {})
            t, v = c.get("type"), c.get("value")
            lo.append(v if t in ("GREATER", "GREATER_OR_EQUAL") else -np.inf)
            hi.append(v if t in ("LESS", "LESS_OR_EQUAL") else np.inf)
        self.bounds = (np.array(lo, float), np.array(hi, float))
        self.p0 = np.array(p0, float)

    def full(self, q) -> np.ndarray:
        p = self.p0.copy()
        for k, i in enumerate(self.free):
            p[i] = q[k]
        for i, v in self.fixed.items():
            p[i] = v
        return p

    def resid(self, q):
        return self.model(self.xs, self.full(q)) - self.ys

    def solve(self, q0=None, hold: dict | None = None, tol: float = 1e-15):
        """Least squares; `hold` fixes free-parameter positions (profiles)."""
        q0 = np.array([self.p0[i] for i in self.free] if q0 is None else q0, float)
        idx = [k for k in range(len(self.free)) if not hold or k not in hold]

        def res(sub):
            q = q0.copy()
            q[idx] = sub
            if hold:
                for k, v in hold.items():
                    q[k] = v
            return self.resid(q)

        lo, hi = self.bounds[0][idx], self.bounds[1][idx]
        start = np.clip(q0[idx], np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))
        bounded = np.isfinite(lo).any() or np.isfinite(hi).any()
        if len(idx) == 0:
            q = q0.copy()
            if hold:
                for k, v in hold.items():
                    q[k] = v
            r = self.resid(q)
            return q, float(r @ r)
        sol = optimize.least_squares(res, start, method="trf" if bounded else "lm", bounds=(lo, hi) if bounded else (-np.inf, np.inf),
                                     x_scale="jac", ftol=tol, xtol=tol, gtol=tol, max_nfev=20000)
        sub = sol.x
        if not bounded:
            def jac(sub):
                q = q0.copy()
                q[idx] = sub
                if hold:
                    for k, v in hold.items():
                        q[k] = v
                return self.jacobian(q)[:, idx]
            sub = self._polish(res, jac, sub)
        q = q0.copy()
        q[idx] = sub
        if hold:
            for k, v in hold.items():
                q[k] = v
        r = self.resid(q)
        return q, float(r @ r)

    @staticmethod
    def _polish(res, jac, sub: np.ndarray) -> np.ndarray:
        """Gauss-Newton steps from the optimiser's answer, each solved by least squares on J itself
        (SVD). When parameters are nearly collinear (a line's intercept and slope with X on an offset
        of 1e8) the optimiser's relative-reduction tests stop short of the minimum, and the fit then
        drifts with the offset (fourth external review). There the SS no longer resolves the remaining
        error (its rounding is eps times the equation's terms), so steps are taken while they contract
        (each scaled step at most half the previous one); the result is kept only when its SS is not
        worse than the optimiser's beyond that rounding."""
        r0 = res(sub)
        ss0 = float(r0 @ r0)
        if not math.isfinite(ss0) or ss0 == 0:
            return sub
        cur, r, prev = sub.copy(), r0, math.inf
        for _ in range(20):
            j = jac(cur)
            d = np.linalg.norm(j, axis=0)
            d = np.where(d > 0, d, 1.0)
            scaled = np.linalg.lstsq(j / d, -r, rcond=None)[0]
            size = float(np.linalg.norm(scaled))
            if not math.isfinite(size) or size > prev / 2:
                break
            cur = cur + scaled / d
            r = res(cur)
            prev = size
            if size == 0:
                break
        ss = float(r @ r)
        # the SS of either point is only known to its rounding: each residual is a sum of terms of size
        # about sum_k |J_ik q_k| (a line's intercept and Slope*X, each ~1e8 on an offset of 1e8), so it
        # carries eps times that, and the SS 2 |r| times the norm of those roundings. Comparing SS
        # values more finely than that decides on noise (the polished point, at the minimum to that same
        # rounding, was rejected on some platforms: Windows, Linux arm64)
        terms = np.abs(jac(cur) * cur).sum(axis=1)
        noise = float(np.finfo(float).eps * np.linalg.norm(terms))
        slack = 4 * (2 * math.sqrt(ss0) * noise + noise * noise) if math.isfinite(noise) else 0.0
        if math.isfinite(ss) and ss <= ss0 * (1 + 1e-9) + slack:
            return cur
        return sub

    def jacobian(self, q) -> np.ndarray:
        """d residuals / d free parameters: exact complex-step derivatives of an analytic equation,
        central differences otherwise (or where the complex step fails)."""
        j = np.empty((len(self.xs), len(q)))
        p = self.full(q)
        for k in range(len(q)):
            g = self.model.gradient(self.xs, p, self.free[k]) if hasattr(self.model, "gradient") else None
            if g is not None:
                j[:, k] = g
                continue
            h = 1e-7 * max(abs(q[k]), 1e-8)
            a, b = q.copy(), q.copy()
            a[k] += h
            b[k] -= h
            j[:, k] = (self.resid(a) - self.resid(b)) / (2 * h)
        return j


def robust_fit_scaled(fit: Fit, q: np.ndarray) -> tuple[np.ndarray, float]:
    """Prism's robust fit (fittingMethod ROBUST, and ROUT's first step): the
    Lorentzian fit whose scale is the RSDR of its own residuals, iterated
    from the least-squares fit to a fixed point (Prism's estimates agree to
    ~1e-4, its convergence criterion; ROUT decisions 40 of 40)."""
    k = len(fit.free)
    s = _rsdr(fit.resid(q), k)
    for _ in range(200):
        if s == 0:
            break
        q2 = robust_fit(fit, q, s)
        s2 = _rsdr(fit.resid(q2), k)
        done = abs(s2 - s) <= 1e-14 * s and np.allclose(q2, q, rtol=1e-13, atol=0)
        q, s = q2, s2
        if done:
            break
    return q, s


def _robust_result(fit: Fit, q, eq, names, n, skipped) -> dict:
    """ROBUST: estimates only (transforms too); goodnessOfFit reports the
    Lorentzian merit as ss, the RSDR, and aicc undefined (verified)."""
    q, s = robust_fit_scaled(fit, q)
    full = fit.full(q)
    pars = {names[i]: {"status": "REGULAR", "estimate": float(q[kk])} for kk, i in enumerate(fit.free)}
    for i, v in fit.fixed.items():
        pars[names[i]] = {"status": "CONSTANT", "estimate": v}
    for tr in eq.get("transforms", []):
        pars[tr["name"]] = {"status": "REGULAR", "estimate": float(expression(tr["definition"], names)(full))}
    r = fit.resid(q)
    merit = float(np.log1p((r / s) ** 2).sum()) if s else 0.0
    return {"status": "COMPLETED", "modelDescription": eq.get("name", ""), "parameters": pars,
            "goodnessOfFit": {"ss": merit, "rsdr": s, "aicc": "undefined"},
            "dataSummary": {"xValuesAnalyzed": float(n + skipped), "yValuesAnalyzed": float(n), "yValuesSkipped": float(skipped)}}


def _eliminate(params, x, subs, ds_idx, level, data_format, fit, q, ids, q_pct, skipped) -> dict:
    """ROUT outlier elimination: flag with rout_flags, then the ordinary fit
    of the remaining points. dataSummary still counts every point and adds
    outliersCount; `_outliers` holds Prism's outliers entry (verified)."""
    flags = rout_flags(fit, q, q_pct)
    p2 = {**params, "method": {**params.get("method", {}), "outliers": {"method": "DO_NOT_HANDLE"}}}
    clean = [list(s) for s in subs]
    for f in flags:
        r, si = ids[f]
        clean[si][r] = None
    out = fit_dataset(p2, x, clean, ds_idx, level, data_format)
    n = len(fit.ys)
    out["dataSummary"] = {"xValuesAnalyzed": float(n + skipped), "yValuesAnalyzed": float(n),
                          "yValuesSkipped": float(skipped), "outliersCount": len(flags)}
    out["_outliers"] = {"status": "VALID", "q": q_pct, "outliersCount": len(flags), "trueOutliersCount": 0,
                        "outliersList": [{"x": float(fit.xs[f]), "y": float(fit.ys[f]), "id": [ds_idx, ids[f][0], ids[f][1]]}
                                         for f in flags]}
    return out


_P68 = 68.26894921370858  # 100 (cdf(1) - cdf(-1)): exact, not 68.27 (verified)


def _rsdr(r: np.ndarray, k: int) -> float:
    """Robust SD of the residuals: the 68.27th percentile of |r| (linear
    interpolation) * n / (n - K) (Motulsky & Brown 2006)."""
    n = len(r)
    return float(np.percentile(np.abs(r), _P68, method="linear") * n / (n - k))


def robust_fit(fit: Fit, q: np.ndarray, scale: float) -> np.ndarray:
    """Lorentzian (Cauchy) fit with the scale fixed: minimises
    sum log(1 + (r / scale)^2), started from q."""
    lo, hi = fit.bounds
    bounded = np.isfinite(lo).any() or np.isfinite(hi).any()
    sol = optimize.least_squares(fit.resid, q, loss="cauchy", f_scale=scale, method="trf",
                                 bounds=(lo, hi) if bounded else (-np.inf, np.inf), x_scale="jac",
                                 ftol=1e-15, xtol=1e-15, gtol=1e-15, max_nfev=20000)
    return sol.x


def rout_flags(fit: Fit, q: np.ndarray, q_pct: float) -> list[int]:
    """ROUT: Prism's robust fit (robust_fit_scaled), then each residual's
    two-sided t P value (t = |r| / RSDR at the robust
    fit, df n - K) and Benjamini-Hochberg at Q %: the k largest residuals."""
    n, k = len(fit.ys), len(fit.free)
    if n - k < 1:
        return []
    s0 = _rsdr(fit.resid(q), k)
    if s0 == 0:
        return []
    qr, _ = robust_fit_scaled(fit, q)
    r = np.abs(fit.resid(qr))
    s = _rsdr(r, k)
    if s == 0:
        return []
    ps = 2 * stats.t.sf(r / s, n - k)
    order = np.argsort(-r)
    asc = np.sort(ps)
    cut = 0
    for i, p in enumerate(asc, 1):
        if p <= i * (q_pct / 100) / n:
            cut = i
    return sorted(int(i) for i in order[:cut])


def _profile_ci(fit: Fit, q: np.ndarray, ss: float, df: int, se: np.ndarray, level: float):
    """Profile-likelihood interval: parameter values where the re-minimised SS
    reaches SS * (1 + F(level; 1, df) / df)."""
    target = ss * (1 + stats.f.ppf(level / 100, 1, df) / df)
    out = []
    for k in range(len(q)):
        warm = {"q": q}

        def excess(v, k=k, warm=warm):
            # warm start from the last profile point (fewer iterations on global fits)
            q1, s1 = fit.solve(warm["q"], hold={k: v}, tol=PROFILE_TOL)
            warm["q"] = q1
            return s1 - target

        def root(inner, outer, start, k=k):
            # every evaluation from the same start (the last point inside), so the
            # function brentq sees is deterministic
            def f(v):
                return fit.solve(start, hold={k: v}, tol=PROFILE_TOL)[1] - target

            try:
                return optimize.brentq(f, min(inner, outer), max(inner, outer), xtol=1e-14 * max(1, abs(q[k])),
                                       rtol=1e-12)
            except ValueError:  # no sign change from this start: the outer point
                return outer

        ends = []
        unit = max(se[k], 1e-12 * max(1, abs(q[k])))
        for sgn in (-1, 1):
            warm["q"] = q
            # march outwards in growing steps (the profile need not be monotone,
            # so the first crossing is wanted); no crossing within PROFILE_MAX_SE
            # standard errors -> "undefined" (Prism: defined limits seen up to
            # 4.3 SE, undefined where the profile first crosses at 9.6 SE and beyond)
            step, a = 0.1 * unit, q[k]
            lo_b, hi_b = fit.bounds[0][k], fit.bounds[1][k]
            found = None
            while abs(a - q[k]) < PROFILE_MAX_SE * unit:
                b = a + sgn * step
                start = warm["q"]
                if not (lo_b < b < hi_b):
                    # the interval is cut at the constraint (Prism reports the bound)
                    edge = lo_b if sgn < 0 else hi_b
                    try:
                        over = excess(edge)
                    except ValueError:  # no value at the bound itself (Kd = 0 where X = 0): just inside it
                        edge -= sgn * 1e-9 * unit
                        warm["q"], over = start, excess(edge)
                    found = (lo_b if sgn < 0 else hi_b) if over <= 0 else root(a, edge, start)
                    break
                if excess(b) > 0:
                    found = root(a, b, start)
                    break
                a, step = b, step * 1.3
            ends.append(found)
        out.append(tuple(ends))
    return out


def _perfect(fit: Fit, q, eq: dict, names: list[str], cov_u, n: int, skipped: int, df: int, null=None) -> dict:
    """A fit with no scatter at all: Prism's PERFECT_FIT - estimates without SE or interval, the
    parameters' correlation from the fit's shape alone, no AICc (verified, E-stats8b). null: the
    undetermined directions (null_directions); a parameter that moves along one is UNSTABLE."""
    k = len(fit.free)
    null = np.zeros((k, 0)) if null is None else null
    unstable = {kk for kk in range(k) if undetermined(null, np.eye(k)[kk])}
    sd = np.sqrt(np.abs(np.diag(cov_u)))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov_u / np.outer(sd, sd)
    free = [names[i] for i in fit.free]
    pars = {names[i]: {"status": "UNSTABLE" if kk in unstable else "REGULAR", "estimate": float(q[kk])}
            for kk, i in enumerate(fit.free)}
    full = fit.full(q)
    for tr in eq.get("transforms", []):  # derived parameters (EC50, Span): their estimates too (E-audit6)
        g = expression(tr["definition"], names)
        with np.errstate(all="ignore"):
            est = stored(g(full))
            grad = np.zeros(k)
            for kk, i in enumerate(fit.free):
                h = 1e-7 * max(abs(full[i]), 1e-8)
                a, b = full.copy(), full.copy()
                a[i] += h
                b[i] -= h
                grad[kk] = (float(g(a)) - float(g(b))) / (2 * h)
        pars[tr["name"]] = {"status": "UNSTABLE" if np.all(np.isfinite(grad)) and undetermined(null, grad) else "REGULAR",
                            "estimate": est}
    return {"status": "PERFECT_FIT", "modelDescription": eq.get("name", ""),
            "parameters": pars,
            "covariance": {a: {b: 1.0 if ia == ib else "undefined" if ia in unstable or ib in unstable
                               else stored(corr[ia, ib]) for ib, b in enumerate(free)} for ia, a in enumerate(free)},
            "goodnessOfFit": {"df": float(df), "r2": 1.0, "adjR2": 1.0, "ss": 0.0, "aicc": "undefined"},
            "dataSummary": {"xValuesAnalyzed": float(n + skipped), "yValuesAnalyzed": float(n),
                            "yValuesSkipped": float(skipped)}}


def fit_dataset(params: dict, x, subs, ds_idx: int, level: float | None = None, data_format: str = "y_replicates") -> dict:
    """subs: the data set's subcolumns [sub][row]. For mean/SD/SEM/N formats
    only the mean (first subcolumn) is fitted, as Prism does by default."""
    if data_format not in ("y_single", "y_replicates"):
        subs = subs[:1]
    eq = params["model"]["equation"]
    names = list(eq["parameters"])
    model = Model(eq["definition"], names)
    data = params.get("data", {})
    lim = x_limits(params)
    ids: list = []
    xs, ys, skipped = _points(x, subs, lim, data.get("handleReplicatesAs", "INDIVIDUAL") == "INDIVIDUAL", ids)
    conf = params.get("confidence", {})
    level = level or conf.get("confidenceLevel", 95.0)
    cons = params.get("model", {}).get("constraints") or {}
    fit = Fit(model, names, xs, ys, _initial(params, eq, names, ds_idx, xs, ys), cons)
    if len(ys) < len(fit.free):
        # fewer points than parameters to fit: Prism's NOT_ENOUGH_DATA, listing the parameters at their
        # initial values (nothing is fitted) and the derived ones undefined (verified, Prism 11.1,
        # E-audit6 probe nl_too_few: a line through one point, a 4PL through three)
        pars = {nm: {"status": "REGULAR", "estimate": float(fit.p0[i])} for i, nm in enumerate(names)}
        for tr in eq.get("transforms", []):
            pars[tr["name"]] = {"status": "REGULAR", "estimate": "undefined"}
        return {"status": "NOT_ENOUGH_DATA", "modelDescription": eq.get("name", ""), "parameters": pars,
                "iterationCount": 0.0,
                "dataSummary": {"xValuesAnalyzed": float(len(ys) + skipped), "yValuesAnalyzed": float(len(ys)),
                                "yValuesSkipped": float(skipped)}}
    q, ss = fit.solve()
    # refine from the optimum (LM restarts converge more tightly), then polish
    # with Gauss-Newton steps while they lower SS and stay inside the bounds
    q, ss = fit.solve(q)
    for _ in range(3):
        jq = fit.jacobian(q)
        q2 = q - np.linalg.lstsq(jq, fit.resid(q), rcond=None)[0]
        if np.any(q2 <= fit.bounds[0]) or np.any(q2 >= fit.bounds[1]):
            break
        r2 = fit.resid(q2)
        if not float(r2 @ r2) <= ss * (1 + 1e-14):  # SS is flat near the optimum
            break
        q, ss = q2, float(r2 @ r2)
    meth = params.get("method", {})
    if meth.get("fittingMethod", "LS") == "ROBUST":
        return _robust_result(fit, q, eq, names, len(ys), skipped)
    out_cfg = meth.get("outliers", {})
    if out_cfg.get("method", "DO_NOT_HANDLE") == "ELIMINATE" and ids:
        return _eliminate(params, x, subs, ds_idx, level, data_format, fit, q, ids, out_cfg.get("q", 1.0), skipped)
    n, k = len(ys), len(fit.free)
    df = n - k
    j = fit.jacobian(q)
    cov_u = inv_jtj(j)
    null = null_directions(j)
    # parameters the data cannot determine (they move along a direction that leaves the curve as it
    # is): UNSTABLE, without SE or interval, as Prism marks them; the others keep the SE of the
    # generalised inverse, which is exact for a quantity the data determine (E-audit6, nl_equal_x)
    unstable = {kk for kk in range(k) if undetermined(null, np.eye(k)[kk])}
    sst0 = float(((ys - ys.mean()) ** 2).sum())
    if not fit.fixed and ss <= 1e-24 * max(sst0, 1e-300):  # the curve goes through every point
        return _perfect(fit, q, eq, names, cov_u, n, skipped, df, null)
    cov = cov_u * ss / df if df > 0 else np.full((k, k), np.nan)
    se = np.sqrt(np.abs(np.diag(cov)))
    tc = stats.t.ppf(1 - (1 - level / 100) / 2, df) if df > 0 else math.nan
    if not unstable and conf.get("ciMethod", "PROFILE_LIKELIHOOD") == "PROFILE_LIKELIHOOD":
        cis = _profile_ci(fit, q, ss, df, se, level)
    elif unstable:  # a profile along an undetermined parameter is flat: asymptotic intervals for the rest
        cis = [(None, None) if kk in unstable or not math.isfinite(tc) else (q[kk] - tc * se[kk], q[kk] + tc * se[kk])
               for kk in range(k)]
    else:
        cis = [(q[i] - tc * se[i], q[i] + tc * se[i]) for i in range(k)]
    full = fit.full(q)
    pars = {}
    hit = False
    undef = {"lower": "undefined", "upper": "undefined", "level": level}
    for kk, i in enumerate(fit.free):
        lo, hi = cis[kk]
        b_lo, b_hi = fit.bounds[0][kk], fit.bounds[1][kk]
        if any(math.isfinite(b) and abs(q[kk] - b) <= 1e-9 * max(1.0, abs(b)) for b in (b_lo, b_hi)):
            # Prism: a bound that is active -> HIT_CONSTRAINT, no SE / CI; the
            # parameter still counts in df and in the covariance (verified, LESS)
            hit = True
            pars[names[i]] = {"status": "HIT_CONSTRAINT", "estimate": float(q[kk]), "se": "undefined", "ci": dict(undef)}
            continue
        if kk in unstable:
            pars[names[i]] = {"status": "UNSTABLE", "estimate": float(q[kk]), "se": "undefined", "ci": dict(undef)}
            continue
        pars[names[i]] = {"status": "REGULAR", "estimate": float(q[kk]), "se": stored(se[kk]),
                          "ci": {"lower": "undefined" if lo is None else float(lo), "upper": "undefined" if hi is None else float(hi),
                                 "level": level}}
    for i, v in fit.fixed.items():
        pars[names[i]] = {"status": "CONSTANT", "estimate": v, "se": "undefined", "ci": dict(undef)}
    # transforms
    for tr in eq.get("transforms", []):
        g = expression(tr["definition"], names)
        est = float(g(full))
        used = [i for i, nm in enumerate(names) if nm.lower() in tr["definition"].lower() and i in fit.free]
        grad = np.zeros(k)
        for kk, i in enumerate(fit.free):
            h = 1e-7 * max(abs(full[i]), 1e-8)
            a, b = full.copy(), full.copy()
            a[i] += h
            b[i] -= h
            grad[kk] = (float(g(a)) - float(g(b))) / (2 * h)
        entry = {"status": "REGULAR", "estimate": est}
        if undetermined(null, grad):  # e.g. EC50 from an undetermined LogEC50
            pars[tr["name"]] = {"status": "UNSTABLE", "estimate": est, "se": "undefined", "ci": dict(undef)}
            continue
        if tr.get("ciMethod") == "ASYMMETRICAL" and len(used) == 1:
            kk = fit.free.index(used[0])
            lo, hi = cis[kk]
            ends = []
            for v in (lo, hi):
                if v is None:
                    ends.append(None)
                    continue
                pp = full.copy()
                pp[used[0]] = v
                ends.append(float(g(pp)))
            if None in ends:
                ci = {"lower": "undefined", "upper": "undefined"}
            else:
                ci = {"lower": min(ends), "upper": max(ends)}
        else:
            se_t = float(math.sqrt(grad @ cov @ grad))
            entry["se"] = se_t
            if conf.get("ciMethod", "PROFILE_LIKELIHOOD") == "PROFILE_LIKELIHOOD":
                ci = {"lower": "undefined", "upper": "undefined"}
            else:
                ci = {"lower": est - tc * se_t, "upper": est + tc * se_t}
        entry["ci"] = {**ci, "level": level}
        pars[tr["name"]] = entry
    sd = np.sqrt(np.abs(np.diag(cov_u)))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov_u / np.outer(sd, sd)
    free_names = [names[i] for i in fit.free]
    covariance = {a: {b: 1.0 if ia == ib else "undefined" if ia in unstable or ib in unstable else stored(corr[ia, ib])
                      for ib, b in enumerate(free_names)} for ia, a in enumerate(free_names)}
    for i in fit.fixed:  # constants: "undefined" rows and columns (Prism)
        covariance[names[i]] = {b: "undefined" for b in names}
        for a in free_names:
            covariance[a][names[i]] = "undefined"
    sst = float(((ys - ys.mean()) ** 2).sum())
    kp = k + 1
    r2 = 1 - ss / sst if sst > 0 else "undefined"  # Y does not vary: no R squared
    gof = {"df": float(df), "r2": r2,
           "adjR2": 1 - ss / sst * (n - 1) / df if sst > 0 and df > 0 else "undefined", "ss": ss,
           "syx": math.sqrt(ss / df) if df > 0 else "undefined",
           "rmse": math.sqrt(ss / (n - 1)) if n > 1 else "undefined",  # Prism: SS / (n - 1)
           # too few points for AICc's correction (n <= K + 1): "undefined", as Prism's other undefined values
           "aicc": n * math.log(ss / n) + 2 * kp + 2 * kp * (kp + 1) / (n - kp - 1) if n - kp - 1 > 0 and ss > 0
           else "undefined"}
    return {"status": "HIT_CONSTRAINT" if hit else "COMPLETED", "modelDescription": eq.get("name", ""), "parameters": pars, "covariance": covariance,
            "goodnessOfFit": gof,
            "dataSummary": {"xValuesAnalyzed": float(n + skipped),  # Prism: point slots with an X
                            "yValuesAnalyzed": float(n), "yValuesSkipped": float(skipped)}}


# ---------------------------------------------------------------- the curve
def curve_range(params: dict, eq: dict, x) -> tuple[float, float, int]:
    """Prism's fitted curve: graph.curve.pointCount points (1000) from the
    smallest X (the equation's defaultMinCurveX "X=0": from zero) to the
    largest, unless the range is set (minX / maxX not isAuto)."""
    known = [float(v) for v in x if v is not None and math.isfinite(v)]
    cv = (params.get("graph") or {}).get("curve") or {}
    lo, hi = (min(known), max(known)) if known else (0.0, 1.0)
    if eq.get("defaultMinCurveX") == "X=0" and hi > 0:  # also when the data start below zero (E-views)
        lo = 0.0
    mn, mx = cv.get("minX") or {}, cv.get("maxX") or {}
    if mn and not mn.get("isAuto", True) and isinstance(mn.get("value"), (int, float)):
        lo = float(mn["value"])
    if mx and not mx.get("isAuto", True) and isinstance(mx.get("value"), (int, float)):
        hi = float(mx["value"])
    return lo, hi, int(cv.get("pointCount", 1000) or 1000)


def curve_end(params: dict, x, columns) -> float:
    """Where a data set's own curve ends: at its largest X with a value, on the grid all
    curves share (2 of 2 samples; E-views); a range set by hand holds for all of them."""
    if not ((params.get("graph") or {}).get("curve") or {}).get("maxX", {}).get("isAuto", True):
        return math.inf
    own = [float(v) for r, v in enumerate(x) if v is not None and math.isfinite(v)
           and any(r < len(c) and c[r] is not None for c in columns)]
    return max(own) + 1e-9 * max(abs(max(own)), 1e-300) if own else math.inf


def band_level(params: dict) -> float | None:
    """The level of the curve's confidence band when the analysis draws one."""
    b = (params.get("graph") or {}).get("curveBands") or {}
    return b.get("level", 95.0) if b.get("type") == "CONFIDENCE" else None


def curve_table(params: dict, x, columns: list, titles: list[str], fits: list[dict], bands: float | None = None,
                data_format: str = "y_replicates") -> dict:
    """The "Curve" result table: X (a series) and each data set's fitted Y;
    with bands (a confidence level), each Y with the half-width of its
    confidence band (Prism: Y +/- error), from the fit's covariance."""
    eq = params["model"]["equation"]
    names = list(eq["parameters"])
    model = Model(eq["definition"], names)
    lo, hi, n = curve_range(params, eq, x)
    grid = np.linspace(lo, hi, n)
    out = []
    for i, fit in enumerate(fits):
        p = np.array([fit["parameters"][nm]["estimate"] for nm in names], float)
        y = np.where(grid <= curve_end(params, x, columns[i]), np.asarray(model(grid, p), float), np.nan)
        band = None
        if bands is not None and fit.get("status") != "PERFECT_FIT":
            subs = columns[i] if data_format in ("y_single", "y_replicates") else columns[i][:1]
            xs, ys, _ = _points(x, subs)
            free = [k for k, nm in enumerate(names) if fit["parameters"][nm].get("status") != "CONSTANT"]

            def jac(at, p=p, free=free):
                j = np.empty((len(at), len(free)))
                for c, k in enumerate(free):
                    h = 1e-7 * max(abs(p[k]), 1e-8)
                    a, b = p.copy(), p.copy()
                    a[k] += h
                    b[k] -= h
                    j[:, c] = (np.asarray(model(at, a), float) - np.asarray(model(at, b), float)) / (2 * h)
                return j

            jd = jac(xs)
            df = len(ys) - len(free)
            ss = float(((ys - np.asarray(model(xs, p), float)) ** 2).sum())
            cov = inv_jtj(jd) * ss / df
            jg = jac(grid)
            se = np.sqrt(np.einsum("ij,jk,ik->i", jg, cov, jg))
            band = stats.t.ppf(1 - (1 - bands / 100) / 2, df) * se
        out.append((y, band))
    rows = []
    for k, xv in enumerate(grid):
        row = [float(xv)]
        for y, band in out:
            row.append(float(y[k]) if math.isfinite(y[k]) else None)
            if band is not None:
                row += [float(band[k]), float(band[k])] if math.isfinite(y[k]) else [None, None]
        rows.append(row)
    head = ["X"]
    for t, (_, band) in zip(titles, out, strict=False):
        head += [t] if band is None else [t, f"{t} (+)", f"{t} (-)"]
    return {"columns": head, "rows": rows, "row_titles": None}
