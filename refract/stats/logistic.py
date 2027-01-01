"""Simple logistic regression (Prism: SIMPLE_LOGISTIC_REGRESSION) with
Prism's result keys (verified against Prism 11.1: tools/logistic_parity.py).

Maximum likelihood (Newton-Raphson); profile-likelihood intervals for the
coefficients, the odds ratios and X at 50 %; likelihood-ratio tests; Tjur
and Cox-Snell R squared; ROC area of the fitted probabilities.
"""

from __future__ import annotations

import math

import numpy as np

from ._scipy import optimize, special, stats
from .numeric import no_spread, reference


def _p(value: float, alpha: float = 0.05) -> dict:  # alpha = 1 - confidence level / 100
    return {"value": float(value), "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


def _loglik(beta, x, y):
    eta = beta[0] + beta[1] * x
    return float(np.sum(y * eta - np.logaddexp(0, eta)))


WEIGHT_FLOOR = 1e-10


def newton_weights(p):
    """The weights p (1 - p) of a Newton step of a logistic fit, floored: a start far from the optimum
    (a profile of the intercept of X on a large offset, fourth external review H05) can saturate every
    probability at 0 or 1, which would make the Hessian singular although the gradient still points to
    the optimum. The floor only scales such steps (the step halving keeps each one an ascent); at the
    optimum the gradient is 0, so the fit is the same, and its covariance uses the true weights."""
    return np.maximum(p * (1 - p), WEIGHT_FLOOR)


def fit(x, y, fixed: dict | None = None, start=None):
    """ML fit; fixed = {index: value} holds a coefficient (profiles)."""
    b = np.zeros(2) if start is None else np.array(start, float)
    free = [i for i in range(2) if not fixed or i not in fixed]
    if fixed:
        for i, v in fixed.items():
            b[i] = v
    xm = np.column_stack([np.ones_like(x), x])
    for _ in range(200):
        p = special.expit(xm @ b)
        g = xm.T @ (y - p)
        h = (xm * newton_weights(p)[:, None]).T @ xm
        gf, hf = g[free], h[np.ix_(free, free)]
        step = np.linalg.solve(hf, gf)
        b_new = b.copy()
        b_new[free] += step
        while _loglik(b_new, x, y) < _loglik(b, x, y) - 1e-12:  # step halving
            step /= 2
            b_new = b.copy()
            b_new[free] += step
            if np.abs(step).max() < 1e-15:
                break
        b = b_new
        if np.abs(step).max() < 1e-13 * (1 + np.abs(b).max()):
            break
    p = special.expit(xm @ b)
    h = (xm * (p * (1 - p))[:, None]).T @ xm
    return b, _loglik(b, x, y), h


def _profile(x, y, b, ll, j, level, crit=None, se=None):
    """Profile-likelihood interval of coefficient j of the fit b (log-likelihood ll) of design (1, x);
    se: its standard error (the scale of the bracketing steps; from the fit when not given)."""
    crit = crit if crit is not None else stats.chi2.ppf(level / 100, 1)
    target = ll - crit / 2

    def g(v):
        return fit(x, y, {j: v}, start=b)[1] - target

    if se is None:
        se = math.sqrt(np.linalg.inv(fit(x, y)[2])[j, j])
    ends = []
    for sgn in (-1, 1):
        a, step = b[j], se
        bb = a + sgn * step
        for _ in range(60):
            if g(bb) < 0:
                break
            a, step = bb, step * 2
            bb = b[j] + sgn * step
        ends.append(optimize.brentq(g, min(a, bb), max(a, bb), xtol=1e-14, rtol=1e-14))
    return ends[0], ends[1]


def _x50_profile(x, y, b, ll, level, ll0=None):
    """Profile interval of X at 50 % = -b0/b1: reparametrise b0 = -x50 * b1.

    The profile log-likelihood at a candidate v is the maximum over b1 of the
    log-likelihood of logit = b1 (x - v).  b1 = 0 (every probability 0.5) is
    feasible for every v and, as |v| grows, the profile tends to the
    intercept-only log-likelihood: when the slope is not significant the
    region reaches infinity on a side and there is no crossing to find.
    Prism reports such a side as "undefined" (None here; verified on a
    balanced sample with a non-significant slope: both ends undefined).
    Each end is the first crossing from the estimate outward, as Prism reports
    it (verified on Prism 11.1's fit of the third external review's table:
    X = 0..9 with events at 1 and 2 gives lower undefined, upper 3.81544).  The region can be disconnected: when the
    intercept-only log-likelihood ll0 is above the cut, the profile, which
    tends to ll0 on both sides, re-enters the region beyond a finite end, so
    the region is unbounded there although the end is finite.  Returns
    (lower, upper, sides re-entering) with ll0; the caller notes the
    re-entering sides.
    The maximum over b1 is taken from two starts (the estimate and 0) so a
    Newton run that stalls far from the estimate cannot fake a crossing."""
    crit = stats.chi2.ppf(level / 100, 1)
    target = ll - crit / 2
    # in units of about the range of X (a power of 2: no rounding), so that the steps and tolerances
    # below fit whatever the unit of X is
    wide = float(np.ptp(x))
    unit = 2.0 ** math.floor(math.log2(wide)) if wide > 0 else 1.0
    x, b = np.asarray(x) / unit, (float(b[0]), float(b[1]) * unit)
    x50 = -b[0] / b[1]

    def ll1(v, b1):
        return _loglik(np.array([-v * b1, b1]), x, y)

    def newton(v, b1):  # concave in b1: Newton with step halving
        z = x - v
        for _ in range(200):
            pr = special.expit(b1 * z)
            g = float(z @ (y - pr))
            hh = float((z * z) @ (pr * (1 - pr)))
            if not hh > 0:
                break
            step = g / hh
            cur = ll1(v, b1)
            while not ll1(v, b1 + step) >= cur:
                step /= 2
                if abs(step) < 1e-14 * (1 + abs(b1)):  # as good as it gets: only rounding is left
                    return cur
            b1 += step
            if abs(step) < 1e-14 * (1 + abs(b1)):
                break
        return ll1(v, b1)

    def prof(v):  # start from the estimate and from b1 = 0; keep the better optimum
        return max(newton(v, float(b[1])), newton(v, 0.0)) - target

    span = max(abs(x50), 1.0)
    ends = []
    for sgn in (-1, 1):
        a, step = x50, 0.05 * span
        for _ in range(80):
            bb = x50 + sgn * step
            if prof(bb) < 0:
                ends.append(optimize.brentq(prof, min(a, bb), max(a, bb), xtol=1e-13, rtol=1e-13))
                break
            a, step = bb, step * 1.6
        else:
            ends.append(None)  # no crossing: the region is unbounded on this side
    reenter = [side for side, e in zip(("lower", "upper"), ends, strict=True)
               if e is not None and ll0 is not None and ll0 >= target]
    lower, upper = (None if e is None else e * unit for e in ends)
    return lower, upper, reenter


EXP_MAX = math.log(np.finfo(float).max)


def odds(v: float):
    """exp(v) for an odds ratio, or "undefined" when it exceeds the largest double (a coefficient
    such as the intercept of X on an offset of 2000: fourth external review H05). An exp below the
    smallest double is 0.0, as Prism stores it (E-audit6)."""
    return math.exp(v) if v <= EXP_MAX else "undefined"


def roc_area(scores, y):
    """ROC area (Mann-Whitney) and Prism's SE: Hanley & McNeil (1982) with
    Q1, Q2 computed from the data, ties broken at random (verified):
    Q1 = mean over controls of g^2 + g e + e^2 / 3 (g, e: fraction of
    patients above / tied with the control), Q2 likewise over patients."""
    pos, neg = np.asarray(scores)[y == 1], np.asarray(scores)[y == 0]
    return roc_area_groups(pos, neg)


def roc_area_groups(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    n1, n0 = len(pos), len(neg)
    if not (n1 and n0):
        raise ValueError("ROC curve: both the control and the patient values need at least one value")
    gt01 = (pos[None, :] > neg[:, None]).mean(axis=1)
    eq01 = (pos[None, :] == neg[:, None]).mean(axis=1)
    gt10 = (pos[:, None] > neg[None, :]).mean(axis=1)
    eq10 = (pos[:, None] == neg[None, :]).mean(axis=1)
    a = float((gt10 + 0.5 * eq10).mean())
    q1 = float(np.mean(gt01 ** 2 + gt01 * eq01 + eq01 ** 2 / 3))
    q2 = float(np.mean(gt10 ** 2 + gt10 * eq10 + eq10 ** 2 / 3))
    var = (a * (1 - a) + (n1 - 1) * (q1 - a * a) + (n0 - 1) * (q2 - a * a)) / (n1 * n0)
    return a, math.sqrt(max(var, 0.0))


def _mw_p(scores, y) -> float:
    """P of the ROC area: the Mann-Whitney normal approximation (no continuity
    correction, no tie correction) of positives vs negatives (verified)."""
    pos, neg = scores[y == 1], scores[y == 0]
    n1, n0 = len(pos), len(neg)
    r = stats.rankdata(np.concatenate([pos, neg]))
    u = r[:n1].sum() - n1 * (n1 + 1) / 2
    n = n1 + n0
    var = n1 * n0 * (n + 1) / 12  # no tie correction (verified)
    return float(2 * stats.norm.sf(abs(u - n1 * n0 / 2) / math.sqrt(var)))


def _not_converged(level, summary, title: str = "Y", status: str = "INTERRUPTED") -> dict:
    u = "undefined"
    ci = {"lower": u, "upper": u, "level": level}
    pars = {"β0": {"estimate": u, "se": u, "ci": dict(ci)},
            "β1": {"estimate": u, "se": u, "ci": dict(ci), "significanceTest": {"status": "INVALID"}},
            "X when Y=50%": {"estimate": u, "se": u, "ci": dict(ci)}}
    model = {"status": status, "isFitStable": False, "equation": "", "parameters": pars,
             "oddsRatios": {k: {"estimate": u, "ci": dict(ci)} for k in ("β0", "β1")},
             "goodnessOfFit": {"r2TJ": u, "r2CS": u, "deviance": u}}
    value = {"model": model,
             "rocAnalysis": {"status": "INVALID", "area": u, "se": u, "ci": {"lower": u, "upper": u, "level": 95.0},
                             "pValue": {"value": u, "level": 0.05, "isSignificant": False, "state": "P_VALUE_EQUAL"}},
             "hypothesisTests": {"likelihoodRatioTest": {"status": "INVALID"}}, "dataSummary": summary}
    return {"status": {"error": "VALID", "warning": ["NOT_CONVERGED"]},
            "models": {"col0": {"id": {"col": {"title": title, "idx": 0}}, "value": value}}}


def simple_logistic(params: dict, x, y, title: str = "Y") -> dict:
    """title: the outcome data set's name (Prism's id of the model)."""
    opt = params.get("options", {})
    calc = params.get("calc", {})
    level = opt.get("confidenceLevel", 95.0)
    alpha = 1 - level / 100
    pts = [(float(a), float(b)) for a, b in zip(x, y, strict=False)
           if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
    rows_total = sum(1 for v in y if v is not None and math.isfinite(v))  # rows with an outcome (verified)
    bad = sorted({b for _, b in pts if b not in (0.0, 1.0)})
    if bad:  # a 2 would count as two events, a 0.5 as half of one
        raise ValueError("simple logistic regression needs Y values of 0 or 1 (each row one outcome); found "
                         + ", ".join(f"{v:g}" for v in bad[:5]))
    xa = np.array([p[0] for p in pts])
    ya = np.array([p[1] for p in pts])
    n = len(ya)
    k1 = int(ya.sum())
    summary = {"rowsTotal": rows_total, "rowsSkipped": rows_total - n, "rowsAnalyzed": n,
               "outcome1Count": k1, "outcome0Count": n - k1, "parTotal": 2,
               "observationsParRatio": n / 2, "observations1ParRatio": k1 / 2,
               "observations0ParRatio": (n - k1) / 2}
    if n and no_spread(xa):  # one X for every row: no slope to estimate (Prism 11.1: NOT_CONVERGED, E-audit6)
        return _not_converged(level, summary, title, "NOT_CONVERGED")
    x0, x1 = xa[ya == 0], xa[ya == 1]
    if len(x0) == 0 or len(x1) == 0 or x0.max() <= x1.min() or x1.max() <= x0.min():
        # complete separation (Prism: NOT_CONVERGED / INTERRUPTED, verified) or quasi-complete
        # separation (the groups only touch at one X; the slope still runs to infinity, so there is no
        # finite ML estimate either: reported the same way, provisional)
        return _not_converged(level, summary, title)
    # the fit in X relative to a value of the data (x - ref): the same model, its intercept at ref; the
    # slope, the likelihood and every prediction do not depend on an offset added to X (H05)
    ref = reference(xa)
    xc = xa - ref
    bc, ll, hc = fit(xc, ya)
    covc = np.linalg.inv(hc)
    tr = np.array([[1.0, -ref], [0.0, 1.0]])  # (b0, b1) = tr @ (intercept at ref, slope)
    b = tr @ bc
    cov = tr @ covc @ tr.T
    se = np.sqrt(np.diag(cov))
    p0 = ya.mean()
    ll0 = float(n * (p0 * math.log(p0) + (1 - p0) * math.log(1 - p0)))
    g2 = 2 * (ll - ll0)
    # the slope profiled in the centred design; the intercept (at X = 0) in X itself, where the slope
    # is the only free coefficient
    ci = [_profile(xa, ya, b, ll, 0, level, se=float(se[0])), _profile(xc, ya, bc, ll, 1, level, se=float(se[1]))]
    notes, open_ = [], []
    if bc[1] != 0 and math.isfinite(-bc[0] / bc[1]):
        x50c = -bc[0] / bc[1]
        x50 = ref + x50c
        grad = np.array([-1 / bc[1], bc[0] / bc[1] ** 2])
        se50 = float(math.sqrt(grad @ covc @ grad))
        lo50, hi50, reenter = _x50_profile(xc, ya, bc, ll, level, ll0)
        lo50, hi50 = (None if e is None else ref + e for e in (lo50, hi50))
        open_ = [side for side, e in (("lower", lo50), ("upper", hi50)) if e is None]
    else:
        # a slope of 0: every probability is the same, so no X gives 50% (or every X does): no unique
        # value, estimate and SE undefined (Prism 11.1 stores -1.8e308 and an undefined SE, E-audit6)
        x50, se50, lo50, hi50, reenter = "undefined", "undefined", None, None, []
        notes.append("The slope is 0, so no single X gives a probability of 50%: X when Y=50% is undefined.")

    def c(lo, hi):
        return {"lower": "undefined" if lo is None else float(lo), "upper": "undefined" if hi is None else float(hi),
                "level": level}

    def oc(lo, hi):
        return {"lower": odds(lo), "upper": odds(hi), "level": level}

    pars = {"β0": {"estimate": float(b[0]), "se": float(se[0]), "ci": c(*ci[0])},
            "β1": {"estimate": float(b[1]), "se": float(se[1]), "ci": c(*ci[1]),
                   "significanceTest": {"status": "VALID", "statistic": g2, "pValue": _p(stats.chi2.sf(g2, 1), alpha)}},
            "X when Y=50%": {"estimate": x50 if isinstance(x50, str) else float(x50), "se": se50, "ci": c(lo50, hi50)}}
    ors = {k: {"estimate": odds(b[j]), "ci": oc(*ci[j])} for j, k in enumerate(("β0", "β1"))}
    if any(isinstance(v, str) for o in ors.values() for v in (o["estimate"], o["ci"]["lower"], o["ci"]["upper"])):
        notes.append("An odds ratio (or a limit of its interval) is larger than the largest number a computer "
                     "can hold and is shown as undefined; its log, the coefficient, is reported.")
    phat = special.expit(bc[0] + bc[1] * xc)
    gof = {}
    if calc.get("r2TJ", True):
        gof["r2TJ"] = float(phat[ya == 1].mean() - phat[ya == 0].mean())
    if calc.get("r2CS", True):
        gof["r2CS"] = float(1 - math.exp(-g2 / n))
    if calc.get("deviance", True):
        gof["deviance"] = float(-2 * ll)
    model = {"status": "COMPLETED", "isFitStable": True,
             "equation": f"log odds = {b[0]:.4g}{'+' if b[1] >= 0 else ''}{b[1]:.4g}*X",
             "parameters": pars, "oddsRatios": ors, "goodnessOfFit": gof}
    value = {"model": model}
    if calc.get("rocCurve", True):
        a, sa = roc_area(phat, ya)
        z = stats.norm.ppf(1 - (1 - level / 100) / 2)
        value["rocAnalysis"] = {"status": "VALID", "area": a, "se": sa,
                                "ci": {"lower": max(0.0, a - z * sa), "upper": min(1.0, a + z * sa), "level": level},
                                "pValue": _p(_mw_p(phat, ya), alpha)}
    if calc.get("likelihoodRatioTest", True):
        value["hypothesisTests"] = {"likelihoodRatioTest": {"status": "VALID", "statistic": g2,
                                                            "pValue": _p(stats.chi2.sf(g2, 1), alpha)}}
    value["dataSummary"] = summary
    out = {"status": {"error": "VALID", "warning": []},
           "models": {"col0": {"id": {"col": {"title": title, "idx": 0}}, "value": value}}}
    unbounded = (f"unbounded on the {' and '.join(open_)} side (shown as undefined, as Prism reports it)"
                 if open_ else "")
    if reenter:  # Refract's own note (not in Prism's results): the interval is one part of the region
        notes.insert(0, f"The {level:g}% profile-likelihood region of X when Y=50% is disconnected: it "
                        f"continues beyond the {' and '.join(reenter)} limit shown (that limit is the first "
                        "crossing from the estimate, as Prism reports it) and is unbounded on that side, "
                        "because the slope's likelihood-ratio test is not significant at this level."
                        + (f" The interval is also {unbounded}." if unbounded else ""))
    elif unbounded:
        notes.insert(0, f"The {level:g}% profile-likelihood interval of X when Y=50% is {unbounded}.")
    if notes:
        out["_notes"] = notes
    return out
