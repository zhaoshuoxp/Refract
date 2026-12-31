"""Correlation (Prism: CORRELATION) and simple linear regression
(SIMPLE_LINEAR_REGRESSION) for XY tables, with Prism's result keys.
Names and layout from a Prism-made sample (corpus/manual/batch2_samples.prism).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ._scipy import stats
from .numeric import centered, no_spread
from .two_sample import reference

SPEARMAN_CI_MIN_N = 11


def _p(value: float, alpha: float = 0.05) -> dict:
    return {"value": float(value), "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


def _pairs(x, y):
    pr = [(a, b) for a, b in zip(x, y, strict=False)
          if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
    return np.array([p[0] for p in pr], float), np.array([p[1] for p in pr], float)


def pearson(x, y, level: float = 95.0, alpha: float = 0.05) -> dict:
    a, b = _pairs(x, y)
    n = len(a)
    _enough(n, a, b)
    # about a value of each variable: a large baseline stays out of the cross products (H12, E-audit6)
    r = _clamped(float(np.corrcoef(centered(a), centered(b))[0, 1]))
    if abs(r) < 1:
        p = 2 * stats.t.sf(abs(r * math.sqrt((n - 2) / (1 - r * r))), n - 2)
    else:  # every point on one line
        p = 0.0
    if n > 3 and abs(r) < 1:
        z = math.atanh(r)
        zc = stats.norm.ppf(1 - (1 - level / 100) / 2) / math.sqrt(n - 3)
        ci = {"lower": math.tanh(z - zc), "upper": math.tanh(z + zc), "level": level}
    elif n > 3:
        ci = {"lower": r, "upper": r, "level": level}
    else:  # Fisher's z has no variance with three points
        ci = {"lower": "undefined", "upper": "undefined", "level": level}
    # every point on one line: Prism's status PERFECT_LINE (XY correlation and correlation matrix, E-audit5)
    return {"status": "VALID" if abs(r) < 1 else "PERFECT_LINE", "n": float(n), "r": r, "r2": r * r, "rCI": ci,
            "pValue": _p(p, alpha)}


def _enough(n: int, a: np.ndarray, b: np.ndarray) -> None:
    """A correlation needs three pairs and values that vary in both columns."""
    if n < 3:
        raise ValueError("correlation needs at least three XY pairs")
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        raise ValueError("correlation is undefined: every value of one data set is the same")


def _clamped(r: float) -> float:
    """A correlation coefficient into [-1, 1]; a coefficient that is not a number is no correlation."""
    if not math.isfinite(r):
        raise ValueError("correlation is undefined: no variation to correlate")
    return max(-1.0, min(1.0, r))


class _Means(list):
    """Row means of replicates (`_row_means`): computed values, whose last bits depend on the order of
    the additions (0.1 + 0.2 and 0.05 + 0.25 average to 0.15000000000000002 and 0.15)."""


def _ranks(v: np.ndarray, computed: bool = False) -> np.ndarray:
    """Average ranks. Entered values are ranked as entered: distinct numbers keep their order however
    close (eight values 1e14 + k/64 rank 1..8, H11, E-audit6). Computed replicate means tie when they
    lie within a few ulps (DERIVED_ULPS) of the first value of their group, as Prism ties means such as
    7.3 and 7.300000000000001 (verified): groups are anchored at their smallest value, so a chain of
    near neighbours never merges values further apart than the tolerance."""
    from .numeric import DERIVED_ULPS

    if not computed:
        return stats.rankdata(v)
    order = np.argsort(v, kind="stable")
    s = v[order]
    ranks = np.empty(len(v))
    start = 0
    for k in range(1, len(s) + 1):
        if k == len(s) or s[k] - s[start] > DERIVED_ULPS * max(abs(s[k]), abs(s[start])):
            ranks[order[start:k]] = (start + k + 1) / 2
            start = k
    return ranks


def spearman(x, y, level: float = 95.0, alpha: float = 0.05) -> dict:
    from .two_sample import _spearman_exact_distribution

    a, b = _pairs(x, y)
    n = len(a)
    _enough(n, a, b)
    ra, rb = _ranks(a, isinstance(x, _Means)), _ranks(b, isinstance(y, _Means))
    if np.ptp(ra) == 0 or np.ptp(rb) == 0:  # means apart only by rounding: every rank tied
        raise ValueError("correlation is undefined: every value of one data set is the same")
    r = _clamped(float(np.corrcoef(ra, rb)[0, 1]))
    t = r * math.sqrt((n - 2) / (1 - r * r)) if abs(r) < 1 else math.inf
    approx = float(2 * stats.t.sf(abs(t), n - 2))
    z = math.atanh(r) if abs(r) < 1 else math.copysign(math.inf, r)
    # Fieller, Hartley & Pearson (1957): Var(atanh r_s) = 1.06 / (n - 3), as Prism
    # no interval for small n (Prism: undefined at n <= 10, defined from n = 11; verified)
    if abs(r) == 1 and n > 3:  # a perfect order: the interval is the point (verified at n = 4)
        ci = {"lower": r, "upper": r, "level": level}
    elif n >= SPEARMAN_CI_MIN_N:
        zc = stats.norm.ppf(1 - (1 - level / 100) / 2) * math.sqrt(1.06 / (n - 3))
        ci = {"lower": math.tanh(z - zc), "upper": math.tanh(z + zc), "level": level}
    else:
        ci = {"lower": "undefined", "upper": "undefined", "level": level}
    out = {"status": "VALID", "n": float(n), "r": r, "rCI": ci}
    exact = None
    if n <= 17:  # exact permutation P (two-sided), as the batch-1 pairing test
        dist, scale = _spearman_exact_distribution(ra, rb)
        s_obs = round(float(((ra - rb) ** 2).sum()) * scale)
        # two-sided: |S - E S| at least as large as observed (equals twice the
        # smaller tail without ties; with ties the distribution is skewed; verified)
        sv = np.arange(len(dist))
        mu = float((dist * sv).sum())
        exact = float(min(1.0, dist[np.abs(sv - mu) >= abs(s_obs - mu) - 1e-9].sum()))
    out["pValue"] = _p(exact if exact is not None else approx, alpha)
    out["pValueExact"] = _p(exact, alpha) if exact is not None else {"value": "undefined", "level": alpha,
                                                                    "isSignificant": False, "state": "P_VALUE_EQUAL"}
    out["pValueApproximate"] = _p(approx, alpha)
    return out


def _row_means(subs):
    """Replicates are averaged per row before correlating (verified)."""
    if not subs or not isinstance(subs[0], (list, tuple)):
        return subs
    out = []
    for r in range(max(len(s) for s in subs)):
        v = [s[r] for s in subs if r < len(s) and s[r] is not None and math.isfinite(s[r])]
        out.append(float(np.mean(v)) if v else None)
    return _Means(out) if len(subs) > 1 else out  # one subcolumn: the values as entered


def _ok(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


# "Only complete rows" with X correlated with each Y: Prism 11.1 stores the option but ignores it (probe,
# 2026-12-15: Y data sets of 6 and 5 pairs keep n = 6 and 5, every value as without the option).
# Set True to keep only rows where X and every analysed Y have a value (_complete_rows).
XY_EACH_Y_COMPLETE_ROWS = False


def _complete_rows(x, ys: list) -> tuple[list, list]:
    """'Only complete rows' for X with each Y: keep the rows where X and every analysed Y data set have a
    value (applied only when XY_EACH_Y_COMPLETE_ROWS)."""
    rows = max([len(x), *(len(y) for y in ys)], default=0)
    x = (list(x) + [None] * rows)[:rows]
    ys = [(list(y) + [None] * rows)[:rows] for y in ys]
    keep = [_ok(x[r]) and all(_ok(y[r]) for y in ys) for r in range(rows)]
    return [v if keep[r] else None for r, v in enumerate(x)], ys


def _one_tailed(v: dict, alpha: float) -> None:
    """One-tailed P values: half the two-tailed ones, as the correlation matrix (verified against Prism)."""
    for key in ("pValue", "pValueExact", "pValueApproximate"):
        if isinstance(v.get(key, {}).get("value"), float):
            v[key] = _p(v[key]["value"] / 2, alpha)


def correlation(params: dict, x, ys: list, titles: list[str]) -> dict:
    """ys: per Y data set either a list of values or [subcolumn][row]."""
    ys = [_row_means(y) for y in ys]
    design = params.get("experimentalDesign", "PARAMETRIC")
    opt = params.get("options", {})
    level = opt.get("confidenceLevel", 95.0)
    alpha = 1 - level / 100
    one_tail = opt.get("pValueTailType") == "P_VALUE_ONE_TAILED"
    if opt.get("excludeIncompleteRows") and XY_EACH_Y_COMPLETE_ROWS:
        means = [isinstance(y, _Means) for y in ys]
        x, ys = _complete_rows(x, ys)
        ys = [_Means(y) if m else y for y, m in zip(ys, means, strict=True)]
    fn = pearson if design == "PARAMETRIC" else spearman
    key = "pearsonTestModel" if design == "PARAMETRIC" else "spearmanTestModel"
    inner, warning = {}, []
    for i, y in enumerate(ys):
        n = len(_pairs(x, y)[0])
        if n < 3:  # this data set only, with a warning for the analysis (verified with two pairs)
            value = {"status": "TOO_FEW_POINTS", "n": float(n)}
            warning = ["INVALID_INDIVIDUAL_CORRELATIONS"]
        else:
            value = fn(x, y, level, alpha)
            if one_tail:
                _one_tailed(value, alpha)
        inner[f"col{i}"] = {"id": {"col": {"title": titles[i], "idx": i}}, "value": value}
    if any(isinstance(y, _Means) for y in ys):  # replicates averaged per row (Prism 11.1, E-audit6)
        warning = [*warning, "MEAN_VALUES_ANALYZED"]
    return {"status": {"error": "VALID", "warning": warning},
            key: {"x": {"id": {"col": {"idx": -1}}, "value": inner}}}


def _inverse(yv, ym, slope, tc, syx, sxx, m, c0, level):
    """X where the line equals yv, with the Fieller (inverse prediction) set
    {x: (yv - a - b x)^2 <= t^2 s^2 (c0 + (x - m)^2 / Sxx)}: c0 = 1/n, m = mean X
    for an ordinary fit, c0 = 0, m = x0 for a line through a fixed point; ym: the
    line's value at m. The quadratic is formed in u = x - m and its roots translated
    back, so the interval moves with X exactly (no cancellation of a large X offset,
    fourth external review H04).
    When the slope is not significant the set is two half-lines; Prism
    reports the one holding the estimate (e.g. [13.9, +inf)). A slope of exactly 0
    never reaches yv: estimate and interval undefined (Prism 11.1, E-audit5)."""
    if slope == 0:
        return "undefined", {"lower": "undefined", "upper": "undefined", "level": level}
    dy = yv - ym
    uv = dy / slope  # the estimate, relative to m
    xv = m + uv
    k = (tc * syx) ** 2
    qa = slope * slope - k / sxx
    qb = -2 * slope * dy
    qc = dy * dy - k * c0
    d = qb * qb - 4 * qa * qc
    if d < 0 or qa == 0:
        return xv, {"lower": "-inf", "upper": "+inf", "level": level}
    sq = math.sqrt(d)
    # the root without cancellation, the other from the product of the roots (qc / qa)
    q = -(qb + math.copysign(sq, qb)) / 2
    roots = [q / qa, qc / q] if q != 0 else [0.0, 0.0]
    r1, r2 = sorted(m + r for r in roots)
    return xv, _beside(xv, r1, r2, qa > 0, level)


def _beside(xv, r1, r2, bounded: bool, level) -> dict:
    """The part of a Fieller set that holds the estimate: between the roots, or a half-line beyond one."""
    if bounded:
        return {"lower": r1, "upper": r2, "level": level}
    if xv >= r2:
        return {"lower": r2, "upper": "+inf", "level": level}
    return {"lower": "-inf", "upper": r1, "level": level}


# Whether the intervals of X of a line forced through a point are Prism's. Its rule is known (22 intervals,
# E-reg), but it subtracts distances from the point from positions on the X axis, so the interval depends on
# where X has its zero (a line forced through the origin gets an X intercept of 0 "between -2.6 and 2.1").
# Refract reports the interval that follows from the slope's, and says in a note what Prism reports.
PRISM_FORCED_X = False


def _forced_inverse(xv, slope, tc, syx, xa, x0, level) -> dict:
    """Prism's interval of X where a line forced through X = x0 has some Y; xv: the estimate."""
    n, u = len(xa), float(np.mean(xa)) - x0
    k = (tc * syx / slope) ** 2
    g = k / float(((xa - x0) ** 2).sum())
    inside = (xv - u) ** 2 / float(((xa - np.mean(xa)) ** 2).sum()) + (1 - g) / n
    if inside < 0 or g == 1:
        return {"lower": "-inf", "upper": "+inf", "level": level}
    half = math.sqrt(k * inside)
    r1, r2 = sorted(((xv - g * u - half) / (1 - g), (xv - g * u + half) / (1 - g)))
    if g > 1 and r1 < xv < r2:
        return {"lower": r1, "upper": r2, "level": level}
    return _beside(xv, r1, r2, g < 1, level)


def runs_count_cdf(runs: int, n1: int, n2: int) -> float:
    """P(R <= runs) for the Wald-Wolfowitz number of runs of n1 + n2 signs."""
    from math import comb

    def ways(r):
        k = r // 2
        if r % 2 == 0:
            return 2 * comb(n1 - 1, k - 1) * comb(n2 - 1, k - 1)
        return comb(n1 - 1, k - 1) * comb(n2 - 1, k) + comb(n1 - 1, k) * comb(n2 - 1, k - 1)

    return sum(ways(r) for r in range(2, runs + 1)) / comb(n1 + n2, n1)


def runs_test(xa, res, alpha=0.05) -> dict:
    """Prism's departure-from-linearity runs test: signs of the residuals in
    X order; one-sided exact P of so few runs. Needs distinct X values
    (otherwise status SAMPLE_HAS_REPLICATES, verified)."""
    if len(set(xa.tolist())) < len(xa):
        return {"status": "SAMPLE_HAS_REPLICATES", "pointsAboveCount": 0, "pointsBelowCount": 0, "runsCount": 0}
    signs = [r > 0 for _, r in sorted(zip(xa.tolist(), res.tolist(), strict=True)) if r != 0]
    above = sum(signs)
    below = len(signs) - above
    runs = 1 + sum(a != b for a, b in itertools.pairwise(signs)) if signs else 0
    p = runs_count_cdf(runs, above, below) if above and below else 1.0
    return {"status": "VALID", "pointsAboveCount": above, "pointsBelowCount": below, "runsCount": runs,
            "pValue": _p(p, alpha), "pValueExact": _p(p, alpha)}


def _points(x, subs, avg):
    xs, ys, skipped = [], [], 0
    for r, xv in enumerate(x):
        vals = [s[r] for s in subs if r < len(s) and s[r] is not None and math.isfinite(s[r])]
        if xv is None:
            continue
        if not avg:
            skipped += len(subs) - len(vals)
        if not vals:
            skipped += 1 if avg else 0
            continue
        if avg:
            xs.append(float(xv))
            ys.append(float(np.mean(vals)))
        else:
            xs.extend([float(xv)] * len(vals))
            ys.extend(vals)
    return np.array(xs), np.array(ys), skipped


def compare_lines(pts: list, alpha: float = 0.05) -> dict:
    """Prism's modelComparisonTests (ANCOVA): equal slopes; when the slopes
    do not differ (P >= alpha), equal intercepts given a common slope. Every
    sum is formed from values centred on a value of the data. Lines that each
    pass through their points exactly leave no residual variance to compare
    with: both tests are null, as Prism stores them (Prism 11.1, E-audit6: two
    perfect lines), never a division by zero (fourth external review H20)."""
    k = len(pts)
    big_n = sum(len(xa) for xa, _ in pts)
    rx = reference(*(xa for xa, _ in pts))
    ry = reference(*(ya for _, ya in pts))
    pts = [(np.asarray(xa, float) - rx, np.asarray(ya, float) - ry) for xa, ya in pts]
    sxx = [float(((xa - xa.mean()) ** 2).sum()) for xa, _ in pts]
    sxy = [float(((xa - xa.mean()) * (ya - ya.mean())).sum()) for xa, ya in pts]
    syy = [float(((ya - ya.mean()) ** 2).sum()) for _, ya in pts]
    df_sep = big_n - 2 * k
    if df_sep < 1 or any(xx == 0 for xx in sxx):
        return {"slopeTest": None, "interceptTest": None}
    ss_sep = sum(max(yy - xy * xy / xx, 0.0) for xx, xy, yy in zip(sxx, sxy, syy, strict=True))
    if ss_sep <= 1e-24 * max(sum(syy), 1e-300):  # no scatter about any line (as linear_regression)
        return {"slopeTest": None, "interceptTest": None}
    b_c = sum(sxy) / sum(sxx)
    ss_c = sum(syy) - sum(sxy) ** 2 / sum(sxx)
    df_c = big_n - k - 1
    f = ((ss_c - ss_sep) / (k - 1)) / (ss_sep / df_sep)
    p = float(stats.f.sf(f, k - 1, df_sep))
    out = {"slopeTest": {"pooledSlope": b_c, "f": f, "dfNumerator": float(k - 1), "dfDenominator": float(df_sep),
                         "pValue": _p(p, alpha)}}
    if p >= alpha:
        xa = np.concatenate([q[0] for q in pts])
        ya = np.concatenate([q[1] for q in pts])
        b1 = float(((xa - xa.mean()) * (ya - ya.mean())).sum() / ((xa - xa.mean()) ** 2).sum())
        a1c = float(ya.mean() - b1 * xa.mean())
        ss_1 = float(((ya - a1c - b1 * xa) ** 2).sum())
        f2 = ((ss_1 - ss_c) / (k - 1)) / (ss_c / df_c)
        out["interceptTest"] = {"pooledIntercept": float(ry + a1c - b1 * rx), "f": f2, "dfNumerator": float(k - 1),
                                "dfDenominator": float(df_c), "pValue": _p(float(stats.f.sf(f2, k - 1, df_c)), alpha)}
    return out


def linear_regression(params: dict, x, y_sets: list, titles: list[str], level: float = 95.0) -> dict:
    """y_sets: per data set, [replicate subcolumn][row] values."""
    calc = params.get("calc", {})
    model_p = params.get("model", {})
    fixed = model_p.get("constrainLineToFixedPoint", False)
    x0 = float(model_p.get("fixedPoint", {}).get("x", 0.0))
    y0f = float(model_p.get("fixedPoint", {}).get("y", 0.0))
    avg = params.get("data", {}).get("handleReplicatesAs", "AVERAGE") == "AVERAGE"
    models, pts, notes = {}, [], []
    for i, subs in enumerate(y_sets):
        xa, ya, skipped = _points(x, subs, avg)
        pts.append((xa, ya))
        n = len(xa)
        if not fixed and n >= 2 and no_spread(xa):
            # every X equal (exactly: 0.1 x 3 has a binary mean of 0.10000000000000002 and so a tiny
            # non-zero sum of squares about it, fourth external review H19): no slope, a vertical line
            models[f"col{i}"] = {"id": {"col": {"title": titles[i], "idx": i}},
                                 "value": _vertical_line(xa, n, skipped, avg, len(subs), level)}
            continue
        if n < (1 if fixed else 2) or (fixed and bool(np.all(xa == x0))):
            raise ValueError(f"linear regression of {titles[i]!r} needs points at two different X values"
                             if not fixed else f"linear regression of {titles[i]!r} needs a point away from the fixed X")
        # every sum from values centred on a value of the data (or the fixed point), which keeps a large
        # baseline of X or Y out of the rounding (E-audit5)
        rx, ry = (x0, y0f) if fixed else (reference(xa), reference(ya))
        xc, yc = xa - rx, ya - ry
        xbc, ybc = float(xc.mean()), float(yc.mean())
        xb = rx + xbc
        if fixed:  # line through (x0, y0): one free parameter
            sxx = float((xc ** 2).sum())
            slope = float((xc * yc).sum() / sxx)
            icpt = y0f - slope * x0
            df = n - 1
            m, c0, ym = x0, 0.0, y0f
            res = yc - slope * xc
        else:
            sxx = float(((xc - xbc) ** 2).sum())
            slope = float(((xc - xbc) * (yc - ybc)).sum() / sxx)
            icpt = float(ry + (ybc - slope * (rx + xbc)))
            df = n - 2
            m, c0, ym = xb, 1 / n, ry + ybc  # the line passes through (mean X, mean Y)
            res = (yc - ybc) - slope * (xc - xbc)
            res = res - res.mean()  # an ordinary fit's residuals sum to 0
        ss = float(res @ res)
        sst = float(((yc - ybc) ** 2).sum())
        # no scatter about the line, relative to the scatter of Y about the centre (independent of a baseline)
        if df < 1 or ss <= 1e-24 * max(float((yc ** 2).sum()) if fixed else sst, 1e-300):
            # no scatter about the line (or as many parameters as points): the line, without SE, interval or test
            models[f"col{i}"] = {"id": {"col": {"title": titles[i], "idx": i}},
                                 "value": _perfect_line(slope, icpt, df, fixed, n, skipped, avg, len(subs), level)}
            continue
        syx = math.sqrt(ss / df)
        se_s = syx / math.sqrt(sxx)
        se_i = syx * math.sqrt(c0 + m * m / sxx)
        tc = stats.t.ppf(1 - (1 - level / 100) / 2, df)
        f = (slope / se_s) ** 2

        xi, xci = _inverse(0.0, ym, slope, tc, syx, sxx, m, c0, level)
        def of_x(name, xv, ci, i=i, slope=slope, tc=tc, syx=syx, xa=xa):
            """The interval of an X found from the line, in Prism's way or with a note of it."""
            if not fixed or slope == 0 or no_spread(xa):
                return ci
            theirs = _forced_inverse(xv, slope, tc, syx, xa, x0, level)
            if PRISM_FORCED_X:
                return theirs
            low, high = (v if isinstance(v, str) else f"{v:.4g}" for v in (theirs["lower"], theirs["upper"]))
            notes.append(f"{titles[i]}: the interval of the {name} follows from that of the slope. Prism reports {low} to {high}, "
                         "from a formula that depends on where X has its zero.")
            return ci

        parameters = {
            "Slope": {"estimate": slope, "se": se_s, "ci": {"lower": slope - tc * se_s, "upper": slope + tc * se_s, "level": level},
                      "significanceTest": {"status": "VALID", "f": f, "dfNumerator": 1.0, "dfDenominator": float(df),
                                           "pValue": _p(stats.f.sf(f, 1, df))}},
            "Y-intercept": {"estimate": icpt, "se": se_i, "ci": {"lower": icpt - tc * se_i, "upper": icpt + tc * se_i, "level": level}},
            "X-intercept": {"estimate": xi, "se": "undefined", "ci": of_x("X intercept", xi, xci)},
        }
        y0 = calc.get("xCI", {}).get("y", 0.0)
        if calc.get("xCI", {}).get("enabled", True) and y0 != 0:
            xv, xvci = _inverse(y0, ym, slope, tc, syx, sxx, m, c0, level)
            parameters["X value when Y"] = {"name": f"X when Y={y0:g}", "estimate": xv, "se": "undefined",
                                             "ci": of_x(f"X where Y = {y0:g}", xv, xvci)}
        xq = calc.get("yCI", {}).get("x", 0.0)
        if calc.get("yCI", {}).get("enabled", True) and xq != 0:
            yv = icpt + slope * xq
            se_y = syx * math.sqrt(c0 + (xq - m) ** 2 / sxx)
            parameters["Y value when X"] = {"name": f"Y when X={xq:g}", "estimate": yv, "se": se_y,
                                            "ci": {"lower": yv - tc * se_y, "upper": yv + tc * se_y, "level": level}}
        value = {
            "model": {"status": "COMPLETED", "equation": (f"Y = {icpt:#.4g}" if slope == 0 else  # Prism: "Y = 1.800"
                                                          f"Y = {slope:.4g}*X {'-' if icpt < 0 else '+'} {abs(icpt):.4g}"),
                      "parameters": parameters,
                      "goodnessOfFit": {"df": float(df), "lfv": ss, "r2": "undefined" if fixed else 1 - ss / sst, "syx": syx}}}
        if calc.get("departureFromLinearityTest"):
            if avg or len(subs) == 1:
                value["runsTest"] = runs_test(xa, res)
            else:  # each replicate a point: Prism tests the scatter of the replicates instead (E-options-prism)
                from .interpolation import replicates_test

                value["replicatesTest"] = replicates_test(xa, ya, ya - res, 1 if fixed else 2)
        value["dataSummary"] = {"xValues": float(n + skipped), "yReplicates": 1.0 if avg else float(len(subs)),
                                "pointsAnalyzed": float(n), "pointsSkipped": float(skipped)}
        models[f"col{i}"] = {"id": {"col": {"title": titles[i], "idx": i}}, "value": value}
    out = {"status": {"error": "VALID", "warning": []}, "models": models}
    if calc.get("modelComparisonTest") and len(pts) > 1 and not fixed:
        out["modelComparisonTests"] = compare_lines(pts)
    if notes:
        out["_notes"] = notes
    if calc.get("interpolation"):
        t = _read_x(models, x, y_sets, titles, avg)
        if t is not None:
            out["_tables"] = {"Interpolated X values": t}
    return out


def _read_x(models: dict, x, y_sets: list, titles: list[str], avg: bool) -> dict | None:
    """The X where each data set's line reaches every Y that has no X of its own, one below the other, each
    Y in its data set's column; empty cells leave no row (verified). Prism gives no interval here."""
    rows = []
    for i, subs in enumerate(y_sets):
        pars = models[f"col{i}"]["value"]["model"].get("parameters") or {}
        slope, icpt = ((pars.get(k) or {}).get("estimate") for k in ("Slope", "Y-intercept"))
        for r in range(max((len(s) for s in subs), default=0)):
            if x is not None and r < len(x) and x[r] is not None and math.isfinite(x[r]):
                continue
            ys = [float(s[r]) for s in subs if r < len(s) and s[r] is not None and math.isfinite(s[r])]
            for y in [float(np.mean(ys))] if avg and ys else ys:
                there = isinstance(slope, float) and isinstance(icpt, float) and slope != 0
                row: list = [(y - icpt) / slope if there else None, *([None] * len(titles))]
                row[1 + i] = y
                rows.append(row)
    return {"columns": ["X", *(f"{t}(Entered)" for t in titles)], "rows": rows, "row_titles": None} if rows else None


def _perfect_line(slope, icpt, df, fixed, n, skipped, avg, n_subs, level) -> dict:
    """The result for points that lie exactly on the line: estimates only
    (as a nonlinear fit's PERFECT_FIT)."""
    u = "undefined"
    none = {"lower": u, "upper": u, "level": level}
    parameters = {"Slope": {"estimate": slope, "se": u, "ci": dict(none), "significanceTest": {"status": "INVALID"}},
                  "Y-intercept": {"estimate": icpt, "se": u, "ci": dict(none)},
                  "X-intercept": {"estimate": -icpt / slope if slope else u, "se": u, "ci": dict(none)}}
    return {"model": {"status": "PERFECT_FIT",
                      "equation": f"Y = {slope:.4g}*X {'-' if icpt < 0 else '+'} {abs(icpt):.4g}",
                      "parameters": parameters,
                      "goodnessOfFit": {"df": float(df), "lfv": 0.0, "r2": u if fixed else 1.0, "syx": 0.0 if df >= 1 else u}},
            "dataSummary": {"xValues": float(n + skipped), "yReplicates": 1.0 if avg else float(n_subs),
                            "pointsAnalyzed": float(n), "pointsSkipped": float(skipped)}}


def _vertical_line(xa, n, skipped, avg, n_subs, level) -> dict:
    """Points that all share one X: Prism's VERTICAL_LINE (Prism 11.1, E-audit6: X = 0.1 x 3), the line
    X = that value, with no slope or Y intercept; the X intercept is the (mean) X."""
    u = "undefined"
    none = {"lower": u, "upper": u, "level": level}
    xm = float(np.mean(xa))
    df = n - 2
    parameters = {"Slope": {"estimate": u, "se": u, "ci": dict(none), "significanceTest": {"status": "INVALID"}},
                  "Y-intercept": {"estimate": u, "se": u, "ci": dict(none)},
                  "X-intercept": {"estimate": xm, "se": u, "ci": dict(none)}}
    return {"model": {"status": "VERTICAL_LINE", "equation": f"X = {xm:#.4g}", "parameters": parameters,
                      "goodnessOfFit": {"df": float(df), "lfv": 0.0, "r2": 1.0, "syx": 0.0 if df >= 1 else u}},
            "dataSummary": {"xValues": float(n + skipped), "yReplicates": 1.0 if avg else float(n_subs),
                            "pointsAnalyzed": float(n), "pointsSkipped": float(skipped)}}


def _ci_text(ci: dict) -> str:
    lo, hi = ci.get("lower"), ci.get("upper")
    if not isinstance(lo, float) or not isinstance(hi, float):
        return ""
    return f"{lo:#.4g} to {hi:#.4g}"  # four significant digits, trailing zeros kept (as Prism)


def correlation_matrix(params: dict, ys: list, titles: list[str]) -> dict:
    """Correlation of every pair of data sets (Prism: CORRELATION of a column
    or Multiple-variables table): results nested per pair (i <= j), and the
    matrices of r, P values, sample size and confidence intervals."""
    ys = [_row_means(y) for y in ys]
    design = params.get("experimentalDesign", "PARAMETRIC")
    opt = params.get("options", {})
    level = opt.get("confidenceLevel", 95.0)
    alpha = 1 - level / 100
    one_tail = opt.get("pValueTailType") == "P_VALUE_ONE_TAILED"
    spear = design != "PARAMETRIC"
    fn = spearman if spear else pearson

    def ok(v):
        return isinstance(v, (int, float)) and math.isfinite(v)

    # a variable without numbers (a categorical one) is left out; the others keep their indices
    idx = [i for i, y in enumerate(ys) if any(ok(v) for v in y)]
    ys, names = [ys[i] for i in idx], [titles[i] for i in idx]
    k = len(ys)
    rows = max((len(y) for y in ys), default=0)
    means = [isinstance(y, _Means) for y in ys]  # replicate means: computed values (_ranks)
    ys = [(list(y) + [None] * rows)[:rows] for y in ys]

    key = "spearmanTestModel" if spear else "pearsonTestModel"
    if opt.get("excludeIncompleteRows"):  # only the rows where every variable has a value
        keep = [all(ok(y[r]) for y in ys) for r in range(rows)]
        ys = [[v if keep[r] else None for r, v in enumerate(y)] for y in ys]
        if k and not any(keep):  # no complete row: no correlation at all (Prism 11.1, E-audit5)
            return {"status": {"error": "VALID", "warning": []}, key: {}, "_tables": {}}
    ys = [_Means(y) if m else y for y, m in zip(ys, means, strict=True)]
    res = [[None] * k for _ in range(k)]
    warning = []
    for i in range(k):
        for j in range(i, k):
            n_pairs = len(_pairs(ys[i], ys[j])[0])
            if n_pairs < 3:  # a variable or pair with fewer than three values (Prism 11.1, E-audit5)
                v = {"status": "TOO_FEW_POINTS", "n": float(n_pairs)}
                warning = ["INVALID_INDIVIDUAL_CORRELATIONS"]
            elif i == j:
                n = float(n_pairs)
                p0 = _p(0.0, alpha)
                v = {"status": "PERFECT_LINE", "n": n, "r": 1.0}
                if not spear:
                    v["r2"] = 1.0
                v["rCI"] = {"lower": 1.0, "upper": 1.0, "level": level}
                v["pValue"] = p0
                if spear:
                    v["pValueExact"], v["pValueApproximate"] = dict(p0), dict(p0)
            else:
                try:
                    v = fn(ys[i], ys[j], level, alpha)
                except ValueError:  # a constant variable: this pair only
                    u = {"value": "undefined", "level": alpha, "isSignificant": False, "state": "P_VALUE_EQUAL"}
                    v = {"status": "INVALID", "n": float(len(_pairs(ys[i], ys[j])[0])), "r": "undefined",
                         "rCI": {"lower": "undefined", "upper": "undefined", "level": level}, "pValue": u}
                if one_tail:
                    _one_tailed(v, alpha)
            res[i][j] = res[j][i] = v

    def ident(i):
        return {"col": {"title": names[i], "idx": idx[i]}}

    out = {key: {f"col{idx[i]}": {"id": ident(i), "value": {f"col{idx[j]}": {"id": ident(j), "value": res[i][j]}
                                                       for j in range(i, k)}} for i in range(k)}}

    def matrix(cell):
        return {"columns": list(names), "row_titles": list(names),
                "rows": [[cell(i, j) for j in range(k)] for i in range(k)]}

    def num(v):
        return v if isinstance(v, (int, float)) else None

    tables = {"Spearman r" if spear else "Pearson r": matrix(lambda i, j: num(res[i][j].get("r"))),
              "P values": matrix(lambda i, j: None if i == j else num(res[i][j].get("pValue", {}).get("value")))}
    if spear:
        tables["P value type"] = matrix(lambda i, j: "" if i == j else (
            "Exact" if isinstance(res[i][j].get("pValueExact", {}).get("value"), float) else "Approximate"))
    tables["Sample size"] = matrix(lambda i, j: res[i][j]["n"])
    tables["Confidence interval of rs" if spear else "Confidence interval of r"] = \
        matrix(lambda i, j: "" if i == j else _ci_text(res[i][j].get("rCI", {})))
    return {"status": {"error": "VALID", "warning": warning}, **out, "_tables": tables}
