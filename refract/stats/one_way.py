"""One-way ANOVA family (Prism: ONE_WAY_ANOVA), with Prism's result keys.

experimentalDesign: ORDINARY_ANOVA, BROWN_FORSYTHE_ANOVA (Brown-Forsythe and
Welch), KRUSKAL_WALLIS_TEST, REPEATED_MEASURES_ANOVA (GLM, Geisser-Greenhouse),
FRIEDMAN_TEST. Groups are lists of values (None/NaN = missing). Repeated
measures designs take the groups as columns of a subjects x levels table.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ._scipy import stats
from .numeric import Summary, no_spread, no_spread_derived, reference, stored


def _p(value: float, alpha: float) -> dict:
    """A P value block; a P that cannot be had (NaN) is "undefined" and never significant."""
    v = float(value)
    if math.isnan(v):
        return {"value": "undefined", "level": alpha, "isSignificant": False, "state": "P_VALUE_EQUAL"}
    return {"value": v, "level": alpha, "isSignificant": bool(v < alpha), "state": "P_VALUE_EQUAL"}


def f_test(ms_num: float, ms_den: float, d1: float, d2: float, alpha: float) -> dict:
    """An F test as Prism stores it when a mean square is 0 (E-audit6): only the denominator 0 -> F
    "+inf" (P = 0 for finite df), both 0 -> F "undefined" with an undefined P; df that cannot be had
    (no Geisser-Greenhouse epsilon) -> "+inf" with an undefined P."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f = float(np.float64(ms_num) / np.float64(ms_den))
    dfs_ok = math.isfinite(d1) and math.isfinite(d2)
    p = stats.f.sf(f, d1, d2) if dfs_ok and not math.isnan(f) else math.nan
    return {"status": "VALID", "f": stored(f), "dfNumerator": float(d1) if dfs_ok else "+inf",
            "dfDenominator": float(d2) if dfs_ok else "+inf", "pValue": _p(p, alpha)}


def clean_groups(groups) -> list[np.ndarray]:
    return [np.asarray([v for v in g if v is not None and math.isfinite(v)], dtype=float) for g in groups]


def complete_rows(groups) -> np.ndarray:
    """Subjects x levels matrix of the rows with no missing value."""
    n = max(len(g) for g in groups)
    rows = []
    for r in range(n):
        vals = [g[r] if r < len(g) else None for g in groups]
        if all(v is not None and math.isfinite(v) for v in vals):
            rows.append(vals)
    return np.asarray(rows, dtype=float)


# ------------------------------------------------------------------ ordinary
def levene_median(g: list[np.ndarray], alpha: float) -> dict:
    """Brown-Forsythe test of equal variances (Levene's test about the medians): a one-way ANOVA of the
    absolute deviations z = |x - median|. Deviations that vary between the groups but not within any
    of them: F = +inf, P = 0 (Prism 11.1, E-audit6); deviations that vary nowhere (0/0): no test,
    status UNDEFINED (Prism stores F = 1, P = 0.391 there, the same value it gives an ordinary ANOVA of
    identical means; neither is a defined statistic, see KNOWN_FIELDS in tools/audit_parity.py)."""
    k, big_n = len(g), sum(len(x) for x in g)
    if any(len(x) < 2 for x in g):
        # a group of one value has no deviation to compare: Prism 11.1 stores the status UNKNOWN (a
        # constant group of three is tested; probe set k, ow_one_value / ow_const_group)
        return {"status": "UNKNOWN"}
    z = [np.abs(x - np.median(x)) for x in g]
    scale = max(float(np.abs(x).max(initial=0.0)) for x in g)  # the operands of the deviations
    within_zero = all(no_spread_derived(zi, scale) for zi in z)
    zbar = np.array([zi.mean() for zi in z])
    between_zero = no_spread_derived(zbar, scale)
    df_b, df_w = float(k - 1), float(big_n - k)
    if within_zero and between_zero:
        return {"status": "UNDEFINED"}
    if within_zero:
        return f_test(1.0, 0.0, df_b, df_w, alpha)
    r = stats.levene(*g, center="median")
    return {"status": "VALID", "f": float(r.statistic), "dfNumerator": df_b, "dfDenominator": df_w,
            "pValue": _p(r.pvalue, alpha)}


def ordinary(groups, alpha: float = 0.05) -> dict:
    g = clean_groups(groups)
    if all(no_spread(x) for x in g):
        # no residual variance (every group's values identical, 0.1 x 3 too: exact comparisons, translation
        # invariant): Prism 11.1 reports the model's status only, no ANOVA table, test or post test (E-audit5)
        return {"ordinaryAnovaModel": {"status": "VALID"}}
    ref = reference(*g)
    g = [x - ref for x in g]  # sums of squares about a value of the data: no baseline in their rounding
    allv = np.concatenate(g)
    k, n = len(g), len(allv)
    gm = allv.mean()
    ss_b = float(sum(len(x) * (x.mean() - gm) ** 2 for x in g))
    ss_w = float(sum(((x - x.mean()) ** 2).sum() for x in g))
    ss_t = float(((allv - gm) ** 2).sum())
    df_b, df_w = k - 1, n - k
    ms_b, ms_w = ss_b / df_b, ss_w / df_w
    f = ms_b / ms_w
    # Brown-Forsythe (median-centred Levene) and Bartlett tests for equal SDs; Prism reports Bartlett only
    # when every group has at least 4 values, and not with a group without spread (log 0: SD_ZERO, E-audit6)
    if min(len(x) for x in g) < 4:
        bartlett = {"status": "TOO_FEW_POINTS"}
    elif any(no_spread(x) for x in g):
        bartlett = {"status": "SD_ZERO"}
    else:
        bt = stats.bartlett(*g)
        bartlett = {"status": "VALID", "statistic": float(bt.statistic), "pValue": _p(bt.pvalue, alpha)}
    return {"ordinaryAnovaModel": {
        "status": "VALID",
        "anovaTable": {
            "colFactor": {"ss": ss_b, "df": float(df_b), "ms": ms_b, "r2": ss_b / ss_t,
                          "fTest": {"status": "VALID", "f": f, "dfNumerator": float(df_b), "dfDenominator": float(df_w),
                                    "pValue": _p(stats.f.sf(f, df_b, df_w), alpha)}},
            "residual": {"ss": ss_w, "df": float(df_w), "ms": ms_w},
            "total": {"ss": ss_t, "df": float(n - 1)}},
        "brownForsytheTest": levene_median(g, alpha),
        "bartlettTest": bartlett,
        "dataSummary": {"levelCount": k, "pointCount": n}}}


def brown_forsythe_welch(groups, alpha: float = 0.05) -> dict:
    """Brown-Forsythe and Welch ANOVA. Groups without spread are found by exact comparison (0.1 x 3 is
    constant although its computed variance is not exactly 0) before any variance is used as a weight
    (Prism 11.1, E-audit6): every group constant -> the model's status only, no test (as the ordinary
    ANOVA); some groups constant -> Brown-Forsythe F* as usual (its weights stay defined), Welch SD_ZERO
    (its weights n/var are not). Means and variances are formed about a value of the data, so a large
    common baseline never enters their rounding (H12)."""
    g = clean_groups(groups)
    k = len(g)
    flat = [no_spread(x) for x in g]
    if all(flat):
        return {"brownForsytheAnovaModel": {"status": "VALID"}}
    ref = reference(*g)
    g = [x - ref for x in g]
    n = np.array([len(x) for x in g], float)
    m = np.array([x.mean() for x in g])
    v = np.array([0.0 if f else x.var(ddof=1) for x, f in zip(g, flat, strict=True)])
    big_n = n.sum()
    gm = (n * m).sum() / big_n
    # Brown-Forsythe F* (Brown & Forsythe 1974)
    num = (n * (m - gm) ** 2).sum()
    den = ((1 - n / big_n) * v).sum()
    f_bf = num / den
    c = (1 - n / big_n) * v / den
    df2_bf = 1 / sum(ci ** 2 / (ni - 1) for ci, ni in zip(c, n, strict=True) if ci)  # a constant group adds 0
    bf = {"status": "VALID", "F": float(f_bf), "dfNumerator": float(k - 1), "dfDenominator": float(df2_bf),
          "pValue": _p(stats.f.sf(f_bf, k - 1, df2_bf), alpha)}
    if any(flat):
        welch = {"status": "SD_ZERO"}
    else:  # Welch W
        w = n / v
        mw = (w * m).sum() / w.sum()
        lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
        w_stat = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k * k - 1) * lam)
        df2_w = (k * k - 1) / (3 * lam)
        welch = {"status": "VALID", "W": float(w_stat), "dfNumerator": float(k - 1), "dfDenominator": float(df2_w),
                 "pValue": _p(stats.f.sf(w_stat, k - 1, df2_w), alpha)}
    return {"brownForsytheAnovaModel": {
        "status": "VALID", "anovaBrownForsytheTest": bf, "anovaWelchTest": welch,
        "dataSummary": {"levelCount": k, "pointCount": int(big_n)}}}


# ------------------------------------------------------------- nonparametric
# Prism reports an exact P (and uses it as pValue) when the number of
# equally likely rank arrangements is small enough (ties allowed: the exact
# distribution is conditional on the observed midranks). Probed in Prism 11
# (docs/experiments.md): Kruskal-Wallis exact at 1.63e9 partitions, not at
# 2.02e9; Friedman exact at (k!)^n = 3.7e8, not at 1.63e9.
KW_EXACT_LIMIT = 2e9
FRIEDMAN_EXACT_LIMIT = 1e9


def _kw_partitions(ns) -> int:
    return math.factorial(sum(ns)) // math.prod(math.factorial(n) for n in ns)


def kw_exact_p(g: list[np.ndarray]) -> float:
    """Exact permutation P of the Kruskal-Wallis statistic: P(sum R_i^2/n_i >=
    observed) over all partitions of the pooled (mid)ranks into groups of the
    observed sizes.

    Vectorised DP over the ranks. A state holds (count, doubled rank sum) for
    every group but the largest, whose values are implied; states are packed
    into one int64 (mixed radix). Groups of equal size are exchangeable, so
    their digits are kept sorted and a state carries the count of its orbit."""
    allv = np.concatenate(g)
    r2 = np.rint(2 * stats.rankdata(allv)).astype(np.int64)  # doubled midranks
    ns = [len(x) for x in g]
    lcm = math.lcm(*ns)
    off = np.cumsum([0] + ns)
    observed = sum(int(r2[off[i]:off[i + 1]].sum()) ** 2 * (lcm // ns[i]) for i in range(len(ns)))
    sizes = sorted(ns)
    n_last, ex = sizes[-1], sizes[:-1]
    m = len(ex)
    desc = np.sort(r2)[::-1]
    rs = [int(desc[:n].sum()) + 1 for n in ex]                # sum radix per group
    rad = [(n + 1) * q for n, q in zip(ex, rs, strict=True)]  # digit radix
    place = [1]
    for q in rad[:-1]:
        place.append(place[-1] * q)
    if place[-1] * rad[-1] >= 2 ** 62:
        raise OverflowError("state space too large to pack")
    place_a, rad_a = np.array(place, dtype=np.int64), np.array(rad, dtype=np.int64)
    blocks = []
    i = 0
    while i < m:
        j = i
        while j < m and ex[j] == ex[i]:
            j += 1
        if j - i > 1:
            blocks.append((i, j))
        i = j
    codes = np.zeros(1, np.int64)
    cnt = np.ones(1)
    for step, r in enumerate(np.sort(r2).tolist()):
        digits = (codes[:, None] // place_a) % rad_a
        c = digits // np.array(rs, dtype=np.int64)
        parts_c, parts_n = [], []
        keep = (step - c.sum(axis=1)) < n_last  # rank goes to the implied group
        parts_c.append(codes[keep])
        parts_n.append(cnt[keep])
        for i in range(m):
            ok = c[:, i] < ex[i]
            parts_c.append(codes[ok] + (rs[i] + r) * place[i])
            parts_n.append(cnt[ok])
        codes = np.concatenate(parts_c)
        cnt = np.concatenate(parts_n)
        if blocks:
            d = (codes[:, None] // place_a) % rad_a
            for a, b in blocks:
                d[:, a:b] = np.sort(d[:, a:b], axis=1)
            codes = d @ place_a
        codes, inv = np.unique(codes, return_inverse=True)
        cnt = np.bincount(inv, weights=cnt)
    digits = (codes[:, None] // place_a) % rad_a
    sums = digits % np.array(rs, dtype=np.int64)
    last = int(r2.sum()) - sums.sum(axis=1)
    stat = (sums ** 2 * np.array([lcm // n for n in ex], dtype=np.int64)).sum(axis=1) + last ** 2 * (lcm // n_last)
    return float(cnt[stat >= observed].sum() / cnt.sum())


def kruskal_wallis(groups, alpha: float = 0.05) -> dict:
    g = clean_groups(groups)
    if no_spread(np.concatenate(g)):  # every value tied (H = 0/0): the model's status only (Prism 11.1, E-audit6)
        return {"kruskalWallisTestModel": {"status": "VALID"}}
    h, p = stats.kruskal(*g)
    t = {"status": "VALID", "statistic": float(h), "levelCount": len(g), "pValue": _p(p, alpha)}
    if _kw_partitions([len(x) for x in g]) <= KW_EXACT_LIMIT:
        exact = kw_exact_p(g)
        t["pValue"] = _p(exact, alpha)
        t["pValueExact"] = _p(exact, alpha)
    else:
        t["pValueExact"] = {"value": "undefined", "level": alpha, "isSignificant": False, "state": "P_VALUE_EQUAL"}
    t["pValueApproximate"] = _p(p, alpha)
    return {"kruskalWallisTestModel": {
        "status": "VALID", "kruskalWallisTest": t,
        "dataSummary": {"levelCount": len(g), "pointCount": int(sum(len(x) for x in g))}}}


def friedman_exact_p(x: np.ndarray) -> float:
    """Exact P(sum_j R_j^2 >= observed) when each row's (mid)ranks are
    arranged uniformly over their distinct orderings. Columns are
    exchangeable, so rank-sum vectors are kept sorted (orbit totals)."""
    r2 = np.rint(2 * np.apply_along_axis(stats.rankdata, 1, x)).astype(np.int64)
    observed = int((r2.sum(axis=0) ** 2).sum())
    rows = r2.tolist()
    # the first row: every arrangement gives the same sorted vector, so its arrangements are
    # only counted (k! tuples need not be listed, which matters for one row of many columns)
    first = math.factorial(len(rows[0]))
    for c in np.unique(rows[0], return_counts=True)[1].tolist():
        first //= math.factorial(c)
    dist: dict[tuple, int] = {tuple(sorted(rows[0])): first}
    total = first
    for row in rows[1:]:
        arrs = set(itertools.permutations(row))
        total *= len(arrs)
        nxt: dict[tuple, int] = {}
        for st, c in dist.items():
            for a in arrs:
                key = tuple(sorted(u + v for u, v in zip(st, a, strict=True)))
                nxt[key] = nxt.get(key, 0) + c
        dist = nxt
    hit = sum(c for st, c in dist.items() if sum(v * v for v in st) >= observed)
    return hit / total


def friedman(groups, alpha: float = 0.05) -> dict:
    """Friedman test, tie-corrected. Every row tied: the corrected variance is 0, so the statistic and
    its chi-square P are "undefined" (Prism 11.1, E-audit6); the exact P is then 1 (each row has one
    arrangement, the permutation distribution a single point, so it costs nothing to compute), which
    Refract reports at any number of rows. Prism reports it below its enumeration limit, (k!)^n <= 1e9,
    and leaves P "undefined" above it, a P that is known exactly (H28)."""
    x = complete_rows(groups)
    if not len(x):
        raise ValueError("the Friedman test needs rows with a value in every data set; the table has none")
    n, k = x.shape
    if all(no_spread(row) for row in x):
        und = _p(math.nan, alpha)
        exact = _p(1.0, alpha)
        return {"friedmanTestModel": {"status": "VALID", "friedmanTest": {
            "status": "VALID", "statistic": "undefined", "levelCount": k, "pValue": exact,
            "pValueExact": exact, "pValueApproximate": und},
            "dataSummary": {"levelCount": k, "matchedCount": n}}}
    q, p = stats.friedmanchisquare(*x.T)
    model = {"status": "VALID", "statistic": float(q), "levelCount": k, "pValue": _p(p, alpha)}
    if math.factorial(k) ** n <= FRIEDMAN_EXACT_LIMIT:
        exact = friedman_exact_p(x)
        model["pValue"] = _p(exact, alpha)
        model["pValueExact"] = _p(exact, alpha)
    else:
        model["pValueExact"] = {"value": "undefined", "level": alpha, "isSignificant": False, "state": "P_VALUE_EQUAL"}
    model["pValueApproximate"] = _p(p, alpha)
    return {"friedmanTestModel": {"status": "VALID", "friedmanTest": model,
                                  "dataSummary": {"levelCount": k, "matchedCount": n}}}


# ---------------------------------------------------------- repeated measures
def helmert(k: int) -> np.ndarray:
    """(k-1) x k orthonormal contrasts of k levels (each row sums to 0)."""
    h = np.zeros((k - 1, k))
    for i in range(1, k):
        h[i - 1, :i] = 1.0
        h[i - 1, i] = -i
        h[i - 1] /= math.sqrt(i * (i + 1))
    return h


def within_subjects(x: np.ndarray) -> np.ndarray:
    """Each subject's values about its own first value: the subtraction of nearby doubles is exact, so
    a subject-specific baseline (1e8 x subject) never enters the rounding of within-subject sums,
    contrasts or covariances, which do not depend on it (H14)."""
    return x - x[:, :1]


def gg_epsilon(x: np.ndarray) -> float:
    """Greenhouse-Geisser epsilon tr(S)^2 / ((k-1) sum S^2) of the covariance S of orthonormal contrasts
    of the levels (the same as the double-centred covariance matrix, computed without the subjects'
    baselines); NaN when the contrasts do not vary (no residual variation)."""
    k = x.shape[1]
    s = np.atleast_2d(np.cov(within_subjects(x) @ helmert(k).T, rowvar=False))
    den = (k - 1) * float(np.sum(s * s))
    return float(np.trace(s) ** 2 / den) if den > 0 else math.nan


def repeated_measures(groups, alpha: float = 0.05, assume_sphericity: bool = False) -> dict:
    from .numeric import no_spread_derived, reference

    x = complete_rows(groups)
    n, k = x.shape
    xc = x - reference(x)  # between-subject sums about a value of the data: no common baseline in their rounding
    w = within_subjects(x)  # within-subject sums: no subject baseline in their rounding
    gm = xc.mean()
    ss_t = float(((xc - gm) ** 2).sum())
    rm_ = xc.mean(axis=1)
    ss_s = 0.0 if no_spread_derived(rm_, float(np.abs(xc).max(initial=0.0))) else float(k * ((rm_ - gm) ** 2).sum())
    cm = w.mean(axis=0)
    ss_c = 0.0 if no_spread_derived(cm, float(np.abs(w).max(initial=0.0))) else float(n * ((cm - cm.mean()) ** 2).sum())
    resid = w - w.mean(axis=1, keepdims=True) - cm + cm.mean()  # double-centred residuals
    ss_e = float((resid ** 2).sum())
    if no_spread_derived(resid.ravel(), float(np.abs(w).max(initial=0.0))):
        ss_e = 0.0  # the treatment effect is the same in every subject (additive data, H17)
    df_c, df_s, df_e = k - 1, n - 1, (k - 1) * (n - 1)
    ms_c, ms_s, ms_e = ss_c / df_c, ss_s / df_s, ss_e / df_e
    # no residual variation: no epsilon (its covariance is 0), F = +inf with undefined df and P, or
    # "undefined" when the treatments do not differ either (Prism 11.1, E-audit6)
    eps = gg_epsilon(x)
    d1, d2 = (df_c, df_e) if assume_sphericity else (eps * df_c, eps * df_e)
    matching = f_test(ms_s, ms_e, df_s, df_e, alpha)
    col = {"ss": ss_c, "df": float(df_c), "ms": ms_c, "r2": ss_c / (ss_c + ss_e) if ss_c + ss_e > 0 else 0.0,
           "fTest": f_test(ms_c, ms_e, d1, d2, alpha)}
    if not assume_sphericity:
        col["ggEpsilon"] = stored(eps)
    return {"repeatedMeasuresGlmAnovaModel": {
        "status": "VALID",
        "anovaTable": {"colFactor": col,
                       "matchedFactor": {"ss": ss_s, "df": float(df_s), "ms": ms_s,
                                         "r2": ss_s / ss_t if ss_t > 0 else 0.0, "fTest": matching},
                       "residual": {"ss": ss_e, "df": float(df_e), "ms": ms_e},
                       "total": {"ss": ss_t, "df": float(n * k - 1)}},
        "matchingTest": matching,
        "dataSummary": {"levelCount": k, "matchedCount": n, "missingCount": int(max(len(g) for g in groups) - n)}}}


# -------------------------------------------------------------- test for trend
def linear_trend(model: dict, groups, fit: dict | None = None, alpha: float = 0.05) -> dict | None:
    """Test for a linear trend of the means with the order of the columns, 1 unit apart (postTests.type
    LINEAR_TREND_TEST; Prism 11.1, E-anova-posttests). Ordinary and repeated-measures ANOVA only: the
    least-squares slope of the values on the column number, tested against the ANOVA's own residual (never
    corrected for sphericity), and what the columns' sum of squares holds beyond it. fit: the mixed model of
    repeated measures with missing values: the slope over the least-squares means, their covariance, and
    Wald F tests. None when the ANOVA has no residual to test against."""
    if fit is not None:
        m, cov, df = np.asarray(fit["lsm"], float), np.asarray(fit["lscov"], float), float(fit["df"])
        if df <= 0:
            return None
        k = len(m)
        m = m - m[0]
        c = np.arange(k) - (k - 1) / 2
        slope, se = float(c @ m / (c @ c)), math.sqrt(float(c @ cov @ c)) / float(c @ c)
        # the contrasts of the means that a straight line leaves at 0
        basis = np.linalg.svd(np.vstack([np.ones(k), c]))[2][2:]
        rest = basis @ m
        parts = {"linear": {"fTest": f_test((slope / se) ** 2, 1.0, 1.0, df, alpha)},
                 "nonlinear": {"fTest": f_test(float(rest @ np.linalg.solve(basis @ cov @ basis.T, rest)) / (k - 2), 1.0,
                                               float(k - 2), df, alpha)}}
    else:
        table = model.get("anovaTable") or {}
        resid, between = table.get("residual") or {}, table.get("colFactor") or {}
        if not resid.get("ms", 0) > 0:
            return None
        ms, df, ss_b, ss_t = resid["ms"], float(resid["df"]), between["ss"], table["total"]["ss"]
        if all(isinstance(g, Summary) for g in groups):
            mo = _summary_moments(groups)
            n, m = np.array([g.n for g in mo], float), np.array([g.offset for g in mo], float)
        else:
            g = list(complete_rows(groups).T) if "matchedFactor" in table else clean_groups(groups)
            ref = reference(*g)
            n, m = np.array([len(x) for x in g], float), np.array([(x - ref).mean() for x in g])
        k = len(m)
        c = np.arange(k) - (n * np.arange(k)).sum() / n.sum()
        sxx = float((n * c * c).sum())
        slope, se = float((n * c * m).sum() / sxx), math.sqrt(ms / sxx)
        ss_l = slope ** 2 * sxx
        ss_n = max(ss_b - ss_l, 0.0)

        def part(ss, d):
            return {"ss": ss, "df": float(d), "ms": ss / d, "r2Alerting": ss / ss_b if ss_b > 0 else 0.0,
                    "r2effectSize": ss / ss_t, "fTest": f_test(ss / d, ms, float(d), df, alpha)}
        parts = {"linear": part(ss_l, 1), "nonlinear": part(ss_n, k - 2)}
    tc = float(stats.t.ppf(1 - alpha / 2, df))
    return {"slope": slope, "slopeSE": se, "slopeCI": {"lower": slope - tc * se, "upper": slope + tc * se,
                                                      "level": 100 * (1 - alpha)},
            "pValue": _p(2 * stats.t.sf(abs(slope / se), df), alpha), **parts}


# ------------------------------------------------------------- summary data (entered mean, SD and N)
def _summary_moments(groups):
    """Each group's entered moments (numeric.Summary), offsets about the first group's mean."""
    from .numeric import moments, reference

    ref = reference(*groups)
    return [moments(g, ref) for g in groups]


def ordinary_summary(groups, alpha: float = 0.05) -> dict:
    """Ordinary one-way ANOVA of groups entered as mean, SD and N: the sums of squares from those
    sufficient statistics exactly, SS within = sum (n - 1) SD^2 (H09, E-audit6: SD 0.001 at a mean of
    1e14 is kept; Prism 11.1 computes the same). No residual variance (every SD 0, or N 1): the model's
    status only, as `ordinary`."""
    ms = _summary_moments(groups)
    within = [(m.n - 1) * m.var for m in ms if m.n > 1]
    if not any(w > 0 for w in within):
        return {"ordinaryAnovaModel": {"status": "VALID"}}
    k, n = len(ms), sum(m.n for m in ms)
    grand = sum(m.n * m.offset for m in ms) / n
    ss_b = float(sum(m.n * (m.offset - grand) ** 2 for m in ms))
    ss_w = float(sum(within))
    ss_t = ss_b + ss_w
    df_b, df_w = k - 1, n - k
    ms_b, ms_w = ss_b / df_b, ss_w / df_w
    f = ms_b / ms_w
    return {"ordinaryAnovaModel": {
        "status": "VALID",
        "anovaTable": {
            "colFactor": {"ss": ss_b, "df": float(df_b), "ms": ms_b, "r2": ss_b / ss_t,
                          "fTest": {"status": "VALID", "f": f, "dfNumerator": float(df_b), "dfDenominator": float(df_w),
                                    "pValue": _p(stats.f.sf(f, df_b, df_w), alpha)}},
            "residual": {"ss": ss_w, "df": float(df_w), "ms": ms_w},
            "total": {"ss": ss_t, "df": float(n - 1)}},
        "dataSummary": {"levelCount": k, "pointCount": n}}}


def brown_forsythe_welch_summary(groups, alpha: float = 0.05) -> dict:
    """Brown-Forsythe and Welch ANOVA of groups entered as mean, SD and N, from those sufficient
    statistics exactly (H09, E-audit6). A group with one value or SD 0 leaves no variance weight:
    the stand-in values are tested as raw data are (`brown_forsythe_welch`)."""
    ms = _summary_moments(groups)
    if any(m.n < 2 or not m.var > 0 for m in ms):
        return brown_forsythe_welch(groups, alpha)
    k = len(ms)
    n = np.array([m.n for m in ms], float)
    m = np.array([g.offset for g in ms])
    v = np.array([g.var for g in ms])
    big_n = n.sum()
    gm = (n * m).sum() / big_n
    num = (n * (m - gm) ** 2).sum()
    den = ((1 - n / big_n) * v).sum()
    f_bf = num / den
    c = (1 - n / big_n) * v / den
    df2_bf = 1 / (c ** 2 / (n - 1)).sum()
    w = n / v
    mw = (w * m).sum() / w.sum()
    lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    w_stat = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k * k - 1) * lam)
    df2_w = (k * k - 1) / (3 * lam)
    return {"brownForsytheAnovaModel": {
        "status": "VALID",
        "anovaBrownForsytheTest": {"status": "VALID", "F": float(f_bf), "dfNumerator": float(k - 1), "dfDenominator": float(df2_bf),
                                   "pValue": _p(stats.f.sf(f_bf, k - 1, df2_bf), alpha)},
        "anovaWelchTest": {"status": "VALID", "W": float(w_stat), "dfNumerator": float(k - 1), "dfDenominator": float(df2_w),
                           "pValue": _p(stats.f.sf(w_stat, k - 1, df2_w), alpha)},
        "dataSummary": {"levelCount": k, "pointCount": int(big_n)}}}


# designs that summary data allow (inputs.SUMMARY_DESIGNS) -> their summary entry point
SUMMARY = {"ORDINARY_ANOVA": ordinary_summary, "BROWN_FORSYTHE_ANOVA": brown_forsythe_welch_summary}
