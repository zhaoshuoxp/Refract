"""Two-sample tests (Prism: T_TESTS_AND_NONPARAMETRIC), with Prism's result
keys. `a` is column A, `b` column B; with Prism's default swapDirection=true
differences are B - A.

Designs (Prism `experimentalDesign` values, confirmed by the oracle):
UNPAIRED_T_TEST, WELCH_T_TEST, PAIRED_T_TEST, RATIO_PAIRED_T_TEST,
MANN_WHITNEY_TEST, WILCOXON_TEST, KOLMOGOROV_SMIRNOV_TEST.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

# Prism computes the exact Mann-Whitney P when the smaller sample has at most
# 100 values, and the approximate one otherwise (GraphPad Statistics Guide,
# "How the Mann-Whitney test works"; verified: exact for 100 and 400 values
# and for 100 and 1000, approximate for 101 and 101).
MW_EXACT_MAX_SMALLER = 100
# Prism computes the exact Wilcoxon P when at most 200 differences are ranked,
# and the approximate one beyond (verified: exact at 200 pairs and at 205 pairs
# of which 6 are equal, approximate at 201; the one-sample test, which ranks
# the zeros too, is approximate at 204 values of which 5 equal the hypothesis).
WILCOXON_EXACT_MAX = 200
# The exact distributions below are dynamic programmes over the possible rank
# sums. Beyond this much work (array cells, and cells x values) the exact
# Mann-Whitney P of samples with ties is not computed and the approximate P is
# reported (Prism computes it, slowly; without ties it is always computed here).
EXACT_MAX_CELLS = 3.2e7
EXACT_MAX_WORK = 1e10


def snap(v: np.ndarray) -> np.ndarray:
    """Values to 12 significant digits: what was computed from entered decimal numbers, without
    the last-bit noise of binary arithmetic (0.3 - 0.1 and 0.5 - 0.3 are the same difference)."""
    return np.array([float(f"{t:.12g}") for t in np.asarray(v, float)])


def _undefined(alpha: float) -> dict:
    return {"value": "undefined", "level": alpha, "isSignificant": False, "state": "P_VALUE_EQUAL"}


def _untied_rank_sum_lower(m: int, n: int, u: int) -> float:
    """P(U <= u) of the Mann-Whitney U of a sample of m among m + n values without ties, from the
    generating function of its distribution, prod_{i=1..m} (1 - q^(n+i)) / (1 - q^i) (Harding's
    algorithm), kept as probabilities and only as far as u. A coefficient depends on the lower ones
    alone, so the lower tail is exact to rounding however large the samples are."""
    f = np.zeros(u + 1)
    f[0] = 1.0
    for i in range(1, m + 1):
        s = n + i
        if s <= u:
            f[s:] -= f[:-s].copy()
        pad = (-len(f)) % i
        f = np.cumsum(np.concatenate([f, np.zeros(pad)]).reshape(-1, i), axis=0).ravel()[: u + 1]
        f *= i / s  # C(n + i, i) arrangements so far: the coefficients stay probabilities
    return float(min(1.0, f.sum()))


def _exact_rank_sum_p(ranks: np.ndarray, n1: int, observed: float) -> float | None:
    """Exact two-tailed P for the rank sum of a group of n1 among all values,
    conditional on the (possibly tied, mid-)ranks. Matches Prism's exact
    Mann-Whitney P with and without ties; Prism computes it when the smaller
    sample has at most 100 values (MW_EXACT_MAX_SMALLER; verified: exact for
    100 and 400 values, approximate for 101 and 101). Without ties: the
    distribution of U in closed form, for any size of the larger sample. With
    ties: dynamic programming over subsets, on doubled ranks so mid-ranks stay
    integral; None when the samples are too large for that (EXACT_MAX_WORK)."""
    r2 = np.rint(np.asarray(ranks) * 2).astype(np.int64)
    n = len(r2)
    w = round(observed * 2)
    if n1 > n - n1:  # count over the smaller group: its rank sum is the rest, and the two tails swap
        n1, w = n - n1, int(r2.sum()) - w
    if n1 > MW_EXACT_MAX_SMALLER:
        return None
    if n1 and len(np.unique(r2)) == n:  # no ties: ranks 1..n
        u = w // 2 - n1 * (n1 + 1) // 2
        return float(min(1.0, 2 * _untied_rank_sum_lower(n1, n - n1, min(u, n1 * (n - n1) - u))))
    base = int(r2.min()) if n else 0  # sums counted from the smallest rank: a shorter array
    v = np.sort(r2 - base)
    w -= n1 * base
    total = int(v[n - n1:].sum()) if n1 else 0  # the largest sum n1 values can reach
    cells = (n1 + 1) * (total + 1)
    if cells > EXACT_MAX_CELLS or cells * n > EXACT_MAX_WORK:
        return None
    dp = np.zeros((n1 + 1, total + 1))
    dp[0, 0] = 1.0
    for x in v.tolist():
        dp[1:, x:] = dp[1:, x:] + dp[:-1, : total + 1 - x]
    dist = dp[n1] / dp[n1].sum()
    # two-tailed as Prism: every rank sum at least as far from its expected value as the one observed
    # (with ties the distribution is not symmetric, so this is not twice the smaller tail; verified
    # with 100 and 400 values and one tie)
    mean = n1 * float(v.sum()) / n
    k = np.arange(total + 1)
    return float(min(1.0, dist[np.abs(k - mean) >= abs(w - mean) * (1 - 1e-12)].sum()))


def _exact_signed_rank_p(abs_ranks: np.ndarray, observed_pos: float) -> float | None:
    """Exact two-tailed P for the Wilcoxon positive-rank sum over all 2^n sign
    assignments, conditional on tied mid-ranks (doubled to integers). The
    distribution is built as probabilities (each sign halves), so 2^n never
    overflows. None when there are too many pairs (EXACT_MAX_WORK)."""
    r2 = np.rint(np.asarray(abs_ranks) * 2).astype(np.int64)
    total = int(r2.sum())
    if (total + 1) * len(r2) > EXACT_MAX_WORK:
        return None
    dist = np.zeros(total + 1)
    dist[0] = 1.0
    for v in r2.tolist():
        nxt = dist * 0.5
        nxt[v:] += dist[: total + 1 - v] * 0.5
        dist = nxt
    dist /= dist.sum()
    w = round(observed_pos * 2)
    lo, hi = dist[: w + 1].sum(), dist[w:].sum()
    return float(min(1.0, 2 * min(lo, hi)))


_SPEARMAN_CACHE: dict[tuple, tuple[np.ndarray, float]] = {}


def _spearman_exact_distribution(rx: np.ndarray, ry: np.ndarray) -> tuple[np.ndarray, float]:
    """Distribution of S = sum (rx_i - ry_pi(i))^2 over all n! pairings, and
    the factor that turns S into an index of it (mid-ranks are doubled so
    S*4 is integral, then divided by the common divisor of the possible
    terms: 4 without ties). Dynamic programming over the set of y-ranks
    already used; the rows with the smallest possible terms go first, which
    keeps the arrays of the many middle subsets short. Exact for n <= 17 in
    about a second, matching Prism to machine precision (oracle, n = 9..17)."""
    x2 = np.rint(np.asarray(rx) * 2).astype(np.int64)
    y2 = np.rint(np.asarray(ry) * 2).astype(np.int64)
    key = (tuple(x2.tolist()), tuple(sorted(y2.tolist())))
    if key in _SPEARMAN_CACHE:
        return _SPEARMAN_CACHE[key]
    n = len(x2)
    cost = (x2[:, None] - y2[None, :]) ** 2
    g = int(np.gcd.reduce(cost.ravel())) or 1
    cost = cost // g
    cost = cost[np.argsort(cost.max(axis=1), kind="stable")]
    # one array per layer (a row per subset of used y-ranks), so a finished
    # layer's memory goes back at once; counts are at most (rows done)!, which
    # fits 32 bits through 12 rows: the widest layers take half the memory
    masks, cur = [0], np.ones((1, 1), dtype=np.uint32)
    for i in range(n):
        row = cost[i].tolist()
        width = cur.shape[1]
        nxt = np.zeros((math.comb(n, i + 1), width + max(row)), dtype=np.uint32 if i + 1 <= 12 else np.float64)
        index: dict[int, int] = {}
        for k, mask in enumerate(masks):
            arr = cur[k]
            for j in range(n):
                if mask >> j & 1:
                    continue
                t = index.setdefault(mask | (1 << j), len(index))
                nxt[t, row[j]: row[j] + width] += arr
        del arr  # the last view of the finished layer
        masks, cur = list(index), nxt
    dist = cur[0].astype(float)
    dist = dist / dist.sum()
    _SPEARMAN_CACHE[key] = (dist, 4 / g)
    return dist, 4 / g


def spearman_pairing(a: np.ndarray, b: np.ndarray, alpha: float) -> dict:
    """Spearman r with the one-tailed P Prism reports for "was the pairing
    effective": exact permutation P (direction of the observed sign) for
    n <= 17, otherwise the t approximation's two-tailed P / 2."""
    n = len(a)
    rs, p2 = stats.spearmanr(a, b)
    out = {"status": "VALID", "r": float(rs)}
    if n <= 17:
        rx, ry = stats.rankdata(a), stats.rankdata(b)
        dist, scale = _spearman_exact_distribution(rx, ry)
        s_obs = round(float(((rx - ry) ** 2).sum()) * scale)
        p = float(dist[: s_obs + 1].sum() if rs > 0 else dist[s_obs:].sum())
        out["pValue"] = _p(p, alpha)
        out["pValueExact"] = _p(p, alpha)
    else:
        out["pValue"] = _p(float(p2) / 2, alpha)
        out["pValueApproximate"] = _p(float(p2) / 2, alpha)
    return out


def _ks_exact_conditional(a: np.ndarray, b: np.ndarray, d_obs: float) -> float:
    """Exact P(D >= d) for the two-sample K-S statistic under the permutation
    distribution conditional on ties: lattice paths over the distinct pooled
    values, checked only at the end of each tie group. Matches Prism's exact
    P except where Prism's own floating point drops a lattice point lying
    exactly on D (seen once, 5 vs 7 values; docs/format/findings.md)."""
    n1, n2 = len(a), len(b)
    _, counts = np.unique(np.concatenate([a, b]), return_counts=True)
    eps = 1e-12
    dp = {(0, 0): 1}
    hit = 0
    for g in counts:
        nxt: dict[tuple[int, int], int] = {}
        for (i, j), w in dp.items():
            for k1 in range(g + 1):
                i2, j2 = i + k1, j + g - k1
                if i2 > n1 or j2 > n2:
                    continue
                ww = w * math.comb(int(g), k1)
                if abs(i2 / n1 - j2 / n2) >= d_obs - eps:
                    hit += ww * math.comb(n1 + n2 - i2 - j2, n1 - i2)
                    continue
                nxt[(i2, j2)] = nxt.get((i2, j2), 0) + ww
        dp = nxt
    return hit / math.comb(n1 + n2, n1)


def _normal_cc_p(stat: float, mu: float, sigma: float) -> float:
    """Two-tailed normal approximation with continuity correction, taking
    |z| (Prism does not cap at 1 when |stat - mu| < 0.5)."""
    if sigma <= 0:
        return 1.0
    z = (abs(stat - mu) - 0.5) / sigma
    return float(min(1.0, 2 * stats.norm.sf(abs(z))))


def _p(value: float, alpha: float) -> dict:
    return {"value": value, "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


def _clean(v) -> np.ndarray:
    return np.asarray([x for x in v if x is not None and math.isfinite(x)], dtype=float)


def _pairs(a, b) -> tuple[np.ndarray, np.ndarray]:
    pa, pb = [], []
    for x, y in zip(a, b, strict=False):
        if x is not None and y is not None and math.isfinite(x) and math.isfinite(y):
            pa.append(x)
            pb.append(y)
    return np.asarray(pa), np.asarray(pb)


def _ci(est: float, se: float, df: float, level: float) -> dict:
    t = stats.t.ppf(0.5 + level / 200, df)
    return {"lower": est - t * se, "upper": est + t * se, "level": level}


def _two_tailed_t(t: float, df: float) -> float:
    return float(2 * stats.t.sf(abs(t), df))


def _variance_f(a: np.ndarray, b: np.ndarray, alpha: float) -> dict:
    if len(a) < 2 or len(b) < 2:
        return {"status": "TOO_FEW_POINTS"}
    va, vb = (0.0 if no_spread(g) else g.var(ddof=1) for g in (a, b))
    if va == 0 or vb == 0:  # no ratio of variances
        return {"status": "INVALID"}
    if va >= vb * (1 - DERIVED_ULPS):  # equal variances (up to rounding): the first group's df first (E-audit5)
        f, d1, d2 = max(va / vb, 1.0), len(a) - 1, len(b) - 1
    else:
        f, d1, d2 = vb / va, len(b) - 1, len(a) - 1
    p = min(1.0, 2 * stats.f.sf(f, d1, d2))
    return {"status": "VALID", "f": float(f), "dfNumerator": float(d1), "dfDenominator": float(d2), "pValue": _p(float(p), alpha)}


def reference(*arrays) -> float:
    """A value of the data (the first): subtracting it from every value before means and sums keeps a
    large common baseline out of their rounding (translation invariance, E-audit5); 0 without data."""
    for v in arrays:
        v = np.asarray(v, float).ravel()
        v = v[np.isfinite(v)]
        if len(v):
            return float(v[0])
    return 0.0


def _sign(swap: bool) -> int:
    return 1 if swap else -1


def unpaired_t(a, b, swap=True, alpha=0.05, level=95.0, welch=False) -> dict:
    a, b = _clean(a), _clean(b)
    n1, n2 = len(a), len(b)
    key = "welchTTest" if welch else "unpairedTTest"
    # what cannot be tested is a status of the test, as in Prism (verified: one value against three
    # is a valid unpaired test and TOO_FEW_POINTS for Welch; no variation in either group is SD_ZERO)
    if min(n1, n2) < (2 if welch else 1) or n1 + n2 < 3:
        return _no_test(key, "TOO_FEW_POINTS")
    m1, m2 = float(a.mean()), float(b.mean())
    ref = reference(a, b)
    diff = float((b - ref).mean() - (a - ref).mean()) * _sign(swap)
    # one value adds no variance; identical values none either, whatever their floating-point mean
    # (0.1 x 3 against 0.2 x 3 is SD_ZERO in Prism 11.1, E-audit4)
    v1, v2 = (0.0 if no_spread(g) else float(g.var(ddof=1)) for g in (a, b))
    if v1 == 0 and v2 == 0:
        return _no_test(key, "SD_ZERO")
    if welch:
        se = math.sqrt(v1 / n1 + v2 / n2)
        df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    else:
        df = n1 + n2 - 2
        sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / df
        se = math.sqrt(sp2 * (1 / n1 + 1 / n2))
    t = diff / se
    test = {"status": "VALID", "t": abs(t), "df": float(df), "pValue": _p(_two_tailed_t(t, df), alpha)}
    return {key + "Model": {
        "status": "VALID", key: test,
        "differenceOfMeans": {"n1": n1, "mean1": m1, "n2": n2, "mean2": m2, "difference": diff,
                              "stdErrorOfDifference": se, "confidenceIntervalOfDifference": _ci(diff, se, df, level),
                              "rSquared": t * t / (t * t + df)},
        "varianceTest": _variance_f(a, b, alpha)}}


def _no_test(key: str, status: str) -> dict:
    """A test that cannot be computed from these values: Prism's result holds its status only."""
    return {key + "Model": {"status": "VALID", key: {"status": status}}}


def no_spread(d: np.ndarray) -> bool:
    """Raw values without spread: every value exactly equal. 0.1 x 3 is SD_ZERO in Prism (E-audit4)
    although its binary mean is 0.10000000000000002 and its computed variance is not exactly 0; an
    exact comparison, unlike a tolerance relative to the values, is translation invariant
    ([-5, 0, 5] + 1e13 keeps its variance of 25 in Prism, E-audit5)."""
    return len(d) > 0 and float(np.ptp(d)) == 0


# a few ulps: how far apart values computed from the same entered numbers can be
DERIVED_ULPS = 8 * float(np.finfo(float).eps)


def no_spread_derived(d: np.ndarray, scale: float) -> bool:
    """Computed values (paired differences, log ratios) without spread: equal up to a few ulps of the
    operands they were computed from (scale: the largest magnitude of those operands), not of the
    result. Log ratios such as log 1 - log 2 and log 2 - log 4 differ in the last bit and Prism calls
    them SD_ZERO (E-audit3); differences of values on a large baseline keep their spread (E-audit5)."""
    return len(d) > 0 and float(np.ptp(d)) <= DERIVED_ULPS * scale


def differences_scale(a: np.ndarray, b: np.ndarray) -> float:
    """The operand scale of the differences b - a (no_spread_derived)."""
    return float(max(np.abs(a).max(initial=0.0), np.abs(b).max(initial=0.0)))


def log_ratio_scale(lr: np.ndarray) -> float:
    """The operand scale of log ratios: a ratio's relative rounding is an absolute error of its log."""
    return 1.0 + float(np.abs(lr).max(initial=0.0))


def _paired_status(d: np.ndarray, scale: float) -> str | None:
    """Why paired differences cannot be tested (verified: equal differences are SD_ZERO)."""
    if len(d) < 2:
        return "TOO_FEW_POINTS"
    if no_spread_derived(d, scale):
        return "SD_ZERO"
    return None


def _pearson(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """r of the pairing and its two-tailed P; (nan, nan) when a column is constant."""
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return math.nan, math.nan
    r, pr = stats.pearsonr(a - reference(a), b - reference(b))  # no baseline in the rounding
    return float(r), float(pr)


def _pairing(r: float, pr: float, alpha: float) -> dict:
    if math.isnan(r):
        return {"status": "INVALID"}
    return {"status": "VALID", "r": r, "pValue": _p(pr / 2, alpha), "pValueOneTailed": _p(pr / 2, alpha)}


def paired_t(a, b, swap=True, alpha=0.05, level=95.0) -> dict:
    a, b = _pairs(a, b)
    d = (b - a) * _sign(swap)
    n = len(d)
    status = _paired_status(d, differences_scale(a, b))
    if status:
        return _no_test("pairedTTest", status)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    t = mean / se
    r, pr = _pearson(a, b)
    return {"pairedTTestModel": {
        "status": "VALID",
        "pairedTTest": {"status": "VALID", "t": abs(t), "df": float(df), "pValue": _p(_two_tailed_t(t, df), alpha)},
        "meanOfDifferences": {"mean": mean, "stdDeviationOfDifferences": sd, "stdErrorOfDifferences": se,
                              "confidenceIntervalOfDifferences": _ci(mean, se, df, level), "rSquared": t * t / (t * t + df)},
        "pearsonTest": _pairing(r, pr, alpha)}}


def ratio_paired_t(a, b, swap=True, alpha=0.05, level=95.0) -> dict:
    a, b = _pairs(a, b)
    if len(a) and (a.min() <= 0 or b.min() <= 0):  # no logarithm of the ratios: Prism's status (verified)
        return {"ratioPairedTTestModel": {"status": "INVALID_VALUES"}}
    lr = np.log10(b / a) * _sign(swap)
    n = len(lr)
    status = _paired_status(lr, log_ratio_scale(lr))
    if status:
        return _no_test("ratioPairedTTest", status)
    mean, sd = float(lr.mean()), float(lr.std(ddof=1))
    se = sd / math.sqrt(n)
    df = n - 1
    t = mean / se
    ci = _ci(mean, se, df, level)
    r, pr = _pearson(np.log10(a), np.log10(b))
    return {"ratioPairedTTestModel": {
        "status": "VALID",
        "ratioPairedTTest": {"status": "VALID", "t": abs(t), "df": float(df), "pValue": _p(_two_tailed_t(t, df), alpha)},
        "ratioOfPairs": {"geometricMeanOfRatios": 10 ** mean, "stdDeviationOfLogRatios": sd, "stdErrorOfLogRatios": se,
                         "confidenceIntervalOfGeometricMean": {"lower": 10 ** ci["lower"], "upper": 10 ** ci["upper"], "level": level},
                         "rSquared": t * t / (t * t + df)},
        "pearsonTest": _pairing(r, pr, alpha)}}


def mann_whitney(a, b, swap=True, alpha=0.05) -> dict:
    a, b = _clean(a), _clean(b)
    g1, g2 = (b, a) if swap else (a, b)
    n1, n2 = len(g1), len(g2)
    if min(n1, n2) < 2:  # verified: one value against three is TOO_FEW_POINTS
        return _no_test("mannWhitneyTest", "TOO_FEW_POINTS")
    ranks = stats.rankdata(np.concatenate([g1, g2]))
    r1, r2 = float(ranks[:n1].sum()), float(ranks[n1:].sum())
    u1 = r1 - n1 * (n1 + 1) / 2
    u2 = r2 - n2 * (n2 + 1) / 2
    ties = len(np.unique(np.concatenate([g1, g2]))) < n1 + n2
    exact = _exact_rank_sum_p(ranks, n1, r1)
    _, tc = np.unique(np.concatenate([g1, g2]), return_counts=True)
    big_n = n1 + n2
    sigma = math.sqrt(n1 * n2 / 12 * ((big_n + 1) - float((tc ** 3 - tc).sum()) / (big_n * (big_n - 1))))
    approx = _normal_cc_p(u1, n1 * n2 / 2, sigma)
    p = approx if exact is None else exact
    hl = float(np.median(np.subtract.outer(g1, g2)))
    return {"mannWhitneyTestModel": {
        "status": "VALID",
        "mannWhitneyTest": {"status": "VALID", "tiesStatus": "WITH_TIES" if ties else "NO_TIES", "U": float(min(u1, u2)),
                            "sumRanks1": r1, "sumRanks2": r2, "meanRanks1": r1 / n1, "meanRanks2": r2 / n2,
                            "differenceOfRankMeans": r1 / n1 - r2 / n2, "pValue": _p(float(p), alpha),
                            "pValueExact": _undefined(alpha) if exact is None else _p(float(exact), alpha),
                            "pValueApproximate": _p(float(approx), alpha)},
        "differenceOfMedians": {"n1": n1, "median1": float(np.median(g1)), "n2": n2, "median2": float(np.median(g2)),
                                "actualDifference": float(np.median(g1) - np.median(g2)), "hodgesLehmannDifference": hl}}}


def wilcoxon(a, b, swap=True, alpha=0.05) -> dict:
    a, b = _pairs(a, b)
    # differences as decimal numbers (12 digits): equal differences of entered values tie, though
    # their binary subtractions differ in the last bit (verified: Prism's rank sums and P values)
    d = snap((b - a) * _sign(swap))
    if not len(d):
        raise ValueError("the Wilcoxon test needs pairs of values")
    nz = d[d != 0]
    ranks = stats.rankdata(np.abs(nz))
    pos, neg = float(ranks[nz > 0].sum()), float(-ranks[nz < 0].sum())
    exact = _exact_signed_rank_p(ranks, pos) if len(nz) <= WILCOXON_EXACT_MAX else None
    m = len(nz)
    _, tc = np.unique(np.abs(nz), return_counts=True)
    sigma = math.sqrt(m * (m + 1) * (2 * m + 1) / 24 - float((tc ** 3 - tc).sum()) / 48)
    approx = _normal_cc_p(pos, m * (m + 1) / 4, sigma)  # zeros dropped (Wilcoxon's method)
    return {"wilcoxonTestModel": {
        "status": "VALID",
        "wilcoxonTest": {"status": "VALID", "zeroesStatus": "WITH_ZEROES" if len(nz) < len(d) else "NO_ZEROES",
                         "signedRanksSum": pos + neg, "positiveRanksSum": pos, "negativeRanksSum": neg, "n": len(d),
                         "tieCount": int(len(d) - len(nz)),  # Prism: number of zero differences
                         "pValue": _p(float(approx if exact is None else exact), alpha),
                         "pValueExact": _undefined(alpha) if exact is None else _p(float(exact), alpha),
                         "pValueApproximate": _p(float(approx), alpha)},
        "medianOfDifferences": {"median": float(np.median(d))},
        "spearmanTest": spearman_pairing(a, b, alpha)}}


# Prism computes the exact K-S P when the number of group assignments
# C(n1+n2, n1) is at most 60,000 (oracle: exact at 59,640, approximate at 62,196).
KS_EXACT_MAX_COMBINATIONS = 60000


def kolmogorov_smirnov(a, b, alpha=0.05) -> dict:
    a, b = _clean(a), _clean(b)
    if not len(a) or not len(b):
        raise ValueError("the Kolmogorov-Smirnov test needs values in both groups")
    d = float(stats.ks_2samp(a, b).statistic)
    ne = len(a) * len(b) / (len(a) + len(b))
    approx = float(stats.kstwobign.sf(math.sqrt(ne) * d))  # Kolmogorov limit, no small-sample correction
    model = {"status": "VALID", "D": d, "pValueApproximate": _p(approx, alpha)}
    if math.comb(len(a) + len(b), len(a)) <= KS_EXACT_MAX_COMBINATIONS:
        exact = _ks_exact_conditional(a, b, d)
        model["pValueExact"] = _p(exact, alpha)
        model["pValue"] = _p(exact, alpha)
    else:
        model["pValue"] = _p(approx, alpha)
    return {"kolmogorovSmirnovTestModel": {"status": "VALID", "kolmogorovSmirnovTest": model}}


DESIGNS = {
    "UNPAIRED_T_TEST": lambda a, b, o: unpaired_t(a, b, o["swap"], o["alpha"], o["level"]),
    "WELCH_T_TEST": lambda a, b, o: unpaired_t(a, b, o["swap"], o["alpha"], o["level"], welch=True),
    "PAIRED_T_TEST": lambda a, b, o: paired_t(a, b, o["swap"], o["alpha"], o["level"]),
    "RATIO_PAIRED_T_TEST": lambda a, b, o: ratio_paired_t(a, b, o["swap"], o["alpha"], o["level"]),
    "MANN_WHITNEY_TEST": lambda a, b, o: mann_whitney(a, b, o["swap"], o["alpha"]),
    "WILCOXON_TEST": lambda a, b, o: wilcoxon(a, b, o["swap"], o["alpha"]),
    "KOLMOGOROV_SMIRNOV_TEST": lambda a, b, o: kolmogorov_smirnov(a, b, o["alpha"]),
}


def two_sample(design: str, a, b, swap=True, alpha=0.05, level=95.0) -> dict:
    return DESIGNS[design](a, b, {"swap": swap, "alpha": alpha, "level": level})
