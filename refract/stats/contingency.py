"""Contingency tables (Prism: CONTINGENCY_TABLE): chi-square and Fisher's
exact test, relative risk, difference of proportions / NNT, odds ratio,
sensitivity / specificity / predictive values, with Prism's result keys.

Rows are groups, columns are outcomes; the 2 x 2 measures use the top-left
2 x 2 block (Prism does so for larger tables too).
"""

from __future__ import annotations

import math

import numpy as np

from ._scipy import optimize, special, stats


def _p(value: float, alpha: float) -> dict:
    return {"value": float(value), "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


# ---------------------------------------------------------------- intervals
def wilson(x: int, n: int, z: float) -> tuple[float, float]:
    """Wilson score interval (Prism: CI_PROPORTION_METHOD_WILSON_BROWN)."""
    p = x / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def wilson_brown(x: int, n: int, z: float, alpha: float) -> tuple[float, float]:
    """Prism's CI_PROPORTION_METHOD_WILSON_BROWN: the Wilson interval with
    Brown, Cai & DasGupta's (2001) Poisson limits near the ends: for
    1 <= x <= x* the lower limit is chi2(alpha; 2x) / 2n, for 1 <= n - x <= x*
    the upper limit is 1 - chi2(alpha; 2(n - x)) / 2n (one-sided alpha).
    x* = 2 below n = 50 and 3 from n = 50 (verified at n <= 27, 45 and 50, 55)."""
    lo, hi = wilson(x, n, z)
    xs = 3 if n >= 50 else 2
    if 1 <= x <= xs:
        lo = stats.chi2.ppf(alpha, 2 * x) / (2 * n)
    if 1 <= n - x <= xs:
        hi = 1 - stats.chi2.ppf(alpha, 2 * (n - x)) / (2 * n)
    return float(lo), float(hi)


def wilson_cc(x: int, n: int, z: float) -> tuple[float, float]:
    """Wilson interval with continuity correction (Newcombe 1998, method 4),
    without the x = 0 / x = n special cases or clipping to [0, 1], as Prism
    uses it inside the difference interval (verified)."""
    p = x / n
    q = 1 - p
    lo = (2 * n * p + z * z - 1 - z * math.sqrt(max(0.0, z * z - 2 - 1 / n + 4 * p * (n * q + 1)))) / (2 * (n + z * z))
    hi = (2 * n * p + z * z + 1 + z * math.sqrt(max(0.0, z * z + 2 - 1 / n + 4 * p * (n * q - 1)))) / (2 * (n + z * z))
    return lo, hi


def clopper_pearson(x: int, n: int, alpha: float) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval (Prism: CI_PROPORTION_METHOD_CLOPPER_PEARSON)."""
    lo = 0.0 if x == 0 else stats.beta.ppf(alpha / 2, x, n - x + 1)
    hi = 1.0 if x == n else stats.beta.ppf(1 - alpha / 2, x + 1, n - x)
    return float(lo), float(hi)


def proportion_ci(method: str, x: int, n: int, z: float, alpha: float) -> tuple[float, float]:
    if method == "CI_PROPORTION_METHOD_CLOPPER_PEARSON":
        return clopper_pearson(x, n, alpha)
    if method == "CI_PROPORTION_METHOD_WILSON":
        return wilson(x, n, z)
    return wilson_brown(x, n, z, alpha)


def newcombe_cc(x1, n1, x2, n2, z, cc: bool = True):
    """Prism's CI_PROPORTIONS_DIFFERENCE_METHOD_NEWCOMBE_WILSON_CC (cc=True)
    and _NEWCOMBE_WILSON (cc=False), verified: the Newcombe (1998, methods
    11 / 10) half-widths of p1 - p2, A below and B above, placed around
    |p1 - p2| without reorienting them when p1 < p2.
    Returns (|p1 - p2|, lower, upper); the upper limit may exceed 1."""
    p1, p2 = x1 / n1, x2 / n2
    f = wilson_cc if cc else wilson
    l1, u1 = f(x1, n1, z)
    l2, u2 = f(x2, n2, z)
    d = abs(p1 - p2)
    a = math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    b = math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return d, d - a, d + b


def koopman(x1, n1, x2, n2, z):
    """Score interval for the ratio of proportions (Koopman 1984)."""
    crit = z * z
    rr = (x1 / n1) / (x2 / n2) if x2 else math.inf

    def chi(theta):
        a = theta * (n1 + n2)
        b = -(theta * (n1 + x2) + x1 + n2)
        c = x1 + x2
        disc = max(0.0, b * b - 4 * a * c)
        p2 = (-b - math.sqrt(disc)) / (2 * a)
        p1 = theta * p2
        s = 0.0
        for x, n, p in ((x1, n1, p1), (x2, n2, p2)):
            if 0 < p < 1:
                s += (x - n * p) ** 2 / (n * p * (1 - p))
        return s - crit

    def root(t0, t1):
        return math.exp(optimize.brentq(lambda t: chi(math.exp(t)), t0, t1, xtol=1e-15, rtol=1e-15, maxiter=500))

    mid = math.log(rr) if 0 < rr < math.inf else math.log((x1 + 0.5) / (n1 + 0.5) / ((x2 + 0.5) / (n2 + 0.5)))
    lo = root(mid - 30, mid) if x1 > 0 else 0.0
    hi = root(mid, mid + 30) if x2 > 0 else math.inf
    return lo, hi


def katz_log(x1, n1, x2, n2, z):
    """Katz log interval of the relative risk (Prism: CI_RELATIVE_RISK_METHOD_KATZ_LOG).
    A zero count is replaced by 0.5 (totals unchanged) in the ratio and its
    standard error, and that side of the interval becomes 0 / +inf
    (verified for x1 = 0). Returns (rr, lower, upper)."""
    y1, y2 = (x1 or 0.5), (x2 or 0.5)
    rr = (y1 / n1) / (y2 / n2)
    se = math.sqrt(1 / y1 - 1 / n1 + 1 / y2 - 1 / n2)
    lo, hi = rr * math.exp(-z * se), rr * math.exp(z * se)
    return rr, (0.0 if x1 == 0 else lo), (math.inf if x2 == 0 else hi)


def woolf_logit(a, b, c, d, z):
    """Woolf logit interval of the odds ratio (Prism: CI_ODDS_RATIO_METHOD_WOOLF_LOGIT).
    With a zero cell Prism switches to Gart's adjusted logit (0.5 added to
    every cell, ratio included) and names it GART_ADJUSTED_LOGIT (verified).
    Returns (method suffix, or, lower, upper)."""
    name = "WOOLF_LOGIT"
    if 0 in (a, b, c, d):
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        name = "GART_ADJUSTED_LOGIT"
    o = a * d / (b * c)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return name, o, o * math.exp(-z * se), o * math.exp(z * se)


def asymptotic_difference(x1, n1, x2, n2, z):
    """Prism's CI_PROPORTIONS_DIFFERENCE_METHOD_ASYMPTOTIC: |p1 - p2| +- z
    times the pooled standard error sqrt(p(1 - p)(1/n1 + 1/n2)) (verified)."""
    d = abs(x1 / n1 - x2 / n2)
    p = (x1 + x2) / (n1 + n2)
    h = z * math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return d, d - h, d + h


def _nchg_pmf(a_vals, m1, n1, m2, psi):
    """Fisher's noncentral hypergeometric pmf over the support a_vals."""
    gammaln = special.gammaln

    logc = (gammaln(m1 + 1) - gammaln(a_vals + 1) - gammaln(m1 - a_vals + 1)
            + gammaln(m2 + 1) - gammaln(n1 - a_vals + 1) - gammaln(m2 - n1 + a_vals + 1))
    lw = logc + a_vals * math.log(psi)
    lw -= lw.max()
    w = np.exp(lw)
    return w / w.sum()


def odds_ratio_exact(a, b, c, d, level):
    """Exact conditional CI of the odds ratio (Prism: Baptista & Pike 1977,
    acceptance by probability order)."""
    alpha = 1 - level / 100
    m1, m2, n1 = a + c, b + d, a + b  # column totals, first row total
    lo_a, hi_a = max(0, n1 - m2), min(n1, m1)
    av = np.arange(lo_a, hi_a + 1)

    def bp(psi):
        """Prism's Baptista-Pike acceptability: outcomes strictly less probable
        than the observed one, plus half the observed probability (verified)."""
        pmf = _nchg_pmf(av, m1, n1, m2, psi)
        pa = pmf[av == a][0]
        return pmf[pmf < pa * (1 - 1e-9)].sum() + 0.5 * pa

    # bp() is a sawtooth in psi (it jumps where the probability order
    # changes), so the acceptance set need not be an interval. Prism reports
    # the edges of the piece holding the estimate (verified): march out from
    # the estimate in small log(psi) steps to the first rejected point, then
    # bisect the crossing.
    mid = math.log((a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5)))

    def edge(sign):
        step, t = 0.002, mid
        for _ in range(int(40 / step)):
            u = t + sign * step
            if bp(math.exp(u)) < alpha:
                return math.exp(optimize.brentq(lambda v: bp(math.exp(v)) - alpha, min(t, u), max(t, u),
                                                xtol=1e-15, rtol=1e-15, maxiter=2000))
            t = u
        return math.exp(t)

    lo = edge(-1) if a > lo_a else 0.0
    hi = edge(1) if a < hi_a else math.inf
    return lo, hi


def fisher_rxc(table) -> float:
    """Two-sided Fisher-Freeman-Halton exact P of an R x C table: the total
    probability of tables with the same margins that are no more probable
    than the observed one (relative tolerance 1e-7, as R's fisher.test).
    Network-style enumeration column by column, a whole column's nodes at a
    time; prefixes with the same remaining row totals and probability are
    merged, a node is closed when bounds show that all, or none, of its
    completions count, and the last two columns are summed together."""
    t = np.asarray(table, dtype=np.int64)
    if t.shape[0] > t.shape[1]:
        t = t.T
    t = t[:, np.argsort(-t.sum(axis=0), kind="stable")]
    rows, cols = t.sum(axis=1), t.sum(axis=0)
    big_n = int(cols.sum())
    lf = special.gammaln(np.arange(big_n + 2) + 1.0)
    const = lf[rows].sum() + lf[cols].sum() - lf[big_n]
    thr = const - lf[t.ravel()].sum() + math.log1p(1e-7)
    if len(cols) < 2:
        return 1.0
    p = 0.0
    radix = np.concatenate([[1], np.cumprod(rows[:-1] + 1)])  # remaining row totals as one number
    nodes = rows[None, :]  # one line per node: its remaining row totals
    # the prefixes: their node, their sum of -log x!, and how many share them
    node, acc, mult = np.zeros(1, dtype=np.int64), np.zeros(1), np.ones(1)
    for j in range(len(cols) - 1):
        later = cols[j:]
        mass = lf[int(later.sum())] - lf[nodes].sum(axis=1) - lf[later].sum()  # log sum over completions
        ub = sum(_even(nodes, int(c), lf) for c in later)
        lb = sum(_lumped(nodes, int(c), lf) for c in later)
        every = const + acc + ub[node] <= thr
        p += float((mult[every] * np.exp(const + acc[every] + mass[node[every]])).sum())
        still = ~every & (const + acc + lb[node] <= thr)
        node, acc, mult = node[still], acc[still], mult[still]
        if not len(node):
            break
        used, node = np.unique(node, return_inverse=True)
        nodes = nodes[used]
        first = np.searchsorted(node, np.arange(len(nodes) + 1))  # (node is sorted)
        count = np.diff(first)
        last = j == len(cols) - 2
        merged = None
        if not last and math.prod(int(r) + 1 for r in rows) >= 2 ** 62:
            raise ValueError("Fisher's exact test: this table has too many rows and columns; choose the chi-square test")
        for a, b in _batches(_vector_bound(nodes, int(cols[j])) * (1 if last else count)):
            of, x = _vectors(nodes[a:b], int(cols[j]))
            left = nodes[a:b][of] - x
            w = -lf[x].sum(axis=1)
            if last:  # what is left is the last column
                p += _last_two(w - lf[left].sum(axis=1), np.searchsorted(of, np.arange(b - a + 1)),
                               first[a:b + 1], const + acc, mult, thr)
                continue
            r, k = _repeats(count[a:b][of])
            q = first[a:b][of][r] + k
            merged = _merge(merged, left[r] @ radix, acc[q] + w[r], mult[q])
        if last:
            break
        code, acc, mult = merged
        codes, node = np.unique(code, return_inverse=True)
        nodes = codes[:, None] // radix % (rows + 1)
    return min(1.0, p)


def _last_two(w, ends, first, start, mult, thr) -> float:
    """The probability of the counted tables of some nodes, whose completions (w: their sums of -log x!)
    lie in w[ends[i]:ends[i + 1]] and whose prefixes in start[first[i]:first[i + 1]]."""
    p = 0.0
    for i in range(len(ends) - 1):
        s = np.sort(w[ends[i]:ends[i + 1]])
        total = np.concatenate([[0.0], np.cumsum(np.exp(s - s[-1]))])  # smallest first: exact in the tail too
        f = slice(first[i], first[i + 1])
        k = np.searchsorted(s, thr - start[f], side="right")
        p += float((mult[f] * np.exp(start[f] + s[-1]) * total[k]).sum())
    return p


def _merge(have, code, acc, mult):
    """Prefixes with the same node and (to 1e-9) the same sum become one."""
    if have is not None:
        code, acc, mult = (np.concatenate(q) for q in zip(have, (code, acc, mult), strict=True))
    key = np.round(acc, 9)
    o = np.lexsort((key, code))
    code, key, acc, mult = code[o], key[o], acc[o], mult[o]
    new = np.flatnonzero(np.concatenate([[True], (code[1:] != code[:-1]) | (key[1:] != key[:-1])]))
    return code[new], acc[new], np.add.reduceat(mult, new)


def _batches(size, most: float = 2e6):
    """Slices of items of these sizes, each of at most `most` (or one item)."""
    a, held = 0, 0.0
    for i, s in enumerate(size):
        if i > a and held + s > most:
            yield a, i
            a, held = i, 0.0
        held += s
    yield a, len(size)


def _repeats(n):
    """(which, k): each item i n[i] times, with k counting from 0 within it."""
    which = np.repeat(np.arange(len(n)), n)
    return which, np.arange(len(which)) - np.repeat(np.cumsum(n) - n, n)


def _vector_bound(caps, total: int):
    """At least how many _vectors has for each line."""
    return np.prod(np.sort(np.minimum(caps, total), axis=1)[:, :-1] + 1.0, axis=1)


def _vectors(caps, total: int):
    """(line, x): every column x of counts with this total and x <= the line's caps, line by line."""
    line, left = np.arange(len(caps)), np.full(len(caps), total)
    x = np.empty((len(caps), 0), dtype=np.int64)
    rest = caps[:, ::-1].cumsum(axis=1)[:, ::-1]
    for i in range(caps.shape[1] - 1):
        low = np.maximum(0, left - rest[line, i + 1])
        r, k = _repeats(np.minimum(caps[line, i], left) - low + 1)
        v = low[r] + k
        line, left, x = line[r], left[r] - v, np.column_stack([x[r], v])
    return line, np.column_stack([x, left])


def _even(caps, total: int, lf):
    """Each line's largest -sum log x! with sum = total, x <= caps."""
    caps, left, out, n = np.sort(caps, axis=1), np.full(len(caps), total), np.zeros(len(caps)), caps.shape[1]
    for k in range(n):
        x = np.minimum(caps[:, k], -(-left // (n - k)))
        out -= lf[x]
        left = left - x
    return out


def _lumped(caps, total: int, lf):
    """Each line's smallest: the largest caps filled first."""
    left, out = np.full(len(caps), total), np.zeros(len(caps))
    for cap in np.sort(caps, axis=1)[:, ::-1].T:
        x = np.minimum(cap, left)
        out -= lf[x]
        left = left - x
    return out


# --------------------------------------------------------------------- main
def _num(v: float):
    """Prism writes infinities as "+inf" / "-inf" and NaN as "undefined"."""
    v = float(v)
    if math.isnan(v):
        return "undefined"
    if math.isinf(v):
        return "+inf" if v > 0 else "-inf"
    return v


def _ci(lo, hi, level):
    return {"lower": _num(lo), "upper": _num(hi), "level": level}


def _div(x: float, y: float) -> float:
    if y == 0:
        return math.nan if x == 0 else math.copysign(math.inf, x)
    return x / y


def chi_square_warning(m: np.ndarray) -> bool:
    """Prism flags R x C chi-square (CHI_WARNING) when at least 20 % of the
    expected counts are 5 or less or any is below 1 (verified, 5 itself counted; 2 x 2: never)."""
    if m.shape == (2, 2):
        return False
    e = stats.contingency.expected_freq(m)
    return bool((e <= 5 * (1 + 1e-12)).mean() >= 0.2 or (e < 1).any())


YATES, TREND = "YATES_CONTINUITY_CORRECTED_CHI_SQUARE_TEST", "CHI_SQUARE_TEST_FOR_TREND"


def chi_square_yates(m: np.ndarray) -> tuple[float, bool]:
    """Chi-square of a 2 x 2 table with Yates' continuity correction, N (|ad - bc| - N/2)^2 / (the product
    of the margins), and whether |ad - bc| < N/2: the correction then overshoots and Prism computes the
    formula as it stands with the status YATES_CLOSE_VALUES (verified, E-anova-posttests)."""
    n, d = float(m.sum()), abs(float(m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]))
    return n * (d - n / 2) ** 2 / float(np.prod(m.sum(axis=0)) * np.prod(m.sum(axis=1))), d < n / 2


def chi_square_trend(m: np.ndarray) -> float:
    """Cochran-Armitage chi-square for a linear trend of the proportions over the rows, scored 1, 2, 3...
    (rows x 2 outcomes; verified against Prism 11.1)."""
    rows, n = m.sum(axis=1), float(m.sum())
    p = float(m[:, 0].sum()) / n
    x = np.arange(len(m)) - float((rows * np.arange(len(m))).sum()) / n
    return float((x * m[:, 0]).sum() ** 2 / (p * (1 - p) * (rows * x * x).sum()))


def test_method(method: str, rows: int, cols: int) -> str:
    """The test Prism computes for a table of this size: Yates' correction is for 2 x 2 tables and the
    test for trend for more than two rows of two outcomes; other tables get the plain chi-square test."""
    if (method == YATES and (rows, cols) != (2, 2)) or (method == TREND and (rows < 3 or cols != 2)):
        return "CHI_SQUARE_TEST"
    return method


def contingency(params: dict, table: list[list[float]]) -> dict:
    """table[r][c]: counts, rows = groups, columns = outcomes."""
    calc = params.get("calc", {})
    opt = params.get("options", {})
    alpha = opt.get("significanceLevel", 0.05)
    one_tailed = opt.get("pValueTailType", "P_VALUE_TWO_TAILED") == "P_VALUE_ONE_TAILED"
    level = 100 * (1 - alpha)
    z = stats.norm.ppf(1 - alpha / 2)
    m = np.array(table, float)
    if m.ndim != 2 or min(m.shape) < 2:
        raise ValueError("a contingency table needs at least two rows and two columns of counts")
    if not np.isfinite(m).all() or (m < 0).any():
        raise ValueError("a contingency table holds counts: every cell needs a value of zero or more")
    nr, nc = m.shape
    if (m != np.floor(m)).any():
        # counts that are not whole numbers: Prism 11.1 computes nothing, neither the test (chi-square or
        # Fisher) nor any derived measure (risk, odds, proportions), whatever the options (E-audit6, H25)
        return {"status": {"error": "INVALID_INPUT_DATA_VALUE", "warning": []},
                "dataSummary": {"rowCount": float(nr), "colCount": float(nc)}}
    method = test_method(calc.get("method", "FISHER_EXACT_TEST"), nr, nc)
    # Prism's warnings (every Prism-saved contingency analysis, E-audit4): a chi-square test of a 2 x 2
    # table (whatever the counts) -> FISHER_TEST_IS_BETTER_THAN_CHI2_TEST; an R x C chi-square with small
    # expected counts (status CHI_WARNING) -> CHI2_TEST_EXPECTED_FREQUENCIES_TOO_SMALL; a one-tailed P
    # (2 x 2 only: R x C is two-sided anyway, the test for trend too) -> ONE_SIDED_P_VALUE
    warnings = ["FISHER_TEST_IS_BETTER_THAN_CHI2_TEST"] if method == "CHI_SQUARE_TEST" and m.shape == (2, 2) else []
    out: dict = {"status": {"error": "VALID", "warning": warnings}}
    if method == "FISHER_EXACT_TEST":
        if m.shape == (2, 2):
            # one-tailed: the smaller one-sided P (verified)
            p = (min(stats.fisher_exact(m, "less")[1], stats.fisher_exact(m, "greater")[1]) if one_tailed
                 else stats.fisher_exact(m)[1])
        else:
            p = fisher_rxc(m)  # R x C: two-sided regardless of the tail option (verified)
        out["fisherExactTest"] = {"status": "VALID", "pValue": _p(p, alpha)}
    else:
        if not m.sum(axis=1).all() or not m.sum(axis=0).all():  # no test: Prism's error status (verified)
            which = "ROW" if not m.sum(axis=1).all() else "COLUMN"
            if one_tailed and m.shape == (2, 2):
                warnings.append("ONE_SIDED_P_VALUE")
            return {"status": {"error": f"INVALID_INPUT_DATA_ZERO_{which}_IN_CHISQUARE_TEST", "warning": warnings},
                    "dataSummary": {"rowCount": float(nr), "colCount": float(nc)}}
        if method == YATES:
            chi, close = chi_square_yates(m)
            p, df = float(stats.chi2.sf(chi, 1)), 1
            t = {"status": "YATES_CLOSE_VALUES" if close else "VALID", "chiSquared": chi, "df": 1.0}
            if close:
                warnings.append("CHI2_TEST_WITH_YATES_CORRECTION_CLOSE_VALUES")
        elif method == TREND:
            chi = chi_square_trend(m)
            p, df = float(stats.chi2.sf(chi, 1)), 1
            t = {"status": "VALID", "chiSquared": chi, "df": 1.0}
        else:
            chi, p, df, _ = stats.chi2_contingency(m, correction=False)
            t = {"status": "CHI_WARNING" if chi_square_warning(m) else "VALID", "chiSquared": float(chi), "df": float(df)}
        if t["status"] == "CHI_WARNING":
            warnings.append("CHI2_TEST_EXPECTED_FREQUENCIES_TOO_SMALL")
        if m.shape == (2, 2):
            t["z"] = math.sqrt(chi)
            if one_tailed:
                p = p / 2
        t["pValue"] = _p(p, alpha)
        out[{YATES: "chiSquareTestYatesCorrection", TREND: "chiSquareTestForTrend"}.get(method, "chiSquareTest")] = t
    if one_tailed and m.shape == (2, 2):
        warnings.append("ONE_SIDED_P_VALUE")
    a, b, c, d = (int(v) for v in (m[0, 0], m[0, 1], m[1, 0], m[1, 1]))  # whole numbers (checked above)
    n1, n2 = a + b, c + d
    none = (math.nan,) * 3  # a row without subjects has no proportion: nothing to compare
    if calc.get("relativeRisk", {}).get("calculate"):
        rr = _div(_div(a, n1), _div(c, n2))
        rm = calc["relativeRisk"].get("ciMethod", "CI_RELATIVE_RISK_METHOD_KOOPMAN")
        if not (n1 and n2):
            rr, lo, hi = none
        elif rm == "CI_RELATIVE_RISK_METHOD_KATZ_LOG":
            rr, lo, hi = katz_log(a, n1, c, n2, z)
        else:
            lo, hi = koopman(a, n1, c, n2, z)
        out["relativeRiskModel"] = {"ciMethod": rm,
                                    "relativeRisk": {"value": _num(rr), "ci": _ci(lo, hi, level)},
                                    "relativeRiskReciprocal": {"value": _num(_div(1, rr)),
                                                               "ci": _ci(_div(1, hi), _div(1, lo), level)}}
    if calc.get("differenceBetweenProportions", {}).get("calculate"):
        dm = calc["differenceBetweenProportions"].get("ciMethod", "CI_PROPORTIONS_DIFFERENCE_METHOD_NEWCOMBE_WILSON_CC")
        if not (n1 and n2):
            ar, lo, hi = none
        elif dm == "CI_PROPORTIONS_DIFFERENCE_METHOD_ASYMPTOTIC":
            ar, lo, hi = asymptotic_difference(a, n1, c, n2, z)
        else:
            ar, lo, hi = newcombe_cc(a, n1, c, n2, z, cc=dm != "CI_PROPORTIONS_DIFFERENCE_METHOD_NEWCOMBE_WILSON")
        nnt = _ci(1 / hi, 1 / lo, level) if lo > 0 else {"lower": "undefined", "upper": "undefined", "level": level}
        out["proportionsDifferenceModel"] = {
            "ciMethod": dm,
            "attributableRisk": {"value": _num(ar), "ci": _ci(lo, hi, level)},
            "nnt": {"value": _num(_div(1, ar)), "ci": nnt}}
    if calc.get("oddsRatio", {}).get("calculate"):
        orv = _div(a * d, b * c)
        # results name the method CI_PROPORTIONS_RATIO_METHOD_* (verified)
        if calc["oddsRatio"].get("ciMethod") == "CI_ODDS_RATIO_METHOD_WOOLF_LOGIT":
            suffix, orv, lo, hi = woolf_logit(a, b, c, d, z)
        else:
            suffix = "BAPTISTA_PIKE"
            lo, hi = odds_ratio_exact(a, b, c, d, level)
        out["oddsRatioModel"] = {"ciMethod": "CI_PROPORTIONS_RATIO_METHOD_" + suffix,
                                 "oddsRatio": {"value": _num(orv), "ci": _ci(lo, hi, level)},
                                 "oddsRatioReciprocal": {"value": _num(_div(1, orv)), "ci": _ci(_div(1, hi), _div(1, lo), level)}}
    if calc.get("proportions", {}).get("calculate"):
        pm = calc["proportions"].get("ciMethod", "CI_PROPORTION_METHOD_WILSON_BROWN")

        def prop(x, n):
            lo, hi = proportion_ci(pm, x, n, z, alpha) if n else (math.nan, math.nan)
            return {"value": _num(_div(x, n)), "ci": _ci(lo, hi, level)}

        sens, spec = prop(a, a + c), prop(d, b + d)
        out["proportionsModel"] = {"ciMethod": pm,
                                   "sensitivity": sens, "specificity": spec,
                                   "positivePredictiveValue": prop(a, a + b), "negativePredictiveValue": prop(d, c + d),
                                   "likelihoodRatio": "undefined" if "undefined" in (sens["value"], spec["value"]) or spec["value"] == 1 else sens["value"] / (1 - spec["value"])}
    out["dataSummary"] = {"rowCount": float(nr), "colCount": float(nc)}
    return out
