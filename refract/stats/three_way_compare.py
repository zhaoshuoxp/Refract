"""Comparisons after a three-way ANOVA (postTests.pairwiseTests.meansDesignType COMPARE_CELLS: every
combination of row and data set; COMPARE_ROWS: the levels of the row factor), with Prism's result keys
(verified against Prism 11.1, E-anova-posttests).

Ordinary design, and any design with sphericity assumed: least-squares means and a pooled error. Repeated
measures without that assumption: two means of the same subjects by their paired differences, two of different
subjects by a Welch t test, both from the values themselves. A single matched factor with two levels has no
sphericity to assume, so it is treated as assumed.
"""

from __future__ import annotations

import math

import numpy as np

from . import multiple_comparisons as MC
from ._scipy import stats
from .numeric import DERIVED_ULPS, differences_kind, reference
from .three_way_rm import _contrast, subsets

# Prism's two choices whose pairs are given (its dialog offers them for a table of two rows; E-three-way-pairs)
GIVEN = {"COMPARE_CELLS_THAT_DIFFER_BY_SINGLE_FACTOR": ("r", "a", "b"), "COMPARE_CELLS_BY_ROWS_WITHIN_COLUMNS": ("r",)}
DESIGNS = ("COMPARE_CELLS", "COMPARE_ROWS", *GIVEN)


def _paired(a: np.ndarray, b: np.ndarray) -> tuple:
    """(difference, SE, df, kind, the two samples) of paired values; kind: None, "few", "zero" or "flat"."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    n = len(a)
    ends = [(float(v.mean()) if n else None, n) for v in (a, b)]
    d = a - b
    if n < 2:
        return float(d[0]) if n else None, 0.0, 0.0, "few", ends
    kind = differences_kind(b, a)
    if kind == "zero":
        return 0.0, 0.0, float(n - 1), kind, ends
    if kind == "flat":
        return float(d.mean()), 0.0, float(n - 1), kind, ends
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(n)), float(n - 1), None, ends


def _welch(a: np.ndarray, b: np.ndarray, ref: float) -> tuple:
    a, b = a[np.isfinite(a)] - ref, b[np.isfinite(b)] - ref
    ends = [(float(v.mean()) + ref if len(v) else None, len(v)) for v in (a, b)]
    if min(len(a), len(b)) < 2:
        return ends[0][0] - ends[1][0] if len(a) and len(b) else None, 0.0, 0.0, "few", ends
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    d = float(a.mean() - b.mean())
    if not va + vb > 0:
        return d, 0.0, float(len(a) + len(b) - 2), "flat" if d else "zero", ends
    return d, math.sqrt(va + vb), float((va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))), None, ends


def _strata_df(diff: str, w: str, df: dict[str, float], missing: bool) -> float:
    """The df of the strata pooled for two cells of the same subjects that differ in the factors diff. In a
    fully matched design Prism 11.1 leaves out some of them (not from the error itself): the subject's
    interactions with "AB vs CD" or, with missing values, the one with rows x "AC vs BD" (verified)."""
    out = 0.0
    for v in subsets(w):
        if not set(v) & set(diff):
            continue
        if w == "rab" and (v == "rb" if missing else v in ("ra", "ab")):
            continue
        out += df[v]
    return out


def compare(pw: dict, x: np.ndarray, titles: list[str], rows_used: list[int], row_titles: list[str] | None, *,
            w: str = "", sphericity: bool = True, strata: dict | None = None, fit: dict | None = None,
            error: tuple[float, float] | None = None) -> dict | None:
    """x[row, a, b, replicate] (NaN: missing). w: the factors within subjects ("" for the ordinary design).
    strata: {"" or within effect: (SS, df)} of a complete repeated-measures table; fit: the mixed model of one
    with missing values; error: (residual MS, df) of the ordinary design. None: nothing to compare."""
    md = pw.get("meansDesignType", "NO_TESTS")
    if md == "NO_TESTS":
        return None
    if md not in DESIGNS:
        raise NotImplementedError(f"three-way ANOVA comparisons {md}")
    s = MC.settings(pw)
    pd_ = pw.get("pairwiseDesign") or {}
    if md not in GIVEN and s["design"] not in ("ALL_VS_ALL", "CONTROL_VS_ALL", "SELECTED_VS_SELECTED"):
        return None
    kr = x.shape[0]
    if md in GIVEN and kr != 2:
        raise ValueError("three-way ANOVA: these comparisons need a table of two rows")
    n = np.isfinite(x).sum(axis=3)
    pooled = sphericity or w in ("a", "b") or not w

    def rid(i):
        r = rows_used[i]
        return {"row": {"idx": r, "title": row_titles[r] if row_titles and r < len(row_titles) else ""}}

    def cid(j):
        return {"col": {"title": titles[j] if j < len(titles) else "", "idx": j}}

    def place(ref: dict) -> int | None:
        r = ((ref or {}).get("row") or {}).get("idx", rows_used[0])
        c = ((ref or {}).get("col") or {}).get("idx", 0)
        if r not in rows_used or not 0 <= c < 4:
            return None
        i = rows_used.index(r)
        return i if md == "COMPARE_ROWS" else i * 4 + c

    if md == "COMPARE_ROWS":
        if kr < 3:  # two rows: the ANOVA's own test (verified)
            return None
        items = [(i, None) for i in range(kr)]
        ids, keys = [rid(i) for i in range(kr)], [f"row{i}" for i in range(kr)]
        values = [x[i].reshape(-1) for i in range(kr)]
        size = [int(n[i].sum()) for i in range(kr)]
    else:
        items = [(i, j) for i in range(kr) for j in range(4)]
        ids, keys = [{**cid(j), **rid(i)} for i, j in items], [f"col{j}|row{i}" for i, j in items]
        values = [x[i, j // 2, j % 2] for i, j in items]
        size = [int(n[i, j // 2, j % 2]) for i, j in items]
    k = len(items)
    control = place(pd_.get("controlID") or {})
    if md not in GIVEN and s["design"] == "CONTROL_VS_ALL" and control is None:
        raise ValueError("three-way ANOVA: the control chosen for the comparisons has no values")

    def factors(p, q) -> str:
        (i1, j1), (i2, j2) = items[p], items[q]
        return ("r" if i1 != i2 else "") + ("" if j1 is None or j1 // 2 == j2 // 2 else "a") + \
            ("" if j1 is None or j1 % 2 == j2 % 2 else "b")

    if md in GIVEN:
        prs = [pr for pr in MC.pairs(k, "ALL_VS_ALL", 0) if factors(*pr) in GIVEN[md]]
    elif s["design"] == "SELECTED_VS_SELECTED":
        ends = [[place(q) for q in p] for p in pd_.get("selectedPairIDList") or [] if isinstance(p, list) and len(p) == 2]
        prs = [(a, b) for a, b in ends if a is not None and b is not None and a != b]
    else:
        prs = MC.pairs(k, s["design"], control or 0)
    if not prs:
        return None
    ref = reference(x[np.isfinite(x)])
    mean = np.nanmean(x - ref, axis=3)
    est = [float(mean[i].mean()) if j is None else float(mean[i, j // 2, j % 2]) for i, j in items]
    if fit is not None and pooled:
        lm = np.array([fit["row"]((i, None, None) if j is None else (i, j // 2, j % 2)) for i, j in items])
        beta = fit["beta"].copy()
        beta[0] -= ref
        est = [float(v) for v in lm @ beta]

    def test(p, q) -> tuple:
        ends = [(est[p] + ref, size[p]), (est[q] + ref, size[q])]
        diff = factors(p, q)
        same = set(diff) <= set(w)  # the same subjects at both
        if not pooled:
            return _paired(values[p], values[q]) if same else _welch(values[p], values[q], ref)
        d = est[p] - est[q]
        if fit is not None:
            se = math.sqrt(float((lm[p] - lm[q]) @ fit["cov"] @ (lm[p] - lm[q])))
            if md == "COMPARE_ROWS":
                df = fit["df"]["r"]
            else:
                df = _strata_df(diff, w, fit["strata"], True) if same else float(int(n.sum()) - n.size)
                if not same and w in ("ab", "ra"):  # Prism leaves the subjects' own df out here (verified)
                    df -= fit["strata"][""]
            return d, se, df, None if df > 0 else "few", ends  # (no df: the missing values leave no error)
        inv = [float((1 / n[i]).sum()) / 16 if j is None else 1 / n[i, j // 2, j % 2] for i, j in (items[p], items[q])]
        if not w:
            ms, df = error
        elif md == "COMPARE_ROWS":
            ss, df = strata["r" if "r" in w else ""]
            ms = ss / df
        else:
            if same:  # each stratum by its share of the difference between the two cells
                ks = dict(zip("rab", x.shape[:3], strict=True))
                d_ = np.zeros([ks[f] for f in w])
                for sign, (i, j) in ((1.0, items[p]), (-1.0, items[q])):
                    at = {"r": i, "a": j // 2, "b": j % 2}
                    d_[tuple(at[f] for f in w)] += sign
                ms = sum(float(((_contrast(v, w, ks) @ d_.ravel()) ** 2).sum()) / 2 * strata[v][0] / strata[v][1]
                         for v in subsets(w))
            else:
                ms = sum(q_[0] for q_ in strata.values()) / sum(q_[1] for q_ in strata.values())
            df = _strata_df(diff, w, {v: q_[1] for v, q_ in strata.items()}, False) if same else \
                sum(q_[1] for q_ in strata.values())
        se = math.sqrt(ms * sum(inv))
        kind = None if se > 0 else "zero" if abs(d) <= DERIVED_ULPS * float(np.abs(est).max(initial=0.0)) else "flat"
        return d, se, df, kind, ends

    raw, samples, few, zero, flat = [], {}, {}, set(), set()
    for p, q in prs:
        d, se, df, kind, samples[(p, q)] = test(p, q)
        if kind in ("few", "zero"):
            few[(p, q)] = d if kind == "few" else 0.0
            if kind == "zero":
                zero.add((p, q))
            continue
        if kind == "flat":
            flat.add((p, q))
        t = abs(d) / se if se > 0 else math.inf
        raw.append((p, q, float(d), float(se), float(t), float(df), float(2 * stats.t.sf(t, df)) if se > 0 else 0.0))
    lam = [math.sqrt(size[q] / (size[q] + size[p])) for p, q in prs] if s["method"] == "DUNNET" else None
    tests, name, _ = MC.adjust_family(raw, s["method"], s["mc_type"], s["alpha"], k, np.array(est), prs, lam,
                                      s["discovery_level"], q_level_quirk=False, m_family=len(prs), fdr_test=s["fdr_test"])
    for pr in flat:  # a constant difference: as the two-way comparisons
        tests[pr] = {**tests[pr], "status": "SD_ZERO", "statistic": "+inf" if s["method"] == "TUKEY" and
                     s["mc_type"] == "STATISTICAL" else MC.UNDEFINED_P}
    status = "VALID"
    if few:
        status = MC._untestable(tests, few, prs, raw, s["alpha"], s["method"], s["mc_type"], zero)
    nested: dict[str, dict] = {}
    for (p, q), t in tests.items():
        for side, at, (m, c) in zip(("sample1", "sample2"), (p, q), samples[(p, q)], strict=True):
            t[side] = {"id": ids[at], "value": MC.sample_value(m, c)}
        if s["swap"]:
            t, p, q = MC.swapped(t), q, p
        nested.setdefault(keys[p], {"id": ids[p], "value": {}})["value"][keys[q]] = {"id": ids[q], "value": t}
    return {"status": status, "method": name, "comparisonCount": len(tests), "tests": nested}
