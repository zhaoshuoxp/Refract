"""Survival analysis (Prism: SURVIVAL): Kaplan-Meier per group, curve
comparison (log-rank / Mantel-Cox, Gehan-Breslow-Wilcoxon, log-rank test for
trend), hazard ratios and median survival ratios, data summary.

Input: one survival table: x[r] = time of subject r, groups[g][r] = event
code (1 event, 0 censored, None blank) of subject r in group g.
"""

from __future__ import annotations

import math

import numpy as np

from ._scipy import stats
from .numeric import stored


def _ratio_exp(log_value: float) -> float | str:
    """An extreme imbalance can put an estimate or a single CI limit outside float range."""
    try:
        return math.exp(log_value)
    except OverflowError:
        return "+inf"


def _p(value: float, alpha: float) -> dict:
    return {"value": float(value), "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


def _subjects(x, codes, event=1, censor=0):
    """Times and event flags of the subjects with a valid code. A time of zero or less is not a time:
    Prism counts such a row as impossible data (verified for 0, Prism 11.1, E-audit4)."""
    t, e = [], []
    for xi, ci in zip(x, codes, strict=False):
        if ci is None or xi is None or xi <= 0:
            continue
        if ci == event:
            t.append(float(xi)); e.append(1)
        elif ci == censor:
            t.append(float(xi)); e.append(0)
    return np.array(t), np.array(e, int)


def kaplan_meier(t: np.ndarray, e: np.ndarray, level: float = 95.0):
    """[(time, at risk, events, censored, S, Greenwood var of log S)] at each distinct time."""
    rows = []
    s, gw = 1.0, 0.0
    for u in np.unique(t):
        n = int((t >= u).sum())
        d = int(((t == u) & (e == 1)).sum())
        c = int(((t == u) & (e == 0)).sum())
        if d:
            s *= 1 - d / n
            gw += d / (n * (n - d)) if n > d else math.inf
        rows.append((float(u), n, d, c, s, gw))
    return rows


def _ci_loglog(s: float, gw: float, z: float) -> tuple[float, float]:
    """Asymmetrical CI of S (log(-log) transform, Kalbfleisch-Prentice)."""
    if s <= 0 or s >= 1 or not math.isfinite(gw):
        return (s, s) if s <= 0 else (1.0, 1.0)
    se = math.sqrt(gw) / abs(math.log(s))
    return s ** math.exp(z * se), s ** math.exp(-z * se)


HALF_TOL = 1e-12  # S counts as exactly 0.5 within this (rounding of the product limit)


def _tables(params: dict, subj, kms, titles: list[str], z: float) -> dict:
    """Prism's result tables: one X column for every curve, 0 and then every subject's time; a curve has a
    value at its own subjects' times. calc.tabulate EVENT: the proportion surviving, CENSOR: that of deaths;
    calc.probabilityAs PERCENTAGE | FRACTION; graph.errorBars SE | CI (calc.ciMethod ASYMMETRICAL: the
    log-log interval, SYMMETRICAL: Greenwood's standard error times z), given where a death happened."""
    calc = params.get("calc") or {}
    scale = 1.0 if calc.get("probabilityAs") == "FRACTION" else 100.0
    deaths = calc.get("tabulate") == "CENSOR"
    errors = (params.get("graph") or {}).get("errorBars", "NONE")
    names = {"SE": ("", " SEM"), "CI": ("", " +", " -")}.get(errors, ("",))
    times = [0.0, *sorted({r[0] for km in kms for r in km})]
    out = {}

    def add(view, columns, cell):
        cols = []
        for (t, _e), km in zip(subj, kms, strict=True):
            at = {r[0]: r for r in km}
            if len(t):
                at[0.0] = (0.0, len(t), 0, 0, 1.0, 0.0)
            cols.append([cell(at[u]) if u in at else [None] * len(columns) for u in times])
        out[view] = {"columns": ["X", *(f"{g}{c}" for g in titles for c in columns)], "row_titles": None,
                     "rows": [[u, *(v for c in cols for v in c[r])] for r, u in enumerate(times)]}

    def proportion(r):
        _t, _n, d, _c, s, gw = r
        shown = [scale * (1 - s if deaths else s)]
        se = s * math.sqrt(gw) if d and s > 0 and math.isfinite(gw) else None
        if errors == "SE":
            return [*shown, None if se is None else scale * se]
        if errors == "CI":
            if se is None:
                return [*shown, None, None]
            lo, hi = ((max(0.0, s - z * se), min(1.0, s + z * se)) if calc.get("ciMethod") == "SYMMETRICAL"
                      else _ci_loglog(s, gw, z))
            more = [scale * (hi - s), scale * (s - lo)]
            return [*shown, *(reversed(more) if deaths else more)]
        return shown

    add("Survival proportions", names, proportion)
    add("# at risk", ("",), lambda r: [float(r[1])])
    add("# deaths/events", ("",), lambda r: [float(r[2])])
    add("# censored subjects", ("",), lambda r: [float(r[3])])
    return out


def blank_columns(tables: dict, kept: list[int], n: int) -> dict:
    """The result tables of the kept data sets, with an empty column for each of the n that has no subject."""
    out = {}
    for view, t in tables.items():
        w = (len(t["columns"]) - 1) // len(kept)

        def spread(row, blank, w=w):
            return [row[0], *(v for i in range(n) for v in (
                row[1 + kept.index(i) * w:1 + (kept.index(i) + 1) * w] if i in kept else [blank] * w))]
        out[view] = {**t, "columns": spread(t["columns"], ""), "rows": [spread(r, None) for r in t["rows"]]}
    return out


def median_survival(km, z: float):
    """Median and its CI, as Prism:
    - median = first time with S <= 0.5; when S is exactly 0.5 there, the
      average of that time and the next event time (the last time on the
      curve when no event follows); "undefined" (inf) when S stays above 0.5;
    - CI (Brookmeyer & Crowley): first times at which the lower / upper limit
      of the log-log band reaches 0.5; points with S = 0 (no band) are skipped,
      so an upper limit that never reaches 0.5 is +inf."""
    med = math.inf
    for i, r in enumerate(km):
        if r[4] <= 0.5 + HALF_TOL:  # S is a running product: 0.5 may come out as 0.5000000000000001
            med = r[0]
            if abs(r[4] - 0.5) <= HALF_TOL:
                # the midpoint with the next event time, or with the last time on the curve when only
                # censored subjects follow (verified, Prism stores that average)
                nxt = next((q[0] for q in km[i + 1:] if q[2] > 0), km[-1][0])
                med = r[0] + (nxt - r[0]) / 2
            break
    band = [(r[0], *_ci_loglog(r[4], r[5], z)) for r in km if r[4] > 0]
    lo = next((t for t, lower, _ in band if lower <= 0.5), math.inf)
    hi = next((t for t, _, upper in band if upper <= 0.5), math.inf)
    return med, lo, hi


def _logrank_parts(groups, weight: str = "logrank"):
    """O - E vector and covariance for k groups (weights: 1 = log-rank,
    n at risk = Gehan-Breslow-Wilcoxon)."""
    k = len(groups)
    allt = np.unique(np.concatenate([g[0][g[1] == 1] for g in groups if len(g[0])]))
    oe = np.zeros(k)
    v = np.zeros((k, k))
    o = np.zeros(k)
    ex = np.zeros(k)
    for u in allt:
        n = np.array([(g[0] >= u).sum() for g in groups], float)
        d = np.array([((g[0] == u) & (g[1] == 1)).sum() for g in groups], float)
        nt, dt = n.sum(), d.sum()
        if nt == 0:
            continue
        w = 1.0 if weight == "logrank" else nt
        e = n * dt / nt
        oe += w * (d - e)
        o += d
        ex += e
        if nt > 1:
            f = dt * (nt - dt) / (nt - 1)
            v += w * w * f * (np.diag(n / nt) - np.outer(n, n) / nt ** 2)
    return oe, v, o, ex


def _chi2(oe, v):
    """The log-rank (or Gehan-Breslow-Wilcoxon) chi-square of k groups and its df, or None when the
    curves cannot be compared. A group never at risk at an event time (every subject censored before
    the first event, or no event among the groups at all) has no variance and contributes nothing to
    O - E: it is left out and the df is the rank of the covariance of the others (the generalised
    inverse, as R's survdiff), instead of solving a singular system (fourth external review H26,
    H27). None when fewer than two groups have variance: no test (never a statistic of 0/0)."""
    keep = np.flatnonzero(np.diag(v) > 0)
    if len(keep) < 2:
        return None
    a, b = oe[keep][:-1], v[np.ix_(keep, keep)][:-1, :-1]
    if len(a) == 1:
        return float(a[0] ** 2 / b[0, 0]), 1
    rank = int(np.linalg.matrix_rank(b))
    if rank == len(a):
        return float(a @ np.linalg.solve(b, a)), len(a)
    return float(a @ np.linalg.pinv(b) @ a), rank  # groups at risk at disjoint event times


def survival(params: dict, x, groups, titles: list[str]) -> dict:
    d = params.get("data", {})
    calc = params.get("calc", {})
    ev, ce = d.get("eventCode", 1), d.get("censorCode", 0)
    level = calc.get("ciLevel", 95.0)
    z = stats.norm.ppf(1 - (1 - level / 100) / 2)
    alpha = 1 - level / 100  # Prism ties the P-value level to the CI level
    subj = [_subjects(x, g, ev, ce) for g in groups]
    warnings = []
    if any(xi is not None and xi <= 0 and any(r < len(g) and g[r] in (ev, ce) for g in groups)
           for r, xi in enumerate(x)):
        warnings.append("X_NOT_TIME")  # verified (a coded subject at time 0)
    if any(c not in (None, ev, ce) for g in groups for c in g[:len(x)]):  # left out, whatever
        warnings.append("Y_NOT_VALID_CODE")  # data.treatUndefinedValuesAs says (verified)
    out: dict = {"status": {"error": "VALID", "warning": warnings}}
    # the curves are compared over the data sets that have subjects (an empty data set is
    # not a group, as in the ANOVAs); with no event at all there is nothing to compare
    live = [s for s in subj if len(s[0])]
    if len(live) < 2:  # one curve (or none): nothing to compare (verified: every single-curve analysis)
        warnings.append("NOT_ENOUGH_DATA_FOR_LOGRANK_TEST")
    k = len(live) if len(live) >= 2 and _chi2(*_logrank_parts(live)[:2]) is not None else 0
    cc = {}
    if len(live) >= 2 and not k:
        # curves with subjects but no variance to compare (no curve but one at risk at any event time, or
        # no event at all): no test, said so (Prism 11.1 stores chi-square 0 and P 1 for two such curves,
        # E-audit6; Refract treats it as the pairwise tests of curves without events: H26)
        if calc.get("logrankTest", True):
            cc["logrankMantelCoxTest"] = {"status": "NOT_ENOUGH_DATA"}
        if calc.get("twoGroupsGehanBreslowWilcoxonTest", True) if len(live) == 2 else calc.get("gehanBreslowWilcoxonTest", False):
            cc["gehanBreslowWilcoxonTest"] = {"status": "NOT_ENOUGH_DATA"}
    if k >= 2 and calc.get("logrankTest", True):
        oe, v, o, ex = _logrank_parts(live)
        chi, df = _chi2(oe, v)
        if calc.get("logrankTestMethod") == "CONSERVATIVE" and k >= 3:  # sum of (O - E)^2 / E, below the
            # variance-based one (Prism ignores the choice for two curves, verified)
            seen = ex > 0
            chi, df = float((oe[seen] ** 2 / ex[seen]).sum()), int(seen.sum()) - 1
        cc["logrankMantelCoxTest"] = {"status": "VALID", "chiSquared": chi, "df": float(df), "pValue": _p(stats.chi2.sf(chi, df), alpha)}
    if k >= 2 and (calc.get("twoGroupsGehanBreslowWilcoxonTest", True) if k == 2 else calc.get("gehanBreslowWilcoxonTest", False)):
        oe_w, v_w, _, _ = _logrank_parts(live, "gehan")
        chi, df = _chi2(oe_w, v_w)
        cc["gehanBreslowWilcoxonTest"] = {"status": "VALID", "chiSquared": chi, "df": float(df), "pValue": _p(stats.chi2.sf(chi, df), alpha)}
    if k >= 3 and calc.get("logrankTestForTrend", True):
        sc = np.arange(1, k + 1, dtype=float)
        oe, v, _, ex = _logrank_parts(live)
        num = float(sc @ oe)
        den = float(sc @ v @ sc)
        if calc.get("logrankTestForTrendMethod") == "CONSERVATIVE" and den > 0:  # the variance from E alone
            den = float(sc ** 2 @ ex - (sc @ ex) ** 2 / ex.sum())
        if den > 0:  # (v has variance in at least two groups with different scores here)
            chi = num * num / den
            cc["logrankTestForTrend"] = {"status": "VALID", "chiSquared": chi, "df": 1.0, "pValue": _p(stats.chi2.sf(chi, 1), alpha)}
        else:
            cc["logrankTestForTrend"] = {"status": "NOT_ENOUGH_DATA"}
    if cc:
        out["curveComparison"] = cc
    kms = [kaplan_meier(t, e, level) for t, e in subj]
    meds = [median_survival(km, z) for km in kms]
    if k == 2 and len(groups) == 2:
        oe, v, o, ex = _logrank_parts(subj)
        zr = 1.96  # Prism's ratio intervals are always 95% with z = 1.96 (labelled with ciLevel)
        events = [int(e.sum()) for _, e in subj]

        def ratio(a, b, sign):
            r = {}
            ma, mb = meds[a][0], meds[b][0]
            if math.isfinite(ma) and math.isfinite(mb) and ma > 0 and mb > 0 and events[a] and events[b]:
                mr = ma / mb
                margin = zr * math.sqrt(1 / events[a] + 1 / events[b])
                log_ratio = math.log(ma) - math.log(mb)
                r["medianSurvivalRatio"] = stored(mr)
                r["medianSurvivalRatioConfidenceInterval"] = {
                    "lower": _ratio_exp(log_ratio - margin), "upper": _ratio_exp(log_ratio + margin), "level": level
                }
            # Mantel-Haenszel: exp((O-E)/V), CI exp(... +- z / sqrt(V)) for group a vs b
            va = v[0, 0]
            lmh = sign * oe[0] / va
            r["mantelHaenszelHazardRatio"] = _ratio_exp(lmh)
            margin = zr / math.sqrt(va)
            r["mantelHaenszelHazardRatioConfidenceInterval"] = {
                "lower": _ratio_exp(lmh - margin), "upper": _ratio_exp(lmh + margin), "level": level
            }
            if not (ex[a] > 0 and ex[b] > 0 and o[a] > 0 and o[b] > 0):
                return r
            hr = (o[a] / ex[a]) / (o[b] / ex[b])
            se = math.sqrt(1 / ex[a] + 1 / ex[b])
            r["logrankHazardRatio"] = hr
            log_hr = math.log(hr)
            r["logrankHazardRatioConfidenceInterval"] = {
                "lower": _ratio_exp(log_hr - zr * se), "upper": _ratio_exp(log_hr + zr * se), "level": level
            }
            return r

        ids = [{"col": {"title": titles[i], "idx": i}} for i in range(2)]
        out["ratios"] = {"ratio": {"id": [ids[0], ids[1]], "value": ratio(0, 1, 1)},
                         "ratioReciprocal": {"id": [ids[1], ids[0]], "value": ratio(1, 0, -1)}}
    nrows = len(x)
    summ = {}
    for i, g in enumerate(groups):
        t, e = subj[i]
        blank = sum(1 for c in g if c is None) + max(0, nrows - len(g))
        med, lo, hi = meds[i]

        def f(v):
            return float(v) if math.isfinite(v) else "+inf"

        v = {"rowCount": float(nrows), "blankRowCount": float(blank),
             "impossibleDataRowCount": float(len(g) - blank - len(t) + max(0, nrows - len(g))),
             "censoredCount": float((e == 0).sum()), "eventCount": float((e == 1).sum())}
        if math.isfinite(med):
            # computed at ciLevel, but Prism 11.1 labels it 95 whatever the level (reproduced)
            v["medianSurvival"] = float(med)
            v["medianSurvivalCI"] = {"lower": f(lo), "upper": f(hi), "level": 95.0}
        else:
            v["medianSurvival"] = "undefined"
        summ[f"col{i}"] = {"id": {"col": {"title": titles[i], "idx": i}}, "value": v}
    out["dataSummary"] = summ
    out["_tables"] = _tables(params, subj, kms, titles, z)
    pt = params.get("postTests") or {}
    if pt.get("type") == "PAIRWISE_TESTS" and k >= 3 and k == len(groups) and params.get("_mv"):  # Prism: Multiple-variables tables only
        out["multipleComparisons"] = _pairwise(pt.get("pairwiseTests") or {}, subj, meds, titles)
    return out


MC_LABEL = {"HOLM_SIDAK": "Holm-Šídák", "BONFERRONI_SIDAK": "Bonferroni-Šídák", "BONFERRONI_DUNN": "Bonferroni-Dunn"}


def _pairwise(pw: dict, subj, meds, titles: list[str]) -> dict:
    """Post tests: a log-rank test of each pair of curves (the control against each other group,
    or every pair), its P value corrected for the family (Holm-Šídák, Šídák, Bonferroni-Dunn or none).
    Verified against Prism's own sample (control vs. all, Holm-Šídák)."""
    from .multiple_comparisons import _holm_sidak, pairs, sidak

    design = (pw.get("pairwiseDesign") or {})
    control = design.get("controlID") or {}
    if design.get("type") == "CONTROL_VS_ALL" and (control.get("var") or {}).get("factorList"):  # (a level found names its group)
        raise ValueError(f"the control group {control['var']['factorList'][0].get('value')} has no values: change the "
                         "parameters to choose again")
    ctl = (control.get("col") or {}).get("idx", 0)
    sel = [((a.get("col") or {}).get("idx"), (b.get("col") or {}).get("idx"))
           for a, b in (design.get("selectedPairIDList") or []) if isinstance(a, dict) and isinstance(b, dict)]
    todo = pairs(len(subj), design.get("type", "ALL_VS_ALL"), int(ctl or 0), sel)
    mc = pw.get("multipleComparisons") or {}
    kind = mc.get("type", "STATISTICAL")
    test = (mc.get("statistical") or {}).get("test", "HOLM_SIDAK")
    alpha = float(((mc.get("statistical") or {}).get("options") or {}).get("significanceLevel", 0.05)) \
        if kind != "NO_CORRECTION" else float(((mc.get("noCorrection") or {}).get("options") or {}).get(
            "significanceLevel", 0.05))
    # a pair of curves with no variance (no event in either group while both are at risk: H26) has no
    # log-rank test: it is reported as such and left out of the correction's family and the count
    stat, raw = [], []
    for a, b in todo:
        oe, v, _, _ = _logrank_parts([subj[a], subj[b]])
        r = _chi2(oe, v)
        stat.append(None if r is None else r[0])
        raw.append(None if r is None else float(stats.chi2.sf(r[0], r[1])))
    valid = [p for p in raw if p is not None]
    m = len(valid)
    if kind == "NO_CORRECTION":
        adj_valid = valid
    elif test == "HOLM_SIDAK":  # (BONFERRONI and SIDAK are not Prism's names here: it stores UNKNOWN)
        adj_valid = _holm_sidak(valid) if valid else []
    elif kind == "STATISTICAL" and test in ("BONFERRONI_SIDAK", "BONFERRONI_DUNN"):
        adj_valid = [min(1.0, m * p if test == "BONFERRONI_DUNN" else sidak(p, m)) for p in valid]
    else:
        raise NotImplementedError(f"survival post tests corrected by {kind} {test}")
    it = iter(adj_valid)
    adj = [None if p is None else next(it) for p in raw]
    tests: dict = {}
    for (a, b), chi, p in zip(todo, stat, adj, strict=True):
        ida, idb = ({"col": {"title": titles[i], "idx": i}} for i in (a, b))

        def sample(i):
            med = meds[i][0]
            return {"id": {"col": {"title": titles[i], "idx": i}},
                    "value": {"median": float(med) if math.isfinite(med) else "undefined", "n": int(subj[i][1].sum())}}  # n: the group's events (Prism)
        entry = tests.setdefault(f"col{a}", {"id": ida, "value": {}})
        if p is None:
            value = {"status": "NOT_ENOUGH_DATA", "statistic": "undefined", "df": 1.0,
                     "pValueAdjusted": {"value": "undefined", "level": alpha, "isSignificant": False,
                                        "state": "P_VALUE_EQUAL"}}
        else:
            value = {"status": "VALID", "statistic": chi, "df": 1.0, "pValueAdjusted": _p(p, alpha)}
        entry["value"][f"col{b}"] = {"id": idb, "value": {**value, "sample1": sample(a), "sample2": sample(b)}}
    label = "No correction" if kind == "NO_CORRECTION" else MC_LABEL.get(test, test.replace("_", " ").title())
    return {"status": "VALID", "method": label, "comparisonCount": m,
            "significantCount": sum(1 for p in adj_valid if p < alpha), "tests": tests}
