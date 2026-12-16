"""Regression tests for the fourth external review, model and survival analyses (H03-H08, H18-H23,
H26, H27, H31): each finding's original case, a nearby valid input, a difficult or invalid input and
the sibling paths that share its routine, checked against independent references (statsmodels Logit,
OLS and PHReg, a hand-written log-rank test, exact rational arithmetic, numpy) and on the fields a user
sees (status, significance, counts, labels). A seeded sweep adds constants to the predictors of every
regression-type analysis. Synthetic data only; values marked "Prism" were read from Prism 11.1's
results for the same synthetic tables (tools/audit_parity.py, set j; docs/experiments.md, E-audit6)."""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import statsmodels.api as sm
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, inputs, report
from refract.stats import survival as SV
from refract.stats.numeric import finite


def _table(*columns, x=None, kind="column", titles=None):
    sets = [DataSet((titles[i] if titles else chr(65 + i)), [["" if v is None else str(v) for v in col]])
            for i, col in enumerate(columns)]
    return DataTable("T", kind if x is None else "xy", "y_single", sets, max(len(c) for c in columns),
                     x=DataSet("X", [["" if v is None else str(v) for v in x]], role="X") if x is not None else None)


def _run(t, key, sets=None, **opts):
    choice = catalog.by_key(key)
    return inputs.run(choice.analysis_class, catalog.build(choice, opts, t, sets), t, sets)


def _configured(t, key, change, sets=None, **opts):
    choice = catalog.by_key(key)
    params = catalog.build(choice, opts, t, sets)
    change(params)
    return inputs.run(choice.analysis_class, params, t, sets)


def _leaves(d, path=""):
    """Every (path, leaf) of a results tree."""
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _leaves(v, f"{path}/{i}")
    else:
        yield path, d


def _no_nonfinite(d):
    bad = [(p, v) for p, v in _leaves(d) if isinstance(v, float) and not math.isfinite(v)]
    assert not bad, bad[:5]


# --- H26 / H27: log-rank tests of curves without events or never at risk ---------------------------------

def _hand_logrank(a, b):
    """Two-sample log-rank chi-square from first principles, or None without variance."""
    (t1, e1), (t2, e2) = a, b
    times = sorted({t for t, e in zip(t1, e1, strict=True) if e} | {t for t, e in zip(t2, e2, strict=True) if e})
    o = ex = var = 0.0
    for u in times:
        n1 = sum(1 for t in t1 if t >= u)
        n2 = sum(1 for t in t2 if t >= u)
        d1 = sum(1 for t, e in zip(t1, e1, strict=True) if t == u and e)
        d = d1 + sum(1 for t, e in zip(t2, e2, strict=True) if t == u and e)
        n = n1 + n2
        o += d1
        ex += d * n1 / n
        if n > 1:
            var += d * (n - d) / (n - 1) * n1 * n2 / n ** 2
    return (o - ex) ** 2 / var if var > 0 else None


def _holm_sidak(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run_max = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run_max = max(run_max, 1 - (1 - ps[i]) ** (len(ps) - rank))
        out[i] = min(1.0, run_max)
    return out


def _mv_survival(groups: dict, order=None, post="ALL_VS_ALL"):
    """groups: label -> [(time, event)]; rows in `order` (default: by group)."""
    rows = [(t, e, g) for g, subj in groups.items() for t, e in subj]
    if order is not None:
        rows = [rows[i] for i in order]
    t = _table([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], kind="multivariable")
    return _run(t, "mv_survival", x=0, y=1, factor=2, post=post)


def _level_of(ident):
    """The group a pairwise test's id names (a Multiple-variables factor level)."""
    return ident["var"]["factorList"][0]["value"]


def _pairs(mc):
    out = {}
    for e in mc["tests"].values():
        for f in e["value"].values():
            out[frozenset((_level_of(e["id"]), _level_of(f["id"])))] = f["value"]
    return out


def _check_family(groups, mc):
    """The pairwise tests against the hand log-rank test and Holm-Šídák over the testable pairs."""
    pairs = _pairs(mc)
    labels = list(groups)
    chis = {}
    for a, b in itertools.combinations(labels, 2):
        ta = ([t for t, _ in groups[a]], [e for _, e in groups[a]])
        tb = ([t for t, _ in groups[b]], [e for _, e in groups[b]])
        chis[frozenset((a, b))] = _hand_logrank(ta, tb)
    valid = [k for k, c in chis.items() if c is not None]
    adj = dict(zip(valid, _holm_sidak([float(stats.chi2.sf(chis[k], 1)) for k in valid]), strict=True))
    for k, c in chis.items():
        v = pairs[k]
        if c is None:
            assert v["status"] == "NOT_ENOUGH_DATA"
            assert v["statistic"] == "undefined" and v["pValueAdjusted"]["value"] == "undefined"
            assert v["pValueAdjusted"]["isSignificant"] is False
        else:
            assert v["status"] == "VALID"
            assert v["statistic"] == pytest.approx(c, rel=1e-12)
            assert v["pValueAdjusted"]["value"] == pytest.approx(adj[k], rel=1e-10)
            assert v["pValueAdjusted"]["isSignificant"] == (adj[k] < 0.05)
    assert mc["comparisonCount"] == len(valid)
    assert mc["significantCount"] == sum(1 for p in adj.values() if p < 0.05)
    return pairs


def test_h26_two_censored_curves_are_not_compared():
    n = 4
    groups = {"A": [(n + 1 + k, 0) for k in range(n)], "B": [(n + 1 + k, 0) for k in range(n)],
              "C": [(1 + k, 1) for k in range(n)]}
    out = _mv_survival(groups)
    mc = out["multipleComparisons"]
    pairs = _check_family(groups, mc)
    # the audit's case: A vs B has no event, so no P value, no significance, not in the count (was 0.02, 3)
    assert pairs[frozenset("AB")]["status"] == "NOT_ENOUGH_DATA"
    assert mc["comparisonCount"] == 2 and mc["significantCount"] == 2
    _no_nonfinite(out)
    # no star on a graph: the graph's comparisons skip a pair without a numeric P value
    from refract.render.native import comparisons
    starred = {frozenset((_level_of(a), _level_of(b))) for a, b, _ in comparisons(out)}
    assert starred == {frozenset("AC"), frozenset("BC")}
    text = report.report_text(out) if hasattr(report, "report_text") else ""
    assert "nan" not in str(text).lower()


@pytest.mark.parametrize("n", [4, 6, 10])
def test_h26_family_and_count_at_several_group_sizes(n):
    groups = {"A": [(n + 1 + k, 0) for k in range(n)], "B": [(n + 1 + k, 0) for k in range(n)],
              "C": [(1 + k, 1) for k in range(n)]}
    _check_family(groups, _mv_survival(groups)["multipleComparisons"])
    # control vs. the others (control A): A-B unavailable, A-C the only test
    mc = _mv_survival(groups, post="CONTROL_VS_ALL")["multipleComparisons"]
    pairs = _pairs(mc)
    assert set(pairs) == {frozenset("AB"), frozenset("AC")}
    assert pairs[frozenset("AB")]["status"] == "NOT_ENOUGH_DATA"
    assert mc["comparisonCount"] == 1
    raw = stats.chi2.sf(_hand_logrank(([n + 1 + k for k in range(n)], [0] * n), (list(range(1, n + 1)), [1] * n)), 1)
    assert pairs[frozenset("AC")]["pValueAdjusted"]["value"] == pytest.approx(raw, rel=1e-10)


def test_h26_family_does_not_depend_on_the_order_of_groups_or_rows():
    n = 5
    base = {"A": [(n + 1 + k, 0) for k in range(n)], "B": [(n + 1 + k, 0) for k in range(n)],
            "C": [(1 + k, 1) for k in range(n)], "D": [(2 + 2 * k, k % 2) for k in range(n)]}
    ref = None
    for perm in itertools.permutations("ABCD"):
        groups = {g: base[g] for g in perm}
        pairs = _check_family(groups, _mv_survival(groups)["multipleComparisons"])
        got = {k: (v["status"], v["pValueAdjusted"]["value"]) for k, v in pairs.items()}
        if ref is not None:
            assert {k: g[0] for k, g in got.items()} == {k: r[0] for k, r in ref.items()}
            for k, (_, p) in got.items():  # the same up to the order of summation
                assert p == ref[k][1] or p == pytest.approx(ref[k][1], rel=1e-12)
        ref = got
    rows = sum(len(v) for v in base.values())
    for seed in range(3):
        order = np.random.default_rng(seed).permutation(rows)
        _check_family(base, _mv_survival(base, order=order)["multipleComparisons"])


def test_h26_every_pair_testable_is_unchanged():
    """A nearby valid input: every pair has events, the family is the whole set of pairs."""
    groups = {"A": [(3, 1), (5, 0), (7, 1), (9, 1)], "B": [(2, 1), (4, 1), (6, 0), (8, 1)],
              "C": [(1, 1), (2, 1), (3, 1), (10, 0)]}
    mc = _mv_survival(groups)["multipleComparisons"]
    _check_family(groups, mc)
    assert mc["comparisonCount"] == 3


def test_h27_group_censored_before_the_first_event():
    """One group leaves before the first event: its covariance row is zero. The test is taken over the
    groups at risk (df = the covariance's rank), not a singular-matrix error. Prism 11.1 stores
    chi-square 8e307, df 2 and an undefined P (an artefact: KNOWN_FIELDS); its trend test agrees."""
    x = [1, 2, 3, 4, 5]
    t = _table([0, None, None, None, None], [None, 1, None, 1, None], [None, None, 1, None, 0], x=x)
    t.kind = "survival"
    out = _run(t, "survival")
    lr = out["curveComparison"]["logrankMantelCoxTest"]
    ref = _hand_logrank(([2, 4], [1, 1]), ([3, 5], [1, 0]))
    assert lr["status"] == "VALID" and lr["df"] == 1.0
    assert lr["chiSquared"] == pytest.approx(ref, rel=1e-12)
    assert lr["pValue"]["value"] == pytest.approx(stats.chi2.sf(ref, 1), rel=1e-12)
    trend = out["curveComparison"]["logrankTestForTrend"]  # Prism: 0.6153846153846153, P 0.432767580667792
    assert trend["chiSquared"] == pytest.approx(0.6153846153846153, rel=1e-12)
    assert trend["pValue"]["value"] == pytest.approx(0.432767580667792, rel=1e-10)
    _no_nonfinite(out)
    # Gehan-Breslow-Wilcoxon of three curves shares the routine
    choice = catalog.by_key("survival")
    params = catalog.build(choice, {}, t)
    params.setdefault("calc", {})["gehanBreslowWilcoxonTest"] = True
    g = inputs.run(choice.analysis_class, params, t)["curveComparison"]["gehanBreslowWilcoxonTest"]
    assert g["status"] == "VALID" and g["df"] == 1.0 and finite(g["chiSquared"])


def test_h27_rank_and_disjoint_risk_sets():
    """_chi2 directly: full rank equals the usual solve; a never-at-risk group is dropped; groups at risk
    only at disjoint event times give the rank of the covariance as df."""
    grp = [(np.array([1.0, 3.0, 5.0]), np.array([1, 1, 0])), (np.array([2.0, 4.0, 6.0]), np.array([1, 0, 1])),
           (np.array([1.5, 2.5, 7.0]), np.array([1, 1, 1]))]
    oe, v, _, _ = SV._logrank_parts(grp)
    chi, df = SV._chi2(oe, v)
    assert df == 2 and chi == pytest.approx(float(oe[:2] @ np.linalg.solve(v[:2, :2], oe[:2])), rel=1e-12)
    early = (np.array([0.5]), np.array([0]))
    oe2, v2, _, _ = SV._logrank_parts([early, *grp])
    chi2, df2 = SV._chi2(oe2, v2)
    assert (chi2, df2) == pytest.approx((chi, 2), rel=1e-12)
    # a group censored between two event times is at risk at the first only: still full rank after
    # leaving out nothing (risk sets only shrink, so every group at risk later is at risk at the first event)
    mid = (np.array([1.2]), np.array([0]))
    oe3, v3, _, _ = SV._logrank_parts([*grp, mid])
    chi3, df3 = SV._chi2(oe3, v3)
    assert df3 == 3 and chi3 == pytest.approx(float(oe3[:3] @ np.linalg.solve(v3[:3, :3], oe3[:3])), rel=1e-12)
    none = [(np.array([5.0, 6.0]), np.array([0, 0])), (np.array([5.0, 7.0]), np.array([0, 0]))]
    assert SV._chi2(*SV._logrank_parts(none)[:2]) is None


# --- H04: inverse prediction (X-intercept) intervals translate with X ------------------------------------

def _fieller_exact(x, y, y0, tc):
    """The Fieller interval of X where the line reaches y0, in exact rationals except tc and one sqrt."""
    xs, ys = [Fraction(v) for v in x], [Fraction(v) for v in y]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((a - mx) ** 2 for a in xs)
    b = sum((a - mx) * (c - my) for a, c in zip(xs, ys, strict=True)) / sxx
    ss = sum((c - my - b * (a - mx)) ** 2 for a, c in zip(xs, ys, strict=True))
    k = Fraction(tc) ** 2 * ss / (n - 2)
    dy = Fraction(y0) - my
    qa, qb, qc = b * b - k / sxx, -2 * b * dy, dy * dy - k / n
    d = float(qb * qb - 4 * qa * qc)
    return sorted(float(mx) + float((-qb + s * Fraction(math.sqrt(d))) / (2 * qa)) for s in (-1, 1))


@pytest.mark.parametrize("offset", [0, 10 ** 8, 10 ** 9])
def test_h04_x_intercept_interval_translates(offset):
    y = [1, 2, 4, 4, 6, 7, 9, 9]
    x = list(range(8))
    m = _run(_table(y, x=[v + offset for v in x]), "linear")["models"]["col0"]["value"]["model"]["parameters"]
    lo, hi = _fieller_exact(x, y, 0, stats.t.ppf(0.975, 6))
    assert lo == pytest.approx(-1.73249, abs=1e-5) and hi == pytest.approx(-0.13921, abs=1e-5)
    ci = m["X-intercept"]["ci"]
    assert isinstance(ci["lower"], float) and isinstance(ci["upper"], float)
    assert ci["lower"] - offset == pytest.approx(lo, abs=1e-6)
    assert ci["upper"] - offset == pytest.approx(hi, abs=1e-6)
    est = m["X-intercept"]["estimate"]
    assert ci["lower"] <= est <= ci["upper"]
    assert est - offset == pytest.approx(-0.8235294117647, abs=1e-6)


def test_h04_x_value_when_y_and_half_lines_translate():
    """Siblings: 'X when Y = 5' uses the same interval; a non-significant slope gives a half-line that
    must stay a half-line, holding the estimate, at an offset."""
    y = [1, 2, 4, 4, 6, 7, 9, 9]

    def xpar(offset, ys, y0=5.0):
        def change(p):
            p.setdefault("calc", {})["xCI"] = {"enabled": True, "y": y0}
        return _configured(_table(ys, x=[v + offset for v in range(len(ys))]), "linear", change)[
            "models"]["col0"]["value"]["model"]["parameters"]

    base, far = xpar(0, y), xpar(10 ** 8, y)
    for k in ("lower", "upper"):
        assert far["X value when Y"]["ci"][k] - 10 ** 8 == pytest.approx(base["X value when Y"]["ci"][k], abs=1e-6)
    flat = [3.0, 1.0, 4.0, 1.0, 5.0, 2.0]  # slope not significant: the X-intercept set is two half-lines
    b0, b8 = xpar(0, flat)["X-intercept"], xpar(10 ** 8, flat)["X-intercept"]
    assert (b0["ci"]["lower"] == "-inf") == (b8["ci"]["lower"] == "-inf")
    assert (b0["ci"]["upper"] == "+inf") == (b8["ci"]["upper"] == "+inf")
    finite_end = next(k for k in ("lower", "upper") if isinstance(b0["ci"][k], float))
    assert b8["ci"][finite_end] - 10 ** 8 == pytest.approx(b0["ci"][finite_end], abs=1e-5)


def test_h04_line_through_a_fixed_point_translates():
    y = [1.0, 2.5, 4.0, 4.0, 6.0, 7.5]

    def fixed(offset):
        def change(p):
            p.setdefault("model", {}).update(constrainLineToFixedPoint=True, fixedPoint={"x": offset + 0.0, "y": 0.5})
        return _configured(_table(y, x=[offset + v for v in range(1, 7)]), "linear", change)[
            "models"]["col0"]["value"]["model"]["parameters"]["X-intercept"]

    a, b = fixed(0), fixed(10 ** 8)
    assert b["estimate"] - 10 ** 8 == pytest.approx(a["estimate"], abs=1e-6)
    for k in ("lower", "upper"):
        assert b["ci"][k] - 10 ** 8 == pytest.approx(a["ci"][k], abs=1e-6)


# --- H19 / H20: linear regression without a slope; two perfect lines compared ----------------------------

@pytest.mark.parametrize("xs", [[0.1] * 3, [1.0] * 3])
def test_h19_constant_x_is_a_vertical_line(xs):
    v = _run(_table([2, 3, 5], x=xs), "linear")["models"]["col0"]["value"]
    m = v["model"]
    # Prism 11.1 (X = 0.1 x 3): VERTICAL_LINE, "X = 0.1000", slope and Y-intercept undefined,
    # X-intercept 0.10000000000000002 (the binary mean), df 1, R2 1, Sy.x 0
    assert m["status"] == "VERTICAL_LINE"
    assert m["parameters"]["Slope"]["estimate"] == "undefined"
    assert m["parameters"]["Slope"]["significanceTest"]["status"] == "INVALID"
    assert m["parameters"]["Y-intercept"]["estimate"] == "undefined"
    assert m["parameters"]["X-intercept"]["estimate"] == float(np.mean(xs))
    assert m["goodnessOfFit"] == {"df": 1.0, "lfv": 0.0, "r2": 1.0, "syx": 0.0}
    assert v["dataSummary"]["pointsAnalyzed"] == 3.0
    _no_nonfinite(v)


def test_h19_small_genuine_variation_is_fitted():
    m = _run(_table([2, 3, 5], x=[0.1, 0.1, 0.1000001]), "linear")["models"]["col0"]["value"]["model"]
    ref = stats.linregress([0.1, 0.1, 0.1000001], [2, 3, 5])
    assert m["status"] == "COMPLETED"
    # Prism: slope 25000000.002750553, intercept -2499997.5002750554 (its X-intercept interval -inf to +inf)
    assert m["parameters"]["Slope"]["estimate"] == pytest.approx(ref.slope, rel=1e-6)
    assert m["parameters"]["Slope"]["estimate"] == pytest.approx(25000000.002750553, rel=1e-6)
    assert m["parameters"]["X-intercept"]["ci"] == {"lower": "-inf", "upper": "+inf", "level": 95.0}


def test_h19_one_point_or_fixed_point_still_refused():
    with pytest.raises(ValueError, match="two different X"):
        _run(_table([2.0], x=[1.0]), "linear")


def test_h20_two_perfect_lines_compared():
    def change(p):
        p["calc"]["modelComparisonTest"] = True
    out = _configured(_table([1, 2, 3], [2, 4, 6], x=[1, 2, 3]), "linear", change)
    # Prism 11.1: each line PERFECT_FIT, both comparison tests null
    assert out["modelComparisonTests"] == {"slopeTest": None, "interceptTest": None}
    for key, slope in (("col0", 1.0), ("col1", 2.0)):
        m = out["models"][key]["value"]["model"]
        assert m["status"] == "PERFECT_FIT" and m["parameters"]["Slope"]["estimate"] == pytest.approx(slope)
    # a nearby valid input: lines with scatter are compared (ANCOVA from statsmodels OLS)
    xs = [1, 2, 3, 4, 5]
    a, b = [1.1, 1.9, 3.2, 3.9, 5.1], [2.2, 3.8, 6.1, 8.2, 9.9]
    out = _configured(_table(a, b, x=xs), "linear", change)
    x2 = np.array(xs * 2, float)
    g = np.array([0] * 5 + [1] * 5, float)
    yv = np.array(a + b)
    full = sm.OLS(yv, np.column_stack([np.ones(10), x2, g, g * x2])).fit()
    common = sm.OLS(yv, np.column_stack([np.ones(10), x2, g])).fit()
    f = (common.ssr - full.ssr) / (full.ssr / full.df_resid)
    assert out["modelComparisonTests"]["slopeTest"]["f"] == pytest.approx(f, rel=1e-9)
    # and a large X offset does not change it
    far = _configured(_table(a, b, x=[v + 1e8 for v in xs]), "linear", change)
    assert far["modelComparisonTests"]["slopeTest"]["f"] == pytest.approx(f, rel=1e-7)


# --- H03: duplicated predictor titles --------------------------------------------------------------------

def test_h03_duplicate_titles_keep_three_components():
    cols = np.random.default_rng(333).normal(size=(4, 25))
    t = _table(*cols.round(6), kind="multivariable", titles=["y", "X", "X", "X (2)"])
    model = _run(t, "mv_linear", y=0)["models"]["Model 1"]
    comps = model["anovaTable"]["componentList"]
    assert len(comps) == 3
    names = [v["variableName"] for v in model["model"]["parameters"].values()]
    assert names == ["Intercept", "X", "X (3)", "X (2)"]  # the existing "X (2)" keeps its name
    # each component: the drop-one SS of its own column (numpy least squares)
    y = cols[0].round(6)
    xm = np.column_stack([np.ones(25), *cols[1:].round(6)])
    ss_full = float(np.sum((y - xm @ np.linalg.lstsq(xm, y, rcond=None)[0]) ** 2))
    for name, j in (("X", 1), ("X (3)", 2), ("X (2)", 3)):
        red = np.delete(xm, j, axis=1)
        ss_red = float(np.sum((y - red @ np.linalg.lstsq(red, y, rcond=None)[0]) ** 2))
        assert comps[name]["ss"] == pytest.approx(ss_red - ss_full, rel=1e-9)
    ols = sm.OLS(y, xm).fit()
    est = [v["estimate"] for v in model["model"]["parameters"].values()]
    assert est == pytest.approx(list(ols.params), rel=1e-9)


def test_h03_labels_are_distinct_for_logistic_and_unchanged_without_duplicates():
    rng = np.random.default_rng(7)
    xs = rng.normal(size=(3, 40)).round(4)
    yv = (xs[0] + rng.normal(size=40) > 0).astype(int)
    t = _table(yv, *xs, kind="multivariable", titles=["Out", "Dose", "Dose", "Dose (2)"])
    pars = _run(t, "mv_logistic", y=0)["models"]["Model 1"]["model"]["parameters"]
    assert [v["variableName"] for v in pars.values()] == ["Intercept", "Dose", "Dose (3)", "Dose (2)"]
    t2 = _table(yv, *xs, kind="multivariable", titles=["Out", "A", "B", "C"])
    pars2 = _run(t2, "mv_logistic", y=0)["models"]["Model 1"]["model"]["parameters"]
    assert [v["variableName"] for v in pars2.values()] == ["Intercept", "A", "B", "C"]
    t3 = _table(yv, *xs, kind="multivariable", titles=["Out", "Intercept", "B", "C"])  # a predictor named so
    pars3 = _run(t3, "mv_logistic", y=0)["models"]["Model 1"]["model"]["parameters"]
    assert len({v["variableName"] for v in pars3.values()}) == 4


# --- H05 / H22: simple logistic regression -----------------------------------------------------------------

def _logistic(y, x):
    return _run(_table(y, x=x), "logistic")


@pytest.mark.parametrize("offset", [2000, 10 ** 6])
def test_h05_simple_logistic_on_an_offset(offset):
    y = [0, 1, 0, 0, 1, 1]
    x = np.arange(6) + offset
    out = _logistic(y, x)
    m = out["models"]["col0"]["value"]["model"]
    ref = sm.Logit(np.array(y, float), sm.add_constant(np.arange(6.0))).fit(disp=0)
    p = m["parameters"]
    assert m["status"] == "COMPLETED"
    assert p["β1"]["estimate"] == pytest.approx(ref.params[1], rel=1e-8)
    assert p["β1"]["se"] == pytest.approx(ref.bse[1], rel=1e-6)
    # the intercept at X = 0 is the intercept at X = offset moved along the slope
    assert p["β0"]["estimate"] == pytest.approx(ref.params[0] - offset * ref.params[1], rel=1e-8)
    assert m["goodnessOfFit"]["deviance"] == pytest.approx(-2 * ref.llf, rel=1e-10)
    assert p["X when Y=50%"]["estimate"] - offset == pytest.approx(-ref.params[0] / ref.params[1], abs=1e-6)
    # Prism (offset 2000): slope 0.673646890649612, X50 2002.4999999999998, deviance 6.772838038278902
    if offset == 2000:
        assert p["β1"]["estimate"] == pytest.approx(0.673646890649612, rel=1e-9)
        assert m["goodnessOfFit"]["deviance"] == pytest.approx(6.772838038278902, rel=1e-10)
    # the slope's profile interval is unchanged; the intercept's interval is its profile at X = 0
    base = _logistic(y, np.arange(6))["models"]["col0"]["value"]["model"]["parameters"]
    for k in ("lower", "upper"):
        assert p["β1"]["ci"][k] == pytest.approx(base["β1"]["ci"][k], rel=1e-8)
    crit = stats.chi2.ppf(0.95, 1)
    for k in ("lower", "upper"):
        v = p["β0"]["ci"][k]
        constrained = sm.GLM(np.array(y, float), x.reshape(-1, 1).astype(float), family=sm.families.Binomial(),
                             offset=np.full(6, v)).fit()
        assert 2 * (ref.llf - constrained.llf) == pytest.approx(crit, rel=1e-6)
    ors = m["oddsRatios"]
    assert ors["β1"]["estimate"] == pytest.approx(math.exp(ref.params[1]), rel=1e-8)
    assert ors["β0"]["estimate"] == 0.0  # exp(-1349): below the smallest double (Prism: 0.0)
    if offset == 10 ** 6:  # exp of the interval's upper limit overflows: explicit, with a note
        assert ors["β0"]["ci"]["upper"] == "undefined"
        assert any("larger than the largest number" in n for n in out["_notes"])
    _no_nonfinite(out)


def test_h22_zero_slope_has_no_x50():
    out = _logistic([0, 1, 1, 0], range(4))
    m = out["models"]["col0"]["value"]["model"]
    p = m["parameters"]
    # Prism: beta0 = beta1 = 0 (SE 1.6733200530681511, 0.8944271909999159), X50 stored as -1.8e308 with an
    # undefined SE and interval; Refract: the estimate undefined too (no unique value)
    assert p["β1"]["estimate"] == 0.0 and p["β0"]["estimate"] == 0.0
    assert p["β0"]["se"] == pytest.approx(1.6733200530681511, rel=1e-10)
    assert p["β1"]["se"] == pytest.approx(0.8944271909999159, rel=1e-10)
    assert p["β1"]["ci"]["upper"] == pytest.approx(1.9808434024046573, rel=1e-9)
    x50 = p["X when Y=50%"]
    assert x50["estimate"] == "undefined" and x50["se"] == "undefined"
    assert x50["ci"] == {"lower": "undefined", "upper": "undefined", "level": 95.0}
    assert any("slope is 0" in n for n in out["_notes"])
    assert m["oddsRatios"]["β1"]["estimate"] == 1.0
    assert out["models"]["col0"]["value"]["hypothesisTests"]["likelihoodRatioTest"]["statistic"] == 0.0
    _no_nonfinite(out)


def test_h22_unbounded_x50_sides_are_noted_and_finite_ones_kept():
    """A finite X50 whose interval is unbounded on both sides (Prism: both undefined) carries a note;
    Prism's own one-sided case (events at X = 1, 2 of 0..9: lower undefined, upper 3.815437) keeps its
    finite end."""
    out = _logistic([0, 1, 0, 0, 1, 1], range(6))
    x50 = out["models"]["col0"]["value"]["model"]["parameters"]["X when Y=50%"]
    assert x50["estimate"] == pytest.approx(2.5) and x50["ci"]["lower"] == x50["ci"]["upper"] == "undefined"
    assert any("unbounded on the lower and upper side" in n for n in out["_notes"])
    one = _logistic([0, 1, 1] + [0] * 7, range(10))
    ci = one["models"]["col0"]["value"]["model"]["parameters"]["X when Y=50%"]["ci"]
    assert ci["lower"] == "undefined" and ci["upper"] == pytest.approx(3.815437261, rel=1e-8)


# --- H06 / H08: multiple logistic regression ---------------------------------------------------------------

def _mvlog(yv, *xs, intercept=True):
    t = _table(yv, *xs, kind="multivariable")
    if intercept:
        return _run(t, "mv_logistic", y=0)

    def drop(p):
        p["model"]["modelDef"] = [r for r in p["model"]["modelDef"] if r.get("componentType") != "INTERCEPT"]
    return _configured(t, "mv_logistic", drop, y=0)


def test_h06_multiple_logistic_on_an_offset():
    ev = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1]
    cv = [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 2, 3]
    cz = [2.1, 4, 3.6, 1.8, 4.4, 3.1, 2.2, 3.9, 4.2, 4.6, 4.7, 4.3]
    ref = sm.Logit(np.array(ev, float), sm.add_constant(np.column_stack([cv, cz]).astype(float))).fit(disp=0)
    for offset in (0, 2000, 10 ** 6):
        m = _mvlog(ev, [v + offset for v in cv], cz)["models"]["Model 1"]
        p = m["model"]["parameters"]
        assert p["β1"]["estimate"] == pytest.approx(ref.params[1], rel=1e-7)  # Prism: 0.4915715479889962
        assert p["β2"]["estimate"] == pytest.approx(ref.params[2], rel=1e-7)
        assert p["β0"]["estimate"] == pytest.approx(ref.params[0] - offset * ref.params[1], rel=1e-7)
        assert m["modelDiagnostics"]["selectedModel"]["logLikelihood"] == pytest.approx(-ref.llf, rel=1e-10)
        assert m["rocAnalysis"]["area"] == pytest.approx(0.6875)  # Prism, both offsets
        assert m["classificationTable"]["observed1"]["predicted1"] == 7
        for k in ("β1", "β2"):  # profile intervals of the slopes: unchanged (Prism, both offsets)
            assert p[k]["ci"]["lower"] < p[k]["estimate"] < p[k]["ci"]["upper"]
        assert p["β1"]["ci"]["lower"] == pytest.approx(-1.3129349685506235, rel=1e-7)
        assert p["β2"]["ci"]["upper"] == pytest.approx(1.042997021312174, rel=1e-7)
        if offset:
            assert m["oddsRatios"]["β0"]["estimate"] == 0.0  # Prism (2000): 0.0
        _no_nonfinite(m)


def test_h08_no_intercept_logistic_is_fitted():
    out = _mvlog([0, 0, 0, 1, 1, 1], [1, 2, 3, 4, 5, 6], intercept=False)["models"]["Model 1"]
    p = out["model"]["parameters"]
    ref = sm.Logit(np.array([0, 0, 0, 1, 1, 1], float), np.arange(1.0, 7.0).reshape(-1, 1)).fit(disp=0)
    assert out["model"]["status"] == "COMPLETED"
    assert p["β1"]["estimate"] == pytest.approx(0.21636908, abs=1e-7)
    assert p["β1"]["estimate"] == pytest.approx(ref.params[0], rel=1e-8)
    # Prism: interval -0.21340589252009182 to 0.822013786212243, odds ratio 1.2415605273879589
    assert p["β1"]["ci"]["lower"] == pytest.approx(-0.21340589252009182, rel=1e-8)
    assert p["β1"]["ci"]["upper"] == pytest.approx(0.822013786212243, rel=1e-8)
    assert out["oddsRatios"]["β1"]["estimate"] == pytest.approx(1.2415605273879589, rel=1e-10)
    # scaling X does not change the no-intercept model (its slope scales inversely)
    scaled = _mvlog([0, 0, 0, 1, 1, 1], [10, 20, 30, 40, 50, 60], intercept=False)["models"]["Model 1"]
    assert scaled["model"]["parameters"]["β1"]["estimate"] == pytest.approx(ref.params[0] / 10, rel=1e-8)


def test_h08_true_separation_is_still_detected():
    with_icpt = _mvlog([0, 0, 0, 1, 1, 1], [1, 2, 3, 4, 5, 6])["models"]["Model 1"]["model"]
    assert with_icpt["status"] == "INTERRUPTED"
    through_origin = _mvlog([0, 0, 0, 1, 1, 1], [-3, -2, -1, 1, 2, 3], intercept=False)["models"]["Model 1"]["model"]
    assert through_origin["status"] == "INTERRUPTED"
    # a design separated with an intercept but not through the origin, and the reverse case fitted
    shifted = _mvlog([0, 0, 0, 1, 1, 1], [11, 12, 13, 14, 15, 16], intercept=False)["models"]["Model 1"]["model"]
    assert shifted["status"] == "COMPLETED"


# --- H07 / H18: Cox regression -------------------------------------------------------------------------------

def _cox(time, event, *covs):
    t = _table(time, event, *covs, kind="multivariable")
    return _run(t, "cox", time=0, event=1)


@pytest.mark.parametrize("ties", ["EFRON", "BRESLOW"])
def test_h07_cox_on_an_offset(ties):
    time = [3, 5, 8, 2, 9, 4, 7, 6, 11, 10, 12, 13, 5, 8, 4]  # ties at 4, 5 and 8
    event = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1]
    cv = [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 2, 3, 2, 4, 1]
    cz = [0.5, 1.2, 0.3, 2.2, 1.1, 0.4, 1.9, 0.8, 1.5, 0.2, 1.3, 0.6, 1.0, 0.7, 1.8]
    ref = PHReg(np.array(time, float), np.column_stack([cv, cz]).astype(float), status=np.array(event, float),
                ties=ties.lower()).fit()
    for offset in (0, 2000, 10 ** 6):
        t = _table(time, event, [v + offset for v in cv], cz, kind="multivariable")

        def set_ties(p, ties=ties):
            p["model"]["tiesMethod"] = ties
        out = _configured(t, "cox", set_ties, time=0, event=1)["models"]["Model 1"]
        p = out["model"]["parameters"]
        assert p["β1"]["estimate"] == pytest.approx(ref.params[0], rel=1e-8)
        assert p["β2"]["estimate"] == pytest.approx(ref.params[1], rel=1e-8)
        assert out["hazardRatios"]["β1"]["estimate"] == pytest.approx(math.exp(ref.params[0]), rel=1e-8)
        assert out["modelDiagnostics"]["selectedModel"]["aic"] == pytest.approx(-2 * ref.llf + 4, rel=1e-10)
        _no_nonfinite(out)


def test_h07_prism_values_at_offset_2000():
    tm = [3, 5, 8, 2, 9, 4, 7, 6, 11, 10, 12, 13]
    ev = [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1]
    cv = [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 2, 3]
    p = _cox(tm, ev, [2000 + v for v in cv])["models"]["Model 1"]["model"]["parameters"]["β1"]
    # Prism 11.1: -0.6917563561244202, interval -1.8478034214532355 to 0.31971190085344225
    assert p["estimate"] == pytest.approx(-0.6917563561244202, rel=1e-9)
    assert (p["ci"]["lower"], p["ci"]["upper"]) == pytest.approx((-1.8478034214532355, 0.31971190085344225), rel=1e-8)


def test_h18_cox_without_usable_rows():
    ev = [1, 0, 1, 1, 0, 1]
    cv = [1, 2, 3, 1, 2, 3]
    # every time blank: Prism 11.1 reports INVALID_DATA (no IndexError)
    assert _cox([None] * 6, ev, cv) == {"status": {"error": "INVALID_DATA", "warning": []}}
    # every covariate blank, or every time excluded: no usable row either
    assert _cox([3, 5, 8, 2, 9, 4], ev, [None] * 6)["status"]["error"] == "INVALID_DATA"
    t = _table([3, 5, 8, 2, 9, 4], ev, cv, kind="multivariable")
    for r in range(6):
        t.datasets[0].cell_attributes[(0, r)] = {"EXCLUDED"}
    assert _run(t, "cox", time=0, event=1)["status"]["error"] == "INVALID_DATA"
    # some times missing or excluded: those rows are skipped and the rest fitted
    t = _table([3, 5, None, 2, 9, 4, 7, 6], [1, 0, 1, 1, 0, 1, 1, 1], [1, 2, 3, 1, 2, 3, 2, 1], kind="multivariable")
    t.datasets[0].cell_attributes[(0, 1)] = {"EXCLUDED"}
    out = _run(t, "cox", time=0, event=1)
    assert out["status"]["error"] == "VALID"
    assert out["dataSummary"]["rowsAnalyzed"] == 6 and out["dataSummary"]["rowsSkipped"] == 2
    ref = PHReg(np.array([3, 2, 9, 4, 7, 6], float), np.array([[1], [1], [2], [3], [2], [1]], float),
                status=np.array([1, 1, 0, 1, 1, 1], float), ties="efron").fit()
    assert out["models"]["Model 1"]["model"]["parameters"]["β1"]["estimate"] == pytest.approx(ref.params[0], rel=1e-8)


# --- H21: Bland-Altman ------------------------------------------------------------------------------------------

def test_h21_bland_altman_without_pairs():
    out = _run(_table([1, None, 2, None], [None, 1, None, 2]), "bland_altman")
    assert out == {"status": {"error": "NOT_ENOUGH_DATA", "warning": []}}
    for calc in ("A_DIV_B", "B_DIV_A"):  # every divisor zero: no ratio
        a, b = ([1, 2, 3], [0, 0, 0]) if calc == "A_DIV_B" else ([0, 0, 0], [1, 2, 3])
        assert _run(_table(a, b), "bland_altman", calc=calc)["status"]["error"] == "NOT_ENOUGH_DATA"


def test_h21_bland_altman_valid_pairs():
    # one zero divisor drops that pair (Prism: bias 1.0999999999999999, SD 0.36055512754639896)
    out = _run(_table([1, 2, 3, 4], [0, 2, 2, 5]), "bland_altman", calc="A_DIV_B")
    r = np.array([1, 1.5, 0.8])
    assert out["status"]["error"] == "VALID"
    assert out["bias"] == pytest.approx(r.mean()) and out["sd"] == pytest.approx(r.std(ddof=1))
    assert out["ci"]["lower"] == pytest.approx(r.mean() - 1.96 * r.std(ddof=1))
    one = _run(_table([1, None, 3], [2, 5, None]), "bland_altman")  # one pair: a bias, no SD
    assert one["bias"] == -1.0 and one["sd"] == "undefined" and one["ci"]["lower"] == "undefined"
    diff = _run(_table([1, 2, 3.5, 4], [1.5, 2, 3, 5]), "bland_altman")
    d = np.array([-0.5, 0, 0.5, -1])
    assert diff["bias"] == pytest.approx(d.mean()) and diff["sd"] == pytest.approx(d.std(ddof=1))


# --- H23: area under the curve of one point --------------------------------------------------------------------

def test_h23_auc_single_point():
    out = _run(_table([3, None, None], [1, 3, 1], x=[1, 2, 3]), "auc")
    a, b = out["samples"]["col0"]["value"], out["samples"]["col1"]["value"]
    assert a == {"status": "TOO_FEW_POINTS"}  # Prism 11.1
    # the other curve is unaffected (Prism: area 4, one peak of 100 %)
    assert b["status"] == "VALID" and b["summary"]["totalArea"] == 4.0
    assert b["peaks"]["Peak 1"]["areaPercentage"] == 100.0
    assert _run(_table([3], x=[1]), "auc")["samples"]["col0"]["value"] == {"status": "TOO_FEW_POINTS"}


def test_h23_points_at_one_x_have_no_area_share():
    out = _run(_table([3, 5], x=[1, 1]), "auc")
    v = out["samples"]["col0"]["value"]
    _no_nonfinite(out)
    for p in (v.get("peaks") or {}).values():
        assert p["areaPercentage"] == "undefined"


# --- H31: derivative of a curve with a repeated X ----------------------------------------------------------------

def _rows(out):
    return out["_tables"]["X Y coordinates"]["rows"]


def test_h31_derivative_with_repeated_x_matches_prism():
    t = _table([1, 2, 40, 5], x=[1, 2, 2, 3])
    # Prism 11.1 averages the Y values that share an X: 20 and -16 at 1.5 and 2.5; second derivative -36 at
    # 2; integral 0, 11, 24; the smoothed first derivative 6.597 and -2.597 (NON_EQUAL_SPACING)
    assert _rows(_run(t, "smooth", what="FIRST_DERIVATIVE", smooth=False)) == [[1.5, 20.0], [2.5, -16.0]]
    assert _rows(_run(t, "smooth", what="SECOND_DERIVATIVE", smooth=False)) == [[2.0, -36.0]]
    assert _rows(_run(t, "smooth", what="INTEGRAL", smooth=False)) == [[1.0, 0.0], [2.0, 11.0], [3.0, 24.0]]
    sm_ = _run(t, "smooth", what="FIRST_DERIVATIVE", smooth=True)
    assert sm_["status"]["warning"] == ["NON_EQUAL_SPACING"]
    assert [round(r[1], 3) for r in _rows(sm_)] == [6.597, -2.597]


def test_h31_no_infinity_reaches_smoothing_or_exports():
    rng = np.random.default_rng(31)
    for _ in range(20):
        x = rng.integers(0, 6, 9).astype(float)  # many repeats, any order
        y = rng.normal(size=9).round(3)
        for what in ("FIRST_DERIVATIVE", "SECOND_DERIVATIVE", "INTEGRAL"):
            for smooth in (False, True):
                out = _run(_table(list(y), x=list(x)), "smooth", what=what, smooth=smooth)
                vals = [v for row in _rows(out) for v in row if v is not None]
                assert all(math.isfinite(v) for v in vals), (x, y, what, smooth)
    # distinct, sorted X: unchanged (differences of neighbours)
    out = _run(_table([1, 4, 9, 16], x=[1, 2, 3, 4]), "smooth", what="FIRST_DERIVATIVE", smooth=False)
    assert _rows(out) == [[1.5, 3.0], [2.5, 5.0], [3.5, 7.0]]


# --- Deming regression: the sibling of the linear fits ---------------------------------------------------------

def test_deming_translation_and_degenerate_inputs():
    y = [1, 2, 4, 4, 6, 7, 9, 9]
    base = _run(_table(y, x=list(range(8))), "deming")["models"]["col0"]["value"]["model"]
    for offset in (10 ** 8, 10 ** 12):
        far = _run(_table(y, x=[v + offset for v in range(8)]), "deming")["models"]["col0"]["value"]["model"]
        assert far["parameters"]["Slope"]["estimate"] == pytest.approx(base["parameters"]["Slope"]["estimate"], rel=1e-12)
        assert far["parameters"]["Slope"]["se"] == pytest.approx(base["parameters"]["Slope"]["se"], rel=1e-9)
        assert far["goodnessOfFit"]["lfv"] == pytest.approx(base["goodnessOfFit"]["lfv"], rel=1e-9)
        assert far["parameters"]["X-intercept"]["estimate"] - offset == pytest.approx(
            base["parameters"]["X-intercept"]["estimate"], abs=1e-3)
    # uncorrelated X and Y with X varying more: slope 0, X-intercept undefined (no division by zero)
    flat = _run(_table([1, 2, 1], x=[1, 2, 3]), "deming")["models"]["col0"]["value"]["model"]
    assert flat["parameters"]["Slope"]["estimate"] == 0.0
    assert flat["parameters"]["X-intercept"]["estimate"] == "undefined"
    _no_nonfinite(flat)
    # uncorrelated, Y varying more: a vertical line at the mean X (Prism 11.1: VERTICAL_LINE, stored at X = -1)
    vert = _run(_table([1, 2, 3], x=[1, 2, 1]), "deming")["models"]["col0"]["value"]["model"]
    assert vert["status"] == "VERTICAL_LINE" and vert["parameters"]["Slope"]["estimate"] == "undefined"
    assert vert["parameters"]["X-intercept"]["estimate"] == pytest.approx(4 / 3)
    assert vert["goodnessOfFit"] == pytest.approx({"df": 1.0, "lfv": 2.0, "r2": 0.0, "syx": math.sqrt(2)})  # Prism
    _no_nonfinite(vert)
    perfect = _run(_table([2, 4, 6, 8], x=[1, 2, 3, 4]), "deming")["models"]["col0"]["value"]["model"]
    assert perfect["status"] == "PERFECT_FIT"  # Prism 11.1, with the slope 2 and no SE, interval or test
    assert perfect["parameters"]["Slope"]["estimate"] == pytest.approx(2.0)
    assert perfect["parameters"]["Slope"]["se"] == "undefined"
    assert perfect["parameters"]["Slope"]["significanceTest"] == {"status": "INVALID"}
    _no_nonfinite(perfect)


# --- a seeded sweep: constants added to the predictors of every regression-type analysis --------------------

@pytest.mark.parametrize("seed", [11, 12, 13])
def test_predictor_shift_sweep_across_the_regression_family(seed):
    rng = np.random.default_rng(seed)
    n = 30
    x1 = rng.integers(0, 40, n) / 4  # exactly representable, so x + offset - offset == x
    x2 = rng.integers(0, 40, n) / 8
    yl = (1.5 + 0.7 * x1 - 0.4 * x2 + rng.normal(size=n)).round(3)
    yb = (rng.random(n) < 1 / (1 + np.exp(-(-2 + 0.35 * x1)))).astype(int)
    if yb.sum() in (0, n):
        yb[0] = 1 - yb[0]
    time = rng.integers(1, 25, n).astype(float)
    event = (rng.random(n) < 0.7).astype(int)
    ref = {}
    for offset in (0, 2000, 10 ** 6):
        got = {}
        lin = _run(_table(list(yl), x=list(x1 + offset)), "linear")["models"]["col0"]["value"]["model"]["parameters"]
        got["linear slope"] = lin["Slope"]["estimate"]
        got["linear slope se"] = lin["Slope"]["se"]
        got["linear x-intercept"] = lin["X-intercept"]["estimate"] - offset
        got["linear x-intercept lower"] = lin["X-intercept"]["ci"]["lower"] - offset
        dm = _run(_table(list(yl), x=list(x1 + offset)), "deming")["models"]["col0"]["value"]["model"]["parameters"]
        got["deming slope"] = dm["Slope"]["estimate"]
        mv = _run(_table(list(yl), list(x1 + offset), list(x2), kind="multivariable"), "mv_linear", y=0)[
            "models"]["Model 1"]
        got["mv linear b1"] = mv["model"]["parameters"]["β1"]["estimate"]
        got["mv linear r2"] = mv["goodnessOfFit"]["r2"]
        lg = _logistic(list(yb), list(x1 + offset))["models"]["col0"]["value"]
        got["logistic slope"] = lg["model"]["parameters"]["β1"]["estimate"]
        got["logistic deviance"] = lg["model"]["goodnessOfFit"]["deviance"]
        got["logistic roc"] = lg["rocAnalysis"]["area"]
        got["logistic x50"] = lg["model"]["parameters"]["X when Y=50%"]["estimate"] - offset
        ml = _mvlog(list(yb), list(x1 + offset), list(x2))["models"]["Model 1"]
        got["mv logistic b1"] = ml["model"]["parameters"]["β1"]["estimate"]
        got["mv logistic b2"] = ml["model"]["parameters"]["β2"]["estimate"]
        got["mv logistic loglik"] = ml["modelDiagnostics"]["selectedModel"]["logLikelihood"]
        cx = _cox(list(time), list(event), list(x1 + offset), list(x2))["models"]["Model 1"]
        got["cox b1"] = cx["model"]["parameters"]["β1"]["estimate"]
        got["cox b2"] = cx["model"]["parameters"]["β2"]["estimate"]
        got["cox aic"] = cx["modelDiagnostics"]["selectedModel"]["aic"]
        if not ref:
            ref = got
            ols = sm.OLS(yl, sm.add_constant(x1)).fit()
            assert got["linear slope"] == pytest.approx(ols.params[1], rel=1e-10)
            lo = sm.Logit(yb.astype(float), sm.add_constant(x1)).fit(disp=0)
            assert got["logistic slope"] == pytest.approx(lo.params[1], rel=1e-7)
            ph = PHReg(time, np.column_stack([x1, x2]), status=event.astype(float), ties="efron").fit()
            assert (got["cox b1"], got["cox b2"]) == pytest.approx(tuple(ph.params), rel=1e-7)
            continue
        for k, v in got.items():
            assert v == pytest.approx(ref[k], rel=1e-7, abs=1e-6 * (1 + offset / 1e6)), (k, offset)


# --- siblings confirmed in Prism 11.1 (E-audit6, second round) --------------------------------------------------

def test_h31_smoothing_and_unsorted_x_follow_prism():
    # the smoothed curve has one point per X (X = 2 holds the mean 21): Prism 6.017, 7.593, 7.978, 7.130,
    # 5.004, 1.558 at X = 1..6
    out = _run(_table([1, 2, 40, 5, 3, 6, 2], x=[1, 2, 2, 3, 4, 5, 6]), "smooth", what="CURVE")
    assert [r[0] for r in _rows(out)] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert [round(r[1], 3) for r in _rows(out)] == [6.017, 7.593, 7.978, 7.130, 5.004, 1.558]
    # X = 1, 3, 2, 4 is taken in X order: Prism 1, 3, -2 at 1.5, 2.5, 3.5 and 2, -5 at 2, 3
    t = _table([1, 5, 2, 3], x=[1, 3, 2, 4])
    assert _rows(_run(t, "smooth", what="FIRST_DERIVATIVE", smooth=False)) == [[1.5, 1.0], [2.5, 3.0], [3.5, -2.0]]
    assert _rows(_run(t, "smooth", what="SECOND_DERIVATIVE", smooth=False)) == [[2.0, 2.0], [3.0, -5.0]]


def test_h23_auc_averages_y_at_a_shared_x():
    out = _run(_table([1, 2, 40, 5], x=[1, 2, 2, 3]), "auc")
    v = out["samples"]["col0"]["value"]
    # Prism 11.1: peak at Y = 21 (the mean at X = 2), total area 24, warning AVERAGE_Y_VALUES_OF_SHARED_X
    assert out["status"]["warning"] == ["AVERAGE_Y_VALUES_OF_SHARED_X"]
    assert v["summary"]["totalArea"] == pytest.approx(24.0)
    assert v["peaks"]["Peak 1"]["peakY"] == 21.0 and v["peaks"]["Peak 1"]["areaPercentage"] == 100.0
    two = _run(_table([3, 5], x=[1, 1]), "auc")  # two points at one X: one point, TOO_FEW_POINTS (Prism)
    assert two["samples"]["col0"]["value"] == {"status": "TOO_FEW_POINTS"}
    assert two["status"]["warning"] == ["AVERAGE_Y_VALUES_OF_SHARED_X"]


def test_h05_logistic_with_one_x_is_not_converged():
    out = _logistic([0, 1, 0, 1], [1, 1, 1, 1])
    m = out["models"]["col0"]["value"]["model"]
    # Prism 11.1: warning NOT_CONVERGED, model NOT_CONVERGED (quasi-complete separation is INTERRUPTED)
    assert out["status"]["warning"] == ["NOT_CONVERGED"]
    assert m["status"] == "NOT_CONVERGED" and m["parameters"]["β1"]["estimate"] == "undefined"


def test_h26_two_curves_without_variance_are_not_tested():
    t = _table([0, None, None], [None, 1, 1], x=[1, 2, 3])
    t.kind = "survival"
    out = _run(t, "survival")
    # G1 is censored before G2's first event: no variance. Prism 11.1 stores chi-square 0 and P 1 (KNOWN_FIELDS);
    # Refract says the curves cannot be compared, as for the pairwise tests
    assert out["curveComparison"] == {"logrankMantelCoxTest": {"status": "NOT_ENOUGH_DATA"},
                                      "gehanBreslowWilcoxonTest": {"status": "NOT_ENOUGH_DATA"}}
    assert "ratios" not in out
    assert out["dataSummary"]["col1"]["value"]["medianSurvival"] == 2.5  # Prism
    _no_nonfinite(out)


def test_h19_two_points_at_one_x():
    m = _run(_table([1, 3], x=[2, 2]), "linear")["models"]["col0"]["value"]["model"]
    # Prism 11.1: VERTICAL_LINE, df 0, Sy.x undefined
    assert m["status"] == "VERTICAL_LINE" and m["equation"] == "X = 2.000"
    assert m["goodnessOfFit"] == {"df": 0.0, "lfv": 0.0, "r2": 1.0, "syx": "undefined"}
