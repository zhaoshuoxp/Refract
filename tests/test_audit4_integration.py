"""Fourth external review: problems found while integrating the fixes (beyond the 31 findings)."""

import numpy as np
import pytest
import statsmodels.api as sm

from refract.stats import equations as EQ
from refract.stats import nonlinear as NL
from refract.stats.equation import Model

Y = [1, 2, 4, 4, 6, 7, 9, 9.0]


@pytest.mark.parametrize("offset", [0.0, 1e6, 1e8, 1e9])
def test_nonlinear_line_on_an_offset_keeps_estimates_and_se(offset):
    """The generic nonlinear fit of a line with X on a large offset: covariance from the SVD of J (not
    J'J) and exact complex-step derivatives keep the slope, its SE and the intercept at X = offset
    within what the equation's own rounding allows (before: slope SE 9e-10 at 1e8)."""
    ref = sm.OLS(np.array(Y), sm.add_constant(np.arange(8.0))).fit()
    x = [float(v) + offset for v in range(8)]
    fit = NL.fit_dataset({"model": EQ.model("line", [0])}, x, [Y], 0)
    p = fit["parameters"]
    # Y = YIntercept + Slope * X evaluates terms of size ~1.2 * offset, so each residual carries a
    # rounding of eps * offset and the slope is determined to eps * offset / sqrt(Sxx) at best
    # (Sxx = 42 here); the bound below allows 16 such units
    floor = 16 * np.finfo(float).eps * offset
    assert p["Slope"]["estimate"] == pytest.approx(ref.params[1], rel=1e-9, abs=floor / np.sqrt(42))
    # the SE scales with sqrt(SS): the same roundings (eps * offset in each of the 8 residuals, from
    # terms of about 1.2 * offset each side) make the SS uncertain by 2 |r| |rounding|, so the SE
    # relative to |r| = sqrt(SS); 16 units again (1e-7 at offset 0 or 1e6, 8e-7 at 1e8, 8e-6 at 1e9)
    se_rel = max(1e-7, 16 * np.finfo(float).eps * offset * np.sqrt(8) / np.sqrt(ref.ssr))
    assert p["Slope"]["se"] == pytest.approx(ref.bse[1], rel=se_rel)
    at_offset = p["YIntercept"]["estimate"] + offset * p["Slope"]["estimate"]
    assert at_offset == pytest.approx(ref.params[0], abs=max(1e-9, floor))


@pytest.mark.parametrize("offset", [1e8, 1e9])
@pytest.mark.parametrize("shortfall", [2e-7, 9e-7, -5e-7])
def test_polish_corrects_an_optimiser_that_stops_short(monkeypatch, offset, shortfall):
    """The optimiser's answer may stop short of the minimum by more than the rounding allows (the 0.8.2
    package builds: slope off by 2e-7 on Windows and 9e-7 on Linux arm64 at an offset of 1e8, against a
    bound of 5.5e-8), and the SS cannot tell the two points apart at that offset. Simulate it here on
    any platform: the Gauss-Newton polish must still reach the minimum to the equation's rounding."""
    ref = sm.OLS(np.array(Y), sm.add_constant(np.arange(8.0))).fit()
    real = NL.optimize.least_squares

    def short(fun, x0, **kw):
        sol = real(fun, x0, **kw)
        if len(sol.x) == 2:  # intercept, slope: move along the slope, keeping the fit through the mean
            sol.x = sol.x + np.array([-shortfall * (offset + 3.5), shortfall])
        return sol

    monkeypatch.setattr(NL.optimize, "least_squares", short)
    x = [float(v) + offset for v in range(8)]
    p = NL.fit_dataset({"model": EQ.model("line", [0])}, x, [Y], 0)["parameters"]
    floor = 16 * np.finfo(float).eps * offset
    assert p["Slope"]["estimate"] == pytest.approx(ref.params[1], rel=1e-9, abs=floor / np.sqrt(42))


def test_inverse_of_jtj_from_singular_values():
    x = np.arange(8.0) + 1e8
    cov = NL.inv_jtj(np.column_stack([np.ones(8), x]))
    assert cov[1, 1] == pytest.approx(1 / np.sum((np.arange(8.0) - 3.5) ** 2), rel=1e-7)


def test_complex_step_gradient_only_for_analytic_equations():
    line = Model("Y = A + B*X", ["A", "B"])
    x = np.array([1e8, 1e8 + 1])
    assert np.array_equal(line.gradient(x, [3.0, 2.0], 1), x)
    assert np.array_equal(line.gradient(x, [3.0, 2.0], 0), [1.0, 1.0])
    for text in ("Y = abs(A*X)", "Y = if(X<1, A, B)", "Y = max(A, B*X)", "Y = A*sign(X)"):
        m = Model(text, ["A", "B"])
        assert m.gradient(x, [1.0, 2.0], 0) is None  # central differences instead


def _rm_pairs(cols, test="HOLM_SIDAK"):
    from refract.model.document import DataSet, DataTable
    from refract.stats import catalog, inputs

    sets = [DataSet(chr(65 + i), [[repr(float(v)) for v in c]]) for i, c in enumerate(cols)]
    t = DataTable("T", "column", "y_single", sets, len(cols[0]))
    c = catalog.by_key("one_way")
    out = inputs.run(c.analysis_class, catalog.build(c, {"design": "REPEATED_MEASURES_ANOVA", "test": test}, t, None), t, None)
    mc = out["repeatedMeasuresGlmAnovaModel"]["multipleComparisons"]
    return {(a, b): v["value"] for a, row in mc["tests"].items() for b, v in row["value"].items()}


@pytest.mark.parametrize("test", ["HOLM_SIDAK", "TUKEY", "FISHER_LSD"])
def test_h10_sibling_rm_post_tests_decide_spread_per_pair(test):
    """The repeated-measures post tests (paired differences, sphericity not assumed) and the two-way
    paired comparisons used the old operand-scale rule: on a 1e14 baseline in 1/64 steps every pair
    looked constant. They now share numeric.differences_kind with the paired t test (H10)."""
    a = np.arange(8) / 64
    d1 = np.array([1, 2, 3, 2, 4, 1, 2, 3]) / 64
    d2 = np.array([2, 1, 1, 3, 2, 2, 1, 2]) / 64
    p0, p1 = (_rm_pairs([a + s, a + d1 + s, a + d1 + d2 + s], test) for s in (0.0, 1e14))
    assert p0.keys() == p1.keys() and len(p0) == 3
    for key, v in p0.items():
        assert v.get("status", "VALID") == p1[key].get("status", "VALID") == "VALID", (key, p1[key])
        name = next(k for k in ("pValueAdjusted", "pValueIndividual") if k in v)  # Fisher LSD: individual
        assert p1[key][name]["value"] == pytest.approx(v[name]["value"], abs=1e-9)
        assert p1[key][name]["isSignificant"] == v[name]["isSignificant"]


def test_h10_sibling_rm_identical_and_constant_columns_stay_unavailable():
    a = np.arange(8) / 64 + 1e14
    b = a + np.array([1, 2, 3, 2, 4, 1, 2, 3]) / 64
    pairs = _rm_pairs([a, a.copy(), b])  # A and B identical: every difference 0
    ab = next(v for k, v in pairs.items() if set(k) == {"col0", "col1"} or k == ("col0", "col1"))
    assert ab["status"] == "SD_ZERO" and not ab.get("pValueAdjusted", {}).get("isSignificant", False)


def _walk(d):
    if isinstance(d, dict):
        for v in d.values():
            yield from _walk(v)
    elif isinstance(d, list):
        for v in d:
            yield from _walk(v)
    else:
        yield d


def _finite_or_text(out):
    """No float NaN or infinity anywhere in a result (a quantity with no value is a status or "undefined")."""
    return all(not (isinstance(v, float) and not np.isfinite(v)) for v in _walk(out))


def test_boundary_interpolation_without_a_standard_curve_point():
    """A standard curve with no usable point raised "zero-size array"; Prism reports the model as
    NOT_ENOUGH_DATA with its data summary (E-audit6 probe interp_no_points)."""
    from refract.stats import catalog, engine

    params = catalog.build(catalog.by_key("interpolate"), {})
    out = engine.compute("INTERPOLATION", params, [[[None, None, None, 0.5]]], ["A"], x_values=[1.0, 2.0, 3.0, None])
    assert out["status"]["error"] == "VALID"
    m = out["models"]["col0"]["value"]
    assert m["status"] == "NOT_ENOUGH_DATA"
    assert all(p["estimate"] == "undefined" for p in m["parameters"].values())
    assert out["dataSummary"]["col0"]["value"] == {"xValuesAnalyzed": 3.0, "yValuesAnalyzed": 0.0, "yValuesSkipped": 3.0}
    assert not any("Interpolated" in t for t in out.get("_tables", {}))
    assert _finite_or_text(out)


def test_boundary_interpolation_keeps_the_data_set_with_points():
    from refract.stats import catalog, engine

    params = catalog.build(catalog.by_key("interpolate"), {})
    out = engine.compute("INTERPOLATION", params, [[[None, None, None, 0.5]], [[1.0, 2.1, 2.9, 1.5]]], ["A", "B"],
                         x_values=[1.0, 2.0, 3.0, None])
    assert out["models"]["col0"]["value"]["status"] == "NOT_ENOUGH_DATA"
    assert isinstance(out["models"]["col1"]["value"]["parameters"]["Slope"]["estimate"], float)
    cols = out["_tables"]["Curve"]["columns"]
    assert cols[0] == "X" and all(c.startswith("B") for c in cols[1:])  # only the fitted data set


def test_boundary_hierarchical_clustering_of_two_rows_has_no_nan():
    """Two items: the cophenetic correlation is 0/0 (scipy NaN) and is stored as "undefined"."""
    from refract.stats import catalog
    from refract.stats import clustering as CL

    p = catalog.build(catalog.by_key("hclust"), {"clusters": 2})
    p.setdefault("report", {})["copheneticCorrelation"] = True
    p.setdefault("data", {})["variables"] = [{"col": {"idx": i}} for i in range(3)]
    out = CL.hierarchical(p, [[1.0, 2.0], [3.0, 5.0], [2.0, 2.0]], ["A", "B", "C"])
    assert out["rows"]["copheneticCorrelation"] == "undefined"
    assert _finite_or_text(out)


def test_boundary_k_means_of_tied_points_has_no_nan_or_inf():
    """Points on two exact locations: the within-cluster SS is 0, so Calinski-Harabasz and the ANOVA F
    are infinite (stored as "+inf", P = 0), never a float inf or NaN."""
    from refract.stats import catalog
    from refract.stats import clustering as CL

    cols = [[float(r % 2) for r in range(8)] for _ in range(3)]
    p = catalog.build(catalog.by_key("kmeans"), {"min": 2, "max": 3})
    p.setdefault("data", {})["variables"] = [{"col": {"idx": i}} for i in range(3)]
    out = CL.k_means(p, cols, ["A", "B", "C"])
    assert out["status"]["error"] == "VALID" and _finite_or_text(out)


def test_boundary_multiple_variable_descriptives_warn_on_non_positive_values():
    """Prism warns NON_POSITIVE_VALUES whenever a described value is <= 0 (9 of 9 corpus analyses)."""
    from refract.stats import catalog, engine

    p = catalog.build(catalog.by_key("mv_desc"), {})
    zero = engine.compute("DESCRIPTIVE_STATISTICS", p, [[5.0, None, None], [0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
                          ["One", "Zero", "Var"])
    pos = engine.compute("DESCRIPTIVE_STATISTICS", p, [[5.0, 6.0], [1.0, 2.0]], ["A", "B"])
    assert zero["status"]["warning"] == ["NON_POSITIVE_VALUES"] and pos["status"]["warning"] == []
    one = zero["samples"]["col0"]["value"]  # one value: SD and SEM 0, the interval undefined (Prism)
    assert one["sd"] == 0.0 and one["meanSE"] == 0.0
    assert _finite_or_text(zero)


def _fit(eq, x, y):
    return NL.fit_dataset({"model": EQ.model(eq, [0])}, x, [y], 0)


def test_undetermined_line_through_one_x_is_unstable_not_nonsense():
    """Every X equal: before, the slope rule divided by XMAX - XMIN = 0 and the fit reported
    estimates of +-9e307 as COMPLETED. Any line through (2, mean Y) fits; neither parameter is
    determined, so both are UNSTABLE without SE, but the fitted value at X = 2 is the mean of Y."""
    y = [1.0, 2.0, 4.0, 3.0]
    f = _fit("line", [2.0] * 4, y)
    p = f["parameters"]
    assert {v["status"] for v in p.values()} == {"UNSTABLE"}
    assert all(v["se"] == "undefined" for v in p.values())
    assert p["YIntercept"]["estimate"] + 2 * p["Slope"]["estimate"] == pytest.approx(np.mean(y), abs=1e-9)
    assert f["goodnessOfFit"]["ss"] == pytest.approx(float(np.sum((np.array(y) - np.mean(y)) ** 2)))
    assert _finite_or_text(f)


def test_4pl_with_three_distinct_x_is_unstable():
    """Four parameters, three distinct X: the rows of J at a shared X are equal, so J has rank 3 and one
    direction of parameters changes nothing. Before, the generalised inverse produced finite SEs
    (Bottom 0.22) for parameters the data cannot determine (Prism: SEs of 1e15, HillSlope UNSTABLE)."""
    f = _fit("log_4p", [0.0, 0.0, 1.0, 1.0, 2.0, 2.0], [1.0, 1.2, 2.4, 2.8, 3.9, 4.1])
    p = f["parameters"]
    assert all(p[k]["status"] == "UNSTABLE" and p[k]["se"] == "undefined" for k in ("Bottom", "Top", "LogEC50", "HillSlope"))
    assert p["EC50"]["status"] == "UNSTABLE"
    assert f["goodnessOfFit"]["ss"] == pytest.approx(0.02 + 0.08 + 0.02, abs=1e-6)  # through the three means


def test_determined_fits_keep_their_standard_errors():
    """The rank test does not touch an ordinary fit (statsmodels line on four distinct X)."""
    x, y = [0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 2.9, 5.2, 7.1, 8.8]
    ref = sm.OLS(np.array(y), sm.add_constant(np.array(x))).fit()
    p = _fit("line", x, y)["parameters"]
    assert p["Slope"]["status"] == "REGULAR"
    assert p["Slope"]["se"] == pytest.approx(ref.bse[1], rel=1e-7)


def test_perfect_4pl_reports_derived_parameters():
    """As many points as parameters: PERFECT_FIT (as Prism); Prism also lists EC50 and Span
    (E-audit6 probe nl_4pl_n_eq_k: EC50 31.6228 = 10^1.5, Span 3.05505)."""
    f = _fit("log_4p", [0.0, 1.0, 2.0, 3.0], [1.0, 1.5, 3.5, 4.0])
    p = f["parameters"]
    assert f["status"] == "PERFECT_FIT"
    assert p["EC50"]["estimate"] == pytest.approx(10 ** p["LogEC50"]["estimate"], rel=1e-12)
    assert p["Span"]["estimate"] == pytest.approx(p["Top"]["estimate"] - p["Bottom"]["estimate"], rel=1e-12)


def test_interpolation_tests_follow_the_diagnostics_and_warn_like_prism():
    """Replicate X: the runs test is SAMPLE_HAS_REPLICATES with RUNS_TEST_EQUAL_X; the replicates test
    only when asked for (before it replaced the runs test unasked); an unknown beyond the curve is
    skipped with UNKNOWNS_SKIPED; each parameter names its data set (all verified, probe interp_rep_x)."""
    from refract.stats import catalog, engine

    x = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, None, None]
    y = [[[1.0, 1.4, 2.1, 2.5, 2.9, 3.4, 4.2, 3.8, 9.0, 2.2]]]
    params = catalog.build(catalog.by_key("interpolate"), {})
    out = engine.compute("INTERPOLATION", params, y, ["A"], x_values=x)
    m = out["models"]["col0"]["value"]
    assert m["runsTest"]["status"] == "SAMPLE_HAS_REPLICATES" and "replicatesTest" not in m
    assert out["status"]["warning"] == ["RUNS_TEST_EQUAL_X", "UNKNOWNS_SKIPED"]
    assert all(v["dsList"] == [0] for v in m["parameters"].values())
    rows = out["_tables"]["Interpolated X values"]["rows"]
    assert [r[0] is None for r in rows] == [True, False]  # 9.0 is beyond the curve, 2.2 is read off
    params["diagnostics"] = {"runsTest": False, "replicatesTest": True}
    m2 = engine.compute("INTERPOLATION", params, y, ["A"], x_values=x)["models"]["col0"]["value"]
    assert "runsTest" not in m2 and m2["replicatesTest"]["status"] == "VALID"


def test_fewer_points_than_parameters_is_not_enough_data():
    """Before: scipy's "Method 'lm' doesn't work when the number of residuals is less than the number of
    variables". Prism: NOT_ENOUGH_DATA with the initial values listed, derived parameters undefined, and
    blank cells below a column's last value not counted as skipped (probe nl_too_few)."""
    one = NL.fit_dataset({"model": EQ.model("line", [0])}, [0.0, 1.0, 2.0], [[2.0, None, None]], 0)
    assert one["status"] == "NOT_ENOUGH_DATA"
    assert one["dataSummary"] == {"xValuesAnalyzed": 1.0, "yValuesAnalyzed": 1.0, "yValuesSkipped": 0.0}
    four = _fit("log_4p", [0.0, 1.0, 2.0], [1.0, 2.5, 4.0])
    p = four["parameters"]
    assert four["status"] == "NOT_ENOUGH_DATA"
    assert (p["Bottom"]["estimate"], p["Top"]["estimate"]) == (1.0, 4.0)  # YMIN, YMAX: the initial values
    assert p["EC50"]["estimate"] == "undefined" and p["Span"]["estimate"] == "undefined"


def test_not_enough_data_draws_no_curve_and_reads_no_unknown():
    from refract.stats import catalog, engine

    nl = engine.compute("NONLINEAR_REGRESSION", catalog.build(catalog.by_key("nonlinear"), {"equation": "line"}),
                        [[[2.0, None, None]], [[1.0, 2.5, 4.0]]], ["A", "B"], x_values=[0.0, 1.0, 2.0])
    assert nl["models"]["col0"]["value"]["status"] == "NOT_ENOUGH_DATA"
    assert all(c.startswith(("X", "B")) for c in nl["_tables"]["Curve"]["columns"])
    ip = engine.compute("INTERPOLATION", catalog.build(catalog.by_key("interpolate"), {}),
                        [[[2.0, None, 1.5]]], ["A"], x_values=[0.0, 1.0, None])
    assert ip["models"]["col0"]["value"]["status"] == "NOT_ENOUGH_DATA"
    assert not any("Interpolated" in t for t in ip.get("_tables", {}))


def test_perfect_fit_with_an_undetermined_parameter():
    """Y equal at every X = 0: the intercept is determined (0 residual), the slope is not; before, the
    intercept came out with SE 0 and a zero-width interval in a COMPLETED fit."""
    f = _fit("line", [0.0, 0.0, 0.0], [3.0, 3.0, 3.0])
    p = f["parameters"]
    assert f["status"] == "PERFECT_FIT"
    assert p["YIntercept"]["status"] == "REGULAR" and p["YIntercept"]["estimate"] == pytest.approx(3.0)
    assert p["Slope"]["status"] == "UNSTABLE" and "se" not in p["YIntercept"]


def test_new_interpolation_of_y_replicates_asks_for_the_replicates_test():
    """Prism saves an interpolation of a Y-replicates table with the replicates test on and the runs
    test off (E-audit6 probe interp_subcols); a single-Y table keeps the runs test."""
    from refract.model.document import DataSet, DataTable
    from refract.stats import catalog

    x = DataSet("X", [["0", "1", "2"]])
    rep = DataTable("T", "xy", "y_replicates", [DataSet("A", [["1", "2", "3"], ["1.1", "2.1", "3.1"]])], 3,
                    replicates=2, x=x)
    one = DataTable("T", "xy", "y_single", [DataSet("A", [["1", "2", "3"]])], 3, x=x)
    c = catalog.by_key("interpolate")
    assert catalog.build(c, {}, rep, [0])["diagnostics"] == {"runsTest": False, "replicatesTest": True}
    assert catalog.build(c, {}, one, [0])["diagnostics"] == {"runsTest": True, "replicatesTest": False}
