"""Third external review, statistics: identical columns in repeated-measures post tests, decisions that
must not depend on a baseline added to the data, degenerate inputs (no residual variance, a zero slope,
one category, no complete row), and the summary-data rules Prism 11.1 follows (docs/experiments.md,
E-audit5). Synthetic data only."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, inputs

OFFSETS = (0, 10**6, 10**12, 10**13)


def _table(*cols, x=None, kind="column"):
    sets = [DataSet(chr(65 + i), [["" if v is None else str(v) for v in c]]) for i, c in enumerate(cols)]
    return DataTable("T", kind if x is None else "xy", "y_single", sets, max(len(c) for c in cols),
                     x=DataSet("X", [[str(v) for v in x]], role="X") if x is not None else None)


def _summary(*sets, kind="column"):
    """A Mean/SD/N table: each set (means, sds, ns) of equal length."""
    ds = [DataSet(chr(65 + i), [[str(v) for v in sub] for sub in s]) for i, s in enumerate(sets)]
    return DataTable("T", kind, "y_sd_n", ds, len(sets[0][0]))


def _run(t, key, sets=None, **opts):
    c = catalog.by_key(key)
    return inputs.run(c.analysis_class, catalog.build(c, opts, t, sets), t, sets)


def _model(out):
    return next(v for k, v in out.items() if k.endswith("Model"))


def _tests(mc):
    """{(i, j): test} of a multipleComparisons block."""
    return {(int(a[3:]), int(b[3:])): t["value"] for a, row in mc["tests"].items() for b, t in row["value"].items()}


# ---------------------------------------------------------------- G01: identical columns, RM post tests
IDENTICAL = ([1, 2, 3, 4], [1, 2, 3, 4], [3, 6, 5, 1])
# Prism 11.1 (E-audit5): the pair with every difference 0 is SD_ZERO with its mean difference only; the
# family is treated as with an untestable pair
FAMILY = {"HOLM_SIDAK": ("CORRECTION_NOT_APPLICABLE", ["POSTTEST_NOT_APPLICABLE"]),
          "FDR": ("CORRECTION_NOT_APPLICABLE", ["POSTTEST_NOT_APPLICABLE"]),
          "TUKEY": ("INVALID_INDIVIDUAL_TTEST", ["POSTTEST_INVALID_INDIVIDUAL_TTEST"]),
          "BONFERRONI_SIDAK": ("INVALID_INDIVIDUAL_TTEST", ["POSTTEST_INVALID_INDIVIDUAL_TTEST"]),
          "FISHER_LSD": ("VALID", [])}


@pytest.mark.parametrize("method", list(FAMILY))
def test_identical_columns_are_no_discovery(method):
    out = _run(_table(*IDENTICAL), "one_way", design="REPEATED_MEASURES_ANOVA", test=method)
    model = _model(out)
    mc = model["multipleComparisons"]
    status, warning = FAMILY[method]
    assert mc["status"] == status and out["status"]["warning"] == warning
    assert mc.get("significantCount", 0) == 0 and mc.get("discoveryCount", 0) == 0
    ab = _tests(mc)[(0, 1)]
    assert ab["status"] == "SD_ZERO" and ab["meansDifference"] == 0
    assert not any(k in ab for k in ("pValueAdjusted", "pValueIndividual", "qValue", "statistic"))
    if method != "FDR":
        assert model["compactLetterDisplay"] == {"status": "INVALID"}


def test_identical_columns_draw_no_bracket():
    from refract.render import native
    from refract.render.qt import ensure_app
    from refract.ui.document import Document

    ensure_app()
    d = Document.new()
    t = d.add_table(_table(*IDENTICAL), with_graph=False)
    d.add_analysis(t, catalog.by_key("one_way"), {"design": "REPEATED_MEASURES_ANOVA", "test": "HOLM_SIDAK"})
    g = native.graph(d.project, d.add_native_graph(t, style="bars"), d.results, d.source_of)
    assert not any({b["x1"], b["x2"]} == {0, 1} for b in g.significance)


def test_constant_nonzero_difference_keeps_its_p():
    out = _run(_table([1, 2, 3, 4], [2, 3, 4, 5], [3, 6, 5, 1]), "one_way", design="REPEATED_MEASURES_ANOVA",
               test="HOLM_SIDAK")
    ab = _tests(_model(out)["multipleComparisons"])[(0, 1)]
    assert ab["status"] == "SD_ZERO" and ab["pValueAdjusted"]["value"] == 0  # verified E-audit4


# ---------------------------------------------------------------- G02: no spread, translation invariant
@pytest.mark.parametrize("design", ["UNPAIRED_T_TEST", "WELCH_T_TEST"])
def test_large_baseline_keeps_the_variance(design):
    a, b = [-5, 0, 5], [4, 10, 16]
    ref = stats.ttest_ind(a, b, equal_var=design == "UNPAIRED_T_TEST").pvalue  # Prism: 0.090848 pooled
    out = _run(_table([10**13 + v for v in a], [10**13 + v for v in b]), "t_test", design=design)
    key = {"UNPAIRED_T_TEST": "unpairedTTest", "WELCH_T_TEST": "welchTTest"}[design]
    assert out[key + "Model"][key]["pValue"]["value"] == pytest.approx(ref, rel=1e-9)


def test_identical_decimals_and_equal_log_ratios_still_have_no_spread():
    assert _run(_table([0.1] * 3, [0.2] * 3), "t_test")["unpairedTTestModel"]["unpairedTTest"]["status"] == "SD_ZERO"
    out = _run(_table([1, 2, 0.1], [2, 4, 0.2]), "t_test", design="RATIO_PAIRED_T_TEST")
    assert out["ratioPairedTTestModel"]["ratioPairedTTest"]["status"] == "SD_ZERO"
    # differences of decimals equal up to rounding: 0.1 and 1.2 - 1.1
    out = _run(_table([0.1, 1.1, 2.0], [0.2, 1.2, 2.1]), "t_test", design="PAIRED_T_TEST")
    assert out["pairedTTestModel"]["pairedTTest"]["status"] == "SD_ZERO"


def test_paired_differences_on_a_large_baseline_keep_their_spread():
    a = [10**13 + v for v in (1, 2, 3, 4)]
    b = [10**13 + v for v in (2, 4, 4, 7)]
    out = _run(_table(a, b), "t_test", design="PAIRED_T_TEST")
    assert out["pairedTTestModel"]["pairedTTest"]["pValue"]["value"] == pytest.approx(
        stats.ttest_rel([1, 2, 3, 4], [2, 4, 4, 7]).pvalue, rel=1e-9)


# ---------------------------------------------------------------- G13, G14, G23: XY on a baseline
def test_spearman_ranks_the_values_as_entered():
    x, y = [10**13 + i for i in range(20)], list(reversed(range(20)))
    pair = _run(_table(y, x=x), "correlation", design="NONPARAMETRIC")["spearmanTestModel"]["x"]["value"]["col0"]["value"]
    assert pair["r"] == -1


def test_spearman_still_ties_replicate_means_one_ulp_apart():
    from refract.stats import xy_basic

    # replicate means 7.3 and (7.2 + 7.4) / 2 = 7.300000000000001 tie; entered values are ranked as
    # entered (E-audit6, H11: tests/test_audit4_tests.py)
    means = xy_basic._row_means([[7.3, 7.2, 1.0, 2.0, 9.0], [7.3, 7.4, 1.0, 2.0, 9.0]])
    assert means[:2] == [7.3, 7.300000000000001]
    r = xy_basic.spearman([1, 2, 3, 4, 5], means)
    assert r["r"] == pytest.approx(stats.spearmanr([1, 2, 3, 4, 5], [7.3, 7.3, 1, 2, 9]).statistic)


def test_linear_regression_on_a_large_baseline():
    y = [0, 1, 2, 0, 1, 2]
    fit = _run(_table([10**13 + v for v in y], x=range(1, 7)), "linear")["models"]["col0"]["value"]["model"]
    assert fit["status"] == "COMPLETED"
    assert fit["goodnessOfFit"]["r2"] == pytest.approx(0.22857142857142856, rel=1e-9)  # Prism's R2
    assert fit["goodnessOfFit"]["syx"] == pytest.approx(0.8783100656536799, rel=1e-9)


def test_zero_slope_keeps_the_fit():
    fit = _run(_table([1, 2, 3, 2, 1], x=range(5)), "linear")["models"]["col0"]["value"]["model"]
    assert fit["parameters"]["Slope"]["significanceTest"]["pValue"]["value"] == pytest.approx(1)
    xi = fit["parameters"]["X-intercept"]
    assert xi["estimate"] == "undefined" and xi["ci"]["lower"] == xi["ci"]["upper"] == "undefined"
    assert fit["equation"] == "Y = 1.800"  # Prism 11.1


def test_a_perfect_pearson_line_is_perfect_line():
    pair = _run(_table([2, 4, 6, 8], x=[1, 2, 3, 4]), "correlation")["pearsonTestModel"]["x"]["value"]["col0"]["value"]
    assert pair["status"] == "PERFECT_LINE" and pair["r"] == 1


# ---------------------------------------------------------------- G22: no residual variance
@pytest.mark.parametrize("k", [1, 0.1])
def test_groups_without_spread(k):
    out = _run(_table([k] * 3, [2 * k] * 3, [3 * k] * 3), "one_way")
    assert out["ordinaryAnovaModel"] == {"status": "VALID"}  # Prism 11.1: the status alone, no post tests
    assert out["status"] == {"error": "VALID", "warning": []}


# ---------------------------------------------------------------- G19, G18: P value stacks
@pytest.mark.parametrize("method", ["HOLM_SIDAK", "BONFERRONI_SIDAK"])
def test_sidak_of_a_tiny_p(method):
    out = _run(_table([1e-20, 0.5]), "p_values", method=method)
    rows = [out["rows"][f"row{i}"]["value"]["pValueAdjusted"]["value"] for i in range(2)]
    assert rows[0] == pytest.approx(2e-20, rel=1e-12, abs=0)  # Prism: 2e-20 (the naive form gives 0)
    assert rows[1] == pytest.approx(0.5 if method == "HOLM_SIDAK" else 0.75)


@pytest.mark.parametrize("q", [150.0, 100.0, 0.0, -5.0])
def test_fdr_q_outside_its_range_is_refused(q):
    with pytest.raises(ValueError, match="between 0 and 100"):
        catalog.build(catalog.by_key("p_values"), {"method": "BENJAMINI_HOCHBERG", "q": q})


def test_fdr_dialog_bounds_q():
    from refract.render.qt import ensure_app
    from refract.ui.analyze import ParametersDialog

    ensure_app()
    p = ParametersDialog(catalog.by_key("p_values"), _table([0.4, 0.8]), [0], {"method": "BENJAMINI_HOCHBERG", "q": 150})
    assert 0 < p.values()["q"] < 100


# ---------------------------------------------------------------- G20, G21: inputs
def test_one_category_is_one_value():
    out = _run(_table([100]), "observed_expected", expected="100")
    assert out["status"]["error"] == "INVALID_INPUT_DATA_DS_ONE_VALUE"


@pytest.mark.parametrize("n,expected", [(2.5, 3), (2.4, 2), (1.5, 2)])
def test_fractional_n_is_rounded_half_up(n, expected):
    out = _run(_summary(([1], [1], [n]), ([4], [1], [10])), "t_test")["unpairedTTestModel"]
    assert out["differenceOfMeans"]["n1"] == expected
    assert out["unpairedTTest"]["df"] == expected + 8
    assert out["varianceTest"]["dfNumerator"] == expected - 1  # equal SDs: the first group's df first


def test_n_rounding_to_zero_has_no_data():
    out = _run(_summary(([1], [1], [0.4]), ([4], [1], [10])), "t_test")
    assert out["unpairedTTestModel"]["unpairedTTest"]["status"] == "TOO_FEW_POINTS"


def test_negative_sd_counts_as_its_magnitude():
    neg = _run(_summary(([1], [-1], [10]), ([4], [1], [10])), "t_test")["unpairedTTestModel"]
    pos = _run(_summary(([1], [1], [10]), ([4], [1], [10])), "t_test")["unpairedTTestModel"]
    assert neg["unpairedTTest"]["pValue"]["value"] == pytest.approx(pos["unpairedTTest"]["pValue"]["value"])
    assert neg["varianceTest"] == {"status": "UNKNOWN"}  # Prism 11.1


# ---------------------------------------------------------------- G16, G15: correlation matrices
def _cell(out, i, j, key="pearsonTestModel"):
    return out[key][f"col{i}"]["value"][f"col{j}"]["value"]


def test_no_complete_row_reports_no_correlation():
    out = _run(_table([None, 2, 3, 4], [1, None, None, None], [1, 3, 2, 5]), "corr_matrix", complete=True)
    assert out["pearsonTestModel"] == {} and out["status"] == {"error": "VALID", "warning": []}


def test_one_complete_row_is_too_few_points():
    out = _run(_table([1, 2, 3, 4], [1, None, None, None], [1, 3, 2, 5]), "corr_matrix", complete=True)
    assert out["status"]["warning"] == ["INVALID_INDIVIDUAL_CORRELATIONS"]
    for i, j in ((0, 0), (0, 1), (1, 1), (2, 2)):
        assert _cell(out, i, j) == {"status": "TOO_FEW_POINTS", "n": 1.0}


def test_pairwise_matrix_with_a_sparse_variable():
    out = _run(_table([None, 2, 3, 4], [1, None, None, None], [1, 3, 2, 5]), "corr_matrix")
    assert _cell(out, 0, 0)["status"] == "PERFECT_LINE" and _cell(out, 0, 0)["n"] == 3
    assert _cell(out, 1, 1) == {"status": "TOO_FEW_POINTS", "n": 1.0}
    assert _cell(out, 0, 1) == {"status": "TOO_FEW_POINTS", "n": 0.0}
    assert out["status"]["warning"] == ["INVALID_INDIVIDUAL_CORRELATIONS"]


def test_summary_matrix_correlates_the_means():
    t = _summary(([1, 2, 3, 4], [1] * 4, [100, 5, 5, 5]), ([1, 2, 3, 4], [1] * 4, [5, 5, 5, 100]), kind="grouped")
    out = _run(t, "corr_matrix")
    assert _cell(out, 0, 1)["r"] == 1 and _cell(out, 0, 1)["status"] == "PERFECT_LINE"
    assert out["status"]["warning"] == ["SDN_ANALYZED"]  # Prism 11.1


# ---------------------------------------------------------------- invariance under a baseline and row order
RNG = np.random.default_rng(20261215)
SAMPLES = RNG.integers(-15, 16, (12, 3, 7))  # seven: means are not exact binary fractions


def _close(a, b):
    return math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-10)


def _t_p(a, b, design):
    out = _run(_table(list(a), list(b)), "t_test", design=design)
    key = {"UNPAIRED_T_TEST": "unpairedTTest", "WELCH_T_TEST": "welchTTest", "PAIRED_T_TEST": "pairedTTest"}[design]
    test = out[key + "Model"][key]
    return test["pValue"]["value"] if test["status"] == "VALID" else test["status"]


@pytest.mark.parametrize("design", ["UNPAIRED_T_TEST", "WELCH_T_TEST", "PAIRED_T_TEST"])
def test_t_tests_are_translation_and_order_invariant(design):
    for a, b, _ in SAMPLES:
        ref = _t_p(a, b, design)
        perm = RNG.permutation(len(a))
        orders = [(a[perm], b[perm])] if design == "PAIRED_T_TEST" else [(a[perm], b[RNG.permutation(len(b))])]
        for off in OFFSETS:
            for x, y in [(a, b), *orders]:
                got = _t_p(x + off, y + off, design)
                assert (got == ref) if isinstance(ref, str) else _close(got, ref), (design, off, a, b, got, ref)


def _one_way_summary(cols, design, test):
    out = _run(_table(*[list(c) for c in cols]), "one_way", design=design, test=test)
    m = _model(out)
    f = m["anovaTable"]["colFactor"]["fTest"]["pValue"]["value"]
    posts = {}
    for pr, t in _tests(m["multipleComparisons"]).items():
        p = t.get("pValueAdjusted") or t.get("pValueIndividual") or {}
        posts[pr] = (t["status"], p.get("value"), t["meansDifference"])
    return f, posts


@pytest.mark.parametrize("design,test", [("ORDINARY_ANOVA", "TUKEY"), ("ORDINARY_ANOVA", "HOLM_SIDAK"),
                                         ("REPEATED_MEASURES_ANOVA", "TUKEY"),
                                         ("REPEATED_MEASURES_ANOVA", "HOLM_SIDAK")])
def test_one_way_is_translation_and_order_invariant(design, test):
    for cols in SAMPLES[:6]:
        f0, p0 = _one_way_summary(cols, design, test)
        perm = RNG.permutation(cols.shape[1])  # subjects (RM), or the rows of every column
        for off in OFFSETS:
            for c in (cols, cols[:, perm]):
                f, p = _one_way_summary(c + off, design, test)
                assert _close(f, f0), (design, test, off)
                for pr, (st, pv, md) in p.items():
                    st0, pv0, md0 = p0[pr]
                    assert st == st0 and _close(md, md0) and (pv == pv0 or _close(pv, pv0)), (design, test, off, pr)


@pytest.mark.parametrize("design", ["PARAMETRIC", "NONPARAMETRIC"])
def test_correlation_is_translation_and_order_invariant(design):
    key = "pearsonTestModel" if design == "PARAMETRIC" else "spearmanTestModel"
    x = np.arange(7)
    for y, _, _ in SAMPLES:
        def r_p(xs, ys):
            v = _run(_table(list(ys), x=list(xs)), "correlation", design=design)[key]["x"]["value"]["col0"]["value"]
            return v["r"], v["pValue"]["value"]
        r0, p0 = r_p(x, y)
        perm = RNG.permutation(7)
        for off in OFFSETS:
            for xs, ys in ((x + off, y), (x, y + off), ((x + off)[perm], y[perm])):
                r, p = r_p(xs, ys)
                assert _close(r, r0) and _close(p, p0), (design, off)


def test_linear_regression_is_translation_and_order_invariant():
    x = np.arange(7)
    for y, _, _ in SAMPLES:
        def fit(xs, ys):
            m = _run(_table(list(ys), x=list(xs)), "linear")["models"]["col0"]["value"]["model"]
            return m["status"], m["parameters"]["Slope"]["estimate"], m["goodnessOfFit"]["r2"], m["goodnessOfFit"]["syx"]
        ref = fit(x, y)
        perm = RNG.permutation(7)
        for off in OFFSETS:
            for xs, ys in ((x + off, y), (x, y + off), ((x + off)[perm], (y + off)[perm])):
                got = fit(xs, ys)
                assert got[0] == ref[0] and all(_close(g, r) for g, r in zip(got[1:], ref[1:], strict=True)), (off, y)
