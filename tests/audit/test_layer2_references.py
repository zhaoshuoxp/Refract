"""Layer 2 - independent numerical checks.

REFERENCES records every independent check of the suite: the entry, the quantity, the reference
(SciPy, statsmodels, NumPy or a hand formula), method, tail, confidence level, correction family
and tolerance, and the test that applies it. test_reference_table_is_live verifies the named tests
exist. The tests below add references for entries the audit only covered by workflows, and guard
tiny P values: support.assert_p_close never accepts 0 (or a value outside [0, 1]) for a positive
reference, unlike approx(..., abs=1e-12) which the audit's controls used."""

from __future__ import annotations

import importlib
import math

import numpy as np
import pytest
from scipy import stats

from .support import assert_p_close, case, run, table

R = "rel 1e-7, abs 1e-10"
REFERENCES = [
    # (entry, quantity, reference, method, tail, ci, correction, tolerance, test)
    ("mv_linear", "slope, F, P", "scipy.stats.linregress", "shifted OLS", "two", "-", "-", "abs 1e-12",
     "test_layer4_invariants::test_r02_response_shift_preserves_full_and_reduced_models"),
    ("frequency", "binned counts and proportions", "hand: two observations", "half-bin endpoints", "-", "-", "-",
     "exact", "test_layer2_references::test_r09_histogram_counts_and_percentages"),
    ("one_sample", "t, df, P", "scipy.stats.ttest_1samp", "one-sample t", "two", "99.99%", "-", "rel 1e-9",
     "test_layer2_references::test_r13_geometric_overflow_preserves_arithmetic_inference"),
    ("column_stats", "arithmetic CI", "scipy.stats.ttest_1samp", "one-sample t", "two", "99.99%", "-", "approx",
     "test_layer2_references::test_r13_geometric_overflow_preserves_arithmetic_inference"),
    ("one_sample", "P", "scipy.stats.ttest_1samp", "one-sample t", "two", "-", "-", "rel 1e-9, P>0 guard",
     "test_prior_controls::test_ordinary_samples"),
    ("t_test", "P", "scipy.stats.ttest_ind / ttest_rel", "unpaired, Welch, paired t", "two", "-", "-",
     "rel 1e-9, P>0 guard", "test_prior_controls::test_ordinary_samples"),
    ("one_way", "P", "scipy.stats.f_oneway", "ordinary ANOVA", "upper F", "-", "-", "rel 1e-9, P>0 guard",
     "test_prior_controls::test_ordinary_samples"),
    ("correlation", "P", "scipy.stats.pearsonr", "Pearson", "two / greater", "-", "-", "rel 1e-9",
     "test_prior_controls::test_ordinary_samples"),
    ("multiple_t", "q", "scipy.stats.false_discovery_control", "Benjamini-Hochberg", "-", "-", "FDR BH",
     "rtol 1e-9", "test_prior_controls::test_ordinary_samples"),
    ("one_way", "Welch P, Brown-Forsythe F", "statsmodels anova_oneway", "unequal / bf", "upper", "-", "-", R,
     "test_ref_models::test_anova"),
    ("one_way", "RM residual SS, F", "hand: double-centred residuals", "RM ANOVA, sphericity", "upper", "-", "-",
     R, "test_ref_models::test_anova"),
    ("two_way", "row/column F", "hand: balanced sums of squares", "ordinary two-way", "upper", "-", "-", R,
     "test_ref_models::test_anova"),
    ("mv_linear", "coefficients", "numpy.linalg.lstsq", "OLS", "-", "-", "-", R, "test_ref_models::test_models"),
    ("mv_logistic", "coefficients", "statsmodels Logit", "ML", "-", "-", "-", R, "test_ref_models::test_models"),
    ("logistic", "coefficients", "statsmodels Logit", "ML", "-", "-", "-", R, "test_ref_models::test_models"),
    ("cox", "coefficient", "statsmodels PHReg", "partial likelihood (Breslow)", "-", "-", "-", R,
     "test_ref_models::test_models"),
    ("pca", "eigenvalues", "numpy.linalg.eigvalsh of the correlation", "PCA", "-", "-", "-", R,
     "test_ref_models::test_models"),
    ("linear", "slope", "scipy.stats.linregress", "OLS", "-", "-", "-", R, "test_ref_models::test_models"),
    ("contingency", "P", "scipy.stats.fisher_exact / chi2_contingency", "Fisher, chi-square no Yates", "two",
     "-", "-", R, "test_ref_models::test_counts_curve_and_pairs"),
    ("observed_expected", "P", "scipy.stats.chisquare", "chi-square GOF", "upper", "-", "-", R,
     "test_ref_models::test_counts_curve_and_pairs"),
    ("auc", "total area", "scipy.integrate.trapezoid", "trapezoid", "-", "-", "-", R,
     "test_ref_models::test_counts_curve_and_pairs"),
    ("roc", "area", "hand: Mann-Whitney U / mn", "empirical ROC", "-", "-", "-", R,
     "test_ref_models::test_counts_curve_and_pairs"),
    ("mv_t", "P", "scipy.stats.ttest_rel (shuffled subjects)", "paired t", "two", "-", "-", R,
     "test_ref_models::test_counts_curve_and_pairs"),
    ("correlation", "P invariance", "scipy.stats.pearsonr (250 Hypothesis examples)", "Pearson", "two", "-", "-",
     R, "test_ref_models::test_permutation_and_scaling"),
    ("survival", "log-rank chi-square, P", "statsmodels survdiff", "log-rank", "upper", "-", "-", "approx",
     "test_ref_lifecycle::test_survival"),
    ("column_stats", "mean, n, SD", "numpy (30-step edit histories)", "sample SD", "-", "-", "-", "approx",
     "test_ref_lifecycle::test_history"),
    ("normalize", "values", "numpy min-max", "-", "-", "-", "-", "atol 1e-12", "test_ref_more::test_tables"),
    ("transform", "values", "numpy", "Y*K", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("fraction", "values", "numpy column sums", "-", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("row_stats", "mean, SD, n", "numpy", "-", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("baseline", "values", "numpy subtraction", "-", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("transpose", "values", "numpy transpose", "-", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("prune", "values", "numpy means of pairs", "-", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("smooth", "integral", "scipy cumulative_trapezoid", "-", "-", "-", "-", "rtol 1e-7",
     "test_ref_more::test_tables"),
    ("frequency", "n, mean, SD", "numpy", "-", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("bland_altman", "bias, SD", "numpy differences", "-", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("select", "values", "numpy log10", "-", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("mv_desc", "SD", "numpy", "sample SD", "-", "-", "-", "rtol 1e-7", "test_ref_more::test_tables"),
    ("interpolate", "line", "numpy.polyfit", "OLS line", "-", "-", "-", "atol 1e-6", "test_ref_more::test_tables"),
    ("nonlinear", "line", "numpy.polyfit", "OLS line", "-", "-", "-", "atol 1e-6", "test_ref_more::test_tables"),
    ("p_values", "adjusted P", "hand: Bonferroni / Holm-Sidak", "-", "-", "-", "Bonferroni, Holm-Sidak",
     "rel 1e-12", "test_layer6_workflows::test_h24_neighbours_agree"),
    ("mv_survival", "pairwise log-rank, adjusted P", "hand log-rank (cross-checked with survdiff)",
     "log-rank", "upper", "-", "Holm-Sidak, all pairs", "rel 1e-9", "test_layer6_workflows::test_h26_all_estimable_family"),
    ("two_way", "within-row P", "scipy.stats.ttest_rel + hand Holm-Sidak", "RM by columns", "two", "-",
     "Holm-Sidak, one family", "rel 1e-9", "test_layer6_workflows::test_h29_within_rows_family_and_graph"),
    ("corr_matrix", "r, P", "scipy.stats.pearsonr", "Pearson", "two", "-", "-", "rel 1e-9, P>0 guard",
     "test_layer2_references::test_correlation_matrices"),
    ("mv_corr", "r, P", "scipy.stats.pearsonr", "Pearson", "two", "-", "-", "rel 1e-9, P>0 guard",
     "test_layer2_references::test_correlation_matrices"),
    ("deming", "slope, intercept", "hand: orthogonal regression (SD ratio 1)", "Deming", "-", "-", "-",
     "rel 1e-7", "test_layer2_references::test_deming_orthogonal"),
    ("nested_t", "t, df, P", "scipy.stats.ttest_ind on subgroup means (balanced)", "nested t", "two", "-", "-",
     "rel 1e-7", "test_layer2_references::test_nested_t_balanced"),
    ("three_way", "SS, F, P", "statsmodels OLS + anova_lm (balanced)", "three-way ANOVA", "upper", "-", "-",
     "rel 1e-7", "test_layer2_references::test_three_way_balanced"),
    ("nway", "SS, F, P", "statsmodels OLS + anova_lm (balanced)", "two-factor ANOVA", "upper", "-", "-",
     "rel 1e-7", "test_layer2_references::test_nway_balanced"),
    ("mv_nonlinear", "line per group", "numpy.polyfit", "OLS line", "-", "-", "-", "atol 1e-6",
     "test_layer2_references::test_mv_nonlinear_line"),
    ("normality", "K-S distance, A-D statistic", "statsmodels lilliefors / scipy.stats.anderson", "normality",
     "-", "-", "-", "rel 1e-7", "test_layer2_references::test_normality_statistics"),
    ("extract", "rearranged values", "hand: expected layout of a column subset", "-", "-", "-", "-", "exact",
     "test_prior_third::test_extract_subset"),
    ("hclust", "cophenetic correlation", "scipy.cluster.hierarchy (average, standardized)", "UPGMA", "-", "-",
     "-", "rel 1e-9", "test_layer2_references::test_hclust_cophenetic"),
]


def test_reference_table_is_live():
    for row in REFERENCES:
        assert len(row) == 9, row
        module, func = row[-1].split("::")
        mod = importlib.import_module(f"{__package__}.{module}")
        assert callable(getattr(mod, func, None)), row[-1]


# ----------------------------------------------------------------- tiny P values
def _separated(n=30, gap=40.0, seed=3):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    return a, a[::-1] * 0.7 + gap + rng.normal(size=n) * 0.3


@pytest.mark.parametrize("design", ["UNPAIRED_T_TEST", "WELCH_T_TEST", "PAIRED_T_TEST"])
def test_tiny_p_two_sample(design):
    a, b = _separated()
    out = run(table(a, b), "t_test", design=design)
    model = next(v for k, v in out.items() if k.endswith("Model"))
    test = next(v for k, v in model.items() if isinstance(v, dict) and "pValue" in v)
    ref = {
        "UNPAIRED_T_TEST": stats.ttest_ind(a, b),
        "WELCH_T_TEST": stats.ttest_ind(a, b, equal_var=False),
        "PAIRED_T_TEST": stats.ttest_rel(a, b),
    }[design].pvalue
    assert ref < 1e-20
    assert_p_close(test["pValue"]["value"], ref, rel=1e-6)


def test_tiny_p_anova_and_correlation():
    a, b = _separated()
    c = b + 15
    f = run(table(a, b, c), "one_way")["ordinaryAnovaModel"]["anovaTable"]["colFactor"]["fTest"]
    ref = stats.f_oneway(a, b, c).pvalue
    assert ref < 1e-20
    assert_p_close(f["pValue"]["value"], ref, rel=1e-6)
    x = np.arange(30.0)
    y = 3 * x + np.random.default_rng(4).normal(size=30) * 0.5
    v = run(table(y, x=x), "correlation")["pearsonTestModel"]["x"]["value"]["col0"]["value"]
    ref = stats.pearsonr(x, y).pvalue
    assert ref < 1e-20
    assert_p_close(v["pValue"]["value"], ref, rel=1e-6)


def test_tiny_p_contingency():
    t = table([400, 20], [30, 380], kind="contingency")
    ref = stats.fisher_exact([[400, 30], [20, 380]]).pvalue
    assert ref < 1e-20
    assert_p_close(run(t, "contingency")["fisherExactTest"]["pValue"]["value"], ref, rel=1e-6)
    ref = stats.chi2_contingency([[400, 30], [20, 380]], correction=False).pvalue
    out = run(t, "contingency", method="CHI_SQUARE_TEST")["chiSquareTest"]["pValue"]["value"]
    assert_p_close(out, ref, rel=1e-6)


def test_assert_p_close_rejects_zero():
    with pytest.raises(AssertionError):
        assert_p_close(0.0, 1e-30)
    with pytest.raises(AssertionError):
        assert_p_close(float("nan"), 0.5)
    with pytest.raises(AssertionError):
        assert_p_close(1.5, 1.0)
    # the audit's old comparison would have accepted it:
    assert 0.0 == pytest.approx(1e-30, abs=1e-12, rel=1e-9)


# ----------------------------------------------------------------- entries the audit only exercised
def _data(seed=5):
    rng = np.random.default_rng(seed)
    return np.round(rng.normal(size=(3, 12)), 3)


@pytest.mark.parametrize("key", ["corr_matrix", "mv_corr"])
def test_correlation_matrices(key):
    cols = _data()
    out = run(table(*cols, kind="multivariable" if key == "mv_corr" else "column"), key)
    m = out["pearsonTestModel"]
    for i in range(3):
        for j in range(i + 1, 3):
            v = m[f"col{i}"]["value"][f"col{j}"]["value"]
            ref = stats.pearsonr(cols[i], cols[j])
            assert v["r"] == pytest.approx(ref.statistic, rel=1e-9)
            assert_p_close(v["pValue"]["value"], ref.pvalue, rel=1e-9)
            assert out["_tables"]["Pearson r"]["rows"][i][j] == pytest.approx(ref.statistic, rel=1e-12)


def test_deming_orthogonal():
    x, y, _ = _data(6)
    y = 0.8 * x + 0.3 * y
    m = run(table(y, x=x), "deming")["models"]["col0"]["value"]["model"]
    sxx, syy = np.var(x, ddof=1), np.var(y, ddof=1)
    sxy = np.cov(x, y)[0, 1]
    slope = (syy - sxx + math.sqrt((syy - sxx) ** 2 + 4 * sxy**2)) / (2 * sxy)
    assert m["status"] == "COMPLETED"
    assert m["parameters"]["Slope"]["estimate"] == pytest.approx(slope, rel=1e-7)
    assert m["parameters"]["Y-intercept"]["estimate"] == pytest.approx(y.mean() - slope * x.mean(), rel=1e-7)


def test_nested_t_balanced():
    _, t, sets, opts = case("nested_t")
    out = run(t, "nested_t", sets, **opts)
    means = [[np.mean([float(v) for v in sub]) for sub in d.subcolumns] for d in t.datasets]
    ref = stats.ttest_ind(means[0], means[1])
    tt = out["tTestModel"]["fixedEffects"]["colFactor"]["tTest"]
    assert tt["df"] == pytest.approx(ref.df)
    assert abs(tt["t"]) == pytest.approx(abs(ref.statistic), rel=1e-7)
    assert_p_close(tt["pValue"]["value"], ref.pvalue, rel=1e-7)


def _anova_lm(frame, formula):
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    return anova_lm(smf.ols(formula, data=frame).fit(), typ=2)


def test_three_way_balanced():
    import pandas as pd

    _, t, sets, opts = case("three_way")
    out = run(t, "three_way", sets, **opts)["ordinaryAnovaModel"]["anovaTable"]
    rows = []
    for c, d in enumerate(t.datasets):
        for sub in d.subcolumns:
            for r, v in enumerate(sub):
                rows.append({"y": float(v), "r": r, "a": c // 2, "b": c % 2})
    ref = _anova_lm(pd.DataFrame(rows), "y ~ C(r) * C(a) * C(b)")
    pairs = {"rowFactor": "C(r)", "colABCDFactor": "C(a)", "colACBDFactor": "C(b)",
             "rowFactorVsColABCDFactor": "C(r):C(a)", "rowFactorVsColACBDFactor": "C(r):C(b)"}
    for ours, theirs in pairs.items():
        assert out[ours]["ss"] == pytest.approx(ref.loc[theirs, "sum_sq"], rel=1e-7), ours
        assert out[ours]["fTest"]["f"] == pytest.approx(ref.loc[theirs, "F"], rel=1e-7), ours
        assert_p_close(out[ours]["fTest"]["pValue"]["value"], ref.loc[theirs, "PR(>F)"], rel=1e-7)


def test_nway_balanced():
    import pandas as pd

    _, t, sets, opts = case("nway")
    out = run(t, "nway", sets, **opts)["ordinaryModel"]["anovaTable"]["fixedEffects"]
    y = [float(v) for v in t.datasets[3].subcolumns[0]]
    e = t.datasets[4].subcolumns[0]
    g = t.datasets[6].subcolumns[0]
    ref = _anova_lm(pd.DataFrame({"y": y, "E": e, "G": g}), "y ~ C(E) * C(G)")
    names = {"E": "C(E)", "G": "C(G)"}
    found = {c["name"]: c for c in out}
    for ours, theirs in names.items():
        assert found[ours]["ss"] == pytest.approx(ref.loc[theirs, "sum_sq"], rel=1e-7)
        assert_p_close(found[ours]["fTest"]["pValue"]["value"], ref.loc[theirs, "PR(>F)"], rel=1e-7)


def test_mv_nonlinear_line():
    _, t, sets, opts = case("mv_nonlinear")
    out = run(t, "mv_nonlinear", sets, **opts)["models"]
    x = np.array([float(v) for v in t.datasets[2].subcolumns[0]])
    y = np.array([float(v) for v in t.datasets[3].subcolumns[0]])
    g = np.array(t.datasets[4].subcolumns[0])
    for m in out.values():
        level = m["id"]["var"]["factorList"][0]["value"]
        slope, intercept = np.polyfit(x[g == level], y[g == level], 1)
        p = m["value"]["parameters"]
        assert p["Slope"]["estimate"] == pytest.approx(slope, abs=1e-6)
        assert p["YIntercept"]["estimate"] == pytest.approx(intercept, abs=1e-6)


def test_hclust_cophenetic():
    from scipy.cluster.hierarchy import cophenet, linkage
    from scipy.spatial.distance import pdist

    cols = _data(8)
    out = run(table(*cols, kind="multivariable"), "hclust", clusters=2)["rows"]
    z = np.column_stack(cols)
    z = (z - z.mean(0)) / z.std(0, ddof=1)
    d = pdist(z)
    ref, _ = cophenet(linkage(d, "average"), d)
    assert out["copheneticCorrelation"] == pytest.approx(ref, rel=1e-9)


def test_normality_statistics():
    from statsmodels.stats.diagnostic import lilliefors

    a = _data(9)[0] * 3 + 10
    m = run(table(a), "normality")["samples"]["col0"]["value"]["normalityModel"]
    d, _ = lilliefors(a)
    assert m["kolmogorovSmirnovTest"]["distance"] == pytest.approx(d, rel=1e-7)
    n = len(a)
    z = np.sort((a - a.mean()) / a.std(ddof=1))
    i = np.arange(1, n + 1)
    # hand A2 (Stephens): -n - mean((2i - 1) (log F(z_i) + log(1 - F(z_(n+1-i)))))
    a2 = -n - np.mean((2 * i - 1) * (stats.norm.logcdf(z) + stats.norm.logsf(z[::-1])))
    ad = m["andersonDarlingTest"]["A2"]
    assert ad == pytest.approx(a2, rel=1e-7) or ad == pytest.approx(a2 * (1 + 0.75 / n + 2.25 / n**2), rel=1e-7)


@pytest.mark.parametrize("values,width", [([0.05, 0.95], 0.1), ([0.015, 0.02], 0.01)])
def test_r09_histogram_counts_and_percentages(values, width):
    for mode, total in [("VALUE_COUNT", 2), ("RELATIVE_PERCENTAGES", 100), ("RELATIVE_FRACTIONS", 1)]:
        out = run(table(values), "frequency", bin=width, tabulate=mode)
        counts = [r[1] for r in out["_tables"]["Frequency distribution"]["rows"]]
        assert sum(counts) == total
        if width == 0.1:
            assert counts[0] == counts[-1] == total / 2
        assert out["samples"]["col0"]["value"]["binsSummary"] == {"binnedValuesCount": 2, "excludedValuesCount": 0}


def test_r13_geometric_overflow_preserves_arithmetic_inference():
    t = table([1, 2])
    desc = run(t, "column_stats", level=99.99)["samples"]["col0"]["value"]["descriptiveStatistics"]
    assert desc["geometricMeanCI"]["upper"] == "undefined"
    assert desc["geometricMean"] == pytest.approx(math.sqrt(2))
    ref = stats.ttest_1samp([1, 2], 0)
    assert desc["meanCI"]["upper"] == pytest.approx(ref.confidence_interval(0.9999).high)
    result = run(t, "one_sample", alpha=0.0001)["samples"]["col0"]["value"]["tTestModel"]["tTest"]
    assert result["t"] == pytest.approx(ref.statistic) and result["df"] == 1
    assert_p_close(result["pValue"]["value"], ref.pvalue)
