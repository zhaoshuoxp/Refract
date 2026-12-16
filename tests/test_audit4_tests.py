"""Fourth external audit, t tests, one-sample and multiple t tests, normality, correlation,
contingency and summary data (H09, H10, H11, H12, H25, H30; docs/experiments.md, E-audit6).

Every expected value comes from an independent reference (SciPy, hand formulas from the sufficient
statistics, a Monte Carlo estimate) or from Prism 11.1 (corpus/auto/audit1/i, stated where used).
Synthetic data only."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable
from refract.stats import (
    catalog,
    contingency,
    inputs,
    multiple_t,
    normality,
    one_sample,
    two_sample,
    xy_basic,
)
from refract.stats.descriptive import describe
from refract.stats.numeric import (
    Summary,
    differences_no_spread,
    entered_differences,
    moments,
)

BIG = 10.0 ** 14
SHIFTS = (10.0 ** 12, 10.0 ** 13, 10.0 ** 14)


def _table(*cols, x=None, fmt="y_single", kind="column"):
    if fmt == "y_single":
        sets = [DataSet(chr(65 + i), [["" if v is None else repr(float(v)) for v in c]]) for i, c in enumerate(cols)]
        rows = max(len(c) for c in cols)
    else:  # each col: subcolumns
        sets = [DataSet(chr(65 + i), [["" if v is None else repr(float(v)) for v in sub] for sub in c])
                for i, c in enumerate(cols)]
        rows = max(len(sub) for c in cols for sub in c)
    xs = DataSet("X", [[repr(float(v)) for v in x]], role="X") if x is not None else None
    reps = len(cols[0]) if fmt == "y_replicates" else 1
    return DataTable("T", "xy" if x is not None else kind, fmt, sets, rows, reps, x=xs)


def _summary(*groups, fmt="y_sd_n"):
    """Mean/SD/N (or Mean/SEM/N) column table: each group (mean, sd or sem, n)."""
    sets = [DataSet(chr(65 + i), [[repr(float(m))], [repr(float(e))], [repr(float(n))]]) for i, (m, e, n) in enumerate(groups)]
    return DataTable("T", "column", fmt, sets, 1)


def _run(t, key, sets=None, **opts):
    c = catalog.by_key(key)
    return inputs.run(c.analysis_class, catalog.build(c, opts, t, sets), t, sets)


def _model(out):
    return next(v for k, v in out.items() if k.endswith("Model"))


def _tests(mc):
    return {(int(a[3:]), int(b[3:])): t["value"] for a, row in mc["tests"].items() for b, t in row["value"].items()}


def _synthetic(mean, sd, n):
    """n values with exactly this sample mean and SD (well conditioned: small means only)."""
    z = np.arange(n) - (n - 1) / 2
    return mean + sd * z / z.std(ddof=1)


# ================================================================ H09: summary data
@pytest.mark.parametrize("design,key", [("UNPAIRED_T_TEST", "unpairedTTest"), ("WELCH_T_TEST", "welchTTest")])
def test_h09_summary_t_keeps_the_entered_sd_at_1e14(design, key):
    out = _run(_summary((BIG, 0.001, 10), (BIG + 1, 0.001, 10)), "t_test", design=design)
    m = out[key + "Model"]
    ref = stats.ttest_ind_from_stats(BIG, 0.001, 10, BIG + 1, 0.001, 10, equal_var=design == "UNPAIRED_T_TEST")
    assert m[key]["status"] == "VALID" and m[key]["pValue"]["isSignificant"]
    assert m[key]["t"] == pytest.approx(math.sqrt(5) * 1000, rel=1e-12)  # 2236.06798, Prism 11.1 the same
    assert m[key]["df"] == pytest.approx(18.0)
    assert m[key]["pValue"]["value"] == pytest.approx(1.8835804401236377e-50, rel=1e-6)  # Prism 11.1
    assert abs(ref.statistic) == pytest.approx(m[key]["t"], rel=1e-6)  # SciPy loses digits at 1e14
    assert m["differenceOfMeans"]["difference"] == 1.0
    assert m["differenceOfMeans"]["stdErrorOfDifference"] == pytest.approx(0.001 * math.sqrt(0.2), rel=1e-12)
    desc = out["descriptiveStatistics"]["col0"]["value"]
    assert desc["mean"] == BIG and desc["sd"] == 0.001 and desc["meanSE"] == pytest.approx(0.001 / math.sqrt(10))


@pytest.mark.parametrize("design,key", [("UNPAIRED_T_TEST", "unpairedTTest"), ("WELCH_T_TEST", "welchTTest")])
def test_h09_mean_sem_n_uses_sd_from_sem_sqrt_n(design, key):
    out = _run(_summary((BIG, 0.001, 10), (BIG + 1, 0.002, 8), fmt="y_se_n"), "t_test", design=design)
    m = out[key + "Model"][key]
    ref = stats.ttest_ind_from_stats(0.0, 0.001 * math.sqrt(10), 10, 1.0, 0.002 * math.sqrt(8), 8,
                                     equal_var=design == "UNPAIRED_T_TEST")
    assert m["status"] == "VALID"
    assert m["t"] == pytest.approx(abs(ref.statistic), rel=1e-12)
    assert m["pValue"]["value"] == pytest.approx(ref.pvalue, rel=1e-9)
    # Prism 11.1 (corpus/auto/audit1/i/sen_big): t = 475.887073 pooled, 447.213595 Welch
    assert m["t"] == pytest.approx({"unpairedTTest": 475.88707349883305, "welchTTest": 447.2135954999579}[key], rel=1e-9)


def test_h09_nearby_small_means_match_scipy():
    out = _run(_summary((0.0, 0.001, 10), (1.0, 0.001, 10)), "t_test")["unpairedTTestModel"]["unpairedTTest"]
    ref = stats.ttest_ind_from_stats(0.0, 0.001, 10, 1.0, 0.001, 10)
    assert out["t"] == pytest.approx(abs(ref.statistic), rel=1e-12)


def test_h09_degenerate_summaries_have_explicit_statuses():
    flat = _run(_summary((BIG, 0.0, 10), (BIG + 1, 0.0, 10)), "t_test")["unpairedTTestModel"]["unpairedTTest"]
    assert flat == {"status": "SD_ZERO"}
    one = _run(_summary((BIG, 0.001, 1), (BIG + 1, 0.001, 10)), "t_test")
    pooled = one["unpairedTTestModel"]["unpairedTTest"]  # one value adds no variance: df = 9
    assert pooled["status"] == "VALID" and pooled["df"] == 9.0
    assert pooled["t"] == pytest.approx(1 / (0.001 * math.sqrt(1 + 1 / 10)), rel=1e-12)
    welch = _run(_summary((BIG, 0.001, 1), (BIG + 1, 0.001, 10)), "t_test", design="WELCH_T_TEST")
    assert welch["welchTTestModel"]["welchTTest"] == {"status": "TOO_FEW_POINTS"}
    single = one["descriptiveStatistics"]["col0"]["value"]  # Prism 11.1's form for one value (corpus c/t_single)
    assert single == {"n": 1, "mean": BIG, "sd": 0.0, "meanSE": 0.0,
                      "meanCI": {"lower": "undefined", "upper": "undefined", "level": 95.0}}
    assert "nan" not in repr(one).lower()


def _bf_welch(means, sds, ns):
    """Brown-Forsythe F* and Welch W with their denominator df, by hand (Brown & Forsythe 1974;
    Welch 1951)."""
    m, v, n = np.array(means, float), np.array(sds, float) ** 2, np.array(ns, float)
    big, k = n.sum(), len(m)
    gm = (n * m).sum() / big
    den = ((1 - n / big) * v).sum()
    f = (n * (m - gm) ** 2).sum() / den
    c = (1 - n / big) * v / den
    d2 = 1 / (c ** 2 / (n - 1)).sum()
    w = n / v
    mw = (w * m).sum() / w.sum()
    lam = ((1 - w / w.sum()) ** 2 / (n - 1)).sum()
    welch = ((w * (m - mw) ** 2).sum() / (k - 1)) / (1 + 2 * (k - 2) / (k * k - 1) * lam)
    return f, d2, welch, (k * k - 1) / (3 * lam)


THREE = ((0.0, 0.001, 10), (1.0, 0.002, 8), (3.0, 0.0015, 12))


@pytest.mark.parametrize("offset", [0.0, *SHIFTS])
def test_h09_one_way_summary_from_sufficient_statistics(offset):
    groups = [(m + offset, s, n) for m, s, n in THREE]
    out = _run(_summary(*groups), "one_way", test="TUKEY")
    m = _model(out)
    ns, means, sds = [g[2] for g in THREE], [g[0] for g in THREE], [g[1] for g in THREE]
    big = sum(ns)
    gm = sum(n * x for n, x in zip(ns, means, strict=True)) / big
    ss_b = sum(n * (x - gm) ** 2 for n, x in zip(ns, means, strict=True))
    ss_w = sum((n - 1) * s * s for n, s in zip(ns, sds, strict=True))
    table = m["anovaTable"]
    assert table["colFactor"]["ss"] == pytest.approx(ss_b, rel=1e-12)
    assert table["residual"]["ss"] == pytest.approx(ss_w, rel=1e-12)
    f = (ss_b / 2) / (ss_w / (big - 3))
    assert table["colFactor"]["fTest"]["f"] == pytest.approx(f, rel=1e-12)
    ref = stats.f_oneway(*[_synthetic(x, s, n) for x, s, n in THREE])  # well conditioned, at 0
    assert table["colFactor"]["fTest"]["pValue"]["value"] == pytest.approx(ref.pvalue, rel=1e-6, abs=1e-300)
    # Tukey's SE from the residual mean square of the entered SDs; the samples' means are the entered ones
    tests = _tests(m["multipleComparisons"])
    ms_w = ss_w / (big - 3)
    assert tests[(0, 1)]["meansDifferenceSE"] == pytest.approx(math.sqrt(ms_w * (1 / 10 + 1 / 8)), rel=1e-12)
    assert tests[(0, 1)]["meansDifference"] == pytest.approx(-1.0, abs=1e-12)
    assert tests[(0, 1)]["sample1"]["value"]["mean"] == offset
    assert out["descriptiveStatistics"]["col1"]["value"]["sd"] == 0.002


@pytest.mark.parametrize("offset", [0.0, *SHIFTS])
def test_h09_brown_forsythe_welch_summary_and_games_howell(offset):
    groups = [(m + offset, s, n) for m, s, n in THREE]
    out = _run(_summary(*groups), "one_way", design="BROWN_FORSYTHE_ANOVA")
    m = _model(out)
    f, d2, w, dw = _bf_welch(*zip(*[(x, s, n) for x, s, n in THREE], strict=True))
    assert m["anovaBrownForsytheTest"]["F"] == pytest.approx(f, rel=1e-9)
    assert m["anovaBrownForsytheTest"]["dfDenominator"] == pytest.approx(d2, rel=1e-12)
    assert m["anovaWelchTest"]["W"] == pytest.approx(w, rel=1e-9)
    assert m["anovaWelchTest"]["dfDenominator"] == pytest.approx(dw, rel=1e-12)
    ref = stats.f_oneway(*[_synthetic(x, s, n) for x, s, n in THREE], equal_var=False)  # SciPy's Welch
    assert m["anovaWelchTest"]["W"] == pytest.approx(ref.statistic, rel=1e-6)
    # Prism 11.1 at 1e14 (corpus/auto/audit1/i/sdn_big_ow): Games-Howell SE of A-B 0.000774597
    gh = _tests(m["multipleComparisons"])[(0, 1)]
    assert gh["meansDifferenceSE"] == pytest.approx(math.sqrt(0.001 ** 2 / 10 + 0.002 ** 2 / 8), rel=1e-9)
    assert gh["pValueAdjusted"]["isSignificant"]


def test_h09_summary_entry_never_reaches_value_routines_for_its_moments():
    g = Summary(BIG, 0.001, 10, frame=BIG)
    mo = moments(g, BIG)
    assert (mo.n, mo.mean, mo.var, mo.offset) == (10, BIG, 0.001 ** 2, 0.0)
    assert np.std(np.asarray(g), ddof=1) == pytest.approx(0.001, rel=1e-12)  # stand-in values keep the SD
    assert describe(g)["sd"] == 0.001 and describe(Summary(5.0, 2.0, 1))["n"] == 1


def test_h09_summary_translation_sweep():
    rng = np.random.default_rng(1209)
    for _ in range(40):
        groups = [(float(rng.integers(-8, 9)) / 4, float(rng.integers(1, 9)) / 64, int(rng.integers(2, 12)))
                  for _ in range(2)]
        base = _run(_summary(*groups), "t_test")["unpairedTTestModel"]["unpairedTTest"]["pValue"]["value"]
        for s in SHIFTS:
            got = _run(_summary(*[(m + s, sd, n) for m, sd, n in groups]), "t_test")["unpairedTTestModel"]
            assert got["unpairedTTest"]["pValue"]["value"] == pytest.approx(base, rel=1e-7, abs=1e-12), (groups, s)


# ================================================================ H10: paired differences
H10_A = np.arange(8) / 64 + BIG
H10_D = np.array([1, 2, 3, 2, 4, 1, 2, 3]) / 64


def test_h10_exact_differences_on_1e14_stay_testable():
    b = H10_A + H10_D
    assert np.array_equal(b - H10_A, H10_D)
    m = two_sample.paired_t(H10_A, b)["pairedTTestModel"]
    ref = stats.ttest_1samp(H10_D, 0)
    assert m["pairedTTest"]["status"] == "VALID" and m["pairedTTest"]["pValue"]["isSignificant"]
    assert m["pairedTTest"]["pValue"]["value"] == pytest.approx(ref.pvalue, rel=1e-10)
    assert m["pairedTTest"]["pValue"]["value"] == pytest.approx(0.00046838, rel=1e-4)


def test_h10_decimals_on_1e14_are_tested_as_prism_does():
    a = [BIG + v for v in (0.1, 0.3, 0.5, 0.7, 0.9)]
    b = [BIG + v for v in (0.2, 0.4, 0.6, 0.8, 1.0)]
    m = _run(_table(a, b), "t_test", design="PAIRED_T_TEST")["pairedTTestModel"]["pairedTTest"]
    # the doubles' differences are 7/64 and 6/64: Prism 11.1 t = 26.127891, P = 1.27498e-5 (E-audit6)
    assert m["status"] == "VALID"
    assert m["t"] == pytest.approx(26.12789058968724, rel=1e-9)
    assert m["pValue"]["value"] == pytest.approx(stats.ttest_1samp(np.subtract(b, a), 0).pvalue, rel=1e-9)


@pytest.mark.parametrize("a,b", [
    ([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),  # every difference 0
    ([1.0, 2.0, 3.0], [1.5, 2.5, 3.5]),  # a constant difference
    ([0.1, 1.1, 2.0], [0.2, 1.2, 2.1]),  # 0.1 as entered: 0.1, 0.09999999999999987, 0.10000000000000009
    ([BIG, BIG + 1, BIG + 2], [BIG + 0.5, BIG + 1.5, BIG + 2.5]),  # constant on 1e14
])
def test_h10_zero_and_constant_differences_are_sd_zero(a, b):
    assert two_sample.paired_t(a, b)["pairedTTestModel"]["pairedTTest"] == {"status": "SD_ZERO"}
    row = multiple_t.paired(a, b, 1)
    assert row["status"] == "SD_ZERO" and row["p"] is None


def test_h10_rule_per_pair():
    assert not differences_no_spread(H10_A, H10_A + H10_D)
    assert differences_no_spread([0.1, 1.1, 2.0], [0.2, 1.2, 2.1])
    assert not differences_no_spread([0.0, 0.0], [1.0, 1.0 + 2 ** -40])  # beyond 12 digits: spread
    assert not differences_no_spread([], [])


def test_h10_ratio_paired_keeps_equal_ratios_sd_zero():
    out = _run(_table([1, 2, 0.1], [2, 4, 0.2]), "t_test", design="RATIO_PAIRED_T_TEST")
    assert out["ratioPairedTTestModel"]["ratioPairedTTest"]["status"] == "SD_ZERO"
    ok = two_sample.ratio_paired_t([1.0, 2.0, 4.0], [2.0, 4.5, 7.0])["ratioPairedTTestModel"]["ratioPairedTTest"]
    assert ok["pValue"]["value"] == pytest.approx(
        stats.ttest_1samp(np.log10([2.0, 4.5 / 2, 7.0 / 4]), 0).pvalue, rel=1e-10)


def test_h10_sibling_multiple_t_paired_row():
    row = multiple_t.paired(H10_A + H10_D, H10_A, 1)
    assert row["status"] == "VALID" and row["p"] == pytest.approx(stats.ttest_1samp(H10_D, 0).pvalue, rel=1e-10)


def test_h10_sibling_wilcoxon_ranks_distinct_differences_on_1e14():
    w = two_sample.wilcoxon(H10_A, H10_A + H10_D)["wilcoxonTestModel"]["wilcoxonTest"]
    ref = stats.wilcoxon(H10_D * 64, method="exact")  # ties of the integers 1..4, as the differences
    assert w["tieCount"] == 0 and w["positiveRanksSum"] == 36.0
    assert w["pValue"]["value"] == pytest.approx(ref.pvalue, rel=1e-12)
    # decimals that are equal as entered still tie (Prism's rank sums, verified)
    assert entered_differences([0.1, 0.3], [0.3, 0.5])[0] == entered_differences([0.1, 0.3], [0.3, 0.5])[1]


def test_h10_sibling_one_sample_wilcoxon_of_large_values():
    x = BIG + np.arange(1, 9) / 64
    for mu in (0.0, BIG):
        w = one_sample.wilcoxon_signed_rank(x, mu)["wilcoxonTestModel"]["wilcoxonTest"]
        assert w["positiveRanksSum"] == 36.0 and w["tieCount"] == 0
        assert w["pValue"]["value"] == pytest.approx(stats.wilcoxon(np.arange(1, 9), method="exact").pvalue)


# ================================================================ H11: Spearman
def test_h11_distinct_entered_values_on_1e14_keep_rho_1():
    a = BIG + np.arange(8) / 64
    assert len(set(a)) == 8
    r = xy_basic.spearman(a, np.arange(8))
    assert r["r"] == 1.0 and r["pValue"]["isSignificant"]
    assert r["pValue"]["value"] == pytest.approx(2 / math.factorial(8))  # exact permutation P


def test_h11_through_the_correlation_analysis():
    out = _run(_table(list(range(8)), x=list(BIG + np.arange(8) / 64)), "correlation", design="NONPARAMETRIC")
    pair = out["spearmanTestModel"]["x"]["value"]["col0"]["value"]
    assert pair["status"] == "VALID" and pair["r"] == 1.0


def test_h11_entered_values_one_ulp_apart_are_distinct():
    y = [0.15000000000000002, 0.15, 0.35, 0.35000000000000003, 1.5, 0.55]
    r = xy_basic.spearman(range(1, 7), y)["r"]
    assert r == pytest.approx(stats.spearmanr(range(1, 7), y).statistic)  # exact ranks: 0.885714


def test_h11_replicate_means_equal_up_to_rounding_tie():
    t = _table([[0.1, 0.05, 0.7, 0.3, 1.0, 0.5], [0.2, 0.25, 0.0, 0.4, 2.0, 0.6]], x=range(1, 7), fmt="y_replicates",
               kind="xy")
    out = _run(t, "correlation", design="NONPARAMETRIC")
    pair = out["spearmanTestModel"]["x"]["value"]["col0"]["value"]
    # means 0.15000000000000002 / 0.15 and 0.35 / 0.35000000000000003 tie: Prism 11.1 r = 0.912159
    assert pair["r"] == pytest.approx(stats.spearmanr(range(1, 7), [0.15, 0.15, 0.35, 0.35, 1.5, 0.55]).statistic)
    assert pair["r"] == pytest.approx(0.9121593238215745, rel=1e-12)
    assert out["status"]["warning"] == ["MEAN_VALUES_ANALYZED"]  # Prism 11.1


def test_h11_replicate_mean_ties_do_not_chain():
    u = np.spacing(1.0)
    ranks = xy_basic._ranks(np.array([1.0, 1 + 6 * u, 1 + 12 * u, 2.0]), computed=True)
    assert list(ranks) == [1.5, 1.5, 3.0, 4.0]  # 1 + 12 ulps is beyond the first value's tolerance
    assert list(xy_basic._ranks(np.array([1.0, 1 + 6 * u, 1 + 12 * u]))) == [1.0, 2.0, 3.0]  # entered


# ================================================================ H12: translation invariance
def _audit_case(i):
    y = np.random.default_rng(20261215).integers(-6, 7, (i + 1, 3, 10))[-1]
    y[0] += 2
    return y / 64


def _p_of(method, a, b, shift):
    if method == "one_sample":
        return one_sample.t_test(a, shift)["tTestModel"]["tTest"]["pValue"]["value"]
    if method == "multiple_t":
        return multiple_t.unpaired_equal_sd(a, b, 1)["p"]
    if method == "multiple_t_welch":
        return multiple_t.unpaired_unequal_sd(a, b, 1)["p"]
    if method == "multiple_t_paired":
        return multiple_t.paired(a, b, 1)["p"]
    if method == "pearson":
        return xy_basic.pearson(a, b)["pValue"]["value"]
    if method == "spearman":
        return xy_basic.spearman(a, b)["pValue"]["value"]
    if method == "ad":
        return normality.anderson_darling(a, 0.05)["pValue"]["value"]
    if method == "ks":
        return normality.kolmogorov_smirnov(a, 0.05)["pValue"]["value"]
    if method == "dagostino":
        return normality.dagostino_pearson(a, 0.05)["pValue"]["value"]
    if method == "shapiro":
        return normality.shapiro_wilk(a, 0.05)["pValue"]["value"]
    if method == "unpaired":
        return two_sample.unpaired_t(a, b)["unpairedTTestModel"]["unpairedTTest"]["pValue"]["value"]
    if method == "welch":
        return two_sample.unpaired_t(a, b, welch=True)["welchTTestModel"]["welchTTest"]["pValue"]["value"]
    if method == "paired":
        return two_sample.paired_t(a, b)["pairedTTestModel"]["pairedTTest"]["pValue"]["value"]
    raise AssertionError(method)


@pytest.mark.parametrize("method,i", [("one_sample", 40), ("multiple_t", 2), ("pearson", 13), ("ad", 6), ("ks", 6)])
def test_h12_audit_cases_are_translation_invariant(method, i):
    a, b, _ = _audit_case(i)
    assert np.array_equal(a + BIG - BIG, a)
    p0, p1 = _p_of(method, a, b, 0.0), _p_of(method, a + BIG, b + BIG, BIG)
    assert p1 == pytest.approx(p0, abs=1e-7)


def test_h12_one_sample_null_shifts_with_the_data():
    a = _audit_case(40)[0]
    m = one_sample.t_test(a + BIG, BIG)["tTestModel"]
    ref = stats.ttest_1samp(a, 0)
    assert m["tTest"]["pValue"]["value"] == pytest.approx(ref.pvalue, rel=1e-12)
    assert m["discrepancy"]["discrepancy"] == pytest.approx(a.mean(), rel=1e-15)
    assert m["tTest"]["pValue"]["isSignificant"] == (ref.pvalue < 0.05)


METHODS = ("one_sample", "multiple_t", "multiple_t_welch", "multiple_t_paired", "pearson", "spearman", "ad", "ks",
           "dagostino", "shapiro", "unpaired", "welch", "paired")


@pytest.mark.parametrize("method", METHODS)
def test_h12_translation_sweep_200_matrices(method):
    """200 seeded matrices of 1/64-unit data (every double exact) and shifts 1e12 .. 1e14: the same P
    within 1e-7 and the same decision at 0.05."""
    rng = np.random.default_rng(461)
    for k in range(200):
        y = rng.integers(-6, 7, (2, 10)) / 64
        y[0] += 2 / 64
        a, b = y
        if np.ptp(a) == 0 or np.ptp(b) == 0 or np.ptp(b - a) == 0:
            continue
        p0 = _p_of(method, a, b, 0.0)
        for s in SHIFTS:
            p1 = _p_of(method, a + s, b + s, s)
            assert p1 == pytest.approx(p0, abs=1e-7), (method, k, s, p0, p1)
            assert (p1 < 0.05) == (p0 < 0.05)


def test_h12_column_statistics_and_correlation_matrix_at_1e14():
    a, b, c = _audit_case(13)
    base = describe(a)
    big = describe(a + BIG)
    assert big["sd"] == pytest.approx(base["sd"], rel=1e-12)
    assert big["skewness"] == pytest.approx(base["skewness"], rel=1e-9, abs=1e-12)
    assert big["kurtosis"] == pytest.approx(base["kurtosis"], rel=1e-9, abs=1e-12)
    out = _run(_table(*(v + BIG for v in (a, b, c))), "corr_matrix")
    r = out["pearsonTestModel"]["col0"]["value"]["col1"]["value"]["r"]
    assert r == pytest.approx(stats.pearsonr(a, b).statistic, rel=1e-12)


def test_h12_dagostino_of_symmetric_data_scores_no_skewness():
    x = np.arange(12.0)
    k2 = normality.dagostino_pearson(x, 0.05)["K2"]
    assert k2 == pytest.approx(stats.kurtosistest(x).statistic ** 2, rel=1e-12)  # skewness exactly 0
    assert k2 == pytest.approx(1.310726776287926, rel=1e-12)  # Prism 11.1 (E-audit6)
    rnd = np.random.default_rng(5).normal(size=40)
    assert normality.dagostino_pearson(rnd, 0.05)["K2"] == pytest.approx(stats.normaltest(rnd).statistic, rel=1e-10)


# ================================================================ H25: fractional counts
def _contingency(rows, method="CHI_SQUARE_TEST", **calc):
    c = catalog.by_key("contingency")
    params = catalog.build(c, {"method": method})
    params["calc"].update(calc)
    sets = [DataSet(f"O{j + 1}", [[repr(float(r[j])) for r in rows]]) for j in range(len(rows[0]))]
    t = DataTable("CT", "contingency", "y_single", sets, len(rows))
    return inputs.run(c.analysis_class, params, t, None)


EVERYTHING = {"relativeRisk": {"calculate": True, "ciMethod": "CI_RELATIVE_RISK_METHOD_KATZ_LOG"},
              "oddsRatio": {"calculate": True, "ciMethod": "CI_ODDS_RATIO_METHOD_WOOLF_LOGIT"},
              "differenceBetweenProportions": {"calculate": True},
              "proportions": {"calculate": True}}


@pytest.mark.parametrize("method", ["CHI_SQUARE_TEST", "FISHER_EXACT_TEST"])
def test_h25_fractional_counts_compute_nothing(method):
    out = _contingency([[1.9, 10], [2, 10]], method, **EVERYTHING)
    # Prism 11.1 (E-audit6): INVALID_INPUT_DATA_VALUE, no test and no derived measure
    assert out == {"status": {"error": "INVALID_INPUT_DATA_VALUE", "warning": []},
                   "dataSummary": {"rowCount": 2.0, "colCount": 2.0}}


def test_h25_fractional_counts_in_larger_tables():
    out = _contingency([[2.5, 3, 4.2], [4, 1, 3]], **EVERYTHING)
    assert out["status"]["error"] == "INVALID_INPUT_DATA_VALUE" and "chiSquareTest" not in out


def test_h25_whole_counts_keep_every_measure():
    out = _contingency([[2, 10], [2, 10]], **EVERYTHING)
    assert out["status"]["error"] == "VALID"
    assert out["relativeRiskModel"]["relativeRisk"]["value"] == pytest.approx((2 / 12) / (2 / 12))
    assert out["oddsRatioModel"]["oddsRatio"]["value"] == pytest.approx(1.0)
    chi = stats.chi2_contingency([[2, 10], [2, 10]], correction=False)
    assert out["chiSquareTest"]["chiSquared"] == pytest.approx(chi[0], abs=1e-12)
    rr = contingency.contingency({"calc": {"method": "CHI_SQUARE_TEST", **EVERYTHING}}, [[3, 9], [2, 10]])
    assert rr["relativeRiskModel"]["relativeRisk"]["value"] == pytest.approx((3 / 12) / (2 / 12))


# ================================================================ H30: K-S above 0.10
def _ks_only(cols, alpha):
    return _run(_table(*cols), "normality", alpha=alpha, dAgostinoPearson=False, shaproWilks=False,
                andersonDarling=False)


def _monte_carlo_lilliefors(d, n, reps=40000, seed=30):
    x = np.random.default_rng(seed).standard_normal((reps, n))
    z = np.sort((x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, ddof=1, keepdims=True), axis=1)
    c = stats.norm.cdf(z)
    i = np.arange(1, n + 1)
    dist = np.maximum((i / n - c).max(axis=1), (c - (i - 1) / n).max(axis=1))
    return float((dist >= d).mean())


MID = [19.0, 12.0, 13.0, 4.0, 0.0, 0.0, 1.0, 5.0, 1.0, 0.0, 7.0, 0.0, 10.0, 3.0, 4.0]  # Dallal-Wilkinson P 0.178


def test_h30_p_above_0_10_does_not_reject_at_alpha_0_2():
    out = _ks_only([list(range(12))], 0.2)
    m = out["samples"]["col0"]["value"]["normalityModel"]
    ks = m["kolmogorovSmirnovTest"]
    assert ks["distance"] == pytest.approx(0.0892963, abs=1e-7)  # statsmodels' lilliefors, the audit
    assert ks["pValue"]["state"] == "P_VALUE_GREATER" and ks["pValue"]["value"] == 0.1  # Prism's report
    assert _monte_carlo_lilliefors(ks["distance"], 12) > 0.9  # far above 0.2
    assert ks["pValue"]["isSignificant"] is False and m["allTestsPassed"] is True


def test_h30_p_between_0_10_and_alpha_rejects():
    out = _ks_only([MID], 0.2)
    m = out["samples"]["col0"]["value"]["normalityModel"]
    ks = m["kolmogorovSmirnovTest"]
    assert ks["pValue"]["state"] == "P_VALUE_GREATER"
    assert 0.1 < _monte_carlo_lilliefors(ks["distance"], 15) < 0.2
    assert ks["pValue"]["isSignificant"] is True and m["allTestsPassed"] is False  # Prism 11.1 the same


def test_h30_alpha_at_most_0_10_is_decided_by_the_bound():
    for alpha in (0.05, 0.1):
        m = _ks_only([MID, list(range(12))], alpha)["samples"]
        for col in ("col0", "col1"):
            ks = m[col]["value"]["normalityModel"]["kolmogorovSmirnovTest"]
            assert ks["pValue"]["isSignificant"] is False


def test_h30_lilliefors_table_against_monte_carlo():
    rng = np.random.default_rng(3030)
    for n in (6, 12, 33, 120):
        for _ in range(3):
            x = rng.standard_normal(n)
            d = normality.kolmogorov_smirnov(x, 0.05)["distance"]
            mc = _monte_carlo_lilliefors(d, n, reps=20000, seed=n)
            ours = normality.lilliefors_p(d, n)
            if 0.11 < mc < 0.98:
                assert ours == pytest.approx(mc, abs=0.02), (n, d)


def test_h30_overall_flag_with_every_test():
    out = _run(_table(list(range(12))), "normality", alpha=0.2)
    m = out["samples"]["col0"]["value"]["normalityModel"]
    assert all(not m[k]["pValue"]["isSignificant"] for k in
               ("dAgostinoPearsonTest", "andersonDarlingTest", "shapiroWilkTest", "kolmogorovSmirnovTest"))
    assert m["allTestsPassed"] is True  # Prism 11.1 says False: its K-S decision from the bound (E-audit6)
