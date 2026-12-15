"""Regression tests for the statistics defects of an external review (one test per defect). The
inputs are generated here; the expected values are Prism 11.1's for the same inputs
(docs/experiments.md, E-audit3) or follow from the definitions."""

import math

import numpy as np
import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, multiple_t, normality, survival
from refract.stats import inputs as INP


def _text(values) -> list[str]:
    return ["" if v is None else repr(float(v)) for v in values]


def _column(*cols) -> DataTable:
    n = max(len(c) for c in cols)
    sets = [DataSet(chr(65 + i), [_text(list(c) + [None] * (n - len(c)))], uid=f"u{i}") for i, c in enumerate(cols)]
    return DataTable("T", "column", "y_single", sets, n, sheet_uid="s0")


def _grouped(a_rows, b_rows) -> DataTable:
    """Rows of replicates for data sets A and B."""
    reps = len(a_rows[0])
    sets = [DataSet(t, [_text([r[k] for r in rows]) for k in range(reps)], uid=f"u{i}")
            for i, (t, rows) in enumerate((("A", a_rows), ("B", b_rows)))]
    return DataTable("G", "grouped", "y_replicates", sets, len(a_rows), replicates=reps,
                     row_titles=DataSet(None, [[f"R{i}" for i in range(len(a_rows))]], role="RT"), sheet_uid="s1")


def _run(key: str, table: DataTable, **opts) -> dict:
    choice = catalog.by_key(key)
    return INP.run(choice.analysis_class, catalog.build(choice, opts, table), table)


# --- multiple t tests: rows without variation -----------------------------------------------------

A_ROWS = [(1, 1, 1), (1, 2, 3), (2, 2, 2), (1, 2, 3), (3, 5, 4), (1, 2, 4), (10, 12, 11)]
B_ROWS = [(1, 1, 1), (100, 101, 104), (5, 5, 5), (2, 3, 4), (6, 9, 7), (2, 4, 8), (11, 12, 15)]


def _mt(design: str, correction: str = "FDR", fdr: str | None = None) -> dict:
    table = _grouped(A_ROWS, B_ROWS)
    choice = catalog.by_key("multiple_t")
    params = catalog.build(choice, {"design": design, "correction": correction}, table)
    if fdr:
        params["multipleComparisons"]["fdr"]["test"] = fdr
    return INP.run(choice.analysis_class, params, table)


def test_multiple_t_rows_without_variation_are_sd_zero_and_out_of_the_family():
    """A row of identical values used to get P = nan and count as a discovery (q = 4.5e-05)."""
    table = _grouped([(1, 1, 1), (1, 2, 3)], [(1, 1, 1), (100, 101, 104)])
    out = _run("multiple_t", table, design="MULTIPLE_PAIRED_TWO_SAMPLE_TESTS")
    assert out["summary"]["validTestCount"] == 1 and out["summary"]["discoveryCount"] == 1
    row0 = out["rows"]["row0"]["value"]
    assert row0["pairedTTestModel"]["pairedTTest"] == {"status": "SD_ZERO", "t": "undefined", "df": 2.0}
    assert row0["pairedTTestModel"]["meanOfDifferences"]["stdErrorOfDifferences"] == 0.0
    assert "qValue" not in row0
    assert out["rows"]["row1"]["value"]["qValue"]["value"] == pytest.approx(4.518661852004494e-05, rel=1e-9)

    # Prism's family: the four rows with a P value (BH threshold 0.01 x 1/4)
    bh = _mt("MULTIPLE_PAIRED_TWO_SAMPLE_TESTS", fdr="BENJAMINI_HOCHBERG")
    assert bh["summary"]["validTestCount"] == 4 and bh["summary"]["discoveryCount"] == 1
    assert bh["summary"]["threshold"] == pytest.approx(0.0025)
    assert [r for r in range(7) if bh["rows"][f"row{r}"]["value"]["pairedTTestModel"]["pairedTTest"]["status"]
            == "SD_ZERO"] == [0, 2, 3]
    holm = _mt("MULTIPLE_PAIRED_TWO_SAMPLE_TESTS", "STATISTICAL")
    assert holm["summary"]["significantCount"] == 2
    assert holm["summary"]["threshold"] == pytest.approx(0.016952427508441503, rel=1e-9)


def test_multiple_unpaired_t_tests_of_constant_groups_do_not_divide_by_zero():
    """Both groups constant: the equal-SD and the Welch test used to raise ZeroDivisionError."""
    eq = _mt("MULTIPLE_UNPAIRED_TWO_SAMPLE_EQUAL_SD_TESTS")
    m = eq["rows"]["row2"]["value"]["unpairedEqualSDTTestModel"]
    assert m["unpairedTTest"] == {"status": "SD_ZERO", "t": "undefined", "df": 4.0}
    assert m["differenceOfMeans"]["difference"] == -3.0 and m["differenceOfMeans"]["stdErrorOfDifference"] == 0.0
    assert eq["summary"]["validTestCount"] == 5
    assert eq["summary"]["threshold"] == pytest.approx(0.0024752475247524753, rel=1e-9)
    welch = _mt("MULTIPLE_UNPAIRED_TWO_SAMPLE_UNEQUAL_SD_TESTS")
    w = welch["rows"]["row0"]["value"]["unpairedUnequalSDTTestModel"]["unpairedTTest"]
    assert w == {"status": "SD_ZERO", "t": "undefined", "df": "undefined"}
    assert welch["summary"]["validTestCount"] == 5 and welch["summary"]["discoveryCount"] == 1


def test_multiple_ratio_paired_t_tests_of_equal_ratios_are_sd_zero():
    """1/2, 2/4, 4/8: the log ratios differ in the last bit only; Prism calls the row SD_ZERO and
    reports the mean log ratio as the geometric mean."""
    out = _mt("MULTIPLE_RATIO_PAIRED_TWO_SAMPLE_TESTS")
    row5 = out["rows"]["row5"]["value"]["ratioPairedTTestModel"]
    assert row5["ratioPairedTTest"]["status"] == "SD_ZERO"
    assert row5["ratioOfPairs"]["geometricMeanOfRatios"] == pytest.approx(math.log10(0.5))
    assert out["summary"]["validTestCount"] == 4 and out["summary"]["discoveryCount"] == 0
    direct = multiple_t.ratio_paired([1.0, 2.0, 4.0], [2.0, 4.0, 8.0], 1)
    assert direct["status"] == "SD_ZERO" and direct["p"] is None


# --- two-way ANOVA: the labels of the repeated-measures designs ----------------------------------

def test_two_way_matched_across_a_row_pairs_the_values_of_a_row():
    labels = dict(catalog.TWO_WAY_DESIGNS)
    assert "spread across a row" in labels["REPEATED_MEASURES_BY_COLS"]
    assert "stacked" in labels["REPEATED_MEASURES_BY_ROWS"]
    key = next(k for k, label in catalog.TWO_WAY_DESIGNS if "across a row" in label)
    assert key == "REPEATED_MEASURES_BY_COLS"
    # each row holds three subjects measured in A and in B
    table = _grouped([(1, 10, 25), (30, 15, 3)], [(3, 11, 28), (31, 17, 5)])
    out = _run("two_way", table, design=key, compare="NO_TESTS")
    p = out["repeatedMeasuresGlmAnovaModel"]["anovaTable"]["colFactor"]["fTest"]["pValue"]["value"]
    diffs = [[2, 1, 3], [1, 2, 2]]
    sse = sum(sum((v - sum(g) / 3) ** 2 for v in g) for g in diffs)
    assert p == pytest.approx(stats.f.sf((11 / 6) ** 2 * 6 / (sse / 4), 1, 4))


# --- two-way ANOVA without replicates: post tests from the model fitted ---------------------------

def test_two_way_without_replicates_post_tests_use_the_main_effects_model():
    sets = [DataSet("A", [_text([1, 2, 3, 4])], uid="u0"), DataSet("B", [_text([3, 4, 6, 5])], uid="u1")]
    table = DataTable("G", "grouped", "y_single", sets, 4, row_titles=DataSet(None, [["R1", "R2", "R3", "R4"]], role="RT"),
                      sheet_uid="s1")

    def se(interaction: bool) -> float:
        m = _run("two_way", table, interaction=interaction, compare="COMPARE_CELLS", test="HOLM_SIDAK")
        t = m["ordinaryAnovaModel"]["multipleComparisons"]["tests"]["item0"]["value"]["item1"]["value"]
        return t["meansDifferenceSE"]

    assert se(True) == pytest.approx(0.408248290463863, rel=1e-9)  # Prism's value (it fits main effects)
    assert se(False) == pytest.approx(se(True))


# --- observed vs expected: a zero expected count --------------------------------------------------

@pytest.mark.parametrize("observed, expected", [([1, 99], "0,100"), ([0, 60, 40], "0,50,50"), ([1, 59, 40], "0,50,50")])
def test_observed_vs_expected_refuses_a_zero_expected_count(observed, expected):
    """(1, 99) against (0, 100) used to drop the impossible term: chi-square 0.01, P = 0.92, valid."""
    out = _run("observed_expected", _column(observed), expected=expected, **{"as": "COUNTS"})
    assert out == {"status": {"error": "INVALID_PARAMETER_EXPECTED_ZERO", "warning": []}}


# --- a stack of P values outside [0, 1] -----------------------------------------------------------

def test_p_values_outside_zero_one_are_refused():
    out = _run("p_values", _column([-0.1, 0.6, 1.1]), method="BENJAMINI_HOCHBERG", q=5.0)
    assert out == {"status": {"error": "INVALID_DATA_NOT_P_VALUES", "warning": []}}
    ok = _run("p_values", _column([0.0, 0.6, 1.0]), method="BENJAMINI_HOCHBERG", q=5.0)
    assert ok["summary"]["pValueCount"] == 3


# --- Anderson-Darling at large A2 -----------------------------------------------------------------

@pytest.mark.parametrize("n, a2", [(2000, 359.11743729767295), (3000, 538.758915315228)])
def test_anderson_darling_of_a_two_point_distribution_rejects_normality(n, a2):
    """The approximation turns upward near A* = 153: 1000 zeros and 1000 ones got P = 1, 3000
    values an OverflowError. Prism: P = 0 from A* = 10 on."""
    t = normality.anderson_darling(np.array([0.0, 1.0] * (n // 2)), 0.05)
    assert t["A2"] == pytest.approx(a2, rel=1e-9)
    assert t["pValue"]["value"] == 0.0 and t["pValue"]["isSignificant"]


def test_anderson_darling_p_reaches_zero_at_ten_and_a_far_outlier_is_invalid():
    below = normality.anderson_darling(np.array([0.0] * 25 + [1.0] * 30), 0.05)  # A* = 9.967
    assert below["pValue"]["value"] == pytest.approx(4.490030692222263e-24, rel=1e-6)
    above = normality.anderson_darling(np.array([0.0] * 28 + [1.0] * 28), 0.05)  # A* = 10.035
    assert above["pValue"]["value"] == 0.0
    rng = np.random.default_rng(3)
    x = np.append(rng.normal(size=99).round(4), 1e6)  # the outlier's normal CDF rounds to 1
    model = normality._model(x, {"andersonDarling": True, "dAgostinoPearson": False, "shaproWilks": False,
                                 "kolmogorovSmirnov": False}, 0.05, True)
    assert model["andersonDarlingTest"] == {"status": "INVALID"} and model["allTestsPassed"] is True


# --- Kaplan-Meier median at exactly 50 % ----------------------------------------------------------

def _survival(times, codes) -> DataTable:
    return DataTable("S", "survival", "y_single", [DataSet("G", [_text(codes)], uid="u0")], len(times),
                     x=DataSet("X", [_text(times)], role="X"), sheet_uid="s2")


@pytest.mark.parametrize("n", [24, 28, 30, 40, 48, 50, 100])
def test_kaplan_meier_median_of_n_events_is_the_midpoint(n):
    """S(n/2) is a running product: 0.5000000000000001 at n = 24 gave 13, 0.4999999999999999 at
    n = 40 gave 20 (Prism: 12.5 and 20.5)."""
    out = _run("survival", _survival(range(1, n + 1), [1] * n))
    assert out["dataSummary"]["col0"]["value"]["medianSurvival"] == n / 2 + 0.5


def test_kaplan_meier_median_at_half_followed_by_censored_times_only():
    """S = 0.5 at time 2, then two censored subjects: Prism averages 2 with the last time, 4."""
    out = _run("survival", _survival([1, 2, 3, 4], [1, 1, 0, 0]))
    assert out["dataSummary"]["col0"]["value"]["medianSurvival"] == 3.0
    km = survival.kaplan_meier(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), np.array([1, 1, 1, 0, 1, 0]))
    assert survival.median_survival(km, 1.96)[0] == 4.0  # S(3) = 0.5, next event at 5 (censored 4 skipped)


# --- one-sample t test of a constant column -------------------------------------------------------

def test_one_sample_t_test_of_a_constant_column_is_sd_zero_and_the_others_still_run():
    out = _run("one_sample", _column([5.0, 5.0, 5.0], [1.2, 2.3, 3.1, 4.0]))
    a, b = out["samples"]["col0"]["value"], out["samples"]["col1"]["value"]
    assert a["tTestModel"] == {"status": "VALID", "tTest": {"status": "SD_ZERO"}}
    assert a["descriptiveStatistics"]["mean"] == 5.0
    assert b["tTestModel"]["tTest"]["t"] == pytest.approx(4.452890667209071, rel=1e-9)
    assert b["tTestModel"]["tTest"]["pValue"]["value"] == pytest.approx(0.021077655010671704, rel=1e-9)
