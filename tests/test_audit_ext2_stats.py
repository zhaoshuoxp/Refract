"""Regression tests for the second external review of the statistics (one block per finding).
Every input is synthetic; where Prism decides, the expected answer is the one Prism 11.1 stored
for the same data (docs/experiments.md, E-audit4)."""

import math

import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, contingency, descriptive
from refract.stats import inputs as INP
from refract.stats import multiple_comparisons as MC


def _cells(values) -> list[str]:
    return ["" if v is None else repr(float(v)) for v in values]


def _table(*columns, x=None, kind="column", data_format="y_single"):
    """Columns of values (one subcolumn each), or lists of subcolumns for other formats."""
    sets = []
    for i, c in enumerate(columns):
        subs = c if data_format != "y_single" else [c]
        sets.append(DataSet(chr(65 + i), [_cells(s) for s in subs], uid=f"u{i}"))
    n = max(len(s) for c in columns for s in (c if data_format != "y_single" else [c]))
    xs = DataSet("X", [_cells(x)], role="X") if x is not None else None
    return DataTable("T", kind if x is None or kind != "column" else "xy", data_format, sets, n, x=xs,
                     replicates=len(columns[0]) if data_format == "y_replicates" else 1, sheet_uid="s0")


def _run(t, key, sets=None, **opts):
    choice = catalog.by_key(key)
    return INP.run(choice.analysis_class, catalog.build(choice, opts, t, sets), t, sets)


# --- F01: identical decimals have no spread ---------------------------------------------------------

def test_identical_decimals_are_sd_zero_in_one_sample_t():
    assert sum([0.1] * 3) / 3 != 0.1  # the floating-point mean is not the value itself
    out = _run(_table([0.1] * 3, [1.2, 2.3, 3.1, 4.0]), "one_sample")
    first, second = (out["samples"][k]["value"] for k in ("col0", "col1"))
    assert first["tTestModel"]["tTest"] == {"status": "SD_ZERO"}
    assert first["descriptiveStatistics"]["sd"] == 0.0  # Prism stores 0
    assert second["tTestModel"]["tTest"]["pValue"]["value"] == pytest.approx(0.021077655010671704, rel=1e-9)


@pytest.mark.parametrize("design,key", [("UNPAIRED_T_TEST", "unpairedTTest"), ("WELCH_T_TEST", "welchTTest")])
def test_identical_decimals_are_sd_zero_in_two_sample_t(design, key):
    out = _run(_table([0.1] * 3, [0.2] * 3), "t_test", design=design)
    assert out[key + "Model"][key] == {"status": "SD_ZERO"}


def test_identical_decimals_leave_the_variance_test_undefined():
    out = _run(_table([0.1] * 3, [1.0, 2.0, 4.0]), "t_test")
    assert out["unpairedTTestModel"]["varianceTest"]["status"] == "INVALID"


def test_identical_decimals_are_not_a_discovery_in_multiple_t():
    rows = ["R0", "R1"]
    a = [[0.1, 1.0], [0.1, 2.0], [0.1, 3.0]]
    b = [[0.2, 2.0], [0.2, 4.0], [0.2, 5.0]]
    t = DataTable("G", "grouped", "y_replicates", [DataSet("A", [_cells(s) for s in a], uid="a"),
                                                    DataSet("B", [_cells(s) for s in b], uid="b")], 2, replicates=3,
                  row_titles=DataSet(None, [rows], role="RT"), sheet_uid="g")
    out = _run(t, "multiple_t", correction="FDR")
    assert (out["summary"]["validTestCount"], out["summary"]["discoveryCount"]) == (1, 0)
    first = next(iter(out["rows"].values()))["value"]["unpairedEqualSDTTestModel"]
    assert first["unpairedTTest"]["status"] == "SD_ZERO"
    q = [r["value"].get("qValue", {}).get("value") for r in out["rows"].values()]
    assert q[1] == pytest.approx(0.1908936950396978, rel=1e-9)  # Prism: a family of one test


def test_describe_gives_identical_values_an_sd_of_zero():
    assert descriptive.describe([0.1, 0.1, 0.1])["sd"] == 0.0


# --- F02: repeated-measures post tests with an untestable or constant pair ---------------------------

ONE_COMMON = [[1, None, None, 2, 3, 4], [10, 11, 12, None, None, None], [20, 22, 21, 19, 17, 16]]


def _rm(columns, test="HOLM_SIDAK", mc="STATISTICAL", compare="ALL_VS_ALL"):
    t = _table(*columns)
    choice = catalog.by_key("one_way")
    content = catalog.build(choice, {"design": "REPEATED_MEASURES_ANOVA", "test": test, "compare": compare}, t)
    content["postTests"]["pairwiseTests"]["multipleComparisons"]["type"] = mc
    out = INP.run(choice.analysis_class, content, t)
    model = next(v for k, v in out.items() if k.endswith("Model"))
    tests = {(int(i[3:]), int(j[3:])): v["value"] for i, row in model["multipleComparisons"]["tests"].items()
             for j, v in row["value"].items()}
    return out, model, tests


def test_a_pair_with_one_common_subject_is_not_tested_and_nothing_is_corrected():
    out, model, tests = _rm(ONE_COMMON)
    assert tests[(0, 1)] == {"status": "TOO_FEW_POINTS", "meansDifference": -9.0,
                             "sample1": tests[(0, 1)]["sample1"], "sample2": tests[(0, 1)]["sample2"]}
    mc = model["multipleComparisons"]
    assert mc["status"] == "CORRECTION_NOT_APPLICABLE"
    assert all(tests[p]["pValueAdjusted"]["value"] == "undefined" and not tests[p]["pValueAdjusted"]["isSignificant"]
               for p in ((0, 2), (1, 2)))
    assert tests[(1, 2)]["statistic"] == pytest.approx(17.320508075688775)
    assert mc["significantCount"] == 2  # Prism counts the unadjusted P values below alpha
    assert model["compactLetterDisplay"] == {"status": "INVALID"}
    assert out["status"]["warning"] == ["POSTTEST_NOT_APPLICABLE"]
    fixed = model["fixedEffects"]["colFactor"]  # no epsilon from one common subject: Prism's stored form
    assert fixed["ggEpsilon"] == "undefined"
    assert (fixed["fTest"]["dfNumerator"], fixed["fTest"]["pValue"]["value"]) == ("+inf", "undefined")
    assert fixed["fTest"]["f"] == pytest.approx(99.28950359985076, rel=1e-9)


def test_tukey_and_sidak_still_correct_beside_an_untestable_pair():
    out, model, tests = _rm(ONE_COMMON, "BONFERRONI_SIDAK")
    assert model["multipleComparisons"]["status"] == "INVALID_INDIVIDUAL_TTEST"
    assert out["status"]["warning"] == ["POSTTEST_INVALID_INDIVIDUAL_TTEST"]
    p = 2 * stats.t.sf(9.970646573991493, 3)
    assert tests[(0, 2)]["pValueAdjusted"]["value"] == pytest.approx(1 - (1 - p) ** 3, rel=1e-6)  # m = 3 pairs
    _, model, tests = _rm(ONE_COMMON, "TUKEY")
    assert tests[(0, 2)]["pValueAdjusted"]["value"] == pytest.approx(0.00441356859104558, rel=1e-6)


def test_dunnett_beside_an_untestable_pair_reports_the_uncorrected_interval():
    _, _, tests = _rm(ONE_COMMON, "DUNNET", compare="CONTROL_VS_ALL")
    ci = tests[(0, 2)]["meansDifferenceCI"]
    assert (ci["lower"], ci["upper"]) == pytest.approx((-20.44731383424719, -10.552686165752808))
    assert tests[(0, 2)]["pValueAdjusted"]["value"] == "undefined"


def test_fisher_lsd_beside_an_untestable_pair_stays_valid():
    out, model, tests = _rm(ONE_COMMON, mc="NO_CORRECTION")
    assert model["multipleComparisons"]["status"] == "VALID" and out["status"]["warning"] == []
    assert tests[(0, 1)]["status"] == "TOO_FEW_POINTS"
    assert model["compactLetterDisplay"] == {"status": "INVALID"}


def test_constant_paired_differences_do_not_abort_the_post_tests():
    columns = [[1, 2, 3, 4], [2, 3, 4, 5], [3, 6, 5, 1]]
    _, model, tests = _rm(columns)
    flat = tests[(0, 1)]
    assert (flat["status"], flat["meansDifferenceSE"], flat["statistic"]) == ("SD_ZERO", 0.0, "undefined")
    assert flat["pValueAdjusted"]["value"] == 0.0 and flat["pValueAdjusted"]["isSignificant"]
    assert tests[(0, 2)]["pValueAdjusted"]["value"] == pytest.approx(0.7126164387992648, rel=1e-9)
    assert model["multipleComparisons"]["significantCount"] == 1
    _, model, tests = _rm(columns, "TUKEY")
    assert tests[(0, 1)]["statistic"] == "+inf"
    assert tests[(0, 1)]["pValueAdjusted"]["state"] == "P_VALUE_LESS"
    assert tests[(0, 1)]["meansDifferenceCI"]["lower"] == tests[(0, 1)]["meansDifferenceCI"]["upper"] == -1.0


def test_fisher_lsd_letters_follow_the_uncorrected_p():
    _, model, _ = _rm([[1, 2, 3, 4], [2, 3, 4, 5], [3, 6, 5, 1]], mc="NO_CORRECTION")
    assert model["compactLetterDisplay"]["letterCount"] == 2


def test_one_way_mixed_model_has_no_random_effect_warning():
    out, model, _ = _rm([[None, 14.4, 10.1, 8.8, 10.3, 9.0], [11.2, 11.3, 16.1, 12.0, 12.4, 13.3],
                         [18.0, 13.6, 12.8, 18.9, 11.1, 13.3]])
    assert model["randomEffects"]["matchedFactor"]["variance"] == 0.0
    assert out["status"]["warning"] == []


def test_post_tests_at_another_level_are_flagged():
    t = _table([1, 2, 3], [4, 5, 7], [6, 8, 9])
    out = _run(t, "one_way", alpha=0.01)
    assert out["status"]["warning"] == ["POST_TESTS_SIG_LEVEL_OTHER_THAN_0_05"]


def test_adjust_family_sidak_counts_the_whole_family():
    raw = [(0, 2, -1.0, 0.5, 2.0, 5.0, 0.1)]
    tests, _, _ = MC.adjust_family(raw, "BONFERRONI_SIDAK", "STATISTICAL", 0.05, 3, [0, 0, 0], [(0, 2)], m_family=3)
    assert tests[(0, 2)]["pValueAdjusted"]["value"] == pytest.approx(1 - 0.9 ** 3)


# --- F03 / F16: summary tables ---------------------------------------------------------------------

def test_area_under_a_mean_sd_n_curve_uses_the_means():
    t = _table([[1, 3, 1], [1, 1, 1], [10, 10, 10]], x=[0, 1, 2], kind="xy", data_format="y_sd_n")
    out = _run(t, "auc")
    s = out["samples"]["col0"]["value"]["summary"]
    assert s["totalArea"] == pytest.approx(4.0)
    assert s["totalAreaStdError"] == pytest.approx(1.0)
    assert s["totalAreaConfidenceInterval"]["lower"] == pytest.approx(2.04003601545995)
    assert out["status"]["warning"] == ["AVERAGE_Y_VALUES_OF_SHARED_X"]


@pytest.mark.parametrize("fmt,se", [("y_sd_n", 2.4748737341529163), ("y_se_n", 6.000000000000001)])
def test_se_of_an_area_from_entered_sd_or_sem(fmt, se):
    t = _table([[1, 3, 2, 0.5], [1, 2, 0.5, 1.5], [10, 5, 20, 4]], x=[0, 1, 3, 4], kind="xy", data_format=fmt)
    s = _run(t, "auc")["samples"]["col0"]["value"]
    assert s["summary"]["totalArea"] == pytest.approx(8.25)
    assert s["summary"]["totalAreaStdError"] == pytest.approx(se)
    assert s["peaks"]["Peak 1"]["areaStdError"] == pytest.approx(se)
    assert s["summary"]["totalAreaConfidenceInterval"]["lower"] >= 0.0


def test_se_of_an_area_from_replicates():
    t = _table([[1, 3, 1], [2, 5, 1], [3, 4, 2]], x=[0, 1, 2], kind="xy", data_format="y_replicates")
    s = _run(t, "auc")["samples"]["col0"]["value"]["summary"]
    assert s["totalArea"] == pytest.approx(5.666666666666666)
    assert s["totalAreaStdError"] == pytest.approx(0.9128709291752769)


def test_smoothing_a_mean_sd_n_table_reads_the_means():
    t = _table([[1, 3, 1], [1, 1, 1], [10, 10, 10]], x=[0, 1, 2], kind="xy", data_format="y_sd_n")
    assert INP.gather("SMOOTH_CURVE", t).columns == [[1.0, 3.0, 1.0]]


def test_mean_sd_n_row_below_a_blank_row():
    t = _table([[None, 10], [None, 2], [None, 5]], [[None, 13], [None, 3], [None, 6]], data_format="y_sd_n")
    test = _run(t, "t_test")["unpairedTTestModel"]
    assert test["unpairedTTest"]["t"] == pytest.approx(1.9030135329803644)
    assert test["unpairedTTest"]["df"] == 9.0


# --- F10 / F11: observed vs expected ---------------------------------------------------------------

@pytest.mark.parametrize("text", ["10,abc", "10", "10,20,70", "10,,90", "nan,100"])
def test_bad_expected_values_are_refused(text):
    with pytest.raises(ValueError):
        _run(_table([10, 90]), "observed_expected", expected=text)


def test_only_a_blank_field_means_equal_shares():
    with pytest.raises(ValueError):
        _run(_table([10, 90]), "observed_expected", expected="abc")
    out = _run(_table([10, 90]), "observed_expected", expected=" ")
    assert out["chiSquareTest"]["chiSquared"] == pytest.approx(64.0)
    out = _run(_table([10, 90]), "observed_expected", expected="20; 80;")
    assert out["chiSquareTest"]["chiSquared"] == pytest.approx(6.25)


@pytest.mark.parametrize("obs,status", [([-1, 10], "INVALID_INPUT_DATA_DS_INVALID_VALUES"),
                                        ([1.5, 10], "INVALID_INPUT_DATA_DS_INVALID_VALUES"),
                                        ([0, 0], "INVALID_INPUT_DATA_DS_VALUES_SUM_TO_ZERO")])
def test_observed_values_must_be_counts(obs, status):
    out = _run(_table(obs), "observed_expected", expected="50,50")
    assert out["status"]["error"] == status and "chiSquareTest" not in out


# --- F19 and the survival warnings -----------------------------------------------------------------

def _survival(groups, x):
    t = _table(*groups, x=x, kind="survival")
    t.kind = "survival"
    return _run(t, "survival")


def test_time_zero_is_impossible_data_and_the_ratios_survive():
    out = _survival([[1, 1, 1, None, None, None], [None, None, None, 1, 1, 1]], [0, 0, 2, 1, 2, 3])
    assert out["status"]["warning"] == ["X_NOT_TIME"]
    first = out["dataSummary"]["col0"]["value"]
    assert (first["impossibleDataRowCount"], first["eventCount"], first["medianSurvival"]) == (2.0, 1.0, 2.0)
    r = out["ratios"]["ratio"]["value"]
    assert r["medianSurvivalRatio"] == 1.0
    assert r["logrankHazardRatio"] == pytest.approx(1.121212121212121)
    assert out["curveComparison"]["logrankMantelCoxTest"]["chiSquared"] == pytest.approx(0.0169491525423729)

    # a negative time only in a blank row: no warning (verified)
    out = _survival([[None, 1, 1, 1, None, None], [None, None, 1, 0, 1, 1]], [-1, 1, 2, 3, 2, 4])
    assert out["status"]["warning"] == []


@pytest.mark.parametrize("groups", [[[1, 1, 0, 1]], [[1, 1, 0, 1], [None] * 4]])
def test_one_curve_is_not_enough_for_a_log_rank_test(groups):
    out = _survival(groups, [1, 2, 3, 4])
    assert out["status"]["warning"] == ["NOT_ENOUGH_DATA_FOR_LOGRANK_TEST"]
    assert "curveComparison" not in out
    # two curves, one of them censored only: still compared, no warning (verified)
    out = _survival([[1, 1, 0, 1, None, None], [None] * 4 + [0, 0]], [1, 2, 3, 4, 5, 6])
    assert out["status"]["warning"] == []


# --- contingency warnings --------------------------------------------------------------------------

def _ct(rows, method="CHI_SQUARE_TEST", one_tailed=False):
    params = {"calc": {"method": method},
              "options": {"pValueTailType": "P_VALUE_ONE_TAILED" if one_tailed else "P_VALUE_TWO_TAILED"}}
    return contingency.contingency(params, rows)["status"]


def test_chi_square_of_a_two_by_two_table_suggests_fisher():
    assert _ct([[20, 25], [30, 25]])["warning"] == ["FISHER_TEST_IS_BETTER_THAN_CHI2_TEST"]
    assert _ct([[20, 25], [30, 25]], one_tailed=True)["warning"] == ["FISHER_TEST_IS_BETTER_THAN_CHI2_TEST",
                                                                      "ONE_SIDED_P_VALUE"]
    assert _ct([[0, 3], [0, 4]]) == {"error": "INVALID_INPUT_DATA_ZERO_COLUMN_IN_CHISQUARE_TEST",
                                     "warning": ["FISHER_TEST_IS_BETTER_THAN_CHI2_TEST"]}
    assert _ct([[20, 25], [30, 25]], "FISHER_EXACT_TEST")["warning"] == []
    assert _ct([[20, 25], [30, 25]], "FISHER_EXACT_TEST", True)["warning"] == ["ONE_SIDED_P_VALUE"]


def test_small_expected_counts_in_a_larger_table_are_flagged():
    assert _ct([[2, 4], [3, 1], [4, 3]])["warning"] == ["CHI2_TEST_EXPECTED_FREQUENCIES_TOO_SMALL"]
    assert _ct([[20, 40], [30, 10], [40, 30]])["warning"] == []
    assert not math.isnan(contingency.contingency({"calc": {"method": "CHI_SQUARE_TEST"}},
                                                  [[2, 4], [3, 1], [4, 3]])["chiSquareTest"]["chiSquared"])
