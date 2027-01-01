"""Fixes of the fourth scan's statistics. The numbers marked Prism were computed by Prism 11.1 from the
same synthetic tables (docs/experiments.md, E-scan4)."""

from __future__ import annotations

import math
import signal

import numpy as np
import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import catalog as C
from refract.stats import distributions as D
from refract.stats import inputs as INP
from refract.stats import report as RP
from refract.stats.numeric import entered_differences

NAN = math.nan
INF = "+inf"


def table(kind, sets, x=None, fmt=None):
    def text(v):
        return "" if v is None or math.isnan(v) else repr(float(v))

    sets = [s if isinstance(s[0], list) else [s] for s in sets]
    reps, n = max(len(s) for s in sets), max(len(c) for s in sets for c in s)
    return DataTable("T", kind, fmt or ("y_replicates" if reps > 1 else "y_single"),
                     [DataSet(chr(65 + i), [[text(v) for v in c] for c in s]) for i, s in enumerate(sets)], n, reps,
                     x=None if x is None else DataSet("X", [[text(v) for v in x]], role="X"))


def run(key, t, **options):
    c = C.by_key(key)
    sets = list(range(len(t.datasets)))
    p = C.build(c, {**C.initial(c, t), **options}, t, sets)
    return INP.run(c.analysis_class, p, t, sets)


def result(key, t, **options):
    """The result table, blanks as None, rounded to Prism's 3 decimals."""
    return [[None if v is None else round(v, 3) for v in r] for r in run(key, t, **options)["_tables"]["Result"]["rows"]]


# ------------------------------------------------------------------ one-way ANOVA
SUBJECTS = [[1, 2.2, 3.1], [2, 2.1, 4.5], [1.5, 3, 3.3], [2.2, 2.9, 5.1]]


@pytest.mark.parametrize("sphericity, df, p", [(True, 6.0, 0.0021506327020156), (False, 3.3038240635524394, 0.016219354813457855)])
@pytest.mark.parametrize("at", [[], [2], [0, 2, 2, 4]])
def test_a_blank_row_is_no_subject(sphericity, df, p, at):  # Prism
    rows = np.insert(np.array(SUBJECTS, float), at, NAN, axis=0)
    out = run("one_way", table("column", [list(c) for c in rows.T]), design="REPEATED_MEASURES_ANOVA",
              sphericity=sphericity, test="TUKEY")["repeatedMeasuresGlmAnovaModel"]
    f = out["anovaTable"]["colFactor"]["fTest"]
    assert f["dfDenominator"] == pytest.approx(df) and f["pValue"]["value"] == pytest.approx(p)
    assert out["dataSummary"] == {"levelCount": 3, "matchedCount": 4, "missingCount": 0}


def test_a_subject_with_some_values_still_counts():
    rows = np.array(SUBJECTS, float)
    rows[1, 1] = NAN
    out = run("one_way", table("column", [list(c) for c in rows.T]), design="REPEATED_MEASURES_ANOVA", test="TUKEY")
    assert out["repeatedMeasuresRemlAnovaModel"]["dataSummary"]["missingCount"] == 1


# ------------------------------------------------------------------ critical values
@pytest.mark.parametrize("df", [1.0, 1.05, 2.0])
@pytest.mark.parametrize("alpha", [0.05, 0.01, 0.001])
def test_critical_values_at_few_degrees_of_freedom(df, alpha):
    c = D.dunnett_crit(alpha, (0.7, 0.7), df)
    assert D.dunnett_sf(c, (0.7, 0.7), df) == pytest.approx(alpha, rel=1e-6)
    m = D.smm_crit(alpha, 3, df)
    assert D.smm_sf(m, 3, df) == pytest.approx(alpha, rel=1e-6)
    q = D.qtukey(1 - alpha, 4, df)  # Prism's algorithm has no P below about 0.02 at 1 df: no critical value
    assert math.isinf(q) if df < 2 and alpha < 0.02 else D.tukey_sf(q, 4, df) == pytest.approx(alpha, rel=1e-6)


def test_post_tests_with_two_subjects_at_a_strict_level():
    t = table("column", [[1, 2], [3, 5], [4, 9]])
    out = run("one_way", t, design="REPEATED_MEASURES_ANOVA", sphericity=False, test="TUKEY", alpha=0.01)
    tests = [t["value"] for x in out["repeatedMeasuresGlmAnovaModel"]["multipleComparisons"]["tests"].values()
             for t in x["value"].values()]
    assert [round(t["pValueAdjusted"]["value"], 5) for t in tests] == [0.18745, 0.35669, 0.49688]  # Prism
    assert all((t["meansDifferenceCI"]["lower"], t["meansDifferenceCI"]["upper"]) == ("-inf", INF) for t in tests)


# ------------------------------------------------------------------ other tests
@pytest.mark.parametrize("cells", [[[5, 3], [0, 0]], [[0, 0], [5, 3]], [[5, 0], [3, 0]]])
def test_fisher_with_an_empty_row_or_column(cells):
    t = table("contingency", [list(c) for c in zip(*cells, strict=True)])
    c = C.by_key("contingency")
    p = C.build(c, C.initial(c, t), t, [0, 1])
    calc = (p.get("content") or p).setdefault("calc", {})
    for k in ("relativeRisk", "differenceBetweenProportions", "oddsRatio", "proportions"):
        calc.setdefault(k, {})["calculate"] = True
    out = INP.run(c.analysis_class, p, t, [0, 1])
    assert out["status"]["error"] == "VALID"
    if not all(map(sum, cells)):
        assert out["relativeRiskModel"]["relativeRisk"]["value"] == "undefined"
        assert out["proportionsDifferenceModel"]["attributableRisk"]["value"] == "undefined"


def test_differences_equal_but_for_the_subtraction_tie():
    d = entered_differences(np.full(2, -0.4), np.array([1.9, -2.7]))
    assert abs(d[0]) == abs(d[1])


def test_two_way_repeated_measures_need_two_subjects():
    t = table("grouped", [[1, 2, 3], [2, 3, 5]])
    for design in ("REPEATED_MEASURES_BY_ROWS", "REPEATED_MEASURES_BY_COLS", "REPEATED_MEASURES_BY_BOTH_FACTORS"):
        with pytest.raises(ValueError, match="two subjects"):
            run("two_way", t, design=design)


def test_fishers_lsd_says_what_is_significant():
    out = run("one_way", table("column", [[1, 2, 3], [4, 5, 6], [1, 2, 4]]), test="FISHER_LSD")
    page = RP.text(RP.build(out, {}))
    assert "Significant?" in page and "Summary" in page


# ------------------------------------------------------------------ area under the curve
@pytest.mark.parametrize("y, peaks", [
    ([0, 5, 0, 0, 5, 0], [(0, 2, 5), (3, 5, 5)]), ([0, 5, 0, 5, 0], [(0, 2, 5), (2, 4, 5)]),
    ([0, 5, 0, 0, 0, 5, 0], [(0, 2, 5), (4, 6, 5)]), ([1, 5, 0, -3, 0, 5, 1], [(0, 2, 5.5), (4, 6, 5.5)])])
def test_a_point_on_the_baseline_ends_a_peak(y, peaks):  # Prism
    v = run("auc", table("xy", [y], list(range(len(y)))))["samples"]["col0"]["value"]
    assert [(p["firstX"], p["lastX"], p["area"]) for p in v["peaks"].values()] == peaks
    assert v["summary"]["totalPeakArea"] == sum(p[2] for p in peaks)


# ------------------------------------------------------------------ tables made of tables
def test_the_last_row_is_the_last_one_with_data():  # Prism
    t = table("xy", [[1, 2, 4, 8, NAN], [3, 5, 6, NAN, NAN]], [1, 2, 3, 4, 5])
    assert result("baseline", t, where="LAST_ROW", expr="DIFFERENCE") == [[1, -7, None], [2, -6, None], [3, -4, None]]
    both = result("baseline", t, where="MEAN_OF_FIRST_AND_LAST_ROWS", expr="DIFFERENCE", first_n=1, last_n=2)
    assert both == [[None] * 3, [2, -2.333, 0.5]]
    t = table("xy", [[NAN, 2, 4, 8], [NAN, 5, 6, 9]], [1, 2, 3, 4])
    assert result("baseline", t, where="FIRST_ROW", expr="DIFFERENCE") == [[None] * 3, [None] * 3, [3, 2, 1], [4, 6, 4]]


SD_N = [[[10, 20, 40], [1, 2, 3], [3, 3, 3]], [[2, 4, 8], [0.5, 0.5, 0.5], [3, 3, 3]]]


@pytest.mark.parametrize("fmt, expr, rows", [
    ("y_sd_n", "DIFFERENCE", [[8, 0.645], [16, 1.19], [32, 1.756]]), ("y_sd_n", "RATIO", [[5, 0.777], [5, 0.462], [5, 0.282]]),
    ("y_sd_n", "PRODUCT", [[20, 3.109], [80, 7.394], [320, 18.037]]), ("y_se_n", "DIFFERENCE", [[8, 1.118], [16, 2.062], [32, 3.041]])])
def test_removing_a_baseline_keeps_entered_errors(fmt, expr, rows):  # Prism
    assert result("baseline", table("grouped", SD_N, fmt=fmt), expr=expr) == rows


def test_an_sd_without_n_gives_no_standard_error():  # Prism
    assert result("baseline", table("grouped", [s[:2] for s in SD_N], fmt="y_sd")) == [[8], [16], [32]]


@pytest.mark.parametrize("fmt", ["y_sd_n", "y_se_n"])
def test_normalizing_keeps_entered_errors(fmt):  # Prism
    assert result("normalize", table("grouped", SD_N, fmt=fmt)) == [
        [0, 3.333, 3, 0, 8.333, 3], [33.333, 6.667, 3, 33.333, 8.333, 3], [100, 10, 3, 100, 8.333, 3]]


def test_normalizing_a_cv_goes_by_the_sd_it_stands_for():
    cv = [[s[0], [100 * e / m for m, e in zip(s[0], s[1], strict=True)], s[2]] for s in SD_N]
    assert result("normalize", table("grouped", cv, fmt="y_cv_n")) == result("normalize", table("grouped", SD_N, fmt="y_sd_n"))


@pytest.mark.parametrize("of, rows", [
    ("COLUMN", [[None, 0.222], [None, 0.333], [None, 0.444]]), ("ROW", [[None, None], [0.625, 0.375], [0.429, 0.571]]),
    ("GRAND", [[None, None]] * 3)])
def test_a_negative_value_is_no_part_of_a_total(of, rows):  # Prism
    t = table("grouped", [[-1, 5, 3], [2, 3, 4]])
    assert result("fraction", t, of=of) == rows
    assert [[r[0], r[3]] for r in result("fraction", t, of=of, ci=True)] == rows


# ------------------------------------------------------------------ fits
def interval(t, name, **options):
    ci = run("nonlinear", t, **options)["models"]["col0"]["value"]["parameters"][name]["ci"]
    return ci["lower"], ci["upper"]


def test_a_profile_interval_may_be_many_standard_errors_wide():  # Prism
    t = table("xy", [[1, 2.1, 2.9]], [1, 2, 3])
    assert interval(t, "Slope", equation="line") == pytest.approx((-0.1504, 2.050), abs=6e-4)
    assert interval(t, "YIntercept", equation="line") == pytest.approx((-2.277, 2.477), abs=6e-4)
    rng = np.random.default_rng(3)
    x = [-5, -2.5, 0, 2.5, 5.0]
    t = table("xy", [[3 + 2 * v + 1.5 * v * v + rng.normal() * 2 for v in x]], x)
    assert interval(t, "B0", equation="quadratic", level=99.9) == pytest.approx((-87.74, 89.73), abs=6e-3)


@pytest.mark.parametrize("ci, low", [("PROFILE_LIKELIHOOD", 1.1022485357803466), ("WALD", 1.2201336164393333)])
def test_a_doubling_time_whose_rate_may_be_0_has_no_upper_limit(ci, low):  # Prism
    lo, hi = interval(table("xy", [[10, 12.5, 14]], [1, 2, 3]), "DoublingTime", equation="growth", ci=ci)
    assert lo == pytest.approx(low, rel=1e-5) and hi == INF


def test_exponential_decay_reports_half_life_and_span():
    x = [0, 1, 2, 3, 4, 6, 8, 10]
    t = table("xy", [[100 * math.exp(-0.4 * v) + 10 + (-1) ** v * 0.5 for v in x]], x)
    p = run("nonlinear", t, equation="decay")["models"]["col0"]["value"]["parameters"]
    assert p["HalfLife"]["estimate"] == pytest.approx(math.log(2) / p["K"]["estimate"])
    assert p["Span"]["estimate"] == pytest.approx(p["Y0"]["estimate"] - p["Plateau"]["estimate"])


def test_a_range_limit_that_is_undefined_is_none():
    c = C.by_key("nonlinear")
    t = table("xy", [[1, 2.1, 2.9, 4.2]], [1, 2, 3, 4])
    p = C.build(c, {**C.initial(c, t), "equation": "line"}, t, [0])
    plain = INP.run(c.analysis_class, p, t, [0])["models"]["col0"]["value"]["parameters"]["Slope"]["estimate"]
    (p.get("content") or p)["data"]["range"] = {"minX": {"enabled": True, "value": "undefined"}, "maxX": {"enabled": False}}
    assert INP.run(c.analysis_class, p, t, [0])["models"]["col0"]["value"]["parameters"]["Slope"]["estimate"] == plain


@pytest.mark.skipif(not hasattr(signal, "SIGALRM"), reason="needs an alarm")
def test_logistic_regression_ends_whatever_the_unit_of_x():
    rng = np.random.default_rng(11)
    x = rng.normal(size=17)
    y = (rng.random(17) < 1 / (1 + np.exp(-1.2 * x))).astype(float)

    def late(*_):
        raise TimeoutError

    old = signal.signal(signal.SIGALRM, late)
    try:
        ends = []
        for unit in (1.0, 2.0 ** -17, 1e-5, 1e6):
            signal.alarm(20)
            leaves = INP.leaves(run("logistic", table("xy", [list(y)], list(x * unit))))
            ends.append([v / unit if isinstance(v, float) else v for k, v in leaves.items() if "50" in k and "ci/" in k and "level" not in k])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
    assert ends[0]
    for other in ends[1:]:
        assert other == pytest.approx(ends[0], rel=1e-5) if all(isinstance(v, float) for v in ends[0]) else other == ends[0]


def test_bland_altman_names_its_limits():
    out = run("bland_altman", table("column", [[1, 2, 2.5, 4, 5], [1.1, 2, 2.7, 4.4, 5]]))
    assert "95% limits of agreement" in RP.text(RP.build(out, {}))


def test_keeping_x_without_an_end_keeps_rows_added_later():
    c = C.by_key("prune")
    t = table("xy", [[1, 2, 3]], [1, 2, 3])
    p = C.build(c, {**C.initial(c, t), "mode": "RANGE", "from": 2.0}, t, [0])
    assert C.options_of(c, p.get("content") or p, t)["to"] is None
    longer = table("xy", [[1, 2, 3, 4]], [1, 2, 3, 40])
    assert [r[0] for r in INP.run(c.analysis_class, p, longer, [0])["_tables"]["Result"]["rows"]] == [2, 3, 40]


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("compare", ["COMPARE_CELLS", "COMPARE_CELLS_THAT_DIFFER_BY_SINGLE_FACTOR"])
@pytest.mark.parametrize("design", ["REPEATED_MEASURES_BY_ROWS_AND_COLS_AC_BD", "REPEATED_MEASURES_BY_ROWS_AND_COLS_AB_CD"])
def test_three_way_matched_by_one_factor_of_two_levels_has_a_pooled_error(design, compare, missing):
    # Prism turns "assume sphericity" on by itself there, and computes so
    rng = np.random.default_rng(5)
    sets = [[[10 + 2 * j + 3 * r * (j % 2) + s + float(rng.normal()) for r in range(2)] for s in range(4)] for j in range(4)]
    if missing:
        sets[0][1][0] = None
    t = table("grouped", sets)
    a, b = (INP.leaves(run("three_way", t, design=design, compare=compare, test="BONFERRONI_DUNN", sphericity=on))
            for on in (False, True))
    assert a == b
    dfs = {v for k, v in a.items() if "multipleComparisons" in k and k.split("/")[-1] == "df"}
    assert dfs and all(float(v).is_integer() and v >= 11 for v in dfs)
