"""ANOVA and contingency options as the dialogs offer them (E-anova-posttests): what each one computes, checked against
closed forms, scipy or the analysis it reduces to; the pages, residual sheets, letters and brackets that show it."""

import itertools
import math

import numpy as np
import pytest
from scipy import stats
from test_options import CELLS, column, run, values

from refract.model.document import DataSet, DataTable
from refract.render import letters, native
from refract.stats import catalog as C
from refract.stats import diagnostics, report


def grouped(cells):
    """cells[data set][replicate][row]; None: missing."""
    return DataTable("T", "grouped", "y_replicates", [
        DataSet(f"S{j}", [["" if v is None else str(v) for v in s] for s in reps]) for j, reps in enumerate(cells)],
        len(cells[0][0]), len(cells[0]))


def noise(sets, rows, reps, seed=7, subject=0.0):
    rng = np.random.default_rng(seed)
    who = rng.normal(size=reps) * subject
    return [[[round(float(rng.normal() + 0.5 * r + j + who[s]), 4) for r in range(rows)] for s in range(reps)]
            for j in range(sets)]


def nested(seed=2):
    rng = np.random.default_rng(seed)
    return DataTable("T", "nested", "y_replicates", [
        DataSet(f"G{j}", [[str(round(float(rng.normal() + 1.4 * j + u), 3)) for _ in range(4)]
                          for u in rng.normal(size=3)]) for j in range(3)], 4, 3)


GROUPS = ([1, 2, 3, 5], [2, 4, 5, 4, 6], [5, 6, 8, 7])


def model(out):
    return next(v for k, v in out.items() if k.endswith("Model"))


def pairs(out):
    return [t["value"] for g in model(out)["multipleComparisons"]["tests"].values() for t in g["value"].values()]


# ------------------------------------------------------------------ one-way
def test_trend_of_unequal_groups_is_the_weighted_regression():
    """The slope of the column number, with the residual of the groups (scipy's regression has its own)."""
    out, _ = run("one_way", column(*GROUPS), compare="LINEAR_TREND_TEST")
    x = np.repeat([1, 2, 3], [len(g) for g in GROUPS])
    y = np.concatenate(GROUPS)
    fit = stats.linregress(x, y)
    rss = sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in GROUPS)
    df = len(y) - 3
    se = math.sqrt(rss / df / ((x - x.mean()) ** 2).sum())
    t = model(out)["linearTrend"]
    assert t["slope"] == pytest.approx(fit.slope, rel=1e-12) and t["slopeSE"] == pytest.approx(se, rel=1e-12)
    assert t["pValue"]["value"] == pytest.approx(2 * stats.t.sf(abs(fit.slope / se), df), rel=1e-9)
    assert t["linear"]["ss"] + t["nonlinear"]["ss"] == pytest.approx(
        model(out)["anovaTable"]["colFactor"]["ss"], rel=1e-12)


@pytest.mark.parametrize("design", ["KRUSKAL_WALLIS_TEST", "FRIEDMAN_TEST", "BROWN_FORSYTHE_ANOVA"])
def test_no_trend_where_there_is_no_common_variance(design):
    t = column(*[g[:4] for g in GROUPS])
    with pytest.raises(ValueError, match="linear trend"):
        run("one_way", t, design=design, compare="LINEAR_TREND_TEST")


@pytest.mark.parametrize(("name", "scipys"), [("BENJAMINI_HOCHBERG", "bh"), ("BENJAMINI_YEKUTIELI", "by")])
@pytest.mark.parametrize("key", ["one_way", "nested_one_way"])
def test_q_values_are_scipys(key, name, scipys):
    t = column(*GROUPS) if key == "one_way" else nested()
    tests = pairs(run(key, t, compare="ALL_VS_ALL", test="FDR", fdr_test=name, fdr_q=0.05)[0])
    p = [x["pValueIndividual"]["value"] for x in tests]
    q = stats.false_discovery_control(p, method=scipys)
    assert [x["qValue"]["value"] for x in tests] == pytest.approx(list(q), rel=1e-9)
    assert [x["qValue"]["isDiscovery"] for x in tests] == [bool(v <= 0.05) for v in q]


def test_the_preferred_model_has_the_smaller_aicc():
    out, p = run("one_way", column(*GROUPS), aic=True)
    y = np.concatenate(GROUPS)
    n = len(y)
    ss = [((y - y.mean()) ** 2).sum(), sum(((np.array(g) - np.mean(g)) ** 2).sum() for g in GROUPS)]
    a = [n * math.log(s / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1) for s, k in zip(ss, (2, 4), strict=True)]
    m = model(out)["modelsComparisonAIC"]
    text = report.text(report.build(out, p))
    assert m["simpleModel"]["aic"] == pytest.approx(a[0]) and m["complexModel"]["aic"] == pytest.approx(a[1])
    assert m["complexModel"]["probability"] == pytest.approx(1 / (1 + math.exp((a[1] - a[0]) / 2)))
    assert "Difference in AICc" in text and "isRun" not in text and "Is run" not in text


# ------------------------------------------------------------------ residuals
def test_residual_sheets_of_a_one_way_anova():
    out, _ = run("one_way", column(*GROUPS), normalityTests=True, residualsPlot=True, homoscedasticityPlot=True, qqPlot=True)
    r = np.concatenate([np.array(g) - np.mean(g) for g in GROUPS])
    sheets = out["_tables"]
    assert list(sheets) == ["Residual plot", "Homoscedasticity plot", "QQ plot"]
    rows = sheets["QQ plot"]["rows"]
    want = np.std(r, ddof=1) * stats.norm.ppf((stats.rankdata(r) - 0.5) / len(r))
    assert [x[1] for x in rows] == pytest.approx(list(want), rel=1e-9)  # equal residuals: one place
    assert model(out)["normalityTests"]["shapiroWilkTest"]["W"] == pytest.approx(stats.shapiro(r).statistic, rel=1e-6)


@pytest.mark.parametrize(("key", "table"), [("two_way", grouped(noise(3, 3, 3))), ("three_way", grouped(noise(4, 3, 3))),
                                            ("nested_one_way", nested())])
def test_every_design_draws_its_residuals(key, table):
    out, _ = run(key, table, residualsPlot=True, qqPlot=True)
    n = sum(len(s.subcolumns) for s in table.datasets) * table.n_rows
    for name in ("Residual plot", "QQ plot"):
        assert len(out["_tables"][name]["rows"]) == n
    assert sum(r[1] for r in out["_tables"]["Residual plot"]["rows"]) == pytest.approx(0, abs=1e-9)


def test_constant_data_has_no_residual_tests():
    t = grouped([[[2, 2], [2, 2]], [[2, 2], [2, 2]]])
    out, p = run("two_way", t, normalityTests=True, heteroscedasticityTests=True)
    assert "nan" not in str(out).lower()
    assert report.text(report.build(out, p))


# ------------------------------------------------------------------ contingency
def counts(*rows):
    return DataTable("T", "contingency", "y_single", [DataSet("AB"[c], [[str(r[c]) for r in rows]]) for c in range(2)], len(rows))


def test_yates_is_scipys_corrected_test():
    out, _ = run("contingency", counts((8, 3), (2, 9)), method="YATES_CONTINUITY_CORRECTED_CHI_SQUARE_TEST")
    want = stats.chi2_contingency([[8, 3], [2, 9]], correction=True)
    got = out["chiSquareTestYatesCorrection"]
    assert got["chiSquared"] == pytest.approx(want.statistic) and got["pValue"]["value"] == pytest.approx(want.pvalue)


def test_trend_is_cochran_armitage():
    rows = [(8, 3), (6, 7), (3, 11), (1, 9)]
    out, p = run("contingency", counts(*rows), method="CHI_SQUARE_TEST_FOR_TREND")
    x = np.arange(len(rows))
    a, n = np.array([r[0] for r in rows]), np.array([sum(r) for r in rows])
    q = a.sum() / n.sum()
    t = (x * (a - n * q)).sum()
    v = q * (1 - q) * ((n * x**2).sum() - (n * x).sum() ** 2 / n.sum())
    got = out["chiSquareTestForTrend"]
    assert got["chiSquared"] == pytest.approx(t * t / v) and got["df"] == 1
    assert "Chi-square test for trend" in report.text(report.build(out, p))


def test_one_tailed_yates_is_half_for_two_rows_only():
    two = lambda t, tails: run("contingency", t, method="YATES_CONTINUITY_CORRECTED_CHI_SQUARE_TEST", tails=tails)
    (a, p), (b, _) = (two(counts((8, 3), (2, 9)), t) for t in ("P_VALUE_ONE_TAILED", "P_VALUE_TWO_TAILED"))
    of = lambda o: o["chiSquareTestYatesCorrection"]["pValue"]["value"]
    assert of(a) == pytest.approx(of(b) / 2)
    assert "One-tailed" in report.text(report.build(a, p))


# ------------------------------------------------------------------ two- and three-way comparisons
def test_typed_pairs_of_cells():
    out, _ = run("two_way", grouped(noise(3, 3, 3)), compare="COMPARE_CELLS", against="SELECTED_VS_SELECTED",
                 pair_text="A1 vs B1, C3 vs A2", test="BONFERRONI_DUNN")
    tests = pairs(out)
    assert len(tests) == 2
    assert [(t["sample1"]["id"]["col"]["idx"], t["sample1"]["id"]["row"]["idx"]) for t in tests] == [(0, 0), (2, 2)]
    for t in tests:
        want = min(1.0, 2 * 2 * stats.t.sf(abs(t["statistic"]), t["df"]))
        assert t["pValueAdjusted"]["value"] == pytest.approx(want, rel=1e-9)


@pytest.mark.parametrize("text", ["A1 vs", "A9 vs B1", "Z1 vs A1", "A1 vs A1"])
def test_a_pair_that_is_not_in_the_table_is_refused(text):
    with pytest.raises(ValueError):
        run("two_way", grouped(noise(3, 3, 3)), compare="COMPARE_CELLS", against="SELECTED_VS_SELECTED", pair_text=text)


CORRECTIONS = [{"test": "TUKEY"}, {"test": "BONFERRONI_DUNN"}, {"test": "FDR", "fdr_test": "BENJAMINI_YEKUTIELI"},
               {"test": "FISHER_LSD"}, {"against": "SELECTED_VS_SELECTED", "pair_text": "A1 vs D3, B2 vs C2", "test": "HOLM_SIDAK"}]


@pytest.mark.parametrize("o", CORRECTIONS, ids=str)
def test_three_way_cells_are_compared_as_two_way_cells(o):
    """All interactions fitted, the cells and their residual are those of a two-way ANOVA of the same table."""
    t = grouped(noise(4, 3, 3))
    a, b = (pairs(run(k, t, compare="COMPARE_CELLS", **o)[0]) for k in ("three_way", "two_way"))
    assert len(a) == len(b) == (2 if "pair_text" in o else 66)
    for x, y in zip(a, b, strict=True):
        for k in ("meansDifference", "meansDifferenceSE", "df"):
            assert x[k] == pytest.approx(y[k], rel=1e-9)
        for k in {"pValueAdjusted", "qValue", "pValueIndividual"} & set(x) & set(y):
            assert x[k]["value"] == pytest.approx(y[k]["value"], rel=1e-9, abs=1e-14)


def test_two_rows_are_not_compared():
    out, p = run("three_way", grouped(noise(4, 2, 3)), compare="COMPARE_ROWS")
    assert not (model(out).get("multipleComparisons") or {}).get("tests")
    assert report.text(report.build(out, p))


# ------------------------------------------------------------------ three-way, matched
def test_all_factors_matched_is_the_test_of_each_contrast():
    """With two levels of a factor its F is the square of a paired t test of each subject's difference."""
    x = np.array(noise(4, 3, 5, subject=2.0))  # data set, subject, row
    out, _ = run("three_way", grouped(x.tolist()), design="REPEATED_MEASURES_BY_ALL_FACTORS", sphericity=True)
    table = model(out)["anovaTable"]
    per = x.mean(axis=2)  # data set, subject
    for key, d in (("colABCDFactor", per[0] + per[1] - per[2] - per[3]), ("colACBDFactor", per[0] + per[2] - per[1] - per[3]),
                   ("colABCDFactorVsColACBDFactor", per[0] - per[1] - per[2] + per[3])):
        f = table[key]["fTest"]
        t = stats.ttest_1samp(d, 0)
        assert f["f"] == pytest.approx(t.statistic**2, rel=1e-9) and f["pValue"]["value"] == pytest.approx(t.pvalue, rel=1e-9)
    assert sum(v["ss"] for v in table.values()) == pytest.approx(((x - x.mean()) ** 2).sum(), rel=1e-9)


@pytest.mark.parametrize("design", [v for v, _l in C.OPT.THREE_WAY_DESIGNS])
def test_every_matched_design_with_a_missing_value(design):
    """One value missing: the mixed model, with an F for each of the seven effects."""
    x = noise(4, 3, 4, subject=2.0)
    whole, _ = run("three_way", grouped(x), design=design)
    x[1][2][0] = None
    out, p = run("three_way", grouped(x), design=design, goodnessOfFit=True)
    m = model(out)
    if design == "ORDINARY_ANOVA":
        assert "anovaTable" in m
        return
    assert "anovaTable" in model(whole) and "anovaTable" not in m
    fixed = m["fixedEffects"]
    assert len(fixed) == 7 and all(0 <= f["fTest"]["pValue"]["value"] <= 1 for f in fixed.values())
    assert math.isfinite(m["goodnessOfFit"]["remlCriterion"])
    assert "REML criterion" in report.text(report.build(out, p))


def test_one_replicate_says_so():
    out, p = run("three_way", grouped(noise(4, 3, 1)))
    assert "NO_REPLICATES" in str(out) and report.text(report.build(out, p))


# ------------------------------------------------------------------ graphs
def test_letters_and_brackets_follow_the_new_comparisons():
    t = nested()
    out, p = run("nested_one_way", t, compare="ALL_VS_ALL", test="BONFERRONI_DUNN")
    cells, different = letters.groups(out, p)
    assert cells == [(None, 0), (None, 1), (None, 2)]
    assert len(different) == sum(x["pValueAdjusted"]["isSignificant"] for x in pairs(out))
    out, p = run("nested_one_way", t, compare="SELECTED_VS_SELECTED", pairs=[[0, 2], [1, 2]], test="HOLM_SIDAK")
    assert letters.groups(out, p) is None  # not every pair is compared
    assert [(a["col"]["idx"], b["col"]["idx"]) for a, b, _p in native.comparisons(out)] == [(0, 2), (1, 2)]
    out, p = run("three_way", grouped(noise(4, 3, 3)), compare="COMPARE_CELLS")
    assert len(letters.groups(out, p)[0]) == 12


def test_limits_of_the_comparisons_are_drawn_as_distances():
    out, _ = run("two_way", grouped(noise(3, 3, 3)), compare="COMPARE_COLUMNS", ci_table=True)
    tests = pairs(out)
    rows = diagnostics.interval_sheet(
        {"postTests": {"pairwiseTests": {"graph": {"confidenceIntervals": True}}}}, out)["Mul. comp. CI plot"]["rows"]
    assert [r[0] for r in rows] == pytest.approx([x["meansDifference"] for x in tests])
    assert [r[1] for r in rows] == pytest.approx([x["meansDifferenceCI"]["upper"] for x in tests])


# ------------------------------------------------------------------ dialogs
@pytest.mark.parametrize("key", ["one_way", "two_way", "three_way", "nested_one_way", "contingency", "nway"])
def test_a_dialog_accepted_unchanged_changes_nothing(key):
    t = {"one_way": column(*GROUPS), "two_way": grouped(noise(3, 3, 3)), "three_way": grouped(noise(4, 3, 3)),
         "nested_one_way": nested(), "contingency": counts((8, 3), (2, 9)), "nway": CELLS}[key]
    ch = C.by_key(key)
    sets = list(range(len(t.datasets)))
    p = C.build(ch, values(key, t), t, sets)
    assert C.build(ch, C.options_of(ch, p), t, sets) == p


def test_every_design_name_is_known_to_the_engine():
    for (design, _l), sph in itertools.product(C.OPT.THREE_WAY_DESIGNS, (True, False)):
        out, _ = run("three_way", grouped(noise(4, 2, 3)), design=design, sphericity=sph)
        assert model(out)["anovaTable"], (design, sph)
