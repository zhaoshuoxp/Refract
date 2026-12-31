"""Regression tests for defects found in an audit of the statistics engine
(one test per defect). Every input is built here from neutral data; the
reference values come from scipy, from brute force or from a hand-computed
ANOVA."""

import itertools
import math
import time

import numpy as np
import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable
from refract.stats import (
    catalog,
    contingency,
    engine,
    frequency,
    normality,
    one_sample,
    one_way,
    two_way,
    xy_basic,
)
from refract.stats import inputs as INP
from refract.stats import two_sample as TS


def _text(values) -> list[str]:
    return ["" if v is None else repr(float(v)) for v in values]


def _column_table(groups: dict[str, list], data_format: str = "y_single") -> DataTable:
    n = max(len(v) for v in groups.values())
    sets = [DataSet(title, [_text(list(v) + [None] * (n - len(v)))], uid=f"u{i}")
            for i, (title, v) in enumerate(groups.items())]
    return DataTable("T", "column", data_format, sets, n, sheet_uid="s0")


def _grouped(cells, rows: list[str], cols: list[str]) -> DataTable:
    """cells[col][sub][row] -> a grouped table with replicate subcolumns."""
    sets = [DataSet(title, [_text(sub) for sub in cells[j]], uid=f"u{j}") for j, title in enumerate(cols)]
    return DataTable("G", "grouped", "y_replicates", sets, len(rows), replicates=len(cells[0]),
                     row_titles=DataSet(None, [rows], role="RT"), sheet_uid="s1")


# --- multiple t tests: the FDR level --------------------------------------------------------------

def test_multiple_t_fdr_level_is_one_percent_not_a_hundredth_of_it():
    """The dialog's default Q is 1 %, stored in percent: q = 0.002 is a discovery."""
    rng = np.random.default_rng(3)
    rows = [f"R{i}" for i in range(6)]
    shift = [0.0, 0.0, 6.0, 0.0, 7.0, 0.0]
    cells = [[[float(10 + rng.normal()) for _ in rows] for _ in range(4)],
             [[float(10 + shift[r] + rng.normal()) for r in range(len(rows))] for _ in range(4)]]
    t = _grouped(cells, rows, ["A", "B"])
    choice = catalog.by_key("multiple_t")
    content = catalog.build(choice, {"correction": "FDR"}, t)
    assert content["multipleComparisons"]["fdr"]["options"]["discoveryLevel"] == 1.0
    out = INP.run(choice.analysis_class, content, t)
    found = []

    def walk(o):
        if isinstance(o, dict):
            q = o.get("qValue")
            if isinstance(q, dict) and isinstance(q.get("value"), float):
                found.append((q["value"], q.get("isDiscovery")))
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(out)
    assert len(found) == 6
    assert any(d for _q, d in found)
    assert all(bool(d) == (q <= 0.01) for q, d in found)


# --- rank tests: exact P, limits and memory -------------------------------------------------------

def test_mann_whitney_exact_matches_scipy_and_large_samples_use_the_approximation():
    rng = np.random.default_rng(1)
    for _ in range(40):
        n1, n2 = (int(v) for v in rng.integers(2, 11, 2))
        a, b = rng.normal(0, 1, n1), rng.normal(0.5, 1, n2)
        m = TS.mann_whitney(list(a), list(b))["mannWhitneyTestModel"]["mannWhitneyTest"]
        assert m["pValue"]["value"] == pytest.approx(stats.mannwhitneyu(a, b, method="exact").pvalue, abs=1e-12)
    a, b = rng.normal(0, 1, 40), rng.normal(0.4, 1, 60)
    m = TS.mann_whitney(list(a), list(b))["mannWhitneyTestModel"]["mannWhitneyTest"]
    assert m["pValue"]["value"] == pytest.approx(stats.mannwhitneyu(a, b, method="exact").pvalue, rel=1e-10)
    # the smaller sample has 100 values: exact, however large the other one (Prism's rule)
    a, b = rng.normal(0, 1, 100), rng.normal(0.2, 1, 3000)
    start = time.time()
    m = TS.mann_whitney(list(a), list(b))["mannWhitneyTestModel"]["mannWhitneyTest"]
    assert time.time() - start < 5
    assert isinstance(m["pValueExact"]["value"], float) and m["pValue"]["value"] == m["pValueExact"]["value"]
    assert m["pValueExact"]["value"] == pytest.approx(m["pValueApproximate"]["value"], rel=0.25)
    a, b = rng.normal(0, 1, 3000), rng.normal(0.05, 1, 4000)  # used to allocate gigabytes
    start = time.time()
    m = TS.mann_whitney(list(a), list(b))["mannWhitneyTestModel"]["mannWhitneyTest"]
    assert time.time() - start < 5
    assert m["pValueExact"]["value"] == "undefined"
    assert m["pValue"]["value"] == m["pValueApproximate"]["value"]
    assert 0 < m["pValue"]["value"] < 1


def test_mann_whitney_exact_with_ties_counts_both_tails_by_distance_from_the_mean():
    """With ties the rank-sum distribution is not symmetric: Prism's two-tailed exact P is the chance
    of a rank sum at least as far from its mean as the one observed (not twice the smaller tail)."""
    a, b = [1.0, 2.0, 2.0, 5.0], [2.0, 3.0, 3.0, 4.0, 6.0, 6.0, 7.0]
    ranks = stats.rankdata(a + b)
    w, mean = ranks[:4].sum(), 4 * ranks.mean()
    sums = [sum(c) for c in itertools.combinations(ranks, 4)]
    brute = sum(abs(x - mean) >= abs(w - mean) - 1e-9 for x in sums) / len(sums)
    m = TS.mann_whitney(a, b)["mannWhitneyTestModel"]["mannWhitneyTest"]
    assert m["pValueExact"]["value"] == pytest.approx(brute, abs=1e-12)


def test_wilcoxon_ranks_equal_differences_as_ties():
    """0.3 - 0.1 and 0.5 - 0.3 differ in the last bit as binary numbers; they are one difference."""
    a = [0.1, 0.3, 1.0, 2.0, 5.0]
    b = [0.3, 0.5, 0.7, 2.5, 4.0]
    m = TS.wilcoxon(a, b)["wilcoxonTestModel"]["wilcoxonTest"]
    # |d| = 0.2, 0.2, 0.3, 0.5, 1.0 -> ranks 1.5, 1.5, 3, 4, 5; positive: the two 0.2 and 0.5
    assert m["positiveRanksSum"] == 7.0 and m["negativeRanksSum"] == -8.0
    o = one_sample.wilcoxon_signed_rank([0.3, 0.5 - 0.2 + 0.2, 0.1], 0.2)["wilcoxonTestModel"]["wilcoxonTest"]
    assert o["positiveRanksSum"] + abs(o["negativeRanksSum"]) == 6.0


def test_wilcoxon_exact_no_longer_overflows_with_a_thousand_pairs():
    rng = np.random.default_rng(2)
    for _ in range(40):
        n = int(rng.integers(4, 18))
        a = rng.normal(0, 1, n)
        b = a + rng.normal(0.3, 1, n)
        m = TS.wilcoxon(list(a), list(b))["wilcoxonTestModel"]["wilcoxonTest"]
        assert m["pValue"]["value"] == pytest.approx(stats.wilcoxon(b - a, mode="exact").pvalue, abs=1e-12)
    a = rng.normal(0, 1, 1100)  # 2 ** 1100 overflowed a float: P came out as nan
    b = a + rng.normal(0.1, 1, 1100)
    assert TS._exact_signed_rank_p(stats.rankdata(np.abs(b - a)), 300000.0) == pytest.approx(
        2 * stats.norm.cdf((300000 - 1100 * 1101 / 4) / math.sqrt(1100 * 1101 * 2201 / 24)), rel=0.02)
    for m in (TS.wilcoxon(list(a), list(b))["wilcoxonTestModel"]["wilcoxonTest"],
              one_sample.wilcoxon_signed_rank(list(b - a), 0.0)["wilcoxonTestModel"]["wilcoxonTest"]):
        p = m["pValue"]["value"]  # beyond 200 ranked differences: the approximate P, as Prism
        assert isinstance(p, float) and math.isfinite(p) and 0 < p <= 1
        assert p == m["pValueApproximate"]["value"] and m["pValueExact"]["value"] == "undefined"
    a = rng.normal(0, 1, 200)
    b = a + rng.normal(0.1, 1, 200)
    m = TS.wilcoxon(list(a), list(b))["wilcoxonTestModel"]["wilcoxonTest"]
    assert m["pValue"]["value"] == m["pValueExact"]["value"] == pytest.approx(
        stats.wilcoxon(b - a, mode="exact").pvalue, rel=1e-9)


def test_spearman_exact_matches_brute_force_with_ties():
    rng = np.random.default_rng(5)
    for _ in range(12):
        n = int(rng.integers(4, 8))
        x = np.round(rng.normal(0, 1, n), 0 if rng.random() < 0.5 else 3)
        y = np.round(rng.normal(0, 1, n), 0 if rng.random() < 0.5 else 3)
        if len(set(x)) < 2 or len(set(y)) < 2:
            continue
        rx, ry = stats.rankdata(x), stats.rankdata(y)
        obs = abs(float(np.corrcoef(rx, ry)[0, 1]))
        count = sum(abs(float(np.corrcoef(rx, np.array(p))[0, 1])) >= obs - 1e-12 for p in itertools.permutations(ry))
        got = xy_basic.spearman(list(x), list(y))
        assert got["pValue"]["value"] == pytest.approx(count / math.factorial(n), abs=1e-12)


def test_friedman_exact_matches_brute_force_and_a_single_row_is_instant():
    rng = np.random.default_rng(6)
    for _ in range(6):
        n, k = int(rng.integers(2, 4)), 3
        x = np.round(rng.normal(0, 1, (n, k)), 0 if rng.random() < 0.5 else 3)

        def stat(m, n=n, k=k):
            r = np.array([stats.rankdata(row) for row in m])
            return float(((r.sum(0) - n * (k + 1) / 2) ** 2).sum())

        obs = stat(x)
        perms = [list(itertools.permutations(row)) for row in x]
        hits = sum(stat(np.array(c)) >= obs - 1e-9 for c in itertools.product(*perms))
        total = math.prod(len(p) for p in perms)
        assert one_way.friedman_exact_p(x) == pytest.approx(hits / total, abs=1e-12)
    start = time.time()  # 12! permutations of one row used to be enumerated
    p = one_way.friedman_exact_p(np.arange(12.0).reshape(1, 12))
    assert time.time() - start < 2 and p == pytest.approx(1.0)


# --- t tests and correlation on degenerate data ---------------------------------------------------

def test_t_tests_on_degenerate_data_report_a_status_as_prism_does():
    """No nan or infinite t: the test's status says why there is none (statuses verified in Prism 11)."""
    def status(out):
        model = next(iter(out.values()))
        return next(v["status"] for k, v in model.items() if k != "status")

    assert status(TS.unpaired_t([1.0], [2.0])) == "TOO_FEW_POINTS"
    assert status(TS.unpaired_t([5.0], [1.0, 2.0, 3.0], welch=True)) == "TOO_FEW_POINTS"
    assert status(TS.unpaired_t([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])) == "SD_ZERO"  # t would be infinite
    assert status(TS.unpaired_t([1.0, 1.0, 1.0], [2.0, 2.0, 2.0], welch=True)) == "SD_ZERO"
    assert status(TS.paired_t([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])) == "SD_ZERO"  # every difference equal
    assert status(TS.mann_whitney([5.0], [1.0, 2.0, 3.0])) == "TOO_FEW_POINTS"
    assert status(TS.mann_whitney([], [1.0, 2.0])) == "TOO_FEW_POINTS"
    out = TS.ratio_paired_t([1.0, -2.0, 3.0], [2.0, 3.0, 4.0])
    assert out == {"ratioPairedTTestModel": {"status": "INVALID_VALUES"}}
    one = TS.unpaired_t([5.0], [1.0, 2.0, 3.0])  # one value against a group: a valid pooled test
    t = one["unpairedTTestModel"]["unpairedTTest"]
    assert t["df"] == 2 and t["t"] == pytest.approx(2.598076211353316)
    assert one["unpairedTTestModel"]["varianceTest"] == {"status": "TOO_FEW_POINTS"}
    # through a table: the results sheet gets the status, not an error
    table = _column_table({"A": [1.0, 1.0, 1.0], "B": [2.0, 2.0, 2.0]})
    choice = catalog.by_key("t_test")
    res = INP.run(choice.analysis_class, catalog.build(choice, {}, table), table)
    assert res["unpairedTTestModel"]["unpairedTTest"] == {"status": "SD_ZERO"}


def test_correlation_of_three_pairs_and_of_a_perfect_line():
    r = xy_basic.pearson([1.0, 2.0, 3.0], [1.0, 2.0, 2.5])
    assert math.isfinite(r["r"]) and r["rCI"]["lower"] == "undefined"  # the Fisher interval needs n > 3
    s = xy_basic.spearman([1.0, 2.0, 3.0], [1.0, 3.0, 2.0])  # used to divide by zero
    assert s["r"] == pytest.approx(0.5)
    p = xy_basic.pearson([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])
    assert p["r"] == 1.0 and p["pValue"]["value"] == 0.0
    assert xy_basic.spearman([1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0])["rCI"]["lower"] == 1.0
    with pytest.raises(ValueError):
        xy_basic.pearson([1.0, 2.0, 3.0], [4.0, 4.0, 4.0])
    two = xy_basic.correlation({}, [1.0, 2.0], [[3.0, 5.0]], ["Y"])  # two pairs: a status and a warning
    assert two["status"]["warning"] == ["INVALID_INDIVIDUAL_CORRELATIONS"]
    assert two["pearsonTestModel"]["x"]["value"]["col0"]["value"] == {"status": "TOO_FEW_POINTS", "n": 2.0}


def test_linear_regression_through_every_point_and_without_x_spread():
    params = catalog.build(catalog.by_key("linear"), {})
    out = engine.compute("SIMPLE_LINEAR_REGRESSION", params, [[[3.0, 5.0]]], ["Y"], None, [1.0, 2.0])
    text = repr(out)
    assert "PERFECT_FIT" in text and "nan" not in text and "inf" not in text
    # no X spread: Prism's VERTICAL_LINE (E-audit6), no slope and nothing non-finite
    flat = engine.compute("SIMPLE_LINEAR_REGRESSION", params, [[[3.0, 5.0, 4.0]]], ["Y"], None, [2.0, 2.0, 2.0])
    assert "VERTICAL_LINE" in repr(flat) and "nan" not in repr(flat) and "inf" not in repr(flat)


# --- two-way ANOVA ---------------------------------------------------------------------------------

def test_two_way_without_replicates_drops_the_interaction():
    """One value per cell: the interaction is the error term, not a term with an F of nan."""
    cells = [[[1.0], [2.2]], [[2.5], [3.0]], [[3.1], [4.9]]]  # [row][col] -> values
    table = two_way.ordinary(cells)["ordinaryAnovaModel"]["anovaTable"]
    assert "interaction" not in table
    assert table["residual"]["df"] == 2 and table["total"]["df"] == 5
    y = np.array([[1.0, 2.2], [2.5, 3.0], [3.1, 4.9]])
    resid = y - y.mean(1, keepdims=True) - y.mean(0) + y.mean()
    ms_e = float((resid ** 2).sum() / 2)
    assert table["rowFactor"]["fTest"]["f"] == pytest.approx(2 * ((y.mean(1) - y.mean()) ** 2).sum() / 2 / ms_e)
    assert table["colFactor"]["fTest"]["f"] == pytest.approx(3 * ((y.mean(0) - y.mean()) ** 2).sum() / ms_e)
    with pytest.raises(ValueError):
        two_way.ordinary([[[1.0], [2.0]]])  # one row


def test_two_way_ignores_an_empty_row_and_an_empty_data_set():
    rng = np.random.default_rng(7)
    rows, cols = ["R1", "R2", "R3"], ["A", "B", "C"]
    cells = [[[float(10 + 2 * r + 3 * c + rng.normal()) for r in range(3)] for _ in range(3)] for c in range(3)]
    full = _grouped(cells, rows, cols)
    choice = catalog.by_key("two_way")
    ref = INP.run(choice.analysis_class, catalog.build(choice, {}, full), full)
    # the same data with an empty row in the middle and an empty data set in the middle
    wide = [[[sub[0], None, sub[1], sub[2]] for sub in col] for col in cells]
    wide.insert(1, [[None] * 4 for _ in range(3)])
    gappy = _grouped(wide, ["R1", "empty", "R2", "R3"], ["A", "empty", "B", "C"])
    out = INP.run(choice.analysis_class, catalog.build(choice, {}, gappy), gappy)

    def f_values(o, acc):
        if isinstance(o, dict):
            if isinstance(o.get("f"), float):
                acc.append(o["f"])
            for v in o.values():
                f_values(v, acc)
        elif isinstance(o, list):
            for v in o:
                f_values(v, acc)
        return acc

    a, b = f_values(ref, []), f_values(out, [])
    assert a and a == pytest.approx(b)
    # ids point at the table's own rows and data sets again
    idx = {"row": set(), "col": set()}

    def ids(o):
        if isinstance(o, dict):
            for key in ("row", "col"):
                v = o.get(key)
                if isinstance(v, dict) and isinstance(v.get("idx"), int):
                    idx[key].add(v["idx"])
            for v in o.values():
                ids(v)
        elif isinstance(o, list):
            for v in o:
                ids(v)

    ids(out)
    assert idx["row"] <= {0, 2, 3} and idx["col"] <= {0, 2, 3}
    assert 1 not in idx["row"] and 1 not in idx["col"]


def test_one_way_ignores_an_empty_data_set_and_keeps_the_numbering():
    t = _column_table({"A": [1.0, 2.0, 3.0, 2.5], "empty": [], "B": [4.0, 5.0, 6.0, 5.5], "C": [9.0, 8.0, 7.0, 8.5]})
    choice = catalog.by_key("one_way")
    out = INP.run(choice.analysis_class, catalog.build(choice, {}, t), t)
    tight = _column_table({"A": [1.0, 2.0, 3.0, 2.5], "B": [4.0, 5.0, 6.0, 5.5], "C": [9.0, 8.0, 7.0, 8.5]})
    ref = INP.run(choice.analysis_class, catalog.build(choice, {}, tight), tight)
    f_out = out["ordinaryAnovaModel"]["anovaTable"]["colFactor"]
    f_ref = ref["ordinaryAnovaModel"]["anovaTable"]["colFactor"]
    assert {k: v for k, v in f_out.items() if isinstance(v, float)} == pytest.approx(
        {k: v for k, v in f_ref.items() if isinstance(v, float)})
    assert out["ordinaryAnovaModel"]["dataSummary"] == {"levelCount": 3, "pointCount": 12}
    seen = set()

    def ids(o):
        if isinstance(o, dict):
            v = o.get("col")
            if isinstance(v, dict) and isinstance(v.get("idx"), int):
                seen.add(v["idx"])
            for v in o.values():
                ids(v)
        elif isinstance(o, list):
            for v in o:
                ids(v)

    ids(out)
    assert seen and seen <= {0, 2, 3}


def test_repeated_measures_with_groups_of_unequal_size_is_an_anova_not_a_mixed_model():
    """Rows repeated, 3 subjects in one data set and 6 in the other: nine subjects, none with a
    missing value. Prism fits the repeated-measures ANOVA (Type III for the row factor); the numbers
    asserted are Prism 11's for this table."""
    a = [[9.959, 10.774, 8.784, 11.659], [7.465, 11.401, 12.741, 13.297], [11.211, 10.849, 12.071, 13.251]]
    b = [[13.917, 13.711, 14.405, 14.825], [11.474, 13.565, 14.096, 14.286], [12.943, 13.62, 16.387, 16.453],
         [11.905, 14.923, 15.227, 14.446], [12.817, 13.516, 13.456, 14.775], [9.941, 13.989, 15.711, 14.716]]
    empty = [[None] * 4 for _ in range(3)]
    t = _grouped([a + empty, b], ["T1", "T2", "T3", "T4"], ["A", "B"])
    choice = catalog.by_key("two_way")
    out = INP.run(choice.analysis_class, catalog.build(choice, {"design": "REPEATED_MEASURES_BY_ROWS"}, t), t)
    assert out["status"]["warning"] == []
    m = out["repeatedMeasuresGlmAnovaModel"]
    assert m["dataSummary"]["matchedCount"] == 9 and m["dataSummary"]["missingCount"] == 0
    table = m["anovaTable"]
    assert table["rowFactor"]["ss"] == pytest.approx(37.99763211111106)
    assert table["rowFactor"]["ggEpsilon"] == pytest.approx(0.5116508838437337)
    assert table["rowFactor"]["fTest"]["f"] == pytest.approx(9.709596636558098)
    assert table["rowFactor"]["fTest"]["dfDenominator"] == pytest.approx(10.744668560718408)
    assert table["colFactor"]["ss"] == pytest.approx(64.56267222222235)
    assert table["colFactor"]["fTest"]["f"] == pytest.approx(41.68773217825033)
    assert table["rowFactorVsColFactor"]["ss"] == pytest.approx(2.383793000000016)
    assert table["residual"]["ss"] == pytest.approx(27.39386966666665)
    d = m["differenceBetweenColMeans"]
    assert d["difference"] == pytest.approx(-2.840833333333336) and d["differenceSE"] == pytest.approx(0.4399887985587166)
    # a value missing from a subject that has others: the mixed model, as before
    a[1][2] = None
    t = _grouped([a + empty, b], ["T1", "T2", "T3", "T4"], ["A", "B"])
    out = INP.run(choice.analysis_class, catalog.build(choice, {"design": "REPEATED_MEASURES_BY_ROWS"}, t), t)
    assert "MISSING_VALUES" in out["status"]["warning"]
    assert out["repeatedMeasuresRemlAnovaModel"]["dataSummary"]["missingCount"] == 1


# --- tables of entered means -----------------------------------------------------------------------

def test_mean_sd_n_tables_refuse_tests_that_need_the_values():
    sets = [DataSet("A", [["10"], ["2"], ["8"]], uid="u0"), DataSet("B", [["13"], ["2.5"], ["8"]], uid="u1")]
    t = DataTable("S", "column", "y_sd_n", sets, 1, sheet_uid="s0")
    choice = catalog.by_key("t_test")
    ok = INP.run(choice.analysis_class, catalog.build(choice, {}, t), t)
    ref = stats.ttest_ind_from_stats(10, 2, 8, 13, 2.5, 8)
    assert ok["unpairedTTestModel"]["unpairedTTest"]["pValue"]["value"] == pytest.approx(ref.pvalue)
    for design in ("MANN_WHITNEY_TEST", "PAIRED_T_TEST"):
        with pytest.raises(ValueError, match="individual values"):
            INP.run(choice.analysis_class, {**catalog.build(choice, {}, t), "experimentalDesign": design}, t)


def test_transforms_of_a_mean_sd_n_table_use_the_means_only():
    sets = [DataSet("A", [["10", "20"], ["2", "3"], ["8", "8"]], uid="u0")]
    t = DataTable("S", "grouped", "y_sd_n", sets, 2, sheet_uid="s0")
    d = INP.table_dict(t)
    assert d["sets"][0]["subs"] == [[10.0, 20.0]]  # no SD, no N among the values
    assert d["sets"][0]["errors"] == [[2.0, 3.0], [8.0, 8.0]] and d["entry"] == "y_sd_n"  # apart, for Transform
    raw = _grouped([[[1.0, 2.0], [3.0, 4.0]]], ["R1", "R2"], ["A"])
    assert "3.0" in repr(INP.table_dict(raw))  # replicates stay


# --- frequency distribution, normality, contingency ------------------------------------------------

def test_frequency_bins_follow_the_width_typed_by_the_user():
    values = [0.4, 1.1, 1.9, 2.2, 3.7, 4.4, 5.2, 6.8, 7.1, 9.6]
    params = catalog.build(catalog.by_key("frequency"), {})
    auto = frequency.frequency(params, [values], ["A"])
    assert auto["table"]["x"] == [float(i) for i in range(11)]
    params["calc"]["binWidth"] = {"type": "BIN_WIDTH", "value": 2.5}
    wide = frequency.frequency(params, [values], ["A"])
    # centres are multiples of the user's width: every value falls in a bin, the last bin is not cut short
    assert wide["table"]["x"] == [0.0, 2.5, 5.0, 7.5, 10.0]
    assert wide["table"]["sets"] == [[2, 3, 2, 2, 1]]
    assert sum(wide["table"]["sets"][0]) == len(values)
    for bad in (0.0, -1.0, 1e-9):
        params["calc"]["binWidth"] = {"type": "BIN_WIDTH", "value": bad}
        with pytest.raises(ValueError):
            frequency.frequency(params, [values], ["A"])


def test_normality_of_a_constant_column_and_relative_likelihood_without_overflow():
    out = normality._model(np.full(8, 3.0), {}, 0.05, True)
    assert all(out[k] == {"status": "EQUAL_VALUES"} for k in out if k.endswith("Test"))
    assert "nan" not in repr(out)
    rng = np.random.default_rng(9)
    small = rng.lognormal(0, 0.5, 12)
    got = normality.relative_likelihood(small)

    def loglik(v):
        mu, sd = v.mean(), v.std()
        return float(stats.norm.logpdf(v, mu, sd).sum())

    direct = math.exp(loglik(small) - (loglik(np.log(small)) - float(np.log(small).sum())))
    numbers = [v for v in _floats(got)]
    assert any(v == pytest.approx(direct, rel=1e-9) or v == pytest.approx(1 / direct, rel=1e-9) for v in numbers)
    big = normality.relative_likelihood(rng.lognormal(0, 2.0, 5000) * 1e6)  # the likelihoods underflow
    assert "nan" not in repr(big)


def _floats(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from _floats(v)
    elif isinstance(o, list):
        for v in o:
            yield from _floats(v)
    elif isinstance(o, float):
        yield o


def test_contingency_tables_with_impossible_counts_are_refused_with_a_message():
    chi = {"calc": {"method": "CHI_SQUARE_TEST"}}
    for table, which in (([[0, 0], [3, 4]], "ROW"), ([[3, 0], [4, 0]], "COLUMN"), ([[1, 2, 3], [0, 0, 0]], "ROW")):
        out = contingency.contingency(chi, table)  # Prism's error status, and no chi-square of nan
        assert out["status"]["error"] == f"INVALID_INPUT_DATA_ZERO_{which}_IN_CHISQUARE_TEST"
        assert "chiSquareTest" not in out
    with pytest.raises(ValueError, match="two rows"):
        contingency.contingency(chi, [[1, 2]])
    with pytest.raises(ValueError, match="zero or more"):
        contingency.contingency(chi, [[-1, 2], [3, 4]])
    # fractional counts: Prism 11.1's INVALID_INPUT_DATA_VALUE for every method (E-audit6, H25)
    frac = contingency.contingency({"calc": {"method": "FISHER_EXACT_TEST"}}, [[1.5, 2], [3, 4]])
    assert frac == {"status": {"error": "INVALID_INPUT_DATA_VALUE", "warning": []},
                    "dataSummary": {"rowCount": 2.0, "colCount": 2.0}}
    ok = contingency.contingency(chi, [[12, 5], [6, 14]])
    assert ok["chiSquareTest"]["chiSquared"] == pytest.approx(
        stats.chi2_contingency([[12, 5], [6, 14]], correction=False)[0])


# --- fitting options that are not computed ---------------------------------------------------------

def test_weights_are_used_and_poisson_regression_needs_counts():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    y = [[[2.1, 3.9, 6.2, 7.8, 10.1, 12.2]]]
    params = catalog.build(catalog.by_key("nonlinear"), {"equation": "line"})

    def fit(**method):
        return engine.compute("NONLINEAR_REGRESSION", {**params, "method": {**params["method"], **method}}, y, ["Y"], None, x)

    plain, weighted = fit(), fit(weighting={"type": "1/Y^2", "k": 0.0})
    slope = [r["models"]["col0"]["value"]["parameters"]["Slope"]["estimate"] for r in (plain, weighted)]
    assert slope[0] != pytest.approx(slope[1], rel=1e-4)
    assert "ssWeighted" in weighted["models"]["col0"]["value"]["goodnessOfFit"]
    assert fit(fittingMethod="POISSON")["status"]["error"] == "INVALID_DATA_POISSON"
    with pytest.raises(NotImplementedError, match="weighting"):  # a name Prism does not have
        fit(weighting={"type": "WEIGHT_1_Y2", "k": 0.0})


# --- one-way FDR: what is shown --------------------------------------------------------------------

def test_one_way_fdr_discoveries_are_judged_at_the_real_level():
    t = _column_table({"A": [1.0, 2.0, 3.0, 2.5, 1.5], "B": [1.2, 2.2, 2.8, 2.4, 1.9],
                       "C": [9.0, 8.0, 7.0, 8.5, 9.5]})
    choice = catalog.by_key("one_way")
    content = catalog.build(choice, {}, t)
    mcp = content["postTests"]["pairwiseTests"]["multipleComparisons"]
    mcp["type"] = "FDR"
    mcp.setdefault("fdr", {}).setdefault("options", {})["discoveryLevel"] = 0.05
    mcp["fdr"].setdefault("test", "BENJAMINI_KRIEGER_YEKUTIELI")
    content["postTests"]["type"] = "PAIRWISE_TESTS"
    shown = INP.run(choice.analysis_class, content, t)
    stored = INP.run(choice.analysis_class, content, t, as_stored=True)

    def q_values(o, acc):
        if isinstance(o, dict):
            q = o.get("qValue")
            if isinstance(q, dict) and "isDiscovery" in q:
                acc.append(q)
            for v in o.values():
                q_values(v, acc)
        elif isinstance(o, list):
            for v in o:
                q_values(v, acc)
        return acc

    qs, raw = q_values(shown, []), q_values(stored, [])
    assert len(qs) == 3 and len(raw) == 3
    assert all(q["level"] == 0.05 and q["isDiscovery"] == (q["value"] <= 0.05) for q in qs)
    assert any(q["isDiscovery"] for q in qs)
    assert all(q["level"] == pytest.approx(0.0005) for q in raw)  # Prism's stored form, kept for comparisons


def test_prism_agrees_on_the_audit_cases():
    """The documents tools/audit_parity.py had Prism compute (corpus/auto/audit1, not in the
    repository): every number and status Prism stored is reproduced, except the differences listed
    there (KNOWN, KNOWN_FIELDS)."""
    import glob
    import os
    import sys
    import warnings

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(root, "corpus", "auto", "audit1", "*", "prism", "*", "resaved.prism")))
    if not files:
        pytest.skip("Prism parity results not present")
    sys.path.insert(0, os.path.join(root, "tools"))
    import audit_parity

    checked = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for path in files:
            case = os.path.basename(os.path.dirname(path))
            key = os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(path))))
            for title, n, bad in audit_parity.differences(path, audit_parity.KNOWN_FIELDS.get((key, case), ())):
                if (key, case) in audit_parity.KNOWN:
                    continue
                assert not bad, (key, case, title, [(b.path, b.stored, b.ours) for b in bad[:3]])
                checked += n
    assert checked > 3000
