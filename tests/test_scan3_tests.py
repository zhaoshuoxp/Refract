"""Tests of means, their comparisons and the tables they come from: cells and pairs without enough values,
brackets of nested graphs, titles of long numbers, labels of residuals, and a plain reason where an analysis
has no result. Synthetic data only."""
import math
import os
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable, NativeGraph
from refract.render import native
from refract.stats import catalog, inputs, report

BY_ROWS, BY_COLS, BY_BOTH = (f"REPEATED_MEASURES_BY_{d}" for d in ("ROWS", "COLS", "BOTH_FACTORS"))
WITHIN_ROWS = "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SEPARATE_FAMILIES"


def _table(kind, sets, fmt=None, rows=None, titles="ABCDEFGH"):
    """sets: per data set its subcolumns (or one list of values)."""
    subs = [c if isinstance(c[0], list) else [c] for c in sets]
    n, k = max(len(q) for c in subs for q in c), max(len(c) for c in subs)
    ds = [DataSet(titles[i], [["" if v is None else v if isinstance(v, str) else repr(float(v)) for v in q] for q in c],
                  uid=f"u{i}") for i, c in enumerate(subs)]
    return DataTable("T", kind, fmt or ("y_replicates" if k > 1 else "y_single"), ds, n,
                     replicates=k if fmt is None else 1, row_titles=DataSet(None, [rows], role="RT") if rows else None)


def _run(key, values, t, sets=None):
    c = catalog.by_key(key)
    params = catalog.build(c, values, t, sets)
    return params, inputs.run(c.analysis_class, params, t, sets)


def _tests(out):
    found = []

    def walk(d):
        if isinstance(d, dict):
            if "sample1" in d and "sample2" in d:
                found.append(d)
                return
            for v in d.values():
                walk(v)
    walk({k: v for k, v in out.items() if not k.startswith("_")})
    return found


def _text(params, out):
    return report.text(report.build(out, params))


def _groups(seed, c, k, r, step=1.0):
    rng = np.random.default_rng(seed)
    return [[[round(float(v), 2) for v in rng.normal(5 + step * i, 1, r)] for _ in range(k)] for i in range(c)]


def _graph(t, params, out, **fmt):
    ng = NativeGraph("g", t, "default")
    ng.show_ns, ng.format = True, fmt
    project = types.SimpleNamespace(analyses=[types.SimpleNamespace(parameters=params)], name="")
    return native.graph(project, ng, lambda _a: out, lambda _a: (t, None))


# ------------------------------------------------------------------ cells and pairs without enough values
def test_matched_two_way_does_not_test_a_cell_of_one_value():
    data = _groups(1, 3, 5, 4)
    for sub in data[1][1:]:
        sub[1] = None  # one value is left in this cell
    t = _table("grouped", data)
    params, out = _run("two_way", {"design": BY_ROWS, "compare": WITHIN_ROWS, "test": "BONFERRONI_SIDAK"}, t)
    row = [c for c in _tests(out) if c["sample1"]["id"]["row"]["idx"] == 1]
    few = [c for c in row if 1 in (c["sample1"]["value"]["n"], c["sample2"]["value"]["n"])]
    assert len(few) == 2 and all(c["status"] == "TOO_FEW_POINTS" and "pValueAdjusted" not in c for c in few)
    assert few[0]["meansDifference"] == pytest.approx(np.mean([q[1] for q in data[0]]) - data[1][0][1])
    left = next(c for c in row if c not in few)  # corrected for the three pairs of its family (Prism 11.1)
    p = stats.ttest_ind([q[1] for q in data[0]], [q[1] for q in data[2]], equal_var=False).pvalue
    assert left["pValueAdjusted"]["value"] == pytest.approx(1 - (1 - p) ** 3)
    assert _text(params, out).count("Not calculated: too few data points") == 2
    drawn = [b["comparison"] for b in _graph(t, params, out).significance]
    assert (0, 2, 1) in drawn and (0, 1, 1) not in drawn and (1, 2, 1) not in drawn


@pytest.mark.parametrize(("method", "known"), [("TUKEY", True), ("BONFERRONI_DUNN", True), ("HOLM_SIDAK", False),
                                               ("NEWMAN_KEULS", False)])
def test_corrections_of_a_family_with_an_untestable_pair(method, known):
    """Prism 11.1 (E-untestable-cells): one-step corrections count the whole family, the others give no P value."""
    data = _groups(1, 3, 5, 4)
    for sub in data[1][1:]:
        sub[1] = None
    _, out = _run("two_way", {"design": BY_ROWS, "compare": WITHIN_ROWS, "test": method}, _table("grouped", data))
    row = [c for c in _tests(out) if c["sample1"]["id"]["row"]["idx"] == 1 and c["status"] == "VALID"]
    assert len(row) == 1 and (row[0]["pValueAdjusted"]["value"] != "undefined") == known
    assert out["status"]["warning"][-1] == ("POSTESTS_INVALID_INDIVIDUAL_TTEST" if known else "POSTESTS_NOT_APPLICABLE")


@pytest.mark.parametrize("left", [0, 1])
def test_three_way_comparison_without_values_shows_no_difference(left):
    from refract.stats.three_way_compare import _paired, _welch

    a, b = np.array([4.0, 5.0, 7.0]), np.array([3.0] * left + [math.nan] * (3 - left))
    for diff, _se, _df, kind, ends in (_paired(a, b), _welch(a, b, 0.0)):
        assert kind == "few" and ends[1] == ((3.0, 1) if left else (None, 0))
        assert (diff is None) == (left == 0)


def test_one_way_pair_without_a_common_subject():
    t = _table("column", [[1.0, 2.5, 3.0, None, None, 4.0], [None, None, None, 2.0, 4.0, None],
                          [2.0, 2.0, 5.0, 4.0, 4.5, 6.0]])
    params, out = _run("one_way", {"design": "REPEATED_MEASURES_ANOVA", "compare": "ALL_VS_ALL", "test": "TUKEY"}, t)
    first = _tests(out)[0]
    assert first["status"] == "TOO_FEW_POINTS" and "meansDifference" not in first
    assert first["sample1"]["value"] == {"n": 0}
    assert "nan" not in _text(params, out).lower().split()


@pytest.mark.parametrize("design", [BY_ROWS, BY_COLS, BY_BOTH])
def test_matched_two_way_with_an_empty_cell_is_refused(design):
    data = _groups(3, 3, 5, 4)
    for sub in data[1]:
        sub[2] = None
    with pytest.raises(ValueError, match="B has no values in the row Row 3"):
        _run("two_way", {"design": design, "compare": "NO_TESTS"}, _table("grouped", data, rows=["Row 1", "Row 2", "Row 3", "Row 4"]))


@pytest.mark.parametrize("sphericity", [False, True])
def test_missing_values_that_leave_no_error_df(sphericity):
    # within subjects: 2 x (6 - 2) = 8 df, less one for each missing value; the subjects differ
    data = [[[v + 4 * k for v in sub] for k, sub in enumerate(c)] for c in _groups(5, 2, 3, 3)]
    for c, k, r in ((0, 0, 0), (0, 1, 1), (1, 2, 0), (1, 0, 1), (1, 1, 2), (0, 2, 2), (0, 2, 0), (1, 0, 2)):
        data[c][k][r] = None
    params, out = _run("two_way", {"design": BY_ROWS, "compare": "COMPARE_ROWS", "sphericity": sphericity},
                       _table("grouped", data))
    fixed = out["repeatedMeasuresRemlAnovaModel"]["fixedEffects"]
    assert fixed["rowFactor"]["fTest"] == {"status": "TOO_FEW_POINTS"} == fixed["rowFactorVsColFactor"]["fTest"]
    assert fixed["colFactor"]["fTest"]["dfDenominator"] == 4
    if sphericity:  # otherwise a pair is tested by its own paired differences
        assert all(c["status"] == "TOO_FEW_POINTS" for c in _tests(out))
    assert "Not calculated: too few data points" in _text(params, out)


# ------------------------------------------------------------------ graphs
@pytest.mark.parametrize("fmt", [{}, {"letters": {"case": "upper"}}])
def test_nested_graph_marks_stand_over_their_groups(fmt):
    data = _groups(4, 3, 3, 4, step=3.0)
    data[1][2] = [None] * 4
    data[0][2] = [v + 30 for v in data[0][2]]  # the highest subgroup, away from the middle of its group
    t = _table("nested", data)
    params, out = _run("nested_one_way", {"compare": "ALL_VS_ALL", "test": "TUKEY"}, t)
    g = _graph(t, params, out, **fmt)
    centre = [(min(s.xs) + max(s.xs)) / 2 for s in g.series]
    assert g.significance
    for b in g.significance:
        c1, c2, _r = b["comparison"]
        assert (b["x1"], b["x2"]) == (pytest.approx(centre[c1]), pytest.approx(centre[c2]))
        assert b["y"] >= max(v for c in range(c1, c2 + 1) for q in data[c] for v in q if v is not None)


# ------------------------------------------------------------------ comparisons
def test_newman_keuls_within_one_family_keeps_every_comparison():
    rng = np.random.default_rng(3)
    rows = [(rng.normal() + 2 * i + j, f"a{i}", f"b{j}") for i in range(3) for j in range(2) for _ in range(4)]
    t = _table("multivariable", [list(q) for q in zip(*rows, strict=True)], titles=["y", "F", "G"])
    got = {}
    for m in ("NEWMAN_KEULS", "BONFERRONI_SIDAK"):
        _p, out = _run("nway", {"y": 0, "post": "ALL_VS_ALL", "factor": 1, "scope": "WITHIN_SINGLE", "test": m}, t)
        got[m] = [(c["sample1"]["id"], c["sample2"]["id"], c["pValueAdjusted"]["value"]) for c in _tests(out)]
    assert len(got["NEWMAN_KEULS"]) == 6 and got["NEWMAN_KEULS"] == got["BONFERRONI_SIDAK"]


# ------------------------------------------------------------------ titles and labels
def test_long_numbers_keep_their_digits_as_titles():
    ids = [1234567.0, 1234568.0] * 3
    t = _table("multivariable", [[1.0, 2, 3, 4, 5, 6], ids], titles=["y", "id"])
    _params, out = _run("extract", {"fmt": "COLUMN", "y": 0, "rows": 1}, t)
    assert [str(c) for c in next(iter(out["_tables"].values()))["columns"]] == ["1234567", "1234568"]
    params = catalog.build(catalog.by_key("mv_t"), {"y": 0, "factor": 1}, t, None)
    shaped = inputs.mv_design("T_TESTS_AND_NONPARAMETRIC", params, t)
    assert [d.title for d in shaped.datasets] == ["1234567", "1234568"]


def test_residuals_are_labelled_with_the_cells_of_the_table():
    gap = [[1.0, None, 5, 2], [2.0, None, 7, 3.5]]
    t = _table("grouped", [gap, [[None] * 4] * 2, [[3.0, None, 6, 4], [4.0, None, 9, 1]]])
    want = {f"{c}{r}" for c in "AC" for r in (1, 3, 4)}
    for sets in (None, [0, 2]):
        _p, out = _run("two_way", {"residualsPlot": True}, t, sets)
        assert set(out["_tables"]["Residual plot"]["row_titles"]) == want
    t = _table("column", [[1.0, 2, 4], [None] * 3, [2.0, 4, 7], [5.0, 6, 9]])
    for sets in (None, [0, 2, 3]):
        _p, out = _run("one_way", {"residualsPlot": True}, t, sets)
        assert {x[0] for x in out["_tables"]["Residual plot"]["row_titles"]} == set("ACD")


def test_observed_expected_names_its_outcomes_and_its_interval():
    t = _table("column", [[12.0, 28.0]], rows=["yes", "no"])
    params, out = _run("observed_expected", {"test": "BINOMIAL_TEST"}, t)
    text = _text(params, out)
    assert "95% CI" in text and "5% CI" not in text.replace("95% CI", "")
    assert "yes\t" in text and "no\t" in text and "Row 1" not in text


# ------------------------------------------------------------------ a reason where there is no result
@pytest.mark.parametrize("design", ["ORDINARY_ANOVA", "BROWN_FORSYTHE_ANOVA", "KRUSKAL_WALLIS_TEST"])
def test_no_variation_is_said(design):
    levels = [2.0] * 3 if design == "KRUSKAL_WALLIS_TEST" else [1.0, 2.0, 3.0]
    params, out = _run("one_way", {"design": design}, _table("column", [[v] * 3 for v in levels]))
    assert "Note\tThere is no " in _text(params, out)


def test_no_variation_in_a_two_way_table_is_said():
    params, out = _run("two_way", {}, _table("grouped", [[[1.0, 2], [1.0, 2]], [[3.0, 4], [3.0, 4]]]))
    assert "Note\tThere is no F or P value" in _text(params, out)


def test_friedman_without_a_complete_row_is_refused():
    with pytest.raises(ValueError, match="a value in every data set"):
        _run("one_way", {"design": "FRIEDMAN_TEST"}, _table("column", [[None, 2.0, 3], [1.0, None, 4], [2.0, 2.5, None]]))


def test_comparisons_that_are_left_out_are_said():
    params, out = _run("two_way", {"design": BY_ROWS, "compare": "COMPARE_CELLS"}, _table("grouped", _groups(6, 3, 4, 3)))
    assert not _tests(out) and "every cell mean cannot be compared" in _text(params, out)
    params, out = _run("three_way", {"compare": "COMPARE_ROWS"}, _table("grouped", _groups(7, 4, 3, 2)))
    assert not _tests(out) and "with two rows" in _text(params, out)


def test_welch_comparisons_with_a_constant_group_can_be_turned_round():
    t = _table("column", [[1.0, 2, 4], [3.0, 3, 3], [2.0, 5, 6]])
    params, out = _run("one_way", {"design": "BROWN_FORSYTHE_ANOVA", "compare": "ALL_VS_ALL", "swap": True}, t)
    assert len(_tests(out)) == 3 and "one group do not vary" in _text(params, out)
