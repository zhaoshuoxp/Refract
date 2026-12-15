"""Regression tests for the external statistics audit (items 03, 05, 08, 09, 10, 12, 13, 20).
Synthetic data only."""

import numpy as np
import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, inputs


def _table(*columns, x=None, kind="column"):
    sets = [DataSet(chr(65 + i), [["" if v is None else str(v) for v in col]]) for i, col in enumerate(columns)]
    return DataTable("T", kind if x is None else "xy", "y_single", sets, len(columns[0]),
                     x=DataSet("X", [[str(v) for v in x]], role="X") if x is not None else None)


def _run(t, key, sets=None, **opts):
    choice = catalog.by_key(key)
    return inputs.run(choice.analysis_class, catalog.build(choice, opts, t, sets), t, sets)


# --- 03: multiple logistic regression, outcome coding --------------------------------------------------

def test_multiple_logistic_coding_follows_the_outcomes_not_the_row_order():
    y = [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]
    fits = []
    for order in (list(range(12)), [1, 0, *range(2, 12)]):
        out = _run(_table([y[i] for i in order], order, kind="multivariable"), "mv_logistic", y=0)
        s = out["dataSummary"]
        assert (s["outcome0Label"], s["outcome1Label"]) == ("0", "1")
        assert (s["outcome0Count"], s["outcome1Count"]) == (5, 7)
        fits.append(out["models"]["Model 1"]["model"]["parameters"]["β1"]["estimate"])
    assert fits[0] == pytest.approx(fits[1], rel=1e-9)


def test_multiple_logistic_numeric_reference_level():
    y = [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]
    t = _table(y, list(range(12)), kind="multivariable")
    choice = catalog.by_key("mv_logistic")
    params = catalog.build(choice, {"y": 0}, t)
    m = params["model"]
    m["outcome0"], m["outcome1"] = {"value": "1", "label": "1"}, {"value": "0", "label": "0"}  # coded the other way
    out = inputs.run(choice.analysis_class, params, t)
    assert out["dataSummary"]["outcome0Label"] == "1"
    swapped = out["models"]["Model 1"]["model"]["parameters"]["β1"]["estimate"]
    plain = _run(t, "mv_logistic", y=0)["models"]["Model 1"]["model"]["parameters"]["β1"]["estimate"]
    assert swapped == pytest.approx(-plain, rel=1e-9)


# --- 13: logistic outcomes must be binary --------------------------------------------------------------

@pytest.mark.parametrize("bad", [2, 0.5])
def test_simple_logistic_refuses_outcomes_other_than_0_and_1(bad):
    y = [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, bad]
    with pytest.raises(ValueError, match="0 or 1"):
        _run(_table(y, x=range(12)), "logistic")


def test_multiple_logistic_refuses_a_third_outcome():
    y = [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2]
    with pytest.raises(ValueError, match="exactly two values"):
        _run(_table(y, list(range(12)), kind="multivariable"), "mv_logistic", y=0)


# --- 12: multiple linear regression, numerical stability -----------------------------------------------

def test_multiple_linear_regression_survives_a_large_offset():
    x = list(range(10))
    y = [1, 4, 4, 9, 9, 11, 14, 13, 17, 20]
    ref = stats.linregress(x, y)
    for off in (0, 10**9):
        m = _run(_table([v + off for v in x], y, kind="multivariable"), "mv_linear", y=1)["models"]["Model 1"]
        assert m["model"]["parameters"]["β1"]["estimate"] == pytest.approx(ref.slope, rel=1e-9)
        assert m["model"]["parameters"]["β0"]["estimate"] == pytest.approx(ref.intercept - ref.slope * off, rel=1e-9)
        assert m["goodnessOfFit"]["r2"] == pytest.approx(ref.rvalue ** 2, rel=1e-9)
        assert m["model"]["isFitStable"] is True


def test_multiple_linear_regression_matches_the_normal_equations_on_ordinary_data():
    rng = np.random.default_rng(3)
    X = rng.normal([5.0, -2.0, 30.0], [1.0, 3.0, 4.0], (25, 3))
    y = X @ [1.5, -0.7, 0.2] + rng.normal(0, 1, 25)
    t = _table(*[list(X[:, j]) for j in range(3)], list(y), kind="multivariable")
    choice = catalog.by_key("mv_linear")
    params = catalog.build(choice, {"y": 3}, t)
    params.setdefault("confidence", {})["ciMethod"] = "WALD"
    m = inputs.run(choice.analysis_class, params, t)["models"]["Model 1"]["model"]
    A = np.column_stack([np.ones(25), X])
    inv = np.linalg.inv(A.T @ A)
    b = inv @ A.T @ y
    res = y - A @ b
    se = np.sqrt(np.diag(inv) * (res @ res) / (25 - 4))
    for j in range(4):
        assert m["parameters"][f"β{j}"]["estimate"] == pytest.approx(b[j], rel=1e-10)
        assert m["parameters"][f"β{j}"]["se"] == pytest.approx(se[j], rel=1e-10)


def test_multiple_linear_regression_refuses_collinear_predictors():
    a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    with pytest.raises(ValueError, match="combination"):
        _run(_table(a, [2 * v for v in a], [1, 3, 2, 5, 4, 6], kind="multivariable"), "mv_linear", y=2)


# --- 05: excluded values in a multiple-variables table -------------------------------------------------

def test_excluded_value_stays_out_of_a_numeric_variable():
    t = _table([1, 2, 3, 999, 5], [2, 3, 4, 5, 7], [1, 4, 2, 6, 5], kind="multivariable")
    t.datasets[0].cell_attributes[(0, 3)] = {"EXCLUDED"}
    assert inputs.gather("PCA", t).columns[0] == [1.0, 2.0, 3.0, None, 5.0]
    out = _run(t, "mv_linear", y=2)  # used to divide by zero (the variable read as text)
    assert out["dataSummary"]["rowsAnalyzed"] == 4
    desc = _run(t, "mv_desc")["samples"]
    assert desc["col0"]["value"]["n"] == 4


def test_excluded_text_is_not_a_level():
    t = _table(["a", "b", "zzz", "a"], [1, 2, 3, 4], kind="multivariable")
    t.datasets[0].cell_attributes[(0, 2)] = {"EXCLUDED"}
    assert inputs.gather("PCA", t).columns[0] == ["a", "b", None, "a"]


# --- 20: multivariable descriptive statistics of the chosen variables ----------------------------------

def test_multivariable_descriptives_of_the_selected_variables_only():
    t = _table([1, 2, 3], [2, 3, 4], [5, 6, 9], kind="multivariable")
    out = _run(t, "mv_desc", sets=[1, 2])["samples"]
    assert list(out) == ["col1", "col2"]
    assert out["col2"]["id"]["col"] == {"title": "C", "idx": 2}
    assert list(_run(t, "mv_desc")["samples"]) == ["col0", "col1", "col2"]


# --- 08: correlation of X with each Y ------------------------------------------------------------------

@pytest.mark.parametrize("design", ["PARAMETRIC", "NONPARAMETRIC"])
def test_xy_correlation_one_tailed(design):
    x, y = list(range(1, 7)), [1, 2, 3, 6, 5, 4]
    key = "pearsonTestModel" if design == "PARAMETRIC" else "spearmanTestModel"
    two = _run(_table(y, x=x), "correlation", design=design)[key]["x"]["value"]["col0"]["value"]
    one = _run(_table(y, x=x), "correlation", design=design, one_tailed=True)[key]["x"]["value"]["col0"]["value"]
    assert one["pValue"]["value"] == pytest.approx(two["pValue"]["value"] / 2, rel=1e-12)
    if design == "PARAMETRIC":
        assert one["pValue"]["value"] == pytest.approx(stats.pearsonr(x, y, alternative="greater").pvalue, rel=1e-9)


def test_xy_correlation_complete_rows_as_prism():
    # Prism 11.1 keeps every pair of each Y data set with "only complete rows" in this design
    t = _table([1, 2, 3, 6, 5, 4], [None, 4, 5, 2, 1, 3], x=range(1, 7))
    v = _run(t, "correlation", complete=True)["pearsonTestModel"]["x"]["value"]
    assert [c["value"]["n"] for c in v.values()] == [6, 5]


# --- 09, 10: entered mean, SD and N --------------------------------------------------------------------

def _summary(kind, cells, rows):
    sets = [DataSet(chr(65 + i), [list(c) for c in sub]) for i, sub in enumerate(cells)]
    return DataTable("S", kind, "y_sd_n", sets, rows)


def test_multirow_summary_uses_each_rows_mean():
    a = [["12", "18", "25"], ["1.5", "1.5", "2"], ["3", "3", "3"]]
    b = [["30", "22", "26"], ["2.5", "1.5", "2.5"], ["3", "3", "3"]]
    m = _run(_summary("grouped", [a, b], 3), "t_test")["unpairedTTestModel"]["unpairedTTest"]
    ref = stats.ttest_ind([30, 22, 26], [12, 18, 25])
    assert m["df"] == 4.0
    assert m["pValue"]["value"] == pytest.approx(ref.pvalue, rel=1e-9)
    a[0][1:] = ["1000", "2000"]  # every row counts
    changed = _run(_summary("grouped", [a, b], 3), "t_test")["unpairedTTestModel"]["unpairedTTest"]
    assert changed["pValue"]["value"] != pytest.approx(m["pValue"]["value"])


def test_blank_sd_is_not_zero():
    blank = _summary("column", [[["10"], [""], ["10"]], [["11"], ["1"], ["10"]]], 1)
    out = _run(blank, "t_test")["unpairedTTestModel"]["unpairedTTest"]
    assert out["status"] != "VALID"
    zero = _summary("column", [[["10"], ["0"], ["10"]], [["11"], ["1"], ["10"]]], 1)
    p = _run(zero, "t_test")["unpairedTTestModel"]["unpairedTTest"]["pValue"]["value"]
    assert p == pytest.approx(stats.ttest_ind_from_stats(10, 0, 10, 11, 1, 10).pvalue, rel=1e-9)
