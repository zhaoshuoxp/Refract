"""Transform, Normalize, Remove baseline, Transpose, frequencies, survival tables and multiple t tests:
edge cases, the rules where Refract differs from Prism on purpose, and the dialog's options."""

import math

import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, frequency
from refract.stats import inputs as INP
from refract.stats import multiple_t as MT
from refract.stats import survival as SV
from refract.stats import transforms as TR


def _t(*sets, x=None, rows=None, **more):
    return {"title": "T", "x": x, "rows": rows, "sets": [{"title": chr(65 + i), "subs": s} for i, s in enumerate(sets)], **more}


def _y(f, k=1.0, **more):
    return {"calc": {"transformType": "STANDARD", "standardFunction": {
        "xTransform": {"enabled": False}, "yTransform": {"enabled": True, "function": f, "k": k, "kSameForAll": True}, **more}}}


def _user(definition, var="Y", **parameters):
    return {"calc": {"transformType": f"USER_DEFINED_{var}", f"userDefined{var}Function": {
        "name": "f", "definition": definition, "parameters": parameters}}}


# ---------------------------------------------------------------- transform
def test_rank_pools_the_replicates_and_shares_ties():
    out = TR.transform(_y("RANK(Y)"), _t([[3.0, 1.0, None], [1.0, 7.0, 9.0]]))
    assert out["sets"][0]["subs"] == [[3.0, 1.5, None], [1.5, 4.0, 5.0]]


def test_zscore_uses_mean_and_sd_and_needs_spread():
    z = TR.transform(_y("ZSCORE(Y)"), _t([[1.0, 2.0, 3.0]]))["sets"][0]["subs"][0]
    assert z == pytest.approx([-1.0, 0.0, 1.0])
    assert TR.transform(_y("ZSCORE(Y)"), _t([[4.0, None]]))["sets"][0]["subs"] == [[None, None]]


def test_values_outside_a_functions_range_are_blank():
    for f in ("LOG10(Y)", "SQRT(Y)", "LN(Y)", "1/Y", "ARCSIN(Y)", "LOGIT(Y)"):
        cell = TR.transform(_y(f), _t([[-2.0 if f != "1/Y" else 0.0, None, 0.5]]))["sets"][0]["subs"][0]
        assert cell[:2] == [None, None] and isinstance(cell[2], float), f


def test_limits_stay_in_order_when_the_function_falls():
    t = _t([[2.0]], entry="y_high_low")
    t["sets"][0]["errors"] = [[4.0], [1.0]]  # upper, lower
    out = TR.transform(_y("1/Y", handleSDAs="CONVERT_TO_CI"), t)
    # distances from the mean: up to 1 / 1, down to 1 / 4
    assert out["format"] == "y_plus_minus" and [q[0] for q in out["sets"][0]["subs"]] == [0.5, 0.5, 0.25]


def test_replicates_are_averaged_only_where_y_is_transformed():
    t = _t([[1.0, 2.0], [3.0, 6.0]], x=[10.0, 100.0])
    p = _y("LOG10(Y)")
    p["data"] = {"handleReplicatesAs": "AVERAGE"}
    assert TR.transform(p, t)["sets"][0]["subs"] == [[pytest.approx(math.log10(2)), pytest.approx(math.log10(4))]]
    sf = p["calc"]["standardFunction"]
    sf["yTransform"]["enabled"], sf["xTransform"] = False, {"enabled": True, "function": "LOG10(X)", "k": 1.0}
    out = TR.transform(p, t)
    assert out["x"] == [1.0, 2.0] and out["sets"][0]["subs"] == [[1.0, 2.0], [3.0, 6.0]]


def test_interchange_stacks_the_data_sets():
    p = _y("Y*K", interchangeXY=True)
    p["calc"]["standardFunction"]["yTransform"]["enabled"] = False
    out = TR.transform(p, _t([[5.0, 6.0]], [[7.0, 8.0]], x=[1.0, 2.0]))
    assert out["x"] == [5.0, 6.0, 7.0, 8.0]
    assert [s["subs"] for s in out["sets"]] == [[[1.0, 2.0, None, None]], [[None, None, 1.0, 2.0]]]
    with pytest.raises(ValueError, match="X values"):
        TR.transform(p, _t([[5.0]]))


def test_a_function_of_ones_own():
    t = _t([[1.0, 2.0, None]], [[3.0, 4.0, 5.0]], x=[10.0, 20.0, 30.0])
    out = TR.transform(_user("Z=A*Y ; twice\nY=Z+X", A=2.0), t)
    assert out["sets"][0]["subs"] == [[12.0, 24.0, None]] and out["sets"][1]["subs"] == [[16.0, 28.0, 40.0]]
    out = TR.transform(_user("<A>Y=Y+1\n<~A>Y=Y-1"), t)
    assert out["sets"][0]["subs"][0][0] == 2.0 and out["sets"][1]["subs"][0][0] == 2.0
    assert TR.transform(_user("X=2*X", "X"), t)["x"] == [20.0, 40.0, 60.0]
    for bad in ("", "Y=Q*Y", "Y=foo(Y)", "Y=(Y"):
        with pytest.raises(ValueError):
            TR.transform(_user(bad), t)


# ---------------------------------------------------------------- normalize
def _norm(zero, hundred, out=False):
    return {"calc": {"value_0": {"defineAs": zero, "removeFromResults": out},
                     "value_100": {"defineAs": hundred, "removeFromResults": out}}, "options": {"reportResultsAs": "PERCENTAGES"}}


def test_first_and_last_follow_the_direction_of_the_data():
    up = TR.normalize(_norm("FIRST", "LAST"), _t([[1.0, 2.0, 3.0]]))["sets"][0]["subs"][0]
    down = TR.normalize(_norm("FIRST", "LAST"), _t([[3.0, 2.0, 1.0]]))["sets"][0]["subs"][0]
    assert up == [0.0, 50.0, 100.0] and down == [100.0, 50.0, 0.0]


def test_normalize_leaves_out_the_defining_rows_and_keeps_constant_data():
    t = _t([[None, 1.0, 2.0, 3.0]])
    assert TR.normalize(_norm("FIRST", "LAST", True), t)["sets"][0]["subs"] == [[None, None, 50.0, None]]
    assert TR.normalize(_norm("SMALLEST", "LARGEST", True), t)["sets"][0]["subs"] == [[None, 0.0, 50.0, 100.0]]
    assert TR.normalize(_norm("SMALLEST", "LARGEST"), _t([[4.0, 4.0]]))["sets"][0]["subs"] == [[4.0, 4.0]]
    assert TR.normalize(_norm("FIRST", "LAST"), _t([[None, None]]))["sets"][0]["subs"] == [[None, None]]


# ---------------------------------------------------------------- baseline, transpose
def test_baseline_of_several_rows():
    p = {"data": {"baselineType": "BASELINE_ROW", "treatSubcolumnsAs": "REPLICATES",
                  "rowBaseline": {"type": "MEAN_OF_FIRST_AND_LAST_ROWS", "firstRowsMeanCount": 1, "lastRowsMeanCount": 1}},
         "calc": {"expression": "DIFFERENCE"}, "options": {"removeBaselineFromResults": True}}
    out = TR.remove_baseline(p, _t([[1.0, 7.0, 3.0]], rows=["a", "b", "c"]))
    assert out["sets"][0]["subs"] == [[None, 5.0]] and out["rows"] == ["", "b"]
    p["data"]["rowBaseline"].update(firstRowsMeanCount=0, lastRowsMeanCount=0)
    with pytest.raises(ValueError, match="at least one row"):
        TR.remove_baseline(p, _t([[1.0, 7.0, 3.0]]))


def test_transpose_keeps_entered_errors():
    t = _t([[1.0, 2.0]], [[3.0, 4.0]], rows=["r", "s"], entry="y_sd_n")
    for s in t["sets"]:
        s["errors"] = [[0.1, 0.2], [5.0, 6.0]]
    out = TR.transpose({"calc": {"transposedTable": {"type": "GROUPED_TABLE", "columnTitles": "ROW_TITLES_OF_ORIGINAL_TABLE"}}}, t)
    assert out["format"] == "y_sd_n" and out["rows"] == ["A", "B"]
    assert out["sets"][1] == {"title": "s", "subs": [[2.0, 4.0], [0.2, 0.2], [6.0, 6.0]]}


# ---------------------------------------------------------------- frequency
def test_a_frequency_summary_describes_the_binned_values():
    p = {"calc": {"distributionType": "FREQUENCY", "binWidth": {"type": "CUSTOM_BINS", "value": 1.0},
                  "binCenterFirst": {"isAuto": False, "value": 1.0}, "binCenterLast": {"isAuto": False, "value": 3.0}}}
    v = frequency.frequency(p, [[1.0, 2.0, 3.0, 50.0]], ["A"])["results"]["samples"]["col0"]["value"]
    assert v["binsSummary"] == {"binnedValuesCount": 3, "excludedValuesCount": 1} and v["dataSummary"]["mean"] == 2.0


def test_cumulative_counts_without_bins_leave_the_other_sets_blank():
    p = {"calc": {"distributionType": "CUMULATIVE_FREQUENCY", "binWidth": {"type": "NO_BINS"}}}
    out = frequency.frequency(p, [[1.0, 1.0, 2.0], [5.0]], ["A", "B"])["table"]
    assert out["x"] == [1.0, 2.0, 5.0] and out["sets"] == [[2, 3, None], [None, None, 1]]


# ---------------------------------------------------------------- survival
def _surv(groups, x, **calc):
    p = {"data": {"eventCode": 1, "censorCode": 0}, "graph": {"errorBars": calc.pop("bars", "NONE")},
         "calc": {"ciLevel": 95.0, "logrankTest": True, "tabulate": "EVENT", "probabilityAs": "PERCENTAGE", **calc}}
    return SV.survival(p, x, groups, [chr(65 + i) for i in range(len(groups))])


def test_survival_tables_and_their_limits():
    out = _surv([[1, 1, 0, 1]], [1.0, 2.0, 3.0, 4.0], bars="CI", ciMethod="SYMMETRICAL")["_tables"]
    t = out["Survival proportions"]
    assert [r[:2] for r in t["rows"]] == [[0.0, 100.0], [1.0, 75.0], [2.0, 50.0], [3.0, 50.0], [4.0, 0.0]]
    for _x, s, up, down in t["rows"][1:3]:
        assert 0 <= s - down and s + up <= 100  # never beyond 0 and 100 %
    assert t["rows"][3][2:] == [None, None]  # nobody died there
    assert [r[1] for r in out["# at risk"]["rows"]] == [4.0, 4.0, 3.0, 2.0, 1.0]
    deaths = _surv([[1, 1, 0, 1]], [1.0, 2.0, 3.0, 4.0], tabulate="CENSOR", probabilityAs="FRACTION")["_tables"]
    assert [r[1] for r in deaths["Survival proportions"]["rows"]] == [0.0, 0.25, 0.5, 0.5, 1.0]


def test_the_conservative_logrank_test_is_the_sum_of_o_minus_e_squared_over_e():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    g = [[1, None, None, 1, None, None], [None, 1, None, None, 1, None], [None, None, 1, None, None, 1]]
    lr = _surv(g, x, logrankTestMethod="CONSERVATIVE")["curveComparison"]["logrankMantelCoxTest"]
    at_risk = [(2, 2, 2), (1, 2, 2), (1, 1, 2), (1, 1, 1), (0, 1, 1), (0, 0, 1)]
    e = [sum(r[i] / sum(r) for r in at_risk) for i in range(3)]
    assert lr["chiSquared"] == pytest.approx(sum((2 - q) ** 2 / q for q in e)) and lr["df"] == 2
    two = [_surv(g[:2], x, logrankTestMethod=m)["curveComparison"]["logrankMantelCoxTest"]["chiSquared"]
           for m in ("RECOMMENDED", "CONSERVATIVE")]
    assert two[0] == two[1]  # as Prism: no choice with two curves


def test_an_unknown_code_is_left_out_and_said():
    out = _surv([[1, 7, 1]], [1.0, 2.0, 3.0])
    assert "Y_NOT_VALID_CODE" in out["status"]["warning"]
    assert [r[0] for r in out["_tables"]["Survival proportions"]["rows"]] == [0.0, 1.0, 3.0]


# ---------------------------------------------------------------- multiple t tests
def test_volcano_and_logs_of_the_p_that_counts():
    a, b = [[1.0, 5.0, 2.0], [2.0, 5.0, 2.5], [3.0, 5.0, 3.5]], [[7.0, 5.0, 2.2], [8.0, 5.0, 2.4], [9.5, 5.0, 3.0]]
    p = {"test": "MULTIPLE_UNPAIRED_TWO_SAMPLE_EQUAL_SD_TESTS", "report": {"negLog10": True, "negLog2": True},
         "multipleComparisons": {"type": "STATISTICAL", "statistical": {"test": "BONFERRONI_DUNN"}}}
    out = MT.multiple_t(p, a, b, ["r", "same", "t"])
    adj = out["rows"]["row0"]["value"]["pValueAdjusted"]
    assert adj["negLog10Value"] == pytest.approx(-math.log10(adj["value"])) and adj["negLog2Value"] == pytest.approx(
        -math.log2(adj["value"]))
    assert "negLog10Value" not in out["rows"]["row0"]["value"]["unpairedEqualSDTTestModel"]["unpairedTTest"]["pValue"]
    v = out["_tables"]["Volcano Plot"]
    assert v["columns"] == ["Difference", "-log10(adjusted P value)"] and v["rows"][1] == [None, None]  # no spread: no P
    assert v["rows"][0] == [pytest.approx(2.0 - 24.5 / 3), pytest.approx(adj["negLog10Value"])]


# ---------------------------------------------------------------- the dialog's options
def _table(kind="xy", fmt="y_replicates"):
    sets = [DataSet(n, [["1", "2", "4"], ["2", "3", "5"]], uid=n) for n in "AB"]
    return DataTable("S", kind, fmt, sets, 3, 2, x=DataSet("X", [["1", "2", "3"]]) if kind == "xy" else None, sheet_uid="s0")


@pytest.mark.parametrize("key, values", [
    ("transform", {"kind": "SPECIAL", "special": "HILL", "ymax": 12.5}),
    ("transform", {"kind": "USER_DEFINED_Y", "fname": "mine", "definition": "Y=A*Y+B", "constants": "A=2, B=0.5"}),
    ("transform", {"y": "Y*K", "k": 3.0, "k_each": True, "k_list": "2, 5"}),
    ("transform", {"y": "", "x": "LOG10(X)", "swap_xy": True}),
    ("normalize", {"zero": "FIRST", "hundred": "LAST", "zero_out": True, "hundred_out": True}),
    ("baseline", {"where": "MEAN_OF_FIRST_AND_LAST_ROWS", "first_n": 2, "last_n": 0, "subs": "REPEATED_MEASURES",
                  "expr": "FRACTIONAL_DIFFERENCE", "titles": "COLUMN_TITLES"}),
    ("row_stats", {"stat": "GEOMETRIC_MEAN_WITH_CI"}),
    ("transpose", {"to": "GROUPED_TABLE", "name_by": "X_VALUES_OF_ORIGINAL_TABLE"}),
    ("smooth", {"order": "6", "neighbors": 5.0}),
    ("frequency", {"no_bins": True}),
])
def test_options_are_written_read_back_and_computed(key, values):
    choice = catalog.by_key(key)
    t = _table("column", "y_single") if key == "frequency" else _table()
    v = {**catalog.initial(choice), **values}
    content = catalog.build(choice, v, t, [0, 1])
    back = catalog.options_of(choice, content)
    assert {k: back[k] for k in values} == values
    assert catalog.build(choice, {**v, **back}, t, [0, 1]) == content
    INP.run(choice.analysis_class, content, t, [0, 1])
