"""The parameter dialogs' options: each one offered reaches the results, is read back from the stored
parameters, and one-tailed P values are half the two-tailed ones and named as such."""

import copy
import json

import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import catalog as C
from refract.stats import inputs, report


def column(*sets):
    return DataTable("T", "column", "y_single", [DataSet(chr(65 + i), [[str(v) for v in s]]) for i, s in enumerate(sets)],
                     max(map(len, sets)))


def xy(x, *sets, reps=1):
    """sets: per data set, a list of replicate columns."""
    return DataTable("T", "xy", "y_replicates" if reps > 1 else "y_single",
                     [DataSet(chr(65 + i), [[str(v) for v in col] for col in s]) for i, s in enumerate(sets)], len(x), reps,
                     x=DataSet("X", [[str(v) for v in x]], role="X"))


def variables(**cols):
    return DataTable("T", "multivariable", "y_single", [DataSet(k, [[str(v) for v in c]]) for k, c in cols.items()],
                     len(next(iter(cols.values()))))


A, B = [5.1, 6.2, 7.3, 5.8, 6.6, 4.9], [6.0, 7.4, 7.3, 7.9, 6.9, 6.1]  # row 3: no difference
PAIR = column(A, B)
DOSE = [-9, -8, -7, -6, -5, -4]
CURVES = xy(DOSE, [[2, 8, 30, 72, 93, 99], [4, 9, 25, 70, 98, 60]], [[3, 4, 12, 45, 80, 97], [1, 6, 15, 41, 86, 99]], reps=2)
PEAKS = xy(range(12), [[1, 2, 1, 1, 8, 9, 8, 1, 1.5, 1, 1, 1]])
DEATHS = variables(time=[5, 6, 6, 9, 10, 12, 3, 4, 7, 8, 11, 13, 2, 3, 5, 6, 7, 9], event=[1, 1, 1, 0, 1, 1] * 3,
                   group=["a"] * 6 + ["b"] * 6 + ["c"] * 6)
OUTCOME = variables(y=[0, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1], a=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                    b=[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8])
CELLS = variables(y=[1, 2, 3, 5, 6, 8, 2, 4, 3, 9, 7, 8], f=["p", "p", "q", "q", "r", "r"] * 2, g=["u"] * 6 + ["v"] * 6)


def values(key, table, **opts):
    ch = C.by_key(key)
    out = {f.key: copy.deepcopy(f.default) for f in ch.fields}
    out.update(opts)
    return out


def run(key, table, sets=None, **opts):
    ch = C.by_key(key)
    sets = list(range(len(table.datasets))) if sets is None else sets
    v = values(key, table, **opts)
    p = C.build(ch, v, table, sets)
    back = C.options_of(ch, p)
    for k, x in opts.items():
        assert back[k] == x, f"{key} {k}: stored as {back[k]!r}, not {x!r}"
    return inputs.run(ch.analysis_class, p, table, sets), p


def p_of(content):
    found = []

    def walk(x):
        if isinstance(x, dict):
            for k, y in x.items():
                if k == "pValue":
                    found.append(y["value"] if isinstance(y, dict) else y)
                walk(y)
    walk(content)
    return found[0]


@pytest.mark.parametrize("design", ["UNPAIRED_T_TEST", "WELCH_T_TEST", "PAIRED_T_TEST", "RATIO_PAIRED_T_TEST",
                                    "MANN_WHITNEY_TEST", "WILCOXON_TEST"])
def test_one_tailed_is_half_and_named(design):
    two, p2 = run("t_test", PAIR, design=design)
    one, p1 = run("t_test", PAIR, design=design, tails="P_VALUE_ONE_TAILED")
    assert p_of(one) == pytest.approx(p_of(two) / 2)
    assert "One- or two-tailed P value?\tTwo-tailed" in report.text(report.build(two, p2))
    assert "One- or two-tailed P value?\tOne-tailed" in report.text(report.build(one, p1))


def test_kolmogorov_smirnov_has_no_tails():
    two, p = run("t_test", PAIR, design="KOLMOGOROV_SMIRNOV_TEST")
    one, _ = run("t_test", PAIR, design="KOLMOGOROV_SMIRNOV_TEST", tails="P_VALUE_ONE_TAILED")
    assert p_of(one) == p_of(two)
    assert "One- or two-tailed" not in report.text(report.build(two, p))


FIT = {"equation": "log_4p"}
SHARED = {**FIT, "cmp": "SHARED_PARAMETERS", "cmp_params": ["LogEC50"]}
VALUE = {**FIT, "cmp": "CONSTRAINED_PARAMETER", "cmp_params": ["HillSlope"], "cmp_value": 1.0}


@pytest.mark.parametrize("key, table, base, option, value", [
    ("t_test", PAIR, {"swap": True}, "swap", False),
    ("t_test", PAIR, {"design": "WILCOXON_TEST"}, "pratt", True),
    ("one_sample", PAIR, {"design": "WILCOXON_SIGNED_RANK_TEST", "mu": 7.3}, "pratt", False),
    ("mv_t", variables(y=A + B, g=["a"] * 6 + ["b"] * 6), {"y": 0, "factor": 1}, "tails", "P_VALUE_ONE_TAILED"),
    ("contingency", None, {}, "tails", "P_VALUE_ONE_TAILED"),
    ("linear", CURVES, {}, "reps", "INDIVIDUAL"),
    ("linear", CURVES, {"fixed": True, "x0": -9.0}, "y0", 5.0),
    ("nonlinear", CURVES, FIT, "reps", "AVERAGE"),
    ("nonlinear", CURVES, FIT, "robust", "ROBUST"),
    ("nonlinear", CURVES, FIT, "outliers", "ELIMINATE"),
    ("nonlinear", CURVES, FIT, "ci", "WALD"),
    ("nonlinear", CURVES, FIT, "constraints", {"Bottom": ["CONST", 0.0]}),
    ("nonlinear", CURVES, FIT, "constraints", {"HillSlope": ["SHARE", 0.0]}),
    ("nonlinear", CURVES, FIT, "cmp", "TWO_MODLES"),
    ("nonlinear", CURVES, SHARED, "cmp_method", "AIC_TEST"),
    ("nonlinear", CURVES, VALUE, "cmp_method", "AIC_TEST"),
    ("nonlinear", CURVES, VALUE, "cmp_value", 2.0),
    ("auc", PEAKS, {"baseline": 1.2}, "height", 0.0),
    ("auc", PEAKS, {"baseline": 1.2, "height": 0.0}, "narrow", True),
    ("auc", PEAKS, {"baseline": 1.2, "height": 0.0, "narrow": True, "width": 2}, "width", 8),
    ("mv_survival", DEATHS, {"x": 0, "y": 1, "factor": 2}, "logrankTestForTrend", False),
    ("mv_survival", DEATHS, {"x": 0, "y": 1, "factor": 2}, "gehanBreslowWilcoxonTest", True),
    ("mv_logistic", OUTCOME, {"y": 0}, "cutoff", 0.3),
    ("mv_logistic", OUTCOME, {"y": 0}, "ci", "WALD"),
    ("mv_logistic", OUTCOME, {"y": 0}, "level", 90.0),
    ("mv_logistic", OUTCOME, {"y": 0}, "hlTest", None),
    ("mv_logistic", OUTCOME, {"y": 0}, "parMulticollinearity", None),
    ("nway", CELLS, {"y": 0}, "post", "CONTROL_VS_ALL"),
    ("nway", CELLS, {"y": 0, "post": "CONTROL_VS_ALL", "factor": 1, "level": "p", "test": "DUNNET"}, "level", "r"),
    ("nway", CELLS, {"y": 0, "post": "CONTROL_VS_ALL", "factor": 1, "level": "p", "test": "DUNNET"}, "test", "HOLM_SIDAK"),
    ("hclust", OUTCOME, {"clusters": 0.0}, "height", 2.0),
])
def test_option_changes_the_results(key, table, base, option, value):
    if table is None:
        table = DataTable("T", "contingency", "y_single", [DataSet("A", [["8", "2"]]), DataSet("B", [["3", "9"]])], 2)
    if value is None:  # the other one of a check box
        value = not values(key, table)[option]
    before, _ = run(key, table, **base)
    after, _ = run(key, table, **{**base, option: value})
    assert json.dumps(after, default=str) != json.dumps(before, default=str)


def test_grouped_control():
    t = DataTable("T", "grouped", "y_replicates",
                  [DataSet(chr(65 + i), [[str(r * r + s * (i + 1) + i * r) for r in range(3)] for s in range(3)]) for i in range(3)], 3, 3)
    for compare in ("COMPARE_COLUMNS", "COMPARE_ROWS"):
        base = {"compare": compare, "against": "CONTROL_VS_ALL", "test": "DUNNET"}
        a, _ = run("two_way", t, **base)
        b, _ = run("two_way", t, **base, **{"control" if compare == "COMPARE_COLUMNS" else "control_row": 1})
        assert json.dumps(a, default=str) != json.dumps(b, default=str)


def test_direction_of_a_difference():
    grouped = DataTable("T", "grouped", "y_replicates",
                        [DataSet("A", [["1"], ["2"], ["3"]]), DataSet("B", [["11"], ["13"], ["12"]])], 1, 3)

    def differences(x):
        if isinstance(x, dict):
            for k, y in x.items():
                if k in ("difference", "meanDifference", "meanDiff", "differenceOfMeans") and isinstance(y, int | float):
                    yield y
                yield from differences(y)
    nested = DataTable("T", "nested", "y_replicates", [DataSet("A", [["1", "2"], ["2", "4"]]), DataSet("B", [["9", "8"], ["12", "11"]])], 2, 2)
    for key, table in (("t_test", PAIR), ("multiple_t", grouped), ("nested_t", nested)):
        ch = C.by_key(key)
        first = next(k for k, label in next(f for f in ch.fields if f.key == "swap").options if label.startswith("First"))
        for value, sign in ((first, -1), (not first, 1)):  # B is the larger one
            got = list(differences(run(key, table, swap=value)[0]))
            assert got and all(d * sign > 0 for d in got), (key, value, got)


def test_dialog_keeps_small_constants(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QValidator

    from refract.render import qt
    from refract.ui.analyze import ParametersDialog

    qt.ensure_app()
    ch = C.by_key("nonlinear")
    v = values("nonlinear", CURVES, equation="log_4p", constraints={"HillSlope": ["CONST", 2.5e-9], "Top": ["LESS", 123456.789]},
               cmp="CONSTRAINED_PARAMETER", cmp_params=["Bottom"], cmp_value=1e-12)
    d = ParametersDialog(ch, CURVES, [0, 1], v)
    assert d.values()["constraints"] == v["constraints"] and d.values()["cmp_value"] == 1e-12
    box = d.widgets["cmp_value"]
    for text, want in (("3e-10", 3e-10), ("-4,5", -4.5), ("0.05", 0.05)):
        box.lineEdit().setText(text)
        box.interpretText()
        assert box.value() == want and box.text() == f"{want:.15g}"
    assert box.validate("2e-", 3)[0] == QValidator.Intermediate and box.validate("x", 1)[0] == QValidator.Invalid
    assert box.validate("nan", 3)[0] == QValidator.Invalid


def test_linear_with_replicates_as_points():
    """Values computed by Prism 11.1 from a file written by Refract (E-options-prism)."""
    r, p = run("linear", CURVES, reps="INDIVIDUAL", fixed=True, x0=-9.0, y0=2.0, runs=True)
    t = r["models"]["col0"]["value"]["replicatesTest"]
    assert t["sdReplicates"] == pytest.approx(11.474609652039003) and t["sdLackOfFit"] == pytest.approx(20.624610189153763)
    assert (t["dfNumerator"], t["dfDenominator"]) == (5, 6) and t["pValue"]["value"] == pytest.approx(0.09289223424205038)
    assert "eplicates test" in report.text(report.build(r, p))
    r, _ = run("linear", CURVES, reps="AVERAGE", runs=True)
    assert "runsTest" in r["models"]["col0"]["value"]


def test_dialog_keeps_a_method_it_does_not_offer():
    pytest.importorskip("PySide6")
    from refract.render import qt
    from refract.ui.analyze import ParametersDialog

    qt.ensure_app()
    d = ParametersDialog(C.by_key("hclust"), OUTCOME, [0, 1, 2], values("hclust", OUTCOME, distance="CANBERRA"))
    assert d.values()["distance"] == "CANBERRA" and d.widgets["distance"].currentText() == "Canberra (as in this file)"
    d.set_value("distance", "MANHATTAN")
    assert d.values()["distance"] == "MANHATTAN"
