"""Curve fits: what the dialog offers reaches the results and their page, unusual data, typing and editing
equations. Synthetic data; the values against Prism are in test_curve_fits.py."""

from __future__ import annotations

import copy
import math
import os

import numpy as np
import pytest

from refract.stats import catalog as C
from refract.stats import equations as EQ
from refract.stats import inputs, report, result_views
from tests.test_options import CURVES, run, values, xy

X = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0]
DECAY = [82.0, 71.5, 49.0, 36.5, 24.0, 13.5, 8.2, 4.1]
WEIGHTS = ["1/Y", "1/Y^2", "1/Y^K", "1/X", "1/X^2"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    from refract.render import qt

    return qt.ensure_app()


def model(results, d=0):
    return results["models"][f"col{d}"]["value"]


def table(x, *ys):
    return xy(x, *[[["" if v is None else v for v in y]] for y in ys])


def estimates(m):
    return {k: v.get("estimate") for k, v in m["parameters"].items()}


# ------------------------------------------------------------------------ weights
@pytest.mark.parametrize("weights", WEIGHTS)
def test_a_weighted_line_solves_the_weighted_normal_equations(weights):
    r, _ = run("nonlinear", table(X, DECAY), equation="line", weights=weights, **({"weight_k": 1.5} if weights == "1/Y^K" else {}))
    m = model(r)
    b = [m["parameters"][n]["estimate"] for n in ("YIntercept", "Slope")]
    x, y = np.array(X), np.array(DECAY)
    curve = np.abs(b[0] + b[1] * x)
    w = {"1/Y": 1 / curve, "1/Y^2": curve ** -2, "1/Y^K": curve ** -1.5, "1/X": 1 / x, "1/X^2": x ** -2}[weights]
    A = np.column_stack([np.ones_like(x), x])
    assert b == pytest.approx(np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y)), rel=1e-7)
    ss = float(np.sum(w * (y - A @ b) ** 2))
    g = m["goodnessOfFit"]
    assert g["ssWeighted"] == pytest.approx(ss, rel=1e-8) and g["syx"] == pytest.approx(math.sqrt(ss / 6), rel=1e-8)
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ (w[:, None] * A))) * ss / 6)
    assert [m["parameters"][n]["se"] for n in ("YIntercept", "Slope")] == pytest.approx(se, rel=1e-7)


def test_weights_need_what_they_divide_by():
    zero = table([0.0, *X[1:]], DECAY)
    r, p = run("nonlinear", zero, equation="line", weights="1/X")
    assert model(r)["status"] == "WEIGHTING_IMPOSSIBLE"
    assert "weight" in report.text(report.build(r, p)).lower()
    r, _ = run("nonlinear", zero, equation="line", weights="1/SD^2")
    assert model(r)["status"] == "WEIGHTING_IMPOSSIBLE"  # single values have no SD
    r, _ = run("nonlinear", table(X, [0.0, *DECAY[1:]]), equation="decay", weights="1/Y^2")
    assert model(r)["status"] in ("COMPLETED", "WEIGHTING_IMPOSSIBLE", "AMBIGUOUS")


def test_weights_do_not_touch_robust_and_drawn_only_fits():
    for method in ("ROBUST", "DO_NOT_FIT"):
        a, _ = run("nonlinear", table(X, DECAY), equation="decay", robust=method)
        b, _ = run("nonlinear", table(X, DECAY), equation="decay", robust=method, weights="1/Y^2")
        assert estimates(model(a)) == pytest.approx(estimates(model(b)))


# ------------------------------------------------------------------------ methods
def test_poisson_regression_of_counts():
    counts = [9.0, 12.0, 15.0, 22.0, 24.0, 37.0, 44.0, 52.0]
    r, p = run("nonlinear", table(X, counts), equation="line", robust="POISSON")
    b = estimates(model(r))
    mu = b["YIntercept"] + b["Slope"] * np.array(X)
    score = np.array(counts) / mu - 1  # the derivative of the log-likelihood is zero at the best fit
    assert abs(score.sum()) < 1e-5 and abs((score * X).sum()) < 1e-5
    assert "Deviance" in report.text(report.build(r, p))
    r, p = run("nonlinear", table(X, DECAY), equation="line", robust="POISSON")
    assert r == {"status": {"error": "INVALID_DATA_POISSON", "warning": []}}
    assert "counts" in report.text(report.build(r, p))


def test_do_not_fit_draws_the_curve_of_the_initial_values():
    t = table(X, DECAY)
    r, p = run("nonlinear", t, equation="decay", robust="DO_NOT_FIT",
               initial={"Y0": {0: 90.0}, "Plateau": {0: 0.0}, "K": {0: 0.25}})
    m = model(r)
    assert {k: v for k, v in estimates(m).items() if k in ("Y0", "Plateau", "K")} == {"Y0": 90.0, "Plateau": 0.0, "K": 0.25}
    assert "se" not in m["parameters"]["K"] and "Not fitted" in report.text(report.build(r, p))
    curve = result_views.compute("NONLINEAR_REGRESSION", "Curve", p, t, [0], r, True, 1)
    x, y = np.array(curve["x"], float), np.array(curve["sets"][0][1][0], float)
    assert y == pytest.approx(90 * np.exp(-0.25 * x))


def test_initial_values_and_shared_parameters_with_weights_and_outliers():
    second = [v * 0.6 + (30 if i == 4 else 0) for i, v in enumerate(DECAY)]
    t = table(X, DECAY, second)
    r, _ = run("nonlinear", t, equation="decay", constraints={"K": ["SHARE", 0.0], "Plateau": ["CONST", 0.0]},
               weights="1/Y^2", outliers="ELIMINATE")
    shared = next(iter(r["models"].values()))["value"]["parameters"]["K"]["shared"]["estimate"]
    assert shared == pytest.approx(0.31, abs=0.03)
    found = {k: v["value"] for k, v in r["outliers"].items()}
    assert sum(len(next((x for x in v.values() if isinstance(x, list)), [])) for v in found.values()) == 1
    r, _ = run("nonlinear", t, equation="decay", cmp="SHARED_PARAMETERS", cmp_params=["K"], weights="1/Y", outliers="ELIMINATE")
    assert r["modelComparison"]["global"]["value"]["fTest"]["status"] == "CALCULATED"


# ------------------------------------------------------------------------ diagnostics, flags, summary
def test_every_diagnostic_is_computed_and_shown():
    on = ["adjR2", "rmse", "aicc", "normalityTestDP", "normalityTestAD", "normalityTestSW", "normalityTestKS", "homoscedasticityTest",
          "runsTest", "replicatesTest", "parCovariance", "parDependency", "parSkewness"]
    x = list(np.linspace(-9, -4, 11))
    y = [[2 + 95 / (1 + 10 ** (-6.4 - v)) + e for v, e in zip(x, noise, strict=True)] for noise in
         ([1, -2, .5, 3, -1, 2, -3, 1, 0, -1, 2], [-1, 1, 2, -2, 1, -1, 2, 0, -2, 1, -1])]
    r, p = run("nonlinear", xy(x, y, reps=2), **dict.fromkeys(on, True))
    m = model(r)
    assert set(m["normalityTests"]) >= {"dAgostinoPearsonTest", "andersonDarlingTest", "shapiroWilkTest", "kolmogorovSmirnovTest"}
    assert all("dependency" in v for k, v in m["parameters"].items() if k in ("Top", "HillSlope"))
    text = report.text(report.build(r, p))
    for word in ("D'Agostino", "Anderson-Darling", "Shapiro-Wilk", "Kolmogorov-Smirnov", "Dependency", "kewness", "AICc",
                 "ovariance", "eplicates test", "omoscedasticity"):
        assert word in text, word
    r, p = run("nonlinear", xy(x, y, reps=2))
    assert "Dependency" not in report.text(report.build(r, p)) and "normalityTests" not in model(r)


def test_separate_limits_have_rows_of_their_own():
    r, p = run("nonlinear", table(X, DECAY), equation="decay", ci_format="SEPARATE")
    lines = [ln.split("\t")[0].strip() for ln in report.text(report.build(r, p)).split("\n")]
    assert any("lower" in ln.lower() for ln in lines) and any("upper" in ln.lower() for ln in lines)


def test_flags():
    r, p = run("nonlinear", table(X, [5, 60, 2, 70, 8, 45, 3, 66]), equation="line", flag_r2=True, flag_r2_at=0.8)
    assert model(r)["status"] == "UNCERTAIN" and "Flagged" in report.text(report.build(r, p))
    r, _ = run("nonlinear", table(X, DECAY), equation="decay", flag_r2=True, flag_r2_at=0.8, flag_pointCount=True, flag_pointCount_at=5.0)
    assert model(r)["status"] == "COMPLETED"
    r, _ = run("nonlinear", table(X, DECAY), equation="decay", flag_pointCount=True, flag_pointCount_at=9.0)
    assert model(r)["status"] == "UNCERTAIN"


# ------------------------------------------------------------------------ unusual data
def test_missing_and_excluded_values_and_uneven_replicates():
    full, p = run("nonlinear", table(X, DECAY), equation="line", weights="1/Y")
    x2, y2 = [*X[:4], 5.0, *X[4:]], [*DECAY[:4], None, *DECAY[4:]]
    missing, _ = run("nonlinear", table(x2, y2), equation="line", weights="1/Y")
    assert estimates(model(missing)) == pytest.approx(estimates(model(full)))
    t = table(x2, [*DECAY[:4], 500.0, *DECAY[4:]])
    t.datasets[0].cell_attributes[(0, 4)] = {"EXCLUDED"}
    assert estimates(model(inputs.run("NONLINEAR_REGRESSION", p, t, [0]))) == pytest.approx(estimates(model(full)))
    reps = xy(X, [DECAY, [None if i % 2 else v + 1 for i, v in enumerate(DECAY)]], reps=2)
    for d in reps.datasets:
        d.subcolumns = [["" if v == "None" else v for v in c] for c in d.subcolumns]
    r, _ = run("nonlinear", reps, equation="decay", weights="1/Y", replicatesTest=True)
    assert r["dataSummary"]["col0"]["value"]["yValuesAnalyzed"] == 12 and model(r)["status"] == "COMPLETED"


@pytest.mark.parametrize("weights", ["NO_WEIGHTING", "1/Y", "1/X"])
def test_constant_data_and_too_few_points_do_not_break(weights):
    r, p = run("nonlinear", table(X, [7.0] * len(X)), equation="line", weights=weights)
    assert model(r)["parameters"]["YIntercept"]["estimate"] == pytest.approx(7.0)
    assert report.build(r, p)
    r, p = run("nonlinear", table(X[:3], DECAY[:3]), equation="log_4p", weights=weights)
    assert model(r)["status"] == "NOT_ENOUGH_DATA" and "fewer points" in report.text(report.build(r, p))
    r, _ = run("nonlinear", table(X, [None] * len(X)), equation="line", weights=weights)
    assert r["status"]["error"] == "INVALID_DATA"


def test_fits_the_data_do_not_determine_end_and_give_storable_numbers():
    """A curve that overflows on the way, no scatter, no degree of freedom left, as many parameters as points."""
    import json

    zero = xy(X, [[0.0] * len(X)], [[0.0] * len(X)])
    for t, o in ((zero, {"equation": "quartic", "weights": "1/Y"}), (zero, {"equation": "bind_two", "robust": "POISSON"}),
                 (zero, {"equation": "cubic", "constraints": {"B2": ["SHARE", 0.0]}, "normalityTestDP": True}),
                 (table(X[:2], [3.0, 3.0]), {"equation": "power", "robust": "POISSON"}),
                 (table(X[:3], DECAY[:3]), {"equation": "sigmoid_v"}), (table(X[:2], DECAY[:2]), {"equation": "semilog_x", "robust": "ROBUST"}),
                 (table(X[:3], DECAY[:3], [4.0, 3.0, 1.0]), {"equation": "gompertz", "constraints": {"Y0": ["SHARE", 0.0]}}),
                 (table(X[:2], DECAY[:2], [4.0, 3.0]), {"equation": "decay", "constraints": {"K": ["SHARE", 0.0]}})):
        r, p = run("nonlinear", t, **o)
        assert r["status"]["error"] == "VALID" and report.build(r, p)
        json.dumps({k: v for k, v in r.items() if k != "_tables"}, allow_nan=False)


# ------------------------------------------------------------------------ unknowns
def test_unknowns_of_a_line_lie_on_it():
    t = table([1.0, 2.0, 3.0, 4.0, 5.0, None], [2.1, 3.9, 6.2, 7.9, 10.1, 5.0])
    t.x.subcolumns[0][5] = ""
    r, _p = run("nonlinear", t, equation="line", ip=True, ip_ci=True)
    b = estimates(model(r))
    title = next(k for k in r["_tables"] if "Interpolated" in k and "X" in k)
    flat = [v for row in r["_tables"][title]["rows"] for v in row if isinstance(v, float)]
    want = (5.0 - b["YIntercept"]) / b["Slope"]
    assert any(v == pytest.approx(want, rel=1e-6) for v in flat)
    assert any(v < want - 1e-3 for v in flat) and any(want + 1e-3 < v < 5 for v in flat)  # its limits
    r2, _ = run("interpolate", t, equation="line", ip_ci=True)
    flat2 = [v for tb in r2["_tables"].values() for row in tb["rows"] for v in row if isinstance(v, float)]
    assert any(v == pytest.approx(want, rel=1e-6) for v in flat2)


# ------------------------------------------------------------------------ the dialog
def test_stored_options_survive_a_change_of_another(app):
    ch = C.by_key("nonlinear")
    first = C.build(ch, values("nonlinear", CURVES, weights="1/Y^K", weight_k=1.7, initial={"Top": {0: 90.0}},
                               constraints={"Bottom": ["CONST", 0.0]}, flag_r2=True), CURVES, [0, 1])
    v = C.options_of(ch, first)
    second = C.build(ch, {**v, "aicc": True}, CURVES, [0, 1])
    want = copy.deepcopy(first)
    want["diagnostics"]["aicc"] = True
    assert second == want


def test_dialog_of_a_curve_fit(app):
    from refract.ui.analyze import ParametersDialog

    d = ParametersDialog(C.by_key("nonlinear"), CURVES, [0, 1])
    assert not d.widgets["weight_k"].isEnabled()
    d.set_value("weights", "1/Y^K")
    assert d.widgets["weight_k"].isEnabled()
    d.set_value("robust", "ROBUST")
    d.set_value("equation", "decay")
    initial = d.widgets["initial"]
    assert [initial.item(r, 0).text() for r in range(initial.rowCount())] == EQ.EQUATIONS["decay"]["parameters"]
    initial.item(2, 2).setText("0,5")  # the third parameter of the second data set
    v = d.values()
    assert v["equation"] == "decay" and v["initial"] == {EQ.EQUATIONS["decay"]["parameters"][2]: {1: 0.5}}
    assert ParametersDialog(C.by_key("nonlinear"), CURVES, [0, 1], v).values() == v


def test_typing_an_equation(app):
    from PySide6.QtWidgets import QDialogButtonBox

    from refract.ui import equation_editor as E

    d = E.EquationDialog()
    ok = d.buttons.button(QDialogButtonBox.Ok)
    d.name.setText("Half life")
    d.definition.setPlainText("Y = A*foo(X)")
    assert not ok.isEnabled() and "foo is not a function" in d.note.text()
    d.definition.setPlainText("k = ln(2)/Half\nY = Start*exp(-k*X)")
    assert ok.isEnabled() and [d.parameters.item(r, 0).text() for r in range(2)] == ["Half", "Start"]
    d.parameters.item(0, 1).setText("2")
    d.parameters.item(1, 1).setText("80")
    box = d.parameters.cellWidget(0, 3)
    box.setCurrentIndex(box.findData("GREATER"))
    d.add_reported("Rate", "ln(2)/Half")
    e = d.equation()
    assert e["definition"] == "k = ln(2)/Half\r\nY = Start*exp(-k*X)\r\n"
    assert e["parameters"] == ["Half", "Start"] and e["intermediateVariables"] == ["k"]
    assert e["initialValueRules"]["Half"] == {"value": 2.0, "rule": "VALUE"} and e["defaultConstraints"] == {"Half": {"type": "GREATER", "value": 0.0}}
    d.add_reported("half", "2*Start")
    assert "used twice" in d.wrong()
    r, p = run("nonlinear", table(X, DECAY), equation=e)
    m = model(r)
    assert m["parameters"]["Rate"]["estimate"] == pytest.approx(math.log(2) / m["parameters"]["Half"]["estimate"])
    assert p["model"]["equation"] == e and p["model"]["constraints"]["Half"]["type"] == "GREATER"


def test_editing_an_equation_of_a_file_keeps_what_was_chosen(app):
    from refract.ui import equation_editor as E
    from refract.ui.analyze import ParametersDialog

    own = {**copy.deepcopy(EQ.EQUATIONS["decay"]), "name": "Lab decay", "tip": "ours", "definition": "Y=(Y0-Plateau)*exp(-K*X)+Plateau\r\n",
           "parameters": ["Y0", "Plateau", "K"]}
    v = {**values("nonlinear", CURVES), "equation": own, "constraints": {"Plateau": ["CONST", 0.0]}}
    d = ParametersDialog(C.by_key("nonlinear"), CURVES, [0, 1], v)
    box = d.widgets["equation"]
    assert d.value("equation") == own and "Lab decay" in box.currentText()
    again = E.EquationDialog(own)
    assert again.equation() == own  # opened and accepted: nothing changes
    again.definition.setPlainText("Y=(Y0-Plateau)*exp(-K*X)+Plateau+Drift*X")
    box.take(again.equation())
    got = d.values()
    assert got["equation"]["parameters"] == ["Y0", "Plateau", "K", "Drift"] and got["equation"]["tip"] == "ours"
    assert got["constraints"] == {"Plateau": ["CONST", 0.0]}
    assert [e["name"] for e in E.saved()] == ["Lab decay"]  # offered again in the next analysis
    later = ParametersDialog(C.by_key("nonlinear"), CURVES, [0, 1])
    assert any("Lab decay" in later.widgets["equation"].itemText(i) for i in range(later.widgets["equation"].count()))
    E.forget(E.saved()[0])
    assert E.saved() == []
    assert inputs.run("NONLINEAR_REGRESSION", C.build(C.by_key("nonlinear"), got, CURVES, [0, 1]), CURVES, [0, 1])["status"]["error"] == "VALID"
