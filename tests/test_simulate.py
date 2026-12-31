"""Generated curves and simulated data: the numbers against Prism 11.1's (docs/experiments.md, E-sim), the
dialogs, and sheets of this kind that Prism made (written here as Prism writes them)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats as SS

from refract.formats import analysis_writer as AW
from refract.formats import bundle as B
from refract.formats.bundle_builder import BundleBuilder, DataSet, TableSpec, set_seed
from refract.stats import equations as EQ
from refract.stats import inputs as INP
from refract.stats import simulate as SIM
from refract.stats.equation import EquationError, parameter_names

EXPO = {"name": "Expo", "definition": "Y=A*exp(-B*X)\r\n", "tip": "", "description": "", "parameters": ["A", "B"],
        "intermediateVariables": [], "defaultMinCurveX": "MIN_X", "defaultConstraints": {}, "transforms": [],
        "initialValueRules": {p: {"value": "undefined", "rule": "VALUE"} for p in "AB"}}


def curve(types=("FUNCTION",), low=0.0, high=4.0, n=21, start="undefined", prefix="", titles=("", "")):
    return {"calc": {"xValues": {"min": low, "max": high, "pointCount": n}, "yValues": {
        "curveTypes": list(types), "model": {"equation": EXPO, "y0Value": start, "curveTitlePrefix": prefix, "curveInfo": [
            {"title": titles[0], "parameters": {"A": 3.0, "B": 0.5}},
            {"title": titles[1], "parameters": {"A": 3.0, "B": 2.0}}]}}}}


def columns(kind, means=(5.0, 20.0), n=4000, sd=0.1, outliers=None, seed=1, **more):
    error = {"type": kind, **{k: {"sd": sd} for k in ("gaussianAbsolute", "gaussianRelative", "cauchy")},
             "tDistribution": {"sd": sd, "df": 4.0}, "doubleGaussian": {"sd1": sd, "sd2": 5 * sd, "percent": 30.0},
             "binomial": {"valueAs": "FRACTIONS", "n": 20}}
    for k, v in more.items():
        error[k] = {**error.get(k, {}), **v}
    info = [{"columnTitle": chr(97 + i % 26), "numberOfRows": n, "columnMean": m} for i, m in enumerate(means)]
    return {"calc": {"yValues": {"columnMeansFromGaussianDistribution": False, "gaussianMean": "undefined",
                                 "gaussianSD": "undefined", "model": {"dataSetCount": len(means), "dataSetInfo": info}},
                     "error": error, "outliers": outliers or {"enabled": False}, "randomSeed": seed,
                     "randomSeedType": "CUSTOM"}}


def values(content, i=0):
    rows = INP.run("SIMULATE_COLUMN_DATA", content, None)["_tables"]["Simulated data"]["rows"]
    return np.array([r[i] for r in rows if r[i] is not None])


# ------------------------------------------------------------------ curves
def test_curves_slopes_curvature_and_areas_are_prisms():
    out = INP.run("PLOT_FUNCTION", curve(["INTEGRAL", "FUNCTION", "FIRST_DERIVATIVE", "SECOND_DERIVATIVE"], start=5.0), None)
    t = out["_tables"]
    assert list(t) == ["Function", "First derivative", "Second derivative", "Integral"]  # Prism's sheets, in its order
    for name, first, second in (("Function", [3, 2.7145, 2.4562], [3, 2.011, 1.348]),  # Prism 11.1's values (5 digits)
                                ("Integral", [5, 5.571, 6.0876], [5, 5.4945, 5.826])):
        assert [r[1] for r in t[name]["rows"][:3]] == pytest.approx(first, rel=1e-4)
        assert [r[2] for r in t[name]["rows"][:3]] == pytest.approx(second, rel=1e-4)
    fine = INP.run("PLOT_FUNCTION", curve(["FIRST_DERIVATIVE", "SECOND_DERIVATIVE"], n=150), None)["_tables"]
    assert [r[2] for r in fine["First derivative"]["rows"][:3]] == pytest.approx([-6, -5.6863, -5.3891], rel=1e-4)
    assert [r[2] for r in fine["Second derivative"]["rows"][:3]] == pytest.approx([12, 11.373, 10.778], rel=1e-4)
    assert fine["First derivative"]["rows"][1][0] == pytest.approx(0.026846, rel=1e-4)


def test_the_integral_starts_at_the_smallest_x_and_stays_empty_without_a_starting_y():
    t = INP.run("PLOT_FUNCTION", curve(["INTEGRAL"], low=-1.0, start=0.0), None)["_tables"]["Integral"]
    assert [r[1] for r in t["rows"][:3]] == pytest.approx([0, 1.1624, 2.1882], rel=1e-4)  # Prism 11.1
    t = INP.run("PLOT_FUNCTION", curve(["INTEGRAL"]), None)["_tables"]["Integral"]
    assert all(r[1] is None for r in t["rows"])


def test_curve_titles():
    assert SIM.curve_titles(curve(titles=("one", ""))["calc"]["yValues"]["model"]) == ["one", ""]
    assert SIM.curve_titles(curve(prefix="B")["calc"]["yValues"]["model"]) == ["B = 0.5", "B = 2"]
    assert SIM.curve_titles(curve(prefix="Curve ", titles=("one", ""))["calc"]["yValues"]["model"]) == ["A = 3", "A = 3"]


def test_an_equation_with_steps_and_one_undefined_somewhere():
    c = SIM.Curve({"definition": "Y=if(X>2, A*(X-2), 0)", "parameters": ["A"]}, {"A": 3.0}, 10.0)
    x = np.array([0.0, 1.0, 4.0, 5.0])
    assert c.slope(x) == pytest.approx([0, 0, 3, 3], abs=1e-6)
    assert c.curvature(x) == pytest.approx([0, 0, 0, 0], abs=1e-3)
    content = curve(["FUNCTION", "FIRST_DERIVATIVE"], low=-1.0, high=1.0, n=3)
    content["calc"]["yValues"]["model"]["equation"] = {**EXPO, "definition": "Y=A+B*log(X)"}
    t = INP.run("PLOT_FUNCTION", content, None)["_tables"]
    assert [r[1] for r in t["Function"]["rows"]] == [None, None, 3.0]
    slopes = [r[1] for r in t["First derivative"]["rows"]]
    assert slopes[0] is None and slopes[2] == pytest.approx(0.5 / math.log(10))


@pytest.mark.parametrize(("change", "says"), [
    ({"max": -1.0}, "greater than"), ({"pointCount": 1}, "number of points"), ({"min": "undefined"}, "smallest X")])
def test_curve_settings_that_cannot_be_used(change, says):
    c = curve()
    c["calc"]["xValues"].update(change)
    with pytest.raises(ValueError, match=says):
        INP.run("PLOT_FUNCTION", c, None)


def test_the_parameters_of_a_typed_equation():
    assert parameter_names("K=ln(2)/HalfLife\nY=Plateau+(Y0-Plateau)*exp(-K*X)") == ["HalfLife", "Plateau", "Y0"]
    assert parameter_names("Y=a*X+A") == ["a"]  # names are the same in capitals
    for bad in ("", "Y", "Y=", "Z=X", "Y=a*(X", "Y=a b", "Y=Y+X", "X=2\nY=X"):
        with pytest.raises(EquationError):
            parameter_names(bad)
    for e in EQ.EQUATIONS.values():
        assert sorted(parameter_names(e["definition"])) == sorted(e["parameters"])


# --------------------------------------------------------------- simulation
def test_scatter_is_as_wide_as_prisms():
    assert values(columns("GAUSSIAN_ABSOLUTE")).std() == pytest.approx(0.1, rel=0.05)
    assert values(columns("GAUSSIAN_RELATIVE"), 1).std() == pytest.approx(0.02, rel=0.05)  # 0.1 % of 20; Prism 0.0200
    assert values(columns("DOUBLE_GAUSSIAN")).std() == pytest.approx(0.4225, rel=0.08)  # Prism 11.1: 0.4225, 0.4222
    t = values(columns("T", n=50000)) - 5
    assert np.quantile(np.abs(t), 0.5) / SS.t.ppf(0.75, 4) == pytest.approx(0.0996, rel=0.03)  # Prism: 0.0996
    c = values(columns("CAUCHY", n=50000)) - 5
    assert np.quantile(np.abs(c), 0.5) == pytest.approx(0.0543, rel=0.03)  # Prism: 0.0543
    assert (values(columns("NO_ERROR")) == 5).all()


def test_counts():
    b = values(columns("BINOMIAL", means=(0.3, 0.6)))
    assert b.mean() == pytest.approx(6, rel=0.03) and (b == b.round()).all() and b.max() <= 20
    p = values(columns("BINOMIAL", means=(30.0,), binomial={"valueAs": "PERCENTAGES"}))
    assert p.mean() == pytest.approx(6, rel=0.03)
    assert values(columns("POISSON", means=(3.0,))).var() == pytest.approx(3, rel=0.1)
    with pytest.raises(ValueError, match="from 0 to 1"):
        values(columns("BINOMIAL"))
    with pytest.raises(ValueError, match="not negative"):
        values(columns("POISSON", means=(-1.0,)))


def test_outliers_take_the_place_of_that_many_values_in_each_data_set():
    c = columns("GAUSSIAN_ABSOLUTE", n=50, outliers={"enabled": True, "count": 7, "errorRangeLower": 5.0, "errorRangeUpper": 9.0})
    for i, m in enumerate((5, 20)):
        d = np.abs(values(c, i) - m)
        assert (d > 1).sum() == 7 and d[d > 1].min() >= 5 and d.max() <= 9


def test_the_same_seed_gives_the_same_values():
    assert (values(columns("T")) == values(columns("T"))).all()
    assert (values(columns("T")) != values(columns("T", seed=2))).any()


def test_random_means():
    c = columns("NO_ERROR", means=(0.0,) * 400, n=1)
    c["calc"]["yValues"].update(columnMeansFromGaussianDistribution=True, gaussianMean=50.0, gaussianSD=3.0)
    row = INP.run("SIMULATE_COLUMN_DATA", c, None)["_tables"]["Simulated data"]["rows"][0]
    assert np.mean(row) == pytest.approx(50, abs=0.8) and np.std(row) == pytest.approx(3, rel=0.15)


def test_the_settings_sheet_reads_as_prisms():
    t = INP.run("SIMULATE_COLUMN_DATA", columns("DOUBLE_GAUSSIAN", means=(0.5,), n=6), None)["_tables"]["Parameters"]
    assert t["row_titles"] == ["Simulate", "", "Random Scatter", "  %SD1", "  SD1", "  SD2", "", "Column", "  Mean", "  N", "",
                               "Outliers"]
    assert [r[0] for r in t["rows"]] == ["Column Data", "", "Double Gaussian", "30%", "0.1", "0.5", "", "", "0.5", "6", "", "No"]


def study(approach, **shares):
    rows, cols = {"titleRow1": "Exposed", "titleRow2": "Not"}, {"titleColumnA": "Ill", "titleColumnB": "Well"}
    for k, v in shares.items():
        (cols if "ColumnARow" in k or k == "fractionColumnA" else rows)[k] = v
    side = "rowsRiskFactor" if approach in ("CROSS_SECTIONAL", "PROSPECTIVE") else "rowsTreatment"
    return {"calc": {"experimentalDesign": {"sampleSize": 20000, "approach": approach},
                     SIM.APPROACHES[approach]: {side: rows, "columnsOutcome": cols}, "randomSeed": 3, "randomSeedType": "CUSTOM"}}


CASES = {"fractionColumnA": 0.6, "probabilityRow1ColumnA": 70.0, "probabilityRow1ColumnB": 20.0}


def test_contingency_designs():
    """Probabilities are percentages, fractions are fractions (Prism 11.1)."""
    p = {"probabilityColumnARow1": 80.0, "probabilityColumnARow2": 25.0}

    def table(c):
        return np.array(INP.run("SIMULATE_CONTINGENCY_TABLE", c, None)["_tables"]["Simulated data"]["rows"])
    t = table(study("PROSPECTIVE", fractionRow1=0.4, **p))
    assert t.sum(axis=1).tolist() == [8000, 12000] and t[0, 0] / 8000 == pytest.approx(0.8, abs=0.02)
    assert t[1, 0] / 12000 == pytest.approx(0.25, abs=0.02)
    t = table(study("CROSS_SECTIONAL", probabilityRow1=30.0, **p))
    assert t.sum() == 20000 and t[0].sum() / 20000 == pytest.approx(0.3, abs=0.02) and t[0].sum() != 6000
    t = table(study("RETROSPECTIVE", **CASES))
    assert t.sum(axis=0).tolist() == [12000, 8000] and t[0, 0] / 12000 == pytest.approx(0.7, abs=0.02)
    with pytest.raises(ValueError, match="is not set"):
        table(study("EXPERIMENTAL", fractionRow1=0.5))


# ------------------------------------------------------------- the window
def made_file(tmp_path, *analyses):
    set_seed("simulate")
    b = BundleBuilder(full_ui=True)
    b.add_info()
    b.add_table(TableSpec("Data 1", "column", datasets=[DataSet("a", [[1.0, 2.0, 3.0]])]))
    arc = b.build()
    for cls, content in analyses:
        AW.add_analysis(arc, cls, content, None, title=cls.title())
    p = tmp_path / "made.prism"
    arc.save(str(p))
    return p, arc


@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("REFRACT_SETTINGS", str(tmp_path / "s.ini"))
    from refract.render.qt import ensure_app

    ensure_app()
    from refract.ui.main_window import MainWindow

    w = MainWindow()
    monkeypatch.setattr(w, "maybe_save", lambda: True)
    yield w
    w.close()


def test_written_as_prism_writes_them(tmp_path):
    _p, arc = made_file(tmp_path, ("PLOT_FUNCTION", curve()))
    uid = B.get_json(arc, "document.json")["sheets"]["analyses"][0]
    s = B.get_json(arc, f"analyses/{uid}/sheet.json")
    assert s["inputSheets"] == s["inputDataSets"] == [] and s["isAllDataAnalyzed"] is False


def test_generate_a_curve(window):
    from refract.ui.generate import CurveDialog

    d = CurveDialog("Dose", parent=window)
    d.curves.equation.setCurrentIndex(d.curves.equation.findData("log_4p"))
    assert (d.low.value(), d.high.value()) == (-9, -3)
    d.curves.add_curve()
    d.curves.table.cellWidget(1, 3).setValue(-5)
    d.kinds["FIRST_DERIVATIVE"].setChecked(True)
    d.accept()
    assert d.settings()["calc"]["yValues"]["model"]["equation"] == EQ.EQUATIONS["log_4p"]
    window._add_made(d.tables(), "xy_line")
    p = window.doc.project
    assert [t.title for t in p.tables] == ["Dose", "Dose: First derivative"] and len(p.native_graphs) == 2
    assert p.tables[0].n_rows == 150 and p.tables[0].values(1)[0] == pytest.approx(100 / (1 + 10 ** 4))
    assert {g.style for g in p.native_graphs} == {"xy_line"}
    window.doc.undo.undo()
    assert not p.tables and not p.native_graphs  # one step


def test_a_typed_equation_keeps_what_was_entered_for_the_parameters_that_stay(window):
    from refract.ui.generate import CurveTable

    c = CurveTable()
    c.text.setPlainText("Y=Slope*X")
    c.table.cellWidget(0, 1).setValue(7)
    c.text.setPlainText("Y=Slope*X +")  # while typing
    assert "cannot be read" in c.problem.text()
    c.text.setPlainText("Y=Slope*X + Off")
    assert c.names == ["Slope", "Off"] and c.curves()[0]["parameters"] == {"Slope": 7, "Off": 1}
    assert c.equation.currentData() == "" and c.model_equation()["parameters"] == ["Slope", "Off"]


def test_settings_that_give_no_table_are_explained_and_the_dialog_stays(window, monkeypatch):
    from refract.ui import generate as G

    said = []
    monkeypatch.setattr(G.QMessageBox, "warning", lambda *a: said.append(a[2]))
    d = G.SimulateDialog(parent=window)
    d.scatter.setCurrentIndex(d.scatter.findData("BINOMIAL"))
    d.accept()
    assert said == ["Binomial scatter needs means that are probabilities: from 0 to 1."] and not d.result()
    c = G.CurveDialog(parent=window)
    c.kinds["FUNCTION"].setChecked(False)
    c.accept()
    assert "at least one curve" in said[-1] and not c.result()


@pytest.mark.parametrize(("kind", "analysis"), [("column", "t_test"), ("xy", "correlation"), ("contingency", "contingency")])
def test_simulated_tables_can_be_analysed_and_saved(window, tmp_path, kind, analysis):
    from refract.ui.document import Document
    from refract.ui.generate import SimulateDialog

    d = SimulateDialog("Sim", parent=window)
    d.kind.setCurrentIndex(d.kind.findData(kind))
    d.accept()
    window._add_made(d.tables(), None)
    t = window.doc.project.tables[0]
    assert t.kind == kind and all(v is not None for v in t.values(0))
    a = window.analyze(t, analysis)
    assert "error" not in window.doc.results(a)
    p = tmp_path / "out.prism"
    window.doc.save(str(p))
    again = Document.open(str(p)).project.tables[0]
    assert [x.subcolumns for x in again.datasets] == [x.subcolumns for x in t.datasets]


def test_simulating_again_draws_new_numbers_unless_a_series_is_chosen(window):
    from refract.ui.generate import SimulateDialog

    d = SimulateDialog(parent=window)
    d.accept()
    one = d.tables()[0].datasets[0].subcolumns
    d.accept()
    assert d.tables()[0].datasets[0].subcolumns != one
    d.again.setChecked(False)
    d.accept()
    two = d.tables()[0].datasets[0].subcolumns
    d.accept()
    assert d.tables()[0].datasets[0].subcolumns == two


def _plain(c):
    """A sheet's settings without the random series and the blocks of the choices not made."""
    calc = c["calc"]
    return {k: calc[k] for k in ("xValues", "yValues", "experimentalDesign", "retrospectiveApproach") if k in calc}


def test_changing_the_settings_of_a_stored_sheet(window, tmp_path):
    from refract.ui import generate as G
    from refract.ui.document import Document
    from refract.ui.views import ResultView

    p, _arc = made_file(tmp_path, ("PLOT_FUNCTION", curve()), ("SIMULATE_COLUMN_DATA", columns("T", n=5)),
                        ("SIMULATE_CONTINGENCY_TABLE", study("RETROSPECTIVE", **CASES)))
    window.open_path(str(p))
    doc = window.doc
    for a, sheet in zip(doc.project.analyses, ("Function", "Simulated data", "Simulated data"), strict=True):
        v = ResultView(doc, a)
        assert sheet in v.tab_names() and v.params_button.isEnabled()
        assert not any(n.startswith("Compare") for n in v.tab_names())
        d = G.change_dialog(a.analysis_class, a.parameters["content"], window)
        d.accept()
        assert _plain(G.changed_content(d)) == _plain(a.parameters["content"])  # accepting what is shown changes no setting
    a = doc.project.analyses[0]
    new = G.change_dialog("PLOT_FUNCTION", a.parameters["content"], window)
    new.points.setValue(7)
    new.accept()
    doc.set_content(a, G.changed_content(new))
    assert len(doc.results(a)["_tables"]["Function"]["rows"]) == 7
    doc.save(str(tmp_path / "changed.prism"))
    b = Document.open(str(tmp_path / "changed.prism")).project.analyses[0]
    assert b.parameters["content"]["calc"]["xValues"]["pointCount"] == 7
    doc.undo.undo()
    assert len(doc.results(a)["_tables"]["Function"]["rows"]) == 21
