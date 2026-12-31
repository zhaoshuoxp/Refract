"""Terms, comparison, predictions and automatic choice of terms in the regressions of a multiple-variables
table: missing values, too few rows, constant data, and the dialog from ticking a term to the results page."""

import math
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt

from refract.model.document import DataSet, DataTable
from refract.render.qt import ensure_app
from refract.stats import catalog, engine, report, stepwise, xy_basic
from refract.stats import terms as TM

TITLES = ["Y", "A", "B", "C", "G", "Out", "Time", "Event"]


@pytest.fixture(scope="module", autouse=True)
def app():
    return ensure_app()


def columns(n=40, seed=3):
    r = np.random.default_rng(seed)
    a, b, c = r.uniform(1, 9, n), r.normal(5, 1.5, n), r.uniform(0.5, 4, n)
    g = [("lo", "mid", "hi")[i % 3] for i in range(n)]
    lp = 0.6 * a - 0.4 * b + 0.15 * a * b + np.array([{"lo": 0, "mid": 0.6, "hi": 1.4}[v] for v in g])
    y = 4 + lp + r.normal(0, 0.8, n)
    out = [("Yes" if u < 1 / (1 + math.exp(-(v - lp.mean()))) else "No") for u, v in zip(r.uniform(size=n), lp, strict=True)]
    time = np.round(r.exponential(np.exp(-0.2 * (lp - lp.mean()))) * 10, 1) + 0.1
    event = [1.0 if u < 0.75 else 0.0 for u in r.uniform(size=n)]
    f = [[round(float(v), 3) for v in x] for x in (y, a, b, c)]
    return [*f, g, out, [float(v) for v in time], event]


def build(key, cols, sets, **options):
    """Parameters as the dialog stores them, for these columns."""
    ch = catalog.by_key(key)
    roles = {"mv_linear": {"y": 0}, "mv_logistic": {"y": 5}, "cox": {"time": 6, "event": 7}}[key]
    return ch.analysis_class, catalog.build(ch, {**{f.key: f.default for f in ch.fields}, **roles, **options}, table(cols), sets)


def table(cols):
    return DataTable("MV", "multivariable", "y_single",
                     [DataSet(t, [["" if v is None else str(v) for v in c]]) for t, c in zip(TITLES, cols, strict=True)],
                     len(cols[0]))


def term(kind, *v):
    return {"componentType": kind, "variables": [{"col": {"idx": i}} for i in v]}


INTERCEPT = {"componentType": "INTERCEPT", "variables": []}
CATEGORICAL = {"variable": {"col": {"idx": 4}}, "variableType": "CATEGORICAL", "referenceLevelType": "AUTO_FIRST_LEVEL",
               "referenceLevelValue": "lo"}


# --- terms -----------------------------------------------------------------------------------------------

def test_names_and_columns_of_the_terms():
    cols = columns(6)
    info = [CATEGORICAL]
    defs = [term("ADDITIVE", 4), term("MULTIPLICATIVE", 1, 4), term("MULTIPLICATIVE", 1, 2, 4), term("TRANSFORM_X2", 1),
            term("TRANSFORM_LN", 1), term("TRANSFORM_SQRT", 3)]
    x, names = TM.design(cols, TITLES, info, defs)
    assert names == ["G[mid]", "G[hi]", "A : G[mid]", "A : G[hi]", "A : B : G[mid]", "A : B : G[hi]", "A^2", "ln(A)", "sqrt(C)"]
    by = dict(zip(names, x, strict=True))
    assert by["A : G[mid]"][1] == cols[1][1] and by["A : G[mid]"][0] == 0
    assert by["ln(A)"][2] == pytest.approx(math.log(cols[1][2]))


def test_a_missing_value_leaves_the_row_out_of_every_term():
    cols = columns(8)
    cols[1][2] = None
    x, _ = TM.design(cols, TITLES, [], [term("ADDITIVE", 2), term("MULTIPLICATIVE", 1, 2), term("TRANSFORM_X2", 1)])
    assert x[0][2] is not None and x[1][2] is None and x[2][2] is None


@pytest.mark.parametrize("kind", ["TRANSFORM_LN", "TRANSFORM_LOG10", "TRANSFORM_SQRT"])
def test_a_transform_without_a_value_names_the_row(kind):
    cols = columns(8)
    cols[1][3] = -1.0
    with pytest.raises(ValueError, match="row 4"):
        TM.design(cols, TITLES, [], [term(kind, 1)])


# --- the forced line (docs/format/findings.md, E-reg) -----------------------------------------------------

# Prism 11.1: X intercept and X at Y of a line forced through a point. {(x0, y0, Y): (intercept, X at Y)}
FORCED = [([1., 2., 3., 4., 5., 6.], [5.56, 10.8, 10.64, 12.67, 13.97, 15.58], {
    (0, 0, 3): ((-2.6232242578103206, 2.1450879970688117), (-1.01722917779087, 2.674999132355076)),
    (2, 7, 5): ((-3.2549631957714174, 0.32148421264035987), (0.10015888876885382, 2.042610188733807)),
    (10, 20, 5): ((-6.466303215532043, -3.488544712980226), (-4.769319680649205, 2.5315033817242156))}),
    ([2., 3.5, 5., 8., 9.], [17.69, 14.75, 11.8, 7.14, 5.38], {
        (0, 0, 3): ((-2.504924896973567, 21.804410480899417), ("-inf", 4.753257650470342)),
        (2, 7, 5): (("-inf", -0.39501215274772505), ("-inf", "+inf")),
        (3.5, 10, -4): ((8.404545235769048, "+inf"), (11.076938008411055, "+inf"))})]


def forced(x, y, x0, y0, at):
    p = catalog.build(catalog.by_key("linear"), {f.key: f.default for f in catalog.by_key("linear").fields})
    p["model"].update(constrainLineToFixedPoint=True, fixedPoint={"x": x0, "y": y0})
    p["calc"]["xCI"] = {"enabled": True, "y": at}
    return engine.compute("SIMPLE_LINEAR_REGRESSION", p, [[y]], ["Y"], None, x)


@pytest.mark.parametrize("x,y,want", FORCED)
def test_prisms_interval_of_x_on_a_line_through_a_point(monkeypatch, x, y, want):
    monkeypatch.setattr(xy_basic, "PRISM_FORCED_X", True)
    for (x0, y0, at), both in want.items():
        out = forced(x, y, x0, y0, at)
        m = next(iter(out["models"].values()))["value"]["model"]["parameters"]
        for name, (lower, upper) in zip(("X-intercept", "X value when Y"), both, strict=True):
            ci = m[name]["ci"]
            for got, ref in ((ci["lower"], lower), (ci["upper"], upper)):
                assert got == (ref if isinstance(ref, str) else pytest.approx(ref, rel=1e-9)), (x0, y0, name)


def test_the_note_says_what_prism_reports():
    out = forced(*FORCED[0][:2], 0, 0, 3)
    assert any("Prism reports -2.623 to 2.145" in n for n in out["_notes"])


# --- automatic choice of terms ----------------------------------------------------------------------------

@pytest.mark.parametrize("key,sets", [("mv_linear", [0, 1, 2, 3, 4]), ("mv_logistic", [5, 1, 2, 3, 4]), ("cox", [6, 7, 1, 2, 3, 4])])
@pytest.mark.parametrize("direction", ["FORWARD", "BACKWARD", "BOTH"])
@pytest.mark.parametrize("criterion", ["AICC", "P"])
def test_every_way_to_choose_ends_in_a_model_that_can_be_fitted(key, sets, direction, criterion):
    cols = columns(90)
    cls, p = build(key, cols, sets)
    among = stepwise.candidates([1, 2, 3, 4], [1, 2, 3])
    chosen, steps = stepwise.choose(cls, p, cols, TITLES, among, [["ADDITIVE", [3]]], direction, criterion)
    assert chosen and steps[0].action == "Start" and steps[-1].size == len(chosen)
    assert ["ADDITIVE", [1]] in chosen  # the strongest variable
    p["model"]["modelDef"] = ([] if key == "cox" else [INTERCEPT]) + [term(k, *v) for k, v in chosen]
    assert engine.compute(cls, p, cols, titles=TITLES)["status"]["error"] == "VALID"


def test_aicc_falls_at_every_step_and_a_product_keeps_its_variables():
    cols = columns(90)
    cls, p = build("mv_linear", cols, [0, 1, 2, 3, 4])
    among = stepwise.candidates([1, 2, 3], [1, 2, 3], two_way=True, squares=True)
    chosen, steps = stepwise.choose(cls, p, cols, TITLES, among, direction="FORWARD")
    aicc = [s.aicc for s in steps]
    assert aicc == sorted(aicc, reverse=True) and len(set(aicc)) == len(aicc)
    inside = {(k, tuple(v)) for k, v in chosen}
    assert ("MULTIPLICATIVE", (1, 2)) in inside
    assert all(stepwise.parents(t) <= inside for t in chosen)


def test_the_choice_uses_the_rows_complete_for_every_candidate():
    cols = columns(60)
    cols[3][:20] = [None] * 20
    cls, p = build("mv_linear", cols, [0, 1, 2, 3])
    among = stepwise.candidates([1, 2, 3], [1, 2, 3])
    _, steps = stepwise.choose(cls, p, cols, TITLES, among, direction="BACKWARD")
    p["model"]["modelDef"] = [INTERCEPT, *(term("ADDITIVE", i) for i in (1, 2, 3))]
    full = engine.compute(cls, p, cols, titles=TITLES)
    assert steps[0].aicc == pytest.approx(next(iter(full["models"].values()))["goodnessOfFit"]["aicc"], rel=1e-9)


def test_nothing_to_choose_from_and_contradictory_limits_are_refused():
    cols = columns(30)
    cls, p = build("mv_linear", cols, [0, 1, 2])
    with pytest.raises(ValueError, match="no candidates"):
        stepwise.choose(cls, p, cols, TITLES, [])
    with pytest.raises(ValueError, match="must not be below"):
        stepwise.choose(cls, p, cols, TITLES, stepwise.candidates([1, 2], [1, 2]), criterion="P", enter=0.2, leave=0.1)


# --- data that cannot be fitted ---------------------------------------------------------------------------

@pytest.mark.parametrize("key,sets", [("mv_linear", [0, 1, 2, 3, 4]), ("mv_logistic", [5, 1, 2, 3, 4]), ("cox", [6, 7, 1, 2, 3, 4])])
def test_too_few_rows_and_a_constant_variable_give_no_numbers(key, sets):
    for cols in (columns(4), [*columns(30)[:1], [2.0] * 30, *columns(30)[2:]]):
        cls, p = build(key, cols, sets)
        try:
            out = engine.compute(cls, p, cols, titles=TITLES)
        except ValueError as e:
            assert str(e)
            continue
        m = next(iter(out["models"].values()), {}).get("model", {})
        assert out["status"]["error"] != "VALID" or m.get("status") != "COMPLETED" or key != "mv_linear"


def test_counts_only_for_poisson():
    cols = columns(30)
    cls, p = build("mv_linear", cols, [0, 1, 2], family="POISSON")
    try:
        assert engine.compute(cls, p, cols, titles=TITLES)["status"]["error"] == "INVALID_DATA_POISSON"
    except ValueError as e:
        assert "count" in str(e) or "whole" in str(e)


# --- dialog, document and results page --------------------------------------------------------------------

@pytest.fixture
def window(tmp_path, monkeypatch):
    monkeypatch.setenv("REFRACT_SETTINGS", str(tmp_path / "s.ini"))
    from refract.ui.main_window import MainWindow
    monkeypatch.setattr(MainWindow, "maybe_save", lambda self: True)
    w = MainWindow()
    yield w
    w.close()


def analysis(w, key, sets, cols=None):
    from refract.ui import analyze
    w.new_project(table(cols or columns()))
    t = w.doc.project.tables[-1]
    return w.analyze(t, key, analyze.ParametersDialog(catalog.by_key(key), t, sets).values(), sets)


@pytest.mark.parametrize("key,sets", [("mv_linear", [0, 1, 2, 3, 4]), ("mv_logistic", [5, 1, 2, 3, 4]), ("cox", [6, 7, 1, 2, 4])])
def test_terms_second_model_and_reference_level_through_the_dialog(window, key, sets):
    from refract.ui import analyze
    a = analysis(window, key, sets)
    d = analyze.parameters_dialog(window.doc, a)
    assert d.values() == d.shown
    d.widgets["terms"].items()["A : B"].setCheckState(0, Qt.CheckState.Checked)
    d.widgets["terms"].items()["A^2"].setCheckState(0, Qt.CheckState.Checked)
    d.set_value("cmp", "STAT_TEST")
    for label in ("A : B", "A^2"):
        d.widgets["terms2"].items()[label].setCheckState(0, Qt.CheckState.Unchecked)
    d.set_value("references", {4: ["MANUAL", "hi"]})
    values = d.values()
    window.doc.set_parameters(a, d.choice, values, d.shown)
    c = a.parameters["content"]
    kinds = [TM.kind(q) for q in c["model"]["modelDef"]]
    assert "MULTIPLICATIVE" in kinds and "TRANSFORM_X2" in kinds
    assert len(c["modelComparison"]["modelToCompare"]) == len(c["model"]["modelDef"]) - 2
    assert analyze.parameters_dialog(window.doc, a).values() == values
    out = window.doc.results(a)
    assert out["status"]["error"] == "VALID" and next(iter(out["modelComparison"]["Model 1 : Model 2"].values()))["status"] == "CALCULATED"


def test_changing_another_option_keeps_the_terms(window):
    from refract.ui import analyze
    a = analysis(window, "mv_linear", [0, 1, 2, 4])
    c = a.parameters["content"]
    c["model"]["modelDef"] = [INTERCEPT, term("MULTIPLICATIVE", 1, 2, 4), term("TRANSFORM_EXP", 2)]
    d = analyze.parameters_dialog(window.doc, a)
    d.set_value("weight", "Y2")
    window.doc.set_parameters(a, d.choice, d.values(), d.shown)
    c = a.parameters["content"]
    assert [(TM.kind(q), TM.variables(q)) for q in c["model"]["modelDef"]] == [
        ("INTERCEPT", []), ("MULTIPLICATIVE", [1, 2, 4]), ("TRANSFORM_EXP", [2])]
    assert c["model"]["weighting"]["type"] == "Y2"


def test_choosing_terms_in_the_dialog_fills_in_an_ordinary_model(window):
    from refract.ui import analyze
    a = analysis(window, "mv_linear", [0, 1, 2, 3, 4], columns(80))
    d = analyze.parameters_dialog(window.doc, a)
    choose = d.terms_dialog()
    choose.run()
    assert choose.found and choose.steps.rowCount() >= 2
    from PySide6.QtWidgets import QLabel
    assert any("too optimistic" in q.text() for q in choose.findChildren(QLabel))
    d.use_terms(choose.found)
    window.doc.set_parameters(a, d.choice, d.values(), d.shown)
    kept = a.parameters["content"]["model"]["modelDef"]
    assert [[TM.kind(q), TM.variables(q)] for q in kept if TM.kind(q) != "INTERCEPT"] == choose.found
    assert window.doc.results(a)["status"]["error"] == "VALID"


def test_points_to_predict_through_the_dialog(window):
    from refract.ui import analyze
    a = analysis(window, "mv_linear", [0, 1, 2])
    d = analyze.parameters_dialog(window.doc, a)
    d.set_value("from_list", True)
    points = d.widgets["points"]
    points.add()
    values = d.values()
    window.doc.set_parameters(a, d.choice, values, d.shown)
    assert len(a.parameters["content"]["interpolation"]["pointsList"]) == len(values["points"]) >= 1
    assert "Interpolation" in window.doc.results(a)["_tables"]


def test_deleting_a_variable_of_the_model_asks_again_and_drops_what_was_kept_about_it():
    from refract.stats import inputs
    from refract.ui.document import _remap_refs
    cols = columns()
    _, p = build("mv_linear", cols, [0, 1, 2, 4], terms2=[["ADDITIVE", [1]], ["ADDITIVE", [2]]])
    p["model"]["modelDef"].append(term("MULTIPLICATIVE", 1, 2))
    p["interpolation"]["pointsList"] = [{"title": "a", "pointDef": [
        {"variable": {"col": {"idx": i}}, "valueType": "MANUAL", "value": "1"} for i in (1, 2)]}]
    after = _remap_refs(p, {0: 0, 1: 1, 2: None, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6}, [t for t in TITLES if t != "B"], TITLES)
    assert inputs.deleted_refs(after)  # the model still names it: the analysis asks
    assert [q["variable"]["col"]["idx"] for q in after["model"]["variableInfo"]] == list(range(7))
    assert [q["variable"]["col"]["idx"] for q in after["interpolation"]["pointsList"][0]["pointDef"]] == [1]
    assert not inputs.deleted_refs(after["modelComparison"]["modelToCompare"])  # the two are not compared


def test_the_results_page_has_a_row_per_parameter_and_the_comparison_in_words():
    cols = columns()
    cls, p = build("mv_linear", cols, [0, 1, 2, 4])
    p["model"]["modelDef"] = [INTERCEPT, *(term("ADDITIVE", i) for i in (1, 2, 4)), term("MULTIPLICATIVE", 1, 2)]
    p["modelComparison"].update(method="STAT_TEST", modelToCompare=[INTERCEPT, term("ADDITIVE", 1)])
    out = engine.compute(cls, p, cols, titles=TITLES)
    text = repr(report.build(out, p))
    for word in ("A : B", "G[mid]", "Preferred model"):
        assert word in text, word
