"""The window (refract.ui) after a scan with real mouse and key events: each test is one fault that was found."""

import csv
import json
import os

import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import catalog
from tests.test_options import xy

LINE = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    from refract.render import qt

    return qt.ensure_app()


@pytest.fixture
def window(app, monkeypatch):
    """window(kind): a window with a sample table of that kind; its messages are kept in `asked`, answered Yes."""
    from PySide6.QtWidgets import QMessageBox

    from refract.model import templates
    from refract.ui import look
    from refract.ui.main_window import MainWindow

    asked, made = [], []
    for name in ("question", "warning", "information"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(lambda *a, **_k: asked.append(a[2]) or QMessageBox.Yes))
    look.set_setting("equations", "[]")

    def make(kind="column"):
        w = MainWindow()
        w.new_graph_style = "default"
        w.new_project(templates.make(kind, "Data", sample=True))
        w.show()
        w.asked = asked
        made.append(w)
        return w

    yield make
    for w in made:
        w.doc.undo.setClean()
        w.close()


def _type(table, row, column, text):
    """Type into a cell and leave its editor open, as before a click on OK."""
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QLineEdit

    table.setFocus()
    table.setCurrentCell(row, column)
    table.editItem(table.item(row, column))
    QApplication.processEvents()
    editor = next(e for e in table.viewport().findChildren(QLineEdit) if e.parent() is table.viewport() and e.isVisible())
    editor.selectAll()
    QTest.keyClicks(editor, text)


def _series_table():
    x = DataSet("Time", [], role="X", format="series", generated={"start": 0.1, "interval": 0.1})
    return DataTable("S", "xy", "y_single", [DataSet("one", [["5", "7", "9"]])], 3, x=x)


# ------------------------------------------------------------- the analysis follows its data sets
def _fit_of_two(w, analysed=(1, 2)):
    t = xy(LINE, *[[[k * x + 3 for x in LINE]] for k in (1.0, 2.0, 3.0)])
    w.doc.add_table(t, with_graph=False)
    t = w.doc.project.tables[-1]
    initial = {"Slope": {1: 111.0, 2: 222.0}, "YIntercept": {1: 0.0, 2: 0.0}}
    c = catalog.by_key("nonlinear")
    shown = {**{f.key: f.default for f in c.fields}, "equation": "line", "initial": initial}
    return t, w.doc.add_analysis(t, c, shown, list(analysed))


def _slopes(doc, a):
    refs = a.parameters["content"]["model"]["initialValues"]["Slope"]
    return {doc.source_of(a)[0].datasets[r["dataSet"]["col"]["idx"]].title: r["value"] for r in refs}


def test_initial_values_stay_with_their_data_sets(window):
    w = window("xy")
    t, a = _fit_of_two(w)
    names = [d.title for d in t.datasets]
    want = {names[1]: 111.0, names[2]: 222.0}
    assert _slopes(w.doc, a) == want
    w.doc.add_dataset(t, 0, "New")
    assert _slopes(w.doc, a) == want
    w.undo()
    w.doc.delete_datasets(t, [t.datasets[0]])  # not analysed
    assert _slopes(w.doc, a) == want
    w.undo()
    assert _slopes(w.doc, a) == want


# ------------------------------------------------------------- what a dialog shows is what is computed
@pytest.mark.parametrize("key, kind, path, value, change, option", [
    ("normalize", "column", "calc/value_0/customValue", 7.0, {"zero": "CUSTOM"}, "zero_value"),
    ("p_values", "column", "multipleComparisons/statistical/options/significanceLevel", 0.01, {"method": "HOLM_SIDAK"},
     "alpha"),
    ("transform", "xy", "calc/standardFunction/xTransform/k", 5.0, {"x_k_own": True}, "x_k"),
])
def test_an_option_switched_on_is_used_as_shown(window, key, kind, path, value, change, option):
    """Prism keeps the value of an option that is off. The dialog shows that value, and it is what is computed."""
    from refract.ui.analyze import parameters_dialog

    w = window(kind)
    t, c = w.doc.project.tables[0], catalog.by_key(key)
    a = w.doc.add_analysis(t, c, {f.key: f.default for f in c.fields}, [0])
    at = a.parameters["content"]
    *parts, last = path.split("/")
    for part in parts:
        at = at[part]
    at[last] = value
    d = parameters_dialog(w.doc, a)
    assert d.values()[option] == value
    for k, v in change.items():
        d.set_value(k, v)
    shown = d.values()
    w.doc.set_parameters(a, d.choice, shown, d.shown)
    assert shown[option] == value == catalog.options_of(c, a.parameters["content"])[option]
    built = catalog.build(c, shown, t, [0])
    for part in (*parts, last):
        built = built[part]
    assert built == value


# ------------------------------------------------------------- X made from a start and a step
def test_series_x_is_shown_and_not_typed_over(window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from refract.ui import printing
    from refract.ui.grid import TableSheet

    w = window()
    w.doc.add_table(_series_table(), with_graph=False)
    t = w.doc.project.tables[-1]
    g = TableSheet(w.doc, t)
    m = g.model_
    said = []
    g._status = said.append
    assert [m.text(r, 0) for r in range(3)] == ["0.1", "0.2", "0.3"]
    assert not m.flags(m.index(0, 0)) & Qt.ItemIsEditable and not m.setData(m.index(0, 0), "9")
    g.setCurrentIndex(m.index(1, 0))
    QTest.keyClicks(g, "9")
    assert len(said) == 1 and "series" in said[0]
    g.selectAll()
    g.copy()
    assert QApplication.clipboard().text().splitlines()[1] == "0.2\t7"
    g.setCurrentIndex(m.index(0, 0))
    g.paste("4\t44\n")
    assert t.datasets[0].subcolumns[0][0] == "44" and m.text(0, 0) == "0.1" and "series" in said[-1]
    assert [row[1] for row in printing.data_table(g).rows] == ["0.1", "0.2", "0.3"]


def test_series_x_is_written_with_the_scripts(tmp_path):
    from refract import export_scripts, reproduce

    path = str(tmp_path / "s.csv")
    spec, titles, cells = export_scripts.table_spec(_series_table())
    export_scripts.write_csv(path, titles, cells)
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    assert [r[0] for r in rows] == ["Time", "0.1", "0.2", "0.3"]
    assert reproduce.load_table(spec, path).x.generated == {"start": 0.1, "interval": 0.1}
    del rows[2]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(rows)
    t = reproduce.load_table(spec, path)  # the row that is left keeps its own X
    assert t.x_values() == [0.1, 0.3] and t.datasets[0].subcolumns[0] == ["5", "9"]


# ------------------------------------------------------------- typing, then OK
def test_ok_takes_the_cell_being_typed_in(window, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QPushButton, QTabWidget

    from refract.ui.analyze import ParametersDialog
    from refract.ui.generate import CurveDialog, SimulateDialog

    w = window("xy")
    d = ParametersDialog(catalog.by_key("nonlinear"), w.doc.project.tables[0], [0, 1], parent=w)
    d.show()
    tabs = d.findChild(QTabWidget)
    tabs.setCurrentIndex(next(i for i in range(tabs.count()) if tabs.tabText(i) == "Initial values"))
    _type(d.widgets["initial"], 0, 1, "12.5")
    d.accept()  # as a click on macOS, where a button takes no focus and ends no typing
    assert [v for x in d.value("initial").values() for v in x.values()] == [12.5]
    c = CurveDialog(parent=w)
    c.show()
    _type(c.curves.table, 0, 0, "Hello")
    c.accept()
    assert c.curves.curves()[0]["title"] == "Hello"
    s = SimulateDialog(parent=w)
    s.show()
    _type(s.groups, 0, 0, "Placebo")
    s.accept()
    assert s.tables()[0].datasets[0].title == "Placebo"
    for x in (d, c, s):  # the buttons take the keyboard on every system
        assert all(b.focusPolicy() == Qt.StrongFocus for b in x.findChildren(QPushButton))


def test_a_wrong_cell_keeps_the_equation_editor_open(window):
    from refract.ui.equation_editor import EquationDialog

    e = EquationDialog(parent=window("xy"))
    e.show()
    e.definition.setPlainText("Y = A*X + B")
    _type(e.parameters, 0, 1, "abc")
    e.accept()
    assert e.isVisible() and e.wrong()
    e.reject()


# ------------------------------------------------------------- the user's own equations
def test_new_equations_do_not_replace_each_other(window, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from refract.ui import equation_editor as E

    w = window("xy")
    first = E.EquationDialog(parent=w)
    first.definition.setPlainText("Y = A*X + B")
    E.remember(first.equation())
    second = E.EquationDialog(parent=w)
    assert second.name.text() == "My equation 2"
    second.definition.setPlainText("Y = A*exp(-K*X)")
    second.name.setText("My equation")
    second.show()
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **_k: QMessageBox.No))
    second.accept()
    assert second.isVisible()  # asked first, and not replaced
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **_k: QMessageBox.Yes))
    second.accept()
    assert not second.isVisible()


def test_forget_leaves_another_equation_of_that_name(window):
    from refract.ui import equation_editor as E

    e = E.EquationDialog(parent=window("xy"))
    e.definition.setPlainText("Y = A*X + B")
    mine = e.equation()
    E.remember(mine)
    E.forget({**mine, "definition": "Y=Q*X"})
    assert E.saved() == json.loads(json.dumps([mine]))
    E.forget(E.saved()[0])
    assert E.saved() == []


def test_adding_a_reported_value_raises_nothing(window):
    import sys

    from refract.ui.equation_editor import EquationDialog

    e = EquationDialog(parent=window("xy"))
    e.definition.setPlainText("Y = A*X + B")
    seen, was = [], sys.excepthook
    sys.excepthook = lambda *a: seen.append(a)
    try:
        e.add_reported()
    finally:
        sys.excepthook = was
    assert not seen and e.reported.rowCount() == 1


def test_a_constraint_changed_with_the_equation_is_taken(window):
    from refract.ui import equation_editor as E
    from refract.ui.analyze import ParametersDialog

    w = window("xy")
    e = E.EquationDialog(parent=w)
    e.definition.setPlainText("Y = A*X + B")
    d = ParametersDialog(catalog.by_key("nonlinear"), w.doc.project.tables[0], [0, 1], parent=w)
    d.widgets["equation"].take(e.equation())
    assert not d.value("constraints")
    again = E.EquationDialog(d.widgets["equation"].equation(), parent=w)
    how = again.parameters.cellWidget(0, 3)
    how.setCurrentIndex(how.findData("CONST"))
    again.parameters.item(0, 4).setText("50")
    d.widgets["equation"].take(again.equation())
    assert d.value("constraints") == {"A": ["CONST", 50.0]}


@pytest.mark.parametrize("what", ["scheme", "template"])
def test_schemes_and_templates_ask_before_replacing(window, monkeypatch, what):
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    from refract.ui import look, schemes_dialog

    w = window()
    asked = []
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **_k: asked.append(a[2]) or QMessageBox.No))
    if what == "scheme":
        schemes_dialog.save_custom("Mine", ["#112233"])
        d = schemes_dialog.DefineSchemeDialog(["#445566"], parent=w)
        assert d.name.text() == "My colors"
        d.name.setText("Mine")
        d.accept()
        assert schemes_dialog.custom()["Mine"] == ["#112233"]
    else:
        w.show_sheet(("ngraphs", 0))
        monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **_k: ("Paper", True)))
        w.save_style_template()
        assert not asked
        w.save_style_template()
    assert len(asked) == 1 and look.free_name("Mine", ["Mine"]) == "Mine 2"


# ------------------------------------------------------------- commands and sheets
def test_change_parameters_follows_freezing(window):
    w = window()
    w.analyze(w.doc.project.tables[0], "one_way", {}, None)
    v = w.current_view
    assert w.a_params.isEnabled()
    for on in (False, True):
        w.a_freeze.trigger()
        assert w.a_params.isEnabled() is on is v().params_button.isEnabled()
    w.undo()
    assert not w.a_params.isEnabled() and not v().params_button.isEnabled()


def test_long_titles_and_markup_in_titles(window):
    from PySide6.QtWidgets import QLabel

    from refract.ui.analyze import AnalyzeDialog, ParametersDialog
    from refract.ui.object_panel import ObjectPanel

    w = window()
    t = w.doc.project.tables[0]
    t.title = "<b>x</b> & " + "W" * 300
    for ds in t.datasets:
        ds.title += "W" * 300
    d = AnalyzeDialog(t, w)
    p = ParametersDialog(catalog.by_key("one_way"), t, [0, 1, 2], parent=w)
    assert d.minimumSizeHint().width() < 1200 and p.minimumSizeHint().width() < 1200
    assert any("&lt;b&gt;x" in x.text() for x in d.findChildren(QLabel))
    w.analyze(t, "one_way", {}, None)
    w.show_sheet(("results", 0))
    assert w.minimumSizeHint().width() < 1200 and "&lt;b&gt;x" in w.current_view().info.text()
    w.show_sheet(("ngraphs", 0))
    w.current_view().refresh()
    panel = w.current_view().findChild(ObjectPanel)
    panel.show_for("set.0")
    assert panel.minimumSizeHint().width() <= panel.maximumWidth()


def test_the_graph_type_dialog_fits_a_small_screen(window):
    from refract.ui.graph_wizard import GraphTypeDialog

    w = window()
    w.show_sheet(("ngraphs", 0))
    seen = []
    exec_ = GraphTypeDialog.exec
    GraphTypeDialog.exec = lambda d: seen.append(d.minimumSizeHint().height()) or 0
    try:
        w.graph_type_dialog()
    finally:
        GraphTypeDialog.exec = exec_
    assert seen and seen[0] < 700


def test_a_menu_filled_again_does_not_keep_its_old_submenus(window):
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QMenu

    w = window()
    w.show_sheet(("ngraphs", 0))
    counts = []
    for _ in range(2):
        w.colors_menu.aboutToShow.emit()
        QTest.qWait(1)  # deleteLater
        counts.append(len(w.colors_menu.findChildren(QMenu)))
    assert counts[0] == counts[1] > 0


@pytest.mark.parametrize("ref", [("ngraphs", 0), ("nlayouts", 0)])
def test_an_export_that_fails_says_so(window, monkeypatch, tmp_path, ref):
    from PySide6.QtWidgets import QFileDialog

    w = window()
    w.doc.add_layout(refs=[w.doc.graph_refs()[0][0]])
    w.show_sheet(ref)
    chosen = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **_k: chosen[-1]))
    for ext in ("pdf", "svg", "png"):
        w.asked.clear()
        chosen.append((str(tmp_path / "missing" / f"x.{ext}"), ""))
        w.export_dialog()
        assert len(w.asked) == 1 and "not written" in w.asked[0] and "Exported" not in w.statusBar().currentMessage()
    chosen.append((str(tmp_path / "Fig. 1"), "SVG (*.svg)"))  # a name without the format's ending
    w.export_dialog()
    assert os.path.getsize(tmp_path / "Fig. 1.svg") > 0


def test_printed_result_columns_have_room_for_their_titles(window):
    from refract.ui import printing

    w = window()
    t = w.doc.project.tables[0]
    t.datasets[0].title = "A rather long title"
    w.analyze(t, "transform", {}, None)
    v = w.current_view()
    tab = next(v.tabs.widget(i) for i in range(v.tabs.count()) if v.tabs.tabText(i) == "Result")
    b = printing.widget_table(tab, "Result")
    first, _last, text = next(h for h in b.heads[0] if h[2] == "A rather long title")
    assert printing._cut(text, b.widths[first] - 6, True) == text


def test_a_folded_note_shows_its_text_as_typed(window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    w = window()
    w.show_sheet(("tables", 0))
    w.add_note("yellow")
    QTest.keyClicks(w.note_boxes[0].text, "<b>n</b>")
    QTest.mouseClick(w.note_boxes[0].fold, Qt.LeftButton)
    first = w.note_boxes[0].first
    assert first.text() == "<b>n</b>" and first.textFormat() == Qt.PlainText
