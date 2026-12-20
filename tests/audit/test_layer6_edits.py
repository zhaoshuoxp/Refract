"""Regression checks for input identity across edits, conversion and reopening."""

import csv

import pytest

from refract.render import native
from refract.ui.document import Document

from .support import ZipArchive, case, catalog, run, table


def xy_file(tmp_path):
    path = tmp_path / "curve.pzfx"
    path.write_text("""<GraphPadPrismFile PrismXMLVersion="5.00">
<TableSequence><Ref ID="Table0"/></TableSequence>
<Table ID="Table0" XFormat="error" YFormat="replicates" Replicates="2" TableType="XY">
<Title>Curve</Title>
<XColumn Subcolumns="2"><Title>Dose</Title>
<Subcolumn><d>0.5</d><d>1.5</d></Subcolumn>
<Subcolumn><d Excluded="1">0.05</d><d>0.15</d></Subcolumn></XColumn>
<YColumn Subcolumns="2"><Title>Response</Title>
<Subcolumn><d>10</d><d>20</d></Subcolumn>
<Subcolumn><d>11</d><d>21</d></Subcolumn></YColumn>
</Table></GraphPadPrismFile>""", encoding="utf-8")
    return path


def test_r01_conversion_history_preserves_replicates(tmp_path):
    from refract.ui.table_model import TableModel

    original = xy_file(tmp_path)
    doc = Document.open(str(original))
    t = doc.project.tables[0]
    grid = TableModel(doc, t)
    assert len(t.x.subcolumns) == 2 and grid.columnCount() == 4
    doc.set_cell(t, t.datasets[0], 0, 0, "77")
    path = tmp_path / "converted.prism"

    def check(d, value):
        d.save(str(path))
        fresh = Document.open(str(path))
        assert not fresh.project.warnings
        back = fresh.project.tables[0]
        assert back.x.subcolumns == [["0.5", "1.5"]]
        assert back.datasets[0].subcolumns == [[value, "20"], ["11", "21"]]
        arc = ZipArchive.from_bytes(path.read_bytes())
        data = arc.read(f"data/tables/{back.table_uid}/data.csv").decode()
        assert [len(row) for row in csv.reader(data.splitlines())] == [3, 3]
        return fresh

    check(doc, "77")
    assert grid.columnCount() == 3 and grid.cols[1].ds is t.datasets[0]
    for action, expected in [(doc.undo.undo, "10"), (doc.undo.redo, "77"), (doc.undo.undo, "10")]:
        action()
        assert len(t.x.subcolumns) == 1 and not t.x.cell_attributes
        reopened = check(doc, expected)
    back = reopened.project.tables[0]
    reopened.set_cell(back, back.datasets[0], 0, 0, "88")
    check(reopened, "88")
    assert len(Document.open(str(original)).project.tables[0].x.subcolumns) == 2


def test_r03_excluded_x_masks_point_but_blank_x_is_unknown(tmp_path):
    from refract.ui.grid import TableSheet

    doc = Document.new()
    t = doc.add_table(table([1, 3, 5, 7, 9, 11], [2, 4, 6, 8, 10, 200], x=range(6)), with_graph=False)
    doc.set_excluded(t, [(t.x, 0, 5)], True)
    path = str(tmp_path / "excluded.prism")
    doc.save(path)
    doc = Document.open(path)
    t = doc.project.tables[0]
    assert t.values(1, include_excluded=True)[5] == 200
    pair = run(t, "correlation", pairs="ALL_VS_ALL")["pearsonTestModel"]["col0"]["value"]["col1"]["value"]
    assert pair["n"] == 5 and pair["r"] == pytest.approx(1)
    assert run(t, "column_stats")["samples"]["col1"]["value"]["descriptiveStatistics"]["mean"] == 6
    name = "Interpolated X values"
    assert name not in run(t, "interpolate", [0]).get("_tables", {})
    grid = TableSheet(doc, t)
    grid.setCurrentIndex(grid.model_.index(5, 0))
    grid.exclude(False)
    assert t.values(1)[5] == 200
    grid.setCurrentIndex(grid.model_.index(5, 0))
    grid.exclude(True)
    assert t.values(1)[5] is None
    doc.undo.undo()
    doc.set_cell(t, t.x, 0, 5, "")
    assert run(t, "interpolate", [0])["_tables"][name]["rows"][0][1] == 11


@pytest.mark.parametrize("key", ["p_values", "logistic"])
def test_r04_fixed_input_cannot_switch_columns(key, tmp_path):
    from refract.ui.main_window import MainWindow

    doc = Document.new()
    _, t, _, opts = case(key)
    doc.add_table(t, with_graph=False)
    win = MainWindow(doc)
    a = win.analyze(t, key, opts, [0])
    before = doc.results(a)
    assert "error" not in before
    orig = t.datasets[0]
    new = doc.add_dataset(t)
    doc.set_cells(t, [(new, 0, r, str(1 - float(v))) for r, v in enumerate(orig.subcolumns[0])], "Paste")
    assert doc.source_of(a)[1] == [0] and doc.results(a) == before
    doc.delete_datasets(t, [orig])
    assert "deleted" in doc.results(a)["error"]
    path = str(tmp_path / "deleted.prism")
    doc.save(path)
    back = Document.open(path)
    assert "deleted" in back.results(back.project.analyses[0])["error"]
    doc.undo.undo()
    assert doc.results(a) == before
    doc.save(path)
    restored = Document.open(path)
    assert restored.source_of(restored.project.analyses[0])[1] == [0]
    win.deleteLater()

    # A project saved before this fix recorded one UID with the all-data flag.
    from refract.formats import bundle

    path = str(tmp_path / "legacy.prism")
    legacy = Document.new()
    t = legacy.add_table(case(key)[1], with_graph=False)
    analysis = legacy.add_analysis(t, catalog.by_key(key), opts)
    legacy.save(path)
    arc = ZipArchive.open(path)
    bundle.edit_json(arc, f"analyses/{analysis.uid}/sheet.json", lambda s: s.update(isAllDataAnalyzed=True))
    (tmp_path / "legacy.prism").write_bytes(arc.to_bytes())
    legacy = Document.open(path)
    t = legacy.project.tables[0]
    legacy.add_dataset(t, at=0)
    assert legacy.source_of(legacy.project.analyses[0])[1] == [1]
    legacy.save(path)
    legacy = Document.open(path)
    assert legacy.source_of(legacy.project.analyses[0])[1] == [1]
    t = legacy.project.tables[0]
    legacy.delete_datasets(t, [t.datasets[1]])
    assert "deleted" in legacy.results(legacy.project.analyses[0])["error"]


@pytest.mark.parametrize("key,fixture,selected", [("roc", "roc", [0]), ("nested_t", "nested_one_way", [0, 1, 2])])
def test_r05_invalid_double_click_and_compute(key, fixture, selected):
    from refract.ui.analyze import AnalyzeDialog

    _, t, _, _ = case(fixture)
    dlg = AnalyzeDialog(t)
    dlg.select(key)
    dlg.set_checked(selected)
    dlg.tree.itemDoubleClicked.emit(dlg.tree.currentItem(), 0)
    dlg.accept()
    assert not dlg.result()
    with pytest.raises(ValueError, match="exactly"):
        run(t, key, selected)
    dlg.set_checked([0, 1])
    dlg.tree.itemDoubleClicked.emit(dlg.tree.currentItem(), 0)
    assert dlg.result()


def test_r06_graph_follows_rename_and_refuses_missing_variable(tmp_path):
    doc = Document.new()
    t = doc.add_table(table([1, 2, 3], [4, 5, 6], [100, 200, 300], kind="multivariable"), with_graph=False)
    ng = doc.add_native_graph(t, style="mv_scatter")
    doc.set_native_options(ng, options={"x": "A", "y": "C"})
    path = str(tmp_path / "rename.prism")
    doc.save(path)
    doc.rename_dataset(t, t.datasets[2], "Response")
    assert ng.options["y"] == "Response"
    doc.undo.undo()
    assert ng.options["y"] == "C"
    doc.undo.redo()
    doc.save(path)
    doc = Document.open(path)
    ng = doc.project.native_graphs[0]
    g = native.graph(doc.project, ng)
    assert g.y_axis.title == "Response" and g.series[0].ys == [100, 200, 300]
    doc.delete_datasets(ng.table, [ng.table.datasets[2]])
    doc.add_dataset(ng.table, title="Response")
    with pytest.raises(NotImplementedError, match="variable"):
        native.graph(doc.project, ng)
    doc.save(path)
    assert any("variable" in s for s in doc.last_report)
    assert not Document.open(path).project.graphs


def test_r07_numeric_and_categorical_exclusions():
    from refract.render import graph_types as gt

    t = table(["a", "b", "a"], [4, 5, 6], [100, 200, 300], kind="multivariable")

    def means():
        g = gt.make(t, gt.BY_KEY["mv_means_cat"], "mean", "Means", {"x": "A", "y": "C"})
        assert g.y_axis.title == "C"
        return {s.title: s.ys[0] for s in g.series}

    t.datasets[2].cell_attributes[0, 0] = {"EXCLUDED"}
    assert means() == {"a": 300, "b": 200}
    heat = gt.make(t, gt.BY_KEY["mv_heat"], None, "Heat").heatmap
    assert heat["cols"] == ["B", "C"] and heat["values"][0][1] is None
    t.datasets[2].cell_attributes.clear()
    t.datasets[0].cell_attributes[0, 0] = {"EXCLUDED"}
    assert means() == {"a": 300, "b": 200}


def test_r08_labels_follow_surviving_comparisons(tmp_path):
    doc = Document.new()
    t = doc.add_table(table([1, 2, 3, 2, 1], [6, 7, 8, 9, 10], [11, 9, 9, 8, 10], [20, 21, 20, 22, 24]))
    doc.add_analysis(t, catalog.by_key("one_way"), {})
    ng = doc.project.native_graphs[0]
    ng.show_ns = True

    def labels(d):
        g = native.graph(d.project, d.project.native_graphs[0], d.results, d.source_of)
        return [b["label"] for b in g.significance]

    assert labels(doc)[:2] == ["****", "ns"]
    doc.set_native_options(ng, format={"texts": {"sig.0": {"text": "P < 0.0001"}, "sig.2": {"text": "C vs D"}}})
    before = labels(doc)
    doc.delete_datasets(t, [t.datasets[0]])
    assert labels(doc)[:2] == ["ns", "C vs D"]
    doc.undo.undo()
    assert labels(doc) == before
    doc.undo.redo()
    path = str(tmp_path / "brackets.prism")
    doc.save(path)
    assert labels(Document.open(path)) == labels(doc)
    doc.set_native_options(ng, show_ns=False)
    assert labels(doc)[0] == "C vs D"

    # Grouped comparisons of the same pair in different rows are distinct.
    doc = Document.new()
    t = doc.add_table(case("three_way")[1])
    doc.add_analysis(t, catalog.by_key("two_way"), {"compare": "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SEPARATE_FAMILIES"})
    ng = doc.project.native_graphs[0]
    ng.show_ns = True
    graph = native.graph(doc.project, ng, doc.results, doc.source_of)
    texts = {f"sig.{i}": {"text": f"Row {b['comparison'][2]}"} for i, b in enumerate(graph.significance)}
    doc.set_native_options(ng, format={"texts": texts})
    assert set(labels(doc)) == {"Row 0", "Row 1", "Row 2"}
    doc.delete_rows(t, {0})
    assert set(labels(doc)) == {"Row 1", "Row 2"}


@pytest.mark.parametrize("role,column", [("X", 0), ("Y", 2)])
def test_r16_pzfx_diff_reports_exclusion_only(tmp_path, capsys, role, column):
    from refract.cli import main

    path = xy_file(tmp_path)
    doc = Document.open(str(path))
    t = doc.project.tables[0]
    ds = t.x if role == "X" else t.datasets[0]
    doc.set_excluded(t, [(ds, 0, 1)], True)
    edited = tmp_path / "edited.pzfx"
    doc.save(str(edited))
    assert main(["diff", str(path), str(path)]) == 0
    assert main(["diff", str(path), str(edited)]) == 1
    text = capsys.readouterr().out
    assert f"cell 'Curve' r2 c{column}" in text and "included -> excluded" in text
    assert main(["diff", str(edited), str(path)]) == 1
    assert "excluded -> included" in capsys.readouterr().out


def test_r15_select_transform_defaults_past_z():
    from refract.ui.analyze import ParametersDialog

    t = table(*[[i] for i in range(1, 28)], kind="multivariable")
    t.datasets[-1].title = "Last"
    dlg = ParametersDialog(catalog.by_key("select"), t, list(range(27)))
    assert dlg.value("defs").endswith("Z, AA")
    output = run(t, "select", **dlg.values())["_tables"]["Result"]
    assert output["rows"] == [list(range(1, 28))]


def test_analysis_undo_releases_cached_results(tmp_path):
    from .support import normalize, same

    choice, source, sets, options = case("column_stats")
    doc = Document.new()
    t = doc.add_table(source, with_graph=False)
    path = str(tmp_path / "analyses.prism")
    first = doc.add_analysis(t, choice, options, sets)
    old = doc.results(first)
    doc.save(path)
    doc.undo.undo()
    assert id(first) not in doc.created and id(first) not in doc._results
    doc.undo.redo()
    same(old, doc.results(first))
    doc.undo.undo()
    doc.set_cell(t, t.datasets[0], 0, 0, "999")
    new = doc.add_analysis(t, choice, options, sets)
    assert doc.results(new) != old
    doc.save()
    assert len(doc.written) == 1 and first.uid != new.uid
    reopened = Document.open(path)
    only, = reopened.project.analyses
    assert only.uid == new.uid
    same(normalize(doc.results(new)), normalize(reopened.results(only)))


def test_table_undo_releases_storage_and_restores_on_redo(tmp_path):
    doc = Document.new()
    t = doc.add_table(table([5, 6]), with_graph=False)
    doc.undo.undo()
    assert not doc.new_tables
    doc.undo.redo()
    path = str(tmp_path / "table.prism")
    doc.save(path)
    doc.undo.undo()
    doc.save()
    assert not doc.new_tables and not doc.tables_written
    assert not Document.open(path).project.tables
    doc.undo.redo()
    doc.save()
    again, = Document.open(path).project.tables
    assert again.datasets[0].subcolumns == t.datasets[0].subcolumns


def test_graph_numbers_with_suzhou_digits(monkeypatch):
    from types import SimpleNamespace

    from PySide6.QtCore import QLocale
    from PySide6.QtWidgets import QAbstractSpinBox, QDoubleSpinBox

    from refract.model import templates
    from refract.render import build, qt
    from refract.ui.format_graph import FormatAxesDialog, FormatGraphDialog
    from refract.ui.object_panel import ObjectPanel

    # System digit overrides are unavailable in Qt's named locales on CI.
    class SuzhouLocale(QLocale):
        def zeroDigit(self):
            return "\u3007"

    monkeypatch.setattr(QAbstractSpinBox, "locale", lambda box: SuzhouLocale("zh_CN"))
    g = build.from_table(templates.make("grouped", "Data", sample=True))
    g.legend_style.size = 11
    lay = qt.layout(g)
    fmt = {"title_size": 14, "width": 3, "height": 2}
    dialog = FormatGraphDialog(fmt, g, lay, page="graph")
    axes = FormatAxesDialog({}, g, lay, "y")
    panel = ObjectPanel(SimpleNamespace(graph=g))
    panel.show_for("legend")
    # A subsequent parent locale change must not reintroduce substituted digits.
    for parent in (dialog, axes, panel):
        parent.setLocale(QLocale("ar_EG"))
    assert panel.findChild(QDoubleSpinBox, "panel_size").text() == "11.0 pt"
    assert dialog.title_size.text() == "14.0 pt"
    assert dialog.width_.text() == "3.00 in" and dialog.height_.text() == "2.00 in"
    assert axes.fields["y"]["minor"].text().isascii()
    assert dialog.result_format() == fmt
    dialog.title_size.lineEdit().setText("15.5 pt")
    dialog.title_size.interpretText()
    dialog.width_.stepUp()
    assert dialog.result_format() == {**fmt, "title_size": 15.5, "width": 3.25}


def test_graph_numbers_keep_decimal_comma():
    from PySide6.QtCore import QLocale

    from refract.ui.format_graph import _size_spin

    original = QLocale()
    try:
        QLocale.setDefault(QLocale("de_DE"))
        size = _size_spin()
        size.setValue(12.5)
        assert size.text() == "12,5 pt"
        size.lineEdit().setText("13,5 pt")
        size.interpretText()
        assert size.value() == 13.5
    finally:
        QLocale.setDefault(original)
