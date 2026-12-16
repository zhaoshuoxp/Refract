"""Regression tests for the render and UI defects found by the audit: graphs
of entered statistics, tick labels, broken axes, significance brackets,
data sets named by position, excluded cells, axis values that cannot be
drawn, and saves that fail part-way."""

import itertools
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from scipy import stats

from refract.model import templates as T
from refract.model.document import DataSet, DataTable, NativeGraph, Project
from refract.render import build, formatting, native, qt
from refract.render import graph_types as GT
from refract.stats import catalog


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    return qt.ensure_app()


def _bars(t, style, plot):
    s = native.graph(Project("prism", tables=[t]), NativeGraph("g", t, style, plot)).series[0]
    return s.ys[0], (s.err_lo[0] if s.err_lo else None), (s.err_hi[0] if s.err_hi else None)


def _entered(kind, fmt, cells):
    """One data set, one row: `cells` are the subcolumns' texts (mean, error, N)."""
    ds = DataSet("S1", [[c] for c in cells])
    if kind == "xy":
        return DataTable("T", "xy", fmt, [ds], 1, x=DataSet("X", [["1"]], role="X"))
    if kind == "grouped":
        return DataTable("T", "grouped", fmt, [ds, DataSet("S2", [[c] for c in cells])], 2,
                         row_titles=DataSet(None, [["A", "B"]], role="RT"))
    return DataTable("T", "column", fmt, [ds, DataSet("S2", [[c] for c in cells])], 1)


# ------------------------------------------------- entered mean, error and N
CI4 = float(stats.t.ppf(0.975, 3))  # N = 4


@pytest.mark.parametrize(("kind", "style"), [
    ("xy", "xy_points"), ("xy", "xy_points_line"), ("xy", "xy_bars"),
    ("grouped", "grp_bars_points"), ("grouped", "grp_bars"), ("grouped", "grp_means"), ("grouped", "grp_bars_sep"),
    ("column", "col_bar"), ("column", "col_means"), ("column", "col_scatter_bar")])
def test_entered_sd_and_n_drawn_as_the_plot_asks(kind, style):
    plots = [k for k, _ in GT.BY_KEY[style].plots]
    t = _entered(kind, "y_sd_n", ["10", "2", "4"])  # mean 10, SD 2, N 4: SEM 1
    want = {"mean_sd": 2.0, "mean_sem": 1.0, "mean_ci": CI4, "mean": None, "median_range": None, "median_iqr": None,
            "median": None, "mean_range": None}
    for plot in plots:
        if plot not in want:
            continue
        c, lo, hi = _bars(t, style, plot)
        assert c == 10.0
        if want[plot] is None:
            assert lo is None and hi is None, (style, plot)
        else:
            assert lo == pytest.approx(10 - want[plot]) and hi == pytest.approx(10 + want[plot]), (style, plot)


def test_entered_sem_and_n_gives_the_sd():
    t = _entered("xy", "y_se_n", ["10", "1", "4"])
    assert _bars(t, "xy_points", "mean_sd")[1:] == pytest.approx((8.0, 12.0))
    assert _bars(t, "xy_points", "mean_sem")[1:] == pytest.approx((9.0, 11.0))
    assert _bars(t, "xy_points", "mean")[1:] == (None, None)


def test_entered_error_without_n_is_drawn_as_entered():
    t = _entered("xy", "y_sd", ["10", "2"])  # nothing to convert with: the entered error, or none
    for plot in ("mean_sd", "mean_sem", "mean_ci"):
        assert _bars(t, "xy_points", plot)[1:] == pytest.approx((8.0, 12.0))
    assert _bars(t, "xy_points", "mean")[1:] == (None, None)
    assert build.cell(_entered("xy", "y_cv_n", ["10", "20", "4"]), 0, 0, "sem")[1:3] == pytest.approx((9.0, 11.0))


# ------------------------------------------------------------- tick labels
def test_tick_labels_show_the_tick_exactly():
    def labels(tick, n=4):
        return [qt.fmt_tick(k * tick, tick) for k in range(n)]

    assert labels(0.25) == ["0.00", "0.25", "0.50", "0.75"]
    assert labels(2.5) == ["0.0", "2.5", "5.0", "7.5"]
    assert labels(1.5) == ["0.0", "1.5", "3.0", "4.5"]
    assert labels(0.025) == ["0.000", "0.025", "0.050", "0.075"]
    # ticks of 1, 2 or 5 x 10^k: as before
    assert labels(0.5) == ["0.0", "0.5", "1.0", "1.5"] and labels(25) == ["0", "25", "50", "75"]
    assert labels(2) == ["0", "2", "4", "6"] and labels(0.02) == ["0.00", "0.02", "0.04", "0.06"]
    assert labels(0.1) == ["0.0", "0.1", "0.2", "0.3"] and labels(1000) == ["0", "1000", "2000", "3000"]
    step, ticks = qt._heat_ticks(0, 10)  # the colour bar of a heat map
    assert [qt.fmt_tick(v, step) for v in ticks] == ["0.0", "2.5", "5.0", "7.5", "10.0"]


def test_broken_axis_formats_each_segment_with_its_own_tick():
    sc = qt.SegmentedScale([(0.0, 0.1, 0.02, 60.0), (0.1, 2.5, 0.5, 80.0)], 0.0, 150.0)
    got = [qt.fmt_tick(v, sc.tick_of(v), False) for v in sc.ticks()]
    assert got[:5] == ["0.00", "0.02", "0.04", "0.06", "0.08"] and got[-3:] == ["1.5", "2.0", "2.5"]
    assert qt.Scale(0, 10, 2, 0, 1).tick_of(4.0) == 2


# ------------------------------------------- axis values that cannot be drawn
def _column(values=(("1", "2", "3"), ("5", "6", "7"))):
    return DataTable("T", "column", "y_single", [DataSet(n, [list(v)]) for n, v in zip("ab", values, strict=True)], 1)


@pytest.mark.parametrize("y", [{"tick": 0}, {"tick": -1}, {"min": 5, "max": 5}, {"min": 9, "max": 2}, {"min": 20},
                               {"max": -3}, {"tick": 1e-5}])
def test_axis_values_that_cannot_be_drawn_fall_back(y):
    t = _column()
    g = native.graph(Project("prism", tables=[t]), NativeGraph("g", t, "col_bar", "mean_sd", format={"y": y}))
    lay = qt.layout(g)
    ticks = lay.y.ticks()
    assert lay.y.hi > lay.y.lo and lay.y.tick > 0 and 1 <= len(ticks) <= qt.MAX_TICK_INTERVALS + 1
    assert not qt.to_image(g, 1.0, lay=lay).isNull()
    if y == {"min": 20}:
        assert lay.y.lo == 20.0  # the value typed is kept, the other end moves with it


def test_valid_manual_range_is_kept():
    t = _column()
    g = native.graph(Project("prism", tables=[t]), NativeGraph("g", t, "col_bar", "mean_sd",
                                                              format={"y": {"min": 1, "max": 9, "tick": 2.5}}))
    assert qt.resolve_axes(g)[1] == (1.0, 9.0, 2.5)


def test_format_axes_dialog_refuses_what_cannot_be_drawn(monkeypatch):
    from PySide6.QtWidgets import QDialog, QMessageBox

    from refract.ui.format_graph import FormatAxesDialog

    t = _column()
    g = native.graph(Project("prism", tables=[t]), NativeGraph("g", t, "col_bar", "mean_sd"))
    d = FormatAxesDialog({}, g, qt.layout(g))
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    for name, text, word in (("tick", "0", "greater than 0"), ("tick", "abc", "not a number"),
                             ("tick", "0.00001", "ticks")):
        d.set_text("y", name, text)
        assert any(word in p for p in d.problems())
        d.accept()
        assert d.result() != QDialog.Accepted and word in shown[-1]
    d.set_text("y", "tick", "")
    d.set_text("y", "min", "5")
    d.set_text("y", "max", "5")
    assert any("less than the maximum" in p for p in d.problems())
    d.set_text("y", "max", "9,5")  # a decimal comma is a number
    assert d.problems() == []
    d.accept()
    assert d.result() == QDialog.Accepted and d.result_format()["y"] == {"min": 5.0, "max": 9.5}


def test_graph_view_shows_a_render_error_instead_of_raising(monkeypatch):
    from refract.ui.document import Document
    from refract.ui.views import Message, NativeGraphView

    doc = Document.new()
    t = T.make("column", "Data 1", "y_single", 1, None, True)
    doc.add_table(t, graph_style="col_bar")
    v = NativeGraphView(doc, doc.project.native_graphs[0])
    assert v.graph is not None

    def boom(self):
        raise ZeroDivisionError("float division by zero")

    monkeypatch.setattr(NativeGraphView, "build_graph", boom)
    v.refresh()
    assert v.graph is None and isinstance(v.scroll.widget(), Message) and "ZeroDivisionError" in v.scroll.widget().text()
    monkeypatch.undo()
    v.refresh()  # and it draws again once the cause is gone
    assert v.graph is not None and not isinstance(v.scroll.widget(), Message)


# ------------------------------------------------- data sets named by position
def _one_way(control=2):
    from refract.ui.document import Document

    doc = Document.new()
    t = T.make("column", "Data 1", "y_single", 1, None, True)  # Vehicle, Low dose, High dose
    doc.add_table(t, graph_style="col_scatter_bar")
    ch = catalog.by_key("one_way")
    vals = {**catalog.initial(ch), "compare": "CONTROL_VS_ALL", "control": control}
    vals["test"] = catalog.post_tests(ch.analysis_class, vals.get("design"), "CONTROL_VS_ALL")[0]
    return doc, t, doc.add_analysis(t, ch, vals, None)


def _control(a):
    return a.parameters["content"]["postTests"]["pairwiseTests"]["pairwiseDesign"]["controlID"]["col"]["idx"]


def test_control_group_follows_its_data_set():
    doc, t, a = _one_way(control=2)
    before = [d.title for d in t.datasets]
    assert before[_control(a)] == "High dose"
    doc.add_dataset(t, 0, "New")
    assert t.datasets[_control(a)].title == "High dose" and _control(a) == 3
    doc.undo.undo()  # one step: the data set and the parameters together
    assert [d.title for d in t.datasets] == before and _control(a) == 2
    doc.undo.redo()
    assert _control(a) == 3
    doc.delete_datasets(t, [t.datasets[0], t.datasets[1]])  # New and Vehicle go
    assert t.datasets[_control(a)].title == "High dose" and _control(a) == 1
    doc.delete_datasets(t, [t.datasets[1]])  # the control itself: unresolved, never another data set
    assert _control(a) is None and "High dose" in doc.results(a)["error"]
    doc.undo.undo()
    assert t.datasets[_control(a)].title == "High dose"


def test_chosen_pairs_follow_their_data_sets():
    from refract.ui.document import _remap_refs

    content = {"multipleComparisons": {"pairwiseDesign": {
        "controlID": {"col": {"idx": 1, "title": "B"}},
        "selectedPairIDList": [[{"col": {"idx": 0}}, {"col": {"idx": 1}}], [{"col": {"idx": 1}}, {"col": {"idx": 2}}]]}},
        "x": {"col": {"idx": -1}}}
    pw = _remap_refs(content, {0: 1, 1: 2, 2: 3}, ["N", "A", "B", "C"])["multipleComparisons"]["pairwiseDesign"]
    assert pw["controlID"] == {"col": {"idx": 2, "title": "B"}}
    assert [[r["col"]["idx"] for r in p] for p in pw["selectedPairIDList"]] == [[1, 2], [2, 3]]
    gone = _remap_refs(content, {0: 0, 1: None, 2: 1}, ["A", "C"])
    pw = gone["multipleComparisons"]["pairwiseDesign"]
    assert pw["controlID"] == {"col": {"idx": None, "title": "B"}}  # the deleted control: unresolved
    # every pair lost a member: kept, unresolved (never replaced by other data sets)
    assert [[r["col"]["idx"] for r in p] for p in pw["selectedPairIDList"]] == [[0, None], [None, 1]]
    content["multipleComparisons"]["pairwiseDesign"]["selectedPairIDList"].append(
        [{"col": {"idx": 0}}, {"col": {"idx": 2}}])
    pw = _remap_refs(content, {0: 0, 1: None, 2: 1}, ["A", "C"])["multipleComparisons"]["pairwiseDesign"]
    assert [[r["col"]["idx"] for r in p] for p in pw["selectedPairIDList"]] == [[0, 1]]  # the pair that remains
    content["multipleComparisons"]["pairwiseDesign"]["selectedPairIDList"].pop()
    assert gone["x"] == {"col": {"idx": -1}} and content["multipleComparisons"]["pairwiseDesign"]["controlID"]["col"]["idx"] == 1


def test_data_set_formatting_follows_its_data_set():
    doc, t, _a = _one_way()
    ng = doc.project.native_graphs[0]
    doc.set_native_options(ng, format={"sets": {"2": {"fill": "#ff0000"}}, "texts": {"legend.2": {"text": "High"}}})

    def red():  # the data sets drawn red
        g = native.graph(doc.project, ng, doc.results, doc.source_of)
        return [t.datasets[i].title for i, s in enumerate(g.series) if s.fill == (255, 0, 0, 255)]

    assert red() == ["High dose"]
    doc.add_dataset(t, 0, "New")
    assert red() == ["High dose"] and ng.format["sets"] == {"3": {"fill": "#ff0000"}}
    assert ng.format["texts"] == {"legend.3": {"text": "High"}}
    doc.undo.undo()
    assert red() == ["High dose"] and ng.format["sets"] == {"2": {"fill": "#ff0000"}}
    doc.delete_datasets(t, [t.datasets[2]])
    assert red() == [] and ng.format["sets"] == {} and ng.format["texts"] == {}
    assert formatting.apply(native.graph(doc.project, ng), ng.format) is not None


# ------------------------------------------------------------ excluded cells
def test_cleared_cell_is_no_longer_excluded():
    from refract.ui.document import Document

    doc = Document.new()
    t = T.make("column", "Data 1", "y_single", 1, None, True)
    doc.add_table(t)
    ds = t.datasets[0]
    doc.set_excluded(t, [(ds, 0, 0)], True)
    assert t.values(0, 0)[0] is None and ds.cell_attributes == {(0, 0): {"EXCLUDED"}}
    doc.set_cell(t, ds, 0, 0, "")
    assert ds.cell_attributes == {}
    doc.set_cell(t, ds, 0, 0, "999")
    assert t.values(0, 0)[0] == 999.0
    doc.undo.undo()
    doc.undo.undo()  # the cleared cell's exclusion comes back with its value
    assert ds.cell_attributes == {(0, 0): {"EXCLUDED"}} and t.values(0, 0)[0] is None
    doc.set_cell(t, ds, 0, 0, "5")  # a value typed over an excluded one stays excluded
    assert ds.cell_attributes == {(0, 0): {"EXCLUDED"}}


# ------------------------------------------------------ significance brackets
def _stars_doc(style):
    from refract.ui.document import Document

    doc = Document.new()
    t = T.make("column", "Data 1", "y_single", 1, None, True)
    doc.add_table(t)
    ch = catalog.by_key("one_way")
    doc.add_analysis(t, ch, catalog.initial(ch), None)
    ng = NativeGraph("g", t, style, "mean_sd", stars="auto", show_ns=True)
    return doc, native.graph(doc.project, ng, doc.results, doc.source_of)


def test_horizontal_graphs_draw_their_brackets():
    _doc, g = _stars_doc("col_bar_h")
    assert g.horizontal and len(g.significance) == 3
    lay = qt.layout(g)
    items = {i.id: i for i in qt.text_items(g, lay)}
    assert {"sig.0", "sig.1", "sig.2"} <= set(items)
    for j, b in enumerate(g.significance):  # each label beside its bracket, between the two categories
        x0, y0, _x1, y1 = items[f"sig.{j}"].rect
        assert x0 >= lay.x(b["y"]) and min(lay.y(b["x1"]), lay.y(b["x2"])) <= (y0 + y1) / 2 <= max(lay.y(b["x1"]),
                                                                                                    lay.y(b["x2"]))
    hidden = [dict(b, hidden=True) for b in g.significance]
    with_b = qt.to_image(g, 2.0, lay=lay)
    g.significance = hidden
    assert with_b != qt.to_image(g, 2.0, lay=lay)  # the brackets are drawn


def test_no_zero_width_brackets_on_stacked_bars_or_replicate_lines():
    from refract.ui.document import Document

    doc = Document.new()
    t = T.make("grouped", "Data 1", "y_replicates", 3, None, True)
    doc.add_table(t, graph_style="grp_bars")
    ch = catalog.by_key("two_way")
    doc.add_analysis(t, ch, {**catalog.initial(ch), "compare": "COMPARE_CELLS", "test": "TUKEY"}, None)
    for style, n in (("grp_bars", 3), ("grp_stacked", 0), ("grp_rep_lines", 0)):
        g = native.graph(doc.project, NativeGraph("g", t, style, "mean_sd", show_ns=True), doc.results, doc.source_of)
        assert len(g.significance) == n, style
        assert all(abs(b["x2"] - b["x1"]) > 1e-6 for b in g.significance)


def test_fdr_stars_use_the_q_value():
    r = {"multipleComparisons": {"method": "FDR", "tests": {"col0": {"id": {"col": {"idx": 0}}, "value": {
        "col1": {"id": {"col": {"idx": 1}}, "value": {"pValueIndividual": {"value": 0.001},
                                                     "qValue": {"value": 0.03}}},
        "col2": {"id": {"col": {"idx": 2}}, "value": {"pValueAdjusted": {"value": 0.2},
                                                     "pValueIndividual": {"value": 0.01}}},
        "col3": {"id": {"col": {"idx": 3}}, "value": {"pValueIndividual": {"value": 0.04}}}}}}}}
    assert [p for _a, _b, p in native.comparisons(r)] == [0.03, 0.2, 0.04]


# ----------------------------------------------------------- empty middle row
def test_recomputed_centres_and_boxes_stay_on_their_rows():
    from refract.render import from_prism as FP

    rows = DataSet(None, [["A", "B", "C"]], role="RT")
    s1 = DataSet("S1", [["1", "", "100"], ["2", "", "200"], ["3", "", "300"]])
    s2 = DataSet("S2", [["4", "", "400"], ["5", "", "500"], ["9", "", "900"]])
    t = DataTable("T", "grouped", "y_replicates", [s1, s2], 3, replicates=3, row_titles=rows)
    g = build.from_table(t)
    FP._plot_centres(g, t, [{"plot": "median_range", "style": 0, "points": False}] * 2)
    assert g.series[0].ys == [2.0, None, 200.0] and g.series[1].err_hi == [9.0, None, 900.0]
    g = build.from_table(t)
    FP._grouped_boxes(g, t, [{"plot": None, "style": FP.BOX_STYLE, "points": False}] * 2)
    assert [b["med"] if b else None for b in g.series[0].box] == [2.0, None, 200.0]


# -------------------------------------------------------------------- waffle
def test_waffle_parts_are_told_apart():
    rows = DataSet(None, [["a", "b", "c", "d", "e"]], role="RT")
    t = DataTable("T", "parts_of_whole", "y_single", [DataSet("P", [["10", "", "30", "0", "60"]])], 5, row_titles=rows)
    g = native.graph(Project("prism", tables=[t]), NativeGraph("g", t, "waffle"))
    fills = [f for _n, _v, f in g.waffle["parts"]]
    assert len(fills) == 3 and all(a != b for a, b in itertools.pairwise(fills))
    t = DataTable("T", "parts_of_whole", "y_single", [DataSet("P", [["1"] * 12])], 12)
    fills = [f for _n, _v, f in native.graph(Project("prism", tables=[t]), NativeGraph("g", t, "waffle")).waffle["parts"]]
    assert all(a != b for a, b in itertools.pairwise(fills)) and len(set(fills)) > 2


# ---------------------------------------------------------------- info sheet
def test_info_view_shows_rich_text_constants_as_text():
    from refract.model.document import InfoSheet
    from refract.ui.views import InfoView

    info = InfoSheet("Info", [("Date", {"string": "2026-01-02", "version": 1, "formatting": []}), ("Who", "Someone")], "")
    view = InfoView(info)
    grid = view.widget(0)
    assert [grid.item(r, 1).text() for r in range(2)] == ["2026-01-02", "Someone"]


# ------------------------------------------------------- saves that fail
def test_failed_save_loses_nothing_on_the_next_save(tmp_path):
    from refract.ui.document import Document

    doc = Document.new()
    t = T.make("column", "Weights", sample=True)
    doc.add_table(t, with_graph=False)
    src = str(tmp_path / "src.prism")
    doc.save(src)

    doc = Document.open(src)
    t = doc.project.tables[0]
    ch = catalog.by_key("one_way")
    a = doc.add_analysis(t, ch, catalog.initial(ch))
    with pytest.raises(OSError):
        doc.save(str(tmp_path / "no_such_dir" / "x.prism"))
    assert doc.modified and a.uid is None and doc.written == {} and doc.path == src
    good = str(tmp_path / "out.prism")
    assert doc.save(good)
    assert [x.title for x in Document.open(good).project.analyses] == [a.title]
    assert not doc.modified and doc.path == good


def test_new_document_can_be_saved_after_a_failed_save(tmp_path, monkeypatch):
    from refract.ui import document as D

    doc = D.Document.new()
    t = T.make("column", "Weights", sample=True)
    doc.add_table(t)  # a table and its graph
    ch = catalog.by_key("one_way")
    doc.add_analysis(t, ch, catalog.initial(ch))
    with pytest.raises(OSError):
        doc.save(str(tmp_path / "no_such_dir" / "x.prism"))
    assert t.sheet_uid is None and doc.tables_written == {} and doc.project.native_graphs[0].prism_uid is None

    def boom(self, out):  # a failure inside the writers, after the tables were inserted
        raise RuntimeError("cannot write this analysis")

    monkeypatch.setattr(D.Document, "_write_analyses", boom)
    with pytest.raises(RuntimeError):
        doc.save(str(tmp_path / "a.prism"))
    assert t.sheet_uid is None and doc.tables_written == {} and all(d.uid is None for d in t.datasets)
    monkeypatch.undo()
    good = str(tmp_path / "b.prism")
    doc.save(good)
    back = D.Document.open(good)
    assert [x.title for x in back.project.tables] == ["Weights"] and len(back.project.analyses) == 1
    assert doc.save(good) == []  # nothing left to write


PZFX = "\r\n".join([  # noqa: FLY002 (one XML line per source line)
    '<?xml version="1.0" encoding="UTF-8"?><GraphPadPrismFile PrismXMLVersion="5.00">',
    "<Created>",
    ('<OriginalVersion CreatedByProgram="GraphPad Prism" CreatedByVersion="10.0.0" Login="" '
     'DateTime="2026-01-02T03:04:05-08:00"></OriginalVersion>'),
    "</Created>",
    "<TableSequence>",
    '<Ref ID="Table0" Selected="1"></Ref>',
    "</TableSequence>",
    '<Table ID="Table0" XFormat="none" TableType="OneWay" EVFormat="AsteriskAfterNumber">',
    "<Title>Weights</Title>",
    '<YColumn Width="81" Decimals="3" Subcolumns="1">',
    "<Title>Control</Title>",
    "<Subcolumn>",
    "<d>1.5</d>",
    "<d>2.25</d>",
    "</Subcolumn>",
    "</YColumn>",
    "</Table>",
    "</GraphPadPrismFile>",
    "",
]).encode("utf-8")


def test_failed_save_as_prism_leaves_a_pzfx_document_as_it_was(tmp_path):
    from refract.formats.pzfx_reader import read_pzfx
    from refract.ui.document import Document

    src = str(tmp_path / "doc.pzfx")
    with open(src, "wb") as f:
        f.write(PZFX)
    doc = Document.open(src)
    t = doc.project.tables[0]
    with pytest.raises(OSError):
        doc.save(str(tmp_path / "no_such_dir" / "x.prism"))
    assert doc.is_pzfx and doc.path == src and doc.source == PZFX and doc.new_tables == {} and t.sheet_uid is None
    doc.set_cell(t, t.datasets[0], 0, 0, "9.5")
    doc.save()  # the document's own .pzfx file, in place
    assert read_pzfx(src).tables[0].datasets[0].subcolumns[0][0] == "9.5"
    out = str(tmp_path / "doc.prism")
    doc.save(out)  # and the conversion still works afterwards
    assert not doc.is_pzfx and Document.open(out).project.tables[0].values(0, 0)[:2] == [9.5, 2.25]


def test_failed_write_keeps_the_file_that_was_there(tmp_path, monkeypatch):
    from refract.ui import document as D

    doc = D.Document.new()
    doc.add_table(T.make("column", "Weights", sample=True), with_graph=False)
    path = str(tmp_path / "doc.prism")
    doc.save(path)
    with open(path, "rb") as f:
        saved = f.read()
    t = doc.project.tables[0]
    doc.set_cell(t, t.datasets[0], 0, 0, "123")

    def full_disk(target, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(D, "write_atomic", full_disk)
    with pytest.raises(OSError):
        doc.save()
    with open(path, "rb") as f:
        assert f.read() == saved
    assert doc.modified and doc.source == saved
    monkeypatch.undo()
    doc.save()
    assert D.Document.open(path).project.tables[0].values(0, 0)[0] == 123.0
