"""The side bar, the bottom bar and the toolbar's commands (docs/ui-spec.md §1)."""

import itertools
import os
import sys

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from refract.model import templates as T
from refract.model.document import LayoutItem
from refract.render import qt, rich
from refract.ui import grid


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    return qt.ensure_app()


@pytest.fixture
def w():
    from refract.ui.main_window import MainWindow

    w = MainWindow()
    w.new_graph_style = "default"
    w.new_project(T.make("column", "Dose response", sample=True))
    w.new_table(T.make("grouped", "Knock-out", sample=True))
    yield w
    w.doc.undo.setClean()
    w.close()
    w.deleteLater()


def _shown(w):
    return [it.text(0) for it in w.sheet_items() if not it.isHidden()]


def test_search_shows_sheets_with_every_word(w):
    everything = _shown(w)
    w.side.search.setText("dose RESP")
    assert _shown(w) and all("Dose response" in t for t in _shown(w))
    w.side.search.setText("dose knock")
    assert _shown(w) == []
    w.side.search.setText("")
    assert _shown(w) == everything


def test_section_menu_and_folding(w):
    seen = []
    w._popup = lambda menu, _pos: seen.append([a.text() for a in menu.actions() if a.text()])
    w._section_menu("Graphs", None)
    assert seen[0][1:] == ["Show All in the Gallery", "Show Only This Section", "Show Every Section"]
    n = w.nav.topLevelItemCount()
    w._fold(lambda t: t == "Graphs")
    assert [w.nav.topLevelItem(i).isExpanded() for i in range(n)].count(True) == 1
    w._fold(lambda _t: True)
    assert all(w.nav.topLevelItem(i).isExpanded() for i in range(n))


def test_gallery_and_back(w, app):
    w.show_sheet(("tables", 0))
    w.show_gallery(True, "Graphs")
    g = w._gallery
    assert w.current_view() is g and g.count() == 2 and not w.a_export.isEnabled()
    while g._todo:
        g._next()
    g.sheetChosen.emit(("ngraphs", 1))
    assert w._current_ref() == ("ngraphs", 1) and w._gallery is None
    w.show_gallery(True)
    w.show_gallery(False)
    assert w._current_ref() == ("ngraphs", 1) and w.current_view() is not None


def test_bottom_bar_sheets_and_zoom(w):
    w.show_sheet(("ngraphs", 0))
    b = w.bottom
    assert b.kind_buttons["graphs"].isChecked() and b.sheets.count() == 2 and b.sheets.currentIndex() == 0
    b.sheetChosen.emit(b.sheets.itemData(1))
    assert w._current_ref() == ("ngraphs", 1)
    v = w.current_view()
    b.zoomChosen.emit(2.0)
    assert v.zoom_scale() == pytest.approx(2.0)
    w._zoom_by(0.5)
    assert v.zoom_scale() == pytest.approx(1.0)
    b.zoomChosen.emit(0.0)  # the whole page again
    assert v.zoom is None
    b.sectionChosen.emit("Data Tables")
    assert w._current_ref()[0] == "tables" and not w.a_zoom_in.isEnabled()


def test_delete_sheet_and_undo(w):
    w.show_sheet(("ngraphs", 0))
    p = w.doc.project
    first = p.native_graphs[0]
    assert w.a_delete_sheet.isEnabled() and w.delete_sheet()
    assert first not in p.native_graphs and len(p.native_graphs) == 1
    w.doc.undo.undo()
    assert p.native_graphs[0] is first and len(p.native_graphs) == 2


def test_quick_analysis_only_where_it_fits(w):
    w.show_sheet(("tables", 0))
    asked = []
    w._exec = lambda d: asked.append(d) or False
    for key, a in w.a_fits.items():
        assert not a.isEnabled()
        w.quick_analysis(key)  # a column table has no curve to fit
    assert asked == []
    w.new_table(T.make("xy", "Curve", sample=True))
    w.quick_analysis(next(k for k, a in w.a_fits.items() if a.isEnabled()))
    assert len(asked) == 1


def test_arrange_the_graphs_of_a_layout(w):
    w.new_layout()
    v = w.current_view()
    for ref, _ in w.doc.graph_refs():
        v.add_graph(ref)
    ref = v.nl.items[0].graph
    w.doc.set_layout(v.nl, "three", items=[LayoutItem(r, 50.0 + 20 * k, y, 200.0, 100.0) for k, (r, y) in
                                           enumerate(((ref, 40.0), (v.nl.items[-1].graph, 170.0), (ref, 500.0)))])
    v.canvas.choose([0])
    moved = v.nl.items[0].graph
    assert w._layout_order(front=True) and v.nl.items[-1].graph == moved and v.canvas.selected == 2
    assert w._layout_order(front=False) and v.nl.items[0].graph == moved
    assert w._align(1.0, None)
    it = v.nl.items[0]
    assert it.x + it.w == pytest.approx(v.nl.width - 36)
    assert w._align(None, 0.0) and v.nl.items[0].y == pytest.approx(36)
    assert w._distribute("y", "h")
    line = sorted(v.nl.items, key=lambda i: i.y)
    gaps = [b.y - a.y - a.h for a, b in itertools.pairwise(line)]
    assert gaps[0] == pytest.approx(gaps[1]) and line[0].y == pytest.approx(36) and line[2].y == pytest.approx(500)
    v.canvas.choose([])
    assert w._layout_order(front=True) is False  # nothing chosen


def test_symbols_scripts_and_boxed_text(w):
    w.show_sheet(("ngraphs", 0))
    v = w.current_view()
    before = len(v.graph.annotations)
    assert w.insert_symbol("\u03b1") and len(v.graph.annotations) == before + 1
    assert v.graph.annotations[-1]["text"] == "\u03b1"
    e = v.canvas.editor
    assert e is not None  # the symbol's text box is open for typing
    e.setText("IC50")
    e.setSelection(2, 2)
    assert w._script("subscript") and e.text() == "IC50" and w.a_sub.isChecked()
    v.canvas.finish_edit(True)
    v = w.current_view()
    note = v.graph.annotations[-1]["text"]
    assert note == "IC50" and rich.scripts(note) == [[2, 4, -1]]
    v.canvas.select(f"note.{len(v.current_format()['notes']) - 1}")
    assert w._script("superscript") and rich.scripts(w.current_view().graph.annotations[-1]["text"]) == [[0, 4, 1]]
    w.doc.undo.undo()
    assert rich.scripts(w.current_view().graph.annotations[-1]["text"]) == [[2, 4, -1]]
    shapes = len(v.graph.shapes)
    assert w.add_boxed_text() and len(w.current_view().graph.shapes) == shapes + 1


def test_toolbar_is_one_row_at_prisms_window_width(w):
    flow = w.ribbon.host.flow
    if sys.platform == "darwin":  # (elsewhere the system's font is wider)
        assert flow.heightForWidth(1392) == flow.heightForWidth(5000)
    assert flow.heightForWidth(700) > flow.heightForWidth(5000)  # a narrow window: further rows, nothing hidden


def test_table_header_fits_the_data_sets_titles(w):
    t = T.make("column", "Wide", sample=True)
    t.datasets[0].title = "A rather long data set title"
    w.new_table(t)
    v = w.current_view()
    k, end, title = next(g for g in v.horizontalHeader()._groups() if "rather long" in g[2])
    needed = v.horizontalHeader()._bold().horizontalAdvance(title)
    assert sum(v.columnWidth(c) for c in range(k, end + 1)) >= min(needed, grid.MAX_TITLE)
