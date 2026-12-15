"""Regression tests for the audit of graph-canvas editing, page layouts and layout files: typing in
the in-place editor through Qt's own event delivery, drawn objects after one is deleted, edits to
the significance brackets of Refract's own graphs, bracket legs, layout page sizes and damaged
x-refract/layouts.json files."""

import json
import os

import pytest

from refract.model import templates as T
from refract.render import qt


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    return qt.ensure_app()


def _window(app, kind="column", style="col_bar"):
    from refract.ui.main_window import MainWindow
    from refract.ui.views import NativeGraphView

    w = MainWindow()
    w.new_project(T.make(kind, "Data 1", sample=True))
    for ng in w.doc.project.native_graphs:
        if not ng.style:
            w.doc.set_native_options(ng, style=style)
    w.doc.undo.clear()
    items = [it for it in w.sheet_items() if it.data(0, 256) and it.data(0, 256)[0] == "ngraphs"]
    w.nav.setCurrentItem(items[-1])
    assert isinstance(w.current_view(), NativeGraphView)
    return w


def test_typing_in_the_canvas_editor_and_pressing_return(app):
    """Return in the editor redraws the graph from inside the editor's own key handler: the old
    canvas was deleted there and the app crashed (segmentation fault)."""
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    w = _window(app)
    w.resize(1200, 900)
    w.show()
    app.processEvents()
    key = w.current_view().add_text()
    c = w.current_view().canvas
    QTest.keyClicks(c.editor, "Hello")
    QTest.keyClick(c.editor, Qt.Key_Return)
    app.processEvents()
    assert key == "note.0" and w.current_view().current_format()["notes"][0]["text"] == "Hello"
    c = w.current_view().canvas
    c.edit("title")
    QTest.keyClicks(c.editor, "New title")
    QTest.keyClick(c.editor, Qt.Key_Return)
    app.processEvents()
    assert w.current_view().graph.title == "New title"
    w.doc.undo.setClean()
    w.close()


def test_drawn_objects_after_one_is_deleted(app, tmp_path):
    from refract.render import native
    from refract.ui.document import Document

    w = _window(app)
    for y in (10, 40, 70):
        w.current_view().add_shape("line", 10, y, 60, y)
    w.current_view().delete_text("shape.0")
    v = w.current_view()
    left, top = v.canvas.lay.plot[:2]
    hit = qt.object_at(v.graph, v.canvas.lay, left + 35, top + 40)
    v.change_object(hit, {"color": "#ff0000", "move": (0, 5)})
    v = w.current_view()
    assert [(s["y1"], s["color"]) for s in v.graph.shapes] == [(45.0, (255, 0, 0, 255)), (70.0, (0, 0, 0, 255))]
    v.delete_text(qt.object_at(v.graph, v.canvas.lay, left + 35, top + 70))
    v = w.current_view()
    assert [s["y1"] for s in v.graph.shapes] == [45.0]
    _fmt, new = __import__("refract.render.formatting", fromlist=["add_shape"]).add_shape(
        v.current_format(), "line", 0, 0, 5, 5)
    assert new == "shape.1"  # the id of a new object counts the drawn ones
    out = str(tmp_path / "shapes.prism")
    w.doc.save(out)
    d2 = Document.open(out)
    g2 = native.graph(d2.project, d2.project.native_graphs[0], d2.results, d2.source_of)
    assert [(s["y1"], s["color"]) for s in g2.shapes] == [(45.0, (255, 0, 0, 255))]
    w.doc.undo.setClean()
    w.close()


def test_bracket_leg_dragged_by_its_tip(app):
    w = _window(app)
    v = w.current_view()
    v.add_shape("bracket", 20.0, 30.0, 90.0, 30.0)
    v = w.current_view()
    v.change_object("shape.0", {"end": (4, 0.0, 12.0)})
    sh = w.current_view().graph.shapes[0]
    assert sh.get("leg2") and sh["leg2"] > 4
    w.doc.undo.setClean()
    w.close()


def test_edits_to_the_brackets_of_a_refract_graph_are_drawn(app):
    w = _window(app)
    w.analyze(w.doc.project.tables[0], "one_way", {})
    items = [it for it in w.sheet_items() if it.data(0, 256) and it.data(0, 256)[0] == "ngraphs"]
    w.nav.setCurrentItem(items[0])
    v = w.current_view()
    assert v.graph.significance
    v.change_text("sig.0", text="p = 0.01")
    v = w.current_view()
    assert v.graph.significance[0]["label"] == "p = 0.01"
    v.change_object("bracket.1", {"color": "#ff0000", "width": 3.0})
    v = w.current_view()
    assert v.graph.significance[1]["color"] == (255, 0, 0, 255) and v.graph.significance[1]["width"] == 3.0
    assert v.delete_text("bracket.0")
    assert w.current_view().graph.significance[0].get("hidden")
    w.doc.undo.setClean()
    w.close()


def test_delete_without_a_visible_effect_adds_no_undo_step(app):
    w = _window(app)
    v = w.current_view()
    before = w.doc.undo.index()
    assert v.delete_text("legend") is False
    assert w.doc.undo.index() == before and not w.doc.modified
    w.close()


def test_layout_page_size_list_keeps_one_custom_entry(app):
    from refract.ui.views import NativeGraphView  # noqa: F401 - the window builds the views

    w = _window(app)
    doc = w.doc
    nl = doc.add_layout("L", width=500.0, height=500.0, items=[])
    items = [it for it in w.sheet_items() if it.data(0, 256) and it.data(0, 256)[0] == "nlayouts"]
    w.nav.setCurrentItem(items[-1])
    v = w.current_view()
    for _ in range(3):
        v.refresh()
    texts = [v.page_size.itemText(i) for i in range(v.page_size.count())]
    assert sum(t.startswith("Custom") for t in texts) == 1 and nl.width == 500.0
    doc.undo.setClean()
    w.close()


@pytest.mark.parametrize("layouts", [
    {"layouts": [{"title": "L", "width": 0, "height": 792, "items": []}]},
    {"layouts": [{"title": "L", "width": "abc", "items": [{"graph": "x:y", "x": "a", "y": 1, "w": 2, "h": 3}]}]},
    {"layouts": [{"title": None, "items": [None, {"graph": "x:y"}]}]},
    {"layouts": "nope"},
    ["not", "a", "dict"],
])
def test_damaged_layout_files_still_open(app, tmp_path, layouts):
    from refract.formats import open_document
    from refract.formats.zipio import ZipArchive
    from refract.ui.document import Document

    doc = Document.new()
    doc.add_table(T.make("column", "Data 1", sample=True))
    path = str(tmp_path / "base.prism")
    doc.save(path)
    arc = ZipArchive.open(path)
    arc.put("x-refract/layouts.json", json.dumps(layouts).encode())
    bad = str(tmp_path / "bad.prism")
    arc.save(bad)
    proj = open_document(bad)
    for nl in proj.native_layouts:
        assert 72 <= nl.width <= 14400 and 72 <= nl.height <= 14400 and isinstance(nl.title, str)
