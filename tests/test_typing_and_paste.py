"""Real key presses and clicks in the window: commands given while something is being typed, moving through the grid,
the clipboard, and printing."""

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from refract.formats import open_document
from refract.model import templates as T
from refract.render import qt


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    return qt.ensure_app()


@pytest.fixture
def w(monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from refract.ui import clipboard
    from refract.ui.main_window import MainWindow

    for name in ("question", "information", "warning", "critical"):  # a box would wait for an answer
        monkeypatch.setattr(QMessageBox, name, lambda *a, **k: QMessageBox.Discard)
    w = MainWindow()
    w.new_graph_style = "default"
    w._no = lambda text: False
    w.new_project(T.make("column", "Data", sample=True))
    w.resize(1300, 800)
    w.show()
    w.activateWindow()
    w.show_sheet(("tables", 0))
    QTest.qWait(30)
    yield w
    clipboard.leave()
    if w.doc is not None:
        w.doc.undo.setClean()
    w.close()


def click(v, r, c):
    QTest.mouseClick(v.viewport(), Qt.LeftButton, Qt.NoModifier, v.visualRect(v.model_.index(r, c)).center())


def keys(w, *what):
    """Texts are typed, keys pressed, wherever the window sends them."""
    for x in what:
        for k in x if isinstance(x, str) else [x]:
            QTest.keyClick(w.windowHandle(), k)
        QTest.qWait(10)


def column(v, c, n=4):
    return [v.model_.text(r, c) for r in range(n)]


def at(v):
    return v.currentIndex().row(), v.currentIndex().column()


# ------------------------------------------------------------------ the grid
def test_typing_goes_on_in_the_next_cell(w):
    v = w.current_view()
    click(v, 0, 1)
    keys(w, "55", Qt.Key_Down)
    assert at(v) == (1, 1)
    keys(w, "44", Qt.Key_Down)
    assert column(v, 1, 2) == ["55", "44"] and at(v) == (2, 1)
    click(v, 0, 1)
    keys(w, "77", Qt.Key_Tab)
    keys(w, "66", Qt.Key_Tab)
    assert [v.model_.text(0, c) for c in (1, 2)] == ["77", "66"] and at(v)[0] == 0


def test_a_half_typed_cell_is_part_of_what_is_saved(w, tmp_path):
    path = str(tmp_path / "p.prism")
    assert w._save_to(path) is not False
    w.show_sheet(("tables", 0))
    v = w.current_view()
    click(v, 0, 1)
    keys(w, "123")
    w.save()
    assert open_document(path).tables[0].datasets[0].subcolumns[0][0] == "123" and not w.doc.modified


def test_a_table_command_keeps_the_half_typed_cell(w):
    v = w.current_view()
    click(v, 2, 1)
    keys(w, "777")
    v.actions_["row_above"].trigger()
    QTest.qWait(10)
    assert column(v, 1, 4)[2:] == ["", "777"]


def test_paste_starts_at_the_top_left_of_what_is_selected(w):
    v = w.current_view()
    before = [column(v, c, 6) for c in (1, 2)]
    p = [v.visualRect(v.model_.index(*x)).center() for x in ((0, 1), (2, 2))]
    QTest.mousePress(v.viewport(), Qt.LeftButton, Qt.NoModifier, p[0])
    QTest.mouseMove(v.viewport(), p[1])
    QTest.mouseRelease(v.viewport(), Qt.LeftButton, Qt.NoModifier, p[1])
    keys_ = Qt.ControlModifier
    QTest.keyClick(v, Qt.Key_C, keys_)
    QTest.keyClick(v, Qt.Key_V, keys_)
    assert [column(v, c, 6) for c in (1, 2)] == before


def test_quoted_cells_are_read_as_a_spreadsheet_writes_them(w):
    v = w.current_view()
    v.setCurrentIndex(v.model_.index(0, 0))
    QApplication.clipboard().setText('"a ""b"""\t1\n"x\ny"\t2\n')
    v.paste_clipboard()
    assert column(v, 1, 2) == ["1", "2"]
    assert v.model_.text(0, 0) == 'a "b"' and v.model_.text(1, 0).split() == ["x", "y"]


def test_deleting_nothing_is_no_step(w):
    v = w.current_view()
    w.doc.undo.setClean()
    click(v, 20, 1)
    keys(w, Qt.Key_Delete)
    assert not w.doc.modified


# ------------------------------------------------------------------ texts on a graph
@pytest.fixture
def typing(w):
    """A graph with a text box saved as "x", being typed in."""
    w.show_sheet(("ngraphs", 0))
    w.current_view().add_text("x", edit=False)
    w.doc.undo.setClean()
    c = w.current_view().canvas
    c.select("note.0")
    c.edit("note.0")
    c.editor.selectAll()
    QTest.keyClicks(c.editor, "typed")
    return w


def notes(w):
    return [n["text"] for n in w.current_view().current_format().get("notes", [])]


def test_undo_while_typing_takes_back_the_typing_only(typing):
    typing.a_undo.trigger()
    QTest.qWait(20)
    assert notes(typing) == ["x"]
    typing.a_redo.trigger()
    QTest.qWait(20)
    assert notes(typing) == ["typed"]


@pytest.mark.parametrize("command", ["resize", "lock", "bold", "add text", "highlight", "copy graph"])
def test_a_command_keeps_what_is_being_typed(typing, command):
    w = typing
    {"resize": lambda: w.resize_by(1.5), "lock": w.a_lock.trigger, "bold": w.a_bold.trigger,
     "add text": w.a_add_text.trigger, "highlight": lambda: w.highlight_sheet("#ffe680"),
     "copy graph": w.a_copy_graph.trigger}[command]()
    QTest.qWait(20)
    w.show_sheet(("ngraphs", 0))
    assert notes(w)[0] == "typed"
    assert w.current_view().canvas.width() > 0  # the canvas shown is a live one


def test_text_being_typed_is_asked_about_and_saved(typing, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    w = typing
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(w.doc.modified) or QMessageBox.Cancel)
    w.close_document()
    assert w.doc is not None and asked == [True] and notes(w) == ["typed"]
    assert w._save_to(str(tmp_path / "t.prism")) is not False
    assert open_document(str(tmp_path / "t.prism")).native_graphs[0].format["notes"][0]["text"] == "typed"


# ------------------------------------------------------------------ printing
def test_a_print_does_not_depend_on_the_printers_resolution(w):
    """Text sizes are sizes on paper, not in the printer's dots."""
    from PySide6.QtGui import QColor, QImage, QPainter

    from refract.ui import printing

    w.show_sheet(("ngraphs", 0))
    ink = []
    for dpi in (72, 1200):
        im = QImage(540, 720, QImage.Format_RGB32)
        im.setDotsPerMeterX(round(dpi / 0.0254))
        im.setDotsPerMeterY(round(dpi / 0.0254))
        im.fill(QColor("white"))
        p = QPainter(im)
        printing.pages(w.current_view(), 540, 720)[0](p, 540, 720)
        p.end()
        ink.append(sum(im.pixelColor(x, y).lightness() < 128 for x in range(540) for y in range(720)))
    assert ink[0] > 200 and abs(ink[0] - ink[1]) < 0.1 * ink[0]
