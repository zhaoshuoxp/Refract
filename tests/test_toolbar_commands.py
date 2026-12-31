"""The toolbar's Sheet, Clipboard, Change, Arrange, Draw, Write and Text commands in the window, and what they leave
in the saved file (docs/ui-spec.md §1)."""

import os
from dataclasses import replace

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from refract.model import templates as T
from refract.model.document import LayoutItem
from refract.render import qt, rich


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    return qt.ensure_app()


@pytest.fixture
def w():
    from refract.ui import clipboard
    from refract.ui.main_window import MainWindow

    w = MainWindow()
    w.new_graph_style = "default"
    w.said = []
    w._no = lambda text: w.said.append(text) or False
    w.new_project(T.make("column", "Dose response", sample=True))
    w.show_sheet(("ngraphs", 0))
    yield w
    clipboard.leave()
    w.doc.undo.setClean()


def reopened(w, tmp_path, ref=None):
    path = str(tmp_path / "p.prism")
    assert w._save_to(path) is not False
    w.doc.undo.setClean()
    w.open_path(path)
    if ref is not None:
        w.show_sheet(ref)
    return w.current_view()


def anova(w):
    """A one-way ANOVA comparing every mean with every other."""
    w.analyze(w.doc.project.tables[0], "one_way", {}, None)
    w.show_sheet(("ngraphs", 0))


# ------------------------------------------------------------------ sheet
def test_highlight_and_notes_are_saved(w, tmp_path):
    from refract.ui.sheet_commands import COLORS

    for ref in (("ngraphs", 0), ("tables", 0)):
        w.show_sheet(ref)
        assert w.a_highlight.isEnabled() and w.highlight_sheet(COLORS["Green"])
        assert w.add_note("blue")
        w.note_boxes[0].text.setPlainText(f"about {ref[0]}")
        w.keep_notes()
    row = next(it for it in w.sheet_items() if it.data(0, 0x0100) == ("tables", 0))
    assert row.background(0).color().name() == COLORS["Green"]
    reopened(w, tmp_path, ("tables", 0))
    m = w.doc.marks(w.doc.sheet("tables", 0))
    assert m.color[:7] == COLORS["Green"] and [(n.text, n.color) for n in m.notes] == [("about tables", "blue")]
    assert len(w.note_boxes) == 1 and w.note_boxes[0].text.toPlainText() == "about tables"
    assert w.doc.marks(w.doc.sheet("ngraphs", 0)).notes[0].text == "about ngraphs"
    w._note_closed(m.notes[0].uid)
    assert not w.note_boxes and w.highlight_sheet(None)
    w.doc.undo.undo()
    w.doc.undo.undo()
    assert w.doc.marks(w.doc.sheet("tables", 0)) == m and len(w.note_boxes) == 1


def test_typed_note_is_kept_when_another_sheet_is_shown(w):
    w.add_note()
    w.note_boxes[0].text.setPlainText("half written")
    w.show_sheet(("tables", 0))
    assert w.doc.marks(w.doc.sheet("ngraphs", 0)).notes[0].text == "half written"
    assert not w.note_boxes


def test_a_folded_note_shows_its_first_line(w):
    w.add_note()
    w.note_boxes[0].text.setPlainText("One\nTwo")
    w.note_boxes[0].fold.click()
    b = w.note_boxes[0]
    assert b.note.collapsed and b.text.isHidden() and b.first.text() == "One" and b.note.text == "One\nTwo"


def test_a_frozen_graph_keeps_its_data(w, tmp_path):
    t = w.doc.project.tables[0]
    before = [list(p) for s in w.current_view().graph.series for p in s.points]
    assert w.a_freeze.isEnabled() and w.freeze_sheet() and w.a_freeze.isChecked()
    w.doc.set_cells(t, [(t.datasets[0], 0, 0, "999")])
    w.show_sheet(("tables", 0))
    w.show_sheet(("ngraphs", 0))
    assert [list(p) for s in w.current_view().graph.series for p in s.points] == before
    v = reopened(w, tmp_path, ("ngraphs", 0))
    assert w.a_freeze.isChecked() and [list(p) for s in v.graph.series for p in s.points] == before
    assert w.freeze_sheet() and not w.a_freeze.isChecked()
    assert any(999.0 in p for s in w.current_view().graph.series for p in s.points)


# -------------------------------------------------------------- clipboard
def test_cut_copy_paste_follow_the_sheet(w):
    v = w.current_view()
    assert not w.a_cut.isEnabled() and w.a_copy.isEnabled()  # nothing of its own chosen; the picture can be copied
    key = v.add_text("Mine", edit=False)
    assert w.a_cut.isEnabled() and w._clipboard("cut") and not w.current_view().current_format().get("notes")
    assert w.a_paste.isEnabled() and w._clipboard("paste")
    notes = w.current_view().current_format()["notes"]
    assert key and [n["text"] for n in notes] == ["Mine"]
    w.analyze(w.doc.project.tables[0], "column_stats", {}, None)
    assert not w.a_cut.isEnabled() and not w.a_paste.isEnabled() and w.a_copy.isEnabled() and w._clipboard("copy")
    assert "Descriptive statistics" in QApplication.clipboard().text()


def test_paste_special(w):
    w.show_sheet(("tables", 0))
    v, t = w.current_view(), w.doc.project.tables[0]
    v.setCurrentIndex(v.model().index(0, 1))  # past the row titles
    second = v.model().text(0, 2)
    QApplication.clipboard().setText("11\t\t13\n")
    w._update_clipboard()
    assert w.a_paste_special.isEnabled() and w.paste_special("blanks")
    m = v.model()
    assert [m.text(0, c) for c in range(1, 4)] == ["11", second, "13"]
    assert w.paste_special("transpose") and [m.text(r, 1) for r in range(3)] == ["11", "", "13"]
    QApplication.clipboard().setText("New name\n5\n")
    assert w.paste_special("titles") and t.datasets[0].title == "New name"


# --------------------------------------------------------- resize, arrange
def test_resize_a_graph(w):
    a = w._axis_inches(w.current_view())
    assert w.a_resize.isEnabled() and w.resize_by(1.5)
    assert w._axis_inches(w.current_view()) == pytest.approx([x * 1.5 for x in a], abs=0.01)
    assert w._set_size(None) and w._axis_inches(w.current_view()) == pytest.approx(a, abs=0.01)


def test_lock_group_align_on_a_graph(w):
    v = w.current_view()
    keys = [v.add_text("one", edit=False)]
    keys.append(w.current_view().add_text("two\nlines", edit=False))
    v = w.current_view()
    v.canvas.select(keys[0])
    v.canvas.toggle_set(keys[1])
    assert w.a_group.isEnabled() and not w.a_ungroup.isEnabled() and w._align(0.0, None)
    v = w.current_view()
    boxes = [v.canvas.box_of(k) for k in keys]
    assert boxes[0][0] == pytest.approx(boxes[1][0], abs=0.6)
    assert w.group_chosen(True) and w.a_ungroup.isEnabled()
    v = w.current_view()
    v.canvas.select(None)
    v.canvas.select(keys[0])
    assert set(v.chosen()) == set(keys)  # one of a group stands for all
    assert w.lock_chosen() and w.a_lock.isChecked()
    at = [w.current_view().canvas.box_of(k) for k in keys]
    w._align(1.0, 1.0)
    assert [w.current_view().canvas.box_of(k) for k in keys] == at  # locked
    assert w.lock_chosen() and not w.a_lock.isChecked() and w.group_chosen(False) and not w.a_ungroup.isEnabled()


def test_lock_and_group_on_a_layout_are_saved(w, tmp_path):
    w.show_sheet(("tables", 0))
    w.new_layout()
    v = w.current_view()
    assert not w.a_export.isEnabled()
    ref = w.doc.graph_refs()[0][0]
    v.add_graph(ref)
    assert w.a_export.isEnabled()  # at once, without leaving the sheet
    v.add_graph(ref)
    v.canvas.choose([0, 1])
    assert w.a_group.isEnabled() and w.group_chosen(True) and w.lock_chosen()
    x = v.nl.items[0].x
    w._align(1.0, None)
    assert v.nl.items[0].x == x
    v = reopened(w, tmp_path, ("nlayouts", 0))
    assert [(i.locked, i.group) for i in v.nl.items] == [(True, 1), (True, 1)]
    v.canvas.choose([1])
    assert sorted(v.canvas.chosen) == [0, 1] and w._clipboard("copy") and w._clipboard("paste") and len(v.nl.items) == 4


# ---------------------------------------------------------- letters, risk
def test_letters_need_all_comparisons(w):
    assert w.a_letters.isEnabled() and not w.toggle_letters() and "every mean" in w.said[0]


def test_letters_and_their_options_are_saved(w, tmp_path):
    from refract.render import letters

    anova(w)
    assert w.show_letters(True, {"case": "lower"})
    v = reopened(w, tmp_path, ("ngraphs", 0))
    got = [b["label"] for b in v.graph.significance]
    assert len(got) == len(v.graph.series) and all(x and x == x.lower() for x in got)
    assert letters.DEFAULT["case"] == "upper" and w.show_letters(False)
    assert not any(b.get("letters") for b in w.current_view().graph.significance)


def test_groups_sharing_a_letter_do_not_differ():
    from refract.render import letters

    assert letters.compact_letters([3.0, 2.0, 1.0], {(0, 2)}) in (["A", "A B", "B"], ["A", "AB", "B"])
    assert letters.compact_letters([1.0, 2.0], set()) == ["A", "A"]


def test_number_at_risk(w):
    w.new_table(T.make("survival", "Trial", sample=True))
    w.show_sheet(w._current_ref() if w._current_ref()[0] == "ngraphs" else ("ngraphs", len(w.doc.project.native_graphs) - 1))
    assert w.a_risk.isEnabled()
    had = w.current_view().graph.risk is not None
    assert w.toggle_risk() and (w.current_view().graph.risk is not None) != had and w.a_risk.isChecked() != had
    w.show_sheet(("ngraphs", 0))
    assert not w.a_risk.isEnabled()


# ----------------------------------------------------------- linked values
def test_a_linked_value_follows(w, tmp_path):
    t = w.doc.project.tables[0]
    assert w.insert_info({"kind": "table"}) and w.current_view().graph.annotations[-1]["text"] == t.title
    assert w.insert_info({"kind": "project"}) or w.doc.project.name == ""
    w.analyze(t, "column_stats", {}, None)
    w.show_sheet(("ngraphs", 0))
    w.info_menu.aboutToShow.emit()
    labels = [a.text() for a in w.info_menu.actions()]
    assert any(x.startswith("Table Title") for x in labels) and any(x.startswith("Today") for x in labels)
    w.insert_info({"kind": "table"})
    v = reopened(w, tmp_path, ("ngraphs", 0))
    assert any(n.get("link") == {"kind": "table"} for n in v.current_format()["notes"])


# ------------------------------------------------------------------- texts
def test_turn_align_and_space_a_text(w, tmp_path):
    v = w.current_view()
    v.add_text("First line\nSecond", edit=False)
    assert w.a_left.isEnabled() and w.a_text_align.isEnabled() and w.a_spacing.isEnabled()
    w.align_actions["right"].trigger()
    w.spacing_actions[2.0].trigger()
    assert w.rotate_text(1)
    n = reopened(w, tmp_path, ("ngraphs", 0)).current_format()["notes"][-1]
    assert (n["align"], n["spacing"], n["angle"]) == ("right", 2.0, 90.0)


def test_turning_axis_texts(w):
    v = w.current_view()
    v.canvas.select("y.title")
    assert w.rotate_text(-1) and w.current_view().graph.y_axis.title_angle == 0
    assert w.rotate_text(1) and w.current_view().graph.y_axis.title_angle != 0
    w.current_view().canvas.select("x.labels")
    a = w.current_view().canvas.lay.label_angle
    assert w.rotate_text(1 if a < 90 else -1) and w.current_view().canvas.lay.label_angle != a


@pytest.mark.parametrize("n", ["column", "grouped", "heat"])
def test_added_text_shows_on_every_kind_of_graph(w, n):
    from refract.render import graph_types

    if n != "column":
        w.new_table(T.make("grouped", "Cells", sample=True))
        w.show_sheet(("ngraphs", len(w.doc.project.native_graphs) - 1))
    ng = w.current_view().ng
    kind = next(k.key for k in graph_types.types_for(n if n == "column" else "grouped")
                if (graph_types.is_heat(k) if n == "heat" else graph_types.is_horizontal(k)))
    w.doc.set_native_options(ng, style=kind)
    v = w.current_view()
    key = v.add_text("Here")
    v = w.current_view()
    assert key and v.canvas.box_of(key) is not None and v.canvas.editor is not None
    v.canvas.finish_edit(True)
    assert str(w.current_view().canvas.item(key).text) == "Here"


def test_scripts_of_a_whole_title(w, tmp_path):
    v = w.current_view()
    v.change_text("title", text="10x3")
    v = w.current_view()
    v.canvas.select("title")
    assert w._script("superscript") and rich.scripts(w.current_view().graph.title) == [[0, 4, 1]] and w.a_super.isChecked()
    assert w._script("superscript") and rich.scripts(w.current_view().graph.title) == []
    v = w.current_view()
    v.canvas.edit("title")
    v.canvas.editor.setSelection(2, 2)
    assert w._script("superscript")
    v.canvas.finish_edit(True)
    assert rich.scripts(reopened(w, tmp_path, ("ngraphs", 0)).graph.title) == [[2, 4, 1]]


# ---------------------------------------------------------------- printing
def test_every_sheet_prints(w, tmp_path):
    from PySide6.QtPrintSupport import QPrinter

    from refract.ui import printing

    w.analyze(w.doc.project.tables[0], "column_stats", {}, None)
    w.new_layout()
    w.current_view().add_graph(w.doc.graph_refs()[0][0])
    for ref in (("ngraphs", 0), ("nlayouts", 0), ("tables", 0), ("results", 0), ("infos", 0)):
        w.show_sheet(ref)
        assert w.a_print.isEnabled(), ref
        p = QPrinter(QPrinter.HighResolution)
        p.setOutputFormat(QPrinter.PdfFormat)
        out = tmp_path / f"{ref[0]}.pdf"
        p.setOutputFileName(str(out))
        assert printing.print_view(w.current_view(), p) >= 1 and out.stat().st_size > 500


def test_a_long_table_prints_on_several_pages():
    from refract.ui.printing import Block, split_columns, table_pages

    assert split_columns([10, 50, 50, 50], 1, 115) == [[0, 1, 2], [0, 3]]
    b = Block("T", [20.0, 300.0, 300.0], [[(1, 1, "a"), (2, 2, "b")]], [[str(i), "1", "2"] for i in range(100)], 1)
    assert len(table_pages(b, 500, 700)) == 6


def test_layout_items_compare_with_locks():
    a = LayoutItem("refract:x", 1.0, 2.0, 3.0, 4.0)
    assert replace(a, locked=True) != a
