"""The Draw, Write and Text commands beyond a style key (a part of the main window): raised and lowered characters,
rotation, alignment and line spacing, the compact letter display, the number-at-risk table, linked values."""

from __future__ import annotations

import datetime

from PySide6.QtCore import QLocale
from PySide6.QtWidgets import QComboBox, QDialogButtonBox, QFormLayout, QMenu

from ..render import formatting, letters, links, rich
from . import look
from .views import scripted

ALIGNED = ("title", "x.title", "y.title")
MOST_ROWS = 40  # of a results table offered in the menu


def words(v) -> str:
    """A constant as shown: Prism may store it as rich text."""
    if isinstance(v, dict):
        v = v.get("string")
    return "" if v is None else str(v)


class LettersDialog(look.Dialog):
    def __init__(self, options: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Compact Letter Display")
        form = QFormLayout(self)
        self.boxes = {}
        for key, label, choices in (
                ("case", "Letters", (("upper", "A, B, C"), ("lower", "a, b, c"), ("number", "1, 2, 3"))),
                ("order", "First letter to", (("largest", "The largest mean"), ("smallest", "The smallest mean"))),
                ("apart", "Several letters", ((" ", "A B"), ("", "AB"), (",", "A,B")))):
            box = QComboBox()
            for v, text in choices:
                box.addItem(text, v)
            box.setCurrentIndex(max(0, box.findData(options.get(key, letters.DEFAULT[key]))))
            form.addRow(label, box)
            self.boxes[key] = box
        b = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        form.addRow(b)

    def options(self) -> dict:
        return {k: b.currentData() for k, b in self.boxes.items()}


class WriteCommands:
    def _write_menus(self) -> None:
        m = QMenu("Alignment", self)
        self.align_actions = {}
        for k, label in (("left", "Left"), ("center", "Center"), ("right", "Right")):
            a = m.addAction(label, lambda k=k: self._text_style(align=k))
            a.setCheckable(True)
            self.align_actions[k] = a
        self.a_text_align.setMenu(m)
        m = QMenu("Line Spacing", self)
        self.spacing_actions = {}
        for s in formatting.SPACINGS:
            a = m.addAction({1.0: "Single", 2.0: "Double", 3.0: "Triple"}.get(s, f"{s:g} lines"),
                            lambda s=s: self._text_style(spacing=None if s == 1.0 else s))
            a.setCheckable(True)
            self.spacing_actions[s] = a
        self.a_spacing.setMenu(m)
        self.info_menu = QMenu("Insert Info", self)
        self.info_menu.aboutToShow.connect(self._fill_info_menu)
        self.a_info.setMenu(self.info_menu)
        self.letters_menu = QMenu("Compact Letter Display", self)
        self.letters_menu.addAction("Show the Letters", lambda: self.show_letters(True))
        again = self.letters_menu.addAction("Show Brackets and Stars Again", lambda: self.show_letters(False))
        self.letters_menu.aboutToShow.connect(lambda: again.setEnabled(self._letters_shown(self._graph_view()) is not None))
        self.letters_menu.addSeparator()
        self.letters_menu.addAction("Options\u2026", self.letters_dialog)

    # ------------------------------------------------------------ scripts, turning
    def _script(self, kind: str) -> bool:
        """Raise or lower the characters selected in the text being typed (none: what is typed next); without a
        text being typed, the whole selected text."""
        way = 1 if kind == "superscript" else -1
        v = self._graph_view()
        if v is None:
            return False
        if v.canvas.editor is not None:
            return v.canvas.script(way)
        t = v.canvas.item(v.selected_text())
        if t is None or not t.text:
            self._text_controls(v)
            return False
        whole = {x.script for x in rich.looks_of(t.text)} == {way}  # again: back on the line
        return v.change_text(t.id, exact=True, text=rich.with_scripts(t.text, []) if whole else
                             scripted(t.text, 0, len(t.text), way))

    def _turnable(self, v, key: str | None) -> bool:
        if v is None or key is None:
            return False
        if key.startswith(("note.", "ann.")) or key == "y.title":
            return not (key == "y.title" and v.canvas.lay.horizontal)
        return key == "x.labels" and v.graph.x_axis.numbers and not v.canvas.lay.horizontal

    def rotate_text(self, way: int) -> bool:
        """Turn the selected text a quarter left (1) or right (-1); category labels by 45 degrees."""
        v = self._graph_view()
        key = v.selected_text() if v is not None else None
        if not self._turnable(v, key):
            return False
        if key == "y.title":  # it reads along its axis or left to right
            flat = v.graph.y_axis.title_angle == 0
            return v.set_format(formatting.merged(v.current_format(), ["y"], {"title_angle": 90 if flat else 0}))
        if key == "x.labels":
            now = v.canvas.lay.label_angle
            new = min(90.0, max(0.0, now + 45.0 * way))
            return new != now and v.set_format(formatting.merged(v.current_format(), ["x"], {"angle": new}))
        t = v.canvas.item(key)
        angle = (-t.angle + 90.0 * way + 180.0) % 360.0 - 180.0
        return v.change_text(key, angle=180.0 if angle == -180.0 else angle)

    def _update_text_commands(self, v, state: dict | None) -> None:
        """Rotation, alignment, spacing and scripts for the selected text."""
        key = state["key"] if state is not None else None
        t = v.canvas.item(key) if key is not None else None
        words_ = t is not None and bool(t.text) or (v is not None and state is not None and v.canvas.editor is not None)
        for a in (self.a_super, self.a_sub):
            a.setEnabled(bool(words_))
        way = 0
        if words_:
            looks = {x.script for x in rich.looks_of(t.text)} if v.canvas.editor is None else {v.canvas.script_state()}
            way = looks.pop() if len(looks) == 1 else 0
        self.a_super.setChecked(way == 1)
        self.a_sub.setChecked(way == -1)
        for a in (self.a_left, self.a_right):
            a.setEnabled(self._turnable(v, key))
        free = key is not None and key.startswith(("note.", "ann."))
        self.a_text_align.setEnabled(key in ALIGNED or free)
        self.a_spacing.setEnabled(key == "legend" or ((key in ALIGNED or free) and t is not None and "\n" in t.text))
        for k, a in self.align_actions.items():
            a.setChecked(state is not None and (state.get("align") or "center") == k)
        for s, a in self.spacing_actions.items():
            a.setChecked(state is not None and abs((state.get("spacing") or 1.0) - s) < 0.01)

    # ------------------------------------------------------------- letters, risk
    def _letters_source(self, v):
        """The analysis whose comparisons give the shown graph's letters."""
        if v is None or v.graph.family not in ("column", "grouped"):
            return None
        from ..render import from_prism

        ng = getattr(v, "ng", None)
        t = ng.table if ng is not None else next(iter(from_prism.source_tables(self.doc.project, v.index,
                                                                               self.doc.archive)), None)
        return letters.source(self.doc.project, t, self.doc.results, self.doc.source_of, v.graph) if t is not None else None

    def _prism_letters(self, v) -> dict | None:
        """The options of the letters a file's graph came with."""
        return self.doc.prism_letters(v.index) if v is not None and getattr(v, "ng", None) is None else None

    def _letters_shown(self, v) -> dict | None:
        """The options of the letters the shown graph has; None: it has none."""
        if v is None:
            return None
        own = (v.current_format() or {}).get("letters")
        return (self._prism_letters(v) or None) if own is None else own or None

    def toggle_letters(self) -> bool:
        """The letters over the groups; with them shown, their options (as a second click does in Prism)."""
        v = self._graph_view()
        if self._letters_shown(v) is not None:
            return self.letters_dialog()
        return self.show_letters(True)

    def show_letters(self, on: bool, options: dict | None = None) -> bool:
        v = self._graph_view()
        if v is None:
            return False
        if on and self._letters_source(v) is None:
            return self._no("Letters need an analysis of this table that compares every mean with every other mean: "
                            "Analyze \u25b8 one-way ANOVA (or two-way ANOVA, all cell means, for a graph with the "
                            "groups side by side) with multiple comparisons.")
        fmt = letters.switched(v.current_format(), on, options)
        if not on and self._prism_letters(v):
            fmt["letters"] = False
        return v.set_format(fmt)

    def letters_dialog(self) -> bool:
        v = self._graph_view()
        if v is None:
            return False
        d = LettersDialog(self._letters_shown(v) or {}, self)
        return self._exec(d) and self.show_letters(True, d.options())

    def toggle_risk(self) -> bool:
        """The table of the subjects still at risk under a survival graph."""
        v = self._graph_view()
        if v is None or v.graph.family != "survival":
            return False
        return v.set_format({**(v.current_format() or {}), "risk": v.graph.risk is None})

    # ------------------------------------------------------------- linked values
    def _fill_info_menu(self) -> None:
        m = self.info_menu
        look.empty_menu(m)
        if self.doc is None:
            return
        p = self.doc.project
        v = self._graph_view()
        if v is None:
            return
        for sheet in p.infos:
            named = [(n, words(x)) for n, x in sheet.constants if words(n).strip() and words(x).strip()]
            if named:
                sub = m.addMenu(sheet.title or "Info")
                for n, x in named:
                    sub.addAction(f"{words(n)}: {x}", lambda n=n, s=sheet: self.insert_info(
                        {"kind": "info", "sheet": s.title, "name": n}))
        m.addSeparator()
        t = self._plotted_table(v)
        if t is not None:
            m.addAction(f"Table Title: {t.title}", lambda: self.insert_info({"kind": "table"}))
        if p.name:
            m.addAction(f"Project Name: {p.name}", lambda: self.insert_info({"kind": "project"}))
        today = QLocale().toString(datetime.date.today(), QLocale.FormatType.LongFormat)
        m.addAction(f"Today's Date: {today}", lambda: self.insert_info(None, today))
        m.addSeparator()
        for a in p.analyses:
            src = self.doc.source_of(a)
            if src is not None and src[0] is t:
                self._result_menu(m.addMenu(a.title), a)

    def _plotted_table(self, v):
        from ..render import from_prism

        ng = getattr(v, "ng", None)
        return ng.table if ng is not None else next(iter(from_prism.source_tables(
            self.doc.project, v.index, self.doc.archive)), None)

    def _result_menu(self, m: QMenu, a) -> None:
        """An analysis's results pages, filled when opened."""
        def fill():
            if m.actions():
                return
            for pi, page in enumerate(links.pages(a, self.doc.results)):
                for ti, t in enumerate(page.tables):
                    sub = m.addMenu(t.title or page.name)
                    for ri, row in [(i, r) for i, r in enumerate(t.rows) if any(c.strip() for c in r.cells)][:MOST_ROWS]:
                        def insert(c=0, pi=pi, ti=ti, ri=ri):
                            self.insert_info(links.to_cell(self.doc.project, a, self.doc.results, pi, ti, ri, c))

                        if len(row.cells) == 1:
                            sub.addAction(f"{row.label}: {row.cells[0]}", insert)
                            continue
                        cells = sub.addMenu(row.label)
                        for c, text in enumerate(row.cells):
                            if text.strip():
                                head = t.columns[c] if c < len(t.columns) else ""
                                cells.addAction(f"{head}: {text}" if head else text,
                                                lambda c=c, insert=insert: insert(c))
            if not m.actions():
                m.addAction("(no results)").setEnabled(False)

        m.aboutToShow.connect(fill)

    def insert_info(self, link: dict | None, text: str | None = None) -> bool:
        """A value as a text box that follows it; into the text being typed, as it is now."""
        v = self._graph_view()
        if v is None:
            return False
        if link is not None:
            text = links.value(link, self.doc.project, self._plotted_table(v), self.doc.results, self.doc.project.name)
        if not text:
            return False
        if v.canvas.editor is not None:
            v.canvas.editor.insert(text)
            return True
        return v.add_text(text, edit=False, link=link) is not None
