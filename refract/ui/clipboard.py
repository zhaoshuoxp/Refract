"""Cut, copy and paste for every kind of sheet (a part of the main window). A text being typed comes first; a data
table exchanges blocks of cells; a graph its text boxes and drawn objects (or a picture of itself); a layout its
graphs (or a picture of the page); results and info sheets give their text."""

from __future__ import annotations

import copy
import json

from PySide6.QtCore import QMimeData
from PySide6.QtWidgets import (
    QApplication,
    QLineEdit,
    QPlainTextEdit,
    QTableView,
    QTreeWidget,
)

from ..model.document import LayoutItem
from . import prefs
from .layout_view import NativeLayoutView, _Base
from .views import GraphView, InfoView, ReportPage, ResultView, TableSheet

OBJECTS = "application/x-refract-objects"  # a graph's text boxes and drawn objects
ITEMS = "application/x-refract-layout-items"
STEP = 12.0  # pt: a pasted copy lies beside its original
SPECIAL = {"transpose": "Transposed (Rows Become Columns)", "blanks": "Without Blank Cells (Keep What Is There)",
           "titles": "First Row as Data Set Titles"}


def at_dpi(img, dpi: float):
    """A picture for the clipboard that says how large it is: programs paste it in the graph's own size."""
    img.setDotsPerMeterX(round(dpi / 0.0254))
    img.setDotsPerMeterY(round(dpi / 0.0254))
    return img


def cells_text(view) -> str:
    """The selected cells of a table view (all when none is) as tab-separated text."""
    m = view.model()
    chosen = view.selectedIndexes()
    rows = sorted({i.row() for i in chosen}) or range(m.rowCount())
    cols = sorted({i.column() for i in chosen}) or range(m.columnCount())
    return "\n".join("\t".join(str(m.index(r, c).data() or "") for c in cols) for r in rows) + "\n"


def tree_text(tree: QTreeWidget) -> str:
    items = tree.selectedItems()
    if not items:
        items, todo = [], [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
        while todo:
            it = todo.pop(0)
            items.append(it)
            todo[:0] = [it.child(i) for i in range(it.childCount())]
    return "\n".join("\t".join(it.text(c) for c in range(tree.columnCount())) for it in items) + "\n"


def leave() -> None:
    """At the program's end: what was copied here stays on the clipboard as a plain picture or text (Qt crashes while
    it closes with a data object made in Python still on the clipboard)."""
    clip = QApplication.clipboard()
    mime = clip.mimeData()
    if mime is None or not (mime.hasFormat(ITEMS) or mime.hasFormat(OBJECTS)):
        return
    if mime.hasImage():
        clip.setImage(clip.image())
    elif mime.hasText():
        clip.setText(mime.text())
    else:
        clip.clear()


class ClipboardCommands:
    def _clip_mime(self) -> QMimeData | None:
        return QApplication.clipboard().mimeData()

    def _typing_in(self, v=None):
        """The text field in use over or in the shown sheet: a floating note, a cell, a value of the Format panel
        (not the text typed on a graph: its canvas looks after that)."""
        w = QApplication.focusWidget()
        if not isinstance(w, QLineEdit | QPlainTextEdit) or w.isReadOnly() or w.objectName() == "textEditor":
            return None
        v = v or self.current_view() if self.doc is not None else None
        homes = [*self.note_boxes, *([v] if v is not None else [])]
        return w if any(h.isAncestorOf(w) for h in homes) else None

    def _focus_moved(self, _old, _new) -> None:
        """Cut and Copy follow what is selected in the text field in use."""
        was, w = getattr(self, "_field", None), self._typing_in() if self.doc is not None else None
        if w is was:
            return
        if was is not None:
            try:
                was.selectionChanged.disconnect(self._update_clipboard)
            except RuntimeError:  # gone with its sheet
                pass
        self._field = w
        if w is not None:
            w.selectionChanged.connect(self._update_clipboard)
        self._update_clipboard()

    def _clip_state(self, v) -> tuple[bool, bool, bool]:
        """What Cut, Copy and Paste can do on the shown sheet now."""
        mime = self._clip_mime()
        text = mime is not None and mime.hasText() and bool(mime.text())
        field = self._typing_in(v)
        if field is not None:
            some = field.hasSelectedText() if isinstance(field, QLineEdit) else field.textCursor().hasSelection()
            return some, some, text
        if isinstance(v, GraphView):
            if v.canvas is None:
                return False, False, False
            if v.canvas.editor is not None:
                some = v.canvas.editor.hasSelectedText()
                return some, some, text
            return bool(self._own_objects(v)), True, text or (mime is not None and mime.hasFormat(OBJECTS))
        if isinstance(v, TableSheet):
            return not v.read_only, True, text and not v.read_only
        if isinstance(v, NativeLayoutView):
            return bool(v.canvas.chosen), v.graph is not None, mime is not None and mime.hasFormat(ITEMS)
        if isinstance(v, _Base):
            return False, v.graph is not None, False
        return False, isinstance(v, ResultView | InfoView), False

    def _update_clipboard(self) -> None:
        v = self.current_view() if self.doc is not None else None
        for a, on in zip((self.a_cut, self.a_copy, self.a_paste), self._clip_state(v), strict=True):
            a.setEnabled(on)
        self.a_paste_special.setEnabled(isinstance(v, TableSheet) and self.a_paste.isEnabled() and
                                        self._typing_in(v) is None)

    @staticmethod
    def _own_objects(v) -> list[str]:
        """The chosen objects that can be taken away and put elsewhere: text boxes and drawn objects, back to front."""
        return sorted((k for k in v.chosen() if k.startswith(("note.", "shape."))),
                      key=lambda k: (k.partition(".")[0], int(k.partition(".")[2])))

    def _clipboard(self, what: str) -> bool:
        v = self.current_view()
        field = self._typing_in(v)
        if field is not None:
            getattr(field, what)()
            return True
        if isinstance(v, TableSheet):
            v.actions_[what].trigger()
            return True
        if isinstance(v, GraphView) and v.canvas is not None:
            if v.canvas.editor is not None:
                v.canvas.clip(what)
                return True
            return {"cut": self._cut_objects, "copy": self._copy_objects, "paste": self._paste_objects}[what](v)
        if isinstance(v, NativeLayoutView):
            return {"cut": self._cut_items, "copy": self._copy_items, "paste": self._paste_items}[what](v)
        if what == "copy" and isinstance(v, _Base):
            return self._copy_page(v)
        if what == "copy" and isinstance(v, ResultView | InfoView):
            return self._copy_words(v)
        return False

    # ---------------------------------------------------------------- graphs
    def _copy_objects(self, v) -> bool:
        keys = self._own_objects(v)
        if not keys:
            t = v.canvas.item(v.canvas.selected)
            if t is not None and t.text:  # a title, a label: its words
                QApplication.clipboard().setText(str(t.text))
                return True
            return self.copy_graph()
        fmt = v.current_format()
        from ..render import formatting

        out = []
        for k in keys:
            if k.startswith("note."):
                out.append({"note": copy.deepcopy(fmt["notes"][int(k[5:])])})
            else:
                slot = formatting._shape_slot(fmt.get("shapes") or [], k)
                if slot is not None:
                    out.append({"shape": copy.deepcopy(fmt["shapes"][slot])})
        mime = QMimeData()
        mime.setData(OBJECTS, json.dumps(out).encode("utf-8"))
        words = [o["note"].get("text", "") for o in out if "note" in o]
        if words:
            mime.setText("\n".join(words))
        QApplication.clipboard().setMimeData(mime)
        self._update_clipboard()
        return True

    def _cut_objects(self, v) -> bool:
        keys = self._own_objects(v)
        if not keys:
            return False
        self._copy_objects(v)
        from ..render import formatting

        fmt = v.current_format()
        for k in sorted(keys, key=lambda k: -int(k.partition(".")[2])):  # the last first: ids count from the front
            fmt = formatting.remove_object(fmt, k)
        v.canvas.select(None)
        return v.set_format(fmt)

    def _paste_objects(self, v) -> bool:
        from ..render import formatting

        mime = self._clip_mime()
        if mime is None:
            return False
        if not mime.hasFormat(OBJECTS):
            text = mime.text().strip("\r\n")
            return bool(text) and v.add_text(text.replace("\r\n", "\n").replace("\r", "\n"), edit=False) is not None
        try:
            objects = json.loads(bytes(mime.data(OBJECTS).data()))
        except ValueError:
            return False
        fmt = copy.deepcopy(v.current_format() or {})
        keys = []
        for o in objects:
            if isinstance(o.get("note"), dict):
                n = o["note"]
                fmt, key = formatting.add_note(fmt, (n.get("x") or 0.0) + STEP, (n.get("y") or 0.0) + STEP, "")
                fmt["notes"][-1] = {**n, **{k: fmt["notes"][-1][k] for k in ("x", "y")}}
                keys.append(key)
            elif isinstance(o.get("shape"), dict) and o["shape"].get("kind") in formatting.SHAPES:
                s = o["shape"]
                fmt, key = formatting.add_shape(fmt, s["kind"], *((s.get(k) or 0.0) + STEP for k in ("x1", "y1", "x2", "y2")))
                fmt["shapes"][-1] = {**s, **{k: fmt["shapes"][-1][k] for k in ("x1", "y1", "x2", "y2")}}
                keys.append(key)
        return bool(keys) and v._set_chosen(fmt, keys)

    # --------------------------------------------------------------- layouts
    def _copy_page(self, v) -> bool:
        from ..render import page as PG

        if v.page is None:
            return False
        dpi = prefs.get("pictures/dpi")
        QApplication.clipboard().setImage(at_dpi(PG.to_image(v.page, dpi / 72, clear=prefs.get("pictures/clear")), dpi))
        self.statusBar().showMessage("Layout copied as a picture", 5000)
        return True

    def _copy_items(self, v) -> bool:
        items = [v.nl.items[i] for i in v.canvas.chosen if i < len(v.nl.items)]
        if not items:
            return self._copy_page(v)
        mime = QMimeData()
        mime.setData(ITEMS, json.dumps([{"graph": i.graph, "x": i.x, "y": i.y, "w": i.w, "h": i.h}
                                        for i in items]).encode("utf-8"))
        if len(items) == 1:  # a picture of the graph for other programs
            g = v._graphs.get(items[0].graph)
            if g is not None and not isinstance(g, str):
                from ..render import qt as Q

                lay = Q.layout(g)
                dpi = prefs.get("pictures/dpi")
                mime.setImageData(at_dpi(Q.to_image(g, dpi / 72, lay=lay, margins=Q.overflow(g, lay),
                                                    clear=prefs.get("pictures/clear")), dpi))
        QApplication.clipboard().setMimeData(mime)
        self._update_clipboard()
        return True

    def _cut_items(self, v) -> bool:
        if not v.canvas.chosen:
            return False
        self._copy_items(v)
        v.remove_item(v.canvas.chosen[0])
        return True

    def _paste_items(self, v) -> bool:
        mime = self._clip_mime()
        if mime is None or not mime.hasFormat(ITEMS):
            return False
        known = {ref for ref, _t in self.doc.graph_refs()}
        try:
            new = [LayoutItem(str(j["graph"]), float(j["x"]) + STEP, float(j["y"]) + STEP, float(j["w"]), float(j["h"]))
                   for j in json.loads(bytes(mime.data(ITEMS).data()))]
        except (ValueError, KeyError, TypeError):
            return False
        new = [i for i in new if i.graph in known]  # a graph of another project is not here
        if not new:
            self.statusBar().showMessage("The copied graphs belong to another project", 6000)
            return False
        n = len(v.nl.items)
        done = self.doc.set_layout(v.nl, "Paste graphs", items=[*copy.deepcopy(v.nl.items), *new])
        v.canvas.choose(list(range(n, n + len(new))))
        return done

    # ------------------------------------------------------- results and info
    def _copy_words(self, v) -> bool:
        w = v.tabs.currentWidget() if isinstance(v, ResultView) else (
            next((x for x in (v.widget(i) for i in range(v.count())) if x.hasFocus()), v.widget(0)))
        if isinstance(w, ReportPage | TableSheet):
            w.copy()
        elif isinstance(w, QPlainTextEdit):
            QApplication.clipboard().setText(w.textCursor().selectedText().replace("\u2029", "\n") or w.toPlainText())
        else:
            table = w if isinstance(w, QTableView) else w.findChild(QTableView) if w is not None else None
            tree = w if isinstance(w, QTreeWidget) else None
            if table is None and tree is None:
                return False
            QApplication.clipboard().setText(tree_text(tree) if tree is not None else cells_text(table))
        self.statusBar().showMessage("Copied as text", 4000)
        return True

    def paste_special(self, how: str) -> bool:
        """Paste into the shown data table in another way (SPECIAL)."""
        v = self.current_view()
        return isinstance(v, TableSheet) and v.paste(None, **{how: True})
