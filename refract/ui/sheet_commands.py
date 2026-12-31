"""The Sheet group's marks (a part of the main window): a sheet's colour in the side bar, floating notes over it, and
freezing a results sheet or a graph (refract.formats.sheet_marks holds them)."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import QPoint, QSize, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPlainTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..formats import sheet_marks as SM
from . import look
from .views import GraphView

COLORS = {"Yellow": "#ffe680", "Green": "#b5e6a2", "Blue": "#a9d5f5", "Red": "#f7b2ad", "Orange": "#ffcf99",
          "Purple": "#d9c2f0", "Gray": "#cfd4da"}
PAPER = {"yellow": "#fff3a8", "blue": "#cfe6fb", "green": "#d3f0c4", "orange": "#ffdcb0", "steel": "#dbe1e8"}
MARGIN = 12  # px between a note and the sheet's edges
SMALLEST, LARGEST = QSize(120, 70), QSize(640, 520)  # px: how small and large a note is made
OPENED = QSize(340, 260)  # px: how large a note whose size was never chosen opens
UNSET = 1000.0  # the size Prism gives a note whose size was never chosen: as large as its text


def swatch(c: str | None):
    from PySide6.QtGui import QIcon

    pix = QPixmap(28, 28)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setPen(QColor("#8b939d"))
    p.setBrush(QColor(c) if c else Qt.NoBrush)
    p.drawRoundedRect(3, 3, 21, 21, 4, 4)
    p.end()
    return QIcon(pix)


class Grip(QWidget):
    """The corner a note is resized at (Qt's own size grip resizes the whole window)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(16, 16)
        self.setCursor(Qt.SizeFDiagCursor)

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setPen(QColor("#8a866e"))
        for d in (4, 8, 12):
            p.drawLine(15 - d, 15, 15, 15 - d)
        p.end()


class NoteBox(QFrame):
    """A floating note over a sheet: moved by its top strip, resized at its corner, folded, closed (deleted)."""

    changed = Signal(object)  # the note as it is now
    closed = Signal(str)

    def __init__(self, note: SM.Note, parent: QWidget):
        super().__init__(parent)
        self.note = note
        self.setObjectName("floatingNote")
        paper = PAPER.get(note.color, PAPER["yellow"])
        self.setStyleSheet(f"QFrame#floatingNote {{ background: {paper}; border: 1px solid #a8a48c; }}"
                           f"QPlainTextEdit {{ background: {paper}; color: #1d2026; border: none; }}"
                           "QToolButton { border: none; color: #4a4a3c; background: transparent; }"
                           "QLabel { color: #4a4a3c; background: transparent; }")
        v = QVBoxLayout(self)
        v.setContentsMargins(1, 1, 1, 1)
        v.setSpacing(0)
        self.head = QWidget()
        self.head.setCursor(Qt.SizeAllCursor)
        row = QHBoxLayout(self.head)
        row.setContentsMargins(6, 1, 2, 1)
        self.first = QLabel()
        self.first.setTextFormat(Qt.PlainText)
        row.addWidget(self.first, 1)
        self.fold = QToolButton()
        self.fold.setText("\u25b8" if note.collapsed else "\u25be")
        self.fold.setToolTip("Open the note" if note.collapsed else "Fold the note")
        self.fold.clicked.connect(self._fold)
        self.close_button = QToolButton()
        self.close_button.setText("\u00d7")
        self.close_button.setToolTip("Delete the note")
        self.close_button.clicked.connect(lambda: self.closed.emit(self.note.uid))
        row.addWidget(self.fold)
        row.addWidget(self.close_button)
        v.addWidget(self.head)
        self.text = QPlainTextEdit(note.text)
        self._shown = self.text.toPlainText()  # not always the stored text: line ends, for one
        self.text.setReadOnly(note.read_only)
        self.text.setPlaceholderText("Type a note\u2026")
        v.addWidget(self.text, 1)
        self.grip = Grip(self)
        v.addWidget(self.grip, 0, Qt.AlignRight | Qt.AlignBottom)
        self._press = self._from = None
        for x in (self.head, self.text, self.grip):
            x.installEventFilter(self)
        self._show_fold()

    def _show_fold(self) -> None:
        folded = self.note.collapsed
        self.text.setVisible(not folded)
        self.grip.setVisible(not folded)
        line = self.note.text.strip().split("\n")[0] if self.note.text.strip() else "Note"
        self.first.setText(self.first.fontMetrics().elidedText(line, Qt.ElideRight, 150) if folded else "")
        w, h = (min(max(self.note.size[0], SMALLEST.width()), LARGEST.width()),
                min(max(self.note.size[1], SMALLEST.height()), LARGEST.height()))
        if max(self.note.size) >= UNSET:
            w = 230
            lines = self.fontMetrics().boundingRect(0, 0, w - 24, 2000, int(Qt.TextWordWrap), self.note.text or "x")
            h = min(max(lines.height() + 62, 80), OPENED.height())
        self.resize(int(w), self.head.sizeHint().height() + 4 if folded else int(h))

    def now(self) -> SM.Note:
        """The note with what was typed."""
        text = self.text.toPlainText()
        return self.note if text == self._shown else replace(self.note, text=text)

    def _fold(self) -> None:
        self.changed.emit(replace(self.now(), collapsed=not self.note.collapsed))

    def eventFilter(self, obj, e) -> bool:
        from PySide6.QtCore import QEvent

        t = e.type()
        if obj is self.text and t == QEvent.FocusOut and e.reason() != Qt.PopupFocusReason:
            if self.now() != self.note:
                self.changed.emit(self.now())
        elif obj is self.head and t == QEvent.MouseButtonPress:
            self._press = e.globalPosition().toPoint() - self.pos()
            self.raise_()
        elif obj is self.head and t == QEvent.MouseMove and self._press is not None:
            self.move(self._inside(e.globalPosition().toPoint() - self._press))
        elif obj is self.head and t == QEvent.MouseButtonRelease and self._press is not None:
            self._press = None
            if self.note.place != (self.x(), self.y()):
                self.changed.emit(replace(self.now(), place=(float(self.x()), float(self.y()))))
        elif obj is self.grip and t == QEvent.MouseButtonPress:
            self._from = e.globalPosition().toPoint(), self.size()
        elif obj is self.grip and t == QEvent.MouseMove and self._from is not None:
            d = e.globalPosition().toPoint() - self._from[0]
            self.resize(min(max(self._from[1].width() + d.x(), SMALLEST.width()), LARGEST.width()),
                        min(max(self._from[1].height() + d.y(), SMALLEST.height()), LARGEST.height()))
        elif obj is self.grip and t == QEvent.MouseButtonRelease and self._from is not None:
            was, self._from = self._from[1], None
            if self.size() != was:
                self.changed.emit(replace(self.now(), size=(float(self.width()), float(self.height()))))
        return False

    def _inside(self, at: QPoint) -> QPoint:
        room = self.parentWidget()
        return QPoint(min(max(at.x(), 0), max(room.width() - 40, 0)), min(max(at.y(), 0), max(room.height() - 24, 0)))


class SheetCommands:
    def _sheet_menus(self) -> None:
        m = QMenu("Highlight the Sheet", self)
        for name, c in COLORS.items():
            m.addAction(swatch(c), name, lambda c=c: self.highlight_sheet(c))
        m.addSeparator()
        m.addAction(swatch(None), "No Color", lambda: self.highlight_sheet(None))
        self.a_highlight.setMenu(m)
        self.note_menu = QMenu("Floating Note", self)
        for name in SM.NOTE_COLORS:
            self.note_menu.addAction(swatch(PAPER[name]), {"steel": "Gray"}.get(name, name.capitalize()),
                                     lambda n=name: self.add_note(n))
        self.note_boxes: list[NoteBox] = []

    def _marked_sheet(self):
        ref = self._current_ref() if self.doc is not None else None
        return self.doc.sheet(*ref) if ref is not None else None

    def _update_sheet_marks(self) -> None:
        """Highlight, freeze and note commands for the shown sheet."""
        ref = self._current_ref() if self.doc is not None and self._gallery is None else None
        for a in (self.a_highlight, self.a_note):
            a.setEnabled(ref is not None)
        can = ref is not None and ref[0] in ("results", "graphs", "ngraphs")
        frozen = can and self.doc.marks(self.doc.sheet(*ref)).frozen
        v = self.current_view()
        self.a_freeze.setEnabled(can and (frozen or ref[0] == "results" or getattr(v, "graph", None) is not None))
        self.a_freeze.setChecked(bool(frozen))
        self.a_freeze.setToolTip("Unfreeze: follow the data again" if frozen else
                                 "Freeze: stay as it is when the data change")

    def highlight_sheet(self, color: str | None) -> bool:
        s = self._marked_sheet()
        return s is not None and self.doc.set_marks(s, "Highlight sheet" if color else "Remove highlight", color=color)

    def freeze_sheet(self) -> bool:
        s = self._marked_sheet()
        if s is None or not self.a_freeze.isEnabled():
            return False
        try:
            return self.doc.freeze(s, not self.doc.marks(s).frozen)
        except Exception as e:  # noqa: BLE001 - a sheet that cannot be drawn cannot be kept
            self.a_freeze.setChecked(False)
            return self._no(f"This sheet cannot be frozen: {e}")

    # ------------------------------------------------------------ floating notes
    def add_note(self, color: str = "yellow") -> bool:
        """A new note over the shown sheet, open for typing."""
        s = self._marked_sheet()
        if s is None:
            return False
        self.doc.undo.settle()  # a note still being typed in first
        note = SM.Note(color=color)
        done = self.doc.set_marks(s, "Add a note", notes=(*self.doc.marks(s).notes, note))
        box = next((b for b in self.note_boxes if b.note.uid == note.uid), None)
        if box is not None:
            box.text.setFocus()
        return done

    def _note_changed(self, note: SM.Note) -> None:
        s = getattr(self, "_noted", None)
        if s is not None:
            self.doc.set_marks(s, "Edit a note", notes=tuple(note if n.uid == note.uid else n
                                                             for n in self.doc.marks(s).notes))

    def _note_closed(self, uid: str) -> None:
        s = getattr(self, "_noted", None)
        self.doc.undo.settle()
        if s is not None:
            self.doc.set_marks(s, "Delete a note", notes=tuple(n for n in self.doc.marks(s).notes if n.uid != uid))

    def keep_notes(self) -> None:
        """What is being typed in a note becomes part of the project (before another sheet, a save, closing)."""
        for b in list(self.note_boxes):
            if b.now() != b.note:
                self._note_changed(b.now())

    def _show_notes(self) -> None:
        """The shown sheet's notes over it. The one being typed in goes on being typed in."""
        old, self.note_boxes = self.note_boxes, []
        used = next(((b.note.uid, b.text.textCursor().position()) for b in old if b.text.hasFocus()), None)
        held = any(b.isAncestorOf(QApplication.focusWidget()) for b in old if QApplication.focusWidget() is not None)
        for b in old:
            b.blockSignals(True)
            b.hide()
            b.deleteLater()
        ref = self._current_ref() if self.doc is not None else None
        self._noted = s = self.doc.sheet(*ref) if ref is not None and self._gallery is None else None
        if s is None:
            return
        y, view = MARGIN, self.current_view()
        scroll = view.scroll if isinstance(view, GraphView) else None  # beside a graph's panel, not over it
        right = self.stack.width() - (view.width() - scroll.width() if scroll is not None else 0)
        for note in self.doc.marks(s).notes:
            b = NoteBox(note, self.stack)
            b.changed.connect(self._note_changed)
            b.closed.connect(self._note_closed)
            if note.place is None:  # at the right edge, one below the other
                b.move(max(MARGIN, right - b.width() - MARGIN), y)
                y += b.height() + 6
            else:
                b.move(b._inside(QPoint(int(note.place[0]), int(note.place[1]))))
            b.show()
            b.raise_()
            self.note_boxes.append(b)
            if used is not None and used[0] == note.uid and not note.collapsed:
                b.text.setFocus()
                cursor = b.text.textCursor()
                cursor.setPosition(min(used[1], len(b.text.toPlainText())))
                b.text.setTextCursor(cursor)
        if held and view is not None and not any(b.text.hasFocus() for b in self.note_boxes):
            (getattr(view, "canvas", None) or view).setFocus()  # its note is gone: back to the sheet

    def _marks_changed(self, sheet) -> None:
        self._color_sheets()
        if sheet is getattr(self, "_noted", None) or sheet is self._marked_sheet():
            self._show_notes()
            self._update_sheet_marks()

    def _color_sheets(self) -> None:
        """The side bar's rows in their sheets' colours; a frozen sheet with a snowflake."""
        trees = [self.sheet_items()]
        fam, todo = [], [self.side.family.topLevelItem(i) for i in range(self.side.family.topLevelItemCount())]
        while todo:
            it = todo.pop()
            fam.append(it)
            todo += [it.child(i) for i in range(it.childCount())]
        for items in (*trees, fam):
            for it in items:
                ref = it.data(0, Qt.UserRole)
                try:
                    m = self.doc.marks(self.doc.sheet(*ref[:2])) if ref else None
                except IndexError:  # a row of the project shown before, soon replaced
                    m = None
                if m is None:
                    continue
                it.setBackground(0, QBrush(QColor(m.color)) if m.color else QBrush())
                it.setForeground(0, QBrush(QColor("#1d2026")) if m.color else QBrush())
                it.setIcon(0, look.icon("frozen" if m.frozen else look.SHEET_ICONS[ref[0]]))
