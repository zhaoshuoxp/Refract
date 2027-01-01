"""The data grid (docs/ui-spec.md §3.1): a two-row header (data set over its
subcolumns), editing, block copy and paste, rows, exclusion."""

from __future__ import annotations

import csv
import io
import re

from PySide6.QtCore import (
    QItemSelection,
    QItemSelectionModel,
    QLocale,
    QRect,
    QSize,
    Qt,
)
from PySide6.QtGui import QAction, QFontMetrics, QKeySequence, QPainter
from PySide6.QtWidgets import (
    QAbstractItemDelegate,
    QAbstractItemView,
    QApplication,
    QHeaderView,
    QLineEdit,
    QMenu,
    QStyle,
    QStyleOptionHeader,
    QTableView,
)

from ..model.document import DataTable
from .table_model import GROUP_ROLE, TableModel

MAX_TITLE = 220  # px: a longer title is cut


class GroupHeader(QHeaderView):
    """Horizontal header: the top row names each data set once, across its
    subcolumns; the bottom row names the subcolumns."""

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.setSectionsClickable(True)
        self.setHighlightSections(True)

    def sizeHint(self) -> QSize:
        s = super().sizeHint()
        return QSize(s.width(), 2 * self.fontMetrics().height() + 12)

    def _bold(self) -> QFontMetrics:
        f = self.font()
        f.setBold(True)
        return QFontMetrics(f)

    def _groups(self) -> list[tuple[int, int, str]]:
        """(first column, last column, title) of each data set."""
        m, out = self.model(), []
        k, n = 0, m.columnCount()
        while k < n:
            gid, title = m.headerData(k, Qt.Horizontal, GROUP_ROLE)
            end = k
            while end + 1 < n and m.headerData(end + 1, Qt.Horizontal, GROUP_ROLE)[0] == gid:
                end += 1
            out.append((k, end, title))
            k = end + 1
        return out

    def fit_titles(self) -> None:
        """Columns wide enough for their data set's title (up to MAX_TITLE)."""
        fm = self._bold()
        for k, end, title in self._groups():
            width = min(fm.horizontalAdvance(title) + 16, MAX_TITLE)
            for c in range(k, end + 1):
                self.resizeSection(c, max(self.sectionSize(c), -(-width // (end - k + 1))))

    def _cell(self, p: QPainter, rect: QRect, text: str, section: int, bold: bool = False) -> None:
        opt = QStyleOptionHeader()
        self.initStyleOption(opt)
        opt.rect, opt.text, opt.section = rect, text, section
        opt.textAlignment = Qt.AlignCenter
        opt.position = QStyleOptionHeader.Middle
        f = p.font()
        f.setBold(bold)
        p.setFont(f)
        self.style().drawControl(QStyle.CE_Header, opt, p, self)

    def paintEvent(self, _e) -> None:
        m = self.model()
        if m is None:
            return
        p = QPainter(self.viewport())
        h = self.viewport().height()
        top = h // 2
        n = m.columnCount()
        bold = self._bold()
        for k, end, title in self._groups():  # top row: one cell per group
            x0 = self.sectionViewportPosition(k)
            x1 = self.sectionViewportPosition(end) + self.sectionSize(end)
            self._cell(p, QRect(x0, 0, x1 - x0, top), bold.elidedText(title, Qt.ElideRight, x1 - x0 - 8), k, bold=True)
        for k in range(n):  # bottom row
            x = self.sectionViewportPosition(k)
            self._cell(p, QRect(x, top, self.sectionSize(k), h - top), str(m.headerData(k, Qt.Horizontal)), k)
        p.end()


def block_of(text: str) -> list[list[str]]:
    """A tab-separated block from the clipboard. Excel and others put a cell with a line break, a tab or a quotation
    mark between quotation marks, those inside doubled."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    block = None
    if '"' in text:
        try:
            block = [[" ".join(v.split("\n")) for v in line] or [""]
                     for line in csv.reader(io.StringIO(text), delimiter="\t", strict=True)]
        except csv.Error:  # a mark that is only a mark (inches)
            block = None
    if block is None:
        block = [line.split("\t") for line in text.split("\n")]
    while block and block[-1] == [""]:
        block.pop()
    return block


def without_thousands(block: list[list[str]], comma: bool | None = None) -> list[list[str]]:
    """Pasted numbers written with a comma between the thousands, without it: 1,234.5 is 1234.5. 1,234 alone can be
    either: it is taken as the system writes numbers (comma: it is the decimal mark there), and as a decimal comma
    when another cell can only be one (7,5)."""
    cells = [v.strip() for line in block for v in line if "," in v]
    groups = re.compile(r"[-+]?[1-9]\d{0,2}(,\d{3})+(\.\d*)?")
    if not any(map(groups.fullmatch, cells)):
        return block
    if not any("." in v or v.count(",") > 1 for v in cells if groups.fullmatch(v)):
        if comma is None:
            comma = QLocale.system().decimalPoint() == ","
        if comma or any(re.fullmatch(r"[-+]?\d*,\d+", v) and not groups.fullmatch(v) for v in cells):
            return block
    return [[v.replace(",", "") if groups.fullmatch(v.strip()) else v for v in line] for line in block]


def cell_text(v: str) -> str:
    """A cell for the clipboard (see block_of)."""
    return '"' + v.replace('"', '""') + '"' if "\n" in v or "\t" in v or v.startswith('"') else v


GROUPS = (("cut", "copy", "paste", "clear"), ("row_above", "row_below", "delete_rows"), ("exclude", "include"),
          ("add_set", "delete_sets", "rename_set"))  # menu sections


class TableSheet(QTableView):
    """A data table (editable) or a result table (read only)."""

    def __init__(self, doc, table: DataTable, read_only: bool = False):
        super().__init__()
        self.doc, self.table, self.read_only = doc, table, read_only
        self.model_ = TableModel(doc, table, read_only)
        self.setHorizontalHeader(GroupHeader(self))
        self.setModel(self.model_)
        self._place = None  # the current cell and the selection, kept over an edit (the model starts anew)
        self.model_.modelAboutToBeReset.connect(self._keep_place)
        self.model_.modelReset.connect(self._restore_place)
        self.setSelectionMode(QAbstractItemView.ContiguousSelection)
        hh = self.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Interactive)
        hh.setMinimumSectionSize(56)
        hh.setDefaultSectionSize(84)
        vh = self.verticalHeader()
        vh.setDefaultSectionSize(22)
        vh.setDefaultAlignment(Qt.AlignRight | Qt.AlignVCenter)
        if table.row_titles is not None:
            self.setColumnWidth(0, 150)
        hh.fit_titles()
        self.actions_: dict[str, QAction] = {}
        for key, text, keys, slot, editing in [
            ("cut", "Cut", QKeySequence.Cut, self.cut, True),
            ("copy", "Copy", QKeySequence.Copy, self.copy, False),
            ("paste", "Paste", QKeySequence.Paste, self.paste_clipboard, True),
            ("clear", "Clear", QKeySequence.Delete, self.clear, True),
            ("row_above", "Insert Row Above", "Ctrl+Shift+I", self.insert_above, True),
            ("row_below", "Insert Row Below", None, self.insert_below, True),
            ("delete_rows", "Delete Rows", "Ctrl+Shift+Backspace", self.delete_rows, True),
            ("exclude", "Exclude Values", "Ctrl+Shift+E", self.exclude_values, True),
            ("include", "Include Values", None, self.include_values, True),
            ("add_set", "Insert Data Set", "Ctrl+Shift+D", self.insert_dataset, True),
            ("delete_sets", "Delete Data Sets", None, self.delete_datasets, True),
            ("rename_set", "Rename Data Set…", None, self.rename_dataset, True),
        ]:
            a = QAction(text, self)
            if keys:
                a.setShortcut(QKeySequence(keys))
                a.setShortcutContext(Qt.WidgetWithChildrenShortcut)
            a.triggered.connect(slot)
            a.setEnabled(not (editing and read_only))
            self.addAction(a)
            self.actions_[key] = a
        hh.sectionDoubleClicked.connect(self._header_double_clicked)
        self.doubleClicked.connect(self._cell_double_clicked)
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)

    # ------------------------------------------------------------- helpers
    def selected_cells(self) -> list[tuple[int, int]]:
        idx = self.selectedIndexes() or ([self.currentIndex()] if self.currentIndex().isValid() else [])
        return sorted({(i.row(), i.column()) for i in idx})

    def _bounds(self):
        cells = self.selected_cells()
        if not cells:
            return None
        rows = [r for r, _ in cells]
        cols = [c for _, c in cells]
        return min(rows), max(rows), min(cols), max(cols)

    def _menu(self, pos) -> None:
        m = QMenu(self)
        for group in GROUPS:
            for k in group:
                m.addAction(self.actions_[k])
            m.addSeparator()
        m.exec(self.viewport().mapToGlobal(pos))
        m.deleteLater()

    # ------------------------------------------------------------- actions
    def copy(self) -> None:
        b = self._bounds()
        if b is None:
            return
        r0, r1, c0, c1 = b
        text = "\n".join("\t".join(cell_text(self.model_.text(r, c)) for c in range(c0, c1 + 1)) for r in range(r0, r1 + 1))
        QApplication.clipboard().setText(text + "\n")

    def cut(self) -> None:
        self.copy()
        self.clear()

    def _keep_place(self) -> None:
        cur = self.currentIndex()
        if cur.isValid():
            self._place = ((cur.row(), cur.column()), [(r.top(), r.left(), r.bottom(), r.right())
                                                       for r in self.selectionModel().selection()],
                           self.horizontalScrollBar().value(), self.verticalScrollBar().value())

    def _restore_place(self) -> None:
        place, self._place = self._place, None
        m = self.model_
        if place is None or not m.rowCount() or not m.columnCount():
            return
        at = min(place[0][0], m.rowCount() - 1), min(place[0][1], m.columnCount() - 1)
        chosen = QItemSelection()
        for top, left, bottom, right in place[1]:
            if top < m.rowCount() and left < m.columnCount():
                chosen.select(m.index(top, left), m.index(min(bottom, m.rowCount() - 1), min(right, m.columnCount() - 1)))
        self.selectionModel().setCurrentIndex(m.index(*at), QItemSelectionModel.NoUpdate)
        self.selectionModel().select(chosen, QItemSelectionModel.ClearAndSelect)
        self.horizontalScrollBar().setValue(place[2])
        self.verticalScrollBar().setValue(place[3])

    def settle(self) -> None:
        """Take in what is being typed in a cell."""
        if self.state() != QAbstractItemView.EditingState:
            return
        for ed in self.viewport().findChildren(QLineEdit):
            if ed.isVisible():
                self.commitData(ed)
                self.closeEditor(ed, QAbstractItemDelegate.NoHint)

    def paste_clipboard(self) -> bool:
        """The Paste action's slot (a triggered action passes `checked`, so the
        slot takes no arguments)."""
        return self.paste(QApplication.clipboard().text())

    def paste(self, text: str | None = None, *, transpose: bool = False, blanks: bool = False,
              titles: bool = False) -> bool:
        """A tab-separated block from the clipboard, from the selection's top left cell on;
        columns past the table's last one are dropped (reported in the status bar).
        transpose: its rows become columns; blanks: its blank cells leave what is
        there; titles: its first row names the data sets."""
        if self.read_only:
            return False
        text = QApplication.clipboard().text() if text is None else text
        block = block_of(text)
        if not block:
            return False
        r0, _r1, c0, _c1 = self._bounds() or (0, 0, 0, 0)
        block = without_thousands(block)
        cols = self.model_.cols
        if transpose:
            n = max(map(len, block))
            block = [[line[k] if k < len(line) else "" for line in block] for k in range(n)]
        names = {}  # data set -> its title: the first word over its columns
        if titles:
            for j, v in enumerate(block.pop(0)):
                if v.strip() and c0 + j < len(cols) and cols[c0 + j].ds.role == "Y":
                    names.setdefault(id(cols[c0 + j].ds), (cols[c0 + j].ds, v.strip()))
        cells, dropped, kept = [], 0, False
        for i, line in enumerate(block):
            for j, v in enumerate(line):
                if blanks and not v.strip():
                    continue
                c = c0 + j
                if c >= len(cols):
                    dropped += 1
                    continue
                if cols[c].editable:
                    cells.append((cols[c].ds, cols[c].sub, r0 + i, v.strip()))
                elif v.strip() and r0 + i < self.table.n_rows and v.strip() != self.model_.text(r0 + i, c):
                    kept = True
        if names:
            self.doc.undo.beginMacro("Paste with titles")
            try:
                for ds, title in names.values():
                    self.doc.rename_dataset(self.table, ds, title)
                self.doc.set_cells(self.table, cells, f"Paste {len(block)} row(s)")
            finally:
                self.doc.undo.endMacro()
            done = True
        else:
            done = self.doc.set_cells(self.table, cells, f"Paste {len(block)} row(s)")
        said = [f"{dropped} value(s) beyond the last column were left out"] if dropped else []
        if kept:
            said.append("the X values are a series and stayed as they were")
        if said:
            self._status("Pasted; " + "; ".join(said))
        return done

    def clear(self) -> None:
        cols = self.model_.cols
        cells = [(cols[c].ds, cols[c].sub, r, "") for r, c in self.selected_cells()
                 if cols[c].editable and self.model_.text(r, c)]
        if cells:
            self.doc.set_cells(self.table, cells, "Clear")

    # slots: bound methods, never lambdas holding self (they crash Qt's teardown)
    def insert_above(self) -> None:
        self.insert_rows(False)

    def insert_below(self) -> None:
        self.insert_rows(True)

    def exclude_values(self) -> None:
        self.exclude(True)

    def include_values(self) -> None:
        self.exclude(False)

    def _current_sets(self) -> list:
        """The data sets (column groups) of the selected cells, in table order."""
        cols = self.model_.cols
        picked = {id(cols[c].ds) for _r, c in self.selected_cells() if cols[c].ds.role == "Y"}
        return [d for d in self.table.datasets if id(d) in picked]

    def insert_dataset(self) -> None:
        """A new data set after the selected one (or at the end)."""
        sets = self._current_sets()
        at = (max(self.table.datasets.index(d) for d in sets) + 1) if sets else None
        self.doc.add_dataset(self.table, at)

    def delete_datasets(self) -> None:
        self.doc.delete_datasets(self.table, self._current_sets())

    def rename_dataset(self, title: str | None = None, ds=None) -> bool:
        """Rename the selected data set; asks for the title when none is given."""
        if ds is None:
            sets = self._current_sets()
            if not sets:
                return False
            ds = sets[0]
        if not isinstance(title, str):
            from PySide6.QtWidgets import QInputDialog

            title, ok = QInputDialog.getText(self, "Rename Data Set", "Title:", text=ds.title or "")
            if not ok:
                return False
        return self.doc.rename_dataset(self.table, ds, title.strip())

    def _cell_double_clicked(self, index) -> None:
        if not self.read_only and self.model_.cols[index.column()].series:
            self._status(self.model_.series_note())

    def _header_double_clicked(self, section: int) -> None:
        c = self.model_.cols[section]
        if c.ds.role == "Y" and not self.read_only:
            self.rename_dataset(None, c.ds)

    def insert_rows(self, below: bool) -> None:
        b = self._bounds()
        if b is None:
            return
        r0, r1, _c0, _c1 = b
        self.doc.insert_rows(self.table, r1 + 1 if below else r0, r1 - r0 + 1)

    def delete_rows(self) -> None:
        b = self._bounds()
        if b is not None:
            self.doc.delete_rows(self.table, set(range(b[0], b[1] + 1)))

    def exclude(self, flag: bool) -> None:
        cols = self.model_.cols
        cells = [(cols[c].ds, cols[c].sub, r) for r, c in self.selected_cells()
                 if cols[c].ds.role in ("X", "Y") and cols[c].ds.generated is None and r < self.table.n_rows]
        self.doc.set_excluded(self.table, cells, flag)

    def keyPressEvent(self, e) -> None:
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.state() != QAbstractItemView.EditingState:
            if not self.read_only:
                self.clear()
            return
        at = self.currentIndex()
        if not self.read_only and at.isValid() and self.model_.cols[at.column()].series and \
                (e.key() == Qt.Key_F2 or e.text().isprintable() and e.text().strip()):
            self._status(self.model_.series_note())
        super().keyPressEvent(e)

    def _status(self, msg: str) -> None:
        w = self.window()
        if hasattr(w, "statusBar"):
            w.statusBar().showMessage(msg, 6000)
