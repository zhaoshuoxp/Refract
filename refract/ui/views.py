"""One view per sheet kind (docs/ui-spec.md §3)."""

from __future__ import annotations

import html
import math

from PySide6.QtCore import (
    QItemSelectionModel,
    QPoint,
    QPointF,
    QRectF,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QColor,
    QContextMenuEvent,
    QFont,
    QKeySequence,
    QMouseEvent,
    QPainter,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..model.document import Analysis, InfoSheet
from ..render import qt, rich
from ..render.model import TextStyle
from ..stats import catalog, report
from ..stats import inputs as INP
from . import look, prefs
from .grid import TableSheet


def characters(text: str, units_: int) -> int:
    """How many characters of text its first UTF-16 units are (Qt counts those)."""
    return len(text.encode("utf-16-le", "surrogatepass")[:2 * units_].decode("utf-16-le", "ignore"))


def units(text: str, chars: int) -> int:
    """How many UTF-16 units its first characters are."""
    return len(text[:max(chars, 0)].encode("utf-16-le", "surrogatepass")) // 2


BREAK = "\u2028"  # a line break in the one-line editor that takes the keys


def _along_bracket(g, key: str, dx: float, dy: float) -> tuple[float, float]:
    """A drag of a significance bracket's end as (along the bracket, along its legs): on a graph on its side the
    bracket runs down the page, its legs to the left."""
    return (dy, -dx) if g is not None and g.horizontal and key.startswith("bracket.") else (dx, dy)


class InfoView(QSplitter):
    def __init__(self, info: InfoSheet):
        super().__init__(Qt.Vertical)
        self.info = info
        grid = QTableWidget(len(info.constants), 2)
        grid.setHorizontalHeaderLabels(["Name", "Value"])
        grid.horizontalHeader().setStretchLastSection(True)
        for r, (name, value) in enumerate(info.constants):
            for k, v in enumerate((name, value)):
                if isinstance(v, dict) and "string" in v:  # rich text as Prism stores it: its text
                    v = v["string"]
                it = QTableWidgetItem("" if v is None else str(v))
                it.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                grid.setItem(r, k, it)
        notes = QPlainTextEdit(info.notes)
        notes.setReadOnly(True)
        self.addWidget(grid)
        self.addWidget(notes)


def _leaf(v) -> bool:
    return not isinstance(v, dict | list)


def _inline(v):
    """A dict holding a scalar "value" shows it on its own row."""
    if isinstance(v, dict) and _leaf(v.get("value", [])) and "value" in v:
        return _short(v["value"]), {k: x for k, x in v.items() if k != "value"}
    return ("" if not _leaf(v) else _short(v)), v


def _title_in(v, depth: int = 0) -> str | None:
    """The first "title" string inside an entry's "id" (data set / column ids)."""
    if depth > 4:
        return None
    if isinstance(v, dict):
        if isinstance(v.get("title"), str):
            return v["title"]
        for x in v.values():
            t = _title_in(x, depth + 1)
            if t:
                return t
    return None


def _fill_tree(parent: QTreeWidgetItem, value) -> None:
    items = value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else []
    for k, v in items:
        if k in ("$id", "@class"):
            continue
        shown, rest = _inline(v)
        label = str(k) if not isinstance(k, int) else f"[{k}]"
        if isinstance(v, dict) and isinstance(v.get("id"), dict):
            label = _title_in(v["id"]) or label  # entries keyed by internal ids: their data set's title
        if not _leaf(rest) and not rest:
            shown = "—"  # an empty list or group
        it = QTreeWidgetItem(parent, [label, shown])
        if not _leaf(rest) and rest:
            if shown == "":
                f = it.font(0)
                f.setBold(True)
                it.setFont(0, f)
            _fill_tree(it, rest)


def _short(v) -> str:
    if isinstance(v, float):
        return f"{v:.6g}"
    if isinstance(v, bool):
        return "yes" if v else "no"
    return str(v)


def _tree(data) -> QTreeWidget:
    t = QTreeWidget()
    t.setObjectName("results")
    t.setHeaderLabels(["Item", "Value"])
    t.setAlternatingRowColors(True)
    t.setUniformRowHeights(True)
    _fill_tree(t.invisibleRootItem(), data)
    t.expandToDepth(1)
    t.header().setSectionResizeMode(0, QHeaderView.ResizeToContents)
    return t


class Comparison(QWidget):
    """Prism's stored values next to Refract's, value by value."""

    def __init__(self, stored: dict, ours: dict):
        super().__init__()
        self.diffs = INP.compare(stored, ours)
        both = [d for d in self.diffs if d.stored is not None and d.ours is not None]
        self.agree = sum(d.agrees for d in both)
        self.total = len(both)
        self.summary = QLabel(f"{self.agree} of {self.total} values agree (relative difference below 1e-6)."
                              if self.total else "No values in common to compare.")
        self.only = QCheckBox("Show only differences")
        self.only.toggled.connect(self._fill)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Value", "Stored (Prism)", "Refract", ""])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        top = QHBoxLayout()
        top.addWidget(self.summary, 1)
        top.addWidget(self.only)
        v = QVBoxLayout(self)
        v.addLayout(top)
        v.addWidget(self.tree, 1)
        self._fill(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.Stretch)

    def _fill(self, only: bool) -> None:
        self.tree.clear()
        bad = look.color("bad")
        for d in self.diffs:
            if only and d.agrees:
                continue
            mark = "✓" if d.agrees else ("—" if d.stored is None or d.ours is None else "≠")
            it = QTreeWidgetItem(self.tree, [d.path.replace("/", " › "), "" if d.stored is None else _short(d.stored),
                                             "" if d.ours is None else _short(d.ours), mark])
            if not d.agrees and d.stored is not None and d.ours is not None:
                for k in range(4):
                    it.setForeground(k, bad)


class ReportPage(QTableWidget):
    """One page of formatted results (refract.stats.report): its tables one
    below the other, headings in bold, values right-aligned; Ctrl+C copies
    the selection as tab-separated text."""

    def __init__(self, page: report.Page):
        super().__init__()
        self.page = page
        ncol = 1 + max((len(t.columns) for t in page.tables), default=1)
        self.setColumnCount(ncol)
        self.horizontalHeader().hide()
        self.verticalHeader().hide()
        self.setShowGrid(False)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.ContiguousSelection)
        self.setWordWrap(False)
        bold = QFont()
        bold.setBold(True)
        title_font = QFont()
        title_font.setBold(True)
        title_font.setPointSizeF(title_font.pointSizeF() * 1.1)
        bar = look.color("bar")
        lines: list[tuple[str, list[str], str, int]] = []  # label, cells, kind, level
        for k, t in enumerate(page.tables):
            if k:
                lines.append(("", [], "gap", 0))
            if t.title and t.title != page.name:
                lines.append((t.title, [], "title", 0))
            if t.columns != ["Value"]:
                lines.append(("", t.columns, "header", 0))
            lines += [(r.label, r.cells, "head" if r.head else ("sig" if r.flag == "sig" else "row"), r.level)
                      for r in t.rows]
        self.setRowCount(len(lines))
        for i, (lab, cells, kind, level) in enumerate(lines):
            it = QTableWidgetItem("    " * level + lab)
            if kind in ("title", "head", "header"):
                it.setFont(title_font if kind == "title" else bold)
            self.setItem(i, 0, it)
            for j, c in enumerate(cells):
                ci = QTableWidgetItem(c)
                ci.setTextAlignment((Qt.AlignCenter if kind == "header" else Qt.AlignRight) | Qt.AlignVCenter)
                if kind == "header":
                    ci.setFont(bold)
                self.setItem(i, j + 1, ci)
            if kind == "header":
                for j in range(ncol):
                    if self.item(i, j) is None:
                        self.setItem(i, j, QTableWidgetItem(""))
                    self.item(i, j).setBackground(bar)
        self.resizeColumnsToContents()
        for j in range(ncol):
            cap = 420 if j == 0 else (560 if ncol == 2 else 260)  # one value column: room for text
            self.setColumnWidth(j, min(max(self.columnWidth(j) + 16, 70), cap))
        self.verticalHeader().setDefaultSectionSize(22)
        a = QAction("Copy", self)
        a.setShortcut(QKeySequence.Copy)
        a.setShortcutContext(Qt.WidgetShortcut)
        a.triggered.connect(self.copy)
        self.addAction(a)

    def copy(self) -> None:
        rows = sorted({i.row() for i in self.selectedIndexes()}) or range(self.rowCount())
        cols = sorted({i.column() for i in self.selectedIndexes()}) or range(self.columnCount())
        text = "\n".join("\t".join((self.item(r, c).text() if self.item(r, c) else "") for c in cols) for r in rows)
        QApplication.clipboard().setText(text + "\n")


def _result_table(tb: dict) -> QTableWidget:
    """A computed result table, read-only: its columns, a row per entry (numbers to 6 significant digits)."""
    from PySide6.QtWidgets import QAbstractItemView

    rows = tb.get("rows") or []
    w = QTableWidget(len(rows), len(tb.get("columns") or []))
    w.setHorizontalHeaderLabels([str(c) for c in tb.get("columns") or []])
    if tb.get("row_titles"):
        w.setVerticalHeaderLabels([str(t) for t in tb["row_titles"]])
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            text = "" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v))
            w.setItem(r, c, QTableWidgetItem(text))
    w.setEditTriggers(QAbstractItemView.NoEditTriggers)
    return w


def _place(w) -> tuple | None:
    """Where a table or list is scrolled to, and a results page's chosen cells."""
    if not isinstance(w, QAbstractItemView):
        return None
    cells = None
    if isinstance(w, QTableWidget):
        cells = w.currentRow(), w.currentColumn(), w.selectedRanges()
    return w.horizontalScrollBar().value(), w.verticalScrollBar().value(), cells


def _put_back(w, place: tuple, done) -> None:
    """The place `_place` found, in the sheet that replaces it; done() is called then."""
    if not isinstance(w, QAbstractItemView):
        return done()
    x, y, cells = place
    if cells is not None and isinstance(w, QTableWidget):
        w.setCurrentCell(*cells[:2], QItemSelectionModel.NoUpdate)
        for r in cells[2]:
            w.setRangeSelected(r, True)

    def scroll() -> None:
        w.horizontalScrollBar().setValue(x)
        w.verticalScrollBar().setValue(y)
        done()

    look.later(w, scroll)  # once it is laid out


class ResultView(QWidget):
    """An analysis sheet. On top: what was analysed, whether the values are
    current, which results are shown (Prism's stored ones or Refract's) and
    Change Parameters. Below, on tabs: the results laid out for reading (one
    tab per page), Prism's result tables, the stored and recomputed values
    compared, every value as a tree, and the parameters."""

    def __init__(self, doc, analysis: Analysis):
        super().__init__()
        self.doc, self.analysis = doc, analysis
        self._to_place: tuple | None = None
        bar = QWidget()
        bar.setObjectName("zoombar")
        bar.setAttribute(Qt.WA_StyledBackground)
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 4, 10, 4)
        self.info = QLabel()
        self.info.setWordWrap(True)
        self.source = QComboBox()
        self.source.addItem("Prism's stored results", "stored")
        self.source.addItem("Refract's results", "refract")
        self.source.currentIndexChanged.connect(self.refresh)  # a bound method, not a lambda holding self
        self.params_button = QPushButton("Change Parameters…")
        self.params_button.clicked.connect(self._change_parameters)
        row.addWidget(self.info, 1)
        row.addWidget(self.source)
        row.addWidget(self.params_button)
        self.tabs = QTabWidget()
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(bar)
        v.addWidget(self.tabs, 1)
        doc.analysisChanged.connect(self._changed)
        self.refresh()

    def _changed(self, a) -> None:
        if a is self.analysis:
            self.refresh()

    def _meta(self, src) -> list[tuple[str, str]]:
        a = self.analysis
        out = [("Analysis", catalog.describe(a.analysis_class, a.parameters.get("content", {})))]
        if src is not None:
            t, sets = src
            idx = sets if sets is not None else range(len(t.datasets))
            out += [("Table analyzed", t.title),
                    ("Data sets analyzed", ", ".join(t.datasets[i].title or str(i + 1) for i in idx))]
        return out

    def refresh(self, *_a) -> None:
        a, doc = self.analysis, self.doc
        keep = self.tabs.tabText(self.tabs.currentIndex()) if self.tabs.count() else None
        place = self._to_place or _place(self.tabs.currentWidget())
        self._to_place = None
        while self.tabs.count():
            w = self.tabs.widget(0)
            self.tabs.removeTab(0)
            w.deleteLater()
        ours = doc.results(a)
        src = doc.source_of(a)
        what = f"<b>{html.escape(look.short(a.title))}</b>"
        if src is not None:
            what += f" · data: {html.escape(look.short(src[0].title))}"
        self.info.setToolTip(html.escape(a.title) if look.short(a.title) != a.title else "")
        stored = a.results.get("content") if not doc.is_new(a) else None
        current = doc.stored_is_current(a)
        computed = None if ("error" in ours and len(ours) == 1) else ours
        has_both = bool(stored) and current
        self.source.setVisible(has_both and computed is not None)
        show_stored = has_both and (computed is None or self.source.currentData() == "stored")
        if computed is None:
            state = f"Refract cannot compute this analysis: {ours['error']}"
        elif doc.is_new(a):
            state = "Computed by Refract from the current data."
        elif current and a.analysis_class in INP.NO_INPUT:
            state = "Prism's stored values." + ("" if a.analysis_class == "PLOT_FUNCTION" else
                                                " Refract's own are other random numbers with the same settings.")
        elif a.analysis_class in INP.NO_INPUT:
            state = "Computed by Refract from the changed settings." + (
                "" if a.analysis_class == "PLOT_FUNCTION" else " Prism draws other random numbers when it opens the file.")
        elif current:
            state = "Prism's stored results are current; Refract's recomputation agrees with them on " \
                    "{} of {} values (Compare tab).".format(*self._agreement(stored, computed))
        else:
            state = "Data or parameters changed since the file was saved: Refract's recomputed results."
        if has_both and computed is None:
            state += " Showing Prism's stored results."
        self.info.setText(f"{what}<br><span style='color:{look.colors()['muted']}'>{html.escape(state)}</span>")
        frozen = doc.marks(a).frozen
        if frozen:
            self.info.setText(self.info.text() + f"<br><span style='color:{look.colors()['accent']}'>Frozen: these results "
                              "stay as they are when the data change.</span>")
        made = a.analysis_class in INP.NO_INPUT
        self.params_button.setEnabled((made or catalog.for_class(a.analysis_class) is not None and src is not None)
                                      and not frozen)
        shown = stored if show_stored else computed
        self.comparison = None
        if shown is None:
            self.tabs.addTab(Message(state), "Results")
        else:
            params = a.parameters.get("content", {})
            for page in report.build(shown, params, self._meta(src)):
                self.tabs.addTab(ReportPage(page), page.name)
            if not show_stored:  # the result tables Refract computed (curves, q values, matrices...)
                for name, tb in (shown.get("_tables") or {}).items():
                    self.tabs.addTab(_result_table(tb), name)
            if show_stored:
                listed = [(t.title[len(a.title):].strip(": ") or "Table", t) for t in doc.project.tables
                          if t.is_result and t.title.startswith(a.title)]
                for name, t in listed or doc.stored_tables(a):
                    self.tabs.addTab(TableSheet(doc, t, read_only=True), name)
        if has_both and computed is not None:
            self.comparison = Comparison(stored, computed)
            if not self.comparison.total:  # a sheet that is its table alone
                self.comparison = None
        if self.comparison is not None:
            self.tabs.addTab(self.comparison, f"Compare ({self.comparison.agree}/{self.comparison.total})")
        if shown is not None:
            self.tabs.addTab(_tree(shown), "All values")
        self.tabs.addTab(_tree({"analysis": a.analysis_class, **a.parameters}), "Parameters")
        for k in range(self.tabs.count()):
            name = self.tabs.tabText(k)
            if keep and (name == keep or (keep.startswith("Compare") and name.startswith("Compare"))):
                self.tabs.setCurrentIndex(k)
                if place is not None:
                    self._to_place = place  # (for a further refresh before the page is laid out)
                    _put_back(self.tabs.widget(k), place, lambda: setattr(self, "_to_place", None))
        w = self.window()
        if hasattr(w, "_update_actions"):  # Change Parameters follows this sheet's own button
            w._update_actions(self)

    @staticmethod
    def _agreement(stored, computed) -> tuple[int, int]:
        both = [d for d in INP.compare(stored, computed) if d.stored is not None and d.ours is not None]
        return sum(d.agrees for d in both), len(both)

    def tab_names(self) -> list[str]:
        return [self.tabs.tabText(k) for k in range(self.tabs.count())]

    def page(self, name: str) -> ReportPage | None:
        for k in range(self.tabs.count()):
            if self.tabs.tabText(k) == name and isinstance(self.tabs.widget(k), ReportPage):
                return self.tabs.widget(k)
        return None

    def _change_parameters(self) -> None:
        w = self.window()
        if hasattr(w, "change_parameters"):
            w.change_parameters(self.analysis)


class Message(QLabel):
    def __init__(self, text: str):
        super().__init__(text)
        self.setAlignment(Qt.AlignCenter)
        self.setWordWrap(True)
        self.setObjectName("message")




LETTER = (612.0, 792.0)  # the page a graph sheet shows (points), portrait
PAGE_MARGIN = 36.0  # a graph wider than the page less this on each side turns it landscape


def page_size(lay) -> tuple[float, float]:
    """The sheet's page: US Letter, portrait, or landscape when the graph is
    too wide for portrait; larger still when the graph does not fit either."""
    w, h = LETTER
    if lay.width > w - 2 * PAGE_MARGIN:
        w, h = h, w
    return max(w, lay.width + 2 * PAGE_MARGIN), max(h, lay.height + 2 * PAGE_MARGIN)


class GraphCanvas(QWidget):
    """Draws one graph with refract.render on a white Letter page (the graph
    centred on it, as a graph sheet shows it): the page fitted to the view
    (never above 2x) when `zoom` is None, else at that scale (scrolling).
    A double-click reports the object under the pointer (qt.hit). Exports
    hold the graph alone."""

    activated = Signal(str, int)  # "title" | "x" | "y" | "set" | "graph", data-set index or -1
    textSelected = Signal(str)  # a text object's id ("" when none)
    textMoved = Signal(str, float, float)  # id, dx, dy (points)
    textEdited = Signal(str, object)  # id, new text (rich: with raised and lowered characters)
    typing = Signal()  # the cursor or the selection moved in the text being typed
    textDeleted = Signal(str)
    # other graph objects (refract.render.qt.object_at): "set.<i>", "bracket.<j>", "shape.<n>"
    objectMoved = Signal(str, float, float)  # id, dx, dy (points)
    objectsMoved = Signal(list, float, float)  # several objects chosen together
    shapeEndMoved = Signal(str, int, float, float)  # id, end 1 or 2, dx, dy
    shapeDrawn = Signal(str, float, float, float, float)  # kind, x1, y1, x2, y2 (points from the plot's top-left)

    contextRequested = Signal(str, QPoint, float, float)  # object id ("" none), global point, graph point x, y
    graphMoved = Signal(float, float)  # the whole graph moved on the page (points)
    zoomRequested = Signal(float, QPointF)  # new scale, the widget point to keep in place

    def __init__(self, graph, zoom: float | None = None, selected: str | None = None,
                 page_offset: tuple[float, float] = (0.0, 0.0), locked=(), groups=()):
        super().__init__()
        self.locked = set(locked)  # objects that are not moved or resized
        self.groups = [list(g) for g in groups]  # objects chosen and moved together
        self.graph = graph
        self.lay = qt.layout(graph)
        self.items = qt.text_items(graph, self.lay)
        self.margins = qt.overflow(graph, self.lay)  # objects beyond the graph's box are drawn too
        self.tool: str | None = None  # a drawing tool: a kind of refract.render.shape_kinds.KINDS
        self.tool_label: str | None = None  # lines with text: the text the new object starts with
        self._draw: tuple | None = None  # drawing: start and current page points
        self._end: int | None = None  # dragging a drawn object's end (1, 2)
        self.selected = selected if selected == "graph" or self._known(selected) else None
        # chosen together: data sets, or objects that can be moved (texts, brackets, drawn objects)
        self.group: list[str] = self._with_group(self.selected)
        self.editor = None
        self.successor: GraphCanvas | None = None  # the canvas that took this one's place (the graph was redrawn)
        self._typed: str = ""  # the text being typed, with its raised and lowered characters
        self._script_next: int | None = None  # raised (1) or lowered (-1): what is typed next
        self._typed_map = None  # where its characters are drawn
        self._typed_from: int | None = None  # selecting its characters with the mouse: where that started
        self._drag, self._delta = None, (0.0, 0.0)
        self._band = None  # rubber band (widget points): start, current
        self._pan = None  # panning: last widget point
        self._preview = None  # (image, dx, dy) drawn while dragging a text
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMouseTracking(False)
        self.page = page_size(self.lay)
        # the graph's top-left corner on the page: its plot centred (so moving a
        # title does not shift the axes), then where the user moved it
        left, top, right, bottom = self.lay.plot
        self.page_offset = page_offset
        self.graph_at = (self.page[0] / 2 - (left + right) / 2 + page_offset[0],
                         self.page[1] * 0.45 - (top + bottom) / 2 + page_offset[1])
        self._origin, self._k = (20.0, 20.0), 1.0  # where the graph was last drawn, and its scale
        self._page_origin = (20.0, 20.0)
        self._image, self._image_k = None, 0.0  # rendered graph, cached per scale
        self.set_zoom(zoom)

    def set_zoom(self, zoom: float | None) -> None:
        self.zoom = zoom
        if zoom is None:
            self.setMinimumSize(200, 150)
        else:
            self.setMinimumSize(int(self.page[0] * zoom) + 40, int(self.page[1] * zoom) + 40)
        self.update()

    def scale(self) -> float:
        pad = 20
        if self.zoom is not None:
            return self.zoom
        return min((self.width() - 2 * pad) / self.page[0], (self.height() - 2 * pad) / self.page[1], 2.0)

    def sizeHint(self) -> QSize:
        return QSize(int(self.page[0]) + 40, int(self.page[1]) + 40)

    def _settle_place(self) -> tuple[float, float, float]:
        """Where the page and the graph lie on the widget now: the page's corner, and the scale."""
        k = self.scale()
        w, h = self.page[0] * k, self.page[1] * k
        x, y = max(20, (self.width() - w) / 2), max(20, (self.height() - h) / 2)
        self._page_origin, self._k = (x, y), k
        self._origin = (x + self.graph_at[0] * k, y + self.graph_at[1] * k)
        return x, y, k

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), look.color("canvas"))
        if self.scale() <= 0:
            return
        x, y, k = self._settle_place()
        w, h = self.page[0] * k, self.page[1] * k
        for d, alpha in ((4, 25), (2, 45)):  # soft shadow
            p.fillRect(QRectF(x + d, y + d, w, h), QColor(0, 0, 0, alpha))
        p.fillRect(QRectF(x, y, w, h), QColor(255, 255, 255))
        dpr = self.devicePixelRatioF()
        if self._image is None or self._image_k != k * dpr:
            self._image = qt.to_image(self.graph, k * dpr, lay=self.lay, margins=self.margins)
            self._image_k = k * dpr
            self._image.setDevicePixelRatio(dpr)
        gx, gy = self._origin
        ml, mt = self.margins[0], self.margins[1]  # the image starts this far left of and above the graph
        if self.selected == "graph" and self._drag is not None:
            p.drawImage(QPointF(gx + (self._delta[0] - ml) * k, gy + (self._delta[1] - mt) * k), self._image)
        elif self._preview is not None:
            img, ddx, ddy = self._preview
            p.drawImage(QPointF(gx + ddx * k, gy + ddy * k), img)
        else:
            p.drawImage(QPointF(gx - ml * k, gy - mt * k), self._image)
        self.paint_overlay(p)
        p.end()

    def page_point(self, wx: float, wy: float) -> tuple[float, float]:
        """Widget coordinates -> graph points."""
        return (wx - self._origin[0]) / self._k, (wy - self._origin[1]) / self._k

    def object_at(self, wx: float, wy: float) -> tuple[str, int | None]:
        return qt.hit(self.graph, self.lay, *self.page_point(wx, wy))

    # ------------------------------------------------------ text objects
    def text_at(self, wx: float, wy: float):
        return qt.text_at(self.items, *self.page_point(wx, wy))

    def _known(self, key: str | None) -> bool:
        return key is not None and (any(t.id == key for t in self.items) or
                                    qt.object_box(self.graph, self.lay, key) is not None)

    def object_box(self, key: str | None):
        return qt.object_box(self.graph, self.lay, key) if key else None

    def _ends(self, key: str | None) -> list[tuple[int, float, float]]:
        """A selected object's handles: (end, page x, page y) - a drawn object's
        two ends (corners), a bracket's left and right ends."""
        if key and key.startswith(("bracket.", "abr.")):  # its ends and its legs' tips
            return qt.bracket_handles(self.graph, self.lay, key)
        if not key or not key.startswith("shape."):
            return []
        n = int(key.split(".")[1])
        if n >= len(self.graph.shapes):
            return []
        from ..render.shape_kinds import leg_tips

        sh, (left, top) = self.graph.shapes[n], self.lay.plot[:2]
        return [(k, left + float(sh.get(f"x{k}") or 0), top + float(sh.get(f"y{k}") or 0)) for k in (1, 2)] + \
            [(k, left + x, top + y) for k, x, y in leg_tips(sh)]  # a bracket: its legs' tips too

    def select(self, key: str | None) -> None:
        if key is not None and key != "graph" and not self._known(key):
            key = None
        self.group = self._with_group(key)
        if key != self.selected:
            self.selected = key
            self.textSelected.emit(key or "")
        self.update()

    @staticmethod
    def can_move(key: str | None) -> bool:
        """Titles, legends, free texts, brackets and drawn objects (not data sets, tick labels or the graph)."""
        return bool(key) and key != "graph" and not key.startswith("set.") and not key.endswith(".labels")

    def _with_group(self, key: str | None) -> list[str]:
        """What is chosen with `key`: itself, and the objects it is grouped with."""
        if (key or "").startswith("set."):
            return [key]
        if not self.can_move(key):
            return []
        mates = next((g for g in self.groups if key in g), [])
        return [key, *(k for k in mates if k != key and self._known(k))]

    def movable(self) -> list[str]:
        """The chosen objects a drag or an arrow key moves: those not locked."""
        return [k for k in self.group if self.can_move(k) and k not in self.locked]

    def toggle_set(self, key: str) -> None:
        """Shift / Cmd-click on a data set or an object: added to what is chosen, or taken out of it."""
        sets = key.startswith("set.")
        if not self.group or self.group[0].startswith("set.") != sets:
            self.select(key)
            return
        own = self._with_group(key)
        if key in self.group:
            left = [k for k in self.group if k not in own]
            if left:
                self.group = left
                if self.selected not in left:
                    self.selected = left[0]
        else:
            self.group += [k for k in own if k not in self.group]
        self.textSelected.emit(self.selected or "")
        self.update()

    def set_group(self, keys: list[str]) -> None:
        keys = [k for k in keys if self._known(k)]
        if keys:
            self.selected, self.group = keys[0], list(keys)
            self.textSelected.emit(self.selected)
            self.update()

    def item(self, key: str | None):
        return next((t for t in self.items if t.id == key), None)

    def graph_rect(self) -> QRectF:
        """The graph's box in widget coordinates."""
        return QRectF(self._origin[0], self._origin[1], self.lay.width * self._k, self.lay.height * self._k)

    def _forward(self, e, handler: str) -> bool:
        """This canvas was replaced while the mouse is used on it (a click that ends typing changes the graph): the
        new one takes the event."""
        now = self
        while now.successor is not None:
            now = now.successor
        if now is self:
            return False
        now._settle_place()  # it may not be painted yet
        at = QPointF(now.mapFromGlobal(e.globalPosition()))
        getattr(now, handler)(QMouseEvent(e.type(), at, e.globalPosition(), e.button(), e.buttons(), e.modifiers()))
        return True

    def mousePressEvent(self, e) -> None:
        if self._forward(e, "mousePressEvent"):  # a field of the panel lost the focus to this click
            return
        pos = e.position()
        if self.editor is not None:
            at = self._typed_index(pos) if e.button() == Qt.LeftButton else None
            if at is not None:  # inside the text being typed: put the cursor there, drag to select
                if e.modifiers() & Qt.ShiftModifier and self._typed_from is not None:
                    self._mark(self._typed_from, at)
                else:
                    self._typed_from = at
                    self.editor.setCursorPosition(units(self.editor.text(), at))
                self._typed_drag = True
                return
            self.finish_edit(True)
        self.setFocus()
        if self._forward(e, "mousePressEvent"):
            return
        if e.button() == Qt.MiddleButton or (e.button() == Qt.LeftButton and e.modifiers() & Qt.AltModifier):
            self._pan = (pos.x(), pos.y())  # Option-drag or the middle button pans
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() != Qt.LeftButton:
            return
        if self.tool is not None:  # drawing an object: drag from one end (corner) to the other
            pt = self.page_point(pos.x(), pos.y())
            self._draw = (pt, pt)
            return
        pt = self.page_point(pos.x(), pos.y())
        near = [(math.hypot(pt[0] - hx, pt[1] - hy), k) for k, hx, hy in self._ends(self.selected)]
        near = [x for x in near if x[0] <= 5 / max(self._k, 0.1) + 2]
        if near and self.selected not in self.locked:  # a selected object's handle (the nearest): move that end or leg
            self._end, self._drag, self._delta = min(near)[1], (pos.x(), pos.y()), (0.0, 0.0)
            return
        obj = qt.object_at(self.graph, self.lay, *pt)
        t = self.text_at(pos.x(), pos.y())
        if e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier | Qt.MetaModifier):
            one = obj if obj is not None and (t is None or obj.startswith("shape.")) else t.id if t is not None else None
            if one is not None and one.startswith("legend."):
                one = "legend"
            if one is not None and (one.startswith("set.") or self.can_move(one)):
                self.toggle_set(one)  # several chosen together
                return
        over = obj if obj is not None and obj.startswith("shape.") else t.id if t is not None else obj
        if len(self.group) > 1 and over in self.group:  # one of several chosen: they stay chosen, a drag moves them
            self._drag, self._delta = (pos.x(), pos.y()), (0.0, 0.0)
            return
        if obj is not None and obj.startswith("shape."):  # drawn objects lie on top of everything
            self.select(obj)
            self._drag, self._delta = (pos.x(), pos.y()), (0.0, 0.0)
            return
        if t is not None and t.id.startswith("legend.") and self.selected not in ("legend",) + tuple(
                x.id for x in self.items if x.id.startswith("legend.")):
            t = self.item("legend")  # a first click takes the whole legend, the next one the entry
        if t is not None:
            self.select(t.id)
        elif obj is not None:
            self.select(obj)
        elif self.graph_rect().contains(pos) and not e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier |
                                                                      Qt.MetaModifier):
            self.select("graph")
        else:  # beside the graph, or with Shift held on it: a rubber band
            self.select(None)
            self._band = (pos, pos)
            return
        self._drag = (pos.x(), pos.y())
        self._delta = (0.0, 0.0)

    def mouseMoveEvent(self, e) -> None:
        if self._forward(e, "mouseMoveEvent"):
            return
        pos = e.position()
        if self.editor is not None and getattr(self, "_typed_drag", False):
            at = self._typed_index(pos, near=True)
            if at is not None and self._typed_from is not None:
                self._mark(self._typed_from, at)
            return
        if self._pan is not None:
            self.panRequested.emit(pos.x() - self._pan[0], pos.y() - self._pan[1])
            self._pan = (pos.x(), pos.y())
            return
        if self._band is not None:
            self._band = (self._band[0], pos)
            self.update()
            return
        if self._draw is not None:
            pt = self.page_point(pos.x(), pos.y())
            if e.modifiers() & Qt.ShiftModifier:  # Shift: lines at 45-degree steps, squares and circles
                pt = _constrained(self._draw[0], pt, self.tool)
            self._draw = (self._draw[0], pt)
            self.update()
            return
        if self._drag is None or self.selected is None:
            return
        self._delta = ((pos.x() - self._drag[0]) / self._k, (pos.y() - self._drag[1]) / self._k)
        keys = [self.selected] if self._end is not None else self.movable()
        if self.selected != "graph" and not keys:  # data sets are formatted, not moved; locked objects stay
            self._delta = (0.0, 0.0)
            return
        if self.selected != "graph":
            self._preview = self._moved_preview(keys, *self._delta, end=self._end)
        self.update()

    def mouseReleaseEvent(self, e) -> None:
        if self._forward(e, "mouseReleaseEvent"):
            return
        self._typed_drag = False
        if self._pan is not None:
            self._pan = None
            self.unsetCursor()
            return
        if self._band is not None:
            a, b = self._band
            self._band = None
            band = QRectF(a, b).normalized()
            inside = self.inside(band) if band.width() > 3 and band.height() > 3 else []
            if inside:  # the objects wholly inside it
                self.select(inside[0])
                for k in inside:  # each with those it is grouped with
                    self.group += [m for m in self._with_group(k) if m not in self.group]
                self.textSelected.emit(self.selected or "")
            elif band.width() > 3 and band.intersects(self.graph_rect()):
                self.select("graph")
            self.update()
            return
        if self._draw is not None:
            (x1, y1), (x2, y2) = self._draw
            self._draw = None
            self.update()
            left, top = self.lay.plot[:2]
            if math.hypot(x2 - x1, y2 - y1) >= 3:
                self.shapeDrawn.emit(self.tool + (":text" if self.tool_label else ""), x1 - left, y1 - top, x2 - left,
                                     y2 - top)
            return
        moved = self._drag is not None and self.selected is not None and math.hypot(*self._delta) >= 1.0
        dx, dy = self._delta
        end, self._end = self._end, None
        self._drag, self._delta, self._preview = None, (0.0, 0.0), None
        self.update()
        if moved and self.selected == "graph":  # the view redraws: this canvas is replaced
            self.graphMoved.emit(round(dx, 2), round(dy, 2))
        elif moved and end is not None:
            self.shapeEndMoved.emit(self.selected, end, round(dx, 2), round(dy, 2))
        elif moved:
            self._move(self.movable(), round(dx, 2), round(dy, 2))

    def _move(self, keys: list[str], dx: float, dy: float) -> None:
        if len(keys) > 1:
            self.objectsMoved.emit(keys, dx, dy)
        elif keys and keys[0].startswith(("shape.", "bracket.", "abr.")):
            self.objectMoved.emit(keys[0], dx, dy)
        elif keys:
            self.textMoved.emit(keys[0], dx, dy)

    def inside(self, band: QRectF) -> list[str]:
        """The objects that can be moved and lie wholly inside a widget rectangle."""
        keys = [f"shape.{n}" for n in range(len(self.graph.shapes))] + \
            [f"abr.{n}" for n in range(len(self.graph.annotations))] + \
            [f"bracket.{n}" for n in range(len(self.graph.significance))]
        boxes = [(k, self.object_box(k)) for k in keys]
        boxes += [(t.id, t.rect) for t in self.items
                  if self.can_move(t.id) and not t.id.startswith(("legend.", "sig.")) and not t.placeholder]
        return [k for k, b in boxes if b is not None and band.contains(self.widget_rect(b))]

    def box_of(self, key: str) -> tuple[float, float, float, float] | None:
        """An object's box in graph points."""
        t = self.item(key)
        return t.rect if t is not None else self.object_box(key)

    def _moved_preview(self, keys: list[str], dx: float, dy: float, end: int | None = None):
        """The graph drawn with these objects moved (dx, dy) - a drawn object's
        `end` only, when given - and where to put it so that its plot stays in
        place: what a drag shows."""
        import copy

        g = copy.deepcopy(self.graph)
        for key in keys:
            self._move_in(g, key, dx, dy, end)
        lay = qt.layout(g)
        k = self._k * self.devicePixelRatioF()
        m = qt.overflow(g, lay)
        img = qt.to_image(g, k, lay=lay, margins=m)
        img.setDevicePixelRatio(self.devicePixelRatioF())
        return img, self.lay.plot[0] - lay.plot[0] - m[0], self.lay.plot[1] - lay.plot[1] - m[1]

    @staticmethod
    def _move_in(g, key: str, dx: float, dy: float, end: int | None) -> None:
        kind, _, rest = key.partition(".")
        if kind == "shape":
            sh = g.shapes[int(rest)]
            if end in (3, 4):  # a leg's tip
                from ..render.shape_kinds import leg_change, legs

                sh[f"leg{end - 2}"] = max(0.0, legs(sh)[end - 3] + leg_change(sh, dx, dy))
            else:
                for k in ((end,) if end else (1, 2)):
                    sh[f"x{k}"] = float(sh.get(f"x{k}") or 0) + dx
                    sh[f"y{k}"] = float(sh.get(f"y{k}") or 0) + dy
        elif kind == "abr":
            from ..render import formatting as FM

            f = {1: {"left": dx}, 2: {"right": dx}, 3: {"leg_first": dy}, 4: {"leg_last": dy}}.get(end) or \
                {"dx": dx, "dy": dy}
            FM._annotation_bracket(g, int(rest), f)
        elif kind == "bracket" and end:
            b = g.significance[int(rest)] = dict(g.significance[int(rest)])
            dx, dy = _along_bracket(g, key, dx, dy)
            name, d = {1: ("dl", dx), 2: ("dr", dx), 3: ("ll", dy), 4: ("lr", dy)}[end]
            b[name] = b.get(name, 0.0) + d
        elif kind in ("ann", "note"):
            for k, a in enumerate(g.annotations):
                if a["kind"] == "text" and (a.get("note") == int(rest) if kind == "note" else k == int(rest)
                                            and "note" not in a):
                    from ..render import formatting as FM

                    FM.move_text(a, dx, dy)
        else:
            ox, oy = g.offsets.get(key, (0.0, 0.0))
            g.offsets[key] = (ox + dx, oy + dy)

    panRequested = Signal(float, float)
    toolDone = Signal()  # Escape: leave the drawing tool

    def wheelEvent(self, e) -> None:
        """Pinch (or Ctrl / Cmd + wheel) zooms about the pointer; plain scrolling pans."""
        if e.modifiers() & (Qt.ControlModifier | Qt.MetaModifier):
            step = e.angleDelta().y() or e.pixelDelta().y()
            if step:
                self.zoomRequested.emit(self._k * (1.0015 ** step), e.position())
            e.accept()
            return
        e.ignore()  # the scroll area scrolls

    def event(self, e) -> bool:
        from PySide6.QtCore import QEvent

        if e.type() == QEvent.NativeGesture and e.gestureType() == Qt.ZoomNativeGesture:
            self.zoomRequested.emit(self._k * (1.0 + e.value()), e.position())
            return True
        return super().event(e)

    def contextMenuEvent(self, e) -> None:
        """Right-click: the object under the pointer is selected and its menu asked for."""
        if self.editor is not None:
            self.finish_edit(True)
        now = self
        while now.successor is not None:
            now = now.successor
        if now is not self:  # the typed text changed the graph: the canvas that replaced this one takes the click
            now._settle_place()
            now.contextMenuEvent(QContextMenuEvent(e.reason(), now.mapFromGlobal(e.globalPos()), e.globalPos(),
                                                   e.modifiers()))
            return
        pos = e.pos()
        x, y = self.page_point(pos.x(), pos.y())
        obj = qt.object_at(self.graph, self.lay, x, y)
        t = self.text_at(pos.x(), pos.y())
        key = obj if obj is not None and obj.startswith("shape.") else (t.id if t is not None else obj)
        if key is None and self.graph_rect().contains(QPointF(pos)):
            key = "graph"
        if not (key in self.group and len(self.group) > 1):  # a right-click on a chosen data set keeps them all
            self.select(key)
        self.contextRequested.emit(key or "", e.globalPos(), x, y)

    def mouseDoubleClickEvent(self, e) -> None:
        if self._forward(e, "mouseDoubleClickEvent"):
            return
        if self.editor is not None:  # in the text being typed: the word
            at = self._typed_index(e.position())
            if at is not None:
                text = str(self._typed)
                a = b = at
                while a > 0 and text[a - 1].isalnum():
                    a -= 1
                while b < len(text) and text[b].isalnum():
                    b += 1
                self._mark(a, b)
            return
        t = self.text_at(e.position().x(), e.position().y())
        if t is not None and t.editable:
            if t.id.startswith("sig.") and int(t.id[4:]) < len(self.graph.significance) and \
                    self.graph.significance[int(t.id[4:])].get("letters"):
                self.activated.emit("letters", -1)  # the letters come from the comparisons: their options
                return
            self.select(t.id)
            self.edit(t.id)
            return
        kind, i = self.object_at(e.position().x(), e.position().y())
        self.activated.emit(kind, -1 if i is None else i)

    def keyPressEvent(self, e) -> None:
        if clipboard_key(self, e):
            return
        arrows = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}
        if self.selected and e.key() in arrows:  # nudge: 1 pt, 10 with Shift
            dx, dy = arrows[e.key()]
            step = 10.0 if e.modifiers() & Qt.ShiftModifier else 1.0
            if self.selected == "graph":
                self.graphMoved.emit(dx * step, dy * step)
            else:
                self._move(self.movable(), dx * step, dy * step)
            return
        if (self.selected == "graph" or (self.selected or "").startswith("set.")) and \
                e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            return
        if self.selected and e.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.textDeleted.emit(self.selected)
        elif self.selected and self.item(self.selected) is not None and e.key() in (Qt.Key_Return, Qt.Key_Enter) \
                and self.item(self.selected).editable:
            self.edit(self.selected)
        elif e.key() == Qt.Key_Escape:
            if self.tool is not None:
                self.toolDone.emit()
            self.select(None)
        else:
            super().keyPressEvent(e)

    def widget_rect(self, rect) -> QRectF:
        x0, y0, x1, y1 = rect
        ox, oy, k = self._origin[0], self._origin[1], self._k
        return QRectF(ox + x0 * k, oy + y0 * k, (x1 - x0) * k, (y1 - y0) * k)

    def edit(self, key: str) -> None:
        """Type over a text object in place: the text is drawn where it is,
        in its own font and direction (the Y title bottom up), black on white,
        with a cursor; a hidden line edit takes the keys (input methods,
        selection, the clipboard). Return keeps the text, Escape leaves it,
        clicking elsewhere keeps it."""
        t = self.item(key)
        if t is None:
            return
        from PySide6.QtWidgets import QLineEdit

        self.finish_edit(False)
        self._typed, self._script_next, self._typed_from = t.text, None, None
        ed = QLineEdit(str(t.text).replace("\n", BREAK), self)  # one character for one: places in it are the text's
        ed.setObjectName("textEditor")
        ed.setProperty("key", key)
        ed.setFrame(False)
        ed.setStyleSheet("background: transparent; color: transparent; selection-background-color: transparent;"
                         " selection-color: transparent; border: none;")
        ed.setGeometry(0, 0, 2, 2)  # takes the keys; the canvas draws the text
        ed.returnPressed.connect(lambda: self.finish_edit(True))
        ed.textChanged.connect(self._typed_changed)
        for sig in (ed.cursorPositionChanged, ed.selectionChanged):
            sig.connect(self.update)
            sig.connect(self.typing)
        ed.installEventFilter(self)
        self.setFocusProxy(ed)  # a click in the text being typed leaves the keys with it
        ed.show()
        ed.setFocus()
        ed.selectAll()
        self.editor = ed
        self.update()
        self.typing.emit()

    # places in the editor count UTF-16 units, those in the text characters (an emoji: two, and one)
    def _cursor(self) -> int:
        return characters(self.editor.text(), self.editor.cursorPosition())

    def _marked(self) -> tuple[int, int]:
        """The selected characters of the text being typed: from, to."""
        a = characters(self.editor.text(), max(self.editor.selectionStart(), 0))
        return a, a + len(self.editor.selectedText())

    def _mark(self, a: int, b: int) -> None:
        text = self.editor.text()
        self.editor.setSelection(units(text, a), units(text, b) - units(text, a))

    def clip(self, what: str) -> None:
        """Cut, copy or paste in the text being typed; its line breaks are line breaks elsewhere too."""
        from PySide6.QtWidgets import QApplication

        ed, board = self.editor, QApplication.clipboard()
        if what == "paste":
            ed.insert(board.text().strip("\r\n").replace("\r\n", "\n").replace("\r", "\n").replace("\n", BREAK))
        elif ed.hasSelectedText():
            board.setText(ed.selectedText().replace(BREAK, "\n"))
            if what == "cut":
                ed.del_()

    def _typed_changed(self, text: str) -> None:
        """Keep the raised and lowered characters of the text while it is typed over."""
        old, new = self._typed, text.replace(BREAK, "\n")
        out = rich.retext(old, new)
        if self._script_next is not None and len(new) > len(old):  # what was just typed
            end = self._cursor()
            looks = list(rich.looks_of(out))
            for i in range(max(0, end - (len(new) - len(old))), min(end, len(looks))):
                looks[i] = looks[i]._replace(script=self._script_next)
            out = rich.make(new, looks)
        self._typed = out
        self.update()

    def script(self, way: int) -> bool:
        """Raise (1) or lower (-1) the selected characters of the text being typed, or put them back; none
        selected: what is typed next."""
        ed = self.editor
        if ed is None:
            return False
        if not ed.hasSelectedText():
            self._script_next = 0 if self.script_state() == way else way
            self.typing.emit()
            return True
        self._typed = scripted(self._typed, *self._marked(), way)
        self.update()
        self.typing.emit()
        return True

    def script_state(self) -> int:
        """1 or -1 when the selected characters of the text being typed (or what is typed next) are raised or
        lowered."""
        ed = self.editor
        looks = rich.looks_of(self._typed)
        if ed is None or not looks:
            return self._script_next or 0
        if ed.hasSelectedText():
            a, b = self._marked()
            some = {x.script for x in looks[a:b]}
            return some.pop() if len(some) == 1 else 0
        if self._script_next is not None:
            return self._script_next
        k = self._cursor()
        return looks[k - 1].script if 0 < k < len(looks) and looks[k - 1].script == looks[k].script else 0

    def eventFilter(self, obj, ev) -> bool:
        from PySide6.QtCore import QEvent

        if obj is self.editor and ev.type() == QEvent.KeyPress:
            if ev.key() == Qt.Key_Escape:
                self.finish_edit(False)
                return True
            if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and ev.modifiers() & Qt.ShiftModifier:  # another line
                obj.insert(BREAK)
                return True
            for keys, what in ((QKeySequence.Copy, "copy"), (QKeySequence.Cut, "cut"), (QKeySequence.Paste, "paste")):
                if ev.matches(keys):
                    self.clip(what)
                    return True
        if obj is self.editor and ev.type() == QEvent.FocusOut and ev.reason() != Qt.PopupFocusReason:  # (a menu: Insert Symbol)
            self.finish_edit(True)
        return False

    def finish_edit(self, keep: bool) -> None:
        ed, self.editor = self.editor, None
        if ed is None:
            return
        key, text = ed.property("key"), self._typed
        had = ed.hasFocus()
        self.setFocusProxy(None)
        ed.removeEventFilter(self)
        if had:
            self.setFocus()
        ed.hide()
        ed.deleteLater()
        self._typed_map = None
        self.update()
        t = self.item(key)
        if keep and t is not None and (str(text) != str(t.text) or rich.scripts(text) != rich.scripts(t.text)):
            self.textEdited.emit(key, text)
        else:
            self.typing.emit()

    def _typed_index(self, pos, near: bool = False) -> int | None:
        """The character of the text being typed under a widget point (None: outside; near: the nearest)."""
        if self._typed_map is None:
            return None
        back, box, lines = self._typed_map
        q = back.map(QPointF(pos))
        if not near and not box.adjusted(-4, -3, 4, 3).contains(q):
            return None
        _top, start, edges = min(lines, key=lambda ln: abs(q.y() - ln[0]))
        return start + min(range(len(edges)), key=lambda i: abs(q.x() - edges[i]))

    def _paint_editor(self, p) -> None:
        """The text being typed, drawn in place on white, with its cursor."""
        from PySide6.QtGui import QPen

        ed = self.editor
        t = self.item(ed.property("key"))
        if t is None:
            return
        text = self._typed
        font = qt._sfont(self.graph, t.style or TextStyle(), t.size, t.bold)
        m = qt._metrics(font)
        lines, w, _h = qt._text_lines(m, text)
        _, was, _h = qt._text_lines(m, t.text)
        pitch = qt._pitch(m)
        p.save()
        p.translate(self._origin[0], self._origin[1])
        p.scale(self._k, self._k)
        x0, y0, x1, y1 = t.rect
        p.fillRect(QRectF(x0 - 2, y0 - 1, x1 - x0 + 4, y1 - y0 + 2), QColor(255, 255, 255))  # hide the old text
        ox, oy = t.origin
        if t.angle:
            p.translate(ox, oy)
            p.rotate(t.angle)
            ox = oy = 0.0
        how = getattr(t.style, "align", None)
        if t.id in ("title", "x.title", "y.title") or t.id.startswith("note."):  # centred texts grow both ways
            ox -= (w - was) / 2
        box = QRectF(ox - 3, oy - m.ascent() - 2, max(w, 8) + 6,
                     m.ascent() + m.descent() + 4 + pitch * (len(lines) - 1))
        p.fillRect(box, QColor(255, 255, 255))
        p.setPen(QPen(look.color("accent"), 0.8))
        p.setBrush(Qt.NoBrush)
        p.drawRect(box)
        at, places = 0, []  # each line: its baseline, first character and the characters' left edges
        for i, line in enumerate(lines):
            gap = w - qt.text_width(m, line, qt.TRACK_TEXT)
            left = ox + (0.0 if how == "left" else gap if how == "right" else gap / 2)
            edges = [left + qt.text_width(m, line[:k], qt.TRACK_TEXT) for k in range(len(line) + 1)]
            places.append((oy + i * pitch, at, edges))
            at += len(line) + 1
        if ed.hasSelectedText():
            a, b = self._marked()
            sel = QColor(look.color("accent"))
            sel.setAlpha(70)
            for y, start, edges in places:
                i, j = max(a - start, 0), min(b - start, len(edges) - 1)
                if i < j:
                    p.fillRect(QRectF(edges[i], y - m.ascent(), edges[j] - edges[i], m.ascent() + m.descent()), sel)
        p.setFont(font)
        for (y, _start, edges), line in zip(places, lines, strict=True):
            p.setPen(qt._qcolor(t.style.color if t.style is not None else (0, 0, 0, 255)))
            qt.draw_text(p, edges[0], y, line, qt.TRACK_TEXT)
        cur = self._cursor()
        y, start, edges = next(x for x in reversed(places) if x[1] <= cur)
        x = edges[min(cur - start, len(edges) - 1)]
        p.setPen(QPen(QColor(0, 0, 0), 1.0))
        p.drawLine(QPointF(x, y - m.ascent()), QPointF(x, y + m.descent()))
        self._typed_map = (p.transform().inverted()[0], box, [(y - m.ascent() / 2, s0, e0) for y, s0, e0 in places])
        p.restore()

    def _paint_placeholders(self, p) -> None:
        """Empty titles show where a click types one (on screen only)."""
        hint = QColor(look.color("faint"))
        for t in self.items:
            if not t.placeholder or t.text or (self.editor is not None and self.editor.property("key") == t.id):
                continue
            font = qt._sfont(self.graph, t.style or TextStyle(), t.size, t.bold)
            font.setItalic(True)
            p.save()
            p.translate(self._origin[0], self._origin[1])
            p.scale(self._k, self._k)
            p.translate(*t.origin)
            if t.angle:
                p.rotate(t.angle)
            p.setFont(font)
            p.setPen(hint)
            qt.draw_text(p, 0, 0, t.placeholder, qt.TRACK_TEXT)
            p.restore()

    def paint_overlay(self, p) -> None:
        from PySide6.QtGui import QPen

        self._paint_placeholders(p)
        if self.editor is not None:
            self._paint_editor(p)
            return
        if self._band is not None:
            a, b = self._band
            p.setPen(QPen(look.color("accent"), 1.0, Qt.DashLine))
            fill = QColor(look.color("accent"))
            fill.setAlpha(30)
            p.setBrush(fill)
            p.drawRect(QRectF(a, b).normalized())
        if self._draw is not None:  # the object being drawn
            (x1, y1), (x2, y2) = self._draw
            ox, oy, k = self._origin[0], self._origin[1], self._k
            p.setPen(QPen(look.color("accent"), 1.2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            left, top = self.lay.plot[:2]
            sh = {"kind": self.tool, "x1": x1 - left, "y1": y1 - top, "x2": x2 - left, "y2": y2 - top,
                  "color": tuple(look.color("accent").getRgb()), "width": 1.2,
                  "label": "*" if (self.tool_label or "") else ""}
            p.save()
            p.translate(ox, oy)
            p.scale(k, k)
            qt._draw_shapes(p, [sh], self.lay, self.graph)
            p.restore()
            return
        for other in self.group[1:] if len(self.group) > 1 else []:  # the other chosen data sets
            ob = self.box_of(other)
            if ob is not None:
                if other in self.movable():
                    ob = (ob[0] + self._delta[0], ob[1] + self._delta[1], ob[2] + self._delta[0], ob[3] + self._delta[1])
                p.setPen(QPen(look.color("accent"), 1.2, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawRect(self.widget_rect(ob).adjusted(-3, -3, 3, 3))
        box = self.object_box(self.selected) if self.selected and self.item(self.selected) is None and \
            self.selected != "graph" else None
        if box is not None:  # a data set, a bracket or a drawn object
            dx, dy = self._delta if self._end is None else (0.0, 0.0)
            if self.selected not in self.movable():
                dx = dy = 0.0
            r = self.widget_rect((box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)).adjusted(-3, -3, 3, 3)
            p.setPen(QPen(look.color("accent"), 1.2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            if self._preview is None or not self.selected.startswith("shape.") or self._end is None:
                p.drawRect(r)
            p.setBrush(look.color("faint" if self.selected in self.locked else "accent"))  # gray: locked
            for k_, hx, hy in self._ends(self.selected):
                ex, ey = (self._delta if self._end in (None, k_) else (0.0, 0.0))
                w = self.widget_rect((hx + ex, hy + ey, hx + ex, hy + ey))
                p.drawEllipse(QPointF(w.x(), w.y()), 4, 4)
            return
        if self.selected == "graph":
            r = self.graph_rect().translated(self._delta[0] * self._k, self._delta[1] * self._k)
            p.setPen(QPen(look.color("accent"), 1.2, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)
            p.setBrush(look.color("accent"))
            for cx, cy in ((r.left(), r.top()), (r.right(), r.top()), (r.left(), r.bottom()), (r.right(), r.bottom()),
                           (r.center().x(), r.top()), (r.center().x(), r.bottom()), (r.left(), r.center().y()),
                           (r.right(), r.center().y())):
                p.drawRect(QRectF(cx - 3, cy - 3, 6, 6))
            return
        t = self.item(self.selected)
        if t is None:
            return

        x0, y0, x1, y1 = t.rect
        dx, dy = self._delta
        r = self.widget_rect((x0 + dx, y0 + dy, x1 + dx, y1 + dy)).adjusted(-3, -2, 3, 2)
        pen = QPen(look.color("accent"), 1.2, Qt.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawRect(r)
        if t.editable:  # corner handles
            p.setBrush(look.color("faint" if t.id in self.locked else "accent"))
            for cx, cy in ((r.left(), r.top()), (r.right(), r.top()), (r.left(), r.bottom()), (r.right(), r.bottom())):
                p.drawRect(QRectF(cx - 2, cy - 2, 4, 4))


def clipboard_key(widget, e) -> bool:
    """Cut, Copy and Paste on a canvas: the window's commands."""
    w = widget.window()
    for keys, what in ((QKeySequence.Cut, "cut"), (QKeySequence.Copy, "copy"), (QKeySequence.Paste, "paste")):
        if e.matches(keys) and hasattr(w, "_clipboard"):
            w._clipboard(what)
            return True
    return False


def scripted(text: str, a: int, b: int, way: int) -> str:
    """The text with characters a to b raised (1) or lowered (-1); put back when they all are already."""
    looks = list(rich.looks_of(text))
    new = 0 if looks[a:b] and all(x.script == way for x in looks[a:b]) else way
    looks[a:b] = [x._replace(script=new) for x in looks[a:b]]
    return rich.make(str(text), looks)


def _constrained(a: tuple[float, float], b: tuple[float, float], tool: str | None) -> tuple[float, float]:
    """End point b with Shift held: lines at 0, 45, 90 degrees; boxes square."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    if tool in ("rect", "ellipse", "circle", "square", "roundrect"):
        d = max(abs(dx), abs(dy))
        return a[0] + math.copysign(d, dx or 1), a[1] + math.copysign(d, dy or 1)
    ang = round(math.atan2(dy, dx) / (math.pi / 4)) * (math.pi / 4)
    r = math.hypot(dx, dy)
    return a[0] + r * math.cos(ang), a[1] + r * math.sin(ang)


class GraphView(QWidget):
    """A graph sheet: rebuilt from the project on refresh(); graphs of edited
    tables autoscale instead of using the ranges cached in the file. The
    window's bottom bar zooms it and tells its size (zoomChanged, status)."""

    zoomChanged = Signal()

    def __init__(self, doc, index: int):
        super().__init__()
        self.doc, self.index = doc, index
        self.graph = None
        self.canvas: GraphCanvas | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        bar = QWidget()
        bar.setObjectName("zoombar")
        bar.setAttribute(Qt.WA_StyledBackground)
        row = QHBoxLayout(bar)
        row.setContentsMargins(10, 3, 10, 3)
        self.zoom: float | None = None  # None: the page fitted to the view
        self.status = ""
        if self._extra_controls(row):
            row.addStretch(1)
            outer.addWidget(bar)
        else:
            bar.deleteLater()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        from .object_panel import ObjectPanel

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.scroll, 1)
        self.tool: str | None = None  # the drawing tool in use (refract.ui.main_window's Draw group)
        self._select_next: str | None = None
        self.panel = ObjectPanel(self)
        body.addWidget(self.panel)
        outer.addLayout(body, 1)
        self.refresh()

    def _extra_controls(self, row) -> bool:
        """Subclasses add their own controls to a bar on top (True: they did)."""
        return False

    def _activated(self, kind: str, index: int) -> None:
        w = self.window()
        if hasattr(w, "format_object"):
            w.format_object(kind, None if index < 0 else index)

    def build_graph(self):
        return self.doc.prism_graph(self.index)

    # formatting (the window's Format dialogs work on any graph view)
    def current_format(self) -> dict:
        return self.doc.prism_format(self.index)

    def set_format(self, fmt: dict) -> bool:
        return self.doc.set_prism_format(self.index, fmt)

    def zoom_scale(self) -> float | None:
        """The scale the page is shown at; None without a graph."""
        return self.canvas.scale() if self.canvas is not None else None

    def set_zoom(self, k: float | None) -> None:
        """Scale k, about the middle of the view; None: fit the page to the view."""
        if k is not None:
            if self.canvas is None:
                self.zoom = k  # for the graph that will be drawn here
            else:
                self.zoom_to(k, QPointF(self.scroll.horizontalScrollBar().value() + self.scroll.viewport().width() / 2,
                                        self.scroll.verticalScrollBar().value() + self.scroll.viewport().height() / 2))
            return
        self.zoom = None
        if self.canvas is not None:
            self.canvas.set_zoom(None)
        self.zoomChanged.emit()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        if self.zoom is None:
            look.later(self, self.zoomChanged)  # fitted: the scale follows the view's size

    def zoom_to(self, k: float, anchor=None) -> None:
        """Zoom to scale k (pinch, Ctrl/Cmd + wheel), keeping the page point
        under `anchor` (widget point) where it is."""
        if self.canvas is None:
            return
        k = max(0.1, min(8.0, k))
        bar_h, bar_v = self.scroll.horizontalScrollBar(), self.scroll.verticalScrollBar()
        if anchor is not None:
            px = (anchor.x() - self.canvas._page_origin[0]) / self.canvas._k
            py = (anchor.y() - self.canvas._page_origin[1]) / self.canvas._k
            view_x, view_y = anchor.x() - bar_h.value(), anchor.y() - bar_v.value()
        self.zoom = k
        self.canvas.set_zoom(k)
        self.canvas.adjustSize()
        self.scroll.widget().resize(max(self.scroll.viewport().width(), self.canvas.minimumWidth()),
                                    max(self.scroll.viewport().height(), self.canvas.minimumHeight()))
        self.canvas.repaint()
        if anchor is not None:
            x0, y0 = self.canvas._page_origin
            bar_h.setValue(int(x0 + px * k - view_x))
            bar_v.setValue(int(y0 + py * k - view_y))
        self.zoomChanged.emit()

    def pan(self, dx: float, dy: float) -> None:
        bar_h, bar_v = self.scroll.horizontalScrollBar(), self.scroll.verticalScrollBar()
        bar_h.setValue(int(bar_h.value() - dx))
        bar_v.setValue(int(bar_v.value() - dy))

    def move_graph(self, dx: float, dy: float) -> bool:
        """Move the graph on its page; one undo step."""
        import copy

        fmt = copy.deepcopy(self.current_format() or {})
        x, y = fmt.get("page") or (0.0, 0.0)
        fmt["page"] = [round(float(x) + dx, 2), round(float(y) + dy, 2)]
        return self.set_format(fmt)

    def _show(self, widget) -> None:
        """Put widget in the scroll area. The old one is only scheduled for deletion: a redraw can
        start inside its own event handler (Return in the in-place text editor), and deleting it
        there crashed the app. The keys stay with the graph when they were."""
        from PySide6.QtWidgets import QApplication

        old, focus = self.scroll.widget(), QApplication.focusWidget()
        had = old is not None and focus is not None and (focus is old or old.isAncestorOf(focus))
        bars = [(b, b.value()) for b in (self.scroll.horizontalScrollBar(), self.scroll.verticalScrollBar())]
        if isinstance(old, GraphCanvas):
            old.finish_edit(False)  # what was typed in it is kept already (settle)
            if isinstance(widget, GraphCanvas) and widget is not old:
                old.successor = widget
        self.scroll.takeWidget()
        self.scroll.setWidget(widget)
        for b, at in bars:
            b.setValue(at)
        if old is not None and old is not widget:
            old.hide()
            old.deleteLater()
        if isinstance(widget, GraphCanvas) and (had or widget.editor is not None):
            widget.setFocus()  # (its text editor's, when a text is being typed)

    def settle(self) -> None:
        """Take in what is being typed: a text on the graph, a value in the panel."""
        names = ("_select_next", "_group_next", "_edit_next")
        kept = [getattr(self, n, None) for n in names]  # meant for the change that comes after this one
        for n in names:
            setattr(self, n, None)
        try:
            if self.canvas is not None:
                self.canvas.finish_edit(True)
            if hasattr(self, "panel"):
                self.panel.settle()
        finally:
            for n, k in zip(names, kept, strict=True):
                setattr(self, n, k)

    def refresh(self) -> None:
        from ..render import formatting

        keep = self.canvas.selected if self.canvas is not None else None
        together = list(self.canvas.group) if self.canvas is not None and len(self.canvas.group) > 1 else []
        if keep and getattr(self, "_drawn_format", None) is not None:  # ids count the objects: follow them
            now = self.current_format()
            keep = next(iter(formatting.followed(self._drawn_format, now, [keep])), None)
            together = formatting.followed(self._drawn_format, now, together)
        told = getattr(self, "_select_next", None)
        keep, self._select_next = told or keep, None
        edit, self._edit_next = getattr(self, "_edit_next", None), None
        try:
            self._drawn_format = self.current_format() or {}
            self.graph = self.build_graph()
            fmt = self.current_format() or {}
            page = fmt.get("page") or (0.0, 0.0)
            self.canvas = GraphCanvas(self.graph, self.zoom, edit or keep, (float(page[0]), float(page[1])),
                                      fmt.get("locked") or (), fmt.get("groups") or ())
            self.canvas.typing.connect(self._typing)
            self.canvas.objectsMoved.connect(self.move_objects)
            self.canvas.graphMoved.connect(self.move_graph)
            self.canvas.zoomRequested.connect(self.zoom_to)
            self.canvas.panRequested.connect(self.pan)
            self.canvas.activated.connect(self._activated)
            self.canvas.textSelected.connect(self._text_selected)
            self.canvas.textMoved.connect(lambda key, dx, dy: self.change_text(key, move=(dx, dy)))
            self.canvas.textEdited.connect(lambda key, text: self.change_text(key, text=text))
            self.canvas.textDeleted.connect(self.delete_text)
            self.canvas.objectMoved.connect(lambda key, dx, dy: self.change_object(key, {"move": (dx, dy)}))
            self.canvas.shapeEndMoved.connect(self._end_moved)
            self.canvas.shapeDrawn.connect(self.add_shape)
            self.canvas.toolDone.connect(lambda: self.set_tool(None))
            self.canvas.contextRequested.connect(self.show_context_menu)
            group, self._group_next = getattr(self, "_group_next", None), None
            if not group and not told and not edit and len(together) > 1 and keep in together:
                group = [keep, *(k for k in together if k != keep)]
            if group:  # what was chosen together stays chosen after the change
                self.canvas.set_group(group)
            self._share_scheme()
            self.set_tool(self.tool)
            if edit:
                self.canvas.edit(edit)
            if self.canvas.selected:
                self._text_selected(self.canvas.selected)  # the toolbar shows the redrawn text's style
            lay, page = self.canvas.lay, self.canvas.page
            unit = prefs.get("view/units")
            self.status = (f"Graph {prefs.length(lay.width)} × {prefs.length(lay.height)} {unit} on a "
                           f"{prefs.length(page[0], '.4g')} × {prefs.length(page[1], '.4g')} {unit} page")
            self._show(self.canvas)
            if hasattr(self, "panel"):
                self.panel.show_for(self.canvas.selected)
        except NotImplementedError as e:
            self.graph, self.canvas = None, None
            self.status = ""
            self._show(Message(f"This graph cannot be drawn yet:\n{e}"))
        except Exception as e:  # noqa: BLE001 - shown in place of the graph: the window stays usable
            self.graph, self.canvas = None, None
            self.status = ""
            self._show(Message(f"This graph could not be drawn:\n{type(e).__name__}: {e}"))

    def _share_scheme(self) -> None:
        """Tell the colour menus which scheme this graph uses (its own colours when none was chosen)."""
        from ..render import schemes
        from . import color_menu
        from . import schemes_dialog as SD

        name = (self.current_format() or {}).get("scheme")
        cols = SD.all_schemes().get(name) if name else None
        if cols:
            color_menu.set_scheme(name, cols)
        elif self.graph is not None:
            color_menu.set_scheme("This graph's colours", schemes.colors_of(self.graph))

    def show_context_menu(self, key: str, pos, x: float, y: float) -> None:
        from . import context_menu

        context_menu.show(self, key, pos, x, y)

    # ---------------------------------------------------- text objects
    def _text_selected(self, key: str) -> None:
        w = self.window()
        if hasattr(w, "_text_controls"):
            w._text_controls(self)
        if hasattr(self, "panel"):
            self.panel.show_for(key or None)

    def _typing(self) -> None:
        w = self.window()
        if hasattr(w, "_text_controls"):
            w._text_controls(self)

    # ---------------------------------------------------- graph objects
    def chosen(self) -> list[str]:
        """The objects chosen on the canvas that can be moved, grouped and locked (the selected one first)."""
        c = self.canvas
        return [k for k in c.group if c.can_move(k)] if c is not None else []

    def move_objects(self, keys: list[str], dx: float, dy: float) -> bool:
        return self.place_objects({k: (dx, dy) for k in keys})

    def place_objects(self, moves: dict[str, tuple[float, float]]) -> bool:
        """Move several objects, each its own way; one undo step. They stay chosen."""
        from ..render import formatting

        fmt = self.current_format()
        for k, (dx, dy) in moves.items():
            if abs(dx) > 0.005 or abs(dy) > 0.005:
                fmt = formatting.with_object(fmt, k, {"move": (round(dx, 2), round(dy, 2))})
        return self._set_chosen(fmt)

    def _set_chosen(self, fmt: dict, keys: list[str] | None = None) -> bool:
        keys = keys or (list(self.canvas.group) if self.canvas is not None else [])
        self._select_next, self._group_next = (keys[0], keys) if keys else (None, None)
        done = self.set_format(fmt)
        if not done:
            self._select_next = self._group_next = None
        return done

    def set_tool(self, tool: str | None) -> None:
        """Draw lines, arrows, boxes or ellipses by dragging on the graph (None: select)."""
        self.tool = tool
        if self.canvas is not None:
            base, _, lab = (tool or "").partition(":")  # "<kind>:text": a line with text
            self.canvas.tool = base or None
            self.canvas.tool_label = "*" if lab else None
            if tool:
                self.canvas.setCursor(Qt.CrossCursor)
            else:
                self.canvas.unsetCursor()
        w = self.window()
        if hasattr(w, "_tool_changed"):
            w._tool_changed(tool)

    def add_shape(self, kind: str, x1: float, y1: float, x2: float, y2: float) -> str | None:
        """A drawn object (points from the plot's top-left), selected; one undo step."""
        from ..render import formatting

        kind, _, lab = kind.partition(":")
        fmt, key = formatting.add_shape(self.current_format(), kind, x1, y1, x2, y2)
        if lab:  # a line with text: starts with "*", edited in the Format panel
            fmt = formatting.with_shape(fmt, key, {"label": "*"})
        self.tool = None
        self._select_next = key
        if not self.set_format(fmt):
            self._select_next = None
            return None
        self.set_tool(None)
        return key

    def _end_moved(self, key: str, k: int, dx: float, dy: float) -> None:
        dx, dy = _along_bracket(self.graph, key, dx, dy)
        self.change_object(key, {"end": (k, dx, dy)})

    def change_object(self, key: str, values: dict) -> bool:
        """Change a graph object (formatting.with_object); one undo step. With several data sets chosen
        (Shift / Cmd-click), a change of one of them is made to every one of them."""
        from ..render import formatting

        keys = self.chosen_sets() if key.startswith("set.") and key in self.chosen_sets() else [key]
        fmt = self.current_format()
        for k in keys:
            fmt = formatting.with_object(fmt, k, {**values, **self._border_with(fmt, k, values)})
        self._select_next, self._group_next = key, keys if len(keys) > 1 else None
        return self.set_format(fmt)

    def _border_with(self, fmt: dict | None, key: str, values: dict) -> dict:
        """What a border needs to show: a colour for the width of symbols without a border, a width for the
        colour of a border turned off before."""
        kind, _, i = key.partition(".")
        if kind != "set" or "bar" in values or not i.isdigit() or int(i) >= len(self.graph.series):
            return {}
        s, had = self.graph.series[int(i)], ((fmt or {}).get("sets") or {}).get(i) or {}
        if values.get("border") and "border_width" not in values and had.get("border_width") == 0:
            return {"border_width": None}
        if values.get("border_width") and s.kind in ("points", "scatter") and s.symbol_border is None and \
                not values.get("border") and not had.get("border"):
            return {"border": "#000000"}
        return {}

    def chosen_sets(self) -> list[str]:
        """The data sets chosen together on the canvas (the selected one first)."""
        c = self.canvas
        return list(c.group) if c is not None and len(c.group) > 1 and c.group[0].startswith("set.") else []

    def change_graph(self, values: dict) -> bool:
        from ..render import formatting

        return self.set_format(formatting.merged(self.current_format(), [], values))

    def reset_object(self, key: str | None) -> bool:
        """A data set back to its default look."""
        import copy

        if not key or not key.startswith("set."):
            return False
        keys = self.chosen_sets() if key in self.chosen_sets() else [key]  # every chosen data set
        fmt = copy.deepcopy(self.current_format() or {})
        for k in keys:
            (fmt.get("sets") or {}).pop(k.split(".")[1], None)
        self._select_next, self._group_next = key, keys if len(keys) > 1 else None
        return self.set_format(fmt)

    def selected_text(self) -> str | None:
        return self.canvas.selected if self.canvas is not None else None

    def change_text(self, key: str, exact: bool = False, **values) -> bool:
        """Change a text object (text, move, style keys); one undo step. A rich text's raised and lowered
        characters are kept with it (exact: only those of the new text)."""
        from ..render import formatting

        if "text" in values:
            shown = self.canvas.item(key) if self.canvas is not None else None
            old = shown.text if shown is not None else ""
            text = values["text"] if exact else rich.retext(old, values["text"])
            parts = rich.scripts(text)
            values = {**values, "text": str(text), "scripts": parts if parts or rich.scripts(old) else None,
                      "scripts_of": str(text) if parts else None}
            if str(text) != str(old):  # other words: no longer the value it followed
                values["link"] = None
        return self.set_format(formatting.with_text(self.current_format(), key, values))

    def delete_text(self, key: str) -> bool:
        from ..render import formatting

        many = self.chosen()
        many = [k for k in many if not (k.startswith("sig.") and "bracket." + k[4:] in many)]  # goes with its bracket
        if self.canvas is not None:
            self.canvas.select(None)
        if len(many) > 1 and key in many:  # several objects: all of them, one undo step
            fmt = self.current_format()
            for k in sorted(many, key=lambda k: (k.partition(".")[0], -int(k.partition(".")[2])
                                                 if k.partition(".")[2].isdigit() else 0)):
                if k == "legend" or k.startswith("legend."):
                    continue
                fmt = formatting.remove_object(fmt, k)
            return self.set_format(fmt)
        if key.startswith("shape."):
            return self.set_format(formatting.remove_shape(self.current_format(), key))
        if key.startswith(("abr.", "bracket.")):  # a bracket: hidden (with its label)
            return self.set_format(formatting.remove_object(self.current_format(), key))
        shown = self.canvas.item(key) if self.canvas is not None else None
        if key == "legend" or (shown is not None and not shown.text and not key.startswith("note.")):
            return False  # nothing would disappear: no undo step, the document stays unmodified
        return self.set_format(formatting.remove_text(self.current_format(), key))

    def add_text(self, text: str = "Text", edit: bool = True, link: dict | None = None) -> str | None:
        """A text box in the middle of the plot, opened for typing; link: the value it follows (render.links)."""
        from ..render import formatting

        if self.canvas is None:
            return None
        left, top, right, bottom = self.canvas.lay.plot
        fmt, key = formatting.add_note(self.current_format(), (right - left) / 2, (bottom - top) / 2 - 8, text)
        if link:
            fmt["notes"][-1]["link"] = link
        if edit:
            self._edit_next = key
        else:
            self._select_next = key
        if not self.set_format(fmt):
            self._edit_next = self._select_next = None
            return None
        return key

    def text_state(self) -> dict | None:
        """The selected text object's style in effect (for the toolbar)."""
        from ..render import formatting

        key = self.selected_text()
        if key is None or self.graph is None or key.startswith(("set.", "shape.", "bracket.")) or key == "graph":
            return None
        ts = formatting.text_style(self.graph, key)
        size, bold = formatting.text_defaults(key)
        if ts is None:
            return {"key": key, "family": self.graph.font, "size": size, "bold": bold, "italic": False,
                    "underline": False}
        return {"key": key, "family": ts.family or self.graph.font, "size": ts.size or size,
                "bold": bold if ts.bold is None else ts.bold, "italic": ts.italic, "underline": ts.underline,
                "align": ts.align, "spacing": ts.spacing, "color": ts.color}

    def export(self, path: str) -> None:
        if self.graph is None:
            raise ValueError("nothing to export")
        low = path.lower()
        if low.endswith(".pdf"):
            qt.to_pdf(self.graph, path)
        elif low.endswith(".svg"):
            qt.to_svg(self.graph, path)
        else:
            qt.to_png(self.graph, path, prefs.get("pictures/dpi"),
                      clear=low.endswith(".png") and prefs.get("pictures/clear"))


class NativeGraphView(GraphView):
    """A graph made in Refract: built from its table's current data as the
    graph type chosen for it (Change Graph Type), with stars from the
    table's analysis. A new table's graph sheet waits for its type: the
    sheet offers the choice, and opens it the first time it is shown."""

    def __init__(self, doc, ng):
        self.ng = ng
        self._asked = False
        super().__init__(doc, -1)

    def _extra_controls(self, row) -> bool:
        from PySide6.QtWidgets import QPushButton

        self.kind_label = QLabel()
        self.change = QPushButton("Change Graph Type…")
        self.change.clicked.connect(self.choose_type)
        self.stars = QComboBox()
        for k, v in (("auto", "Significance stars"), ("ns", "Stars, and ns"), ("none", "No stars")):
            self.stars.addItem(v, k)
        self._sync()
        row.addSpacing(12)
        row.addWidget(self.kind_label)
        row.addWidget(self.change)
        row.addSpacing(12)
        row.addWidget(self.stars)
        self.stars.currentIndexChanged.connect(self._changed)
        self.note = QLabel("Made in Refract")
        self.note.setObjectName("muted")
        self.note.setToolTip("Saved with the project (x-refract/graphs.json), and written as a Prism graph on save")
        row.addSpacing(12)
        row.addWidget(self.note)
        return True

    def _sync(self) -> None:
        from ..render import graph_types as GT

        gt = GT.resolve(self.ng.table.kind, self.ng.style)
        self.kind_label.setText(gt.label if gt is not None else "No graph type chosen")
        self.stars.blockSignals(True)
        self.stars.setCurrentIndex(max(0, self.stars.findData(
            "none" if self.ng.stars == "none" else ("ns" if self.ng.show_ns else "auto"))))
        self.stars.blockSignals(False)

    def _changed(self, *_a) -> None:
        stars = self.stars.currentData()
        self.doc.set_native_options(self.ng, stars="none" if stars == "none" else "auto", show_ns=stars == "ns")

    def choose_type(self) -> bool:
        from .graph_wizard import run_wizard

        w = self.window()
        return run_wizard(w, self, first=not self.ng.style) if hasattr(w, "_exec") else False

    def build_graph(self):
        return self.doc.native_graph(self.ng)

    def current_format(self) -> dict:
        return self.ng.format

    def set_format(self, fmt: dict) -> bool:
        return self.doc.set_native_options(self.ng, format=fmt)

    def _activated(self, kind: str, index: int) -> None:
        w = self.window()
        if hasattr(w, "format_object"):
            w.format_object(kind, None if index < 0 else index)

    def refresh(self) -> None:
        if hasattr(self, "stars"):
            self._sync()
        if not self.ng.style:  # waiting for its type
            from PySide6.QtWidgets import QPushButton

            self.graph, self.canvas = None, None
            self.status = ""
            box = QWidget()
            v = QVBoxLayout(box)
            v.addStretch(1)
            msg = Message(f"Choose how to graph \u201c{self.ng.table.title}\u201d.")
            v.addWidget(msg, 0, Qt.AlignHCenter)
            b = QPushButton("Choose a Graph Type…")
            b.setObjectName("primary")
            b.clicked.connect(self.choose_type)
            v.addWidget(b, 0, Qt.AlignHCenter)
            v.addStretch(2)
            self._show(box)
            return
        super().refresh()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not self.ng.style and not self._asked:  # the first look at a new graph sheet asks for its type
            self._asked = True
            look.later(self, self.choose_type)


