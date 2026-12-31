"""The side bar (docs/ui-spec.md §1): a search box, the project's sheets in
sections, and below a splitter the family of the selected sheet - the data
tables behind it, their results, the graphs that plot them and the layouts
that show those graphs."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QPointF, QRect, QSize, Qt, Signal
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSplitter,
    QStyledItemDelegate,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import look

ROLE = Qt.UserRole  # a sheet's (kind, index)
SECTION = Qt.UserRole + 1  # a section heading's title
NEW = Qt.UserRole + 2  # a "New ..." entry's section
CHEVRON, MORE = 18, 24  # px: the heading's fold mark (left) and its menu mark (right)
MORE_MARK = "\u00bb"


class _Rows(QStyledItemDelegate):
    """Section headings across the whole width: a fold mark, the title, the menu mark."""

    def paint(self, p: QPainter, option, index) -> None:
        title = index.data(SECTION)
        if title is None:
            super().paint(p, option, index)
            return
        tree = self.parent()
        r = QRect(0, option.rect.y(), tree.viewport().width(), option.rect.height())
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        pen = QPen(look.color("muted"), 1.3)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        x, y = 11.0, r.center().y() + 0.5
        pts = ((-3.5, -1.8), (0, 1.8), (3.5, -1.8)) if tree.isExpanded(index) else ((-1.8, -3.5), (1.8, 0), (-1.8, 3.5))
        p.drawPolyline([QPointF(x + a, y + b) for a, b in pts])
        p.setPen(look.color("text"))
        p.setFont(option.font)
        p.drawText(r.adjusted(CHEVRON + 2, 0, -MORE, 0), Qt.AlignVCenter | Qt.AlignLeft, title)
        p.setPen(look.color("muted"))
        p.drawText(r.adjusted(0, 0, -8, 0), Qt.AlignVCenter | Qt.AlignRight, MORE_MARK)
        p.restore()

    def sizeHint(self, option, index) -> QSize:
        return QSize(super().sizeHint(option, index).width(), 20)


class SheetTree(QTreeWidget):
    """The list of sheets. A press on a heading's fold mark folds the section,
    one on its menu mark asks for the section's menu; elsewhere it is a click."""

    menuRequested = Signal(str, QPoint)  # section title, global point

    def __init__(self, name: str):
        super().__init__()
        self.setObjectName(name)
        self.setHeaderHidden(True)
        self.setRootIsDecorated(False)
        self.setIndentation(16)
        self.setIconSize(QSize(15, 15))
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.ElideRight)
        self.setExpandsOnDoubleClick(False)
        self.setItemDelegate(_Rows(self))

    def mousePressEvent(self, e) -> None:
        item = self.itemAt(e.position().toPoint())
        title = item.data(0, SECTION) if item is not None else None
        if title is not None and e.button() == Qt.LeftButton:
            x = e.position().x()
            if x < CHEVRON:
                item.setExpanded(not item.isExpanded())
                return
            if x > self.viewport().width() - MORE:
                self.menuRequested.emit(title, e.globalPosition().toPoint())
                return
        super().mousePressEvent(e)

    def bold(self, refs: set) -> None:
        """The sheets of the selected sheet's family in bold."""
        for i in range(self.topLevelItemCount()):
            sec = self.topLevelItem(i)
            for k in range(sec.childCount()):
                it = sec.child(k)
                f = it.font(0)
                want = it.data(0, ROLE) in refs
                if it.data(0, ROLE) and f.bold() != want:
                    f.setBold(want)
                    it.setFont(0, f)

    def filter(self, text: str) -> None:
        """Show the sheets whose title holds every word of `text` (all of them when it is empty)."""
        words = text.casefold().split()
        for i in range(self.topLevelItemCount()):
            sec = self.topLevelItem(i)
            for k in range(sec.childCount()):
                it = sec.child(k)
                title = it.text(0).casefold()
                it.setHidden(bool(words) and (not it.data(0, ROLE) or not all(w in title for w in words)))
            if words:
                sec.setExpanded(True)


class SideBar(QWidget):
    familyClosed = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("sideBar")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setMinimumWidth(190)
        self.search = QLineEdit()
        self.search.setObjectName("search")
        self.search.setPlaceholderText("Search")
        self.search.setClearButtonEnabled(True)
        self.search_icon = self.search.addAction(look.icon("search"), QLineEdit.LeadingPosition)
        self.sheets = SheetTree("navigator")
        self.search.textChanged.connect(self.sheets.filter)

        self.family_box = QWidget()
        head = QWidget()
        head.setObjectName("familyHead")
        head.setAttribute(Qt.WA_StyledBackground)
        row = QHBoxLayout(head)
        row.setContentsMargins(6, 0, 2, 0)
        row.addWidget(QLabel("Family"))
        row.addStretch(1)
        self.close_family = QToolButton()
        self.close_family.setText(MORE_MARK)
        self.close_family.setAutoRaise(True)
        self.close_family.setToolTip("Hide the family (View \u25b8 Family of the Selected Sheet shows it again)")
        self.close_family.clicked.connect(self.familyClosed)
        row.addWidget(self.close_family)
        self.family = SheetTree("family")
        self.family.setRootIsDecorated(True)  # its first rows set in, as the sheets above are
        v = QVBoxLayout(self.family_box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(head)
        v.addWidget(self.family, 1)

        self.split = QSplitter(Qt.Vertical)
        self.split.setObjectName("sideSplit")
        self.split.addWidget(self.sheets)
        self.split.addWidget(self.family_box)
        self.split.setChildrenCollapsible(False)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 1)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        host = QWidget()
        h = QHBoxLayout(host)
        h.setContentsMargins(4, 4, 4, 4)
        h.addWidget(self.search)
        outer.addWidget(host)
        outer.addWidget(self.split, 1)

    def refresh_theme(self) -> None:
        self.search_icon.setIcon(look.icon("search"))
        self.sheets.viewport().update()
        self.family.viewport().update()

    def show_family(self, rows: list[tuple[str, int, str, int]], current) -> None:
        """rows: kind, index, title, depth (1: under the table before it)."""
        tree = self.family
        tree.blockSignals(True)
        tree.clear()
        top = None
        for kind, i, title, depth in rows:
            it = QTreeWidgetItem(top if depth and top is not None else tree, [title or "(untitled)"])
            if not depth:
                top = it
                it.setExpanded(True)
            it.setIcon(0, look.icon(look.SHEET_ICONS[kind]))
            it.setToolTip(0, title or "")
            it.setData(0, ROLE, (kind, i))
            f = it.font(0)
            f.setBold(True)
            it.setFont(0, f)
            if (kind, i) == current:
                tree.setCurrentItem(it)
        tree.blockSignals(False)


# ---------------------------------------------------------------- families
class Families:
    """Which sheets belong together. Built when first asked for after the sheets changed: which tables a
    Prism graph plots takes reading the graph."""

    def __init__(self, doc, entries: dict[str, list[tuple[str, int, str]]]):
        self.doc, self.entries = doc, entries
        self._tables: dict[tuple[str, int], list[int]] = {}  # a sheet -> the tables behind it

    def tables_of(self, ref: tuple[str, int]) -> list[int]:
        if ref not in self._tables:
            self._tables[ref] = self._find(ref)
        return self._tables[ref]

    def _find(self, ref) -> list[int]:
        from ..render import from_prism, result_tables

        kind, i = ref
        p = self.doc.project
        if kind == "tables":
            return [i]
        if kind == "results":
            a = p.analyses[i]
            src = self.doc.source_of(a)
            t = src[0] if src is not None else None
            if t is None and a.input_sheets and self.doc.archive is not None:  # it reads another analysis's results
                t = result_tables.input_table(p, self.doc.archive, a.input_sheets[0])
            tables = [t] if t is not None else []
        elif kind == "ngraphs":
            tables = [p.native_graphs[i].table]
        elif kind == "graphs":
            try:
                tables = from_prism.source_tables(p, i, self.doc.archive)
            except Exception:  # noqa: BLE001 - a graph Refract cannot read belongs to no family
                tables = []
        elif kind in ("layouts", "nlayouts"):
            return list(dict.fromkeys(t for g in self.graphs_on(ref) for t in self.tables_of(g)))
        else:
            return []
        return [k for k, t in enumerate(p.tables) if any(t is x for x in tables)]

    def graphs_on(self, ref) -> list[tuple[str, int]]:
        """The graphs a layout shows."""
        from ..render import prism_layout as PL

        kind, i = ref
        p = self.doc.project
        if kind == "layouts":
            try:
                fens = {o.fen for o in PL.placed(p.layouts[i].blob or b"")}
            except Exception:  # noqa: BLE001 - a layout Refract cannot read shows no family
                return []
            return [("graphs", k) for k, g in enumerate(p.graphs) if g.fen is not None and g.fen in fens]
        named = {it.graph for it in p.native_layouts[i].items}
        return [("graphs", k) for k, g in enumerate(p.graphs) if f"prism:{g.uid}" in named] \
            + [("ngraphs", k) for k, g in enumerate(p.native_graphs) if f"refract:{g.uid}" in named]

    def of(self, ref: tuple[str, int]) -> list[tuple[str, int, str, int]]:
        """The family of a sheet, as Prism lists it: each table with its results
        under it, then the graphs, then the layouts. A layout's family is
        what it shows; an info sheet stands alone."""
        kind = ref[0]
        layout = kind in ("layouts", "nlayouts")
        tables = set(self.tables_of(ref))
        graphs = set(self.graphs_on(ref)) if layout else \
            {(k, i) for k, i, _t in self.entries["graphs"] if tables & set(self.tables_of((k, i)))}
        if kind in ("graphs", "ngraphs"):
            graphs.add(ref)
        out = []
        shown = set()
        for k, i, title in self.entries["tables"]:
            if i in tables:
                out.append((k, i, title, 0))
                for k2, a, at in self.entries["results"]:
                    if self.tables_of((k2, a)) == [i]:
                        out.append((k2, a, at, 1))
                        shown.add((k2, a))
        if kind == "results" and ref not in shown:  # its table is not in the file
            out += [(*e, 0) for e in self.entries["results"] if e[:2] == ref]
        out += [(*e, 0) for e in self.entries["graphs"] if e[:2] in graphs]
        out += [(*e, 0) for e in self.entries["layouts"]
                if e[:2] == ref or (not layout and graphs & set(self.graphs_on(e[:2])))]
        out += [(*e, 0) for e in self.entries["infos"] if e[:2] == ref]
        return out
