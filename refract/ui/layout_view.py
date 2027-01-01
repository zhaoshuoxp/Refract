"""Layout sheets (docs/ui-spec.md §3.5): Refract's layouts, where graphs are
placed, moved, resized and arranged on a page, and Prism's layouts shown as
a preview (refract.render.prism_layout) that can be copied into an editable
Refract layout."""

from __future__ import annotations

import copy
from dataclasses import replace

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..model.document import LayoutItem
from ..render import page as PG
from ..render import prism_layout as PL
from ..render.formatting import moved_to
from . import look, prefs

PAGES = {"Letter, portrait": (612.0, 792.0), "Letter, landscape": (792.0, 612.0),
         "A4, portrait": (595.28, 841.89), "A4, landscape": (841.89, 595.28)}
HANDLE = 9.0  # px: the resize handle at a selected item's bottom-right corner
PAD = 24.0  # px around the page


def export_page(page: PG.Page, path: str) -> None:
    """The page as a file, pictures as Settings say."""
    PG.export(page, path, prefs.get("pictures/dpi"), prefs.get("pictures/clear"))


class PageCanvas(QWidget):
    """A page drawn on grey with a shadow, in the middle of the view: fitted to it, or at `zoom`.
    In editing mode an item can be selected, dragged and resized; the
    change is reported on release (boxChanged) and Delete removes it."""

    boxChanged = Signal(int, float, float, float, float)  # item, x, y, w, h (page points)
    removeRequested = Signal(int)
    boxesChanged = Signal(object)  # several items moved together: {item: (x, y, w, h)}
    selectionChanged = Signal(int)

    def __init__(self, editable: bool):
        super().__init__()
        self.editable = editable
        self.page: PG.Page | None = None
        self.boxes: list[tuple[float, float, float, float]] = []  # the layout items' boxes (editing)
        self.selected = -1
        self.chosen: list[int] = []  # the selected items (`selected` first or among them)
        self.locked: list[bool] = []
        self.groups: list[int] = []
        self._band = None  # rubber band: start, current (widget points)
        self._image, self._image_key = None, None
        self._drag = None  # (mode, index, press point, box at press)
        self._live: dict[int, tuple[float, float, float, float]] = {}
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(300, 300)
        self.zoom: float | None = None

    def set_zoom(self, k: float | None) -> None:
        self.zoom = k
        if k is None or self.page is None:
            self.setMinimumSize(300, 300)
        else:
            self.setMinimumSize(int(self.page.width * k + 2 * PAD), int(self.page.height * k + 2 * PAD))
        self.update()

    def set_page(self, page: PG.Page, boxes: list | None = None, locked: list | None = None,
                 groups: list | None = None) -> None:
        self.page, self.boxes = page, list(boxes or [])
        self.locked = list(locked or [False] * len(self.boxes))
        self.groups = list(groups or [0] * len(self.boxes))
        self._image = None
        if self.selected >= len(self.boxes):
            self.selected = -1
        self.chosen = [i for i in self.chosen if i < len(self.boxes)]
        if self.selected not in self.chosen:
            self.chosen = self._mates(self.selected)
        self.updateGeometry()
        self.update()

    def _mates(self, i: int) -> list[int]:
        """An item and those grouped with it."""
        if not 0 <= i < len(self.boxes):
            return []
        g = self.groups[i]
        return [i, *(k for k in range(len(self.boxes)) if g and k != i and self.groups[k] == g)]

    def choose(self, items: list[int]) -> None:
        """Select these items (with those grouped with them), the first one in front."""
        out: list[int] = []
        for i in items:
            out += [k for k in self._mates(i) if k not in out]
        self.chosen, self.selected = out, out[0] if out else -1
        self.selectionChanged.emit(self.selected)
        self.update()

    # ---------------------------------------------------------- geometry
    def scale(self) -> float:
        """The zoom; else the whole page fitted into the visible area (at most 1.5x)."""
        if self.page is None:
            return 1.0
        if self.zoom is not None:
            return self.zoom
        vp = self.parentWidget()
        w, h = (vp.width(), vp.height()) if vp is not None else (self.width(), self.height())
        return max(0.2, min((w - 2 * PAD) / self.page.width, (h - 2 * PAD) / self.page.height, 1.5))

    def origin(self) -> tuple[float, float]:
        """Where the page's top-left corner is drawn."""
        if self.page is None:
            return PAD, PAD
        k = self.scale()
        return max(PAD, (self.width() - self.page.width * k) / 2), max(PAD, (self.height() - self.page.height * k) / 2)

    def to_page(self, wx: float, wy: float) -> tuple[float, float]:
        k, (x0, y0) = self.scale(), self.origin()
        return (wx - x0) / k, (wy - y0) / k

    def to_widget(self, x: float, y: float) -> tuple[float, float]:
        k, (x0, y0) = self.scale(), self.origin()
        return x0 + x * k, y0 + y * k

    def _box(self, i: int):
        return self._live.get(i, self.boxes[i])

    def item_at(self, wx: float, wy: float) -> tuple[str, int]:
        """("handle" | "item" | "", index) under a widget point."""
        x, y = self.to_page(wx, wy)
        if 0 <= self.selected < len(self.boxes) and len(self.chosen) < 2 and not self.locked[self.selected]:
            bx, by, bw, bh = self.boxes[self.selected]
            hx, hy = self.to_widget(bx + bw, by + bh)
            if abs(wx - hx) <= HANDLE and abs(wy - hy) <= HANDLE:
                return "handle", self.selected
        for i in range(len(self.boxes) - 1, -1, -1):
            bx, by, bw, bh = self.boxes[i]
            if bx <= x <= bx + bw and by <= y <= by + bh:
                return "item", i
        return "", -1

    # ------------------------------------------------------------- paint
    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), look.color("canvas"))
        if self.page is None:
            return
        k = self.scale()
        w, h = self.page.width * k, self.page.height * k
        x0, y0 = self.origin()
        for d, alpha in ((4, 25), (2, 45)):
            p.fillRect(QRectF(x0 + d, y0 + d, w, h), QColor(0, 0, 0, alpha))
        dpr = self.devicePixelRatioF()
        key = (k * dpr, id(self.page))
        if self._image is None or self._image_key != key:
            self._image, self._image_key = PG.to_image(self.page, k * dpr), key
            self._image.setDevicePixelRatio(dpr)
        p.drawImage(QPointF(x0, y0), self._image)
        if not self.editable:
            return
        p.setRenderHint(QPainter.Antialiasing)
        for i in range(len(self.boxes)):
            bx, by, bw, bh = self._box(i)
            x, y = self.to_widget(bx, by)
            r = QRectF(x, y, bw * k, bh * k)
            if i in self.chosen or i == self.selected:
                p.setPen(QPen(look.color("accent"), 1.5))
                p.setBrush(Qt.NoBrush)
                p.drawRect(r)
                if len(self.chosen) > 1:
                    continue
                p.setBrush(look.color("faint" if self.locked[i] else "accent"))  # gray: locked
                p.drawRect(QRectF(r.right() - HANDLE / 2, r.bottom() - HANDLE / 2, HANDLE, HANDLE))
            else:
                pen = QPen(QColor(160, 165, 172), 0.8, Qt.DashLine)
                p.setPen(pen)
                p.setBrush(Qt.NoBrush)
                p.drawRect(r)
        if self._band is not None:
            p.setPen(QPen(look.color("accent"), 1.0, Qt.DashLine))
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(*self._band).normalized())
        p.end()

    # ------------------------------------------------------------- mouse
    def mousePressEvent(self, e) -> None:
        if not self.editable or e.button() != Qt.LeftButton:
            return
        pos = e.position()
        mode, i = self.item_at(pos.x(), pos.y())
        if i < 0:
            self.choose([])
            self._band = (pos, pos)
            return
        if e.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier | Qt.MetaModifier):  # add it, or take it out
            mates = self._mates(i)
            self.choose([k for k in self.chosen if k not in mates] if i in self.chosen else [*self.chosen, i])
            return
        if i not in self.chosen:
            self.choose([i])
        else:  # one of several: they stay chosen
            self.selected = i
            self.selectionChanged.emit(i)
        self._drag = (mode, i, self.to_page(pos.x(), pos.y()), self.boxes[i])
        self.update()

    def mouseMoveEvent(self, e) -> None:
        pos = e.position()
        if self._band is not None:
            self._band = (self._band[0], pos)
            self.update()
            return
        if self._drag is None:
            mode, _i = self.item_at(pos.x(), pos.y()) if self.editable else ("", -1)
            self.setCursor(Qt.SizeFDiagCursor if mode == "handle" else Qt.ArrowCursor)
            return
        mode, i, (px, py), (bx, by, bw, bh) = self._drag
        x, y = self.to_page(pos.x(), pos.y())
        dx, dy = x - px, y - py
        if mode == "handle":
            self._live = {i: (bx, by, max(36.0, bw + dx), max(36.0, bh + dy))}
        else:
            self._live = self._shifted(dx, dy)
        self.update()

    def _shifted(self, dx: float, dy: float) -> dict[int, tuple[float, float, float, float]]:
        """The chosen items moved (locked ones stay): at least 36 pt of each stays on the page, where it can be
        clicked again."""
        pw, ph = (self.page.width, self.page.height) if self.page is not None else (1e9, 1e9)
        out = {}
        for i in self.chosen:
            if not self.locked[i]:
                bx, by, bw, bh = self.boxes[i]
                out[i] = (min(max(bx + dx, 36.0 - bw), pw - 36.0), min(max(by + dy, 36.0 - bh), ph - 36.0), bw, bh)
        return out

    def mouseReleaseEvent(self, e) -> None:
        if self._band is not None:
            band, self._band = QRectF(*self._band).normalized(), None
            k = self.scale()
            self.choose([i for i, (x, y, w, h) in enumerate(self.boxes)
                         if band.contains(QRectF(*self.to_widget(x, y), w * k, h * k))])
            return
        if self._drag is None:
            return
        self._drag, live, self._live = None, self._live, {}
        self._report(live)
        self.update()

    def _report(self, live: dict) -> None:
        moved = {i: b for i, b in live.items()
                 if any(abs(a - c) > 0.5 for a, c in zip(b, self.boxes[i], strict=True))}
        if len(live) == 1 and moved:
            (i, box), = moved.items()
            self.boxChanged.emit(i, *box)
        elif moved:
            self.boxesChanged.emit(moved)

    def keyPressEvent(self, e) -> None:
        from .views import clipboard_key

        if clipboard_key(self, e):
            return
        if self.editable and e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.selected >= 0:
            self.removeRequested.emit(self.selected)
            return
        arrows = {Qt.Key_Left: (-1, 0), Qt.Key_Right: (1, 0), Qt.Key_Up: (0, -1), Qt.Key_Down: (0, 1)}
        if self.editable and self.chosen and e.key() in arrows:  # nudge: 1 pt, 10 with Shift
            step = 10.0 if e.modifiers() & Qt.ShiftModifier else 1.0
            self._report(self._shifted(arrows[e.key()][0] * step, arrows[e.key()][1] * step))
            return
        super().keyPressEvent(e)


class _Base(QWidget):
    zoomChanged = Signal()

    def __init__(self, doc):
        super().__init__()
        self.doc = doc
        self.page: PG.Page | None = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        bar = self.bar = QWidget()
        bar.setObjectName("zoombar")
        bar.setAttribute(Qt.WA_StyledBackground)
        self.row = QHBoxLayout(bar)
        self.row.setContentsMargins(10, 3, 10, 3)
        outer.addWidget(bar)
        self.notes = QLabel()
        self.notes.setObjectName("muted")
        self.notes.setWordWrap(True)
        self.notes.setContentsMargins(10, 2, 10, 2)
        outer.addWidget(self.notes)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QScrollArea.NoFrame)
        outer.addWidget(self.scroll, 1)

    @property
    def graph(self):  # the window enables Export for views with something to export
        return self.page if self.page is not None and self.page.items else None

    def export(self, path: str) -> None:
        if self.page is None:
            raise ValueError("nothing to export")
        export_page(self.page, path)

    @property
    def status(self) -> str:
        if self.page is None:
            return ""
        w, h = (prefs.length(x, ".3g") for x in (self.page.width, self.page.height))
        return f"Page {w} × {h} {prefs.get('view/units')}"

    def zoom_scale(self) -> float | None:
        return self.canvas.scale() if self.page is not None else None

    def set_zoom(self, k: float | None) -> None:
        self.canvas.set_zoom(k)
        self.zoomChanged.emit()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        look.later(self, self.zoomChanged)

    def _show_notes(self) -> None:
        notes = self.page.notes if self.page else []
        self.notes.setText(("Not drawn: " + "; ".join(notes)) if notes else "")
        self.notes.setVisible(bool(notes))


class PrismLayoutView(_Base):
    """A Prism layout: its graphs drawn by Refract where Prism places them."""

    def __init__(self, doc, index: int):
        super().__init__(doc)
        self.index = index
        self.bar.hide()
        self.canvas = PageCanvas(editable=False)
        self.scroll.setWidget(self.canvas)
        self.refresh()

    def refresh(self, *_a) -> None:
        try:
            self.page = self._page(paper=True)
        except NotImplementedError as e:
            self.page = PG.Page(200, 100, [], [str(e)])
        self.canvas.set_page(self.page)
        self._show_notes()

    def _page(self, paper: bool = False) -> PG.Page:
        return PL.page(self.doc.project, self.index, self.doc.archive, paper, draw=self.doc.prism_graph)

    def export(self, path: str) -> None:  # as Prism exports a layout: the graphs without the paper around them
        if self.graph is None:
            raise ValueError("nothing to export")
        export_page(self._page(), path)


class NativeLayoutView(_Base):
    """A Refract layout: add, move, resize, arrange and remove graphs."""

    def __init__(self, doc, nl):
        super().__init__(doc)
        self.nl = nl
        self.page_size = QComboBox()
        for name, size in PAGES.items():
            self.page_size.addItem(name, size)
        self.graphs = QComboBox()
        self.add_button = QPushButton("Add Graph")
        self.cols = look.spin_box(QSpinBox())
        self.cols.setRange(1, 6)
        self.cols.setValue(2)
        self.cols.setPrefix("columns: ")
        self.arrange_button = QPushButton("Arrange")
        self.remove_button = QPushButton("Remove")
        for w in (QLabel("Page"), self.page_size, QLabel("  Graph"), self.graphs, self.add_button,
                  QLabel("  "), self.cols, self.arrange_button, self.remove_button):
            self.row.addWidget(w)
        self.row.addStretch(1)
        self.page_size.currentIndexChanged.connect(self._page_size_changed)
        self.add_button.clicked.connect(self.add_selected_graph)
        self.arrange_button.clicked.connect(self.arrange)
        self.remove_button.clicked.connect(self.remove_selected)
        self.canvas = PageCanvas(editable=True)
        self.canvas.boxChanged.connect(self._box_changed)
        self.canvas.boxesChanged.connect(self._boxes_changed)
        self.canvas.removeRequested.connect(self.remove_item)
        self.canvas.selectionChanged.connect(self._selection_changed)
        self.scroll.setWidget(self.canvas)
        self._graphs = {}
        doc.layoutChanged.connect(self._changed)
        self.refresh()

    def _changed(self, nl) -> None:
        if nl is self.nl:
            self._arrange()

    def refresh(self, *_a) -> None:
        self._graphs.clear()
        self._arrange()

    def _arrange(self):
        # Moving/resizing a panel does not invalidate its data or styling.
        nl = self.nl
        live = {it.graph for it in nl.items}
        self._graphs = {k: v for k, v in self._graphs.items() if k in live}

        def graph(ref):
            if ref not in self._graphs:
                self._graphs[ref] = self.doc.graph_for(ref)
            return self._graphs[ref]

        was, self._items = getattr(self, "_items", []), copy.deepcopy(nl.items)
        if self.canvas.chosen and was != self._items:  # the same graphs stay chosen (they count back to front)
            chosen = [moved_to(was, self._items, i) for i in self.canvas.chosen]
            self.canvas.chosen = [i for i in chosen if i is not None]
            self.canvas.selected = self.canvas.chosen[0] if self.canvas.chosen else -1
        self.page = PG.native_page(nl, graph)
        self.canvas.set_page(self.page, [(it.x, it.y, it.w, it.h) for it in nl.items], [it.locked for it in nl.items],
                             [it.group for it in nl.items])
        self.page_size.blockSignals(True)
        k = next((i for i, (_n, s) in enumerate(PAGES.items()) if abs(s[0] - nl.width) < 1 and abs(s[1] - nl.height) < 1),
                 -1)
        while self.page_size.count() > len(PAGES):  # the previous custom size, if any
            self.page_size.removeItem(self.page_size.count() - 1)
        if k < 0:
            self.page_size.addItem(f"Custom, {prefs.length(nl.width, '.1f')} × {prefs.length(nl.height, '.1f')} "
                                   f"{prefs.get('view/units')}", (nl.width, nl.height))
            k = self.page_size.count() - 1
        self.page_size.setCurrentIndex(k)
        self.page_size.blockSignals(False)
        cur = self.graphs.currentData()
        self.graphs.clear()
        for ref, title in self.doc.graph_refs():
            self.graphs.addItem(title or "(untitled)", ref)
        self.graphs.setCurrentIndex(max(0, self.graphs.findData(cur)))
        self.add_button.setEnabled(self.graphs.count() > 0)
        self.arrange_button.setEnabled(bool(nl.items))
        self.remove_button.setEnabled(0 <= self.canvas.selected < len(nl.items))
        self._show_notes()
        self._tell_window()

    def _tell_window(self) -> None:
        """The toolbar follows the page: Export with something on it, Arrange with something chosen."""
        w = self.window()
        if hasattr(w, "_update_actions"):
            w._update_actions(self)

    def _selection_changed(self, i: int) -> None:
        self.remove_button.setEnabled(0 <= i < len(self.nl.items))
        self._tell_window()

    def _page_size_changed(self, _i: int) -> None:
        w, h = self.page_size.currentData()
        self.doc.set_layout(self.nl, "Page size", width=w, height=h)

    def _box_changed(self, i: int, x: float, y: float, w: float, h: float) -> None:
        items = copy.deepcopy(self.nl.items)
        items[i] = replace(items[i], x=x, y=y, w=w, h=h)
        self.doc.set_layout(self.nl, "Move graph", items=items)

    def _boxes_changed(self, boxes: dict) -> None:
        items = [replace(it, **dict(zip("xywh", boxes[i], strict=True))) if i in boxes else copy.copy(it)
                 for i, it in enumerate(self.nl.items)]
        self.doc.set_layout(self.nl, "Move graphs", items=items)

    def add_graph(self, ref: str) -> None:
        """Add a graph in the first free grid place (the page re-arranged if full)."""
        items = copy.deepcopy(self.nl.items)
        boxes = PG.grid(len(items) + 1, self.nl.width, self.nl.height, self.cols.value() if items else None)
        items.append(LayoutItem(ref, *boxes[-1]))
        self.doc.set_layout(self.nl, "Add graph", items=items)

    def add_selected_graph(self) -> None:
        if self.graphs.currentData():
            self.add_graph(self.graphs.currentData())

    def arrange(self) -> None:
        self.doc.arrange_layout(self.nl, self.cols.value())

    def remove_item(self, i: int) -> None:
        """Take an item off the page; with several chosen, all of them."""
        if 0 <= i < len(self.nl.items):
            gone = self.canvas.chosen if i in self.canvas.chosen else [i]
            items = [copy.copy(it) for k, it in enumerate(self.nl.items) if k not in gone]
            self.canvas.selected, self.canvas.chosen = -1, []
            self.doc.set_layout(self.nl, "Remove graph" if len(gone) == 1 else "Remove graphs", items=items)

    def remove_selected(self) -> None:
        self.remove_item(self.canvas.selected)
