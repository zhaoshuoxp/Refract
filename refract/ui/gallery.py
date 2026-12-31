"""Every sheet of a section side by side: graphs and layouts as small
pictures, the other sheets by icon. A click opens the sheet."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QListWidget, QListWidgetItem

from . import look

W, H = 190, 150  # px of a picture


class Gallery(QListWidget):
    sheetChosen = Signal(object)  # (kind, index)

    def __init__(self, doc, section: str, entries: list[tuple[str, int, str]]):
        super().__init__()
        self.setObjectName("gallery")
        self.doc, self.section, self.entries = doc, section, entries
        self.setViewMode(QListWidget.IconMode)
        self.setResizeMode(QListWidget.Adjust)
        self.setMovement(QListWidget.Static)
        self.setIconSize(QSize(W, H))
        self.setGridSize(QSize(W + 26, H + 40))
        self.setWordWrap(True)
        self.setSpacing(8)
        self.setViewportMargins(12, 12, 0, 0)
        self._todo = []
        for kind, i, title in entries:
            it = QListWidgetItem(self._card(look.icon(look.SHEET_ICONS[kind]).pixmap(48, 48)), title or "(untitled)")
            it.setData(Qt.UserRole, (kind, i))
            it.setToolTip(title or "")
            self.addItem(it)
            if kind in ("graphs", "ngraphs", "layouts", "nlayouts"):
                self._todo.append(it)
        self.itemClicked.connect(lambda it: self.sheetChosen.emit(it.data(Qt.UserRole)))
        self._timer = QTimer(self)  # one picture at a time: the window stays responsive
        self._timer.timeout.connect(self._next)
        if self._todo:
            self._timer.start(0)

    def _card(self, picture: QPixmap) -> QIcon:
        dpr = self.devicePixelRatioF()
        pm = QPixmap(int(W * dpr), int(H * dpr))
        pm.setDevicePixelRatio(dpr)
        pm.fill(QColor("white"))
        p = QPainter(pm)
        r = picture.deviceIndependentSize()
        p.drawPixmap(int((W - r.width()) / 2), int((H - r.height()) / 2), picture)
        p.end()
        return QIcon(pm)

    def _next(self) -> None:
        if not self._todo:
            self._timer.stop()
            return
        it = self._todo.pop(0)
        try:
            pm = self._picture(*it.data(Qt.UserRole))
        except Exception:  # noqa: BLE001 - a sheet that cannot be drawn keeps its icon
            return
        if pm is not None:
            it.setIcon(self._card(pm))

    def _picture(self, kind: str, i: int) -> QPixmap | None:
        from ..render import page as PG
        from ..render import prism_layout as PL
        from ..render import qt

        p, dpr = self.doc.project, self.devicePixelRatioF()

        def fit(w, h):
            return min((W - 12) / w, (H - 12) / h) * dpr

        if kind in ("graphs", "ngraphs"):
            g = self.doc.prism_graph(i) if kind == "graphs" else \
                self.doc.native_graph(p.native_graphs[i])
            lay = qt.layout(g)
            img = qt.to_image(g, fit(lay.width, lay.height), lay=lay)
        else:
            page = PL.page(p, i, self.doc.archive, True, self.doc.prism_graph) if kind == "layouts" else \
                PG.native_page(p.native_layouts[i], self.doc.graph_for)
            img = PG.to_image(page, fit(page.width, page.height))
        img.setDevicePixelRatio(dpr)
        return QPixmap.fromImage(img)
