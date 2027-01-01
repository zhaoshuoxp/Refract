"""The bar under the window (docs/ui-spec.md §1): fold the side bar, step
through the sheets, one sheet or the gallery of its section, the sheet kinds,
the sheets of the shown section, messages, and the zoom."""

from __future__ import annotations

import math

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSlider,
    QStatusBar,
    QToolButton,
    QWidget,
)

from . import look

KINDS = [("tables", "Data Tables"), ("infos", "Info"), ("results", "Results"), ("graphs", "Graphs"),
         ("layouts", "Layouts")]
ZOOM_MIN, ZOOM_MAX = 0.1, 8.0
STEPS = 200  # of the slider, on a log scale


def _slider(k: float) -> int:
    return round(STEPS * math.log(k / ZOOM_MIN) / math.log(ZOOM_MAX / ZOOM_MIN))


def _scale(v: int) -> float:
    return ZOOM_MIN * (ZOOM_MAX / ZOOM_MIN) ** (v / STEPS)


class BottomBar(QStatusBar):
    sectionChosen = Signal(str)  # a sheet kind's button
    sheetChosen = Signal(object)  # (kind, index) from the list of sheets
    galleryChosen = Signal(bool)
    zoomChosen = Signal(float)

    def __init__(self, side, prev, nxt, right=(), parent=None):
        """side, prev, nxt: the window's actions on the left; right: those at the right end."""
        super().__init__(parent)
        self.setObjectName("bottomBar")
        self.setSizeGripEnabled(False)
        self.box = QWidget()
        self.box.setObjectName("bottomBox")
        self.box.setAttribute(Qt.WA_StyledBackground)  # over Qt's own message text: shown in `info`
        row = QHBoxLayout(self.box)
        row.setContentsMargins(6, 0, 8, 0)
        row.setSpacing(2)
        self.icons: list[tuple[QToolButton, str]] = []
        for a in (side, prev, nxt):
            b = QToolButton()
            b.setDefaultAction(a)
            b.setAutoRaise(True)
            b.setIconSize(QSize(18, 18))
            row.addWidget(b)
            if a is side:
                row.addSpacing(14)
        row.addSpacing(16)
        self.pages = QButtonGroup(self)
        self.one = self._button("one_sheet", "Show one sheet")
        self.all = self._button("gallery", "Show all sheets of this section")
        for b in (self.one, self.all):
            self.pages.addButton(b)
            row.addWidget(b)
        self.one.setChecked(True)
        self.all.clicked.connect(lambda: self.galleryChosen.emit(True))
        self.one.clicked.connect(lambda: self.galleryChosen.emit(False))
        row.addSpacing(14)
        self.kinds = QButtonGroup(self)
        self.kind_buttons = {}
        for key, label in KINDS:
            b = self._button(key, label)
            b.clicked.connect(lambda _c=False, t=label: self.sectionChosen.emit(t))
            self.kinds.addButton(b)
            self.kind_buttons[key] = b
            row.addWidget(b)
        row.addSpacing(14)
        self.kinds_enabled(False)
        self.sheets = QComboBox()
        self.sheets.setObjectName("sheetBox")
        self.sheets.setToolTip("The sheets of this section")
        self.sheets.setMinimumWidth(90)
        self.sheets.setMaximumWidth(330)
        self.sheets.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.sheets.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.sheets.activated.connect(lambda i: self.sheetChosen.emit(self.sheets.itemData(i)))
        row.addWidget(self.sheets, 3)
        row.addSpacing(14)
        self.info = QLabel()
        self.info.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.info.setMinimumWidth(40)
        row.addWidget(self.info, 5)
        self.out = self._button("zoom_out", "Zoom out", checkable=False)
        self.zoom = QSlider(Qt.Horizontal)
        self.zoom.setRange(0, STEPS)
        self.zoom.setFixedWidth(110)
        self.zoom.setToolTip("Zoom")
        self.into = self._button("zoom_in", "Zoom in", checkable=False)
        self.fit = QToolButton()
        self.fit.setAutoRaise(True)
        self.fit.setText("Fit")
        self.fit.setToolTip("Fit the page to the window")
        self.fit.clicked.connect(lambda: self.zoomChosen.emit(0.0))
        self.zoom.valueChanged.connect(lambda v: self.zoomChosen.emit(_scale(v)))
        self.out.clicked.connect(lambda: self.zoom.setValue(self.zoom.value() - STEPS // 20))
        self.into.clicked.connect(lambda: self.zoom.setValue(self.zoom.value() + STEPS // 20))
        for w in (self.out, self.zoom, self.into, self.fit):
            row.addWidget(w)
        row.addSpacing(12)
        for a in right:
            b = QToolButton()
            b.setDefaultAction(a)
            b.setAutoRaise(True)
            b.setIconSize(QSize(18, 18))
            row.addWidget(b)
        self.addPermanentWidget(self.box, 1)
        self.standing = ""
        self.messageChanged.connect(self._message)

    def kinds_enabled(self, on: bool) -> None:
        """The buttons of the sections, and one sheet or all: with a project only."""
        for b in (self.one, self.all, *self.kind_buttons.values()):
            b.setEnabled(on)

    def _button(self, icon: str, tip: str, checkable: bool = True) -> QToolButton:
        b = QToolButton()
        b.setAutoRaise(True)
        b.setIconSize(QSize(18, 18))
        b.setIcon(look.icon(icon))
        b.setToolTip(tip)
        b.setCheckable(checkable)
        self.icons.append((b, icon))
        return b

    def refresh_theme(self) -> None:
        for b, kind in self.icons:
            b.setIcon(look.icon(kind))

    def _message(self, text: str) -> None:
        """A message replaces the standing text while it lasts."""
        self.info.setText(text or self.standing)
        self.info.setToolTip(text or self.standing)

    def stand(self, text: str) -> None:
        """What the bar says when there is no message: the size of the shown graph..."""
        self.standing = text
        if not self.currentMessage():
            self._message("")

    def show_sheet(self, kind: str, sheets: list[tuple[str, int, str]], ref, gallery: bool = False) -> None:
        b = self.kind_buttons.get(kind)
        if b is not None:
            b.setChecked(True)
        (self.all if gallery else self.one).setChecked(True)
        self.sheets.blockSignals(True)
        self.sheets.clear()
        for k, i, title in sheets:
            self.sheets.addItem(title or "(untitled)", (k, i))
        self.sheets.setCurrentIndex(next((n for n, s in enumerate(sheets) if s[:2] == ref), -1))
        self.sheets.blockSignals(False)

    def show_zoom(self, k: float | None) -> None:
        """The shown sheet's scale; None: it has none."""
        for w in (self.out, self.zoom, self.into, self.fit):
            w.setEnabled(k is not None)
        self.zoom.blockSignals(True)
        self.zoom.setValue(_slider(min(max(k, ZOOM_MIN), ZOOM_MAX)) if k else 0)
        self.zoom.blockSignals(False)
