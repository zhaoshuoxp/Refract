"""The toolbar under the menu bar (docs/ui-spec.md §1): commands in labelled
groups (File, Sheet, Undo, Clipboard, Analysis, Change, Arrange, Draw, Write,
Text, Export, Send, Help), each group two rows of icon buttons, as scientific graphing
programs lay out their toolbars. The buttons are the window's own QActions
(menus and toolbar share state); a few groups hold widgets (the Text
group's font controls)."""

from __future__ import annotations

from typing import NamedTuple

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLayout,
    QMenu,
    QSizePolicy,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import look

ICON = QSize(18, 18)  # two rows of buttons per group, the groups side by side
BIG = QSize(38, 38)


class Button(NamedTuple):
    """How a command shows in a group, beyond a plain icon."""

    action: QAction
    menu: QMenu | None = None  # further choices behind the arrow beside it
    text: str = ""  # written beside the icon
    big: bool = False  # as high as both rows


class Group(QWidget):
    """A labelled block of buttons: `rows` of QActions, Buttons or widgets."""

    def __init__(self, title: str, rows: list[list], parent=None):
        super().__init__(parent)
        self.setObjectName("ribbonGroup")
        v = QVBoxLayout(self)
        v.setContentsMargins(4, 2, 4, 2)
        v.setSpacing(2)
        label = QLabel(title)
        label.setObjectName("ribbonLabel")
        label.setAlignment(Qt.AlignHCenter)
        v.addWidget(label)
        self.buttons: dict[str, QToolButton] = {}
        body = QHBoxLayout()  # a command as high as both rows, then the two rows
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(1)
        lines = QVBoxLayout()
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(2)
        for row in rows:
            line = QHBoxLayout()
            line.setContentsMargins(0, 0, 0, 0)
            line.setSpacing(1)
            for item in row:
                if isinstance(item, QAction):
                    item = Button(item)
                w = self._button(item) if isinstance(item, Button) else item
                (body if isinstance(item, Button) and item.big else line).addWidget(w, 0, Qt.AlignVCenter)
            if line.count():
                line.addStretch(1)
                lines.addLayout(line, 1)
        if lines.count():
            body.addLayout(lines)
        body.setAlignment(Qt.AlignHCenter)
        v.addLayout(body, 1)

    def _button(self, item: Button) -> QToolButton:
        a = item.action
        b = QToolButton()
        b.setDefaultAction(a)
        b.setAutoRaise(True)
        b.setIconSize(BIG if item.big else ICON)
        b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon if item.text else Qt.ToolButtonIconOnly)
        if item.text:
            b.setText(item.text)
            a.changed.connect(lambda: b.setText(item.text))  # the action's own text is the menus'
        if look.submenu(a) is not None:
            b.setPopupMode(QToolButton.InstantPopup)
            b.setProperty("arrow", True)
        elif item.menu is not None:
            b.setMenu(item.menu)
            b.setPopupMode(QToolButton.MenuButtonPopup)
            b.setProperty("arrow", True)
        self.buttons[a.text()] = b
        return b


class _Flow(QLayout):
    """Groups left to right, wrapping onto further rows when the window is narrower than they are
    (nothing hidden behind an overflow button)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list = []
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:
        self.items.append(item)

    def count(self) -> int:
        return len(self.items)

    def itemAt(self, i):
        return self.items[i] if 0 <= i < len(self.items) else None

    def takeAt(self, i):
        return self.items.pop(i) if 0 <= i < len(self.items) else None

    def expandingDirections(self):
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        return self._place(QRect(0, 0, w, 0), move=False)

    def setGeometry(self, r) -> None:
        super().setGeometry(r)
        self._place(r, move=True)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        w = max((it.minimumSize().width() for it in self.items), default=0)
        h = max((it.sizeHint().height() for it in self.items), default=0)
        return QSize(w, h)

    def _place(self, r, move: bool) -> int:
        x, y, row_h = r.x(), r.y(), 0
        for it in self.items:
            hint = it.sizeHint()
            if x + hint.width() > r.right() + 1 and x > r.x():  # the next row
                x, y, row_h = r.x(), y + row_h + 2, 0
            if move:
                it.setGeometry(QRect(QPoint(x, y), hint))
            x += hint.width()
            row_h = max(row_h, hint.height())
        return y + row_h - r.y()


class _Host(QWidget):
    """The toolbar's one widget: every group, wrapped to the window's width."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.flow = _Flow(self)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

    def resizeEvent(self, e) -> None:
        h = self.flow.heightForWidth(self.width())
        if h != self.minimumHeight():
            self.setMinimumHeight(h)
        super().resizeEvent(e)

    def sizeHint(self) -> QSize:
        return QSize(200, self.flow.heightForWidth(max(self.width(), 200)))

    def minimumSizeHint(self) -> QSize:
        return QSize(100, self.flow.minimumSize().height())


class Ribbon(QToolBar):
    def __init__(self, parent=None):
        super().__init__("Toolbar", parent)
        self.setObjectName("ribbon")
        self.setMovable(False)
        self.setFloatable(False)
        self.groups: dict[str, Group] = {}
        self.host = _Host(self)
        self.addWidget(self.host)

    def add_group(self, title: str, rows: list[list]) -> Group:
        g = Group(title, rows, self.host)
        if self.groups:
            sep = QWidget(self.host)
            sep.setObjectName("ribbonSep")
            sep.setFixedWidth(1)
            sep.setMinimumHeight(40)
            self.host.flow.addWidget(sep)
        self.host.flow.addWidget(g)
        self.groups[title] = g
        return g
