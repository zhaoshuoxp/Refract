"""The toolbar under the menu bar (docs/ui-spec.md §1): commands in labelled
groups (File, Sheet, Undo, Clipboard, Analysis, Change, Arrange, Draw, Write,
Text, Export, Send, Help), each group two rows of icon buttons, as scientific graphing
programs lay out their toolbars. The buttons are the window's own QActions
(menus and toolbar share state); a few groups hold widgets (the Text
group's font controls). Which groups and commands are shown, and the order of
the groups, is the user's choice (Settings, Toolbar): a command is known by
its action's (or widget's) object name."""

from __future__ import annotations

from typing import NamedTuple

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt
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


class _ToolButton(QToolButton):
    def event(self, e) -> bool:
        if e.type() == QEvent.ContextMenu and not self.isEnabled():  # the toolbar's menu: Qt would drop it here
            e.ignore()
            return False
        return super().event(e)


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
        self.commands: dict[str, QWidget] = {}  # object name of the action or widget -> what stands for it here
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
                self.commands[(item.action if isinstance(item, Button) else item).objectName()] = w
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
        b = _ToolButton()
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
        for i, it in enumerate(self.items):
            hint = it.sizeHint()
            line = it.widget() is not None and it.widget().objectName() == "ribbonSep" and i + 1 < len(self.items)
            needed = hint.width() + (self.items[i + 1].sizeHint().width() if line else 0)
            if x + needed > r.right() + 1 and x > r.x():  # the next row
                x, y, row_h = r.x(), y + row_h + 2, 0
                if line:  # none at the start of a row
                    if move:
                        it.widget().move(r.x(), -1000)  # (a layout item is never put above its parent)
                    continue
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

    def fit(self) -> None:
        """As high as the rows of groups at this width (before it is shown, its width is not the window's yet)."""
        if not self.isVisible():
            return
        h = self.flow.heightForWidth(self.width())
        if h != self.minimumHeight():
            self.setMinimumHeight(h)
        self.updateGeometry()

    def resizeEvent(self, e) -> None:
        h = self.flow.heightForWidth(self.width())
        if h != self.minimumHeight():
            self.setMinimumHeight(h)
        super().resizeEvent(e)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.fit()

    def sizeHint(self) -> QSize:
        # before it is shown its own width means nothing yet: too many rows would make the window taller
        w = self.width() if self.isVisible() else self.window().width()
        return QSize(200, self.flow.heightForWidth(max(w, 200)))

    def minimumSizeHint(self) -> QSize:
        return QSize(100, self.flow.minimumSize().height())


class Ribbon(QToolBar):
    def __init__(self, parent=None):
        super().__init__("Toolbar", parent)
        self.setObjectName("ribbon")
        self.setMovable(False)
        self.setFloatable(False)
        self.groups: dict[str, Group] = {}  # every group there is, in Refract's own order
        self.extra: set[str] = set()  # those that are shown only when the user adds them
        self.shown: list[str] = []
        self._seps: list[QWidget] = []
        self.host = _Host(self)
        self.addWidget(self.host)

    def add_group(self, title: str, rows: list[list], extra: bool = False) -> Group:
        """A group at the end; extra: left out until the user adds it. `arrange` shows them."""
        g = Group(title, rows, self.host)
        g.hide()
        self.groups[title] = g
        if extra:
            self.extra.add(title)
        return g

    def plan(self, layout: dict | None) -> tuple[list[str], set[str], set[str]]:
        """(every group in the order chosen, the groups shown, the commands left out) of a stored layout
        {"order": [group], "off": [group], "on": [extra group], "without": [command]}. What it does not name is as
        in a new installation, so that a later version's groups and commands appear."""
        def names(key: str) -> list[str]:
            v = (layout or {}).get(key)
            return [x for x in v if isinstance(x, str)] if isinstance(v, list) else []

        order = [t for t in dict.fromkeys(names("order")) if t in self.groups]
        own = list(self.groups)
        for i, t in enumerate(own):  # a group the layout does not know: after the one it follows in Refract's order
            if t not in order:
                order.insert(order.index(own[i - 1]) + 1 if i else 0, t)
        shown = {t for t in order if t not in names("off") and (t not in self.extra or t in names("on"))}
        known = {k for g in self.groups.values() for k in g.commands}
        return order, shown, set(names("without")) & known

    def layout_of(self, order: list[str], shown: set[str], without: set[str]) -> dict:
        """What `plan` reads back; {} for Refract's own toolbar."""
        out = {"order": list(order) if list(order) != list(self.groups) else [],
               "off": [t for t in order if t not in shown and t not in self.extra],
               "on": [t for t in order if t in shown and t in self.extra], "without": sorted(without)}
        return {k: v for k, v in out.items() if v}

    def arrange(self, layout: dict | None) -> None:
        """Show the groups and commands of a layout, in its order."""
        order, shown, without = self.plan(layout)
        flow = self.host.flow
        while flow.count():
            flow.takeAt(0)
        for sep in self._seps:
            sep.hide()
            sep.deleteLater()
        self._seps, self.shown = [], []
        for title in order:
            g = self.groups[title]
            for key, w in g.commands.items():
                w.setVisible(key not in without)
            if title not in shown or without.issuperset(g.commands):
                g.hide()
                continue
            if self.shown:
                sep = QWidget(self.host)
                sep.setObjectName("ribbonSep")
                sep.setFixedWidth(1)
                sep.setMinimumHeight(40)
                sep.show()
                self._seps.append(sep)
                flow.addWidget(sep)
            flow.addWidget(g)
            g.show()
            self.shown.append(title)
        self._measure()
        flow.invalidate()
        self.host.fit()

    def _measure(self) -> None:
        for g in self.groups.values():  # their rows anew: some commands were shown or hidden
            g.layout().activate()

    def one_line(self) -> int:
        """The width (px) the toolbar needs to show its groups on one line."""
        for w in (self, self.host, *self.host.findChildren(QWidget)):  # the style sheet's paddings
            w.ensurePolished()
        self._measure()
        m = self.layout().contentsMargins()
        groups = sum(it.sizeHint().width() for it in self.host.flow.items)
        return groups + m.left() + m.right()
