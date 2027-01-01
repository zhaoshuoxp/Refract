"""Visual details: icons drawn here (no third-party artwork), the window
style sheet, the start page and recent files (docs/ui-spec.md §1, §2)."""

from __future__ import annotations

import os
import sys

from PySide6.QtCore import (
    QLocale,
    QObject,
    QPointF,
    QSettings,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QIcon,
    QPainter,
    QPalette,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemDelegate,
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QFrame,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

# Two palettes, chosen from the system's colour scheme (and switched when it
# changes): every colour the window sets is taken from here, never fixed in a
# widget, so text and backgrounds always come from the same palette.
LIGHT = {
    "window": "#f3f4f6", "panel": "#f7f8fa", "bar": "#eceef1", "line": "#d9dce1", "hover": "#dfe3e8",
    "text": "#1d2026", "muted": "#5c636e", "faint": "#9aa0a8", "selected": "#d6e6fa", "selected_text": "#000000",
    "card": "#ffffff", "canvas": "#e4e6ea", "grid": "#d4d4d4", "cell_selected": "#cfe3fb",
    "row_title": "#f6f6f0", "excluded": "#0000e6", "ink": "#464c56", "accent": "#266ec4",
    "list_hover": "#eef3fb", "base": "#ffffff", "bad": "#b3261e",
    "head": "#e1e4e8", "field": "#ffffff", "paper": "#ffffff", "edge": "#8b939d",
}
DARK = {
    "window": "#363636", "panel": "#363636", "bar": "#3e3e3e", "line": "#545454", "hover": "#505050",
    "text": "#ececec", "muted": "#b9b9b9", "faint": "#808080", "selected": "#5a5a5a", "selected_text": "#ffffff",
    "card": "#404040", "canvas": "#313131", "grid": "#4c4c4c", "cell_selected": "#3d5a80",
    "row_title": "#3a3a3a", "excluded": "#7fb2ff", "ink": "#d2d2d2", "accent": "#5a9cf0",
    "list_hover": "#4a4a4a", "base": "#2a2a2a", "bad": "#ff8a80",
    "head": "#545454", "field": "#2f2f2f", "paper": "#ffffff", "edge": "#9aa0a6",
}


MAC = sys.platform == "darwin"
WINDOWS = sys.platform == "win32"
LINUX = sys.platform.startswith("linux")
MOD_KEY = "Cmd" if MAC else "Ctrl"  # the key that adds to a selection, as named in hints
APP_USER_MODEL_ID = "Refract.Refract"  # Windows taskbar identity (groups windows, shows Refract's icon)


def setup_platform(app: QApplication) -> None:
    """Make the desktop app look the same on every system; call once, right
    after the application object is created. macOS keeps its native style
    (the reference look). Elsewhere the Fusion style is used: it honours the
    style sheet and the system's light or dark scheme the same way the macOS
    style does, where Windows' own styles draw controls their own way (and
    the Windows 10 one has no dark mode). The interface font is sized to
    macOS' 13 px, the size every fixed width and style sheet font size here
    was laid out for, and Helvetica (drawn icons, small labels) maps to
    Arial where it is not installed; on Linux, where Arial is often missing
    too, both map to the fonts made with Arial's widths (Liberation Sans,
    Arimo), and the window is tied to Refract's desktop entry (taskbar icon,
    Wayland app id; refract.linux_desktop)."""
    if MAC:
        return
    app.setStyle("Fusion")
    f = app.font()
    if WINDOWS:
        f.setFamily("Segoe UI")
    f.setPointSizeF(10)  # 13.3 px at 96 dpi, Windows' 100 % scale
    app.setFont(f)
    QFont.insertSubstitution("Helvetica", "Arial")
    if LINUX:
        QFont.insertSubstitutions("Helvetica", ["Liberation Sans", "Arimo", "Nimbus Sans"])
        QFont.insertSubstitutions("Arial", ["Liberation Sans", "Arimo", "Nimbus Sans"])
        from .. import about

        QGuiApplication.setDesktopFileName(about.BUNDLE_ID)
    if WINDOWS:
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
        except (AttributeError, OSError):
            pass


def spin_box[Box: QAbstractSpinBox](box: Box) -> Box:
    """Use the region's standard digits when the system requests Suzhou numerals."""
    locale = box.locale()
    if locale.zeroDigit() == "\u3007":
        # A named locale omits the native digit override (QTBUG-85409).
        box.setLocale(QLocale(locale.name()))
    return box


def settle(widget: QWidget) -> None:
    """Take in what is being typed in a cell of a table inside `widget`."""
    typed = widget.window().focusWidget()
    view = typed.parentWidget().parentWidget() if typed is not None and typed.parentWidget() is not None else None
    if isinstance(view, QAbstractItemView) and widget.isAncestorOf(view) and typed.parentWidget() is view.viewport() \
            and view.state() == QAbstractItemView.EditingState:
        view.commitData(typed)
        view.closeEditor(typed, QAbstractItemDelegate.NoHint)


TITLE_BAR = 40  # px: room for a dialog's own title bar on the screen


class Dialog(QDialog):
    """A dialog no larger than the screen, whose buttons take in what is being typed in one of its tables first. (On
    macOS a click on a button leaves the keyboard in the cell, so nothing else would end the typing there.)"""

    def showEvent(self, e) -> None:
        for kind in (QAbstractButton, QComboBox):
            for w in self.findChildren(kind):
                if w.focusPolicy() == Qt.TabFocus:
                    w.setFocusPolicy(Qt.StrongFocus)
        room = self.screen().availableSize()
        self.resize(min(self.width(), room.width()), min(self.height(), room.height() - TITLE_BAR))
        super().showEvent(e)

    def accept(self) -> None:
        settle(self)
        super().accept()


LONG = 60  # characters: a longer title is cut in a list to choose from, which would widen its dialog past the screen


def short(title: str, width: int = 360) -> str:
    """The title cut to that many pixels."""
    return QFontMetrics(QApplication.font()).elidedText(title, Qt.ElideRight, width)


def cut_titles(box: QComboBox) -> QComboBox:
    """Long titles in a list to choose from: cut, and in full in their tips."""
    if any(len(box.itemText(i)) > LONG for i in range(box.count())):
        for i in range(box.count()):
            box.setItemData(i, box.itemText(i), Qt.ToolTipRole)
        box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        box.setMinimumContentsLength(LONG // 2)
    return box


def free_name(name: str, taken) -> str:
    """name, or name 2, name 3...: the first that is not taken."""
    n, out = 1, name
    while out in taken:
        n += 1
        out = f"{name} {n}"
    return out


def may_replace(parent: QWidget, what: str, name: str) -> bool:
    """Whether the user agrees that saving `name` replaces another of their own of that name."""
    return QMessageBox.question(parent, "Replace?", f"You already have {what} named \u201c{name}\u201d. Replace it with "
                                "this one?\n\nNo: go back and give this one another name.") == QMessageBox.Yes


def later(owner: QObject, call) -> None:
    """Call `call` once the events at hand are done, unless `owner` is deleted first. (QTimer.singleShot calls
    a deleted widget's method all the same with PySide 6.8.0, the Qt of the Linux arm64 packages, and crashes.)"""
    t = QTimer(owner)  # deleted with its owner
    t.setSingleShot(True)
    t.timeout.connect(call)
    t.timeout.connect(t.deleteLater)
    t.start(0)


def submenu(action):
    """action.menu(), safe on every PySide6 version. With PySide 6.8 (the Qt of
    the Linux packages), menu() of a submenu made by QMenu.addMenu(title)
    returns a new wrapper that owns the submenu, so the submenu is deleted
    as soon as that wrapper is dropped (as in `a.menu() is not None`). Such a
    submenu is the parent of its menu action, which reaches it without menu()."""
    from PySide6.QtWidgets import QMenu

    p = action.parent()
    if isinstance(p, QMenu) and p.menuAction() == action:
        return p
    return action.menu()  # a menu set with setMenu() keeps its own wrapper


def empty_menu(menu) -> None:
    """Empty a menu that is filled each time it opens. QMenu.clear() leaves the submenus behind, and those of the
    colour schemes hold hundreds of swatches."""
    from PySide6.QtWidgets import QMenu

    subs = menu.findChildren(QMenu, options=Qt.FindDirectChildrenOnly)
    menu.clear()
    for sub in subs:
        sub.deleteLater()


def forced_theme() -> str | None:
    """The theme REFRACT_THEME names (tests, screenshots): it goes before the one chosen in the window."""
    forced = os.environ.get("REFRACT_THEME")
    return forced if forced in ("dark", "light") else None


# what use_theme was last given (colours are asked for while painting), and whether the palette is ours
_THEME = {"chosen": "system", "own": False}


def use_theme(theme: str) -> None:
    """Show the app in "light" or "dark", or as the system is ("system"): the colours of this module, and through Qt
    the system's own controls, menus and dialogs."""
    _THEME["chosen"] = theme
    if QGuiApplication.instance() is not None and forced_theme() is None:
        scheme = {"light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark}.get(theme, Qt.ColorScheme.Unknown)
        QGuiApplication.styleHints().setColorScheme(scheme)  # Unknown: the system's again
        app = QApplication.instance()
        if isinstance(app, QApplication):  # Qt 6.8 on Linux, among others, does not do it: the controls' colours then
            done = scheme == Qt.ColorScheme.Unknown or QGuiApplication.styleHints().colorScheme() == scheme
            if not done:
                app.setPalette(_palette(DARK if theme == "dark" else LIGHT))
            elif _THEME["own"]:
                app.setPalette(QPalette())  # the system's
            _THEME["own"] = not done


def keep_theme() -> None:
    """The system's theme changed: where Qt cannot hold the controls to the one chosen, they get our colours now."""
    want = {"light": Qt.ColorScheme.Light, "dark": Qt.ColorScheme.Dark}.get(_THEME["chosen"])
    if want is not None and not _THEME["own"] and QGuiApplication.styleHints().colorScheme() != want:
        use_theme(_THEME["chosen"])


def _palette(c: dict[str, str]) -> QPalette:
    """The system's controls in the colours of this module."""
    p = QPalette(QColor(c["bar"]), QColor(c["window"]))
    R = QPalette.ColorRole
    for role, name in ((R.WindowText, "text"), (R.Base, "base"), (R.AlternateBase, "panel"), (R.Text, "text"),
                       (R.ButtonText, "text"), (R.ToolTipBase, "card"), (R.ToolTipText, "text"),
                       (R.PlaceholderText, "muted"), (R.Highlight, "accent"), (R.Link, "accent")):
        p.setColor(role, QColor(c[name]))
    p.setColor(R.HighlightedText, QColor("#ffffff"))
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(QPalette.ColorGroup.Disabled, role, QColor(c["faint"]))
    return p


def is_dark() -> bool:
    forced = forced_theme() or _THEME["chosen"]
    if forced in ("dark", "light"):
        return forced == "dark"
    app = QGuiApplication.instance()
    if app is None:
        return False
    scheme = QGuiApplication.styleHints().colorScheme()
    if scheme != Qt.ColorScheme.Unknown:
        return scheme == Qt.ColorScheme.Dark
    return QGuiApplication.palette().window().color().lightness() < 128


def colors() -> dict[str, str]:
    return DARK if is_dark() else LIGHT


def color(name: str) -> QColor:
    return QColor(colors()[name])


def style() -> str:
    """The window's style sheet in the current palette."""
    return """
QMainWindow {{ background: {window}; }}
QWidget#sideBar {{ background: {panel}; border-right: 1px solid {line}; }}
QLineEdit#search {{ background: {field}; color: {text}; border: 1px solid {line}; border-radius: 5px; padding: 3px 4px; }}
QTreeWidget#navigator, QTreeWidget#family {{ background: {panel}; color: {text}; border: none; font-size: 12px;
                                            outline: none; }}
QTreeWidget#navigator::item, QTreeWidget#family::item {{ height: 20px; }}
QTreeWidget#navigator::item:selected, QTreeWidget#family::item:selected,
QTreeWidget#navigator::branch:selected, QTreeWidget#family::branch:selected {{ background: {selected};
                                                                             color: {selected_text}; }}
QTreeWidget#navigator::branch, QTreeWidget#family::branch {{ image: none; }}
QWidget#familyHead {{ background: {head}; min-height: 20px; max-height: 20px; }}
QWidget#familyHead QLabel {{ color: {text}; font-size: 12px; }}
QWidget#familyHead QToolButton {{ padding: 0px 6px; color: {muted}; }}
QSplitter#sideSplit::handle {{ background: {canvas}; height: 8px; image: none; }}
QListWidget#gallery {{ background: {canvas}; color: {text}; border: none; }}
QListWidget#gallery::item:hover {{ background: {hover}; border-radius: 6px; }}
QStatusBar#bottomBar {{ border-top: 1px solid {line}; min-height: 32px; }}
QStatusBar#bottomBar::item {{ border: none; }}
QWidget#bottomBox {{ background: {bar}; }}
QWidget#bottomBox QLabel {{ color: {text}; }}
QWidget#bottomBox QToolButton {{ padding: 2px 5px; }}
QWidget#bottomBox QToolButton:checked {{ background: {selected}; }}
QToolBar {{ background: {bar}; border-bottom: 1px solid {line}; spacing: 2px; padding: 2px 6px; }}
QToolButton {{ padding: 3px 8px; border-radius: 4px; color: {text}; }}
QToolButton:disabled {{ color: {faint}; }}
QToolButton:hover {{ background: {hover}; }}
QStatusBar {{ background: {bar}; color: {muted}; }}
QTabWidget::pane {{ border: 1px solid {line}; }}
QTreeWidget#results {{ font-size: 13px; }}
QTableView {{ gridline-color: {grid}; selection-background-color: {cell_selected};
              selection-color: {selected_text}; }}
QWidget#zoombar {{ background: {bar}; border-bottom: 1px solid {line}; }}
QWidget#zoombar QLabel {{ color: {text}; }}
QLabel#muted, QLabel#message {{ color: {muted}; }}
QLabel#message {{ padding: 24px; }}
QFrame#card {{ background: {card}; border: 1px solid {line}; border-radius: 10px; }}
QFrame#card QLabel {{ color: {text}; }}
QFrame#card QLabel#muted {{ color: {muted}; }}
QListWidget#recent {{ border: none; background: {card}; color: {text}; }}
QListWidget#recent::item {{ padding: 4px; }}
QListWidget#recent::item:hover {{ background: {list_hover}; }}
QListWidget#recent::item:selected {{ background: {selected}; color: {selected_text}; }}
QDialog#newTable QListWidget#kindList {{ background: {panel}; border: none; border-right: 1px solid {line};
                                        font-size: 14px; padding-top: 10px; }}
QDialog#newTable QListWidget#kindList::item {{ height: 28px; padding-left: 14px; color: {text}; }}
QDialog#newTable QListWidget#kindList::item:selected {{ background: {selected}; color: {selected_text}; }}
QPushButton#primary {{ background: {accent}; color: white; border-radius: 5px; padding: 5px 18px; }}
QToolBar#ribbon {{ padding: 1px 4px 4px 4px; spacing: 0px; }}
QToolBar#ribbon QToolButton {{ padding: 3px; border-radius: 4px; font-size: 13px; }}
QToolBar#ribbon QToolButton[arrow="true"] {{ padding-right: 12px; }}
QToolBar#ribbon QToolButton::menu-indicator {{ image: url({arrow}); width: 8px; height: 5px; subcontrol-position: right center;
                                              right: 3px; }}
QToolBar#ribbon QToolButton::menu-button {{ border: none; width: 11px; }}
QToolBar#ribbon QToolButton::menu-arrow {{ image: url({arrow}); width: 8px; height: 5px; }}
QToolBar#ribbon QToolButton:checked {{ background: {selected}; }}
QWidget#ribbonSep {{ background: {line}; margin: 4px 2px; }}
QLabel#ribbonLabel {{ color: {text}; font-size: 11px; }}
QToolBar#ribbon QComboBox {{ background: {field}; color: {text}; font-size: 12px; min-height: 20px; max-height: 20px;
                             border: 1px solid {line}; border-radius: 4px; padding-left: 5px; }}
QToolBar#ribbon QComboBox QLineEdit {{ background: transparent; border: none; padding: 0px; }}
QToolBar#ribbon QComboBox::drop-down {{ border: none; width: 16px; }}
QToolBar#ribbon QComboBox::down-arrow {{ image: url({arrow}); width: 8px; height: 5px; }}
QFrame#card QPushButton {{ background: {field}; color: {text}; border: 1px solid {line}; border-radius: 6px; }}
QFrame#card QPushButton:hover {{ background: {hover}; }}
QWidget#schemeRow {{ border-radius: 4px; }}
QWidget#schemeRow:hover {{ background: {hover}; }}
QWidget#schemeRow QLabel {{ color: {text}; font-size: 13px; }}
""".format(**colors(), arrow=_arrow_file())


STYLE = style  # older name


def _arrow_file() -> str:
    """The little arrow of the buttons with a menu, as a picture a style sheet can name (one per palette)."""
    import tempfile

    dark = is_dark()
    if dark not in _ARROWS:
        pm = QPixmap(16, 10)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(color("ink"))
        p.drawPolygon(QPolygonF([QPointF(1, 1), QPointF(15, 1), QPointF(8, 9)]))
        p.end()
        if "folder" not in _ARROWS:
            _ARROWS["folder"] = tempfile.TemporaryDirectory(prefix="refract-")  # removed when the program ends
        path = os.path.join(_ARROWS["folder"].name, f"arrow-{'dark' if dark else 'light'}.png")
        pm.save(path)
        _ARROWS[dark] = path.replace(os.sep, "/")
    return _ARROWS[dark]


_ARROWS: dict = {}


def _pix(draw) -> QIcon:
    """A 20-unit drawing at 5x (sharp at the toolbar's larger sizes too), and paler for a disabled command."""
    pm = QPixmap(100, 100)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing)
    p.scale(5, 5)
    draw(p)
    p.end()
    off = QPixmap(pm.size())
    off.fill(Qt.transparent)
    p = QPainter(off)
    p.setOpacity(0.4)
    p.drawPixmap(0, 0, pm)
    p.end()
    for x in (pm, off):
        x.setDevicePixelRatio(2)
    ic = QIcon(pm)
    ic.addPixmap(off, QIcon.Disabled)
    return ic


def icon(kind: str) -> QIcon:
    """An icon of refract.ui.icons in the current palette (rebuild it when the colour scheme changes)."""
    from . import icons

    return _pix(icons.DRAW[kind])


SHEET_ICONS = {"tables": "tables", "infos": "infos", "results": "results", "graphs": "graphs", "ngraphs": "graphs",
               "layouts": "layouts", "nlayouts": "layouts"}


# ------------------------------------------------------------- recent files
MAX_RECENT = 8


def _settings() -> QSettings:
    path = os.environ.get("REFRACT_SETTINGS")  # tests: an ini file instead of the user's preferences
    return QSettings(path, QSettings.IniFormat) if path else QSettings("Refract", "Refract")


def setting(key: str, default=None):
    v = _settings().value(key, default)
    if isinstance(default, bool):
        return v in (True, "true", "1", 1)
    return v


def set_setting(key: str, value) -> None:
    _settings().setValue(key, value)


def forget_setting(key: str) -> None:
    _settings().remove(key)


def recent_files() -> list[str]:
    v = _settings().value("recent", [])
    files = [v] if isinstance(v, str) else list(v or [])
    return [f for f in files if os.path.exists(f)]


def add_recent(path: str) -> None:
    files = [os.path.abspath(path)] + [f for f in recent_files() if f != os.path.abspath(path)]
    _settings().setValue("recent", files[:MAX_RECENT])


class StartPage(QWidget):
    """Shown with no document open: a new project, open a file, or one of the
    recent ones."""

    openRequested = Signal()
    newRequested = Signal()
    recentRequested = Signal(str)

    def __init__(self):
        super().__init__()
        card = QFrame()
        card.setObjectName("card")
        card.setFixedWidth(460)
        v = QVBoxLayout(card)
        v.setContentsMargins(28, 24, 28, 24)
        title = QLabel("Refract")
        f = QFont()
        f.setPointSize(24)
        f.setBold(True)
        title.setFont(f)
        sub = QLabel("Graphs and statistics; opens and saves .prism and .pzfx projects.")
        sub.setObjectName("muted")
        sub.setWordWrap(True)
        new = QPushButton("New project…")
        new.setMinimumHeight(34)
        new.clicked.connect(self.newRequested)
        btn = QPushButton("Open a project…")
        self.buttons = {"new_table": new, "open": btn}
        btn.setMinimumHeight(34)
        btn.clicked.connect(self.openRequested)
        self.recent = QListWidget()
        self.recent.setObjectName("recent")
        self.recent.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.recent.setTextElideMode(Qt.ElideMiddle)
        self.recent.setIconSize(QSize(18, 18))
        self.recent.itemActivated.connect(self._activated)  # a bound method, not a lambda holding self
        self.recent_label = QLabel("Recent")
        self.recent_label.setObjectName("muted")
        self.recent_label.setContentsMargins(0, 10, 0, 0)
        for w in (title, sub, new, btn, self.recent_label, self.recent):
            v.addWidget(w)
        outer = QVBoxLayout(self)
        outer.addStretch(1)
        outer.addWidget(card, 0, Qt.AlignHCenter)
        outer.addStretch(2)
        self.refresh()

    def _activated(self, item) -> None:
        self.recentRequested.emit(item.data(Qt.UserRole))

    def refresh(self) -> None:
        for kind, b in self.buttons.items():
            b.setIcon(icon(kind))
        self.recent.clear()
        files = recent_files()
        home = os.path.expanduser("~")
        for f in files:
            folder = os.path.dirname(f)
            folder = "~" + folder[len(home):] if folder.startswith(home) else folder
            it = QListWidgetItem(icon("tables"), f"{os.path.basename(f)}\n{folder}")
            it.setData(Qt.UserRole, f)
            it.setToolTip(f)
            it.setSizeHint(QSize(0, 44))
            self.recent.addItem(it)
        self.recent_label.setVisible(bool(files))
        self.recent.setVisible(bool(files))
        self.recent.setFixedHeight(min(len(files), MAX_RECENT) * 44 + 6)


def app_icon() -> QIcon:
    """Refract's own icon (refract.ui.app_icon)."""
    from . import app_icon as A

    return A.icon()
