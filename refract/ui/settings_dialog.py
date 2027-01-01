"""Settings (docs/ui-spec.md §8): what Prism has under Preferences, as far as it means something here, and the
toolbar's groups and commands. Nothing is kept until OK; the toolbar alone shows each change as it is made, and goes
back on Cancel."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..render import formatting
from . import look, prefs
from . import schemes_dialog as SD

GENERAL, TOOLBAR, FILES, GRAPHS, ANALYSIS = range(5)
KEY = Qt.UserRole
DPI = (72, 150, 300, 600, 1200)
NO_SCHEME = "(Prism's own colors)"


def command_name(w: QWidget) -> str:
    """What a toolbar command is called in a list."""
    a = w.defaultAction() if isinstance(w, QToolButton) else None
    return (a.text() if a is not None else w.toolTip()).replace("&", "").removesuffix("…")


class ToolbarPage(QWidget):
    """The toolbar's groups with their commands: shown where ticked, in this order."""

    def __init__(self, ribbon):
        super().__init__()
        self.ribbon = ribbon
        self._waiting = self.closed = False
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setSelectionMode(QAbstractItemView.SingleSelection)
        self.up, self.down = QPushButton("Move Up"), QPushButton("Move Down")
        self.up.clicked.connect(lambda: self.move_group(-1))
        self.down.clicked.connect(lambda: self.move_group(1))
        self.width_ = QLabel()
        self.width_.setObjectName("muted")
        self.width_.setWordWrap(True)
        words = QLabel("Tick the groups to show in the toolbar; open a group to choose its commands. Commands left "
                       "out stay in the menus.")
        words.setWordWrap(True)
        side = QVBoxLayout()
        side.addWidget(self.up)
        side.addWidget(self.down)
        side.addStretch(1)
        row = QHBoxLayout()
        row.addWidget(self.tree, 1)
        row.addLayout(side)
        v = QVBoxLayout(self)
        v.addWidget(words)
        v.addLayout(row, 1)
        v.addWidget(self.width_)
        self.fill(prefs.get("toolbar/layout"))
        self.tree.itemChanged.connect(self._changed)
        self.tree.currentItemChanged.connect(self._states)
        self._states()

    def fill(self, layout: dict) -> None:
        order, shown, without = self.ribbon.plan(layout)
        self.tree.blockSignals(True)
        self.tree.clear()
        for title in order:
            top = QTreeWidgetItem(self.tree, [title])
            top.setData(0, KEY, title)
            top.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
            for key, w in self.ribbon.groups[title].commands.items():
                it = QTreeWidgetItem(top, [command_name(w)])
                it.setData(0, KEY, key)
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable)
                if isinstance(w, QToolButton):
                    it.setIcon(0, w.defaultAction().icon())
                it.setCheckState(0, Qt.Checked if title in shown and key not in without else Qt.Unchecked)
        self.tree.blockSignals(False)
        self._states()
        self._say_width()

    def layout_chosen(self) -> dict:
        order, shown, without = [], set(), set()
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            order.append(top.data(0, KEY))
            off = {top.child(k).data(0, KEY) for k in range(top.childCount())
                   if top.child(k).checkState(0) == Qt.Unchecked}
            if len(off) < top.childCount():
                shown.add(order[-1])
                without |= off
        return self.ribbon.layout_of(order, shown, without)

    def move_group(self, d: int) -> None:
        it = self.tree.currentItem()
        top = it.parent() or it if it is not None else None
        i = self.tree.indexOfTopLevelItem(top) if top is not None else -1
        if i < 0 or not 0 <= i + d < self.tree.topLevelItemCount():
            return
        was_open = top.isExpanded()
        self.tree.blockSignals(True)
        self.tree.insertTopLevelItem(i + d, self.tree.takeTopLevelItem(i))
        top.setExpanded(was_open)
        self.tree.setCurrentItem(top)
        self.tree.blockSignals(False)
        self._states()
        self._changed()

    def _states(self, *_a) -> None:
        it = self.tree.currentItem()
        i = self.tree.indexOfTopLevelItem(it.parent() or it) if it is not None else -1
        self.up.setEnabled(i > 0)
        self.down.setEnabled(0 <= i < self.tree.topLevelItemCount() - 1)

    def _changed(self, *_a) -> None:
        if not self._waiting:  # a group's tick changes each of its commands: shown once
            self._waiting = True
            look.later(self, self.preview)

    def preview(self) -> None:
        self._waiting = False
        if self.closed:  # the dialog was cancelled before it was shown
            return
        self.ribbon.arrange(self.layout_chosen())
        self._say_width()

    def _say_width(self) -> None:
        need, now = self.ribbon.one_line(), self.ribbon.window().width()
        self.width_.setText(f"On one line in a window at least {need} px wide (now {now} px)."
                            if need > now else "The toolbar fits on one line in this window.")


class FolderBox(QWidget):
    def __init__(self, title: str, start: str):
        super().__init__()
        self.title, self.start = title, start
        self.line = QLineEdit()
        self.line.setPlaceholderText("The last folder used")
        self.line.setClearButtonEnabled(True)
        self.line.setMinimumWidth(240)
        choose = QPushButton("Choose…")
        choose.clicked.connect(self.choose)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.line, 1)
        row.addWidget(choose)

    def choose(self) -> None:
        path = QFileDialog.getExistingDirectory(self, self.title, self.line.text() or self.start)
        if path:
            self.line.setText(path)


class SettingsDialog(look.Dialog):
    """Opened by MainWindow.show_settings, which applies what changed (`changed`)."""

    def __init__(self, window, page: int = GENERAL):
        super().__init__(window)
        self.setWindowTitle("Settings")
        self.fields: dict[str, tuple[QWidget, Callable, Callable]] = {}  # option -> its widget, read, write
        self.pages: dict[int, list[str]] = {}  # the options of each page
        self.changed: set[str] = set()
        self.forget_types = False
        self.tabs = QTabWidget()
        self.toolbar = ToolbarPage(window.ribbon)
        for k, (title, make) in enumerate((("General", self._general), ("Toolbar", lambda: self.toolbar),
                                           ("Files and Printing", self._files), ("New Graphs", self._graphs),
                                           ("Analysis", self._analysis))):
            before = set(self.fields)
            self.tabs.addTab(make(), title)
            self.pages[k] = [f for f in self.fields if f not in before]
        for name, (_w, _read, write) in self.fields.items():
            write(prefs.get(name))
        self._states()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        restore: QAbstractButton = buttons.button(QDialogButtonBox.RestoreDefaults)
        restore.setToolTip("The settings of this page as they were when Refract was installed")
        restore.clicked.connect(self.restore_page)
        v = QVBoxLayout(self)
        v.addWidget(self.tabs, 1)
        v.addWidget(buttons)
        self.tabs.setCurrentIndex(page)
        self.resize(max(600, self.sizeHint().width()), max(520, self.sizeHint().height()))

    # --------------------------------------------------------------- pages
    def _choice(self, name: str, entries) -> QComboBox:
        box = QComboBox()
        for value, text in entries:
            box.addItem(text, value)
        self.fields[name] = box, box.currentData, lambda v: box.setCurrentIndex(max(0, box.findData(v)))
        return box

    def _tick(self, name: str, text: str) -> QCheckBox:
        box = QCheckBox(text)
        self.fields[name] = box, box.isChecked, lambda v: box.setChecked(bool(v))
        return box

    def _number(self, name: str) -> QSpinBox:
        box = look.spin_box(QSpinBox())
        box.setRange(*prefs.OPTIONS[name].among)
        self.fields[name] = box, box.value, box.setValue
        return box

    def _folder(self, name: str, title: str) -> FolderBox:
        box = FolderBox(title, prefs.folder(name))
        self.fields[name] = box, lambda: box.line.text().strip(), box.line.setText
        return box

    @staticmethod
    def _form() -> tuple[QWidget, QFormLayout]:
        page = QWidget()
        form = QFormLayout(page)
        form.setFieldGrowthPolicy(QFormLayout.FieldsStayAtSizeHint)
        return page, form

    def _general(self) -> QWidget:
        page, form = self._form()
        theme = self._choice("view/theme", (("system", "Follow the system"), ("light", "Light"), ("dark", "Dark")))
        if look.forced_theme():
            theme.setEnabled(False)
            theme.setToolTip("REFRACT_THEME sets the theme")
        form.addRow("Theme", theme)
        form.addRow("Window when Refract opens", self._choice("view/window", (
            ("toolbar", "As wide as the toolbar on one line"), ("last", "As it was when Refract was closed"))))
        form.addRow("Zoom of a graph or layout", self._choice("view/zoom", (
            ("own", "Each sheet keeps its own"), ("fit", "Fit the page whenever a sheet is shown"),
            ("same", "As on the sheet shown before"))))
        form.addRow("Lengths in", self._choice("view/units", (("in", "Inches"), ("cm", "Centimeters"))))
        return page

    def _files(self) -> QWidget:
        page, form = self._form()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.addRow("Projects folder", self._folder("files/projects", "Projects Folder"))
        form.addRow("Exports folder", self._folder("files/exports", "Exports Folder"))
        form.addRow("Export graphs as", self._choice("pictures/format", (("pdf", "PDF"), ("svg", "SVG"),
                                                                       ("png", "PNG"))))
        cur = prefs.get("pictures/dpi")
        form.addRow("Resolution of pictures", self._choice(
            "pictures/dpi", ((n, f"{n} dpi") for n in sorted({*DPI, cur}))))
        form.addRow("", self._tick("pictures/clear", "Copied graphs and PNG files have a transparent background"))
        form.addRow("Printing", self._tick("print/header", "Project, sheet and date at the top of each page"))
        form.addRow("", self._tick("print/grid", "Grid lines in tables"))
        return page

    def _graphs(self) -> QWidget:
        from .graph_wizard import user_defaults

        page, form = self._form()
        self.scheme = QComboBox()
        self.scheme.addItem(NO_SCHEME, "")
        for name, colors in SD.all_schemes().items():
            self.scheme.addItem(SD.swatch(colors), name, name)
        self.scheme.setIconSize(SD.SWATCH)
        self.scheme.setCurrentIndex(max(0, self.scheme.findData(SD.default_scheme() or "")))
        form.addRow("Color scheme", self.scheme)
        font = prefs.get("graphs/font")
        form.addRow("Font", self._choice("graphs/font", ((f, f) for f in dict.fromkeys([*formatting.FONTS, font]))))
        form.addRow("Graph type", self._tick("graphs/ask", "Ask when a new graph is first shown"))
        kept = user_defaults()
        self.forget = QPushButton("Forget My Default Types")
        self.forget.setToolTip("The types kept with \u201cMake \u2026 the default\u201d in Change Graph Type")
        self.forget.setEnabled(bool(kept))
        self.forget.clicked.connect(self._forget)
        form.addRow("", self.forget)
        note = QLabel("These are for graphs made from now on; existing graphs stay as they are.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        form.addRow(note)
        return page

    def _analysis(self) -> QWidget:
        from ..stats.options import OUTPUT

        page, form = self._form()
        form.addRow("Significant digits of results", self._number("analysis/digits"))
        styles = next(f.options for f in OUTPUT if f.key == "p_style")
        form.addRow("P values", self._choice("analysis/p_style", styles))
        form.addRow("Digits of P values in full", self._number("analysis/p_digits"))
        self.fields["analysis/p_style"][0].currentIndexChanged.connect(self._states)
        note = QLabel("New analyses start with these; each one's Output tab can change them. An analysis that "
                      "Prism starts in its own way (multiple t tests) keeps to it.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        form.addRow(note)
        return page

    def _states(self, *_a) -> None:
        if "analysis/p_digits" in self.fields:
            self.fields["analysis/p_digits"][0].setEnabled(
                self.fields["analysis/p_style"][1]() == "P_VALUE_STYLE_FULL")

    def _forget(self) -> None:
        self.forget_types = True
        self.forget.setEnabled(False)

    # ------------------------------------------------------------- the end
    def restore_page(self) -> None:
        k = self.tabs.currentIndex()
        for name in self.pages[k]:
            self.fields[name][2](prefs.OPTIONS[name].default)
        if k == TOOLBAR:
            self.toolbar.fill({})
            self.toolbar.preview()
        elif k == GRAPHS:
            self.scheme.setCurrentIndex(0)
            if self.forget.isEnabled():
                self._forget()

    def accept(self) -> None:
        from .graph_wizard import DEFAULT_KEY

        for name, (_w, read, _write) in self.fields.items():
            v = read()
            if v != prefs.get(name):
                prefs.put(name, v)
                self.changed.add(name)
        prefs.put("toolbar/layout", self.toolbar.layout_chosen())
        self.toolbar.preview()
        self.toolbar.closed = True
        if self.scheme.currentData() != (SD.default_scheme() or ""):
            look.set_setting(SD.DEFAULT_KEY, self.scheme.currentData())
        if self.forget_types:
            look.forget_setting(DEFAULT_KEY)
        super().accept()

    def done(self, r: int) -> None:
        """Cancelled: the toolbar as it was. (Not in a `reject` of its own: PySide 6.8, in the Linux packages, damages
        memory when a dialog goes that has both an `accept` and a `reject` in Python for its buttons.)"""
        if r != QDialog.Accepted:
            self.toolbar.closed = True
            self.toolbar.ribbon.arrange(prefs.get("toolbar/layout"))
        super().done(r)
