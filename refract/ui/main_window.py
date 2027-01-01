"""Main window: navigator, sheet area, toolbar and menus (docs/ui-spec.md §1, §2, §7)."""

from __future__ import annotations

import os

from PySide6.QtCore import QByteArray, QSize, Qt
from PySide6.QtGui import QAction, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QSplitter,
    QStackedWidget,
    QTreeWidgetItem,
    QWidget,
)

from ..formats.pzfx_writer import PzfxUnsupported
from ..stats import catalog
from ..stats import inputs as INP
from . import look, prefs
from .analyze import AnalyzeDialog, ParametersDialog, parameters_dialog
from .arrange_commands import ArrangeCommands
from .bottom_bar import BottomBar
from .clipboard import SPECIAL, ClipboardCommands, at_dpi
from .document import Document
from .file_job import run_file_job
from .gallery import Gallery
from .layout_view import NativeLayoutView, PrismLayoutView
from .navigator import NEW, SECTION, Families, SideBar
from .new_table import NewTableDialog
from .ribbon import Button, Ribbon
from .sheet_commands import SheetCommands
from .views import GraphView, InfoView, Message, NativeGraphView, ResultView, TableSheet
from .write_commands import WriteCommands

SECTIONS = [("tables", "Data Tables"), ("infos", "Info"), ("results", "Results"), ("graphs", "Graphs"),
            ("layouts", "Layouts")]
APP_NAME = "Refract"
OPEN_FILTER = "Graph and statistics files (*.prism *.pzfx);;All files (*)"
PRISM_FILTER = "Prism project (*.prism)"
PZFX_FILTER = "Prism XML project (*.pzfx)"
START_WIDTH, START_HEIGHT = 1200, 860  # px: the window's size, wider for the toolbar on one line
MAX_DRAWING_VIEWS = 12
DRAWINGS = {"graphs", "ngraphs", "layouts", "nlayouts"}
ROLE = Qt.UserRole
NEW_ITEMS = {"Data Tables": "New Data Table…", "Results": "New Analysis…", "Graphs": "New Graph…",
             "Layouts": "New Layout…"}
KIND_TEXT = {"tables": "Data table", "infos": "Info", "results": "Results", "graphs": "Graph",
             "ngraphs": "Graph made in Refract", "layouts": "Layout (preview)", "nlayouts": "Layout made in Refract"}
QUICK_FITS = [("linear", "fit_line"), ("spline", "fit_curve"), ("nonlinear", "fit_sigmoid"),
              ("interpolate", "interpolate")]  # the analyses with a button of their own (XY tables)
GREEK = "αβγδεζηθικλμνξοπρστυφχψω"
SYMBOLS = ["ΔΣΩΦΨΘΛΠΓ", "±×÷≤≥≠≈∞√∫", "°′″µÅ‰†‡§•", "←→↑↓↔"]

# what building an analysis's parameters raises when the dialog's values do not go with the table
REFUSED = (ValueError, LookupError, TypeError, ArithmeticError, NotImplementedError)


class MainWindow(SheetCommands, ClipboardCommands, ArrangeCommands, WriteCommands, QMainWindow):
    def __init__(self, doc: Document | None = None):
        super().__init__()
        self.doc: Document | None = None
        self._busy = False
        self._pending_files: list[str] = []
        self.views: dict[tuple[str, int], object] = {}
        self.stale: set[tuple[str, int]] = set()
        self._families: Families | None = None  # which sheets belong together, until the sheets change
        self._gallery: Gallery | None = None
        self._select_after = None  # navigator entry to show after the sheets change
        self._last_item = None  # the last sheet shown from the navigator
        self._dark: bool | None = None  # the palette the window was last drawn in
        self._zoom_before: float | None = None  # of the last graph or layout shown (None: its page fitted)
        self._zooms: dict[int, tuple[object, float | None]] = {}  # of each one shown: id(sheet) -> sheet, zoom
        look.use_theme(prefs.get("view/theme"))
        self.new_graph_style = ""  # new tables' graphs wait for their type ("default": Prism's; tests, scripts)

        self.side = SideBar()
        self.nav = self.side.sheets
        self.nav.currentItemChanged.connect(self._show_item)
        self.nav.itemClicked.connect(self._nav_clicked)
        self.nav.menuRequested.connect(self._section_menu)
        self.side.family.itemClicked.connect(self._family_clicked)
        self.side.familyClosed.connect(lambda: self.a_family.trigger())
        self.stack = QStackedWidget()
        self.split = QSplitter()
        self.split.addWidget(self.side)
        self.split.addWidget(self.stack)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([216, 984])
        self.setCentralWidget(self.split)
        self._actions()
        self.bottom = BottomBar(self.a_side, self.a_prev, self.a_next,
                                (self.a_theme, self.a_theme_system, self.a_settings), self)
        self.setStatusBar(self.bottom)
        self.bottom.sectionChosen.connect(self.show_section)
        self.bottom.sheetChosen.connect(self.show_sheet)
        self.bottom.galleryChosen.connect(self.show_gallery)
        self.bottom.zoomChosen.connect(self._zoom_chosen)
        self.side.family_box.setVisible(self.a_family.isChecked())
        self.apply_theme()
        QGuiApplication.styleHints().colorSchemeChanged.connect(self._scheme_changed)
        self.resize(self.start_width(), START_HEIGHT)
        self.set_document(doc)

    # -------------------------------------------------------------- window
    def start_width(self) -> int:
        """The toolbar on one line (in the fonts of this system)."""
        return max(START_WIDTH, self.ribbon.one_line())

    def open_on_screen(self) -> None:
        """The window's size when the app starts: wide enough for the toolbar on one line, or as it was when the app
        was closed (Settings), and never larger than the screen."""
        last = look.setting("window/geometry") if prefs.get("view/window") == "last" else None
        if isinstance(last, QByteArray) and self.restoreGeometry(last):
            return
        room = self.screen().availableSize()
        self.resize(min(self.start_width(), room.width()), min(START_HEIGHT, room.height() - look.TITLE_BAR))

    def createPopupMenu(self) -> QMenu:
        """A right click on the toolbar: its groups, and the page of Settings that has their commands too."""
        m = QMenu(self)
        order, shown, _without = self.ribbon.plan(prefs.get("toolbar/layout"))
        for title in order:
            a = m.addAction(title)
            a.setCheckable(True)
            a.setChecked(title in shown)
            a.triggered.connect(lambda on, t=title: self.show_group(t, on))
        m.addSeparator()
        m.addAction(self.a_customize)
        return m

    def show_group(self, title: str, on: bool) -> None:
        """Add a group to the toolbar with all its commands, or take it away."""
        order, shown, without = self.ribbon.plan(prefs.get("toolbar/layout"))
        shown = shown | {title} if on else shown - {title}
        layout = self.ribbon.layout_of(order, shown, without - set(self.ribbon.groups[title].commands))
        prefs.put("toolbar/layout", layout)
        self.ribbon.arrange(layout)

    # ------------------------------------------------------------ settings
    def show_settings(self, page: int = 0) -> bool:
        from .settings_dialog import SettingsDialog

        d = SettingsDialog(self, page)
        ok = bool(self._exec(d))
        if ok:
            self.settings_changed(d.changed)
        d.deleteLater()
        return ok

    def settings_changed(self, names: set[str]) -> None:
        """Show what was changed in Settings; the other options are read when they are used."""
        if "view/theme" in names:
            self.set_theme(prefs.get("view/theme"))
        if "view/units" in names and self.doc is not None:
            for ref, v in list(self.views.items()):
                if ref[0] in DRAWINGS and v is not self._gallery:
                    self._invalidate(ref)

    def set_theme(self, theme: str) -> None:
        """"light", "dark", or "system": as the system is, and changing with it."""
        prefs.put("view/theme", theme)
        look.use_theme(theme)
        self.apply_theme()

    def switch_theme(self) -> None:
        """From light to dark or back, whatever the system has."""
        self.set_theme("light" if look.is_dark() else "dark")

    def follow_system(self, on: bool) -> None:
        """Off: the theme stays as it is now."""
        self.set_theme("system" if on else "dark" if look.is_dark() else "light")

    def _theme_actions(self) -> None:
        dark, theme, free = look.is_dark(), prefs.get("view/theme"), look.forced_theme() is None
        self.a_theme.setToolTip(f"Switch to the {'light' if dark else 'dark'} theme")
        self.a_theme_system.setToolTip("The theme follows the system" if theme == "system" else
                                       "Let the theme follow the system")
        for a, on in ((self.a_theme_system, theme == "system"), (self.a_light, theme == "light"),
                      (self.a_dark, theme == "dark")):
            a.setChecked(on)
        for a in (self.a_theme, self.a_theme_system, self.a_light, self.a_dark):
            a.setEnabled(free)

    def _scheme_changed(self, *_a) -> None:
        look.keep_theme()
        if look.is_dark() != self._dark:
            self.apply_theme()

    # ------------------------------------------------------------- actions
    def apply_theme(self, *_args) -> None:
        """Style sheet, icons and drawn colours from the current light or dark
        palette; called again whenever the system colour scheme changes."""
        was, self._dark = self._dark, look.is_dark()
        self._theme_actions()
        self.setStyleSheet(look.style())
        app = QApplication.instance()
        if app is not None:  # the icon of the theme (the Dock's own follows the system: the asset catalog)
            app.setWindowIcon(look.app_icon())
        for a in self.findChildren(QAction):
            kind = a.property("icon_kind")
            if kind:
                a.setIcon(look.icon(kind))
        self._tool_icons()
        if was is not None and was != self._dark:  # results are written with the palette's colours
            for ref in [r for r in self.views if r[0] == "results"]:
                self._invalidate(ref)
        self.side.refresh_theme()
        self.bottom.refresh_theme()
        for i in range(self.nav.topLevelItemCount()):
            sec = self.nav.topLevelItem(i)
            for k in range(sec.childCount()):
                it = sec.child(k)
                ref = it.data(0, ROLE)
                it.setIcon(0, look.icon(look.SHEET_ICONS[ref[0]] if ref else "plus"))
                if not ref:
                    it.setForeground(0, look.color("muted"))
        self._show_family()
        for k in range(self.stack.count()):
            w = self.stack.widget(k)
            if isinstance(w, look.StartPage):
                w.refresh()
            QWidget.update(w)  # (an item view's own update takes an index; PySide 6.8 knows no other)
            if hasattr(w, "viewport"):
                w.viewport().update()

    def _tool_icons(self) -> None:
        """The drawing tools' icons, in the palette's text colour."""
        from . import color_menu

        for kind, a in self.a_tools.items():
            base, _, lab = kind.partition(":")
            a.setIcon(color_menu.shape_icon(base, bool(lab)))

    def _action(self, text, slot, keys=None, icon=None) -> QAction:
        a = QAction(text, self)
        if icon:
            a.setIcon(look.icon(icon))
            a.setProperty("icon_kind", icon)
        if isinstance(keys, list):
            a.setShortcuts([QKeySequence(k) for k in keys])
        elif keys:
            a.setShortcut(QKeySequence(keys))
        a.triggered.connect(slot)
        return a

    def _actions(self) -> None:
        self.a_new = self._action("New Project…", self.new_project_dialog, QKeySequence.New, "new_project")
        self.a_new_table = self._action("New Data Table…", self.new_table_dialog, "Ctrl+T", "new_table")
        self.a_new_table.setIconText("New Table")
        self.a_curve = self._action("Generate a Curve…", self.generate_curve)
        self.a_simulate = self._action("Simulate Data…", self.simulate_data)
        self.a_open = self._action("Open…", self.open_dialog, QKeySequence.Open, "open")
        self.a_save = self._action("Save", self.save, QKeySequence.Save, "save")
        self.a_save_as = self._action("Save As…", self.save_as_dialog, QKeySequence.SaveAs, "save_as")
        self.a_close = self._action("Close", self.close_document, QKeySequence.Close)
        self.a_report = self._action("Prism Compatibility Report…", self.show_report)
        self.a_export = self._action("Export Graph…", self.export_dialog, "Ctrl+E", "export")
        self.a_export_scripts = self._action("Export Table with Scripts…", lambda: self.export_scripts_dialog(), None,
                                             "scripts")
        self.a_export_scripts.setStatusTip("The table as CSV, with Python scripts that reproduce its analyses and graphs")
        self.a_undo = self._action("Undo", self.undo, QKeySequence.Undo, "undo")
        self.a_redo = self._action("Redo", self.redo, ["Ctrl+Shift+Z", "Ctrl+Y"],
                                   "redo")
        self.a_analyze = self._action("Analyze…", self.analyze_dialog, "Ctrl+Shift+A", "analyze")
        self.a_params = self._action("Change Parameters…", self.change_shown_parameters, "Ctrl+Shift+P", "params")
        self.a_rename_table = self._action("Rename Table…", self.rename_table_dialog)
        self.a_new_graph = self._action("New Graph of This Table", self.new_graph, "Ctrl+G", "new_graph")
        self.a_format_graph = self._action("Format Graph…", self.format_graph_dialog, "Ctrl+Shift+G", "format_graph")
        self.a_format_axes = self._action("Format Axes…", self.format_axes_dialog, "Ctrl+Shift+X", "format_axes")
        self.a_new_layout = self._action("New Layout", self.new_layout, "Ctrl+L", "new_layout")
        self.a_magic = self._action("Magic: Match Another Graph…", self.magic_dialog, "Ctrl+Shift+M", "magic")
        self.a_graph_type = self._action("Change Graph Type…", self.graph_type_dialog, "Ctrl+Shift+T", "graph_type")
        self.a_template = self._action("Save Style as Template…", self.save_style_template)
        self.a_colors = self._action("Color Scheme", lambda: None, None, "colors")
        self.colors_menu = QMenu("Color Scheme", self)
        self.colors_menu.aboutToShow.connect(self._fill_colors_menu)
        self.a_colors.setMenu(self.colors_menu)
        self.a_add_text = self._action("Add Text", self.add_text, None, "text_box")
        self.a_tools = {}  # drawing tools: drag on the graph to draw (Escape or a second click: select again)
        from ..render.shape_kinds import KINDS, LABELLED

        tools = [(k, lab) for k, (_g, lab) in KINDS.items()] + [(f"{k}:text", f"{KINDS[k][1]} with text")
                                                                for k in LABELLED]
        for kind, label in tools:
            a = self._action(label, lambda _c=False, k=kind: self._choose_tool(k))
            a.setIconText(label)
            a.setCheckable(True)
            self.a_tools[kind] = a
        self.a_tools["bracket:text"].setText("Add Significance Bracket (Bracket with Text)")
        self.a_tools["bracket:text"].setIconText("Significance bracket")
        self.a_cut = self._action("Cut", lambda: self._clipboard("cut"), QKeySequence.Cut, "cut")
        self.a_copy = self._action("Copy", lambda: self._clipboard("copy"), QKeySequence.Copy, "copy")
        self.a_paste = self._action("Paste", lambda: self._clipboard("paste"), QKeySequence.Paste, "paste")
        for a in (self.a_cut, self.a_copy, self.a_paste):
            a.setShortcutContext(Qt.WidgetShortcut)  # the grid's own shortcuts stay in charge
        self.a_paste_special = self._action("Paste Special", lambda: None, None, "paste_special")
        self.special_menu = QMenu("Paste Special", self)
        for how, label in SPECIAL.items():
            self.special_menu.addAction(label, lambda how=how: self.paste_special(how))
        self.a_paste_special.setMenu(self.special_menu)
        QGuiApplication.clipboard().dataChanged.connect(self._update_clipboard)
        QApplication.instance().focusChanged.connect(self._focus_moved)
        self.a_highlight = self._action("Highlight the Sheet", lambda: None, None, "highlight")
        self.a_freeze = self._action("Freeze", self.freeze_sheet, None, "frozen")
        self.a_freeze.setCheckable(True)
        self.a_note = self._action("Floating Note", lambda: self.add_note(), None, "note")
        self.a_copy_graph = self._action("Copy Graph", self.copy_graph, None, "copy_graph")
        self.a_print = self._action("Print…", self.print_sheet, QKeySequence.Print, "print")
        self.a_bold = self._action("Bold", lambda: self._text_style(bold=self.a_bold.isChecked()), "Ctrl+B", "bold")
        self.a_italic = self._action("Italic", lambda: self._text_style(italic=self.a_italic.isChecked()), "Ctrl+I",
                                     "italic")
        self.a_underline = self._action("Underline", lambda: self._text_style(underline=self.a_underline.isChecked()),
                                        "Ctrl+U", "underline")
        for a in (self.a_bold, self.a_italic, self.a_underline):
            a.setCheckable(True)
        self.a_bigger = self._action("Larger Text", lambda: self._text_size(+1), "Ctrl+Shift+.", "bigger")
        self.a_smaller = self._action("Smaller Text", lambda: self._text_size(-1), "Ctrl+Shift+,", "smaller")
        self.a_family = self._action("Family of the Selected Sheet", self.toggle_family)
        self.a_family.setCheckable(True)
        self.a_family.setChecked(look.setting("navigator/family", True))
        self.a_side = self._action("Navigator", self.toggle_side, "Ctrl+Alt+S", "sidebar")
        self.a_side.setCheckable(True)
        self.a_side.setChecked(True)
        self.a_zoom_in = self._action("Zoom In", lambda: self._zoom_by(1.25), QKeySequence.ZoomIn, "zoom_in")
        self.a_zoom_out = self._action("Zoom Out", lambda: self._zoom_by(0.8), QKeySequence.ZoomOut, "zoom_out")
        self.a_zoom_fit = self._action("Fit the Page to the Window", lambda: self._zoom_chosen(0.0), "Ctrl+0")
        self.a_delete_sheet = self._action("Delete Sheet", self.delete_sheet, None, "delete")
        self.a_delete_sheet.setStatusTip("Graphs, layouts and analyses made in Refract")
        self.a_add = self._action("New Sheet", lambda: None, None, "add")
        self.new_menu = QMenu("New Sheet", self)
        self.a_add.setMenu(self.new_menu)
        self.a_fits = {}
        for key, ic in QUICK_FITS:
            c = catalog.by_key(key)
            self.a_fits[key] = self._action(f"{c.short or c.label}…", lambda _c=False, k=key: self.quick_analysis(k),
                                            None, ic)
        self.a_background = self._action("Background Color…", lambda: self.pick_color("background"), None,
                                         "background")
        self.a_front = self._action("Bring to Front", lambda: self._layout_order(front=True), None, "to_front")
        self.a_back = self._action("Send to Back", lambda: self._layout_order(front=False), None, "to_back")
        self.a_grid = self._action("Arrange in a Grid", lambda: self._arrange_columns(None), None, "arrange_grid")
        self.a_page = self._action("Page Size", lambda: None, None, "page_size")
        self.a_align = self._action("Align", lambda: None, None, "align")
        self.a_spread = self._action("Distribute", lambda: None, None, "distribute")
        self.a_lock = self._action("Lock", self.lock_chosen, None, "lock")
        self.a_lock.setCheckable(True)
        self.a_group = self._action("Group", lambda: self.group_chosen(True), None, "group")
        self.a_ungroup = self._action("Ungroup", lambda: self.group_chosen(False), None, "ungroup")
        self.a_resize = self._action("Resize", lambda: None, None, "resize")
        self.a_letters = self._action("Compact Letter Display", self.toggle_letters, None, "letters")
        self.a_risk = self._action("Number at Risk", self.toggle_risk, None, "risk")
        self.a_risk.setCheckable(True)
        self.a_info = self._action("Insert Info", lambda: None, None, "insert_info")
        self.a_left = self._action("Rotate Text Left", lambda: self.rotate_text(1), None, "rotate_left")
        self.a_right = self._action("Rotate Text Right", lambda: self.rotate_text(-1), None, "rotate_right")
        self.a_text_align = self._action("Align Text", lambda: None, None, "text_align")
        self.a_spacing = self._action("Line Spacing", lambda: None, None, "line_spacing")
        self.a_add_graph = self._action("Add a Graph", lambda: None, None, "add_graph")
        self.a_edit_layout = self._action("Copy as Refract Layout", self.edit_layout, None, "edit_layout")
        self.a_edit_layout.setToolTip("An editable Refract layout with these graphs in the same places")
        self.a_symbols = self._action("Insert Symbol", lambda: None, None, "symbols")
        self.a_boxed = self._action("Rectangle and Text", self.add_boxed_text, None, "boxed_text")
        self.a_super = self._action("Superscript", lambda: self._script("superscript"), None, "superscript")
        self.a_sub = self._action("Subscript", lambda: self._script("subscript"), None, "subscript")
        for a in (self.a_super, self.a_sub):
            a.setCheckable(True)
        self.a_text_color = self._action("Text Color", lambda: None, None, "text_color")
        self.a_prev = self._action("Previous Sheet", self.previous_sheet, "Ctrl+PgUp", "prev")
        self.a_next = self._action("Next Sheet", self.next_sheet, "Ctrl+PgDown", "next")
        self.a_theme = self._action("Light or Dark Theme", self.switch_theme, None, "theme")
        self.a_theme_system = self._action("Follow the System", self.follow_system, None, "theme_system")
        self.a_light = self._action("Light", lambda: self.set_theme("light"))
        self.a_dark = self._action("Dark", lambda: self.set_theme("dark"))
        for a in (self.a_theme_system, self.a_light, self.a_dark):
            a.setCheckable(True)
        self.a_settings = self._action("Settings…", lambda: self.show_settings(), "Ctrl+,", "settings")
        self.a_settings.setMenuRole(QAction.MenuRole.PreferencesRole)  # macOS: in the application menu
        self.a_customize = self._action("Customize Toolbar…", lambda: self.show_settings(1))
        self.a_customize.setMenuRole(QAction.MenuRole.NoRole)
        self.a_about = self._action(f"About {APP_NAME}", self.show_about, None, "about")
        self.a_about.setMenuRole(QAction.MenuRole.AboutRole)  # macOS: in the application menu
        self.a_guide = self._action(f"{APP_NAME} User Guide", self.show_guide, QKeySequence.HelpContents, "guide")
        m = self.menuBar().addMenu("&File")
        m.addAction(self.a_new)
        m.addAction(self.a_new_table)
        m.addSeparator()
        m.addAction(self.a_open)
        self.recent_menu = m.addMenu("Open Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        for a in (None, self.a_save, self.a_save_as, self.a_close, None, self.a_export, self.a_export_scripts,
                  self.a_print, self.a_report):
            m.addSeparator() if a is None else m.addAction(a)
        if not look.MAC:  # macOS has Quit in the application menu
            self.a_quit = self._action("Exit", self.close, QKeySequence.Quit)
            self.a_quit.setMenuRole(QAction.MenuRole.QuitRole)
            m.addSeparator()
            m.addAction(self.a_quit)
        m = self.menuBar().addMenu("&Edit")
        for a in (self.a_undo, self.a_redo, None, self.a_cut, self.a_copy, self.a_paste, self.a_paste_special, None,
                  self.a_copy_graph, None, self.a_highlight, self.a_freeze, self.a_note, None, self.a_settings):
            m.addSeparator() if a is None else m.addAction(a)
        self.table_menu = self.menuBar().addMenu("&Table")  # the shown grid's own actions
        m = self.menuBar().addMenu("&Analysis")
        m.addAction(self.a_analyze)
        m.addAction(self.a_params)
        m.addSeparator()
        m.addAction(self.a_curve)
        m.addAction(self.a_simulate)
        m = self.menuBar().addMenu("&Graph")
        m.addAction(self.a_new_graph)
        m.addAction(self.a_graph_type)
        m.addSeparator()
        m.addAction(self.a_format_graph)
        m.addAction(self.a_format_axes)
        m.addAction(self.a_colors)
        m.addAction(self.a_magic)
        m.addAction(self.a_template)
        m.addAction(self.a_resize)
        m.addSeparator()
        for a in (self.a_bold, self.a_italic, self.a_underline, self.a_bigger, self.a_smaller,
                  self.a_super, self.a_sub, self.a_left, self.a_right, self.a_text_align, self.a_spacing):
            m.addAction(a)
        m.addSeparator()
        m.addAction(self.a_new_layout)
        m.addAction(self.a_edit_layout)
        m.addSeparator()
        m.addAction(self.a_export)
        self.draw_menu = self.menuBar().addMenu("&Draw")
        self._fill_draw_menu(self.draw_menu)
        m = self.menuBar().addMenu("A&rrange")
        for a in (self.a_front, self.a_back, None, self.a_align, self.a_spread, self.a_grid, None, self.a_lock, self.a_group,
                  self.a_ungroup):
            m.addSeparator() if a is None else m.addAction(a)
        m = self.menuBar().addMenu("&View")
        m.addAction(self.a_side)
        m.addAction(self.a_family)
        m.addSeparator()
        m.addAction(self.a_prev)
        m.addAction(self.a_next)
        m.addSeparator()
        for a in (self.a_zoom_in, self.a_zoom_out, self.a_zoom_fit):
            m.addAction(a)
        m.addSeparator()
        sub = m.addMenu("Theme")
        for a in (self.a_theme_system, self.a_light, self.a_dark):
            sub.addAction(a)
        m.addAction(self.a_customize)
        m = self.menuBar().addMenu("&Help")
        m.addAction(self.a_guide)
        m.addAction(self.a_about)
        self._ribbon()

    def _ribbon(self) -> None:
        """The toolbar: commands in labelled groups (refract.ui.ribbon)."""
        from ..render import formatting

        rb = Ribbon(self)
        self.font_box = QComboBox()
        self.font_box.setEditable(True)
        self.font_box.addItems(formatting.FONTS)
        self.font_box.setFixedWidth(104)
        self.font_box.setToolTip("Font of the selected text")
        self.font_box.textActivated.connect(lambda f: self._text_style(family=f))
        self.size_box = QComboBox()
        self.size_box.setEditable(True)
        self.size_box.addItems([str(s) for s in (6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 24, 28, 36)])
        self.size_box.setFixedWidth(50)
        self.size_box.setToolTip("Size of the selected text (points)")
        self.size_box.textActivated.connect(self._size_chosen)
        for a in (self.a_new_table, self.a_analyze, self.a_new_graph, self.a_new_layout):
            self.new_menu.addAction(a)
        self.a_shapes = self._action("Shapes and Lines", lambda: None, None, "draw_rect")
        self.a_shapes.setMenu(self._palette_menu())
        self.a_stars = self._action("Significance Bracket", lambda: self._choose_tool("bracket:text"), None, "significance")
        self._layout_menus()
        self._arrange_menus()
        self._sheet_menus()
        self._write_menus()
        self._symbol_menu()
        self.text_colors = QMenu("Text Color", self)
        self.text_colors.aboutToShow.connect(self._fill_text_colors)
        self.a_text_color.setMenu(self.text_colors)
        self.a_line = self.a_tools["line"]
        self.a_arrow = self.a_tools["arrow"]
        self.recent_button_menu = QMenu("Open Recent", self)
        self.recent_button_menu.aboutToShow.connect(lambda: self._fill_recent(self.recent_button_menu))
        for name, a in vars(self).items():  # the names a toolbar arranged by the user is kept with
            if isinstance(a, QAction):
                a.setObjectName(name)
        for key, a in self.a_fits.items():
            a.setObjectName(f"fit_{key}")
        self.font_box.setObjectName("font_box")
        self.size_box.setObjectName("size_box")
        # the groups, their order and their two rows as Prism's toolbar has them
        rb.add_group("File", [[self.a_new, Button(self.a_open, self.recent_button_menu)], [self.a_save, self.a_save_as]])
        rb.add_group("Sheet", [[self.a_highlight, self.a_freeze, Button(self.a_note, self.note_menu), self.a_new_table],
                                [self.a_delete_sheet, self.a_add, self.a_new_graph, self.a_new_layout]])
        rb.add_group("Undo", [[self.a_redo], [self.a_undo]])
        rb.add_group("Clipboard", [[self.a_cut, self.a_copy, self.a_copy_graph], [self.a_paste, self.a_paste_special]])
        rb.add_group("Analysis", [[*self.a_fits.values()], [Button(self.a_analyze, text="Analyze"), self.a_params]])
        rb.add_group("Change", [[self.a_graph_type, self.a_format_graph, self.a_format_axes, self.a_resize],
                                [self.a_colors, self.a_background, self.a_magic]])
        rb.add_group("Arrange", [[self.a_front, self.a_back, self.a_lock, self.a_grid, self.a_page, self.a_edit_layout],
                                 [self.a_align, self.a_spread, self.a_group, self.a_ungroup, self.a_add_graph]])
        rb.add_group("Draw", [[self.a_stars, Button(self.a_letters, self.letters_menu), self.a_line],
                              [self.a_shapes, self.a_risk, self.a_arrow]])
        rb.add_group("Write", [[self.a_info, self.a_symbols], [self.a_add_text, self.a_boxed]])
        rb.add_group("Text", [[self.size_box, self.font_box, self.a_text_color, self.a_text_align, self.a_spacing],
                              [self.a_bigger, self.a_smaller, self.a_bold, self.a_italic, self.a_underline, self.a_super,
                               self.a_sub, self.a_left, self.a_right]])
        rb.add_group("Export", [[Button(self.a_export, big=True)]])
        rb.add_group("Send", [[self.a_print], [self.a_export_scripts]])
        rb.add_group("Help", [[self.a_guide], [self.a_about]])
        rb.add_group("View", [[self.a_side, self.a_zoom_out, self.a_zoom_in],
                              [self.a_theme, self.a_theme_system, self.a_settings]], extra=True)
        rb.arrange(prefs.get("toolbar/layout"))
        self.addToolBar(rb)
        self.ribbon = rb
        self._text_controls(None)

    # ------------------------------------------------------------ document
    def set_document(self, doc: Document | None) -> None:
        if self.doc is not None:
            self.doc.undo.settler = None
            self.doc.deleteLater()
        self.doc, self._shown_sheet = doc, None
        self.views.clear()
        while self.stack.count():
            w = self.stack.widget(0)
            self.stack.removeWidget(w)
            w.deleteLater()
        self.stale.clear()
        self._zooms.clear()
        self._gallery, self._families, self._last_item = None, None, None
        self.side.search.clear()
        self.nav.clear()
        if doc is None:
            self.statusBar().clearMessage()
            start = look.StartPage()
            start.openRequested.connect(self.open_dialog)
            start.newRequested.connect(self.new_project_dialog)
            start.recentRequested.connect(self.open_recent)
            self.stack.addWidget(start)
        else:
            doc.new_graph_format = self._default_graph_format
            doc.new_graph_type = self._default_graph_type
            doc.modifiedChanged.connect(self._modified_changed)
            doc.tableEdited.connect(self._table_edited)
            doc.sheetsChanged.connect(self._sheets_changed)
            doc.analysisChanged.connect(self._analysis_changed)
            doc.nativeGraphChanged.connect(self._native_changed)
            doc.prismGraphChanged.connect(self._prism_graph_changed)
            doc.marksChanged.connect(self._marks_changed)
            doc.undo.settler = self.settle
            doc.undo.indexChanged.connect(self._gallery_changed)
            doc.undo.canUndoChanged.connect(self.a_undo.setEnabled)
            doc.undo.canRedoChanged.connect(self.a_redo.setEnabled)
            self._fill_table_menu(None)
            self.a_export.setEnabled(False)
            self._fill_navigator()  # shows the first sheet (and fills the Table menu for it)
            if doc.project.warnings:
                self.statusBar().showMessage(f"{len(doc.project.warnings)} reading warning(s): {doc.project.warnings[0]}")
        self.a_undo.setEnabled(False)
        self.a_redo.setEnabled(False)
        for a in (self.a_save, self.a_save_as, self.a_close):
            a.setEnabled(doc is not None)
        self.a_new_layout.setEnabled(doc is not None)
        self.bottom.kinds_enabled(doc is not None)
        if doc is None:
            self.a_analyze.setEnabled(False)
            self.a_export_scripts.setEnabled(False)
            self.a_params.setEnabled(False)
            self.a_new_graph.setEnabled(False)
            self.a_format_graph.setEnabled(False)
            self.a_format_axes.setEnabled(False)
        if doc is None:
            self.a_export.setEnabled(False)
            self._fill_table_menu(None)
        if doc is None:
            self._sheet_actions_off()
        self.toggle_side()
        self._update_title()

    def _fill_navigator(self, select=None) -> None:
        """The sheets by kind: Data Tables, Info, Results, Graphs, Layouts."""
        folded = {self.nav.topLevelItem(i).data(0, SECTION) for i in range(self.nav.topLevelItemCount())
                  if not self.nav.topLevelItem(i).isExpanded()}
        self._families = None
        self.nav.clear()
        first = wanted = None
        for label, entries in self._sections():
            sec = QTreeWidgetItem(self.nav, [label])
            sec.setFlags(Qt.ItemIsEnabled)
            sec.setData(0, SECTION, label)
            sec.setToolTip(0, f"{label}: {len(entries)}")
            for k, i, title in entries:
                it = QTreeWidgetItem(sec, [title or "(untitled)"])
                it.setIcon(0, look.icon(look.SHEET_ICONS[k]))
                it.setToolTip(0, (title or "") + ("  (made in Refract)" if k in ("ngraphs", "nlayouts") else ""))
                it.setData(0, ROLE, (k, i))
                first = first or it
                if select == (k, i):
                    first = wanted = it
            new = NEW_ITEMS.get(label)
            if new is not None:
                it = QTreeWidgetItem(sec, [new])
                it.setData(0, NEW, label)
                it.setForeground(0, look.color("muted"))
                f = it.font(0)
                f.setItalic(True)
                it.setFont(0, f)
                it.setIcon(0, look.icon("plus"))
            sec.setExpanded(label not in folded)
        self._color_sheets()
        self.nav.filter(self.side.search.text())
        if first is not None:
            self.nav.setCurrentItem(wanted or first)

    def _entries(self) -> dict[str, list[tuple[str, int, str]]]:
        p = self.doc.project
        copies = self.doc.prism_copy_uids()  # Prism graphs written from Refract's: listed once, as Refract's
        companions = self.doc.prism_companion_uids()  # and the analyses written for them to plot
        return {
            "tables": [("tables", i, t.title) for i, t in enumerate(p.tables) if not t.is_result],
            "infos": [("infos", i, x.title) for i, x in enumerate(p.infos)],
            "results": [("results", i, a.title) for i, a in enumerate(p.analyses) if a.uid not in companions],
            "graphs": [("graphs", i, g.title) for i, g in enumerate(p.graphs) if g.uid not in copies]
            + [("ngraphs", i, g.title) for i, g in enumerate(p.native_graphs)],
            "layouts": [("layouts", i, g.title) for i, g in enumerate(p.layouts)]
            + [("nlayouts", i, x.title) for i, x in enumerate(p.native_layouts)],
        }

    def _sections(self):
        e = self._entries()
        return [(label, e[key]) for key, label in SECTIONS]

    # ------------------------------------------- side bar and bottom bar
    def _current_ref(self):
        it = self.nav.currentItem()
        return it.data(0, ROLE) if it is not None else None

    def _show_family(self) -> None:
        ref = self._current_ref() if self.doc is not None else None
        rows = []
        if ref is not None:
            if self._families is None:
                self._families = Families(self.doc, self._entries())
            rows = self._families.of(ref)
        self.nav.bold({r[:2] for r in rows})
        self.side.show_family(rows, ref)
        if self.doc is not None:
            self._color_sheets()

    def _family_clicked(self, item, _col=0) -> None:
        self.show_sheet(item.data(0, ROLE))

    def show_sheet(self, ref) -> None:
        """Show the sheet (kind, index), as a click in the navigator does."""
        for it in self.sheet_items():
            if it.data(0, ROLE) == ref:
                if it is self.nav.currentItem():
                    self._show_item(it)  # shown again after the gallery
                else:
                    self.nav.setCurrentItem(it)
                return

    def show_section(self, label: str) -> None:
        """The last sheet of that kind to be shown, else its first one."""
        if self.doc is None:
            return
        entries = dict(self._sections())[label]
        if not entries:
            self.show_gallery(True, label)
            return
        refs = [e[:2] for e in entries]
        seen = [r for r in self.views if r in refs]
        self.show_sheet(seen[-1] if seen else refs[0])

    def show_gallery(self, on: bool = True, label: str | None = None) -> None:
        """Every sheet of a section side by side; off: back to the selected sheet."""
        if self.doc is None:
            return
        ref = self._current_ref()
        if not on:
            if ref is not None:
                self.show_sheet(ref)
            return
        if label is None:
            kind = look.SHEET_ICONS[ref[0]] if ref else "tables"
            label = next(t for k, t in SECTIONS if k == kind)
        self._close_gallery()
        entries = dict(self._sections())[label]
        self._gallery = Gallery(self.doc, label, entries)
        self._gallery.sheetChosen.connect(self.show_sheet)
        self.stack.addWidget(self._gallery)
        self.stack.setCurrentWidget(self._gallery)
        self._update_actions(self._gallery)
        self._show_notes()
        self.bottom.show_sheet(next(k for k, t in SECTIONS if t == label), entries, None, gallery=True)
        self.bottom.stand(f"{label}: {len(entries)}")
        self.bottom.show_zoom(None)

    def _close_gallery(self) -> None:
        if self._gallery is not None:
            self.stack.removeWidget(self._gallery)
            self._gallery.deleteLater()
            self._gallery = None

    def _section_menu(self, label: str, pos) -> None:
        """The menu mark of a section's heading."""
        m = QMenu(self)
        if label in NEW_ITEMS:
            new = m.addAction(NEW_ITEMS[label])
            new.triggered.connect(lambda: self._new_in(label))
            m.addSeparator()
        m.addAction("Show All in the Gallery", lambda: self.show_gallery(True, label))
        m.addSeparator()
        m.addAction("Show Only This Section", lambda: self._fold(lambda t: t == label))
        m.addAction("Show Every Section", lambda: self._fold(lambda _t: True))
        self._popup(m, pos)

    def _popup(self, menu, pos) -> None:
        menu.exec(pos)
        menu.deleteLater()

    def _fold(self, keep) -> None:
        for i in range(self.nav.topLevelItemCount()):
            sec = self.nav.topLevelItem(i)
            sec.setExpanded(keep(sec.data(0, SECTION)))

    def toggle_family(self, *_a) -> None:
        look.set_setting("navigator/family", self.a_family.isChecked())
        self.side.family_box.setVisible(self.a_family.isChecked())

    def toggle_side(self, *_a) -> None:
        self.side.setVisible(self.a_side.isChecked() and self.doc is not None)

    def _zoom_chosen(self, k: float) -> None:
        """0: fit the page to the window."""
        v = self.current_view()
        if hasattr(v, "set_zoom"):
            v.set_zoom(k or None)

    @staticmethod
    def _zoom_of(v) -> float | None:
        return v.zoom if isinstance(v, GraphView) else v.canvas.zoom

    def _start_zoom(self, v, sheet) -> None:
        """The zoom of a graph or layout that comes into view, as Settings say."""
        if not hasattr(v, "set_zoom"):
            return
        how = prefs.get("view/zoom")
        own = self._zooms.get(id(sheet), (sheet, None))[1]  # (its view may be a new one)
        k = {"own": own, "same": self._zoom_before}.get(how)
        if k != self._zoom_of(v):
            v.set_zoom(k)

    def _zoom_by(self, f: float) -> None:
        v = self.current_view()
        k = v.zoom_scale() if hasattr(v, "zoom_scale") else None
        if k:
            v.set_zoom(max(0.1, min(8.0, k * f)))

    def _zoom_changed(self) -> None:
        v = self.current_view()
        k = v.zoom_scale() if hasattr(v, "zoom_scale") else None
        sheet = getattr(v, "shown_as", None)
        if k is not None and sheet is not None and sheet is self._shown_sheet:
            self._zoom_before = self._zoom_of(v)
            self._zooms[id(sheet)] = sheet, self._zoom_before
        self.bottom.show_zoom(k)
        for a in (self.a_zoom_in, self.a_zoom_out, self.a_zoom_fit):
            a.setEnabled(k is not None)

    # ------------------------------------------------ toolbar commands
    def quick_analysis(self, key: str) -> None:
        """One of the analyses with a button of its own: straight to its parameters."""
        table = self._analyzed_table()
        choice = catalog.by_key(key)
        if table is None or table.kind not in choice.kinds:
            return
        sets = list(range(len(table.datasets)))
        d = ParametersDialog(choice, table, sets, parent=self)
        if self._exec(d):
            try:
                self.analyze(table, key, d.values(), sets)
            except REFUSED as e:
                self._select_after = None
                self._say_refused("The analysis was not created", e)

    def delete_sheet(self) -> bool:
        """Delete the shown graph, layout or analysis made in Refract (Undo brings it back)."""
        ref = self._current_ref() if self.doc is not None else None
        return bool(ref) and self.doc.delete_sheet(*ref)

    def _layout_menus(self) -> None:
        from .layout_view import PAGES

        m = QMenu("Page Size", self)
        for name, size in PAGES.items():
            m.addAction(name, lambda s=size: self._layout_page(s))
        self.a_page.setMenu(m)
        self.add_graph_menu = QMenu("Add a Graph", self)
        self.add_graph_menu.aboutToShow.connect(self._fill_add_graph)
        self.a_add_graph.setMenu(self.add_graph_menu)

    def _layout_view(self) -> NativeLayoutView | None:
        v = self.current_view()
        return v if isinstance(v, NativeLayoutView) else None

    def _fill_add_graph(self) -> None:
        self.add_graph_menu.clear()
        v = self._layout_view()
        for ref, title in self.doc.graph_refs() if v is not None else []:
            self.add_graph_menu.addAction(title or "(untitled)", lambda r=ref: v.add_graph(r))

    def _layout_page(self, size) -> None:
        v = self._layout_view()
        if v is not None:
            self.doc.set_layout(v.nl, "Page size", width=size[0], height=size[1])

    def _arrange_columns(self, n: int | None) -> None:
        v = self._layout_view()
        if v is not None:
            self.doc.arrange_layout(v.nl, n or v.cols.value())

    def _symbol_menu(self) -> None:
        m = QMenu("Insert Symbol", self)
        g = m.addMenu("Greek")
        for ch in GREEK:
            g.addAction(ch, lambda c=ch: self.insert_symbol(c))
        for title, chars in zip(("Capital Greek", "Mathematics", "Units and Marks", "Arrows"), SYMBOLS, strict=True):
            sub = m.addMenu(title)
            for ch in chars:
                sub.addAction(ch, lambda c=ch: self.insert_symbol(c))
        self.a_symbols.setMenu(m)

    def insert_symbol(self, ch: str) -> bool:
        """Into the text being edited; else after the selected text; else as a new text."""
        v = self._graph_view()
        if v is None:
            return False
        if v.canvas.editor is not None:
            v.canvas.editor.insert(ch)
            return True
        key = v.selected_text()
        item = v.canvas.item(key) if key and v.text_state() is not None else None
        if item is not None and key != "legend":
            return v.change_text(key, text=(item.text or "") + ch)
        return v.add_text(ch) is not None

    def add_boxed_text(self) -> bool:
        """A rectangle in the middle of the plot with a text in it, opened for typing."""
        from ..render import formatting

        v = self._graph_view()
        if v is None:
            return False
        left, top, right, bottom = v.canvas.lay.plot
        x, y = (right - left) / 2, (bottom - top) / 2
        fmt, _key = formatting.add_shape(v.current_format(), "rect", x - 30, y - 10, x + 30, y + 10)
        fmt, key = formatting.add_note(fmt, x, y - 8, "Text")
        v._edit_next = key
        return v.set_format(fmt)

    def _fill_text_colors(self) -> None:
        from . import color_menu

        self.text_colors.clear()
        v = self._graph_view()
        key = v.selected_text() if v is not None else None
        if key is not None:
            color_menu.build(self.text_colors, None, lambda c: v.change_text(key, color=c))

    def _modified_changed(self, _modified: bool) -> None:
        self._update_title()

    def _update_title(self) -> None:
        name = self.doc.name if self.doc else ""
        star = "*" if self.doc is not None and self.doc.modified else ""
        self.setWindowTitle(f"{APP_NAME} — {name}{star}" if self.doc else APP_NAME)

    def sheet_items(self) -> list[QTreeWidgetItem]:
        out = []
        for i in range(self.nav.topLevelItemCount()):
            sec = self.nav.topLevelItem(i)
            out += [sec.child(k) for k in range(sec.childCount()) if sec.child(k).data(0, ROLE)]
        return out

    # slots: bound methods, never lambdas holding self (they crash Qt's teardown)
    def settle(self) -> None:
        """Take in what is being typed: in a cell, on a graph, in the Format panel, in a floating note. Before a save,
        before the project is closed, and before any change (refract.ui.document.UndoStack)."""
        if self.doc is None:
            return
        v = self.current_view()
        if hasattr(v, "settle"):
            v.settle()
        self.keep_notes()

    def undo(self) -> None:
        if self.doc is not None:
            self.doc.undo.undo()

    def redo(self) -> None:
        if self.doc is not None:
            self.doc.undo.redo()

    def previous_sheet(self) -> None:
        self.step(-1)

    def next_sheet(self) -> None:
        self.step(1)

    def step(self, d: int) -> None:
        items = self.sheet_items()
        if items:
            cur = self.nav.currentItem()
            k = items.index(cur) if cur in items else -1
            to = items[max(0, min(len(items) - 1, k + d))]
            self._show_item(to) if to is cur else self.nav.setCurrentItem(to)

    # --------------------------------------------------------------- views
    def _view(self, key: str, i: int):
        v = self.views.get((key, i))
        if v is None:
            p = self.doc.project
            if key == "tables":
                v = TableSheet(self.doc, p.tables[i])
            elif key == "infos":
                v = InfoView(p.infos[i])
            elif key == "results":
                v = ResultView(self.doc, p.analyses[i])
            elif key == "graphs":
                v = GraphView(self.doc, i)
            elif key == "ngraphs":
                v = NativeGraphView(self.doc, p.native_graphs[i])
            elif key == "layouts":
                v = PrismLayoutView(self.doc, i)
            elif key == "nlayouts":
                v = NativeLayoutView(self.doc, p.native_layouts[i])
            else:
                v = Message(f"Unknown sheet {key}")
            self.views[(key, i)] = v
            self.stack.addWidget(v)
            if hasattr(v, "zoomChanged"):
                v.zoomChanged.connect(self._zoom_changed)
        ref = key, i
        if ref in self.stale:
            v.refresh()
            self.stale.discard(ref)
        if key in DRAWINGS:
            # Dict order tracks use. Never evict a drawing still on screen.
            self.views[ref] = self.views.pop(ref)
            drawings = [k for k in self.views if k[0] in DRAWINGS]
            if len(drawings) > MAX_DRAWING_VIEWS:
                old = next(k for k in drawings if k != ref and self.views[k] is not self.current_view())
                self._drop_view(old)
        return v

    def _drop_view(self, ref) -> None:
        self.stale.discard(ref)
        view = self.views.pop(ref)
        self.stack.removeWidget(view)
        view.deleteLater()

    def _invalidate(self, ref) -> None:
        view = self.views.get(ref)
        if view is None:
            return
        if view is self.current_view():
            view.refresh()
            self._update_actions(view)
        else:
            self.stale.add(ref)

    def _new_in(self, label: str) -> None:
        {"Data Tables": self.new_table_dialog, "Results": self.analyze_dialog, "Graphs": self.new_graph,
         "Layouts": self.new_layout}[label]()

    def _nav_clicked(self, item, _col=0) -> None:
        """A sheet, a "New …" entry, or a heading: all sheets of that kind side
        by side. The Results heading, with a table shown that has no analysis
        yet, opens Analyze."""
        if self.doc is None or item is None:
            return
        new = item.data(0, NEW)
        if new:
            back = self._last_item
            self._new_in(new)
            if self.nav.currentItem() is item and back is not None:
                self.nav.setCurrentItem(back)
            return
        if item.data(0, ROLE):
            if self._gallery is not None and item is self.nav.currentItem():
                self._show_item(item)
            return
        label = item.data(0, SECTION)
        if label == "Results":
            t = self._analyzed_table()
            if t is not None and not any((self.doc.source_of(a) or (None,))[0] is t for a in self.doc.project.analyses):
                self.analyze_dialog()
                return
        if label:
            self.show_gallery(True, label)

    def _show_item(self, item, _prev=None) -> None:
        if item is not None and item.data(0, NEW):
            return  # a "New …" entry: handled on click
        ref = item.data(0, ROLE) if item is not None else None
        if not ref or self.doc is None:
            return
        self.settle()
        self._last_item = item
        sheet, was, v = self.doc.sheet(*ref), self.current_view(), self._view(*ref)
        self.stack.setCurrentWidget(v)
        if v is not was:
            self._start_zoom(v, sheet)  # once it has its size
        self._shown_sheet = v.shown_as = sheet
        self._close_gallery()
        self._update_actions(v)
        self._show_family()
        self._show_notes()
        kind = look.SHEET_ICONS[ref[0]]
        self.bottom.show_sheet(kind, dict(self._sections())[dict(SECTIONS)[kind]], ref)
        self.statusBar().clearMessage()

    def _sheet_actions_off(self) -> None:
        """No project: nothing to analyze, arrange, draw on or zoom."""
        for a in (*self.a_fits.values(), self.a_delete_sheet, self.a_front, self.a_back, self.a_grid, self.a_page,
                  self.a_align, self.a_spread, self.a_add_graph, self.a_edit_layout, self.a_background, self.a_shapes, self.a_stars,
                  self.a_symbols, self.a_boxed, self.a_magic, self.a_colors, self.a_graph_type, self.a_add_text,
                  self.a_copy_graph, self.a_print, self.a_template, self.a_highlight, self.a_freeze, self.a_note, self.a_lock,
                  self.a_group, self.a_ungroup, self.a_resize, self.a_letters, self.a_risk, self.a_info,
                  *self.a_tools.values()):
            a.setEnabled(False)
        self._update_clipboard()
        self._show_notes()
        self._text_controls(None)
        self._show_family()
        self.bottom.show_sheet("", [], None)
        self.bottom.stand("")
        self._zoom_changed()

    def _update_actions(self, v) -> None:
        """The commands that depend on the shown sheet: run when a sheet is
        shown and whenever the shown graph is redrawn (its type chosen, ...)."""
        if v is not self.current_view():
            return
        ref = self._current_ref()
        if ref is not None and self._gallery is None:
            self.bottom.stand(getattr(v, "status", "") or KIND_TEXT[ref[0]])
        self._zoom_changed()
        table = self._analyzed_table()
        for key, a in self.a_fits.items():
            a.setEnabled(table is not None and table.kind in catalog.by_key(key).kinds)
        self.a_delete_sheet.setEnabled(ref is not None and self.doc is not None and self.doc.can_delete(*ref))
        layout = self._layout_view() is not None
        for a in (self.a_page, self.a_add_graph):
            a.setEnabled(layout)
        self._update_arrange(v)
        self._update_clipboard()
        self._update_sheet_marks()
        self.a_edit_layout.setEnabled(isinstance(v, PrismLayoutView) and v.graph is not None)
        self.a_export.setEnabled(hasattr(v, "export") and getattr(v, "graph", None) is not None)
        self.a_new_graph.setEnabled(self._analyzed_table() is not None)
        for a in (self.a_format_graph, self.a_format_axes, self.a_magic, self.a_template, self.a_colors,
                  self.a_background, self.a_stars):
            a.setEnabled(self._shown_native() is not None)
        for a in (self.a_add_text, self.a_copy_graph, self.a_info, self.a_shapes, self.a_symbols, self.a_boxed,
                  *self.a_tools.values()):  # on a pie too
            a.setEnabled(self._graph_view() is not None)
        shown = self._shown_native()
        family = shown.graph.family if shown is not None else ""
        self.a_letters.setEnabled(family in ("column", "grouped"))
        self.a_risk.setEnabled(family == "survival")
        self.a_risk.setChecked(family == "survival" and shown.graph.risk is not None)
        from . import printing

        self.a_print.setEnabled(printing.printable(v))
        self._tool_changed(getattr(v, "tool", None))
        self._text_controls(v if isinstance(v, GraphView) else None)
        self.a_graph_type.setEnabled(isinstance(v, NativeGraphView))
        self.a_analyze.setEnabled(self._analyzed_table() is not None)
        self.a_export_scripts.setEnabled(self._analyzed_table() is not None)
        self.a_params.setEnabled(isinstance(v, ResultView) and v.params_button.isEnabled())
        self._fill_table_menu(v if isinstance(v, TableSheet) else None)

    def current_view(self):
        return self.stack.currentWidget()

    # ------------------------------------------------------------ analyses
    def _analyzed_table(self):
        """The data table the Analyze command works on: the one shown, the one
        the shown analysis reads, or the one the shown Refract graph plots."""
        v = self.current_view()
        if isinstance(v, TableSheet) and not v.read_only:
            return v.table
        if isinstance(v, ResultView):
            src = self.doc.source_of(v.analysis)
            return src[0] if src else None
        if isinstance(v, NativeGraphView):
            return v.ng.table
        return None

    def analyze(self, table, key: str, values: dict | None = None, sets: list[int] | None = None):
        """Create the analysis and show its results sheet."""
        choice = catalog.by_key(key)
        all_sets = sets is None or list(sets) == list(range(len(table.datasets)))
        self._select_after = ("results", len(self.doc.project.analyses))
        a = self.doc.add_analysis(table, choice, values or {}, None if all_sets else list(sets))
        self.statusBar().showMessage(f"Added {a.title}")
        return a

    def analyze_dialog(self) -> None:
        table = self._analyzed_table()
        if table is None:
            return
        d = AnalyzeDialog(table, self)
        if not d.exec():
            return
        choice, sets = d.choice(), d.selected_sets()
        p = ParametersDialog(choice, table, sets, parent=self)
        if p.exec():
            try:
                self.analyze(table, choice.key, p.values(), sets)
            except REFUSED as e:  # parameters that cannot be used (e.g. expected values that are not numbers)
                self._select_after = None
                self._say_refused("The analysis was not created", e)

    def rename_table_dialog(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        v = self.current_view()
        if not isinstance(v, TableSheet) or v.read_only:
            return
        title, ok = QInputDialog.getText(self, "Rename Table", "Title:", text=v.table.title)
        if ok and not self.doc.rename_table(v.table, title):
            QMessageBox.information(self, APP_NAME, "That title is empty or already used by another table.")

    def change_shown_parameters(self) -> None:
        self.change_parameters(None)

    def change_parameters(self, analysis=None) -> None:
        v = self.current_view()
        a = analysis or (v.analysis if isinstance(v, ResultView) else None)
        if a is not None and a.analysis_class in INP.NO_INPUT:
            from . import generate

            d = generate.change_dialog(a.analysis_class, a.parameters.get("content") or {}, self)
            if d.exec():
                self.doc.set_content(a, generate.changed_content(d))
            return
        p = parameters_dialog(self.doc, a, self)
        if p is not None and p.exec():
            try:
                self.doc.set_parameters(a, p.choice, p.values(), p.shown)
            except REFUSED as e:
                self._say_refused("The parameters were not changed", e)

    def _say_refused(self, what: str, e: Exception) -> None:
        from ..stats.errors import message

        QMessageBox.warning(self, APP_NAME, f"{what}: {message(e)}")

    def _where_now(self, ref):
        """The shown sheet's place after sheets were added or taken away before it."""
        sheet = self._shown_sheet
        if ref is None or sheet is None:
            return ref
        p = self.doc.project
        sheets = {"tables": p.tables, "infos": p.infos, "results": p.analyses, "graphs": p.graphs,
                  "ngraphs": p.native_graphs, "layouts": p.layouts, "nlayouts": p.native_layouts}[ref[0]]
        return next(((ref[0], i) for i, s in enumerate(sheets) if s is sheet), ref)

    def _gallery_changed(self, _index: int) -> None:
        """A change or an undo while all sheets of a section are shown: show them as they are now."""
        if self._gallery is not None and self.doc is not None:
            look.later(self, self._redraw_gallery)

    def _redraw_gallery(self) -> None:
        if self._gallery is not None and self.doc is not None:
            self.show_gallery(True, self._gallery.section)

    def _sheets_changed(self) -> None:
        cur = self.nav.currentItem()
        ref = cur.data(0, ROLE) if cur is not None else None
        tables = self.doc.project.tables
        for key in [k for k in self.views if k[0] == "tables"
                    and (k[1] >= len(tables) or getattr(self.views[k], "table", None) is not tables[k[1]])]:
            self._drop_view(key)
        for key in [k for k in self.views if k[0] in ("results", "ngraphs", "nlayouts")]:  # indices may have moved
            self._drop_view(key)
        want, self._select_after = self._select_after or self._where_now(ref), None
        for key, lst in (("results", self.doc.project.analyses), ("ngraphs", self.doc.project.native_graphs),
                         ("nlayouts", self.doc.project.native_layouts)):
            n = len(lst)
            if want and want[0] == key and want[1] >= n:
                want = (key, n - 1) if n else None
        self._fill_navigator(select=want)

    # ---------------------------------------------------- Refract graphs
    def new_graph(self) -> None:
        t = self._analyzed_table()
        if t is None:
            return
        n = len(self.doc.project.native_graphs)
        self._select_after = ("ngraphs", n)
        ng = self.doc.add_native_graph(t, style="")  # the new sheet asks for its type
        if ng is None:
            self._select_after = None
            self.statusBar().showMessage(f"Refract cannot graph {t.kind} tables yet")

    # ------------------------------------------------------- formatting
    def _exec(self, dialog) -> bool:
        """Run a modal dialog (tests replace this to answer it)."""
        return bool(dialog.exec())

    def _shown_native(self):
        """The shown graph view that can be formatted (Refract's graphs and graphs from the file)."""
        v = self.current_view()
        return v if isinstance(v, GraphView) and v.graph is not None and v.graph.family != "pie" else None

    def format_graph_dialog(self, set_index: int | None = None, page: str = "sets") -> bool:
        from .format_graph import FormatGraphDialog

        v = self._shown_native()
        if v is None:
            return False
        d = FormatGraphDialog(v.current_format(), v.graph, v.canvas.lay, set_index, page, self)
        if not self._exec(d):
            return False
        return v.set_format(d.result_format())

    def format_axes_dialog(self, axis: str = "y") -> bool:
        from .format_graph import FormatAxesDialog

        v = self._shown_native()
        if v is None:
            return False
        d = FormatAxesDialog(v.current_format(), v.graph, v.canvas.lay, axis if axis in ("x", "y") else "y", self)
        if not self._exec(d):
            return False
        return v.set_format(d.result_format())

    def format_object(self, kind: str, index: int | None = None) -> bool:
        """Double-click on a graph object: the dialog and page that format it."""
        if kind == "letters":
            return self.letters_dialog()
        if kind in ("x", "y"):
            return self.format_axes_dialog(kind)
        if kind == "set":
            return self.format_graph_dialog(index, "sets")
        return self.format_graph_dialog(None, "graph")

    # ------------------------------------------------- text, colours, magic
    def _graph_view(self):
        v = self.current_view()
        return v if isinstance(v, GraphView) and v.canvas is not None else None

    def _text_controls(self, view) -> None:
        """The Text group follows the selected text object of the shown graph."""
        shown = view is not None and view is self._graph_view()
        state = view.text_state() if shown else None
        on = state is not None
        self._update_text_commands(view if shown else None, state)
        if shown:  # what is chosen on the graph changed
            self._update_arrange(view)
            self._update_clipboard()
        for w in (self.font_box, self.size_box):
            w.setEnabled(on)
        for a in (self.a_bold, self.a_italic, self.a_underline, self.a_bigger, self.a_smaller, self.a_text_color):
            a.setEnabled(on)
        if not on:
            for a in (self.a_bold, self.a_italic, self.a_underline):
                a.setChecked(False)
            return
        self.font_box.setCurrentText(state["family"])
        self.size_box.setCurrentText(f"{state['size']:g}")
        for a, k in ((self.a_bold, "bold"), (self.a_italic, "italic"), (self.a_underline, "underline")):
            a.setChecked(bool(state[k]))

    def _text_style(self, **values) -> bool:
        v = self._graph_view()
        if v is None or v.selected_text() is None:
            return False
        key = v.selected_text()
        if v.canvas.editor is not None:  # the text being typed: what was typed is kept, and typing goes on
            v.canvas.finish_edit(True)
            v._edit_next = key
        done = v.change_text(key, **values)
        v._edit_next = None
        return done

    def _size_chosen(self, text: str) -> None:
        try:
            size = float(text)
        except ValueError:
            return
        if 2 <= size <= 200:
            self._text_style(size=size)

    def _text_size(self, d: int) -> bool:
        v = self._graph_view()
        state = v.text_state() if v is not None else None
        if state is None:
            return False
        steps = [6, 7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 24, 28, 36, 48, 72]
        s = state["size"]
        nxt = next((x for x in steps if x > s + 0.01), s + 2) if d > 0 else \
            next((x for x in reversed(steps) if x < s - 0.01), max(2, s - 1))
        return self._text_style(size=nxt)

    def add_text(self) -> str | None:
        v = self._graph_view()
        return v.add_text() if v is not None else None

    def _choose_tool(self, kind: str) -> None:
        """A drawing tool for the shown graph; choosing it again goes back to selecting."""
        v = self._graph_view()
        if v is None:
            self._tool_changed(None)
            return
        v.set_tool(None if v.tool == kind else kind)

    def _fill_draw_menu(self, m) -> None:
        """Draw (menu bar): text boxes, shapes, lines and lines with text, as Prism's Draw palette."""
        from ..render.shape_kinds import KINDS, LABELLED

        m.addAction(self.a_add_text)
        m.addSection("Shapes")
        for k, (grp, _l) in KINDS.items():
            if grp == "Shapes":
                m.addAction(self.a_tools[k])
        m.addSection("Lines")
        for k, (grp, _l) in KINDS.items():
            if grp == "Lines":
                m.addAction(self.a_tools[k])
        m.addSection("Lines with Text")
        for k in LABELLED:
            m.addAction(self.a_tools[f"{k}:text"])

    def _palette_menu(self):
        """The toolbar's palette: every drawing tool as an icon, in Shapes, Lines and Lines with text."""
        from PySide6.QtWidgets import (
            QGridLayout,
            QLabel,
            QToolButton,
            QVBoxLayout,
            QWidget,
            QWidgetAction,
        )

        from ..render.shape_kinds import KINDS, LABELLED

        menu = QMenu(self)
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(10, 6, 10, 8)
        sections = [("Shapes", [k for k, (g, _l) in KINDS.items() if g == "Shapes"]),
                    ("Lines", [k for k, (g, _l) in KINDS.items() if g == "Lines"]),
                    ("Lines with text", [f"{k}:text" for k in LABELLED])]
        for title, keys in sections:
            lab = QLabel(title)
            lab.setObjectName("muted")
            v.addWidget(lab)
            grid = QGridLayout()
            grid.setSpacing(2)
            for n, k in enumerate(keys):
                b = QToolButton()
                b.setDefaultAction(self.a_tools[k])
                b.setIconSize(QSize(26, 26))
                b.setAutoRaise(True)
                b.setToolButtonStyle(Qt.ToolButtonIconOnly)
                b.clicked.connect(menu.close)
                grid.addWidget(b, n // 6, n % 6)
            v.addLayout(grid)
        act = QWidgetAction(menu)
        act.setDefaultWidget(box)
        menu.addAction(act)
        return menu

    def _tool_changed(self, tool: str | None) -> None:
        for k, a in self.a_tools.items():
            a.setChecked(k == tool)

    def _fill_colors_menu(self) -> None:
        from . import schemes_dialog as SD

        m = self.colors_menu
        look.empty_menu(m)
        v = self._graph_view()
        recent = SD.recent()
        if recent:
            sub = m.addMenu("Recently Used")
            for name in recent:
                SD.scheme_row(sub, name, SD.all_schemes()[name], self.apply_scheme)
        m.addSeparator()
        from ..render import schemes

        for name, colors in schemes.BUILT_IN.items():
            SD.scheme_row(m, name, colors, self.apply_scheme)
        m.addSeparator()
        for pkg, groups in schemes.LIBRARY.items():  # one submenu per package, one level more per group
            pm = m.addMenu(pkg)
            for group, pals in groups.items():
                gm = pm.addMenu(group)
                for pal, colors in pals.items():
                    SD.scheme_row(gm, schemes.library_name(pkg, pal), colors, self.apply_scheme, label=pal)
        yours = m.addMenu("Your Schemes")
        custom = SD.custom()
        for name, colors in custom.items():
            SD.scheme_row(yours, name, colors, self.apply_scheme)
        if custom:
            yours.addSeparator()
        yours.addAction("New Color Scheme…", self.define_scheme)
        yours.addAction("Customize an Existing Scheme…", lambda: self.define_scheme(start=True))
        yours.addAction("Import Colors…", lambda: self.define_scheme(import_file=True))
        if custom:
            ed = yours.addMenu("Edit")
            for name in custom:
                ed.addAction(name, lambda n=name: self.edit_scheme(n))
            dele = yours.addMenu("Delete")
            for name in custom:
                dele.addAction(name, lambda n=name: SD.delete_custom(n))
        m.addSeparator()
        m.addAction("Set the Default Color Scheme…", self.default_scheme_dialog)
        m.addSeparator()
        for label, key in (("Background Color…", "background"), ("Plotting Area Color…", "plot_fill"),
                           ("Axes Color…", "axis_color")):
            m.addAction(label, lambda k=key: self.pick_color(k))
        m.addAction("Reset Background, Plotting Area and Axes", self.reset_colors)
        for a in m.actions():
            a.setEnabled(v is not None or a.text().startswith(("Set the",)) or look.submenu(a) is not None)
            if a.__class__.__name__ == "QWidgetAction" and a.defaultWidget() is not None:
                a.defaultWidget().setEnabled(a.isEnabled())

    def graph_type_dialog(self) -> bool:
        """Change Graph Type (refract.ui.graph_wizard) for the shown Refract graph."""
        from .graph_wizard import run_wizard

        v = self.current_view()
        if not isinstance(v, NativeGraphView):
            return False
        return run_wizard(self, v)

    def _default_graph_format(self, ng) -> dict | None:
        """A new Refract graph's font, and its colours from the default colour scheme."""
        from ..render import schemes
        from . import schemes_dialog as SD

        font = prefs.get("graphs/font")
        own = {"font": font} if font != prefs.OPTIONS["graphs/font"].default else {}
        name = SD.default_scheme()
        if name is None:
            return own or None
        return {**own, "scheme": name, **schemes.for_new(ng.table.kind, ng.style, len(ng.table.datasets),
                                                  SD.all_schemes()[name])}

    def _default_graph_type(self, table) -> tuple[str, str | None, dict]:
        """A new graph's type where it is not asked for: the user's default for the table's kind, else Prism's.
        "": its sheet asks."""
        from ..render import graph_types as GT
        from .graph_wizard import default_choice

        if prefs.get("graphs/ask"):
            return "", None, {}
        style, plot, options = default_choice(table.kind)
        if table.kind == "multivariable":  # kept with the names of another table's variables
            names = [n for n, _numeric in GT.variables(table)]
            lost = {k for k, v in options.items() if k in GT.VARIABLES and names.count(v) != 1}
            if lost & {"x", "y"}:  # both as in a new graph: one alone could be drawn against itself
                lost |= {"x", "y"}
            options = {k: v for k, v in options.items() if k not in lost}
        return style, plot, options

    def apply_scheme(self, name: str) -> bool:
        from ..render import schemes
        from . import schemes_dialog as SD

        v = self._graph_view()
        colors = SD.all_schemes().get(name)
        if v is None or not colors:
            return False
        SD.used(name)
        fmt = schemes.apply(v.current_format(), v.graph, colors)
        fmt["scheme"] = name  # the scheme element colours are chosen from first (refract.ui.color_menu)
        return v.set_format(fmt)

    def define_scheme(self, start: bool = False, import_file: bool = False) -> str | None:
        """A new scheme of the user's (from the shown graph's colours, another
        scheme or a file); applied to the shown graph. Returns its name."""
        from ..render import schemes
        from . import schemes_dialog as SD

        v = self._graph_view()
        d = SD.DefineSchemeDialog(schemes.colors_of(v.graph) if v is not None else [], parent=self)
        if start:
            look.later(d, d.start.showPopup)  # the list of schemes to start from, once shown
        if import_file and not d._import_file():
            return None
        return self._save_scheme(d)

    def edit_scheme(self, name: str) -> str | None:
        from . import schemes_dialog as SD

        colors = SD.custom().get(name)
        if colors is None:
            return None
        return self._save_scheme(SD.DefineSchemeDialog(colors, name, parent=self, editing=name))

    def _save_scheme(self, d) -> str | None:
        from . import schemes_dialog as SD

        if not self._exec(d):
            return None
        name, colors = d.scheme()
        if not colors:
            return None
        SD.rename_custom(d.editing or name, name, colors)
        if self._graph_view() is not None:
            self.apply_scheme(name)
        return name

    def default_scheme_dialog(self) -> None:
        from PySide6.QtWidgets import QInputDialog

        from . import schemes_dialog as SD

        names = ["(none: Prism's defaults)"] + list(SD.all_schemes())
        cur = SD.default_scheme()
        name, ok = QInputDialog.getItem(self, "Default Color Scheme", "New graphs start with:", names,
                                        names.index(cur) if cur in names else 0, False)
        if ok:
            look.set_setting(SD.DEFAULT_KEY, "" if name == names[0] else name)

    def pick_color(self, key: str) -> bool:
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog

        v = self._graph_view()
        if v is None:
            return False
        cur = v.current_format().get(key) or ("#ffffff" if key != "axis_color" else "#000000")
        c = QColorDialog.getColor(QColor(cur), self, "Color")
        if not c.isValid():
            return False
        fmt = dict(v.current_format())
        fmt[key] = c.name()
        return v.set_format(fmt)

    def reset_colors(self) -> bool:
        v = self._graph_view()
        if v is None:
            return False
        fmt = {k: x for k, x in v.current_format().items() if k not in ("background", "plot_fill", "axis_color")}
        return v.set_format(fmt)

    def _magic_examples(self, target_view) -> list[tuple[str, object, dict]]:
        """The project's other graphs that can be drawn, with their styles."""
        from ..render import magic
        from ..render import qt as Q

        out = []
        p = self.doc.project
        copies = self.doc.prism_copy_uids()
        for i, g in enumerate(p.graphs):
            if g.uid in copies or (isinstance(target_view, GraphView) and not isinstance(target_view, NativeGraphView)
                                   and target_view.index == i):
                continue
            try:
                gr = self.doc.prism_graph(i)
            except Exception:  # noqa: BLE001, S112 - graphs Refract cannot draw are not offered
                continue
            if gr.family == "pie":
                continue
            out.append((g.title or "(untitled)", gr, magic.style_of(gr, Q.layout(gr))))
        for ng in p.native_graphs:
            if isinstance(target_view, NativeGraphView) and target_view.ng is ng:
                continue
            try:
                gr = self.doc.native_graph(ng)
            except Exception:  # noqa: BLE001, S112
                continue
            if gr.family == "pie":
                continue
            out.append((ng.title + " (Refract)", gr, magic.style_of(gr, Q.layout(gr))))
        return out

    def magic_dialog(self) -> bool:
        from ..render import magic
        from .magic_dialog import MagicDialog

        v = self._graph_view()
        if v is None or v.graph is None or v.graph.family == "pie":
            return False
        d = MagicDialog(v.graph, v.current_format(), self._magic_examples(v), self)
        if not self._exec(d):
            return False
        style, parts, every = d.choice()
        targets = [v] if not every else [x for x in self._all_graph_views() if x.graph is not None
                                         and x.graph.family == v.graph.family]
        self.doc.undo.beginMacro("Magic")
        try:
            for t in targets:
                t.set_format(magic.match(t.current_format(), t.graph, style, parts))
        finally:
            self.doc.undo.endMacro()
        return True

    def save_style_template(self) -> bool:
        from PySide6.QtWidgets import QInputDialog

        from ..render import magic
        from .magic_dialog import save_template, templates

        v = self._graph_view()
        if v is None or v.graph is None:
            return False
        name, ok = QInputDialog.getText(self, "Save Style Template", "Name of the template:",
                                        text=v.graph.title or "My style")
        if not ok or not name.strip():
            return False
        if name.strip() in templates() and not look.may_replace(self, "another style template", name.strip()):
            return False
        save_template(name.strip(), magic.style_of(v.graph, v.canvas.lay))
        self.statusBar().showMessage(f"Saved the style template \u201c{name.strip()}\u201d (Graph \u25b8 Magic)", 8000)
        return True

    def _all_graph_views(self):
        """A view for every graph of the project (made when missing)."""
        p = self.doc.project
        copies = self.doc.prism_copy_uids()
        for i, g in enumerate(p.graphs):
            if g.uid not in copies:
                v = self._view("graphs", i)
                if isinstance(v, GraphView):
                    yield v
        for i in range(len(p.native_graphs)):
            v = self._view("ngraphs", i)
            if isinstance(v, GraphView):
                yield v

    def copy_graph(self) -> bool:
        """The shown graph on the clipboard as a picture."""
        from PySide6.QtWidgets import QApplication

        from ..render import qt as Q

        v = self.current_view()
        g = getattr(v, "graph", None)
        if g is None or not isinstance(v, GraphView):
            return False
        lay = Q.layout(g)
        dpi = prefs.get("pictures/dpi")
        img = Q.to_image(g, dpi / 72, lay=lay, margins=Q.overflow(g, lay),  # with objects beyond the graph's box
                         clear=prefs.get("pictures/clear"))
        QApplication.clipboard().setImage(at_dpi(img, dpi))
        self.statusBar().showMessage("Graph copied as a picture", 5000)
        return True

    def print_sheet(self) -> bool:
        """Print the shown sheet (refract.ui.printing)."""
        from . import printing

        return printing.run(self, self.current_view())

    def _native_changed(self, ng) -> None:
        for ref, view in list(self.views.items()):
            if ref[0] == "ngraphs" and view.ng is ng:
                self._invalidate(ref)
        self._refresh_layouts()

    def _prism_graph_changed(self, index: int) -> None:
        self._invalidate(("graphs", index))
        self._refresh_layouts()

    def _refresh_layouts(self) -> None:
        for ref in list(self.views):
            if ref[0] in ("layouts", "nlayouts"):
                self._invalidate(ref)

    def _refresh_native(self, table) -> None:
        for ref, view in list(self.views.items()):
            if ref[0] == "ngraphs" and (table is None or view.ng.table is table):
                self._invalidate(ref)
        self._refresh_layouts()

    # ------------------------------------------------------------ layouts
    def new_layout(self) -> None:
        """A Refract layout, with the shown graph on it when one is shown."""
        if self.doc is None:
            return
        v = self.current_view()
        refs = []
        if isinstance(v, NativeGraphView):
            refs = [f"refract:{v.ng.uid}"]
        elif isinstance(v, GraphView) and v.index >= 0 and self.doc.project.graphs[v.index].uid:
            refs = [f"prism:{self.doc.project.graphs[v.index].uid}"]
        self._select_after = ("nlayouts", len(self.doc.project.native_layouts))
        self.doc.add_layout(refs=refs)

    def edit_layout(self) -> None:
        """The shown Prism layout as an editable Refract layout beside it."""
        v = self.current_view()
        if isinstance(v, PrismLayoutView):
            self.copy_prism_layout(v.index)

    def copy_prism_layout(self, index: int) -> None:
        self._select_after = ("nlayouts", len(self.doc.project.native_layouts))
        self.doc.copy_prism_layout(index)

    def _analysis_changed(self, a) -> None:
        src = self.doc.source_of(a) if self.doc is not None else None
        self._refresh_native(src[0] if src else None)
        for ref in list(self.views):  # the file's graphs: of its results, or with letters, a table or a text of them
            if self.doc is not None and ref[0] == "graphs":
                self._invalidate(ref)

    def _table_edited(self, table) -> None:
        from ..render import from_prism

        self._refresh_native(table)
        self._retitle()
        for ref in list(self.views):
            if ref[0] == "graphs" and any(t is table for t in from_prism.source_tables(
                    self.doc.project, ref[1], self.doc.archive)):
                self._invalidate(ref)

    def _retitle(self) -> None:
        """A renamed table's name in the side bar, its family and the bottom bar."""
        titles = {("tables", i): t.title or "(untitled)" for i, t in enumerate(self.doc.project.tables)}
        old = [it for it in self.sheet_items() if it.text(0) != titles.get(tuple(it.data(0, ROLE)), it.text(0))]
        for it in old:
            it.setText(0, titles[tuple(it.data(0, ROLE))])
            it.setToolTip(0, it.text(0))
        ref = self._current_ref()
        if old:
            self._families = None
            self._show_family()
            if ref is not None and self._gallery is None:
                kind = look.SHEET_ICONS[ref[0]]
                self.bottom.show_sheet(kind, dict(self._sections())[dict(SECTIONS)[kind]], ref)

    def _file_job(self, message, operation):
        if self._busy:
            raise RuntimeError("A file operation is already running")
        self._busy = True
        try:
            return run_file_job(self, message, operation)
        finally:
            self._busy = False
            if (view := self.current_view()) is not None:
                self._update_actions(view)  # enabling the window enabled every menu in it
            if self._pending_files:
                look.later(self, self._open_pending)

    def _open_pending(self):
        if not self._busy and self._pending_files:
            self.open_request(self._pending_files.pop(0))
            if self._pending_files:
                look.later(self, self._open_pending)

    def maybe_save(self) -> bool:
        """True when it is fine to drop the current document."""
        if self._busy:
            return False
        self.settle()
        if self.doc is None or not self.doc.modified:
            return True
        r = QMessageBox.question(self, APP_NAME, f"Save changes to {self.doc.name}?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        if r == QMessageBox.Save:
            return self.save()
        return r == QMessageBox.Discard

    def open_path(self, path: str) -> None:
        gui_thread = self.thread()

        def load():
            doc = Document.open(path)
            doc.moveToThread(gui_thread)  # includes its child undo stack
            return doc

        self.set_document(self._file_job("Opening project…", load))
        look.add_recent(path)
        prefs.used("files/projects", os.path.dirname(os.path.abspath(path)))

    def open_recent(self, path: str) -> None:
        if not self.maybe_save():
            return
        try:
            self.open_path(path)
        except Exception as e:  # noqa: BLE001 - show any reading failure
            QMessageBox.warning(self, APP_NAME, f"Cannot open {os.path.basename(path)}:\n{e}")

    def close_document(self) -> None:
        if self.maybe_save():
            self.set_document(None)

    def _fill_recent(self, menu=None) -> None:
        menu = menu if isinstance(menu, QMenu) else self.recent_menu
        menu.clear()
        files = look.recent_files()
        for f in files:
            a = menu.addAction(os.path.basename(f))
            a.setData(f)
            a.setToolTip(f)
            a.triggered.connect(self._recent_chosen)
        if not files:
            menu.addAction("(none)").setEnabled(False)

    def _recent_chosen(self) -> None:
        a = self.sender()
        if a is not None:
            self.open_recent(a.data())

    def _fill_table_menu(self, grid) -> None:
        self.table_menu.clear()
        if grid is None:
            self.table_menu.addAction("(no data table shown)").setEnabled(False)
            return
        from .grid import GROUPS

        for group in GROUPS:
            for k in group:
                self.table_menu.addAction(grid.actions_[k])
            self.table_menu.addSeparator()
        self.table_menu.addAction(self.a_rename_table)
        self.table_menu.addAction(self.a_export_scripts)

    def open_request(self, path: str) -> None:
        """A file the system asks to open (Finder "Open With", a document dropped
        on the Dock icon, Windows "Open with"; refract.ui.app)."""
        if self._busy:
            self._pending_files.append(path)
            return
        if self.doc is not None and self.doc.path and os.path.abspath(self.doc.path) == os.path.abspath(path):
            self.raise_()
            return
        self.open_recent(path)

    def show_about(self) -> None:
        from .. import about

        box = QMessageBox(self)
        box.setWindowTitle(f"About {APP_NAME}")
        box.setText(f"<b>{APP_NAME}</b> {about.VERSION}<br>{about.SUMMARY}")
        box.setInformativeText(about.NOTICE
                               + f"<br><br>{about.COPYRIGHT}. License: {about.LICENSE}. "
                               + about.LICENSE_NOTICE + " " + about.SOURCE_NOTE
                               + "<br><br>Includes: "
                               + ", ".join(f"{n} ({lic})" for n, lic in about.COMPONENTS))
        box.setIconPixmap(look.app_icon().pixmap(64, 64))
        box.exec()

    def show_guide(self) -> None:
        from . import help_view

        help_view.show(self)

    def open_dialog(self) -> None:
        if not self.maybe_save():
            return
        path, _ = QFileDialog.getOpenFileName(self, "Open", prefs.folder("files/projects"), OPEN_FILTER)
        if path:
            try:
                self.open_path(path)
            except Exception as e:  # noqa: BLE001 - show any reading failure
                QMessageBox.warning(self, APP_NAME, f"Cannot open {os.path.basename(path)}:\n{e}")

    # ---------------------------------------------------------- new tables
    def new_table(self, table) -> None:
        """Add the table to the open project (or a new one) and show it."""
        if self.doc is None:
            self.set_document(Document.new())
        tables = self.doc.project.tables
        self._select_after = ("tables", max((i for i, t in enumerate(tables) if not t.is_result), default=-1) + 1)
        self.doc.add_table(table, graph_style=self.new_graph_style)  # "": its graph sheet asks how to graph it
        self.statusBar().showMessage(f"Added {table.title}")

    def generate_curve(self) -> None:
        """New XY tables of a curve computed from an equation, each with its graph (a line)."""
        from .generate import CurveDialog

        d = CurveDialog(parent=self)
        if d.exec():
            self._add_made(d.tables(), "xy_line")

    def simulate_data(self) -> None:
        from .generate import SimulateDialog

        d = SimulateDialog(parent=self)
        if d.exec():
            self._add_made(d.tables(), None if prefs.get("graphs/ask") else "")  # Prism's type, or the user's own

    def _add_made(self, tables, graph_style: str | None) -> None:
        if self.doc is None:
            self.set_document(Document.new())
        n = max((i for i, t in enumerate(self.doc.project.tables) if not t.is_result), default=-1) + 1
        self.doc.undo.beginMacro(f"New table: {tables[0].title}")
        for t in tables:
            self._select_after = ("tables", n)
            self.doc.add_table(t, graph_style=graph_style)
        self.doc.undo.endMacro()
        self.statusBar().showMessage(f"Added {', '.join(t.title for t in tables)}")

    def new_table_dialog(self) -> None:
        title = self.doc.next_table_title() if self.doc is not None else "Data 1"
        d = NewTableDialog(title, self, new_project=self.doc is None)
        if d.exec():
            self.new_table(d.table())
        elif d.opened:
            self.open_dialog()

    def new_project(self, table) -> None:
        self.set_document(Document.new())
        self.new_table(table)

    def new_project_dialog(self) -> None:
        if not self.maybe_save():
            return
        d = NewTableDialog("Data 1", self, new_project=True)
        if d.exec():
            self.new_project(d.table())
        elif d.opened:
            self.open_dialog()

    def save(self) -> bool:
        if self.doc is None:
            return False
        self.settle()
        if self.doc.path is None:
            return self.save_as_dialog()
        if not self.doc.can_save():
            QMessageBox.information(self, APP_NAME, "Saving is supported for .prism and .pzfx files.")
            return False
        if self.doc.is_pzfx and self.doc.path.lower().endswith(".pzfx") and self.doc.pzfx_blockers():
            return self._offer_prism(PzfxUnsupported("; ".join(self.doc.pzfx_blockers())))
        return self._save_to(None)

    def _save_to(self, path: str | None) -> bool:
        if self._busy:
            return False
        try:
            touched = self.doc.save(path, run=lambda fn: self._file_job("Saving project…", fn))
        except PzfxUnsupported as e:
            return self._offer_prism(e)
        except Exception as e:  # noqa: BLE001
            QMessageBox.warning(self, APP_NAME, f"Saving failed:\n{e}")
            return False
        self._saved_message(touched)
        if path:
            look.add_recent(path)
            prefs.used("files/projects", os.path.dirname(os.path.abspath(path)))
            self._refresh_native(None)  # texts linked to the project's name
        self._update_title()
        return True

    def _offer_prism(self, why: Exception) -> bool:
        """A .pzfx file cannot hold this edit: offer Save As .prism."""
        r = QMessageBox.question(
            self, APP_NAME,
            f"{self.doc.name} can't hold this as a .pzfx file:\n{why}\n\nSave a .prism copy instead?",
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Save)
        return r == QMessageBox.StandardButton.Save and self.save_as_dialog(prism_only=True)

    def _saved_message(self, touched: list[str]) -> None:
        written = sum(1 for g in self.doc.project.native_graphs if g.prism_uid)
        msg = f"Saved {self.doc.name} ({len(touched)} entries rewritten"
        msg += f"; {written} Refract graph(s) also written as Prism graphs)" if written else ")"
        if self.doc.last_report:
            msg += f" — {len(self.doc.last_report)} note(s) for Prism: File ▸ Prism Compatibility Report"
        self.statusBar().showMessage(msg, 15000)

    def report_text(self) -> str:
        if self.doc is None or not self.doc.last_report:
            return "Everything in the last save is shown in Prism as in Refract (or nothing was saved yet)."
        return "What Prism will show differently from Refract:\n\n" + "\n".join(f"• {r}" for r in self.doc.last_report)

    def show_report(self) -> None:
        QMessageBox.information(self, "Prism Compatibility Report", self.report_text())

    def save_as_dialog(self, prism_only: bool = False) -> bool:
        if self.doc is None or not self.doc.can_save():
            return False if self.doc is None else self.save()
        self.settle()
        if self.doc.is_pzfx and not prism_only and self.doc.pzfx_blockers():  # a .pzfx copy could not hold them either
            prism_only = True
        base = os.path.splitext(self.doc.path)[0] if self.doc.path else ""
        if self.doc.is_pzfx and not prism_only:
            filters = f"{PZFX_FILTER};;{PRISM_FILTER}"
            start = base + ".pzfx" if base else ""
        else:
            filters, start = PRISM_FILTER, (base + ".prism" if base else "")
        path, chosen = QFileDialog.getSaveFileName(self, "Save As", start or prefs.folder("files/projects"), filters)
        if not path:
            return False
        ext = ".pzfx" if chosen == PZFX_FILTER else ".prism"
        if not path.lower().endswith((".prism", ".pzfx")):
            path += ext
        if self.doc.is_pzfx and path.lower().endswith(".prism") and not self.confirm_convert():
            return False
        return self._save_to(path)

    def confirm_convert(self) -> bool:
        """Before a .pzfx document is saved as .prism: say what stays behind."""
        loss = self.doc.convert_loss()
        if not loss:
            return True
        text = ("The .prism file will hold the data tables, the info sheet and what you made in Refract. "
                "Not carried over:\n\n" + "\n".join(f"• {x}" for x in loss)
                + f"\n\n{self.doc.name} itself is not changed.")
        r = QMessageBox.question(self, "Save As .prism", text,
                                 QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Cancel,
                                 QMessageBox.StandardButton.Save)
        return r == QMessageBox.StandardButton.Save

    def export_dialog(self) -> None:
        v = self.current_view()
        if not hasattr(v, "export") or getattr(v, "graph", None) is None:
            return
        name = v.nl.title if isinstance(v, NativeLayoutView) else (
            self.doc.project.layouts[v.index].title if isinstance(v, PrismLayoutView) else v.graph.title)
        first = prefs.get("pictures/format")
        kinds = {"pdf": "PDF (*.pdf)", "svg": "SVG (*.svg)", "png": f"PNG, {prefs.get('pictures/dpi')} dpi (*.png)"}
        start = os.path.join(prefs.folder("files/exports"), f"{(name or 'graph').replace('/', '-')}.{first}")
        path, kind = QFileDialog.getSaveFileName(self, "Export", start, ";;".join(kinds.values()), kinds[first])
        if not path:
            return
        if not path.lower().endswith((".pdf", ".svg", ".png", ".tif", ".tiff", ".jpg", ".jpeg", ".bmp")):
            path += next((e for e in (".svg", ".png") if e in kind), ".pdf")  # the format chosen in the dialog
            if os.path.exists(path) and QMessageBox.question(
                    self, "Export", f"{os.path.basename(path)} already exists. Replace it?") \
                    != QMessageBox.StandardButton.Yes:
                return
        try:
            v.export(path)
        except OSError as e:
            QMessageBox.warning(self, "Export", f"The file was not written:\n{e}")
            return
        prefs.used("files/exports", os.path.dirname(os.path.abspath(path)))
        self.statusBar().showMessage(f"Exported {os.path.basename(path)}")

    def export_scripts_dialog(self, out_dir: str | None = None) -> None:
        """The shown data table as CSV with scripts that reproduce its analyses
        and graphs outside the app (refract.export_scripts)."""
        from .. import export_scripts
        from ..reproduce import slug

        table = self._analyzed_table()
        if table is None:
            return
        if out_dir is None:
            out_dir = QFileDialog.getExistingDirectory(self, f"Export \u201c{table.title}\u201d with Scripts into",
                                                       prefs.folder("files/exports"))
            if not out_dir:
                return
            prefs.used("files/exports", out_dir)
            folder = os.path.join(out_dir, slug(table.title, "table"))
            if os.path.exists(folder) and QMessageBox.question(
                    self, "Export Table with Scripts",
                    f"{folder} already exists. Replace the files the export writes there?") \
                    != QMessageBox.StandardButton.Yes:
                return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            r = export_scripts.export_document_table(self.doc, table, out_dir)
        except OSError as e:
            QGuiApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Export Table with Scripts", f"Could not write the files:\n{e}")
            return
        QGuiApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"Exported {os.path.basename(r.folder)}")
        if self.isVisible():
            text = (f"Wrote {r.folder}:\n\nthe table as CSV, {len(r.analyses)} "
                    f"analys{'is' if len(r.analyses) == 1 else 'es'} (analyses.py) and {len(r.graphs)} "
                    f"graph{'' if len(r.graphs) == 1 else 's'} (graphs.py). README.txt says how to run them.")
            if r.skipped:
                text += "\n\nNot reproduced:\n" + "\n".join(f"\u2022 {s}" for s in r.skipped)
            QMessageBox.information(self, "Export Table with Scripts", text)
        self.last_export = r

    def closeEvent(self, e) -> None:
        if self.maybe_save():
            if prefs.get("view/window") == "last":
                look.set_setting("window/geometry", self.saveGeometry())
            e.accept()
        else:
            e.ignore()
