"""Settings, the theme's buttons, the toolbar arranged by the user and the window's first size (docs/ui-spec.md §8)."""

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

from refract.model import templates as T
from refract.render import qt
from refract.ui import look, prefs
from refract.ui import settings_dialog as S


@pytest.fixture(autouse=True)
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("REFRACT_SETTINGS", str(tmp_path / "refract.ini"))
    monkeypatch.delenv("REFRACT_THEME", raising=False)
    yield qt.ensure_app()
    look.use_theme("system")


@pytest.fixture
def another():
    """Makes main windows. Each is deleted as Qt deletes one: PySide 6.8 (the Linux packages) can crash later on when
    Python drops a main window that is no longer named, which the app never does."""
    from refract.ui.main_window import MainWindow

    made = []

    def make():
        made.append(MainWindow())
        made[-1].new_graph_style = "default"
        return made[-1]

    yield make
    for w in made:
        if w.doc is not None:
            w.doc.undo.setClean()
        w.close()
        w.deleteLater()


@pytest.fixture
def w(another):
    return another()


def choose(w, change):
    """Open Settings, change something, click OK."""
    def run(d):
        change(d)
        d.accept()
        return d.result() == QDialog.Accepted

    w._exec = run
    assert w.show_settings()


def setter(name, value):
    return lambda d: d.fields[name][2](value)


# ----------------------------------------------------------------- options
def test_every_option_is_read_back_from_the_file():
    other = {"view/theme": "dark", "view/window": "last", "view/zoom": "fit", "view/units": "cm",
             "toolbar/layout": {"off": ["Help"]}, "files/projects": "/a b", "files/exports": "/c",
             "pictures/format": "png", "pictures/dpi": 600, "pictures/clear": True, "print/header": True,
             "print/grid": True, "graphs/font": "Verdana", "graphs/ask": False, "analysis/digits": 6,
             "analysis/p_style": "P_VALUE_STYLE_APA", "analysis/p_digits": 9}
    assert set(other) == set(prefs.OPTIONS)
    for name, v in other.items():
        assert prefs.get(name) == prefs.OPTIONS[name].default
        prefs.put(name, v)
        assert prefs.get(name) == v and type(prefs.get(name)) is type(v)
        prefs.put(name, prefs.OPTIONS[name].default)
        assert look.setting(name) is None  # a default is not stored


@pytest.mark.parametrize(("name", "bad"), [("view/theme", "blue"), ("pictures/dpi", "many"), ("pictures/dpi", 9),
                                           ("analysis/digits", 99), ("toolbar/layout", "{"), ("toolbar/layout", "[1]")])
def test_a_stored_value_that_means_nothing_is_the_default(name, bad):
    look.set_setting(name, bad)
    assert prefs.get(name) == prefs.OPTIONS[name].default


def test_the_dialog_shows_and_keeps_every_option(w):
    d = S.SettingsDialog(w)
    assert set(d.fields) | {"toolbar/layout"} == set(prefs.OPTIONS)
    assert {n: read() for n, (_w, read, _s) in d.fields.items()} == {
        n: o.default for n, o in prefs.OPTIONS.items() if n != "toolbar/layout"}
    d.accept()
    assert d.changed == set() and all(look.setting(n) is None for n in prefs.OPTIONS)
    prefs.put("pictures/dpi", 450)  # not in the list: kept all the same
    d = S.SettingsDialog(w)
    d.accept()
    assert prefs.get("pictures/dpi") == 450


def test_restore_defaults_is_for_the_page_shown(w):
    prefs.put("view/units", "cm")
    prefs.put("print/grid", True)
    d = S.SettingsDialog(w, S.GENERAL)
    d.restore_page()
    d.accept()
    assert prefs.get("view/units") == "in" and prefs.get("print/grid") is True


# ------------------------------------------------------------------- theme
def test_theme_button_and_follow_button(w, app):
    system = look.is_dark()
    w.a_theme.trigger()
    assert look.is_dark() is not system and prefs.get("view/theme") == ("light" if system else "dark")
    assert not w.a_theme_system.isChecked() and look.colors()["panel"] in w.styleSheet()
    w.a_theme_system.trigger()
    assert look.is_dark() is system and prefs.get("view/theme") == "system" and w.a_theme_system.isChecked()
    w.a_theme_system.trigger()  # off: stays as it is
    assert look.is_dark() is system and prefs.get("view/theme") == ("dark" if system else "light")
    w.a_dark.trigger()
    w.a_dark.trigger()  # chosen again: still chosen
    assert w.a_dark.isChecked() and not w.a_light.isChecked() and look.is_dark()


def test_chosen_theme_is_there_at_the_next_start(w, another):
    w.a_dark.trigger()
    look.use_theme("system")
    w2 = another()
    assert look.is_dark() and look.DARK["panel"] in w2.styleSheet() and w2.a_dark.isChecked()


def test_a_forced_theme_goes_first(w, monkeypatch):
    monkeypatch.setenv("REFRACT_THEME", "light")
    w.set_theme("dark")
    assert not look.is_dark() and not w.a_theme.isEnabled()


def _ink(icon):
    img = icon.pixmap(26, 26).toImage()
    return [img.pixelColor(x, y).lightness() for x in range(img.width()) for y in range(img.height())
            if img.pixelColor(x, y).alpha() > 100]


def test_icons_and_results_take_the_new_theme(w):
    w.a_dark.trigger()
    w.new_project(T.make("column", "D", sample=True))
    w.analyze(w.doc.project.tables[0], "one_way", {}, None)
    v = w.current_view()
    assert min(_ink(w.a_line.icon())) > 128 and look.DARK["muted"] in v.info.text()
    w.a_theme.trigger()
    assert max(_ink(w.a_line.icon())) < 128  # was drawn once, and could not be seen on the light bar
    assert look.LIGHT["muted"] in w.current_view().info.text()


# ----------------------------------------------------------------- toolbar
def test_groups_and_commands_of_the_toolbar(w):
    rb = w.ribbon
    own = list(rb.shown)
    w.show_group("View", True)
    w.show_group("Arrange", False)
    assert rb.shown == [t for t in own if t != "Arrange"] + ["View"]
    assert rb.groups["Arrange"].isHidden() and not rb.groups["View"].isHidden()
    w.show_group("View", False)
    w.show_group("Arrange", True)
    assert rb.shown == own and look.setting("toolbar/layout") is None
    page = S.ToolbarPage(rb)
    top = page.tree.topLevelItem(0)
    assert top.text(0) == "File" and top.checkState(0) == Qt.Checked
    top.child(0).setCheckState(0, Qt.Unchecked)
    assert page.layout_chosen() == {"without": ["a_new"]} and top.checkState(0) == Qt.PartiallyChecked
    for k in range(top.childCount()):
        top.child(k).setCheckState(0, Qt.Unchecked)
    assert page.layout_chosen() == {"off": ["File"]}
    page.tree.setCurrentItem(page.tree.topLevelItem(1))
    page.move_group(1)
    assert page.layout_chosen()["order"][:3] == ["File", "Undo", "Sheet"]
    page.preview()
    assert rb.shown[:2] == ["Undo", "Sheet"]


def test_the_toolbar_page_goes_back_on_cancel_and_stays_on_ok(w, another):
    own = list(w.ribbon.shown)
    d = S.SettingsDialog(w, S.TOOLBAR)
    d.toolbar.tree.topLevelItem(0).setCheckState(0, Qt.Unchecked)
    d.toolbar.preview()
    assert w.ribbon.shown == own[1:]
    d.reject()
    assert w.ribbon.shown == own
    choose(w, lambda d: d.toolbar.tree.topLevelItem(0).setCheckState(0, Qt.Unchecked))
    w2 = another()
    assert w.ribbon.shown == w2.ribbon.shown == own[1:]


def test_a_layout_of_another_version(w):
    rb = w.ribbon
    order, shown, without = rb.plan({"order": ["Help", "Gone", "File", "Help"], "off": ["Sheet", 3],
                                     "without": ["a_gone", "a_cut"], "on": "View"})
    assert sorted(order) == sorted(rb.groups) and order.index("Sheet") == order.index("File") + 1
    assert "Sheet" not in shown and "View" not in shown and without == {"a_cut"}
    w.ribbon.arrange({"order": None, "off": 5})
    assert w.ribbon.shown == [t for t in rb.groups if t != "View"]


def test_every_command_has_a_name_of_its_own(w):
    keys = [k for g in w.ribbon.groups.values() for k in g.commands]
    assert all(keys) and len(keys) == len(set(keys))
    assert all(S.command_name(x) for g in w.ribbon.groups.values() for x in g.commands.values())


def test_right_click_menu_of_the_toolbar(w):
    m = w.createPopupMenu()
    names = [a.text() for a in m.actions() if a.text()]
    assert names == [*w.ribbon.groups, "Customize Toolbar…"]
    next(a for a in m.actions() if a.text() == "Help").trigger()
    assert "Help" not in w.ribbon.shown


def test_first_window_shows_the_toolbar_on_one_line(w, app):
    w.show()
    app.processEvents()
    flow = w.ribbon.host.flow
    assert w.width() == w.start_width()
    assert flow.heightForWidth(w.ribbon.host.width()) == flow.heightForWidth(9000)
    assert w.ribbon.one_line() == w.width()  # and no wider than that
    assert w.height() == 860  # the toolbar's first guess of its rows does not make the window taller
    need = w.ribbon.one_line()
    w.show_group("View", True)
    assert w.ribbon.one_line() > need and flow.heightForWidth(w.ribbon.host.width()) > flow.heightForWidth(9000)


def test_window_as_it_was(w, app, another):
    prefs.put("view/window", "last")
    w.show()
    w.resize(700, 600)
    app.processEvents()
    w.close()
    w2 = another()
    w2.open_on_screen()
    assert w2.height() == 600 and w2.width() < w2.start_width()  # (the test screen is 800 px wide)
    prefs.put("view/window", "toolbar")
    w2.open_on_screen()
    room = w2.screen().availableSize()
    assert w2.width() == min(w2.start_width(), room.width()) and w2.height() <= room.height()


# ------------------------------------------------- graphs, files, analyses
def test_new_graphs(w):
    import json

    from refract.ui import graph_wizard as GW

    look.set_setting(GW.DEFAULT_KEY, json.dumps({"column": {"style": "col_scatter_bar", "error": "mean_sem",
                                                            "options": {}}}))
    want = ("col_scatter_bar", "mean_sem", {})

    def change(d):
        d.fields["graphs/font"][2]("Verdana")
        d.fields["graphs/ask"][2](False)
        d.scheme.setCurrentIndex(d.scheme.findData("Viridis"))

    choose(w, change)
    w.new_graph_style = ""
    w.new_project(T.make("column", "D", sample=True))
    ng = w.doc.project.native_graphs[0]
    assert (ng.style, ng.error, ng.options) == (want[0], want[1] or "", want[2])
    assert ng.format["font"] == "Verdana" and ng.format["scheme"] == "Viridis"
    w.show_sheet(("ngraphs", 0))
    assert w.current_view().graph.font == "Verdana"
    choose(w, lambda d: (d.tabs.setCurrentIndex(S.GRAPHS), d.restore_page()))
    assert GW.user_defaults() == {} and look.setting("colors/default") in ("", None)
    w.show_sheet(("tables", 0))
    w.new_graph()
    ng = w.doc.project.native_graphs[1]
    assert ng.style == "" and not ng.format  # asks again


def test_new_analyses_write_numbers_as_chosen(w):
    from refract.stats import catalog
    from refract.ui.analyze import ParametersDialog, parameters_dialog

    w.new_project(T.make("column", "D", sample=True))
    t = w.doc.project.tables[0]
    w.analyze(t, "one_way", ParametersDialog(catalog.by_key("one_way"), t, [0, 1, 2]).values())
    before = w.doc.project.analyses[0]
    choose(w, lambda d: (setter("analysis/digits", 6)(d), setter("analysis/p_style", "P_VALUE_STYLE_APA")(d)))
    v = ParametersDialog(catalog.by_key("one_way"), t, [0, 1, 2]).values()
    assert (v["digits"], v["p_style"]) == (6, "P_VALUE_STYLE_APA")
    w.analyze(t, "one_way", v)
    out = w.doc.project.analyses[1].parameters["content"]["output"]
    assert out["significantDigitCount"] == 6 and out["pValueStyle"]["type"] == "P_VALUE_STYLE_APA"
    v = parameters_dialog(w.doc, before).values()  # one there already keeps its own
    assert (v["digits"], v["p_style"]) == (4, "P_VALUE_STYLE_GP")


def test_pictures(w, tmp_path, monkeypatch):
    w.new_project(T.make("column", "A/B", sample=True))
    w.show_sheet(("ngraphs", 0))
    w.copy_graph()
    small = QApplication.clipboard().image()
    choose(w, lambda d: (setter("pictures/dpi", 600)(d), setter("pictures/clear", True)(d),
                         setter("pictures/format", "png")(d), setter("files/exports", str(tmp_path))(d)))
    w.copy_graph()
    img = QApplication.clipboard().image()
    assert abs(img.width() - 2 * small.width()) <= 2
    assert small.pixelColor(1, 1).alpha() == 255 and img.pixelColor(1, 1).alpha() == 0
    asked = []

    def ask(_parent, _title, start, filters, chosen):
        asked.append((start, filters, chosen))
        return start, chosen

    monkeypatch.setattr(QFileDialog, "getSaveFileName", ask)
    w.export_dialog()
    start, filters, chosen = asked[0]
    assert start == os.path.join(str(tmp_path), "A-B.png") and chosen == "PNG, 600 dpi (*.png)" and chosen in filters
    from PySide6.QtGui import QImage

    png = QImage(start)
    assert png.width() == img.width() and png.pixelColor(1, 1).alpha() == 0
    w.current_view().export(str(tmp_path / "g.jpg"))  # has no transparency: on white
    assert QImage(str(tmp_path / "g.jpg")).pixelColor(1, 1).lightness() > 250
    w.new_layout()
    w.current_view().add_graph(w.doc.graph_refs()[0][0])
    w.current_view().export(str(tmp_path / "l.png"))
    page = QImage(str(tmp_path / "l.png"))
    assert page.width() == round(w.current_view().nl.width / 72 * 600) and page.pixelColor(1, 1).alpha() == 0


def test_a_folder_that_is_gone_is_not_used(tmp_path):
    prefs.put("files/projects", str(tmp_path))
    assert prefs.folder("files/projects") == str(tmp_path)
    prefs.put("files/projects", str(tmp_path / "gone"))
    documents = prefs.folder("files/projects")
    assert documents and "gone" not in documents
    prefs.used("files/projects", str(tmp_path))  # the last one used
    assert prefs.folder("files/projects") == str(tmp_path) and prefs.folder("files/exports") == documents


def test_the_dialogs_start_in_the_last_folder_used(w, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda _p, _t, start, _f: (asked.append(start), ("", ""))[1])
    monkeypatch.setattr(QFileDialog, "getSaveFileName",
                        lambda _p, _t, start, _f, chosen=None: (asked.append(start), (start, chosen))[1])
    monkeypatch.setattr(prefs.QStandardPaths, "writableLocation", staticmethod(lambda _w: str(tmp_path)))
    (tmp_path / "projects").mkdir()
    (tmp_path / "pictures").mkdir()
    w.new_project(T.make("column", "D", sample=True))
    assert w._save_to(str(tmp_path / "projects" / "a.prism"))
    w.open_dialog()
    assert asked[-1] == str(tmp_path / "projects")
    w.show_sheet(("ngraphs", 0))
    prefs.put("files/exports", str(tmp_path / "pictures"))
    w.export_dialog()
    prefs.put("files/exports", "")
    w.export_dialog()
    assert os.path.dirname(asked[-1]) == str(tmp_path / "pictures")


def test_lengths(w):
    from refract.ui.arrange_commands import SizeDialog
    from refract.ui.format_graph import FormatGraphDialog

    w.new_project(T.make("column", "D", sample=True))
    w.show_sheet(("ngraphs", 0))
    v = w.current_view()
    assert " in on a 8.5 × 11 in page" in v.status
    choose(w, setter("view/units", "cm"))
    assert " cm on a 21.59 × 27.94 cm page" in w.current_view().status
    assert "21.59 × 27.94 cm" in w.bottom.info.text()
    d = SizeDialog(2.0, 3.0)
    assert d.w.text() == "5.08 cm" and d.size_chosen() == (2.0, 3.0)
    d.w.setValue(10.16)
    assert d.size_chosen() == pytest.approx((4.0, 6.0), abs=0.01)
    v = w.current_view()
    f = FormatGraphDialog(v.current_format(), v.graph, v.canvas.lay)
    assert f.width_.suffix() == " cm" and not {"width", "height"} & set(f.result_format())
    f.width_.setValue(7.62)
    assert f.result_format()["width"] == pytest.approx(3.0)


def test_zoom_of_the_next_sheet(w):
    w.new_project(T.make("column", "A", sample=True))
    w.new_table(T.make("column", "B", sample=True))
    w.resize(1300, 800)
    w.show()

    def show(i, k=None):
        w.show_sheet(("ngraphs", i))
        if k is not None:
            w.current_view().set_zoom(k)
        return w.current_view().zoom

    show(0, 2.0)
    assert show(1) is None and show(0) == 2.0  # each its own
    prefs.put("view/zoom", "same")
    w.show_sheet(("tables", 0))
    assert show(1) == 2.0
    show(1, 0.5)
    assert show(0) == 0.5
    prefs.put("view/zoom", "fit")
    assert show(1) is None and show(0) is None


def test_printed_header_and_grid(w, tmp_path):
    from PySide6.QtPrintSupport import QPrinter

    from refract.ui import printing

    w.new_project(T.make("column", "D", sample=True))
    w.show_sheet(("tables", 0))
    words = printing.header_words(w)
    assert "D" in words.split("   \u00b7   ")[1:2]

    def printed(name, header):
        p = QPrinter()
        p.setOutputFormat(QPrinter.PdfFormat)
        p.setOutputFileName(str(tmp_path / name))
        assert printing.print_view(w.current_view(), p, header) == 1
        return pypdfium2.PdfDocument(str(tmp_path / name))[0]

    pypdfium2 = pytest.importorskip("pypdfium2")

    def drawn(name, header=""):  # (not the PDF's text: on Windows Qt draws the letters as shapes)
        return len(list(printed(name, header).get_objects()))

    plain = drawn("a.pdf")
    assert drawn("b.pdf", "My project") > plain > 0
    prefs.put("print/grid", True)
    assert drawn("c.pdf") > plain


def test_printed_grid_leaves_headings_open():
    """No line across a heading that runs over the empty cells beside it."""
    from PySide6.QtGui import QImage, QPainter

    from refract.ui import printing

    b = printing.Block("T", [100.0, 100.0], [], [["A heading longer than its column", ""], ["a", "1"]], 0, {0}, {0})
    prefs.put("print/grid", True)
    img = QImage(220, 80, QImage.Format_RGB32)
    img.fill(0xFFFFFFFF)
    p = QPainter(img)
    printing._table_page(b, [0, 1], range(2), "T")(p, 210, 80)
    p.end()

    def line(x, row):  # drawn all the way down the row
        ys = range(int(printing.TITLE + row * printing.ROW) + 2, int(printing.TITLE + (row + 1) * printing.ROW) - 2)
        return any(all(img.pixelColor(x + d, y).lightness() < 250 for y in ys) for d in (-1, 0))

    assert not line(100, 0) and line(100, 1) and line(200, 0) and line(200, 1)


def test_printing_pages_beyond_the_last(w, tmp_path):
    from PySide6.QtPrintSupport import QPrinter

    from refract.ui import printing

    w.new_project(T.make("column", "D", sample=True))
    w.show_sheet(("tables", 0))
    p = QPrinter()
    p.setOutputFormat(QPrinter.PdfFormat)
    p.setOutputFileName(str(tmp_path / "a.pdf"))
    p.setFromTo(5, 6)
    assert printing.print_view(w.current_view(), p) == 0 and not (tmp_path / "a.pdf").exists()


# ------------------------------------------------- found by the review of 0.9.3
def test_make_this_type_the_default(w, monkeypatch):
    """The tick was read after the dialog had closed, when nothing in it is visible: it was never kept."""
    from refract.ui import graph_wizard as GW

    w.new_project(T.make("column", "D", sample=True))
    w.show_sheet(("ngraphs", 0))

    def chosen(d):
        d.show()
        d.default.setChecked(True)
        d.accept()
        return d.result()

    monkeypatch.setattr(w, "_exec", chosen)
    w.graph_type_dialog()
    ng = w.doc.project.native_graphs[0]
    assert GW.user_defaults()["column"]["style"] == ng.style != ""


def test_default_type_without_another_tables_variables(w):
    import json

    from refract.ui import graph_wizard as GW

    t = T.make("multivariable", "M", sample=True)
    name = t.datasets[0].title
    look.set_setting(GW.DEFAULT_KEY, json.dumps({"multivariable": {"style": "mv_bubble", "error": None, "options":
                                                                   {"x": name, "size": "Not in this table"}}}))
    prefs.put("graphs/ask", False)
    assert w._default_graph_type(t) == ("mv_bubble", None, {"x": name})
    look.set_setting(GW.DEFAULT_KEY, json.dumps({"multivariable": {"style": "mv_bubble", "error": None, "options":
                                                                   {"x": name, "y": "Not in this table"}}}))
    assert w._default_graph_type(t) == ("mv_bubble", None, {})  # not that variable against itself


def test_scheme_of_a_new_multivariable_graph_keeps_the_borders():
    from refract.render import schemes

    bars = schemes.for_new("multivariable", "mv_bar_cat", 2, ["#111111", "#222222"])
    assert bars == {"sets": {"0": {"fill": "#111111"}, "1": {"fill": "#222222"}}}
    assert schemes.for_new("multivariable", "mv_bubble", 1, ["#111111"])["sets"]["0"]["color"] == "#111111"


def test_simulated_data_take_the_default_type(w):
    import json

    from refract.ui import graph_wizard as GW

    look.set_setting(GW.DEFAULT_KEY, json.dumps({"column": {"style": "col_box", "error": None, "options": {}}}))
    prefs.put("graphs/ask", False)
    w._add_made([T.make("column", "S", sample=True)], "")
    assert w.doc.project.native_graphs[0].style == "col_box"


def test_zoom_is_kept_with_the_sheet(w):
    w.new_project(T.make("column", "A", sample=True))
    w.new_table(T.make("column", "B", sample=True))
    w.show()
    for i in (0, 1):
        w.doc.set_native_options(w.doc.project.native_graphs[i], style="col_box")
    w.show_sheet(("ngraphs", 0))
    w.current_view().set_zoom(2.0)
    w.show_gallery(True)
    w.show_sheet(("ngraphs", 1))
    assert w.current_view().zoom is None
    w._drop_view(("ngraphs", 0))  # as when many graphs are open
    w.show_sheet(("ngraphs", 0))
    assert w.current_view().zoom == 2.0 and w.current_view().zoom_scale() == 2.0
    prefs.put("view/zoom", "same")
    w.show_gallery(True)
    w.show_sheet(("ngraphs", 1))
    assert w.current_view().zoom == 2.0
    w.show_sheet(("tables", 0))
    w.doc.add_native_graph(w.doc.project.tables[0], style="")  # waits for its type: nothing to zoom yet
    w.show_sheet(("ngraphs", 2))
    w.show_sheet(("ngraphs", 1))
    assert w.current_view().zoom == 2.0


def test_graph_size_unchanged(w, monkeypatch):
    """OK with nothing changed leaves the graph as it is, whatever the two decimals of the boxes hide."""
    w.new_project(T.make("column", "A", sample=True))
    ng = w.doc.project.native_graphs[0]
    w.doc.set_native_options(ng, style="col_box")
    w.show_sheet(("ngraphs", 0))
    w._set_size((2.3456, 3.1234))
    before, steps = dict(ng.format), w.doc.undo.count()
    prefs.put("view/units", "cm")
    monkeypatch.setattr(w, "_exec", lambda _d: True)
    w.size_dialog()
    assert ng.format == before and w.doc.undo.count() == steps

    def taller(d):
        d.keep.setChecked(False)
        d.h.setValue(10.16)
        return True

    monkeypatch.setattr(w, "_exec", taller)
    w.size_dialog()
    assert sorted((ng.format["width"], ng.format["height"])) == [2.346, 4.0] or \
        sorted((ng.format["width"], ng.format["height"])) == [3.123, 4.0]


def test_copied_picture_says_its_size(w):
    w.new_project(T.make("column", "A", sample=True))
    w.show_sheet(("ngraphs", 0))
    for dpi in (150, 600):
        prefs.put("pictures/dpi", dpi)
        w.copy_graph()
        assert QApplication.clipboard().image().dotsPerMeterX() == round(dpi / 0.0254)


def test_a_chosen_theme_where_qt_cannot_switch(w, app, monkeypatch):
    """Qt 6.8 on Linux ignores setColorScheme: the controls take our colours, and the system's again afterwards."""
    from PySide6.QtCore import Qt

    class Deaf:
        def setColorScheme(self, _s):
            pass

        def colorScheme(self):
            return Qt.ColorScheme.Light

    monkeypatch.setattr(look.QGuiApplication, "styleHints", staticmethod(Deaf))
    before = app.palette().window().color().name()
    w.set_theme("dark")
    assert app.palette().window().color().name() == look.DARK["window"]
    assert app.palette().text().color().name() == look.DARK["text"]
    w.set_theme("system")
    assert app.palette().window().color().name() == before
    w.set_theme("light")  # as the system is: nothing to do until the system turns dark
    assert app.palette().window().color().name() == before
    Deaf.colorScheme = lambda _self: Qt.ColorScheme.Dark
    w._scheme_changed()
    assert app.palette().window().color().name() == look.LIGHT["window"]


def test_theme_with_a_table_open(w):
    """PySide 6.8: an item view's update() takes an index (called here directly, since an error in a slot is only
    printed)."""
    w.new_project(T.make("column", "A", sample=True))
    w.show_sheet(("tables", 0))
    for theme in ("dark", "light", "system"):
        w.set_theme(theme)


def test_results_stay_where_they_were_when_the_theme_changes(w, app):
    from refract.stats import catalog
    from refract.ui.analyze import ParametersDialog

    w.new_project(T.make("column", "D", sample=True))
    t = w.doc.project.tables[0]
    w.analyze(t, "one_way", ParametersDialog(catalog.by_key("one_way"), t, [0, 1, 2]).values())
    w.show_sheet(("results", 0))
    w.resize(900, 420)
    w.show()
    app.processEvents()
    page = w.current_view().tabs.currentWidget()
    page.setCurrentCell(6, 1)
    page.verticalScrollBar().setValue(8)
    at = page.verticalScrollBar().value()
    assert at
    w.switch_theme()
    w.switch_theme()  # again before the page is laid out
    app.processEvents()
    page = w.current_view().tabs.currentWidget()
    assert (page.currentRow(), page.currentColumn()) == (6, 1) and len(page.selectedIndexes()) == 1
    assert page.verticalScrollBar().value() == at


def test_toolbar_is_as_high_as_its_rows(w, app):
    w.show()
    w.resize(w.start_width() - 15, 700)
    app.processEvents()
    two = w.ribbon.host.height()
    w.ribbon.arrange(w.ribbon.layout_of(list(w.ribbon.groups), set(w.ribbon.shown), {"fontBox"}))
    app.processEvents()
    host = w.ribbon.host
    assert host.minimumHeight() == host.flow.heightForWidth(host.width()) and host.height() <= two


def test_right_click_on_a_command_that_is_off(w, app):
    """It reaches the toolbar (Qt drops it at a disabled button)."""
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QContextMenuEvent

    b = w.ribbon.groups["File"].commands[w.a_save.objectName()]
    assert not b.isEnabled()
    e = QContextMenuEvent(QContextMenuEvent.Mouse, QPoint(3, 3), b.mapToGlobal(QPoint(3, 3)))
    assert b.event(e) is False and not e.isAccepted()


def test_a_toolbar_change_waiting_at_cancel_is_dropped(w, app):
    d = S.SettingsDialog(w)
    d.toolbar.tree.topLevelItem(0).setCheckState(0, Qt.Unchecked)
    d.reject()
    app.processEvents()
    assert w.ribbon.shown[0] == "File"
    d = S.SettingsDialog(w, S.TOOLBAR)
    d.toolbar.tree.setCurrentItem(d.toolbar.tree.topLevelItem(2))
    assert d.toolbar.up.isEnabled()
    d.restore_page()
    assert not d.toolbar.up.isEnabled() and not d.toolbar.down.isEnabled()
    d.reject()


@pytest.mark.parametrize("how", ["fit", "same"])
def test_a_sheet_fitted_when_it_comes_back(w, app, how):
    """Its canvas takes the size of the window again, not that of the zoom it had."""
    w.new_project(T.make("column", "A", sample=True))
    w.doc.set_native_options(w.doc.project.native_graphs[0], style="col_box")
    w.new_layout()
    w.current_view().add_graph(w.doc.graph_refs()[0][0])
    w.resize(900, 700)
    w.show()
    for ref in (("ngraphs", 0), ("nlayouts", 0)):
        w.show_sheet(ref)
        w.current_view().set_zoom(None)
        app.processEvents()
        fitted = w.current_view().zoom_scale()
        w.current_view().set_zoom(4.0)
        app.processEvents()
        w.show_sheet(("tables", 0))
        app.processEvents()
        prefs.put("view/zoom", how)
        if how == "same":
            w._zoom_before = None  # as after a fitted sheet
        w.show_sheet(ref)
        app.processEvents()
        v = w.current_view()
        room = v.scroll.viewport().size()
        assert v.canvas.width() <= room.width() and v.canvas.height() <= room.height()
        assert v.zoom_scale() == pytest.approx(fitted, rel=0.02)
        prefs.put("view/zoom", "own")


def test_no_dialog_has_an_accept_and_a_reject_of_its_own():
    """PySide 6.8 (the Linux packages) damages memory when such a dialog goes, both being connected to its buttons."""
    import importlib
    import pkgutil

    import refract.ui

    for m in pkgutil.iter_modules(refract.ui.__path__):
        if m.name != "__main__":
            importlib.import_module(f"refract.ui.{m.name}")

    def below(c):
        return {c, *(x for s in c.__subclasses__() for x in below(s))}

    for c in below(QDialog):
        own = {n for k in c.__mro__ if k.__module__.startswith("refract.") for n in ("accept", "reject") if n in vars(k)}
        assert len(own) < 2, c
