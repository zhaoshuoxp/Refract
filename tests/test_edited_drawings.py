"""What formatting, a change of graph type or gaps in the data do to the drawing."""

import copy
import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from refract.model import templates as T
from refract.model.document import DataSet, DataTable, NativeGraph, Project
from refract.render import formatting, magic, native, qt
from refract.stats import catalog as C
from refract.ui.document import Document

CORPUS = os.path.join(os.path.dirname(__file__), "..", "corpus")


@pytest.fixture(autouse=True)
def app():
    return qt.ensure_app()


def build(t, style, fmt=None, error="mean_sd", **k):
    ng = NativeGraph("Title", t, style, error=error, format=fmt or {}, options={}, **k)
    p = Project("prism")
    p.tables, p.native_graphs = [t], [ng]
    return native.graph(p, ng)


def sample(kind):
    return T.make(kind, "S", sample=True)


def items(g):
    return {i.id: i.rect for i in qt.text_items(g, qt.layout(g))}


def pixels(g, colour, near=60):
    """How many pixels of about this colour the drawing has."""
    im = qt.to_image(g, 1.0)
    want = formatting.rgba(colour)
    n = 0
    for y in range(im.height()):
        for x in range(im.width()):
            c = im.pixelColor(x, y)
            n += all(abs(a - b) < near for a, b in zip((c.red(), c.green(), c.blue()), want[:3], strict=True))
    return n


def file_graph(name, i=0):
    from refract.formats import open_document
    from refract.formats.zipio import ZipArchive
    from refract.render import from_prism

    path = os.path.join(CORPUS, "auto", "compare_samples", name, "resaved.prism")
    if not os.path.exists(path):
        pytest.skip("local sample")
    return from_prism.graph(open_document(path), i, ZipArchive.open(path))


# ------------------------------------------------------------------ axes
@pytest.mark.parametrize("least", [5, 10, 100])
def test_a_log_axis_may_start_above_the_data(least):
    lay = qt.layout(build(sample("column"), "col_scatter", {"y": {"log": True, "min": least}}, "median"))
    assert lay.y.lo == least and lay.y.hi > least


def test_a_broken_axis_takes_a_range_and_labels_nothing_beyond_it():
    g = file_graph("Place_a_gap_in_an_axis")
    x = qt.layout(g).x
    assert all(x.lo <= v <= x.hi for v in x.ticks())
    g = formatting.apply(copy.deepcopy(g), {"x": {"min": -11.0, "max": 1.0}}) or g
    x = qt.layout(g).x
    assert isinstance(x, qt.SegmentedScale) and (x.lo, x.hi) == (-11.0, 1.0)


def test_bars_at_each_x_stay_on_the_plot():
    t = DataTable("T", "xy", "y_single", [DataSet("A", [["10", "20", "30", "40"]])], 4)
    t.x = DataSet("X", [["1", "2", "3", "4"]], role="X")
    for f in ({"x": {"min": 1.5, "max": 3.5}}, {"x": {"log": True}}):
        g = build(t, "xy_bars", {**f, "legend": False, "sets": {"0": {"fill": "#ff0000"}}}, "sd")
        lay = qt.layout(g)
        left, _top, right, _bottom = lay.plot
        im = qt.to_image(g, 1.0)
        red = [x for x in range(im.width()) for y in range(0, im.height(), 3)
               if im.pixelColor(x, y).red() > 200 and im.pixelColor(x, y).green() < 60]
        assert red and min(red) >= left - 8 and max(red) <= right + 8  # half a bar


# ------------------------------------------------------------------ graphs on their side
def test_a_horizontal_graph_takes_the_same_edits():
    t = sample("column")
    base = {"x": {"title": "Groups"}, "y": {"title": "Values"}}
    a = items(build(t, "col_bar_h", base))
    b = items(build(t, "col_bar_h", {**base, "texts": {k: {"dx": 30, "dy": 20} for k in ("title", "x.title", "y.title")}}))
    for k in ("title", "x.title", "y.title"):
        assert (b[k][0] - a[k][0], b[k][1] - a[k][1]) == pytest.approx((30, 20), abs=1.5), k
    one = {"sets": {"1": {"bars": {"0": {"fill": "#ff0000"}}}}}
    assert pixels(build(t, "col_bar_h", one), "#ff0000") > 200 and pixels(build(t, "col_bar", one), "#ff0000") > 200
    legend = {"texts": {"legend.0": {"size": 20, "color": "#ff0000", "bold": True}}}
    assert pixels(build(sample("grouped"), "grp_bars_h", legend), "#ff0000") > 30


def test_a_heat_maps_title_can_be_moved():
    t = sample("grouped")
    a, b = (items(build(t, "grp_heat_viridis", f)) for f in ({"title": "Heat"}, {"title": "Heat", "texts": {"title": {"dx": 30, "dy": 20}}}))
    assert (b["title"][0] - a["title"][0], b["title"][1] - a["title"][1]) == pytest.approx((30, 20), abs=1.5)


def test_format_like_another_graph_keeps_axes_apart_when_one_lies_on_its_side():
    t = sample("column")
    g = build(t, "col_bar_h", {"y": {"min": 0.0, "max": 12.0}})
    style = magic.style_of(g, qt.layout(g))
    up = build(t, "col_bar")
    lay = qt.layout(build(t, "col_bar", magic.match({}, up, style, ["ranges"])))
    assert (lay.y.lo, lay.y.hi) == (0.0, 12.0)


# ------------------------------------------------------------------ texts
def test_long_slanted_names_are_not_cut():
    t = sample("column")
    t.datasets[0].title = "Wild type, vehicle control (n = 6)"
    g = build(t, "col_scatter", {"x": {"angle": 45}})
    lay = qt.layout(g)
    left, _top, _right, bottom = qt.overflow(g, lay, qt.DEFAULT)
    im = qt.to_image(g, 1.0, qt.DEFAULT, lay, (left, _top, _right, bottom))
    edge = [im.pixelColor(x, y).lightness() for x in (0, im.width() - 1) for y in range(im.height())] + \
        [im.pixelColor(x, im.height() - 1).lightness() for x in range(im.width())]
    assert min(edge) > 200


def test_resizing_a_files_graph_moves_its_brackets_along():
    g = file_graph("Box_and_whiskers_with_asterisks")
    marks = lambda g: [x / g.x_length for b in g.annotations if b["kind"] == "bracket" for x, _y in b["points"]]
    before = marks(g)
    h = copy.deepcopy(g)
    h = formatting.apply(h, {"width": 1.8, "height": 2.0}) or h
    assert h.x_length < 0.7 * g.x_length
    assert before and marks(h) == pytest.approx(before, abs=0.03)


# ------------------------------------------------------------------ colours follow the data sets
@pytest.mark.parametrize(("kind", "a", "b"), [("xy", "xy_points", "xy_bars"), ("column", "col_means", "col_means_line")])
def test_a_change_of_type_keeps_each_data_sets_colour(kind, a, b):
    d = Document.new()
    d.new_graph_style = "default"
    d.add_table(sample(kind))
    ng = d.project.native_graphs[0]
    d.set_native_options(ng, style=a)
    d.set_native_options(ng, format={"sets": {"0": {"fill": "#ff0000", "color": "#ff0000"},
                                              "1": {"fill": "#0000ff", "color": "#0000ff"}}})
    colours = lambda: {s.title: (s.fill if s.kind == "bar" else s.color)[:3] for s in d.native_graph(ng).series if s.title}
    before = colours()
    d.set_native_options(ng, style=b)
    assert (255, 0, 0) in before.values()
    if set(colours()) == set(before):
        assert colours() == before
    d.delete_datasets(ng.table, [ng.table.datasets[0]])
    left = colours()
    assert all(left[k] == before[k] for k in left if k in before)


# ------------------------------------------------------------------ letters and the risk table
def _groups(values):
    n = max(len(v) for v in values)
    return DataTable("T", "column", "y_single", [
        DataSet(f"G{i}", [[str(x) for x in v] + [""] * (n - len(v))]) for i, v in enumerate(values)], n)


def _letters(t, key="one_way", options=None):
    d = Document.new()
    d.new_graph_style = "default"
    d.add_table(t)
    d.add_analysis(t, C.by_key(key), options or {})
    ng = d.project.native_graphs[0]
    d.set_native_options(ng, format={"letters": {"on": True}})
    return d, ng


def _near(m):
    return [round(m + x, 2) for x in (-0.9, -0.4, 0.1, 0.3, 0.8, 0.2)]


def test_letters_skip_a_group_without_values():
    d, ng = _letters(_groups([_near(10), [], _near(30), _near(40)]))
    marks = {round(b["x1"]): b["label"] for b in d.native_graph(ng).significance}
    assert len(marks) == 3 and len(set(marks.values())) == 3 and 1 not in marks


def test_letters_of_negative_means_stand_clear_of_the_bars():
    d, ng = _letters(_groups([_near(-10), _near(-30), _near(20)]))
    d.set_native_options(ng, style="col_bar")
    g = d.native_graph(ng)
    ys = {round(b["x1"]): b["y"] for b in g.significance}
    assert len(ys) == 3 and ys[0] == ys[1] == 0.0 < ys[2]  # above the baseline, where these bars start
    d.set_native_options(ng, style="col_scatter")
    ys = {round(b["x1"]): b["y"] for b in d.native_graph(ng).significance}
    assert -10 < ys[0] < -9 and -30 < ys[1] < -29  # over the points


def test_letters_stay_with_their_groups_in_every_column_type():
    from refract.render import graph_types as GT

    d, ng = _letters(_groups([_near(10), _near(10.3), _near(30)]))
    for gt in GT.types_for("column"):
        d.set_native_options(ng, style=gt.key)
        g = d.native_graph(ng)
        by = {round(b["x1"]): b["label"] for b in g.significance}
        if len(by) == 3:
            assert by[0] == by[1] != by[2], gt.key


def test_letters_with_one_empty_cell_of_a_grouped_table():
    means = [[10, 20, 30], [11, None, 31], [5, 25, 26]]  # row, data set
    t = DataTable("T", "grouped", "y_replicates", [
        DataSet(f"S{j}", [["" if row[j] is None else str(round(row[j] + x, 2)) for row in means] for x in (-0.6, 0.1, 0.5)])
        for j in range(3)], 3, replicates=3)
    t.row_titles = DataSet(None, [["a", "b", "c"]], role="RT", format="text")
    d, ng = _letters(t, "two_way", {"compare": "COMPARE_CELLS"})
    marks = [b["label"] for b in d.native_graph(ng).significance]
    assert len(marks) == 8 and all(x.replace(" ", "").isalpha() for x in marks)


def test_the_risk_table_has_a_row_for_an_untitled_group():
    t = sample("survival")
    named = qt.layout(build(t, "surv_ticks", {"risk": True})).risk
    t2 = sample("survival")
    t2.datasets[0].title = ""
    bare = qt.layout(build(t2, "surv_ticks", {"risk": True})).risk
    counts = lambda r: [x[2] for x in r["texts"] if "(" in x[2] and x[2][0].isdigit()]
    assert counts(named) and counts(bare) == counts(named)


# ------------------------------------------------------------------ dialogs
def test_the_axis_dialog_of_a_horizontal_graph_describes_its_value_axis():
    from refract.ui.format_graph import FormatAxesDialog

    t = sample("column")
    up, side = build(t, "col_bar"), build(t, "col_bar_h")
    a, b = (FormatAxesDialog({}, g, qt.layout(g)) for g in (up, side))
    said = lambda d: [d.fields["y"][k].placeholderText() for k in ("min", "max", "tick")]
    assert said(a) == said(b) and any(said(a))


def test_a_typed_date_range_stays_when_the_first_date_changes():
    from refract.ui.format_graph import FormatAxesDialog

    d = Document.new()
    d.new_graph_style = "default"
    t = sample("xy")
    t.x.format = "date"
    t.x.raw = {"dateTimeConversion": {"units": "Milliseconds"}}
    t.x.subcolumns[0][:] = [f"2013-07-{x:02d} 00:00:00" for x in (13, 15, 17, 21, 25, 30)]
    d.add_table(t)
    ng = d.project.native_graphs[0]

    def dialog():
        g = d.native_graph(ng)
        held.append(FormatAxesDialog(ng.format, g, qt.layout(g), "x"))  # its fields live as long as it does
        return held[-1]
    held = []
    x = dialog()
    x.set_text("x", "min", "1-Jul-2013")
    x.set_text("x", "max", "10-Aug-2013")
    d.set_native_options(ng, format=x.result_format())
    before = [dialog().fields["x"][k].text() for k in ("min", "max")]
    d.set_cells(t, [(t.x, 0, 0, "3-Jul-2013")])
    assert [dialog().fields["x"][k].text() for k in ("min", "max")] == before and "Jul" in before[0]
