"""What the scan before 0.9 found in the drawings (dates and times against Prism 11.1's own: E-date-ticks-prism)."""

from __future__ import annotations

import pytest

from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.render import graph_types as GT
from refract.render import qt
from refract.ui.document import Document

DAYS = ["2026-01-01", "2026-01-05", "2026-01-09", "2026-01-14", "2026-01-20", "2026-01-28"]
MIXED = ["2026-01-20", "2026-01-05", "2026-01-09", "2026-01-14", "2026-01-01", "2026-01-28"]  # the earliest is not the first
TIMES = ["0:00:00", "1:00:00", "2:00:00", "6:00:00", "24:00:00"]


def xy(cells, kind=None):
    t = T.make("xy", "Data", sample=True)
    if kind:
        t.x.format = kind
    t.x.subcolumns[0] = list(cells)
    for ds in t.datasets:
        for sc in ds.subcolumns:
            sc[:] = (sc * 4)[:len(cells)]
    t.n_rows = len(cells)
    return t


def both(tmp_path, t, style, fmt=None):
    """The graph as Refract keeps it, and as read from the Prism part alone."""
    qt.ensure_app()
    d = Document.new()
    d.new_graph_style = ""
    d.add_table(t)
    ng = d.add_native_graph(d.project.tables[-1])
    d.set_native_options(ng, style=style, error=GT.plot_option(GT.BY_KEY[style], None), format=fmt or {})
    fp = tmp_path / "g.prism"
    d.save(fp)
    arc = ZipArchive.open(fp)
    for name in [n for n in arc.names() if n.startswith("x-refract/")]:
        arc.remove(name)
    fp.write_bytes(arc.to_bytes())
    p = Document.open(fp)
    return d.native_graph(ng), p.prism_graph(len(p.project.graphs) - 1)


def labels(g):
    lay = qt.layout(g)
    return [qt.tick_label(g.x_axis, v, lay.x.tick) for v in qt.axis_ticks(g.x_axis, lay.x)]


@pytest.mark.parametrize("style", ["xy_points", "xy_replicates", "xy_rep_lines", "xy_area"])
@pytest.mark.parametrize("cells, fmt, first", [
    (DAYS, {"min": 1.0, "max": 26.0, "tick": 5.0}, "6-Jan-2026"),
    (MIXED, {"min": -17.0, "max": 8.0, "tick": 5.0}, "6-Jan-2026"),
    (MIXED, {"tick": 3}, "1-Jan-2026"),
    (MIXED, {}, "1-Jan-2026"),
])
def test_date_ticks_count_from_the_earliest_date(tmp_path, style, cells, fmt, first):
    for g in both(tmp_path, xy(cells, "date"), style, {"x": fmt} if fmt else None):
        assert labels(g)[0] == first


def test_the_y_axis_stands_at_the_earliest_date(tmp_path):
    for g in both(tmp_path, xy(MIXED, "date"), "xy_points", {"x": {"min": -22.0, "max": 8.0, "tick": 5.0}}):
        lay = qt.layout(g)
        assert lay.axis_x == pytest.approx(lay.x(-19.0), abs=0.1)  # 1-Jan, 19 days before the first row
    for g in both(tmp_path, xy(DAYS, "date"), "xy_points"):
        assert qt.layout(g).axis_x is None


def test_time_ticks_count_from_zero(tmp_path):
    for g in both(tmp_path, xy(TIMES, "timeSpan"), "xy_points", {"x": {"min": 1.0, "max": 26.0, "tick": 5.0}}):
        assert labels(g) == ["5:00:00", "10:00:00", "15:00:00", "20:00:00", "25:00:00"]


@pytest.mark.parametrize("fmt, want", [
    ({"min": 99.5}, (99.5, 99.99)), ({"max": 0.5}, (0.01, 0.5)), ({"min": 5}, (5, 99)), ({"min": 60, "max": 40}, (1, 99))])
def test_one_typed_end_of_a_percentage_axis_is_kept(tmp_path, fmt, want):
    t = xy(["1", "2", "3"])
    for ds in t.datasets:
        for sc in ds.subcolumns:
            sc[:] = ["20", "50", "80"]
    g = both(tmp_path, t, "xy_points", {"y": {"probability": 100, **fmt}})[0]
    assert qt.resolve_axes(g)[1][:2] == pytest.approx(want)


def test_a_separated_graph_keeps_its_percentage_axis(tmp_path):
    t = T.make("grouped", "Data", sample=True)
    for ds in t.datasets:
        for sc in ds.subcolumns:
            sc[:] = [str(20 + 9 * i) for i in range(len(sc))]
    for g in both(tmp_path, t, "grp_bars_sep", {"y": {"probability": 100}}):
        assert g.y_axis.probability == 100


@pytest.mark.parametrize("style", ["col_violin", "col_violin_h"])
def test_a_violins_tail_is_cut_at_the_axis(tmp_path, style):
    t = T.make("column", "Data", sample=True)
    for ds in t.datasets:
        ds.subcolumns[0][:] = ["3", "4", "50", "60", "700", "45"]
    g = both(tmp_path, t, style, {"y": {"log": True}})[0]
    lay = qt.layout(g)
    assert min(v for v, _ in g.series[0].box[0]["kde"]) < 0  # below any log axis
    assert qt._cut(lay, g.series[0], False) is not None


def test_a_pies_legend_from_the_prism_part(tmp_path):
    t = T.make("parts_of_whole", "Data", sample=True)
    for ds in t.datasets:
        for sc in ds.subcolumns:
            sc[:] = ["10", "", "30", "20"]
    t.row_titles.subcolumns[0] = ["A", "", "C", ""]
    t.n_rows = 4
    own, prism = both(tmp_path, t, "pie")
    for g in (own, prism):
        assert g.legend_texts == ["A", "C", "Legend"]
    for a, b in zip(prism.legend_pos, own.legend_pos, strict=True):
        assert a == pytest.approx(b, abs=0.5)


def test_custom_ticks_on_a_time_axis_have_their_place_in_the_line_record():
    import struct
    from types import SimpleNamespace as NS

    from refract.render import axis_marks as AM

    axis = bytearray(134)
    axis[28] = AM.TIME
    tick = struct.pack("<dH16s", 1.7976931348623157e308, 1, b"06:00") + bytes(8)
    line = bytearray(110)
    struct.pack_into("<Iq", line, 12, 0xFFFFFFFF, 0)
    struct.pack_into("<h", line, 28, 8)
    struct.pack_into("<q", line, 82, 30 * 36_000_000_000)
    ticks = [NS(tag=AM.TAG_TICK, payload=tick), NS(tag=AM.TAG_TICK_LINE, payload=bytes(line))]
    m, = AM._axis_format(bytes(axis), ticks).marks
    assert m.when == 30 * 36_000_000_000 and m.text == "06:00"
    axis[28] = 0  # a plain axis: no place, no mark
    assert not AM._axis_format(bytes(axis), ticks).marks
