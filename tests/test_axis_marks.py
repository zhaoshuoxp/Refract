"""What a Prism graph draws on and between its axes, and the limits format (E-axis-marks in
docs/format/findings.md): decoded from records built here, and drawn."""

import struct

import pytest
from test_prism_marks import (
    BARS,
    GROUPED,
    XY,
    _axis,
    _Chunk,
    _column,
    _draw,
    _grouped,
    _plot,
    _xy,
)

from refract.model.document import DataSet, DataTable, distances_of, limits_of
from refract.render import axis_marks as AM
from refract.render import qt


def _edit(c, **at):
    """The chunk with bytes set: _edit(c, b82=1, h32=600, d32=0.0)."""
    p = bytearray(c.payload)
    for k, v in at.items():
        struct.pack_into({"b": "<B", "h": "<H", "f": "<f", "d": "<d", "i": "<i"}[k[0]], p, int(k[1:]), v)
    return _Chunk(c.tag, bytes(p))


def _axes(x=(0, 10, 5), y=(0, 10, 5), *, xe=None, ye=None, xmarks=(), ymarks=(), cross=(None, None)):
    """The axis records of a graph with ranges set by hand."""
    spare = [_axis(k, 0, 100, 10) for k in range(2)]
    out = []
    for (lo, hi, tick), e, marks in ((x, xe, xmarks), (y, ye, ymarks), ((0, 1, 1), None, ())):
        base = _edit(_axis(50, lo, hi, tick), b78=1, b80=1)
        out += [_edit(base, **(e or {})), *marks, *spare]
    for v in cross:
        c = _Chunk(0x0017, bytes(60))
        out.append(_edit(c, d32=v if v is not None else 1e308))
    mode = bytes(40)
    return out + [_Chunk(0x00A5, mode) for _ in range(3)]


def _tick(value, kind=0, text=b"", *, line=0, width=6.0, style=0, zone=-1):
    t = _edit(_Chunk(0x0026, bytes(40)), d0=value, b8=kind)
    t.payload = t.payload[:10] + text.ljust(16, b"\0") + t.payload[26:]
    ln = _edit(_Chunk(0x00A2, bytes(116)), d2=value, i12=-1, h28=line, h34=style, i36=zone, f98=width)
    return [t, ln]


def _graph(monkeypatch, *, extra=(), plots=None, table=None, kind=XY):
    return _draw(monkeypatch, table or _xy(), kind, plots or [_plot(0, 0)], extra=list(extra))


def _drawn(g):
    """The graph can be drawn."""
    qt.ensure_app()
    assert qt.to_image(g, 1.0).width() > 100


def test_axis_settings():
    c = _edit(_axis(50, 0, 1, 1), b28=2, b82=1, b84=1, b86=3, h32=300, b78=0, b80=1, b27=3)
    p = bytearray(c.payload)
    p[102:104], p[112:113] = b"%\0", b"$"
    a, = AM.axis_formats([_Chunk(0x8025, bytes(p))])
    assert (a.base, a.reverse, a.notation, a.decimals, a.suffix, a.prefix) == (2, True, "scientific", 3, "%", "$")
    assert a.gap == pytest.approx(36) and not a.ticks and a.numbers and a.row_titles


def test_custom_ticks_and_lines():
    marks = [*_tick(2, 0, b"two"), *_tick(4, 1, b"limit", line=8, style=1), *_tick(6, 3, b"note"), *_tick(8, 4, line=9)]
    a = AM.axis_formats([_axis(50, 0, 10, 5), *marks])[0]
    assert [(m.value, m.tick, m.label, m.text) for m in a.marks] == [
        (2, True, True, "two"), (4, False, False, "limit"), (6, False, True, "note"), (8, True, True, None)]
    assert a.marks[1].line[:2] == (pytest.approx(0.72), "dash") and a.marks[0].line is None


def test_zone_between_two_marks_is_drawn_once():
    a = AM.axis_formats([_axis(50, 0, 10, 5), *_tick(6, 3, zone=1), *_tick(2, 3, zone=0)])[0]
    (z,) = AM.zones(a, "y")
    assert (z["axis"], z["lo"], z["hi"]) == ("y", 2, 6)


def test_grid_and_frame():
    head = _edit(_Chunk(0x0013, bytes(60)), b30=3)
    major = _edit(_Chunk(0x00A4, bytes(28)), b8=2, h18=1, f24=6.0)
    minor = _edit(_Chunk(0x00A4, bytes(28)), h16=1, f24=3.0)
    (y, x) = AM.grid([head, major, minor])
    assert (y["axis"], y["minor"], y["style"], y["width"]) == ("y", False, "dot", pytest.approx(0.72))
    assert (x["axis"], x["minor"], x["style"]) == ("x", True, "solid")
    assert AM.framed([head]) and not AM.framed([_Chunk(0x0013, bytes(60))])
    assert AM.grid([_Chunk(0x0013, bytes(60)), major]) == []  # there, but switched off


def test_axes_of_an_xy_graph(monkeypatch):
    g = _graph(monkeypatch, extra=_axes(x=(-10, 10, 5), xe={"h32": 100}, ye={"b80": 0, "b82": 1}, cross=(0.0, None)))
    assert (g.x_axis.gap, g.x_axis.cross) == (pytest.approx(12), 0.0)
    assert g.y_axis.reverse and g.y_axis.ticks and not g.y_axis.numbers
    _drawn(g)


def test_axes_cross_only_inside_the_plot():
    def scale(lo, hi):
        return qt.Scale(lo, hi, 1, 0, 100)

    def at(lo, hi, cross):
        xs = scale(lo, hi)
        from types import SimpleNamespace as N

        g = N(family="xy", estimation=None, right_axis=None, dividers=None, x_axis=N(cross=cross, notation=None), y_axis=N(cross=None, notation=None))
        return qt.crossings(g, xs, scale(0, 1))

    assert at(-10, 10, None) == (pytest.approx(50), None)  # left to Prism: at 0
    assert at(-10, 10, 5) == (pytest.approx(75), None)
    assert at(0, 10, None) == (None, None) and at(0, 10, 50) == (None, None)


def test_only_custom_ticks(monkeypatch):
    marks = [*_tick(2, 0, b"low"), *_tick(8, 0, b"high")]
    g = _graph(monkeypatch, extra=_axes(ye={"b88": 2}, ymarks=marks))
    assert g.y_axis.only_labels and g.y_axis.labels == [(2, "low"), (8, "high")] and not g.y_axis.bare
    g = _graph(monkeypatch, extra=_axes(ymarks=_tick(4, 1, b"cut-off", line=8)))
    (ln,) = g.lines
    assert not g.y_axis.labels and (ln["axis"], ln["at"], ln["text"]) == ("y", 4, "cut-off")
    _drawn(g)


def _points(j, **at):
    """A plot with bytes of its 0x009C record set."""
    a, b, c = _plot(j, 0, connect=1, shape=0)
    return [a, b, _edit(c, **at)]


def test_a_curves_own_colour(monkeypatch):
    red = _points(0, b16=255, b17=0, b18=0)
    assert _graph(monkeypatch, plots=[red]).series[0].line_color[:3] == pytest.approx((255, 0, 0), abs=60)
    unset = _graph(monkeypatch, plots=[_points(0, b16=255, b17=255, b18=255)]).series[0].line_color
    other = _graph(monkeypatch, plots=[_points(0, b13=2, b16=255, b17=0, b18=0)]).series[0].line_color
    assert unset == other  # the connecting line's colour


def test_xy_bars_have_a_width_in_points(monkeypatch):
    """Not a share of the distance between X values: a size code is so many points."""
    def width(length):
        ax = _axes(x=(0, 10, 5))
        ax[0] = _edit(ax[0], h30=length)
        plot = _plot(0, 0, bar_symbol=True, shape=0)
        g = _graph(monkeypatch, plots=[plot], extra=ax)
        return g.series[0].width * g.x_length / 10

    assert width(1200) == pytest.approx(width(2400)) == pytest.approx(2.88)


def test_stacked_error_bars_and_grids_draw(monkeypatch):
    grid = [_edit(_Chunk(0x00A4, bytes(28)), h16=1, h18=1, f24=6.0)]
    plots = [_plot(j, 1, arrange=2 if j else 0, points=False, error=2) for j in range(2)]
    g = _draw(monkeypatch, _grouped(), GROUPED, plots, extra=grid)
    assert [s.kind for s in g.series] == ["bar", "bar"] and any(e for e in g.series[1].err_hi)
    _drawn(g)
    _drawn(_draw(monkeypatch, _column(), BARS, [_plot(j, 5, points=False) for j in range(2)]))


# ------------------------------------------------------------------ limits
def _limits_table():
    subs = [["1.3", "2", "", "0.1"], ["4.3", "2.5", "1", "0.4"], ["0.7", "1", "", "-0.2"]]
    return DataTable("L", "column", "y_high_low", [DataSet("A", subs)], 4)


def test_limits_come_back_exactly():
    stored = [["1.3", "0.1", "x", "5"], ["3", "0.2", "1", "0.30000000000000004"], ["0.6", "0.7", "2", ""]]
    shown = limits_of(stored)
    assert shown[1][0] == "4.3" and shown[2][0] == "0.7" and shown[1][1] == "0.3"
    assert distances_of(shown) == stored  # not a rounding error in the file
    shown[1][0] = "5"  # an edited limit
    shown[0][1] = "0.05"  # an edited value: its limits stay where they are
    back = distances_of(shown)
    assert float(back[1][0]) == pytest.approx(3.7) and float(back[1][1]) == pytest.approx(0.25)
    assert back[2][0] == "0.6"


def test_limits_are_stored_as_distances(tmp_path):
    from refract.formats import open_document
    from refract.formats.zipio import ZipArchive
    from refract.ui.document import Document

    doc = Document.new()
    doc.add_table(_limits_table(), with_graph=False)
    out = str(tmp_path / "limits.prism")
    doc.save(out)
    arc, p = ZipArchive.open(out), open_document(out)
    t = next(t for t in p.tables if t.data_format == "y_high_low")
    stored = arc.read(f"data/tables/{t.table_uid}/data.csv").decode().splitlines()
    first = [float(v) for v in stored[0].split(",") if v]
    assert first == pytest.approx([1.3, 3.0, 0.6])
    subs = t.datasets[0].subcolumns
    assert [float(c[0]) for c in subs] == pytest.approx([1.3, 4.3, 0.7])
    assert [float(c[3]) for c in subs] == pytest.approx([0.1, 0.4, -0.2])
