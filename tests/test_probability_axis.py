"""Probability axes (percentages 0..100 %, fractions 0..1) and data outside the axes: the scale, the reader and
the writer on Prism's own graph of percentages, the Format Axes dialog (docs/format/findings.md, E-probability)."""

import itertools
import struct
from pathlib import Path
from statistics import NormalDist

import pytest

from refract.formats import graph_patch as GP
from refract.formats import open_document
from refract.formats.pcff import fields as F
from refract.formats.pcff import walker as W
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.render import build, formatting, from_prism, magic, qt
from refract.render.model import Axis, Graph, Series

REFERENCE = Path(__file__).parents[1] / "corpus/auto/typeref/type_reference/input.prism"
LINEAR, PERCENT = 21, 22  # the same stacked bars on a linear axis and on Prism's "Probability (0..100%)"
needs_reference = pytest.mark.skipif(not REFERENCE.exists(), reason="needs the local corpus")
z = NormalDist().inv_cdf


def _xy(whole=100.0, on="y", **axis):
    g = Graph(family="xy", series=[Series("a", "points", [1.0, 2.0, 3.0], [0.1 * whole, 0.5 * whole, 0.97 * whole])])
    if on == "x":
        g.series[0].xs, g.series[0].ys = g.series[0].ys, g.series[0].xs
    setattr(g, f"{on}_axis", Axis(probability=whole, **axis))
    return g


# ------------------------------------------------------------- the scale
@pytest.mark.parametrize("whole", [100.0, 1.0])
def test_scale(whole):
    s = qt.ProbabilityScale(0.0001 * whole, 0.9999 * whole, 0.0001 * whole, 0.0, 200.0, whole)
    assert s(0.0001 * whole) == pytest.approx(0) and s(0.5 * whole) == pytest.approx(100)
    assert s(0.9999 * whole) == pytest.approx(200)
    assert s(0.9 * whole) == pytest.approx(100 + 100 * z(0.9) / z(0.9999))
    assert s.ticks() == pytest.approx([v * whole for v in (0.0001, 0.001, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.999, 0.9999)])
    assert s(0) < -50 and s(whole) > 250  # on no probability axis: past its ends


def test_labels():
    g = _xy(100.0, suffix="%")
    assert [qt.tick_label(g.y_axis, v, 0.01) for v in (0.01, 0.1, 50.0, 99.99)] == ["0.01%", "0.1%", "50.0%", "99.99%"]
    f = _xy(1.0)
    assert [qt.tick_label(f.y_axis, v, 0.0001) for v in (0.0001, 0.01, 0.5, 0.9999)] == ["0.0001", "0.01", "0.5", "0.9999"]


@pytest.mark.parametrize("lo, hi, want", [(None, None, (1.0, 99.0)), (5.0, 95.0, (5.0, 95.0)), (60.0, 99.0, (60.0, 99.0)),
                                          (0.0, 100.0, (1.0, 99.0)), (0.0, 90.0, (1.0, 90.0)), (300.0, 400.0, (1.0, 99.0))])
def test_range(lo, hi, want):
    g = _xy(100.0, min=lo, max=hi)
    assert qt.resolve_axes(g)[1][:2] == pytest.approx(want)
    g.series[0].right, g.right_axis = True, g.y_axis
    assert qt.right_scale(g, 0.0, 1.0).hi == pytest.approx(want[1])


@pytest.mark.parametrize("lo, hi, want", [(1.0, 99.0, (1, 99)), (0.9, 50.0, (0.1, 99.9)), (50.0, 99.95, (0.01, 99.99)),
                                          (0.1, 99.9, (0.1, 99.9)), (0.001, 50.0, (0.01, 99.99))])
def test_prisms_three_ranges(lo, hi, want):
    for whole in (100.0, 1.0):
        k = whole / 100
        assert qt.probability_range(Axis(probability=whole), (lo * k, hi * k))[:2] == pytest.approx([v * k for v in want])


def test_numbers_along_the_bottom_do_not_run_into_each_other():
    from PySide6.QtGui import QFont, QFontMetricsF

    qt.ensure_app()
    ax = Axis(probability=1.0)
    m = QFontMetricsF(QFont("Arial", 11))
    wide, narrow = (qt.x_scale(ax, 0.0001, 0.9999, 0.0001, 0.0, w) for w in (2000.0, 200.0))
    assert qt._unlabelled(ax, wide, m, 4.0) == set()
    left_out = qt._unlabelled(ax, narrow, m, 4.0)
    assert left_out and 0.5 not in left_out
    shown = [v for v in narrow.ticks() if v not in left_out]
    half = {v: qt.text_width(m, qt.tick_label(ax, v, 0.0001)) / 2 for v in shown}
    assert all(narrow(b) - narrow(a) >= half[a] + half[b] for a, b in itertools.pairwise(shown))


@pytest.mark.parametrize("on", ["x", "y"])
@pytest.mark.parametrize("whole", [100.0, 1.0])
def test_draws(tmp_path, on, whole):
    for k, g in enumerate((_xy(whole, on), _xy(whole, on, min=0.05 * whole, max=0.9 * whole, reverse=True))):
        qt.to_png(g, str(tmp_path / f"{k}.png"))
        assert (tmp_path / f"{k}.png").stat().st_size > 1000


# ------------------------------------------------------------- Prism's file
@needs_reference
def test_reads_prisms_own():
    p = open_document(REFERENCE)
    g = from_prism.graph(p, PERCENT, ZipArchive.open(REFERENCE))
    assert g.y_axis.probability == 100 and g.y_axis.suffix == "%" and not g.y_axis.log
    assert (g.y_axis.min, g.y_axis.max) == pytest.approx((0.01, 99.99), rel=1e-6)
    assert not from_prism.graph(p, LINEAR, ZipArchive.open(REFERENCE)).y_axis.probability


def _y_record(ch):
    at = [i for i, c in enumerate(ch) if c.tag == F.TAG_AXIS_SETTINGS]
    return F.axis_modes(ch)[1].payload, F.axis_settings(ch)[3].payload, F.axes(ch)[1].payload, \
        [c.payload for c in ch[at[3]:at[4]] if c.tag == 0x0103]


@needs_reference
def test_writes_what_prism_writes():
    p = open_document(REFERENCE)
    ch, own = (W.parse(p.graphs[i].blob) for i in (LINEAR, PERCENT))
    GP.apply(ch, {"y": {"probability": 100}}, "grouped", 9, (0.0, 1.0, 1.0), (0.01, 99.99, 0.01))
    (mode, a, b, copies), (mode_, a_, b_, copies_) = _y_record(ch), _y_record(own)
    assert mode == mode_ and copies == copies_
    assert a[26:62] == a_[26:62] and a[78:] == a_[78:]  # the rest: the object's number and doubles
    assert [struct.unpack_from("<d", a, k)[0] for k in (2, 10, 18, 62, 70)] == \
        pytest.approx([struct.unpack_from("<d", a_, k)[0] for k in (2, 10, 18, 62, 70)])
    assert struct.unpack_from("<5d", b) == pytest.approx(struct.unpack_from("<5d", b_)) and b[40:48] == b_[40:48]


@needs_reference
@pytest.mark.parametrize("whole", [100, 1])
def test_round_trip_and_back_to_linear(whole):
    p = open_document(REFERENCE)
    arc = ZipArchive.open(REFERENCE)
    blob = p.graphs[LINEAR].blob
    ch = W.parse(blob)
    GP.apply(ch, {"y": {"probability": whole, "min": 0.05 * whole}}, "grouped", 9, (0.0, 1.0, 1.0),
             (0.05 * whole, 0.9999 * whole, 0.0001 * whole))
    p.graphs[LINEAR].blob = W.serialize(ch)
    g = from_prism.graph(p, LINEAR, arc)
    assert g.y_axis.probability == whole and (g.y_axis.min, g.y_axis.max) == pytest.approx((0.05 * whole, 0.9999 * whole))
    assert g.y_axis.suffix == ("%" if whole == 100 else "")
    GP.apply(ch, {"y": {"max": 0.9 * whole}}, "grouped", 9, (0.0, 1.0, 1.0), (0.05 * whole, 0.9 * whole, 0.0001 * whole))
    p.graphs[LINEAR].blob = W.serialize(ch)  # a new range alone: still a probability axis
    y = from_prism.graph(p, LINEAR, arc).y_axis
    assert y.probability == whole and y.max == pytest.approx(0.9 * whole)
    GP.apply(ch, {"y": {"probability": 0}}, "grouped", 9, (0.0, 1.0, 1.0), (0.0, 150.0, 50.0))
    p.graphs[LINEAR].blob = W.serialize(ch)
    y = from_prism.graph(p, LINEAR, arc).y_axis
    assert not y.probability and (y.min, y.max, y.tick, y.suffix) == (0.0, 150.0, 50.0, "")


@needs_reference
def test_a_new_range_keeps_a_logarithmic_axis():
    p = open_document(REFERENCE)
    ch = W.parse(p.graphs[LINEAR].blob)
    GP.apply(ch, {"y": {"log": True}}, "grouped", 9, (0.0, 1.0, 1.0), (1.0, 1000.0, 10.0))
    GP.apply(ch, {"y": {"max": 100.0}}, "grouped", 9, (0.0, 1.0, 1.0), (1.0, 100.0, 10.0))
    s = F.AxisSettings.read(F.axis_settings(ch)[3])
    assert s.log10 == 1 and (s.min, s.max) == pytest.approx((0.0, 2.0))
    GP.apply(ch, {"y": {"log": False}}, "grouped", 9, (0.0, 1.0, 1.0), (0.0, 150.0, 50.0))
    s = F.AxisSettings.read(F.axis_settings(ch)[3])
    assert s.log10 == 0 and (s.min, s.max, s.major_tick) == (0.0, 150.0, 50.0)


@needs_reference
@pytest.mark.parametrize("index, axis", [(0, "x_axis"), (1, "y_axis")])
def test_either_axis_of_an_xy_graph(index, axis):
    p = open_document(REFERENCE)
    arc = ZipArchive.open(REFERENCE)
    i = next(i for i, gs in enumerate(p.graphs) if gs.blob and gs.blob[:8] == b"PCFFGRA4"
             and from_prism.graph(p, i, arc).family == "xy")
    ch = W.parse(p.graphs[i].blob)
    GP.apply(ch, {"xy"[index]: {"probability": 1}}, "xy", 9, (0.0001, 0.9999, 0.0001), (0.0001, 0.9999, 0.0001))
    p.graphs[i].blob = W.serialize(ch)
    g = from_prism.graph(p, i, arc)
    assert getattr(g, axis).probability == 1 and getattr(g, axis).max == pytest.approx(0.9999)
    assert not getattr(g, {"x_axis": "y_axis", "y_axis": "x_axis"}[axis]).probability


# ------------------------------------------------------------- formats, the dialog
def test_format():
    g = Graph(family="xy", y_axis=Axis(min=0.0, max=150.0, tick=50.0))
    formatting._axis(g.y_axis, {"probability": 100}, True)
    assert (g.y_axis.probability, g.y_axis.min, g.y_axis.max, g.y_axis.suffix) == (100, None, None, "%")
    formatting._axis(g.y_axis, {"log": True, "probability": 1}, True)
    assert g.y_axis.probability == 1 and not g.y_axis.log and g.y_axis.suffix == ""
    formatting._axis(g.y_axis, {"probability": 0, "log": True}, True)
    assert g.y_axis.log and not g.y_axis.probability
    g = _xy(100.0)
    assert magic.style_of(g, qt.layout(g))["y"]["range"]["probability"] == 100


def test_dialog():
    from refract.ui.format_graph import FormatAxesDialog

    g = build.from_table(T.make("xy", "C", sample=True))
    d = FormatAxesDialog({}, g, qt.layout(g))
    w = d.fields["y"]
    w["scale"].setCurrentIndex(2)
    assert w["scale"].currentText() == "Probability (0..100%)" and not w["tick"].isEnabled() and not w["minor"].isEnabled()
    d.set_text("y", "max", "150")
    assert "between 0 and 100" in d.problems()[0]
    d.set_text("y", "max", "95")
    assert not d.problems() and d.result_format() == {"y": {"probability": 100, "max": 95.0}}
    again = FormatAxesDialog(d.result_format(), g, qt.layout(g))
    assert again.fields["y"]["scale"].currentIndex() == 2 and again.result_format() == d.result_format()


# ------------------------------------------------------------- values outside the axes
def _ink(g, tmp_path, above):
    """Dark pixels over the plot's top edge (above) or inside it."""
    from PySide6.QtGui import QImage

    qt.to_png(g, str(tmp_path / "g.png"), dpi=288)  # four pixels to the point: a thin line is dark on every system
    im, (left, top, right, bottom) = QImage(str(tmp_path / "g.png")), (4 * v for v in qt.layout(g).plot)
    rows = range(int(top) - 8) if above else range(int(top) + 8, int(bottom) - 8)
    return sum(im.pixelColor(x, y).lightness() < 128 for y in rows for x in range(int(left) + 7, int(right) - 8))


@pytest.mark.parametrize("kind", ["points", "bar", "scatter"])
def test_nothing_is_drawn_past_the_axes(tmp_path, kind):
    family = "xy" if kind == "points" else "column"
    s = Series("a", kind, [0.0, 1.0], [5.0, 14.0], points=[[5.0], [14.0]] if kind == "scatter" else [],
               err_lo=[4.0, 13.0], err_hi=[6.0, 15.0], width=0.6)
    g = Graph(family=family, categories=["a", "b"] if family == "column" else [], series=[s], y_axis=Axis(min=0.0, max=10.0, tick=5.0))
    assert _ink(g, tmp_path, True) == 0 and _ink(g, tmp_path, False) > 0
    lay = qt.layout(g)
    assert qt._cut(lay, s, family == "xy") is not None
    g.y_axis = Axis(min=0.0, max=20.0, tick=5.0)
    assert qt._cut(qt.layout(g), s, family == "xy") is None  # all within: painted as it is


@pytest.mark.parametrize("sideways", [False, True])
def test_bars_have_a_line_where_they_start(tmp_path, sideways):
    """Prism draws one across the plot when bars start inside the axis (E-zero-line)."""
    from PySide6.QtGui import QImage

    def dark(kind, lo, family="column", **axis):
        s = Series("a", kind, [0.0, 1.0], [5.0, 6.0], points=[[], []], width=0.4)
        g = Graph(family=family, categories=["a", "b"], series=[s], y_axis=Axis(min=lo, max=10.0, tick=5.0, **axis))
        g.horizontal = sideways
        qt.to_png(g, str(tmp_path / "g.png"), dpi=288)
        im, lay = QImage(str(tmp_path / "g.png")), qt.layout(g)
        value, along = (lay.x, lay.y) if sideways else (lay.y, lay.x)
        a, b = 4 * value(0.0), 4 * (along(0.0) + along(1.0)) / 2  # between the two bars
        return im.pixelColor(*(int(v) for v in ((a, b) if sideways else (b, a)))).lightness() < 128
    assert dark("bar", -10.0) and dark("bar", -10.0, "grouped")
    assert not dark("points", -10.0, "grouped")


def test_column_bars_start_at_the_middle_of_a_probability_axis():
    for whole in (1.0, 100.0):
        sc = qt.ProbabilityScale(0.01 * whole, 0.99 * whole, 1, 0, 100, whole)
        assert sc.foot(True) == whole / 2 and sc.foot() == sc.lo
    assert qt.Scale(-5, 5, 1, 0, 1).foot(True) == 0 and qt.Scale(2, 5, 1, 0, 1).foot() == 2 and qt.Scale(-5, -2, 1, 0, 1).foot() == -2


def test_swatches_are_as_high_as_prisms():
    got = [qt.swatch_height(s) for s in (10, 11, 12, 13, 14, 15, 16, 20)]
    assert got == pytest.approx([5.2, 6.2, 8.2, 9.2, 10.2, 11.2, 12.2, 17.2], abs=0.05)

