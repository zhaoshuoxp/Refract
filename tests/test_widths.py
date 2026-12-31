"""Widths, caps and gaps as Prism draws them (findings.md, E-widths), heat map colours, borrowed types."""

from __future__ import annotations

import pytest

from refract.formats import open_document
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.render import color, from_prism, qt
from refract.render import graph_types as GT
from refract.ui.document import Document


def made(kind: str, style: str, tmp_path=None):
    """(Refract's graph, the one read back from the saved Prism graph)"""
    d = Document.new()
    t = d.add_table(T.make(kind, "T", sample=True), with_graph=False)
    g = d.add_native_graph(t, title="G", style=style)
    own = d.native_graph(g)
    if tmp_path is None:
        return own, None
    f = str(tmp_path / "w.prism")
    d.save(f)
    assert not [r for r in d.last_report if r.startswith("G")], d.last_report
    return own, from_prism.graph(open_document(f), 0, ZipArchive.open(f))


class Pen:
    """Records the rectangles and lines drawn with a QPainter's calls."""

    def __init__(self):
        self.rects, self.lines, self.width = [], [], 0.0

    def __getattr__(self, name):
        return lambda *a, **k: None

    def setPen(self, pen):
        self.width = pen.widthF() if hasattr(pen, "widthF") else 0.0

    def drawRect(self, r):
        self.rects.append((r.left(), r.top(), r.right(), r.bottom(), self.width))

    def drawLine(self, a, b):
        self.lines.append((a.x(), a.y(), b.x(), b.y(), self.width))


@pytest.mark.parametrize("sideways", [False, True])
@pytest.mark.parametrize("kind", ["box", "floating"])
def test_a_box_lies_inside_its_values_and_its_width(kind, sideways):
    from PySide6.QtGui import QColor, QPen

    from refract.render.model import Series

    qt.ensure_app()
    s = Series("A", kind, [0.0], [5.0], border_width=2.0)
    b = {"lo": 1.0, "q1": 3.0, "med": 5.0, "q3": 7.0, "hi": 9.0, "n": 9}
    p, half = Pen(), qt._bar_half(s, 30.0, 2.0, "column") if s.width else 9.0
    qt._box(p, s, b, QPen(QColor("black"), 2.0), half, half + 1.0, 100.0, lambda v: 200 - 10 * v, sideways)
    x0, y0, x1, y1, _w = p.rects[0]
    along, across = ((x0, x1), (y0, y1)) if sideways else ((y0, y1), (x0, x1))
    lo, hi = (1.0, 9.0) if kind == "floating" else (3.0, 7.0)
    assert along == pytest.approx((200 - 10 * hi + 1, 200 - 10 * lo - 1))  # the border's outer edge at the value
    assert across == pytest.approx((100 - half, 100 + half))
    caps = [ln for ln in p.lines if abs((ln[3] - ln[1]) if sideways else (ln[2] - ln[0])) > 0.1]
    lengths = [abs((ln[3] - ln[1]) if sideways else (ln[2] - ln[0])) for ln in caps]
    assert lengths == pytest.approx([2 * half] if kind == "floating" else [2 * half, half + 1, half + 1])


@pytest.mark.parametrize(("kind", "style", "share"), [
    ("column", "col_bar", 2 / 3), ("column", "col_box", 2 / 3), ("column", "col_floating", 2 / 3),
    ("column", "col_violin", 2 / 3), ("grouped", "grp_bars", 1 / 4), ("grouped", "grp_box", 1 / 4),
    ("grouped", "grp_floating", 1 / 4), ("grouped", "grp_box_sep", 2 / 3), ("nested", "nest_bars", 2 / 3)])
def test_every_kind_has_the_width_prism_gives_it(kind, style, share, tmp_path):
    own, back = made(kind, style, tmp_path)
    for g in (own, back):
        assert {round(s.width, 6) for s in g.series} == {round(share, 6)}, g.title


def test_blocks_are_a_bar_apart_not_a_slot(tmp_path):
    for kind, style in (("grouped", "grp_bars_sep"), ("nested", "nest_scatter")):
        own, back = made(kind, style, tmp_path)
        assert own.places == pytest.approx(back.places)
        steps = {round(b - a, 3) for a, b in zip(own.places, own.places[1:], strict=False)}
        assert steps == {1.0, 1.667}
        for g in (own, back):  # one line between the blocks, in the middle
            assert not [ln for ln in g.lines if ln["axis"] == "x"]
            for d in g.dividers:
                left = max(x for x in g.places if x < d)
                assert d - left == pytest.approx(min(x for x in g.places if x > d) - d)


def test_a_stored_line_is_placed_among_blocks():
    places = [0.0, 1.0, 1 + 5 / 3, 2 + 5 / 3]
    assert from_prism._in_blocks(places, 1.5) == pytest.approx(1 + 5 / 6)
    assert from_prism._in_blocks(places, 2.0) == pytest.approx(places[2])
    assert from_prism._in_blocks(places, -0.5) == -0.5
    assert from_prism._in_blocks(places, 3.5) == pytest.approx(places[3] + 0.5)


def test_error_bars_over_bars_have_half_their_width():
    g, _ = made("column", "col_bar")
    s = g.series[0]
    assert 2 * qt._cap(g, s, 30.0, qt.DEFAULT) == pytest.approx(s.width * 30 / 2)
    g, _ = made("column", "col_means")
    assert 2 * qt._cap(g, g.series[0], 30.0, qt.DEFAULT) == qt.DEFAULT.xy_cap_width


@pytest.mark.parametrize("style", sorted(k for k in GT.BY_KEY if k.startswith("grp_heat_")))
def test_heat_map_colours_are_written_and_read(style, tmp_path):
    own, back = made("grouped", style, tmp_path)
    for f in (0.0, 0.5, 1.0):
        a, b = qt.colormap(own.heatmap["cmap"], f), qt.colormap(back.heatmap["cmap"], f)
        # (a gradient of one's own is stored in Prism's colour space, which has no place for the purest colours)
        assert max(abs(x - y) for x, y in zip(a, b, strict=True)) <= (40 if "greenred" in style else 3), (f, a, b)


def test_the_default_grey_is_the_one_prism_stores():
    from refract.render.style import BAR_FILLS

    assert color.from_srgb(BAR_FILLS[1])[:3] == (160, 160, 164)


@pytest.mark.parametrize("style", ["grp_floating_sep", "nest_bars"])
def test_types_written_on_another_seed_come_back_as_themselves(style, tmp_path):
    own, back = made("nested" if style.startswith("nest") else "grouped", style, tmp_path)
    assert [s.kind for s in back.series] == [s.kind for s in own.series]
    assert not any(any(s.points) for s in back.series)
    assert "same graph" in GT.in_prism(GT.BY_KEY[style])
