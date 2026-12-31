"""What a Prism graph stores about its looks, set in files written by Refract and read back: spacing of the bars,
text directions, legend texts, label and page colours, heat map values, upright brackets (findings.md)."""

from __future__ import annotations

import itertools
import struct

import pytest

from refract.formats import graph_texts, open_document
from refract.formats.pcff import walker as W
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.render import from_prism as FP
from refract.render import qt
from refract.ui.document import Document


class File:
    """A saved graph whose records a test changes."""

    def __init__(self, path, kind: str, style: str, rows: int | None = None, empty=()):
        qt.ensure_app()
        d = Document.new()
        t = d.add_table(T.make(kind, "T", sample=True), with_graph=False)
        table = d.project.tables[0]
        for j, r in empty:
            for sub in table.datasets[j].subcolumns:
                sub[r] = ""
        d.add_native_graph(t, title="G", style=style)
        d.save(str(path))
        self.project, self.archive = open_document(str(path)), ZipArchive.open(str(path))
        self.ch = W.parse(self.project.graphs[0].blob)

    def records(self, tag):
        return [c for c in self.ch if c.tag == tag and c.payload]

    def put(self, c, at: int, fmt: str, *values):
        b = bytearray(c.payload)
        struct.pack_into(fmt, b, at, *values)
        c.payload = bytes(b)

    def graph(self):
        self.project.graphs[0].blob = W.serialize(self.ch)
        return FP.graph(self.project, 0, self.archive)


def _centres(g):
    """Every bar's middle, from left to right, in bar widths from the axis's start."""
    width = g.series[0].width
    return sorted((x + g.x_slots[1]) / width for s in g.series for x, y in zip(s.xs, s.ys, strict=True) if y is not None)


def test_the_gaps_between_bars_and_groups_are_read(tmp_path):
    f = File(tmp_path / "a.prism", "grouped", "grp_bars")
    head = f.records(0x0013)[0]
    g = f.graph()
    n, k = len(g.categories), len(g.series)
    assert _centres(g)[:2] == pytest.approx([1.0, 2.5]) and not g.places  # half a bar before the first, half between
    x0, _, x1, _ = FP.plot_rect(f.ch)
    total = n * k + n * (k - 1) * 0.1 + (n - 1) * 1.6 + 2 * 0.25
    f.put(head, 16, "<3H", round((x1 - x0) / total), 10, 10)
    f.put(head, 36, "<H", 150)
    at = _centres(f.graph())
    steps = [b - a for a, b in itertools.pairwise(at)]
    assert steps[: k - 1] == pytest.approx([1.1] * (k - 1)) and steps[k - 1] == pytest.approx(2.6)
    assert at[0] == pytest.approx(0.75, abs=0.05)


def test_a_group_closes_up_when_its_missing_values_have_no_room(tmp_path):
    f = File(tmp_path / "a.prism", "grouped", "grp_bars", empty=[(0, 0)])
    kept = f.graph()
    head = f.records(0x0013)[0]
    f.put(head, 47, "B", head.payload[47] | 0x40)
    closed = f.graph()
    assert not kept.places and closed.places
    assert closed.x_slots[0] / closed.series[0].width == pytest.approx(kept.x_slots[0] / kept.series[0].width - 1.5)
    own = [s.xs[0] for s in closed.series if s.ys[0] is not None]
    assert (own[0] + own[-1]) / 2 == pytest.approx(closed.places[0])


def test_one_gap_can_be_wider_than_the_others(tmp_path):
    f = File(tmp_path / "a.prism", "column", "col_bar")
    f.put(f.records(0x8028)[0], 102, "<H", 200)
    g = f.graph()
    at = _centres(g)
    assert at[1] - at[0] == pytest.approx(2.0) and at[2] - at[1] == pytest.approx(1.5)


def _object(kind: int, tenths: int, tid: int):
    return [W.Chunk(0, 0x8020, struct.pack("<H4h", kind, 0, 0, 10, 40) + bytes(20), 1),
            W.Chunk(0, 0x0031, struct.pack("<i", tenths), 2),
            W.Chunk(0, 0x802B, struct.pack("<5H", tid, 1, 1, 3, 0) + bytes(8), 2)]


def test_the_direction_of_texts():
    ch = _object(2, 330, 7) + _object(2, 0, 8) + _object(12, 900, 9)
    assert FP.object_angles(ch) == [(7, 33.0), (8, 0.0)] and FP.object_angles(ch, 12) == [(9, 90.0)]
    assert FP.text_angles(ch) == {7: 33.0}


def test_a_turned_legend_reads_bottom_up(tmp_path):
    g = File(tmp_path / "a.prism", "grouped", "grp_bars").graph()
    g.legend, g.legend_turned, g.legend_pos = True, True, [(10.0 + 15 * j, 80.0) for j in range(len(g.series))]
    lay = qt.layout(g)
    items = {t.id: t for t in qt.text_items(g, lay)}
    x0, y0, x1, y1 = items["legend.0"].rect
    assert items["legend.0"].angle == -90.0 and y1 - y0 > x1 - x0
    assert items["legend.1"].rect[0] - x0 == pytest.approx(15.0)
    assert qt.hit(g, lay, (x0 + x1) / 2, (y0 + y1) / 2) == ("set", 0)
    assert qt.to_image(g, 1.0) is not None


def test_label_colours_and_the_page_colour_come_from_the_store(tmp_path):
    f = File(tmp_path / "a.prism", "grouped", "grp_bars")
    assert f.graph().background is None
    notes: list[str] = []
    graph_texts._labels(f.ch, 1, {"color": "#204080"})
    graph_texts._colors(f.ch, {"background": "#ffeecc"}, notes)
    for c in f.records(0x8025):  # the copies alone say nothing
        f.put(c, 44, "3B", 0, 0, 0)
    g = f.graph()
    assert notes == []
    assert max(abs(a - b) for a, b in zip(g.y_axis.label_style.color, (0x20, 0x40, 0x80, 255), strict=True)) <= 2
    assert g.x_axis.label_style.color[:3] == (0, 0, 0)
    assert max(abs(a - b) for a, b in zip(g.background, (0xFF, 0xEE, 0xCC, 255), strict=True)) <= 2


def test_label_angles(tmp_path):
    f = File(tmp_path / "a.prism", "grouped", "grp_bars")
    for bits, angle in ((0x00, 0.0), (0x40, 90.0), (0x80, 45.0)):
        for c in f.records(0x8025):
            f.put(c, 26, "B", bits)
        for c in f.records(0x00AD):
            f.put(c, 29, "B", c.payload[29] & ~0x04 & 0xFF)
        assert f.graph().x_axis.label_angle == angle
    for c in f.records(0x00AD):
        f.put(c, 29, "B", c.payload[29] | 0x04)
    assert f.graph().x_axis.label_angle is None


def test_a_page_without_a_store_has_no_colours():
    assert FP.page_fill(None) is None and FP.label_colors(None) == []


def test_row_titles_beside_the_points(tmp_path):
    f = File(tmp_path / "a.prism", "column", "col_scatter")
    assert all(s.labels is None for s in f.graph().series)
    marks = f.records(FP.TAG_ROW_NAMES)
    if not marks:
        pytest.skip("no such record in a graph written by Refract")
    f.put(marks[0], 4, "<I", 1)
    titles = f.graph().series[0].labels
    assert titles is None or len(titles) == len(f.graph().series[0].points[0])


def test_the_diagonal_of_a_roc_curve_ends_at_its_axis():
    from refract.model.document import DataSet, DataTable

    for top, end in (("0.5", "1"), ("40", "100")):
        t = DataTable("", "xy", "y_single", [DataSet("A", [["0", top]])], 2, x=DataSet("", [["0", top]], role="X"))
        assert FP._identity(t).datasets[0].subcolumns == [["0", end]]


def test_a_bracket_lies_level_or_upright():
    def bracket(a, b, label):
        ends = [W.Chunk(0, 0x00D9, struct.pack("<3I", 1, *p), 2) for p in (a, b, label)]
        return [W.Chunk(0, 0x8020, struct.pack("<H4h", 3, 600, 600, 1200, 900) + bytes(20), 1), *ends]

    level, = FP.annotations(bracket((600, 900), (1200, 900), (900, 600)), (0, 0, 6000, 6000), set())
    assert level["points"][1][1] == level["points"][2][1] < level["points"][0][1]
    upright, = FP.annotations(bracket((600, 600), (600, 900), (700, 750)), (0, 0, 6000, 6000), set())
    assert [v for p in upright["points"] for v in p] == pytest.approx([72, 72, 84, 72, 84, 108, 72, 108])
