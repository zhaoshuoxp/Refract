"""What a Prism graph is drawn as (refract.render.from_prism): every plot style, on every kind of table,
is drawn as Prism draws it and never falls back to the table's default graph. The graphs are built here
from the PCFF fields that decide (docs/format/findings.md, "Which marks a graph draws")."""

import struct
from types import SimpleNamespace

import pytest

from refract.model.document import DataSet, DataTable, Project
from refract.render import from_prism

XY, GROUPED, GROUPED_H, SCATTER, BARS, MEANS = 0, 1, 2, 3, 5, 7  # 0x0013 +14


class _Chunk:
    def __init__(self, tag, payload):
        self.tag, self.payload = tag, payload


def _plot(fen, style, *, arrange=0, bar=False, points=True, connect=0, shape=5, error=1, centre=0, flags=0,
          axis=1, bar_symbol=False):
    rec, head = bytearray(321), bytearray(130)
    rec[133], rec[32], rec[8], rec[34], rec[81] = style, arrange, connect, shape, 4
    rec[15], rec[66] = 0x10 if bar else 0, 0 if points else 255
    struct.pack_into("<i", rec, 313, fen)
    head[6], head[8], head[10], head[12], head[59], head[112] = axis, 2, 1, error, centre, flags
    head[60] = 15 if bar_symbol else 0
    return [_Chunk(0x8020, struct.pack("<H", 9) + bytes(30)), _Chunk(0x8028, bytes(head)),
            _Chunk(0x009C, bytes(rec))]


def _axis(oid, lo, hi, tick, length=1200):
    p = bytearray(134)
    struct.pack_into("<H2d", p, 0, oid, lo, hi)
    struct.pack_into("<I", p, 30, length)
    struct.pack_into("<d", p, 54, tick)
    return _Chunk(0x8025, bytes(p))


def _sets(fens, columns):
    return [DataSet(f"D{f}", subs, uid=f"u{f}", fen=f) for f, subs in zip(fens, columns, strict=True)]


def _draw(monkeypatch, table, kind, plots, *, variant=1, extra=(), more=(), uids=None):
    """The graph `kind` with these plots of `table` (and `more` tables), as from_prism reads it."""
    head = bytearray(60)
    struct.pack_into("<4h", head, 0, 600, 600, 2400, 1800)
    head[14], head[42], head[29] = kind, variant, 0x80 if kind == GROUPED_H else 0
    chunks = [_Chunk(0x0013, bytes(head)), *(c for p in plots for c in p), *extra]
    monkeypatch.setattr(from_prism.walker, "parse", lambda _blob: chunks)
    tables = [table, *more]
    gs = SimpleNamespace(blob=b"PCFFGRA4", title="G", uid="g",
                         input_datasets=uids or [ds.uid for t in tables for ds in t.datasets])
    return from_prism.graph(Project("prism", tables=tables, graphs=[gs]), 0)


def _column(n=2):
    return DataTable("C", "column", "y_single", _sets(range(n), [[[str(j + 1), str(j + 3), str(j + 8)]] for j in range(n)]), 3)


def _grouped(n=2):
    reps = [[[str(j + r + q) for r in range(3)] for q in (1, 2, 6)] for j in range(n)]
    return DataTable("G", "grouped", "y_replicates", _sets(range(n), reps), 3, replicates=3,
                     row_titles=DataSet("", [["a", "b", "c"]], "RT"))


def _marks(g):
    return [s.kind for s in g.series]


def test_column_scatter_with_bars_keeps_bars_errors_and_values(monkeypatch):
    # a reported file: style 3 with the bar flag, mean with SEM
    g = _draw(monkeypatch, _column(), SCATTER, [_plot(j, 3, bar=True, error=2) for j in range(2)])
    assert _marks(g) == ["bar", "bar"]
    assert g.series[0].ys == [pytest.approx(4.0)] and len(g.series[0].points[0]) == 3
    assert g.series[0].err_hi[0] > 4.0


@pytest.mark.parametrize(("style", "bar", "kind"), [(3, False, "scatter"), (3, True, "bar"), (5, False, "bar"),
                                                    (6, False, "bar"), (7, False, "points"), (4, False, "box"),
                                                    (11, False, "violin")])
def test_every_column_style(monkeypatch, style, bar, kind):
    g = _draw(monkeypatch, _column(), SCATTER, [_plot(j, style, bar=bar) for j in range(2)])
    assert _marks(g) == [kind, kind]


def test_column_styles_can_be_mixed(monkeypatch):
    g = _draw(monkeypatch, _column(3), SCATTER, [_plot(0, 3), _plot(1, 5, points=False), _plot(2, 7)])
    assert _marks(g) == ["scatter", "bar", "points"]


@pytest.mark.parametrize(("style", "bar", "kind"), [(3, True, "bar"), (3, False, "scatter"), (1, False, "bar"),
                                                    (7, False, "points"), (8, False, "scatter"), (4, False, "box"),
                                                    (11, False, "violin")])
def test_every_grouped_style(monkeypatch, style, bar, kind):
    g = _draw(monkeypatch, _grouped(), GROUPED, [_plot(j, style, bar=bar, arrange=j) for j in range(2)])
    assert _marks(g) == [kind, kind]
    if style == 8:  # the values alone: no centre line
        assert not any(y is not None for s in g.series for y in s.ys)


def test_overlaid_data_set_takes_the_place_of_the_one_before(monkeypatch):
    g = _draw(monkeypatch, _grouped(), GROUPED, [_plot(0, 1, points=False), _plot(1, 7, arrange=3)])
    assert _marks(g) == ["bar", "points"] and g.series[0].xs == g.series[1].xs == [0, 1, 2]


@pytest.mark.parametrize("kind", [GROUPED, GROUPED_H])
def test_column_table_drawn_row_by_row(monkeypatch, kind):
    """The graph's kind decides, not the table's: a bar per row, not one mean per data set."""
    g = _draw(monkeypatch, _column(), kind, [_plot(0, 1, points=False), _plot(1, 1, arrange=1, points=False)])
    assert g.family == "grouped" and g.series[0].ys == [1.0, 3.0, 8.0]
    assert g.horizontal == (kind == GROUPED_H)


def test_grouped_table_drawn_as_columns(monkeypatch):
    t = _grouped()
    for ds in t.datasets:  # one row with values, the last
        ds.subcolumns = [["", "", c[2]] for c in ds.subcolumns]
    g = _draw(monkeypatch, t, BARS, [_plot(j, 5, points=False, arrange=1) for j in range(2)])
    assert g.categories == ["D0", "D1"] and [s.ys for s in g.series] == [[5.0], [6.0]]


def test_heat_map_without_its_flag(monkeypatch):
    g = _draw(monkeypatch, _grouped(), GROUPED, [_plot(0, 1), _plot(1, 1, arrange=3)], variant=0x28)
    assert g.heatmap is not None


@pytest.mark.parametrize("kind", ["grouped", "parts_of_whole", "column"])
def test_pie_on_any_table(monkeypatch, kind):
    t = DataTable("P", kind, "y_single", _sets([0], [[["1", "2", "3"]]]), 3)
    pie = _Chunk(from_prism.TAG_PIE, struct.pack("<6I", 0, 0, 0, 0, 0, 1))
    assert _draw(monkeypatch, t, GROUPED, [_plot(0, 9)], variant=2, extra=[pie]).family == "pie"


def test_stacked_data_sets_keep_their_own_settings(monkeypatch):
    """Stacked plots are stored last data set first; they are paired by fen id."""
    plots = [_plot(2, 1, arrange=2, points=False, shape=1), _plot(1, 1, arrange=2, points=False, shape=2),
             _plot(0, 1, points=False, shape=5)]
    seen = {}
    real = from_prism.as_type
    monkeypatch.setattr(from_prism, "as_type", lambda g, t, key, ps, *more: seen.update(
        key=key, fens=[p["fen"] for p in ps], sets=[d.fen for d in t.datasets]) or real(g, t, key, ps, *more))
    g = _draw(monkeypatch, _grouped(3), GROUPED, plots, variant=2)
    assert seen == {"key": "grp_stacked", "fens": [0, 1, 2], "sets": [0, 1, 2]}
    assert [s.title for s in g.series] == ["D0", "D1", "D2"]


def test_stacked_bars_of_both_signs_leave_zero_on_both_sides(monkeypatch):
    t = DataTable("G", "grouped", "y_single", _sets([0, 1, 2], [[["-3", "-2"]], [["1", "2"]], [["-1", "4"]]]), 2)
    g = _draw(monkeypatch, t, GROUPED, [_plot(j, 1, arrange=2 if j else 0, points=False) for j in (2, 1, 0)])
    assert [(s.base, s.ys) for s in g.series] == [([0, 0], [-3, -2]), ([0, 0], [1, 2]), ([-3, 2], [-4, 6])]


def test_data_sets_in_the_graphs_order(monkeypatch):
    g = _draw(monkeypatch, _column(), SCATTER, [_plot(1, 3), _plot(0, 3)])  # the graph shows the second first
    assert g.categories == ["D1", "D0"]


def test_centres(monkeypatch):
    def first(**kw):
        return _draw(monkeypatch, _column(), SCATTER, [_plot(0, 3, **kw), _plot(1, 3, **kw)]).series[0]

    assert first(error=1).ys == [pytest.approx(4.0)]  # values 1, 3, 8: the mean, not the median
    assert first(flags=from_prism.GEOMETRIC, error=0).ys == [pytest.approx(24 ** (1 / 3))]
    assert first(centre=from_prism.NO_CENTRE).ys == [None]


def _xy(fens=(0,), **kw):
    return DataTable("X", "xy", "y_single", _sets(fens, [[[str(f + r) for r in range(3)]] for f in fens]), 3,
                     x=DataSet("x", kw.get("x", [["1", "2", "4"]]), "X"))


def test_graph_of_two_tables_draws_both(monkeypatch):
    """Points of one table and a curve of another (what a fit writes): neither is left out."""
    curve = DataTable("Curve", "xy", "y_single", _sets([9], [[[str(k / 10) for k in range(60)]]]), 60,
                      x=DataSet("x", [[str(k / 20) for k in range(60)]], "X"))
    g = _draw(monkeypatch, _xy(), XY, [_plot(9, 0, connect=1, shape=0), _plot(0, 0)], more=[curve])
    points, line = g.series
    assert (len(points.xs), points.connect) == (3, False)
    assert (len(line.xs), line.connect, line.symbol) == (60, True, "none")


def test_settings_stay_with_their_data_set_when_one_is_not_drawn(monkeypatch):
    """After an edit the old fitted curve is left out: the points keep their own symbols."""
    plots = [_plot(9, 0, connect=1, shape=0), _plot(1, 0, shape=1), _plot(0, 0, shape=5)]
    g = _draw(monkeypatch, _xy((0, 1)), XY, plots, uids=["u0", "u1", "u9"])
    assert [(s.title, s.symbol, s.connect) for s in g.series] == [("D0", "circle", False), ("D1", "square", False)]


def test_xy_bars_beside_a_line(monkeypatch):
    g = _draw(monkeypatch, _xy((0, 1)), XY, [_plot(1, 0, bar_symbol=True, shape=0), _plot(0, 0, connect=1)])
    assert [(s.kind, s.connect) for s in g.series] == [("points", True), ("bar", False)]


def test_right_axis(monkeypatch):
    unused = [_axis(k, 0, 100, 10) for k in range(2)]
    axes = [a for lo, hi, tick in ((0, 10, 5), (0, 4, 1), (0, 40, 10)) for a in (_axis(50, lo, hi, tick), *unused)]
    modes = [_Chunk(0x00A5, bytes(40)) for _ in range(3)]
    t = _xy((0, 1))
    g = _draw(monkeypatch, t, XY, [_plot(1, 0, axis=2), _plot(0, 0)], extra=axes + modes)
    left, right = g.series
    assert left.ys == [0.0, 1.0, 2.0] and right.ys == [1.0, 2.0, 3.0] and (left.right, right.right) == (False, True)
    assert (g.right_axis.min, g.right_axis.max, g.right_axis.tick) == (0, 40, 10) and g.left_axis
    g = _draw(monkeypatch, t, XY, [_plot(1, 0, axis=2), _plot(0, 0, axis=2)], extra=axes + modes)
    assert g.series[1].ys == [1.0, 2.0, 3.0] and (g.y_axis.min, g.y_axis.max) == (0, 40) and not g.left_axis


def _scaled(oid, lo, hi, tick, scale=0, length=1200):
    c = _axis(oid, lo, hi, tick, length)
    p = bytearray(c.payload)
    p[28] = scale
    return _Chunk(c.tag, bytes(p))


def test_right_axis_beside_a_logarithmic_or_broken_axis(monkeypatch):
    from refract.render import qt

    qt.ensure_app()
    spare = [_axis(k, 0, 100, 10) for k in range(2)]
    x, left, right = _axis(50, 0, 10, 5), _axis(50, 0, 4, 1), _axis(50, 0, 40, 10)
    modes = [_Chunk(0x00A5, bytes(40)) for _ in range(3)]

    def layout(*axes):
        g = _draw(monkeypatch, _xy((0, 1)), XY, [_plot(1, 0, axis=2), _plot(0, 0)], extra=[*axes, *modes])
        assert g.series[1].ys == [1.0, 2.0, 3.0] and g.series[1].right and qt.to_image(g, 1.0).width() > 50
        return g, qt.layout(g)

    g, lay = layout(x, *spare, left, *spare, _scaled(50, 0, 2, 1, scale=1), *spare)
    assert (g.right_axis.log, g.right_axis.min, g.right_axis.max) == (True, 1.0, 100.0) and not g.y_axis.log
    top, bottom = lay.plot[1], lay.plot[3]
    assert lay.right_y(10.0) == pytest.approx((top + bottom) / 2) and lay.y(2.0) == pytest.approx((top + bottom) / 2)
    g, lay = layout(x, *spare, _scaled(50, -1, 1, 1, scale=1), *spare, right, *spare)
    assert g.y_axis.log and not g.right_axis.log and lay.right_y(20.0) == pytest.approx((lay.plot[1] + lay.plot[3]) / 2)
    # broken: the main segment and its continuation
    g, lay = layout(x, *spare, left, *spare, _axis(50, 0, 2, 1, 600), _axis(51, 2.5, 40, 10, 500), spare[1])
    assert [seg[:2] for seg in g.right_axis.segments] == [(0, 2), (2.5, 40)]
    assert lay.right_y(3.0) < lay.right_y(2.0) < lay.right_y(1.0)


def test_unused_axis_segment_is_no_broken_axis():
    main, spare = _axis(227, -4, 0, 1), _axis(217, 0, 100, 10)
    sets = [from_prism.F.AxisSettings.read(c) for c in (main, spare, spare)]
    assert from_prism._data_segment(sets, 0) is sets[0]  # an axis that ends at 0 is not continued to 100
    sets[1] = from_prism.F.AxisSettings.read(_axis(217, 0, 50, 10))
    assert from_prism._data_segment(sets, 0) is sets[1]


def test_what_cannot_be_drawn_says_so(monkeypatch):
    with pytest.raises(NotImplementedError, match="not numbers"):  # times: no empty axes with made-up numbers
        _draw(monkeypatch, _xy(x=[["9:00", "12:00", "15:00"]]), XY, [_plot(0, 0)])
    with pytest.raises(NotImplementedError, match="XY graph of a column table"):
        _draw(monkeypatch, _column(), XY, [_plot(0, 0), _plot(1, 0)])


def test_no_x_values_are_row_numbers(monkeypatch):
    assert _draw(monkeypatch, _xy(x=[["", "", ""]]), XY, [_plot(0, 0)]).series[0].xs == [1.0, 2.0, 3.0]


def test_dashed_line_width():
    # 0x0023 +2 holds flags (the bundled theoretical curves: 0x0001000A); read as a width it covered the graph
    line = struct.pack("<I", 0x0001000A) + bytes(8)
    ends = [_Chunk(0x00D9, struct.pack("<3I", 0, x, y)) for x, y in ((700, 700), (900, 900))]
    ch = [_Chunk(0x8020, struct.pack("<H4h", 3, 700, 700, 900, 900) + bytes(20)), _Chunk(0x0023, line), *ends]
    (a,) = from_prism.annotations(ch, (600, 600, 1800, 1400), used=set())
    assert a["width"] == pytest.approx(2.16)


def test_every_prism_type_is_read_back_as_itself(tmp_path):
    """Each graph type Refract writes as a Prism graph of that type is drawn, when the file is opened
    again, with the same marks: the check that no type falls back to another."""
    from refract.formats import open_document
    from refract.formats.zipio import ZipArchive
    from refract.model import templates as T
    from refract.render import graph_types as GT
    from refract.render import native
    from refract.ui.document import Document

    # no Prism graph of the type (written as the table's default graph, and reported)
    no_prism = {"col_before_after_bars", "grp3_means_line", "grp3_bars", "grp3_scatter", "grp3_scatter_side",
                "grp_floating_sep", "cont_percent", "cont_percent_h", "nest_bars"}
    doc = Document.new()
    kinds = ("column", "grouped", "nested", "survival", "contingency")
    tables = {k: doc.add_table(T.make(k, k, sample=True), with_graph=False) for k in kinds}
    tables["xy"] = doc.add_table(T.make("xy", "xy", data_format="y_replicates", replicates=3, sample=True),
                                 with_graph=False)
    want = {}
    for key, gt in GT.BY_KEY.items():
        if gt.family in tables and key not in no_prism:
            doc.add_native_graph(tables[gt.family], title=key, style=key)
            want[key] = native.graph(doc.project, doc.project.native_graphs[-1])
    out = str(tmp_path / "types.prism")
    doc.save(out)

    def look(g):
        # (before-after pairs: Refract joins the values, Prism's graph is lines to the next data set)
        return g.family, bool(g.horizontal), g.heatmap is not None, {s.kind for s in g.series} - {"line"}, \
            any(s.connect for s in g.series)

    p, arc = open_document(out), ZipArchive.open(out)
    got = {gs.title: look(from_prism.graph(p, i, arc)) for i, gs in enumerate(p.graphs) if gs.title in want}
    assert len(want) > 60 and got == {k: look(g) for k, g in want.items()}
