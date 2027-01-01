"""Where graphs put bars, brackets, areas and cells (the scan before 0.9.2)."""

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import test_prism_marks as M

from refract.model.document import DataSet, DataTable
from refract.render import graph_types as GT
from refract.render import qt
from refract.stats import catalog as C
from refract.ui.document import Document


@pytest.fixture(autouse=True)
def app():
    return qt.ensure_app()


def _table(kind, sets, xs=None):
    """sets[j][row][replicate]"""
    def text(v):
        return "" if v is None else repr(v)

    n, k = len(sets[0]), len(sets[0][0])
    return DataTable("T", kind, "y_replicates" if k > 1 or kind != "column" else "y_single",
                     [DataSet(f"S{j}", [[text(r[q]) for r in d] for q in range(k)]) for j, d in enumerate(sets)], n, replicates=k,
                     row_titles=DataSet(None, [["abcdef"[r] for r in range(n)]], "RT", "text") if kind == "grouped" else None,
                     x=DataSet("X", [[text(x) for x in xs]], "X") if xs else None)


def _column(*columns):
    return _table("column", [[[v] for v in c] for c in columns])


def _graph(t, style, fmt=None, error="mean_sd", analysis=None):
    d = Document.new()
    d.add_table(t, with_graph=False)
    ng = d.add_native_graph(t, "G", style=style)
    ng.format, ng.error = fmt or {}, error
    if analysis:
        c = C.by_key(analysis)
        d.add_analysis(t, c, {**C.initial(c, t), "compare": "ALL_VS_ALL"}, None)
    return d.native_graph(ng)


def _image(g, path):
    from PySide6.QtGui import QImage

    qt.to_png(g, str(path), dpi=72)
    return QImage(str(path))


def test_a_replicate_is_joined_with_itself_over_a_missing_value():
    g = _graph(_table("grouped", [[[1.0, 11.0, 21.0], [None, 12.0, 22.0], [3.0, 13.0, 23.0]]]), "grp_rep_lines")
    got = sorted((s.ys, s.xs) for s in g.series)
    assert got == [([1.0, 3.0], [0.0, 2.0]), ([11.0, 12.0, 13.0], [0.0, 1.0, 2.0]), ([21.0, 22.0, 23.0], [0.0, 1.0, 2.0])]


def test_no_line_where_none_was_chosen():
    for key in ("col_scatter", "col_floating"):
        assert GT.plot_option(GT.BY_KEY[key], "none") == "none"
    assert GT.plot_option(GT.BY_KEY["col_bar"], "sem") == "mean_sem"


@pytest.mark.parametrize("style", ["col_bar", "col_bar_h"])
@pytest.mark.parametrize("letters", [False, True])
def test_brackets_and_letters_stand_over_hanging_bars(style, letters):
    fmt = {"letters": {"case": "upper"}} if letters else {}
    low = _graph(_column([0.02, 0.03, 0.025], [0.1, 0.12, 0.09], [0.4, 0.5, 0.45]), style, {**fmt, "y": {"log": True}},
                 analysis="one_way")
    assert low.significance and min(b["y"] for b in low.significance) >= 1
    below = _graph(_column([-40.0, -42.0, -41.0], [-45.0, -46.0, -44.0], [-50.0, -52.0, -51.0]), style, fmt, analysis="one_way")
    assert below.significance and min(b["y"] for b in below.significance) >= 0


def test_bars_on_their_side_end_at_the_axis(tmp_path):
    g = _graph(_column([0.02, 0.03, 0.025], [0.05, 0.06, 0.055], [0.07, 0.08, 0.075]), "col_bar_h", {"y": {"log": True}})
    im, (_left, top, right, bottom) = _image(g, tmp_path / "a.png"), qt.layout(g).plot
    assert all(im.pixelColor(x, y).lightness() > 250 for x in range(int(right) + 4, im.width()) for y in range(int(top), int(bottom) - 4))


@pytest.mark.parametrize("n", [7, 12, 15, 30])
def test_equal_parts_fill_equal_cells(monkeypatch, tmp_path, n):
    t = DataTable("P", "parts_of_whole", "y_single", [DataSet("A", [["1"] * n])], n,
                  row_titles=DataSet(None, [[f"r{i}" for i in range(n)]], "RT", "text"))
    g = _graph(t, next(x.key for x in GT.TYPES if "waffle" in x.key))
    for i, (name, v, _f) in enumerate(g.waffle["parts"]):
        g.waffle["parts"][i] = (name, v, (i, 1, 2, 255))  # to count them by
    used = []
    from PySide6.QtGui import QPainter

    brush = QPainter.setBrush
    monkeypatch.setattr(QPainter, "setBrush", lambda p, b: (used.append(b.getRgb()) if hasattr(b, "getRgb") else None, brush(p, b))[1])
    qt.to_png(g, str(tmp_path / "a.png"), dpi=72)
    counts = [used.count((i, 1, 2, 255)) - 1 for i in range(n)]  # (one for the legend)
    assert max(counts) - min(counts) <= 1 and sum(counts) == 100


def test_an_area_on_a_log_axis_starts_with_its_line(tmp_path):
    t = _table("xy", [[[40.0], [25.0], [35.0], [60.0]]], xs=[0.0, 0.1, 1.0, 10.0])
    g = _graph(t, "xy_area", {"x": {"log": True, "min": 0.001, "max": 10.0}})
    g.series[0].fill = (10, 200, 30, 255)
    im, lay = _image(g, tmp_path / "a.png"), qt.layout(g)
    first = min(x for x in range(im.width()) for y in range(im.height()) if im.pixelColor(x, y).getRgb()[:3] == (10, 200, 30))
    assert first >= lay.x(0.1) - 2


def test_bars_at_x_zero_do_not_thin_the_others_on_a_log_axis():
    def unit(xs):
        g = _graph(_table("xy", [[[float(k + 1)] for k in range(len(xs))]], xs=xs), "xy_bars", {"x": {"log": True}})
        return g.series[0].width * qt._unit(qt.layout(g), g.series[0])

    assert unit([0.0, 0.03, 0.3, 3.0, 30.0]) > 0.3 * unit([0.03, 0.3, 3.0, 30.0]) > 2


def test_a_broken_value_axis_on_its_side_keeps_every_bar(monkeypatch):
    extra = [M._axis(50, 0, 4, 1, 600), M._axis(51, 6, 12, 2, 900), M._axis(52, 0, 100, 10),
             M._axis(60, 0, 2, 1), M._axis(1, 0, 100, 10), M._axis(2, 0, 100, 10)]
    g = M._draw(monkeypatch, M._grouped(), M.GROUPED_H, [M._plot(j, 1, points=False, arrange=j) for j in range(2)],
                extra=[*extra, *(M._Chunk(0x00A5, bytes(40)) for _ in range(3))])
    assert g.horizontal and (g.y_axis.min, g.y_axis.max) == (0, 12)
