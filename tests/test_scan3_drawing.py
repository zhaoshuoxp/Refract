"""What the third scan found in drawing, graph formatting and export (made-up data only)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.model.document import DataSet, DataTable, NativeGraph
from refract.render import build, formatting, magic, native, qt, schemes
from refract.render import graph_types as GT
from refract.render import prism_layout as PL
from refract.render.model import Graph, Series
from refract.ui.document import Document

RED, GREEN, BLUE = (255, 0, 0, 255), (0, 170, 0, 255), (0, 0, 255, 255)
COLORS = ["#ff0000", "#00aa00", "#0000ff"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    return qt.ensure_app()


@pytest.fixture(autouse=True)
def _app(app):
    return app


def xy_table(xs, sets):
    """sets: per data set, per row, the replicates."""
    n = max(len(r) for ds in sets for r in ds)
    return DataTable("Data", "xy", "y_replicates",
                     [DataSet(f"S{j + 1}", [[str(r[k]) if k < len(r) else "" for r in ds] for k in range(n)])
                      for j, ds in enumerate(sets)], len(xs), replicates=n,
                     x=DataSet("X", [[str(x) for x in xs]], role="X"))


def made(style, fmt=None, table=None):
    gt = GT.BY_KEY[style]
    t = table or T.make(gt.family, "Data", sample=True)
    d = Document.new()
    d.add_table(t, with_graph=False)
    ng = d.add_native_graph(t, title="Graph", style=style)
    ng.format = fmt or {}
    return d, ng


def drawn(style, fmt=None, table=None):
    d, ng = made(style, fmt, table)
    return d.native_graph(ng)


def same(a, b):
    return qt.to_image(a, 1.0) == qt.to_image(b, 1.0)


def pixels(img, near, off=40):
    """How many pixels have about this colour."""
    out = 0
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            out += all(abs(a - b) <= off for a, b in zip((c.red(), c.green(), c.blue()), near, strict=False))
    return out


# ------------------------------------------------------------------ export
def test_svg_keeps_what_is_cut_at_the_plot(tmp_path):
    from PySide6.QtSvg import QSvgGenerator

    if not hasattr(QSvgGenerator, "SvgVersion"):
        pytest.skip("this Qt writes no clip paths")
    g = drawn("grp_bars", {"sets": {"0": {"pattern": "/ bold"}}})
    qt.to_svg(g, str(tmp_path / "g.svg"))
    text = (tmp_path / "g.svg").read_text()
    assert "<clipPath" in text and "clip-path" in text


def test_the_colour_legend_of_a_heat_map_is_in_the_pdf(tmp_path):
    """Viewers that do not draw Qt's gradients left it blank: it is made of plain strips."""
    qt.to_pdf(drawn("grp_heat_viridis"), str(tmp_path / "g.pdf"))
    assert b"/ShadingType" not in (tmp_path / "g.pdf").read_bytes()
    pdfium = pytest.importorskip("pypdfium2")
    page = pdfium.PdfDocument(str(tmp_path / "g.pdf"))[0].render(scale=2).to_pil().convert("RGB")
    lay = qt.layout(drawn("grp_heat_viridis"))
    beside = page.crop((int(2 * lay.plot[2]) + 4, 0, page.width, page.height))
    assert len({c for _n, c in beside.getcolors(1 << 20) if max(c) - min(c) > 60}) > 50


def test_a_two_line_title_stays_off_the_row_names_of_a_heat_map():
    one, two = (qt.layout(drawn("grp_heat_viridis", {"y": {"title": x}})) for x in ("One", "One\nTwo\nThree"))
    assert two.plot[0] - two.y_title_baseline_x > one.plot[0] - one.y_title_baseline_x + 20


# ------------------------------------------------------------------ layouts from Prism
def test_a_prism_layout_shows_its_graphs_as_they_are_now(tmp_path, monkeypatch):
    d, _ng = made("col_bar")
    d.save(tmp_path / "f.prism")
    arc = ZipArchive.open(tmp_path / "f.prism")
    for name in [n for n in arc.names() if n.startswith("x-refract/")]:
        arc.remove(name)
    (tmp_path / "f.prism").write_bytes(arc.to_bytes())
    d = Document.open(tmp_path / "f.prism")
    d.project.graphs[0].fen = 7
    d.project.layouts.append(SimpleNamespace(title="L", blob=b"PCFFGRA4", uid="u"))
    monkeypatch.setattr(PL, "placed", lambda blob: [PL.Placed(7, (0.0, 0.0, 200.0, 200.0), None, None)])
    from refract.ui.layout_view import PrismLayoutView

    v = PrismLayoutView(d, 0)
    d.set_prism_format(0, {"title": "New title"})
    v.refresh()
    assert v.page.items[0].graph.title == "New title"
    v.export(str(tmp_path / "l.svg"))
    d.undo.undo()
    v.refresh()
    assert v.page.items[0].graph.title != "New title"
    v.export(str(tmp_path / "before.svg"))
    assert (tmp_path / "before.svg").read_text() != (tmp_path / "l.svg").read_text()


# ------------------------------------------------------------------ replicates as lines
@pytest.mark.parametrize("style, table", [
    ("grp_rep_lines", None), ("xy_rep_lines", xy_table([1, 2, 3], [[[1, 2], [2, 3], [3, 4]], [[5, 6], [6, 7], [7, 8]]]))])
def test_a_format_reaches_every_line_of_a_data_set(style, table):
    g = drawn(style, {"sets": {"1": {"color": "#ff0000", "line_width": 3.0}}}, table)
    first, second = (s.title for s in g.series[:2])
    assert first != second and len(g.series) > 2
    for s in g.series:
        assert (s.color == RED and s.line_width == 3.0) == (s.title == second)
    d, ng = made(style, None, table)
    fmt = schemes.apply({}, d.native_graph(ng), COLORS)
    assert set(fmt["sets"]) == {"0", "1"}
    ng.format = fmt
    g = d.native_graph(ng)
    assert {(s.title, s.color) for s in g.series} == {(first, RED), (second, GREEN)}


def test_a_click_on_any_replicate_is_on_its_data_set():
    g = drawn("grp_rep_lines")
    lay = qt.layout(g)
    s = next(s for s in g.series if s.part_of == 1)
    assert qt.hit(g, lay, lay.x(s.xs[0]), lay.y(s.ys[0])) == ("set", 1)


# ------------------------------------------------------------------ colour schemes
@pytest.mark.parametrize("style", ["col_box", "col_violin", "col_floating", "grp_box"])
def test_a_scheme_fills_boxes_and_leaves_their_lines(style):
    d, ng = made(style)
    was = d.native_graph(ng).series[0].color
    ng.format = schemes.apply({}, d.native_graph(ng), COLORS)
    s = d.native_graph(ng).series[0]
    assert s.fill == RED and s.color == was
    assert schemes.colors_of(d.native_graph(ng))[0] == "#ff0000"


@pytest.mark.parametrize("style", ["pie", "donut", "pow_stacked", "waffle"])
def test_a_scheme_colours_the_parts_of_a_whole(style):
    d, ng = made(style)
    ng.format = schemes.apply({}, d.native_graph(ng), COLORS)
    g = d.native_graph(ng)
    fills = [f for *_x, f in g.waffle["parts"]] if g.waffle else g.series[0].slice_fills
    assert fills[:4] == [RED, GREEN, BLUE, RED]
    if not g.waffle:
        assert g.legend_fills == fills[:len(g.legend_fills)]
    m = magic.match({}, drawn("pie"), magic.style_of(g, qt.layout(g)), ["colors"])
    assert m["slices"][:3] == COLORS


def test_the_slices_colours_are_written_for_prism(tmp_path):
    d, _ng = made("pie", {"slices": COLORS})
    d.save(tmp_path / "f.prism")
    arc = ZipArchive.open(tmp_path / "f.prism")
    for name in [n for n in arc.names() if n.startswith("x-refract/")]:
        arc.remove(name)
    (tmp_path / "f.prism").write_bytes(arc.to_bytes())
    fills = Document.open(tmp_path / "f.prism").prism_graph(0).series[0].slice_fills
    assert [max(range(3), key=lambda k: c[k]) for c in fills[:3]] == [0, 1, 2]
    assert not any("slice" in x for x in d.last_report)


@pytest.mark.parametrize("style, keys", [("grp_scatter", {"fill", "color"}), ("grp_means_line", {"fill", "color"}),
                                         ("grp_bars", {"fill"}), ("col_scatter_bar", {"fill"}), ("col_box", {"fill"})])
def test_the_default_scheme_colours_what_the_type_draws(style, keys):
    fmt = schemes.for_new(GT.BY_KEY[style].family, style, 4, COLORS)
    assert len(fmt["sets"]) == 4 and all(set(f) == keys for f in fmt["sets"].values())


def test_a_schemes_colours_follow_a_new_type(monkeypatch):
    from refract.ui import graph_wizard, schemes_dialog

    monkeypatch.setattr(schemes_dialog, "all_schemes", lambda: {"Mine": COLORS})
    _d, ng = made("grp_bars")
    ng.format = {"title": "T", "scheme": "Mine", **schemes.for_new("grouped", "grp_bars", len(ng.table.datasets), COLORS)}
    fmt = graph_wizard._scheme_kept(ng, "grp_scatter")["format"]
    assert fmt["sets"]["0"] == {"fill": "#ff0000", "color": "#ff0000"} and fmt["title"] == "T"
    ng.format["sets"]["0"]["fill"] = "#123456"  # changed by hand: left alone
    assert graph_wizard._scheme_kept(ng, "grp_scatter") == {}


def test_a_scheme_goes_to_bars_at_x_values_in_the_tables_order():
    d, ng = made("xy_bars")
    ng.format = schemes.apply({}, d.native_graph(ng), COLORS)
    fills = {s.title: s.fill for s in d.native_graph(ng).series}
    assert [fills[ds.title] for ds in ng.table.datasets[:2]] == [RED, GREEN]


# ------------------------------------------------------------------ the Format panel
@pytest.mark.parametrize("style", ["surv_ticks", "surv_steps_symbols"])
def test_a_staircase_takes_the_lines_colour_and_width(style):
    s = drawn(style, {"sets": {"0": {"line_color": "#ff0000", "line_width": 4.0}}}).series[0]
    assert qt.line_look(s) == (RED, 4.0)
    assert s.sizes is None or s.point_color != RED
    assert not same(drawn(style), drawn(style, {"sets": {"0": {"line_width": 4.0}}}))


@pytest.mark.parametrize("style", ["col_box", "col_violin", "col_floating", "col_box_h", "xy_area"])
def test_patterns_are_drawn_in_boxes_violins_and_areas(style):
    g = drawn(style, {"sets": {"0": {"fill": "#ffffff", "pattern": "x bold", "pattern_color": "#ff0000"}}})
    assert pixels(qt.to_image(g, 2.0), RED) > 20


def test_the_legend_shows_the_pattern():
    g = drawn("grp_bars", {"sets": {"0": {"fill": "#ffffff", "pattern": "x bold", "pattern_color": "#ff0000"}}})
    for s in g.series:
        s.ys = [None] * len(s.ys)
        s.err_lo = s.err_hi = []
    assert pixels(qt.to_image(g, 2.0), RED) > 10


def test_the_panel_offers_only_what_is_drawn(monkeypatch):
    from PySide6.QtWidgets import QWidget

    from refract.ui.object_panel import ObjectPanel

    def rows(style):
        view = SimpleNamespace(graph=drawn(style), change_object=lambda *_a: None, chosen_sets=list)
        p = ObjectPanel(view)
        p.show_for("set.0")
        return {w.objectName(): w for w in p.form_host.findChildren(QWidget) if w.objectName().startswith("panel_")}

    box, bars = rows("col_box"), rows("col_bar")
    assert not any("error" in k for k in box) and "panel_error_width" in bars
    assert box["panel_border_width"].value() == pytest.approx(qt.border_width(drawn("col_box").series[0]))
    assert bars["panel_error_width"].value() == pytest.approx(0.72)


# ------------------------------------------------------------------ smaller ones
@pytest.mark.parametrize("xs", [[1, 1], [7], [5000, 5000]])
def test_bars_at_one_x_value_stay_narrow(xs):
    g = drawn("xy_bars", None, xy_table(xs, [[[5 + k] for k in range(len(xs))]]))
    img = qt.to_image(g, 1.0)
    lay = qt.layout(g)
    y = int(lay.plot[3]) - 5
    black = sum(img.pixelColor(x, y).lightness() < 60 for x in range(int(lay.plot[0]) + 4, int(lay.plot[2])))
    assert 10 <= black <= 24


def test_long_value_labels_of_a_horizontal_graph_do_not_run_together():
    ax, sc = Graph(title="").y_axis, qt.Scale(-2000.0, 6000.0, 2000.0, 0.0, 90.0)
    m = qt._metrics(qt._font("Arial", 11.0, True))
    left_out = qt._unlabelled(ax, sc, m, 4.0)
    assert left_out and 0.0 not in left_out
    kept = [v for v in qt.axis_ticks(ax, sc) if v not in left_out]
    half = [qt.text_width(m, qt.tick_label(ax, v, 2000.0)) / 2 for v in kept]
    assert all(sc(b) - sc(a) >= p + q for a, b, p, q in zip(kept, kept[1:], half, half[1:], strict=False))
    assert not qt._unlabelled(ax, qt.Scale(0.0, 40.0, 10.0, 0.0, 200.0), m, 4.0)


def test_stars_of_a_horizontal_graph_stay_off_each_other():
    g = Graph(title="", family="column", categories=list("ABCD"), horizontal=True, y_length=100.0, series=[
        Series(c, "bar", [float(j)], [20.0], width=0.6) for j, c in enumerate("ABCD")])
    build.add_significance(g, [(0.0, 1.0, "****"), (1.0, 2.0, "****"), (2.0, 3.0, "****"), (0.0, 3.0, "****")],
                           build.BRACKET_LABEL_H)
    assert qt.labels_run_over(g)
    g.sig_turned = True
    boxes = [t.rect for t in qt.text_items(g, qt.layout(g)) if t.id.startswith("sig.")]
    assert len(boxes) == 4
    assert all(b[3] - b[1] > b[2] - b[0] for b in boxes)
    build.add_significance(g, [(0.0, 1.0, "****")], build.BRACKET_LABEL_H)
    g.sig_turned = False
    assert not qt.labels_run_over(g)


def test_the_legend_of_a_table_of_variables_follows_the_format():
    t = T.make("multivariable", "Data", sample=True)
    ng = NativeGraph("G", t, "mv_scatter", options={"x": "Age", "y": "Response", "color": "Sex"})
    g = native.graph(Document.new().project, ng)
    k = next(i for i, s in enumerate(g.series) if s.title == g.category_legend["entries"][0][0])
    formatting.apply(g, {"sets": {str(k): {"color": "#ff0000", "size": 9.0}}})
    assert g.category_legend["entries"][0][1:] == (RED, 9.0) and g.category_legend["entries"][1][1] != RED


def test_a_red_axis_leaves_the_legends_borders_black():
    g = drawn("grp_bars", {"axis_color": "#ff0000"})
    lay = qt.layout(g)
    img = qt.to_image(g, 2.0)
    beside = img.copy(int(2 * lay.plot[2]) + 10, 0, img.width(), img.height())
    assert pixels(beside, RED) == 0


def test_a_pie_is_as_large_as_either_length_says():
    for fmt in ({"width": 4.0}, {"height": 4.0}, {"width": 4.0, "height": 5.0}):
        g = drawn("pie", fmt)
        assert g.x_length == g.y_length == 4.0 * formatting.POINTS_PER_INCH
        lay = qt.layout(g)
        assert lay.plot[1] + g.annotations[0]["top"] > lay.plot[3]  # "Total=" below it


def test_a_pies_title_has_its_lines_under_each_other():
    one, two = (qt.layout(drawn("pie", {"title": x})) for x in ("First", "First\nSecond"))
    assert two.height > one.height + 10 and two.plot[1] > one.plot[1] + 10


def test_an_area_is_filled_in_its_own_colour(monkeypatch, tmp_path):
    """A Prism graph's area has a fill of its own beside the colour of its line and symbols."""
    d, _ng = made("xy_area", {"sets": {"0": {"fill": "#0000ff", "color": "#ff0000"}}})
    d.save(tmp_path / "f.prism")
    arc = ZipArchive.open(tmp_path / "f.prism")
    for name in [n for n in arc.names() if n.startswith("x-refract/")]:
        arc.remove(name)
    (tmp_path / "f.prism").write_bytes(arc.to_bytes())
    s = Document.open(tmp_path / "f.prism").prism_graph(0).series[0]
    assert s.fill_area and s.fill[2] > 200 > s.fill[0] and s.color[0] > 200
