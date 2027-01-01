"""Borders of symbols and pies, legends, and stored ranges after an undone save, as Prism itself showed them
(docs/format/findings.md, E-borders-prism)."""

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_saving_again import _without_own

from refract.formats import open_document
from refract.formats.pcff import walker
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.render import qt
from refract.render.model import Series
from refract.stats import multiple_t, one_sample, two_sample
from refract.ui.document import Document

RED, GREEN = (255, 0, 0), (0, 170, 0)


@pytest.fixture(autouse=True)
def app():
    return qt.ensure_app()


def written(tmp_path, kind, style, sets):
    """A formatted graph, and the same one as Prism's copy holds it."""
    d = Document.new()
    d.new_graph_style = ""
    d.add_table(T.make(kind, "Data", sample=True))
    ng = d.add_native_graph(d.project.tables[-1])
    d.set_native_options(ng, style=style, error="sd", format={"sets": sets})
    d.save(str(tmp_path / "b.prism"))
    p = _without_own(str(tmp_path / "b.prism"))
    return d, d.native_graph(ng), p.prism_graph(len(p.project.graphs) - 1)


def near(color, want):
    return color is not None and all(abs(a - b) <= 60 for a, b in zip(color[:3], want, strict=True))


@pytest.mark.parametrize("kind, style", [("xy", "xy_points"), ("xy", "xy_points_line"), ("column", "col_scatter"),
                                         ("column", "col_means"), ("grouped", "grp_means"), ("grouped", "grp_scatter")])
def test_symbol_borders_are_written(tmp_path, kind, style):
    d, own, prism = written(tmp_path, kind, style, {"0": {"border": "#ff0000", "border_width": 2.88},
                                                    "1": {"border": "#00aa00"}})
    for g in (own, prism):
        a, b = g.series[:2]
        assert near(a.symbol_border, RED) and a.symbol_border_width == pytest.approx(2.88)
        assert near(b.symbol_border, GREEN) and b.symbol_border_width == pytest.approx(1.44)  # Prism's default
    assert [s.symbol for s in prism.series] == [s.symbol for s in own.series]
    assert not any("border" in x for x in d.last_report)


def test_a_symbol_border_can_be_taken_off(tmp_path):
    _d, own, prism = written(tmp_path, "xy", "xy_points", {"0": {"border": "#ff0000", "border_width": 0}})
    assert own.series[0].symbol_border is None and prism.series[0].symbol_border is None


@pytest.mark.parametrize("style", ["pie", "donut", "pow_stacked"])
def test_pie_borders_are_written(tmp_path, style):
    d, own, prism = written(tmp_path, "parts_of_whole", style, {"0": {"border": "#ff0000"}})
    for g in (own, prism):
        assert near(g.series[0].symbol_border, RED) and g.series[0].border_width == pytest.approx(1.44)
    assert not any("border" in x for x in d.last_report)
    d, own, prism = written(tmp_path, "parts_of_whole", style, {"0": {"border_width": 0}})
    assert not own.series[0].border_width and not prism.series[0].border_width


@pytest.mark.parametrize("width, drawn", [(0.3, 0.72), (2, 2.16), (3, 2.88), (4, 4.32), (6, 5.04)])
def test_a_pie_border_width_is_written(tmp_path, width, drawn):
    """As Prism 11.1 drew them: steps of 0.72 pt, and nothing wider than 5.04 (E-pie-width)."""
    d, own, prism = written(tmp_path, "parts_of_whole", "pie", {"0": {"border": "#ff0000", "border_width": width}})
    assert own.series[0].border_width == width and prism.series[0].border_width == pytest.approx(drawn)
    assert any("widest Prism draws" in x for x in d.last_report) == (width > 5.4)


def test_a_pies_legend_has_the_rows_titles(tmp_path):
    d, _own, prism = written(tmp_path, "parts_of_whole", "pie", {"0": {"border": "#ff0000"}})
    titles = d.project.tables[-1].row_titles.subcolumns[0]
    assert [t for t in prism.legend_texts if t] == [t for t in titles if t]
    assert [f is not None for f in prism.legend_fills] == [bool(t) for t in prism.legend_texts]


def test_lines_between_the_slices(tmp_path):
    _d, own, _prism = written(tmp_path, "parts_of_whole", "pie", {})
    plain = qt.to_image(own, 1.0)
    own.series[0].slice_border = (0, 0, 255, 255)
    assert qt.to_image(own, 1.0) != plain


def test_connected_means_have_their_line_in_the_legend(tmp_path):
    _d, own, _prism = written(tmp_path, "grouped", "grp_means", {})
    assert own.family == "grouped" and isinstance(own.series[0], Series)
    plain = qt.to_image(own, 1.0)
    lay = qt.layout(own)
    cx, cy, _tx = lay.legend[0]
    own.series[0].connect = True
    joined = qt.to_image(own, 1.0)
    x, y = round(cx - 7), round(cy)
    assert any(plain.pixel(x, y + k) != joined.pixel(x, y + k) for k in (-1, 0, 1))


# ------------------------------------------------------------ saved, then undone
def test_the_stored_range_is_back_once_a_saved_edit_is_undone(tmp_path):
    d = Document.new()
    d.new_graph_style = ""
    d.add_table(T.make("xy", "Data", sample=True))
    ng = d.add_native_graph(d.project.tables[-1])
    d.set_native_options(ng, style="xy_points", error="sd", format={"y": {"min": -20.0, "max": 90.0, "tick": 10.0}})
    d.save(str(tmp_path / "r.prism"))
    arc = ZipArchive.open(str(tmp_path / "r.prism"))
    for name in [n for n in arc.names() if n.startswith("x-refract/")]:  # a file of Prism's own
        arc.remove(name)
    (tmp_path / "r.prism").write_bytes(arc.to_bytes())
    d = Document.open(str(tmp_path / "r.prism"))
    i = len(d.project.graphs) - 1
    t = d.project.tables[-1]

    def edited():
        return d._prism_graph_edited(i)

    assert not edited()
    was = t.datasets[0].subcolumns[0][0]
    d.set_cells(t, [(t.datasets[0], 0, 0, "33")], "Edit")
    assert edited()
    d.save(str(tmp_path / "r2.prism"))
    assert edited()  # Prism has not drawn it with these data
    d.undo.undo()
    assert t.datasets[0].subcolumns[0][0] == was and not edited()
    assert qt.resolve_axes(d.prism_graph(i))[1][:2] == pytest.approx((-20.0, 90.0))
    d.undo.redo()
    assert edited()
    d.undo.undo()
    d.save(str(tmp_path / "r3.prism"))
    assert not d._stale and not Document.open(str(tmp_path / "r3.prism"))._prism_graph_edited(i)


# ------------------------------------------------------------------ Wilcoxon
def test_wilcoxon_when_nothing_differs():
    """No test, as Prism stores it; and such a row counts in no correction for multiple comparisons."""
    same = {"status": "VALID", "wilcoxonTest": {"status": "EQUAL_VALUES"}}
    assert two_sample.wilcoxon([4, 5, 6], [4, 5, 6]) == {"wilcoxonTestModel": same}
    assert one_sample.wilcoxon_signed_rank([5, 5, 5, 5], 5)["wilcoxonTestModel"] == same
    a, b = [[4, 1, 2], [5, 2, 3], [6, 4, 5]], [[4, 2, 3], [5, 4, 3], [6, 5, 9]]
    out = multiple_t.multiple_t({"test": "MULTIPLE_WILCOXON_TESTS", "multipleComparisons": {"type": "FDR"}}, a, b,
                                ["a", "b", "c"])
    assert out["summary"]["validTestCount"] == 2
    q = [v for r in out["rows"].values() for k, v in r["value"].items() if k == "qValue"]
    assert [x["value"] for x in q] == pytest.approx([0.505, 0.505])  # Prism's


def test_pratts_method():
    """Prism's own numbers with and without "usePrattMethod" for differences 0, 2, -1, 4, 0, 5, 3, 7."""
    a = [0.0] * 8
    b = [0, 2, -1, 4, 0, 5, 3, 7]
    m = two_sample.wilcoxon(a, b, pratt=True)["wilcoxonTestModel"]["wilcoxonTest"]
    assert (abs(m["positiveRanksSum"]), abs(m["negativeRanksSum"])) in ((30, 3), (3, 30))
    assert m["pValueExact"]["value"] == pytest.approx(0.0625)
    assert m["pValueApproximate"]["value"] == pytest.approx(0.06531570574373718)
    m = two_sample.wilcoxon(a, b)["wilcoxonTestModel"]["wilcoxonTest"]
    assert (abs(m["positiveRanksSum"]), abs(m["negativeRanksSum"])) in ((20, 1), (1, 20))
    assert m["pValueApproximate"]["value"] == pytest.approx(0.05917206782592343)


def test_every_blob_stays_well_formed(tmp_path):
    written(tmp_path, "xy", "xy_points", {"0": {"border": "#ff0000", "border_width": 3}})
    for g in open_document(str(tmp_path / "b.prism")).graphs:
        assert walker.serialize(walker.parse(g.blob)) == g.blob


def test_separated_and_stacked_bars_look_as_prisms(tmp_path):
    _d, own, prism = written(tmp_path, "grouped", "grp_bars_points_sep", {})
    assert own.places == prism.places == pytest.approx([0, 1, 2, 11 / 3, 14 / 3, 17 / 3]) and own.series[0].fill[3] == 128  # half black, as Prism's
    for style in ("grp_stacked", "grp_bars_sep", "grp_bars_points_sep"):
        _d, own, prism = written(tmp_path, "grouped", style, {})
        assert {s.border_width for s in own.series if s.kind == "bar"} == {1.44}, style
        assert all(s.border_width == pytest.approx(1.44) for s in prism.series if s.kind == "bar"), style
