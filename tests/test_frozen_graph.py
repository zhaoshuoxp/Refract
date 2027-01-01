"""Frozen graphs in the file Prism opens, and log axes as Prism draws them (docs/format/findings.md, "Frozen graphs";
E-frozen, E-log). The corpus files are Refract's own sample data, drawn and saved by Prism 11.1."""

import math
import os
import struct

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from refract.formats import bundle as B
from refract.formats import frozen_graph as FG
from refract.formats.pcff import fields as F
from refract.formats.pcff import walker
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.render import qt
from refract.ui.document import Document

HERE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus", "auto", "frozen")


@pytest.fixture(autouse=True)
def app():
    return qt.ensure_app()


def corpus(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        pytest.skip(f"no {path}")
    return Document.open(path)


def in_file(path):
    """title -> (frozen in the file, its records), of its graphs."""
    a = ZipArchive.open(str(path))
    out = {}
    for uid in B.get_json(a, "document.json")["sheets"]["graphs"]:
        j = B.get_json(a, f"graphs/{uid}/sheet.json")
        if a.has(f"graphs/{uid}/data.bin"):
            ch = walker.parse(a.read(f"graphs/{uid}/data.bin"))
            out[j["title"]] = (j.get("isFrozen") is True, [c.payload for c in ch if c.tag in (FG.TAG, FG.ROW_TAG)])
    return out


def edit(d):
    for t in d.project.tables:
        for ds in t.datasets if not t.is_result else ():
            d.set_cells(t, [(ds, 0, 0, "1"), (ds, 0, 1, "44")])


def test_a_graph_prism_drew_is_frozen_in_its_file_too(tmp_path):
    d = corpus("laid_out.prism")
    for g in d.project.graphs:
        d.freeze(g, True)
    path = str(tmp_path / "f.prism")
    d.save(path)
    assert [n.split(":")[0] for n in d.last_report] == ["x_rep"]  # the only kind in it that is not written
    frozen = in_file(path)
    assert [t for t, (on, rec) in frozen.items() if not on or not rec] == ["x_rep"]
    edit(d)
    d.save(path)  # the data move on, what the graphs show does not
    assert in_file(path) == frozen
    d = Document.open(path)
    assert all(d.marks(g).frozen for g in d.project.graphs)
    for g in d.project.graphs:
        d.freeze(g, False)
    d.save(path)
    assert not any(on or rec for on, rec in in_file(path).values())


def test_a_graph_unfrozen_in_prism_follows_its_data_here(tmp_path):
    d = corpus("laid_out.prism")
    g = d.project.graphs[0]
    d.freeze(g, True)
    path = str(tmp_path / "f.prism")
    d.save(path)
    a = ZipArchive.open(path)
    B.edit_json(a, f"graphs/{g.uid}/sheet.json", lambda j: j.pop("isFrozen"))
    a.save(path)
    d = Document.open(path)
    assert not d.marks(d.project.graphs[0]).frozen


@pytest.mark.parametrize("change", ["data", "title"])
def test_a_graph_prism_has_not_drawn_as_it_is_now_stays_frozen_for_refract_only(tmp_path, change):
    d = corpus("laid_out.prism")
    path = str(tmp_path / "f.prism")
    if change == "data":
        edit(d)
    else:
        for i in range(len(d.project.graphs)):
            d.set_prism_format(i, {"title": "Another title"})
    for g in d.project.graphs:
        d.freeze(g, True)
    d.save(path)
    assert len(d.last_report) >= len(d.project.graphs)
    assert not any(on for on, _rec in in_file(path).values())
    d = Document.open(path)
    assert all(d.marks(g).frozen for g in d.project.graphs)


def test_colours_do_not_keep_a_graph_from_being_frozen(tmp_path):
    d = corpus("laid_out.prism")
    d.set_prism_format(0, {"sets": {"0": {"color": "#c80000"}}})
    d.freeze(d.project.graphs[0], True)
    d.save(str(tmp_path / "f.prism"))
    assert next(iter(in_file(tmp_path / "f.prism").values()))[0]


@pytest.mark.parametrize("name, known", [("types_frozen.prism", 53), ("rest_frozen.prism", 28)])
def test_graphs_frozen_in_prism_are_taken_over(tmp_path, name, known):
    corpus(name)
    a = ZipArchive.open(os.path.join(HERE, name))
    for n in [n for n in a.names() if n.startswith("x-refract/")]:
        a.remove(n)
    a.save(str(tmp_path / "p.prism"))
    d = Document.open(str(tmp_path / "p.prism"))
    assert sum(d.marks(g).frozen for g in d.project.graphs) == known


def test_refracts_own_graphs_once_prism_has_drawn_them(tmp_path):
    d = corpus("refract_graphs.prism")
    for ng in d.project.native_graphs:
        d.freeze(ng, True)
    edit(d)
    d.save(str(tmp_path / "f.prism"))
    assert not d.last_report and all(on for on, _rec in in_file(tmp_path / "f.prism").values())
    d = Document.open(str(tmp_path / "f.prism"))
    assert all(d.marks(ng).frozen for ng in d.project.native_graphs)
    d.save(str(tmp_path / "g.prism"))
    assert in_file(tmp_path / "f.prism") == in_file(tmp_path / "g.prism")


def test_a_new_graph_is_not_frozen_in_the_file(tmp_path):
    d = Document.new()
    d.add_table(T.make("column", "C", sample=True))
    ng = d.add_native_graph(d.project.tables[-1])
    d.freeze(ng, True)
    d.save(str(tmp_path / "n.prism"))
    assert any("not drawn it yet" in n for n in d.last_report)
    assert not any(on for on, _rec in in_file(tmp_path / "n.prism").values())


# ------------------------------------------------------------------ log axes
@pytest.mark.parametrize("lo, hi", [(0.1, 1000), (1, 10), (10, 100)])
def test_a_log_axis_is_cached_in_exponents(tmp_path, lo, hi):
    """With the values there Prism put the X axis at 10 to the power of the minimum."""
    d = Document.new()
    d.new_graph_style = ""
    d.add_table(T.make("xy", "X", sample=True), with_graph=False)
    ng = d.add_native_graph(d.project.tables[-1], "log", style="xy_points_line")
    d.set_native_options(ng, style="xy_points_line", error="sd", format={"y": {"log": 10, "min": lo, "max": hi}})
    d.save(str(tmp_path / "l.prism"))
    a = ZipArchive.open(str(tmp_path / "l.prism"))
    ch = walker.parse(a.read(next(n for n in a.names() if n.startswith("graphs/") and n.endswith("data.bin"))))
    y = F.Axis.read(F.axes(ch)[1])
    a0, a1 = math.log10(lo), math.log10(hi)
    assert (y.draw_min, y.draw_max, y.cross, y.log) == pytest.approx((a0, a1, a0, 1))
    assert struct.unpack_from("<2d", F.axis_settings(ch)[3].payload, 62) == pytest.approx((a0, a0))


def test_column_bars_start_at_one_on_a_log_axis():
    s = qt.Scale(0.01, 100, 1, 200, 0, True)
    assert (s.foot(True), s.foot()) == (1.0, 0.01)
    assert qt.Scale(10, 1000, 1, 200, 0, True).foot(True) == 10
    assert qt.Scale(0.001, 0.9, 1, 200, 0, True).foot(True) == 1.0  # above the axis: the bars hang down from its end


def test_rows_are_joined_over_a_missing_value():
    d = corpus("laid_out.prism")
    i = next(i for i, g in enumerate(d.project.graphs) if g.title == "c_col_before_after")
    spans = {tuple(s.xs) for s in d.prism_graph(i).series if s.kind == "line"}
    assert (0.0, 2.0) in spans
