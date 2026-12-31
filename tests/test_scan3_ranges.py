"""Axis ranges of graphs from Prism files: never shown by Prism, or edited in Refract; and the %CV of row statistics."""

from __future__ import annotations

import struct

import pytest

from refract.formats.pcff import fields as F
from refract.formats.pcff import texts as TX
from refract.formats.pcff import walker
from refract.formats.prism_reader import _cv_of_sd
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.model.document import DataSet, DataTable
from refract.render import qt
from refract.render.model import Axis
from refract.render.result_tables import _filled
from refract.stats import transforms as TR
from refract.ui.document import Document


def of_prism(tmp_path, y_range=None, title=None) -> Document:
    """A column graph as a file of Prism's own holds it, with its automatic Y range (and title) replaced."""
    qt.ensure_app()
    d = Document.new()
    d.add_table(T.make("column", "Yields", sample=True))
    d.save(str(tmp_path / "a.prism"))
    arc = ZipArchive.open(str(tmp_path / "a.prism"))
    for name in [n for n in arc.names() if n.startswith("x-refract/")]:
        arc.remove(name)
    name = f"graphs/{d.project.graphs[0].uid}/data.bin" if d.project.graphs else \
        next(n for n in arc.names() if n.startswith("graphs/") and n.endswith("data.bin"))
    ch = walker.parse(arc.read(name))
    if y_range is not None:
        c = F.axis_settings(ch)[3]
        s = F.AxisSettings.read(c)
        s.min, s.max, s.major_tick = y_range
        s.write(c)
    if title is not None:
        tid = TX.graph_title_id(ch)
        assert TX.set_text(ch, tid, title)
        c = ch[TX.index(ch, tid)]
        flags = struct.unpack_from("<H", c.payload, 8)[0]
        c.payload = c.payload[:8] + struct.pack("<H", flags | TX.AUTO) + c.payload[10:]
    arc.put(name, walker.serialize(ch))
    arc.save(str(tmp_path / "b.prism"))
    return Document.open(str(tmp_path / "b.prism"))


def y_axis(g):
    return qt.resolve_axes(g)[1]


def test_a_graph_prism_never_showed_gets_an_automatic_axis_and_its_name(tmp_path):
    kept = of_prism(tmp_path).prism_graph(0)
    new = of_prism(tmp_path, (0.0, 100.0, 10.0), "Title").prism_graph(0)
    assert y_axis(new) == y_axis(kept) and y_axis(new)[1] < 100
    assert new.title == "Yields"


def test_a_small_edit_moves_no_axis(tmp_path):
    drawn = (0.0, 12.0, 3.0)  # not what Refract would choose
    d = of_prism(tmp_path, drawn)
    assert y_axis(d.prism_graph(0)) == drawn
    t = next(t for t in d.project.tables if not t.is_result)
    old = t.datasets[0].subcolumns[0][0]
    d.set_cell(t, t.datasets[0], 0, 0, str(float(old) + 0.01))
    assert y_axis(d.prism_graph(0)) == drawn
    d.save(str(tmp_path / "c.prism"))  # its data are not those Prism drew any more
    assert y_axis(d.prism_graph(0)) == drawn
    d.set_cell(t, t.datasets[0], 0, 0, "71")
    lo, hi, tick = y_axis(d.prism_graph(0))
    assert (lo, hi, tick) == (0.0, 80.0, 20.0)


def test_a_range_that_was_set_has_the_tick_prism_gives_it():
    assert qt._sane_range(Axis(min=0.0, max=500.0), 0.0, 10.0, 2.0) == (0.0, 500.0, 100.0)
    assert qt._sane_range(Axis(max=30.0), 0.0, 10.0, 2.0) == (0.0, 30.0, 10.0)
    assert qt._sane_range(Axis(min=0.0, max=500.0, tick=50.0), 0.0, 10.0, 2.0) == (0.0, 500.0, 50.0)
    assert qt._sane_range(Axis(), 0.0, 10.0, 2.5) == (0.0, 10.0, 2.5)


def test_the_variable_that_colours_the_points_stays_after_an_edit():
    source = DataTable("T", "multivariable", "y_single", [DataSet("A", [["1", "2"]]), DataSet("Kind", [["x", "y"]])], 2)
    stored = DataTable("PC scores", "multivariable", "y_single",
                       [DataSet("PC1", [["0", "0"]]), DataSet("Kind", [["x", "x"]]), DataSet("Gone", [["1", "1"]])], 2)
    out = {"sets": [("PC1", [[0.5, -0.5]]), ("PC2", [[0.0, 0.1]])], "x": None}
    t = _filled(stored, out, source)
    assert [(d.title, d.subcolumns[0]) for d in t.datasets] == [("PC1", ["0.5", "-0.5"]), ("Kind", ["x", "y"])]


def test_row_statistics_give_the_cv_that_prism_shows():
    table = {"title": "T", "sets": [{"title": str(i), "subs": [[v]]} for i, v in enumerate((1.0, 4.0, 3.0, 9.0))]}
    r = TR.row_statistics({"calc": {"statistics": "MEAN_WITH_CV"}}, table)
    mean, cv, n = (c[0] for c in r["sets"][0]["subs"])
    assert (mean, round(cv, 3), n) == (4.25, 80.081, 4.0)
    assert float(_cv_of_sd([["4.25", ""], ["3.4034296427770228", ""], ["4", ""]])[1][0]) == pytest.approx(80.081, abs=1e-3)
    assert _cv_of_sd([["0"], ["1"], ["4"]])[1] == [""]


@pytest.mark.parametrize(("form", "cells"), [
    ("y_cv_n", ["10", "20", "4"]), ("y_cv", ["10", "20"]), ("y_plus_minus", ["10", "2", "1"])])
def test_tables_of_means_with_an_error_can_be_saved(tmp_path, form, cells):
    d = Document.new()
    d.add_table(DataTable("T", "grouped", form, [DataSet("A", [[c] for c in cells])], 1))
    d.save(str(tmp_path / "t.prism"))
    t = Document.open(str(tmp_path / "t.prism")).project.tables[0]
    assert t.data_format == form and [c[0] for c in t.datasets[0].subcolumns] == cells
