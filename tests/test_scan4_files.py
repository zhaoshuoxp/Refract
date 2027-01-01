"""Frozen graphs, letters and placed tables through edits here and in Prism (the scan before 0.9.2)."""

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_frozen_graph import corpus, edit, in_file
from test_placed_tables import OLD, SAMPLE, _drawing, _pages, _texts

from refract.formats import frozen_graph as FG
from refract.formats import prism_letters as PL
from refract.formats.pcff import walker
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.render import placed_tables as PT
from refract.render import qt
from refract.stats import catalog as C
from refract.ui.document import Document


@pytest.fixture(autouse=True)
def app():
    return qt.ensure_app()


def _graph(d, title):
    return next((i, g) for i, g in enumerate(d.project.graphs) if g.title == title)


def _put(path, uid, ch):
    a = ZipArchive.open(path)
    a.put(f"graphs/{uid}/data.bin", walker.serialize(ch))
    a.save(path)


def test_freezing_again_after_an_edit_does_not_leave_the_old_picture(tmp_path):
    d, path = corpus("laid_out.prism"), str(tmp_path / "a.prism")
    for g in d.project.graphs:
        d.freeze(g, True)
    d.save(path)
    was = {t for t, (frozen, _r) in in_file(path).items() if frozen}
    assert len(was) > 10
    for g in d.project.graphs:
        d.freeze(g, False)
    edit(d)
    for g in d.project.graphs:
        d.freeze(g, True)
    d.save(path)
    now = in_file(path)
    assert not any(now[t][0] for t in was)
    assert all(any(x.startswith(f"{t}: frozen in Refract (in Prism it follows") for x in d.last_report) for t in was)


def test_a_graph_frozen_again_in_prism_shows_its_new_data(tmp_path):
    d, path = corpus("laid_out.prism"), str(tmp_path / "a.prism")
    i, g = _graph(d, "c_col_bar")
    d.freeze(g, True)
    d.save(path)
    before = d.prism_graph(i).series[0].ys
    assert Document.open(path).prism_graph(i).series[0].ys == before
    e = Document.open(path)
    t = next(t for t in e.project.tables if t.title.startswith("C") and not t.is_result)
    e.set_cells(t, [(t.datasets[0], 0, r, str(30 + r)) for r in range(5)])
    e.freeze(e.project.graphs[i], False)
    new = e.prism_graph(i)
    ch = FG.frozen(new, FG.release(walker.parse(e.project.graphs[i].blob)), t)
    e.undo.undo()
    e.save(path)
    _put(path, g.uid, ch)  # as Prism freezes it
    f = Document.open(path)
    assert f.marks(f.project.graphs[i]).frozen and f.prism_graph(i).series[0].ys == new.series[0].ys != before


def test_what_stays_frozen_in_prism_is_reported_so(tmp_path):
    d, path = corpus("types_frozen.prism"), str(tmp_path / "a.prism")
    _i, g = _graph(d, "grp_rep_lines")
    d.freeze(g, True)
    edit(d)
    d.save(path)
    assert in_file(path)["grp_rep_lines"][0]
    assert any(x.startswith("grp_rep_lines") and "stays as it was frozen there" in x for x in d.last_report)


def test_an_axis_range_lets_go_a_graph_frozen_in_prism_with_unknown_data(tmp_path):
    d, path = corpus("types_frozen.prism"), str(tmp_path / "a.prism")
    i, _g = _graph(d, "grp_rep_lines")
    d.set_prism_format(i, {"y": {"min": 0, "max": 500}})
    d.save(path)
    assert in_file(path)["grp_rep_lines"] == (False, [])
    assert any("no longer frozen in Prism" in x for x in d.last_report)


@pytest.mark.parametrize("case", [None, "number"])
def test_letters_changed_in_prism_are_taken_in(tmp_path, case):
    d, t, path = Document.new(), T.make("column", "C", sample=True), str(tmp_path / "a.prism")
    d.add_table(t, with_graph=False)
    ng = d.add_native_graph(t, "C", style="col_scatter_bar")
    c = C.by_key("one_way")
    d.add_analysis(t, c, {**C.initial(c, t), "compare": "ALL_VS_ALL"}, None)
    d.set_native_options(ng, format={"letters": {"case": "lower"}})
    d.save(path)
    assert not Document.open(path).sync_report
    ch = walker.parse(ZipArchive.open(path).read(f"graphs/{ng.prism_uid}/data.bin"))
    PL.write(ch, case, PL.read(ch)["analysis"])
    _put(path, ng.prism_uid, ch)
    e = Document.open(path)
    assert "compact letter display" in e.sync_report[0]
    assert (e.project.native_graphs[0].format.get("letters") or {}).get("case") == case


@pytest.mark.skipif(not os.path.exists(SAMPLE), reason="local sample")
def test_a_placed_table_after_renaming_and_after_another_tables_edit(tmp_path):
    def shown(d, i):
        return [_texts(a["data"]) if a["data"] else None for a in d.prism_graph(i).annotations if a.get("table")]

    from refract.formats import bundle as B
    from refract.formats import graph_copy

    a = ZipArchive.open(SAMPLE)
    graph_copy.duplicate_family(a, B.get_json(a, "document.json")["sheets"]["data"][0])
    a.save(str(tmp_path / "two.prism"))
    d = Document.open(str(tmp_path / "two.prism"))
    before = shown(d, 1)
    t = next(t for t in d.project.tables if not t.is_result)
    d.rename_dataset(t, t.datasets[0], "Another name")
    assert shown(d, 0)[0] is not None and "11.79" in shown(d, 0)[0] and shown(d, 1) == before  # no number is new
    d.set_cells(t, [(t.datasets[0], 0, 0, "500")])
    for i in (0, 1):
        assert shown(d, i)[0] is None or "11.79" not in shown(d, i)[0]


def test_anonymizing_clears_a_placed_tables_texts():
    d = _drawing(["A", "B"], OLD)
    first = next(x for x in _texts(d) if x not in ("A", "B"))
    out = PT.without(d, lambda x: x.replace(first, ""))
    assert first not in _texts(out) and PT.without(d, lambda x: x) is d
    assert PT.unchanged([([_pages(OLD)], lambda: _pages(OLD))])
