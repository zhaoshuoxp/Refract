"""What is saved is what was shown: freezing, formatting, renaming and deleting, then saving, reopening, undoing and
saving again."""

import json
import os
import shutil

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.model.document import to_number
from refract.render import qt
from refract.stats import catalog as C
from refract.ui.document import Document

CORPUS = os.path.join(os.path.dirname(__file__), "..", "corpus")
REFERENCE = os.path.join(CORPUS, "auto", "typeref", "type_reference", "input.prism")
SAMPLES = os.path.join(CORPUS, "auto", "compare_samples")


@pytest.fixture(autouse=True)
def app():
    return qt.ensure_app()


def local(*parts):
    path = os.path.join(CORPUS, *parts)
    if not os.path.exists(path):
        pytest.skip("local sample")
    return path


def opened(tmp_path, *parts):
    path = str(tmp_path / "in.prism")
    shutil.copy(local(*parts), path)
    return Document.open(path)


def again(doc, tmp_path, name="out.prism"):
    doc.save(str(tmp_path / name))
    return Document.open(str(tmp_path / name))


def new(kind="column"):
    d = Document.new()
    d.new_graph_style = "default"
    t = T.make(kind, "Data", sample=True)
    d.add_table(t)
    return d, t, d.project.native_graphs[0]


# ------------------------------------------------------------------ freezing
def _analysis(d):
    """One whose results Prism stored for the data as they are, and a way to change those data."""
    a = next(a for a in d.project.analyses if d.stored_is_current(a) and d.source_of(a) is not None)
    t = d.source_of(a)[0]
    ds = t.datasets[0]
    r = next(i for i, c in enumerate(ds.subcolumns[0]) if c.strip())
    return a, lambda v: d.set_cells(t, [(ds, 0, r, v)])


def test_results_unfrozen_after_an_edit_are_not_the_old_ones(tmp_path):
    d = opened(tmp_path, "manual", "batch4_samples.prism")
    a, edit = _analysis(d)
    d.freeze(a, True)
    edit("77777")
    d.save(str(tmp_path / "a.prism"))
    for doc in (d, Document.open(str(tmp_path / "a.prism"))):
        b = next(x for x in doc.project.analyses if x.uid == a.uid)
        assert doc.marks(b).frozen and doc.stored_is_current(b)
        doc.freeze(b, False)
        assert not doc.stored_is_current(b)
        doc.save(str(tmp_path / "b.prism"))
        c = next(x for x in Document.open(str(tmp_path / "b.prism")).project.analyses if x.uid == a.uid)
        assert not c.results.get("content")  # nor does Prism show them as this data's


def test_an_analysis_frozen_again_after_an_edit_is_saved_so(tmp_path):
    d = opened(tmp_path, "manual", "batch4_samples.prism")
    a, edit = _analysis(d)
    d.freeze(a, True)
    d.save(str(tmp_path / "a.prism"))
    edit("77777")
    d.freeze(a, False)
    d.freeze(a, True)
    r = again(d, tmp_path)
    b = next(x for x in r.project.analyses if x.uid == a.uid)
    assert r.marks(b).frozen
    assert json.dumps(r.results(b), default=str, sort_keys=True) == json.dumps(d.results(a), default=str, sort_keys=True)
    assert not (r.stored_is_current(b) and b.results.get("content") == opened(
        tmp_path, "manual", "batch4_samples.prism").project.analyses[d.project.analyses.index(a)].results.get("content"))


def test_a_frozen_graphs_linked_text_stays(tmp_path):
    d, t, ng = new()
    a = d.add_analysis(t, C.by_key("column_stats"), {})
    from refract.render import links

    page = links.pages(a, d.results)[0]
    pi, ti, ri = next((0, i, k) for i, tb in enumerate(page.tables) for k, r in enumerate(tb.rows) if r.label == "Mean")
    link = links.to_cell(d.project, a, d.results, pi, ti, ri, 0)
    d.set_native_options(ng, format={"notes": [{"text": "?", "x": 1.0, "y": 1.0, "link": link}]})
    shown = lambda: next(str(x["text"]) for x in d.native_graph(ng).annotations if x["kind"] == "text")
    before = shown()
    d.freeze(ng, True)
    d.set_cell(t, t.datasets[0], 0, 0, "999")
    assert before.startswith("Mean") and shown() == before
    d.freeze(ng, False)
    assert shown() != before


# ------------------------------------------------------------------ graphs of a file
def test_an_edited_graph_looks_the_same_after_reopening(tmp_path):
    from refract.render import from_prism as FP

    d = opened(tmp_path, "auto", "compare_samples", "Geometric_mean", "resaved.prism")
    first = qt.resolve_axes(d.prism_graph(0))
    t = FP.source_tables(d.project, 0, d.archive)[0]
    ds = t.datasets[0]
    s, r = next((s, r) for s, c in enumerate(ds.subcolumns) for r, v in enumerate(c) if to_number(v) is not None)
    d.set_cells(t, [(ds, s, r, repr(to_number(ds.subcolumns[s][r]) * 6 + 5))])
    edited = qt.resolve_axes(d.prism_graph(0))
    d.undo.undo()
    assert qt.resolve_axes(d.prism_graph(0)) == first
    d.undo.redo()
    d = again(d, tmp_path)
    assert qt.resolve_axes(d.prism_graph(0)) == edited == first  # still fits: Prism's axis stays
    t = FP.source_tables(d.project, 0, d.archive)[0]
    d.set_cells(t, [(t.datasets[0], s, r, "123456")])
    edited = qt.resolve_axes(d.prism_graph(0))
    assert edited != first
    d = again(again(d, tmp_path), tmp_path)
    assert qt.resolve_axes(d.prism_graph(0)) == edited


@pytest.mark.parametrize("name", ["Gene_Expression", "Cox_Sample_Data"])
def test_formatting_a_result_graph_does_not_stop_saving(tmp_path, name):
    d = opened(tmp_path, "auto", "compare_samples", name, "resaved.prism")
    i = next(i for i, g in enumerate(d.project.graphs) if g.blob and g.blob[:8] != b"PCFFGRA4")
    d.set_prism_format(i, {"title": "Mine"})
    assert again(d, tmp_path).prism_format(i) == {"title": "Mine"}


def test_a_survival_table_can_be_edited_and_saved_after_its_graph_was_formatted(tmp_path):
    d, *_ = new("survival")
    d = again(d, tmp_path)
    ng = d.project.native_graphs[0]
    d.set_native_options(ng, format={**ng.format, "title": "New"})
    d.save(str(tmp_path / "out.prism"))
    ds = ng.table.datasets[0]
    r = next(i for i, v in enumerate(ds.subcolumns[0]) if v.strip())
    for value in ("0", "1"):
        d.set_cells(ng.table, [(ds, 0, r, value)])
        d.save(str(tmp_path / "out.prism"))
    assert Document.open(str(tmp_path / "out.prism")).project.native_graphs[0].table.datasets[0].subcolumns[0][r] == "1"


def _without_own(path):
    """The file as another program leaves it: what Prism's own graph holds is all there is."""
    arc = ZipArchive.open(path)
    for name in ("x-refract/formats.json", "x-refract/stale.json"):
        if arc.has(name):
            arc.remove(name)
    with open(path, "wb") as f:
        f.write(arc.to_bytes())
    return Document.open(path)


def test_prisms_copy_gets_the_colour_of_the_same_data_set(tmp_path):
    d = opened(tmp_path, "auto", "typeref", "type_reference", "input.prism")
    n = 0
    for i in range(len(d.project.graphs)):
        doc = opened(tmp_path, "auto", "typeref", "type_reference", "input.prism")
        g = doc.prism_graph(i)
        if g.family not in ("xy", "column", "grouped") or len(g.series) < 2:
            continue
        look = [(s.fill, s.color, s.point_color, s.line_color) for s in g.series]
        doc.set_prism_format(i, {"sets": {"0": {"fill": "#ff00aa", "color": "#ff00aa"}}})
        doc.save(str(tmp_path / "c.prism"))
        b = _without_own(str(tmp_path / "c.prism")).prism_graph(i)
        after = [(s.fill, s.color, s.point_color, s.line_color) for s in b.series]
        changed = {s.title for s, x, y in zip(g.series, look, after) if x != y}
        assert changed <= {g.series[0].title}, (i, doc.project.graphs[i].title, changed)
        n += 1
    assert n > 10


def test_prisms_copy_gets_titles_range_and_kind(tmp_path):
    """Of every type of graph: upright, on its side, with a title Prism had hidden, a donut, bars without points."""
    path = local("auto", "typeref", "type_reference", "input.prism")
    n = 0
    for i in range(len(Document.open(path).project.graphs)):
        doc = opened(tmp_path, "auto", "typeref", "type_reference", "input.prism")
        g = doc.prism_graph(i)
        if not g.series or not (doc.project.graphs[i].blob or b"").startswith(b"PCFFGRA4"):
            continue
        name = doc.project.graphs[i].title
        fmt = {"title": "TT", "sets": {"0": {"fill": "#ff00aa"}}}
        lo, hi, tick = qt.resolve_axes(g)[1]
        if g.family != "pie":
            fmt |= {"x": {"title": "XX"}, "y": {"title": "YY"}}
            if not g.y_axis.log and not g.y_axis.probability:
                fmt["y"] |= {"min": lo - tick, "max": hi + tick}
        doc.set_prism_format(i, fmt)
        doc.save(str(tmp_path / "c.prism"))
        b = _without_own(str(tmp_path / "c.prism")).prism_graph(i)
        assert str(b.title) == "TT" and (b.family, b.horizontal, b.series[0].hole) == \
            (g.family, g.horizontal, g.series[0].hole), name
        assert [s.pattern for s in b.series] == [s.pattern for s in g.series], name
        if "y" in fmt:
            assert (str(b.x_axis.title), str(b.y_axis.title)) == ("XX", "YY"), name
            if "min" in fmt["y"]:
                assert qt.resolve_axes(b)[1][:2] == pytest.approx((lo - tick, hi + tick)), name
        n += 1
    assert n > 15


def test_the_range_goes_to_the_axis_that_is_drawn(tmp_path):
    """Every data set on the right Y axis: that axis's scale is the graph's."""
    path = local("probe_layout", "resaved_14", "input.prism")
    shutil.copy(path, tmp_path / "in.prism")
    d = Document.open(str(tmp_path / "in.prism"))
    assert d.prism_graph(1).right_axis is not None
    d.set_prism_format(1, {"y": {"min": -9.0, "max": 9.0}})
    d.save(str(tmp_path / "o.prism"))
    assert qt.resolve_axes(_without_own(str(tmp_path / "o.prism")).prism_graph(1))[1][:2] == (-9.0, 9.0)


def test_what_prisms_copy_cannot_take_is_reported(tmp_path):
    d = opened(tmp_path, "auto", "compare_samples", "Area_fills", "resaved.prism")
    d.set_prism_format(0, {"sets": {"0": {"connect": False}}})
    d.save(str(tmp_path / "o.prism"))
    assert any("connecting line" in x for x in d.last_report)


# ------------------------------------------------------------------ sheets
def test_a_deleted_graph_does_not_come_back_as_prisms_copy(tmp_path):
    d, *_ = new()
    d = again(d, tmp_path)
    assert d.graph_refs()
    d.delete_sheet("ngraphs", 0)
    assert not [r for r in d.graph_refs()] and not again(d, tmp_path).graph_refs()


def test_a_deleted_data_set_undone_after_saving_is_the_same_file_again(tmp_path):
    d = opened(tmp_path, "auto", "typeref", "type_reference", "input.prism")
    t = next(t for t in d.project.tables if not t.is_result and len(t.datasets) > 1 and t.kind != "nested")
    x = t.datasets[0]
    was = json.loads(d.archive.read(f"data/sets/{x.uid}.json"))
    d.delete_datasets(t, [x])
    d.save(str(tmp_path / "a.prism"))
    d.undo.undo()
    d.save(str(tmp_path / "b.prism"))
    assert json.loads(ZipArchive.open(str(tmp_path / "b.prism")).read(f"data/sets/{x.uid}.json")) == was


def test_prisms_copy_of_a_linked_text_follows(tmp_path):
    from refract.formats.pcff.walker import parse
    from refract.render import from_prism as FP

    d = opened(tmp_path, "auto", "typeref", "type_reference", "input.prism")
    t = FP.source_tables(d.project, 0, d.archive)[0]
    d.set_prism_format(0, {"notes": [{"text": "?", "x": 50.0, "y": 50.0, "link": {"kind": "table"}}]})
    d.save(str(tmp_path / "a.prism"))
    d.rename_table(t, "Renamed table")
    d.save(str(tmp_path / "a.prism"))
    blob = ZipArchive.open(str(tmp_path / "a.prism")).read(f"graphs/{d.project.graphs[0].uid}/data.bin")
    assert any("Renamed table" in str(v[0]) for v in FP.text_objects(parse(blob)).values())


# ------------------------------------------------------------------ the command line
def test_anonymize_leaves_no_personal_text(tmp_path):
    from refract import anonymize as A
    from refract.formats import bundle as B
    from refract.formats import sheet_marks as SM

    shutil.copy(local("auto", "compare_samples", "Geometric_mean", "resaved.prism"), tmp_path / "in.prism")
    path = str(tmp_path / "in.prism")
    arc = ZipArchive.open(path)
    info = next(n for n in arc.names() if n.startswith("info/") and n.endswith("sheet.json"))

    def fill(j):
        for c in j["constants"]:
            name = c["name"].get("string") if isinstance(c["name"], dict) else c["name"]
            if name in A.PERSONAL:
                c["value"] = "ZZsomebody"
    B.edit_json(arc, info, fill)
    arc.save(path)
    d = Document.open(path)
    sheet = d.project.infos[0]
    note = {"text": "ZZsomebody", "x": 30.0, "y": 30.0, "link": {"kind": "info", "sheet": sheet.title, "name": "Experimenter"}}
    d.set_prism_format(0, {"notes": [note]})
    ng = d.add_native_graph(d.project.tables[0])
    d.set_native_options(ng, format={**ng.format, "notes": [note]})
    for s in (d.project.tables[0], ng, sheet):
        d.set_marks(s, "note", notes=(SM.Note("ZZsomebody was here"),))
    d.save(path)
    arc = ZipArchive.open(path)
    held = lambda: [n for n in arc.names() for x in (b"ZZsomebody", "ZZsomebody".encode("utf-16-le")) if x in arc.read(n)]
    assert held()
    A.anonymize(arc)
    assert held() == []
    with open(tmp_path / "anon.prism", "wb") as f:
        f.write(arc.to_bytes())
    r = Document.open(str(tmp_path / "anon.prism"))
    assert r.prism_format(0) and len(r.project.native_graphs) == 1 and not r.modified


def test_a_wrong_file_is_one_line(tmp_path, capsys):
    from refract.cli import main

    (tmp_path / "bad.prism").write_bytes(b"not a project")
    for args in (["inspect", str(tmp_path / "bad.prism")], ["inspect", str(tmp_path / "missing.prism")]):
        try:
            code = main(args)
        except SystemExit as e:
            code = e.code
        assert code
        out = capsys.readouterr()
        assert "Traceback" not in out.err + out.out


def test_verify_accepts_a_result_table_without_its_last_empty_columns(capsys):
    from refract.cli import main

    assert main(["verify", local("auto", "er2", "prism", "er2", "resaved.prism")]) == 0
