"""The compact letter display as Prism's own: written as the switch Prism draws it from, read from its files."""

import os

import pytest

from refract.formats import prism_letters as PL
from refract.formats.pcff.walker import parse, serialize
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.stats import catalog as C
from refract.ui.document import Document

SAMPLE = "corpus/auto/letters/prism_letters.prism"  # Refract's graphs of sample data, with the letters Prism drew
needs_sample = pytest.mark.skipif(not os.path.exists(SAMPLE), reason="local sample")


@pytest.fixture(autouse=True)
def _app():
    from refract.render import qt

    qt.ensure_app()


def _analysis(d, t, key, compare):
    c = C.by_key(key)
    return d.add_analysis(t, c, {**C.initial(c, t), "compare": compare}, None)


def _made(compare="ALL_VS_ALL"):
    """A column and a grouped table with the ANOVAs that compare every mean, and a graph of each."""
    d = Document.new()
    t, g = T.make("column", "C", sample=True), T.make("grouped", "G", sample=True)
    out = [d]
    for x, style in ((t, "col_scatter_bar"), (g, "grp_bars")):
        d.add_table(x, with_graph=False)
        out.append(d.add_native_graph(x, x.title, style=style))
    _analysis(d, t, "one_way", compare)
    _analysis(d, g, "two_way", "COMPARE_CELLS")
    return out


def _chunks(path, uid):
    return parse(ZipArchive.open(path).read(f"graphs/{uid}/data.bin"))


def test_each_graph_names_itself_and_its_analysis(tmp_path):
    d, c, g = _made()
    d.set_native_options(c, format={"letters": {"case": "lower"}})
    d.set_native_options(g, format={"letters": {"case": "number"}})
    path = str(tmp_path / "a.prism")
    d.save(path)
    assert not any("letter" in x for x in d.last_report)
    one, two = _chunks(path, c.prism_uid), _chunks(path, g.prism_uid)
    assert PL.read(one) == {"case": "lower", "analysis": 0} and PL.read(two) == {"case": "number", "analysis": 1}
    for ch in (one, two):
        rec, number = PL._switch(ch).payload, next(x for x in ch if x.tag == 0x8012).payload
        assert rec[PL.GRAPH:PL.GRAPH + 2] == number[:2]
    before = ZipArchive.open(path).read(f"graphs/{c.prism_uid}/data.bin")
    d.save(path)  # nothing new
    assert ZipArchive.open(path).read(f"graphs/{c.prism_uid}/data.bin") == before
    d.set_native_options(c, format={})
    d.save(path)
    assert PL.read(_chunks(path, c.prism_uid)) is None


def test_without_such_an_analysis_or_with_other_wishes_the_report_says_so(tmp_path):
    d, c, g = _made("CONTROL_VS_ALL")
    d.set_native_options(c, format={"letters": {"case": "upper"}})
    d.set_native_options(g, format={"letters": {"case": "upper", "apart": "", "order": "smallest"}})
    d.save(str(tmp_path / "a.prism"))
    said = "\n".join(d.last_report)
    assert "C: the compact letter display (no analysis" in said and PL.read(_chunks(d.path, c.prism_uid)) is None
    assert "G: compact letter display: the first letter for the smallest mean and what stands between two letters" in said


def test_numbers_in_place_of_letters():
    from refract.render import letters

    assert [letters._number(x) for x in ("A", "B", "Z", "AA", "AB")] == ["1", "2", "26", "27", "28"]
    d, _c, g = _made()
    d.set_native_options(g, format={"letters": {"case": "number"}})
    assert sorted(b["label"] for b in d.native_graph(g).significance) == ["1", "1 2", "1 2", "2 3", "3", "4"]


def _texts(g):
    return [a["text"] for a in g.annotations if a["kind"] == "text" and a["text"]]


def _index(d, title):
    return next(i for i, g in enumerate(d.project.graphs) if g.title == title)


@needs_sample
def test_prisms_letters_follow_the_data():
    d = Document.open(SAMPLE)
    i = _index(d, "col_box")
    assert d.prism_letters(i) == {"case": "upper"} and _texts(d.prism_graph(i)) == ["C", "B", "A"]
    t = next(t for t in d.project.tables if t.title == "C" and not t.is_result)
    d.set_cells(t, [(t.datasets[0], 0, r, str(20 + r / 10)) for r in range(6)])  # the first group above the others
    g = d.prism_graph(i)
    assert _texts(g) == [] and [b["label"] for b in g.significance] == ["A", "C", "B"]


@needs_sample
def test_letters_of_a_files_graph_are_changed_and_taken_off(tmp_path):
    d = Document.open(SAMPLE)
    i, j = _index(d, "col_bars"), _index(d, "grp_bars")
    d.set_prism_format(i, {"letters": {"case": "lower"}})
    d.set_prism_format(j, {"letters": False})
    assert _texts(d.prism_graph(i)) == [] and [b["label"] for b in d.prism_graph(i).significance] == ["c", "b", "a"]
    assert _texts(d.prism_graph(j)) == [] and not d.prism_graph(j).significance
    path = str(tmp_path / "a.prism")
    d.save(path)
    first, second = (_chunks(path, d.project.graphs[k].uid) for k in (i, j))
    assert PL.read(first)["case"] == "lower" and not any(c.tag == PL.DRAWN for c in first)  # Prism draws them again
    assert PL.read(second) is None and not any(c.tag == 0x2C and c.payload[:3] == b"B C" for c in second)
    again = Document.open(path)
    assert again.prism_format(i) == {"letters": {"case": "lower"}} and again.prism_format(j) == {"letters": False}
    again.set_prism_format(j, {})
    again.save(path)
    assert ZipArchive.open(path).read(f"graphs/{d.project.graphs[j].uid}/data.bin") == \
        ZipArchive.open(SAMPLE).read(f"graphs/{d.project.graphs[j].uid}/data.bin")


@needs_sample
def test_a_texts_own_letters_stay():
    """Only as many texts as Prism says it drew, and only letters."""
    d = Document.open(SAMPLE)
    ch = parse(d.original_blobs[d.project.graphs[_index(d, "col_box")].uid])
    assert len(PL.text_ids(ch)) == 3
    at = PL._texts(ch)[0][0]
    c = next(x for x in ch[at:] if x.tag == 0x2C)
    c.payload = b"see text"
    assert len(PL.text_ids(parse(serialize(ch)))) == 2
