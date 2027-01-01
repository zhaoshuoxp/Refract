"""What follows an edit, a change of parameters or a save in the window (the scan before 0.9.2)."""

import os
import shutil

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_placed_tables import OLD, SAMPLE, _drawing, _pages, _texts

from refract.model import templates as T
from refract.render import placed_tables as PT
from refract.render import qt
from refract.stats import catalog as C
from refract.ui.document import Document
from refract.ui.grid import without_thousands
from refract.ui.main_window import MainWindow

CORPUS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "corpus")
LETTERS = os.path.join(CORPUS, "auto", "letters", "prism_letters.prism")
PIES = os.path.join(CORPUS, "probe_pie2", "donut_src.prism")


@pytest.fixture(autouse=True)
def app():
    return qt.ensure_app()


@pytest.fixture
def window():
    made = []

    def make(project=None, path=None):
        w = MainWindow()
        made.append(w)
        w.new_graph_style = "default"
        w.open_path(path) if path else w.new_project(project)
        return w

    yield make
    for w in made:
        w.doc.undo.setClean()
        w.close()


def _copy(path, tmp_path):
    if not os.path.exists(path):
        pytest.skip("local sample")
    return shutil.copy(path, tmp_path / "a.prism")


def _placed(d):
    return [_texts(a["data"]) if a["data"] else None for a in d.prism_graph(0).annotations if a.get("table")]


def _change(d, a, **values):
    c = C.for_class(a.analysis_class, a.parameters["content"], next(iter(d.project.tables)).kind)
    d.set_parameters(a, c, {**C.options_of(c, a.parameters["content"]), **values})


def test_columns_named_by_their_place_follow_their_data_sets():
    drawn, old = _drawing(["A", "B"], OLD), _pages(OLD)
    now = _pages([(k, ["0", *v]) for k, v in OLD], ("A", "B", "C"))  # one put before them
    sets = [("", 1), ("", 2)]
    assert PT.updated(drawn, [([old], lambda: now, sets)]) == drawn
    other = _pages([(k, [v[0], "0", v[1]]) for k, v in OLD], ("A", "B", "C"))
    assert PT.updated(drawn, [([old], lambda: other, [("", 0), ("", 2)])]) == drawn
    gone = _pages([(k, [v[0]]) for k, v in OLD], ("A",))
    assert PT.updated(drawn, [([old], lambda: gone, [("", 0), ("", None)])]) is None


def test_a_placed_table_follows_an_inserted_data_set_and_a_new_name(tmp_path):
    d = Document.open(_copy(SAMPLE, tmp_path))
    before, t = _placed(d), next(t for t in d.project.tables if not t.is_result)
    d.add_dataset(t, 1, "New")
    after = _placed(d)
    assert all(b is None or b == a for a, b in zip(before, after, strict=True)) and after[1] is not None
    d.undo.undo()
    d.rename_dataset(t, t.datasets[1], "Another name")
    assert _placed(d) == before


def test_a_frozen_graphs_placed_table_stays_through_saving(tmp_path):
    path = _copy(SAMPLE, tmp_path)
    d = Document.open(path)
    t = next(t for t in d.project.tables if not t.is_result)
    d.set_cells(t, [(t.datasets[0], 0, 0, "50")])
    d.freeze(d.project.graphs[0], True)
    frozen = _placed(d)
    assert all(frozen)
    d.save(path)
    d.set_cells(t, [(t.datasets[0], 0, 0, "70")])
    assert _placed(d) == frozen
    d.save(path)
    assert _placed(d) == frozen == _placed(Document.open(path))


def test_prisms_letters_follow_the_analysis_parameters(tmp_path):
    path = _copy(LETTERS, tmp_path)
    d = Document.open(path)
    a = d.project.analyses[1]

    def shown(doc):
        g = doc.prism_graph(7)
        return [b["label"] for b in g.significance if b.get("letters")]

    assert not shown(d)  # Prism's own
    _change(d, a, test="FISHER_LSD")
    now = shown(d)
    assert now
    d.save(path)
    assert shown(d) == now == shown(Document.open(path))
    d.undo.undo()
    assert not shown(Document.open(_copy(LETTERS, tmp_path)))


def test_a_frozen_graphs_letters_stay_in_the_file(tmp_path):
    from refract.formats import prism_letters as PL
    from refract.formats.pcff.walker import parse
    from refract.formats.zipio import ZipArchive

    path = _copy(LETTERS, tmp_path)
    d = Document.open(path)
    g = d.project.graphs[2]
    d.set_prism_format(2, {"letters": {"case": "upper"}})
    d.freeze(g, True)
    d.save(path)
    _change(d, d.project.analyses[0], compare="NONE")
    d.save(path)
    assert PL.read(parse(ZipArchive.open(path).read(f"graphs/{g.uid}/data.bin")))
    assert not any("compact letter" in x for x in d.last_report)


def test_a_shown_graph_is_drawn_again_when_an_analysis_changes(window, tmp_path, monkeypatch):
    w = window(path=str(_copy(SAMPLE, tmp_path)))
    w.show_sheet(("graphs", 0))
    drawn = []
    monkeypatch.setattr(type(w.current_view()), "refresh", lambda v, *a: drawn.append(v))
    for a in w.doc.project.analyses:
        w.doc.analysisChanged.emit(a)
    assert len(drawn) >= len(w.doc.project.analyses)


def test_a_renamed_table_is_renamed_in_the_side_bar(window):
    w = window(T.make("column", "Data", sample=True))
    w.show_sheet(("tables", 0))
    w.doc.rename_table(w.doc.project.tables[0], "Other")
    assert [it.text(0) for it in w.sheet_items() if it.data(0, 0x0100) in (("tables", 0), ["tables", 0])] == ["Other"]
    w.undo()
    assert any(it.text(0) == "Data" for it in w.sheet_items()) and not any(it.text(0) == "Other" for it in w.sheet_items())


def test_saving_leaves_the_tool_bar_as_it_was(window, tmp_path):
    from PySide6.QtWidgets import QMenu

    w = window(T.make("column", "Data", sample=True))
    w.show_sheet(("tables", 0))
    before = {id(m): m.menuAction().isEnabled() for m in w.findChildren(QMenu)}
    w._save_to(str(tmp_path / "a.prism"))
    assert {id(m): m.menuAction().isEnabled() for m in w.findChildren(QMenu)} == before


def test_a_graph_whose_data_sets_were_deleted_is_not_drawn_from_the_file(tmp_path):
    d = Document.open(_copy(PIES, tmp_path))
    t = next(t for t in d.project.tables if t.title == d.project.graphs[0].title)
    d.add_dataset(t, 1, "New")
    d.delete_datasets(t, [t.datasets[0]])
    with pytest.raises(NotImplementedError):
        d.prism_graph(0)
    d.undo.undo()
    assert d.prism_graph(0).series


@pytest.mark.parametrize(("cells", "comma", "out"), [
    (["1,234.5", "1,234"], True, ["1234.5", "1234"]),
    (["1,234,567"], True, ["1234567"]),
    (["1,234", "12"], False, ["1234", "12"]),
    (["1,234", "12"], True, ["1,234", "12"]),
    (["1,234", "7,5"], False, ["1,234", "7,5"]),
    (["0,123", "a, b"], False, ["0,123", "a, b"]),
])
def test_commas_between_thousands(cells, comma, out):
    assert without_thousands([cells], comma) == [out]


def test_outliers_are_reported_under_the_data_sets_titles():
    d = Document.new()
    t = T.make("column", "Data", sample=True)
    d.add_table(t, with_graph=False)
    c = C.by_key("outliers")
    r = d.results(d.add_analysis(t, c, C.initial(c, t), None))
    assert [s["id"]["col"]["title"] for s in r["samples"].values()] == [s.title for s in t.datasets]
