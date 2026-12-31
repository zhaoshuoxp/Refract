"""What analyses compare keeps naming the same data set, row or level (in the dialog, the calculation and the
file, after edits), and other faults of files found in the third scan. Synthetic data only."""

from __future__ import annotations

import itertools
import json
import math

import pytest

from refract import cli
from refract.anonymize import anonymize
from refract.formats import bundle as B
from refract.formats import open_document
from refract.formats.zipio import ZipArchive, write_atomic
from refract.model import templates
from refract.model.document import DataSet, DataTable
from refract.stats import catalog, inputs, report
from refract.stats.contingency import fisher_rxc


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("REFRACT_SETTINGS", str(tmp_path_factory.mktemp("s") / "x.ini"))
    from refract.render import qt

    return qt.ensure_app()


ROWS = ["r one", "r two", "r three", "r four"]
SETS = ["Alpha", "Beta", "Gamma", "Delta"]


def grouped(rows=ROWS, sets=SETS) -> DataTable:
    """Two replicates per cell, every cell mean its own."""
    ds = [DataSet(title, [[str(10 * c + 3 * r * r + k + (c * r * k) % 3) for r in range(len(rows))] for k in range(2)])
          for c, title in enumerate(sets)]
    return DataTable("G", "grouped", "y_replicates", ds, len(rows), replicates=2, row_titles=DataSet("", [list(rows)], "RT"))


def column() -> DataTable:
    return DataTable("C", "column", "y_single", [DataSet(t, [[str(3 * c + r % 3 + r / 7) for r in range(5)]])
                                                 for c, t in enumerate(SETS)], 5)


def variables() -> DataTable:
    n = 16
    sex, dose = [["f", "m"][r % 2] for r in range(n)], [["low", "mid", "high"][r % 3] for r in range(n)]
    y = [str(r % 5 + 2 * (r % 3) + r / 9) for r in range(n)]
    return DataTable("V", "multivariable", "y_single", [
        DataSet("Y", [y]), DataSet("Sex", [sex]), DataSet("Dose", [dose]), DataSet("Time", [[str(1 + r * 7 % 11) for r in range(n)]]),
        DataSet("Event", [[str(int(r % 4 > 0)) for r in range(n)]])], n)


def new(table, key, sets=None, **values):
    from refract.ui.document import Document

    doc = Document.new()
    t = doc.add_table(table, with_graph=False)
    c = catalog.by_key(key)
    return doc, t, doc.add_analysis(t, c, {**catalog.initial(c, t), **values}, sets)


def compared(doc, a) -> list[tuple[str, str]]:
    """The pairs of an analysis's comparisons, each mean by its titles."""
    out: list[tuple[str, str]] = []
    res = doc.results(a)
    assert "error" not in res, res["error"]

    def name(i):
        return "/".join((i[k].get("title") or "") for k in ("row", "col") if k in i)

    def walk(o):
        if isinstance(o, dict):
            s = [o.get("sample1"), o.get("sample2")]
            if all(isinstance(x, dict) and "id" in x for x in s):
                out.append(tuple(sorted(name(x["id"]) for x in s)))
            for v in o.values():
                walk(v)

    walk(res)
    return sorted(set(out))


def stored(doc, a, path) -> tuple[dict, dict]:
    doc.save(str(path))
    arc = ZipArchive.open(str(path))
    return B.get_json(arc, f"analyses/{a.uid}/parameters.json")["content"], B.get_json(arc, f"analyses/{a.uid}/sheet.json")


def design(content) -> dict:
    return content["postTests"]["pairwiseTests"]["pairwiseDesign"]


# ------------------------------------------------------------------ data sets
def test_a_typed_letter_is_the_tables_when_only_some_data_sets_are_analysed(tmp_path):
    doc, t, a = new(grouped(), "two_way", [1, 2, 3], compare="COMPARE_COLUMNS", against="SELECTED_VS_SELECTED",
                    pair_text="B vs C", test="BONFERRONI_DUNN")
    assert compared(doc, a) == [("Beta", "Gamma")]
    c = catalog.by_key("two_way")
    assert catalog.options_of(c, a.parameters["content"], [1, 2, 3])["pair_text"] == "B vs C"  # shown as typed
    with pytest.raises(ValueError, match=r"A is not one of the data sets analysed \(B, C, D\)"):
        catalog.build(c, {**catalog.initial(c, t), "compare": "COMPARE_COLUMNS", "against": "SELECTED_VS_SELECTED",
                          "pair_text": "A vs B"}, t, [1, 2, 3])
    content, sheet = stored(doc, a, tmp_path / "a.prism")
    assert [q["col"]["title"] for q in design(content)["selectedPairIDList"][0]] == ["Beta", "Gamma"]
    assert [q["col"]["uid"] for q in design(content)["selectedPairIDList"][0]] == [t.datasets[i].uid for i in (1, 2)]
    assert [i["title"] for i in sheet["inputDataSets"]] == ["Beta", "Gamma", "Delta"]


def test_chosen_pairs_of_some_data_sets_are_written_by_their_own_titles(tmp_path):
    doc, t, a = new(column(), "one_way", [1, 2, 3], compare="SELECTED_VS_SELECTED", pairs=[(0, 2)], test="BONFERRONI_DUNN")
    content, _ = stored(doc, a, tmp_path / "a.prism")
    assert [q["col"]["uid"] for q in design(content)["selectedPairIDList"][0]] == [t.datasets[1].uid, t.datasets[3].uid]


def places(content) -> list[list[int]]:
    return [[q["col"]["idx"] for q in p] for p in design(content)["selectedPairIDList"]]


def test_the_compared_data_sets_count_as_prism_counts_them(tmp_path):
    """Prism 11.1 counts the table's data sets, but in a two-way ANOVA it computes those at the same place
    among the analysed ones, and crashes past the last of them (E-compared-count)."""
    from refract.ui.document import Document

    pairs = {"test": "BONFERRONI_DUNN"}
    for table, key, values, want, note in (
            (column(), "one_way", {"compare": "SELECTED_VS_SELECTED", "pairs": [(0, 2), (1, 2)]}, [[1, 3], [2, 3]], ""),
            (grouped(), "two_way", {"compare": "COMPARE_COLUMNS", "against": "SELECTED_VS_SELECTED", "pair_text": "C vs D"},
             [[1, 2]], ""),
            (grouped(), "two_way", {"compare": "COMPARE_COLUMNS", "against": "SELECTED_VS_SELECTED",
                                    "pair_text": "B vs C, C vs D"}, [[0, 1], [1, 2]], "leaves out 1 of the chosen")):
        doc, _, a = new(table, key, [1, 2, 3], **values, **pairs)
        content, _ = stored(doc, a, tmp_path / "a.prism")
        assert places(content) == want
        assert [n for n in doc.last_report if "Prism" in n] == [n for n in doc.last_report if note and note in n]
        assert bool(note) == any(note in n for n in doc.last_report if note)
        again = Document.open(str(tmp_path / "a.prism"))
        b = again.project.analyses[0]
        assert compared(again, b) == compared(doc, a)
        u = again.project.tables[0]
        again.rename_dataset(u, u.datasets[2], "New")
        content, _ = stored(again, b, tmp_path / "b.prism")
        assert places(content) == want
        assert {q["col"]["title"] for p in design(content)["selectedPairIDList"] for q in p} <= {"Beta", "New", "Delta"}


def test_a_two_way_pair_renamed_by_prism_is_read_as_what_prism_computed(tmp_path):
    """Prism 11.1 saves the pair at places 1 and 2 with the titles of the table's data sets there, and compares
    the analysed ones at these places."""
    from refract.ui.document import Document

    doc, t, a = new(grouped(sets=[*SETS, "Epsilon"]), "two_way", [1, 2, 3, 4], compare="COMPARE_COLUMNS", against="SELECTED_VS_SELECTED",
                    pair_text="C vs D", test="BONFERRONI_DUNN")
    path = tmp_path / "a.prism"
    doc.save(str(path))
    arc = ZipArchive.open(str(path))

    def prism(p):
        for q, i in zip(design(p["content"])["selectedPairIDList"][0], (1, 2), strict=True):
            q["col"].update(idx=i, title=SETS[i], uid=t.datasets[i].uid)

    B.edit_json(arc, f"analyses/{a.uid}/parameters.json", prism)
    write_atomic(str(path), arc.to_bytes())
    again = Document.open(str(path))
    t, a = again.project.tables[0], again.project.analyses[0]
    assert compared(again, a) == [("Delta", "Gamma")]
    again.add_dataset(t, 0, "New")
    assert places(stored(again, a, tmp_path / "b.prism")[0]) == [[1, 2]]
    again.delete_datasets(t, [t.datasets[2]])  # Beta: Gamma, Delta and Epsilon are left
    content, _ = stored(again, a, tmp_path / "b.prism")
    assert places(content) == [[0, 1]]
    assert [q["col"]["title"] for q in design(content)["selectedPairIDList"][0]] == ["Gamma", "Delta"]
    assert compared(again, a) == [("Delta", "Gamma")]


@pytest.mark.parametrize("sets, control, note", [([2, 3, 4], 0, False), ([2, 3, 4], 1, True), ([2, 3, 4], 2, False), ([2, 3], 1, False)])
def test_a_control_prism_replaces_is_reported(tmp_path, sets, control, note):
    doc, _, _ = new(grouped(sets=[*SETS, "Epsilon"]), "two_way", sets, compare="COMPARE_COLUMNS", against="CONTROL_VS_ALL", control=control, test="DUNNET")
    doc.save(str(tmp_path / "a.prism"))
    assert any("not with the chosen control" in n for n in doc.last_report) == note


@pytest.mark.parametrize("values, note", [
    ({"against": "SELECTED_VS_SELECTED", "pair_text": "C1 vs D2", "test": "BONFERRONI_DUNN"}, "all pairs of means"),
    ({"against": "CONTROL_VS_ALL", "control": 1, "control_row": 1, "test": "DUNNET"}, "the first mean"),
    ({"against": "CONTROL_VS_ALL", "control": 0, "control_row": 0, "test": "DUNNET"}, ""), ({"against": "ALL_VS_ALL"}, "")])
def test_three_way_comparisons_prism_files_do_not_hold_are_reported(tmp_path, values, note):
    doc, _, _ = new(grouped(), "three_way", None, compare="COMPARE_CELLS", **values)
    doc.save(str(tmp_path / "a.prism"))
    said = [n for n in doc.last_report if "Prism compares" in n]
    assert len(said) == bool(note) and all(note in n for n in said)


def test_results_of_some_data_sets_put_brackets_at_these(tmp_path):
    """Prism's stored results name the data sets by their places in the table; those analysed are found by uid."""
    from refract.ui.document import Document

    doc, t, a = new(column(), "one_way", [1, 2, 3], compare="ALL_VS_ALL", test="TUKEY")
    path = tmp_path / "a.prism"
    doc.save(str(path))
    arc = ZipArchive.open(str(path))
    res = {"content": {"tests": [{"id": {"col": {"uid": t.datasets[i].uid, "title": SETS[i], "idx": i}}} for i in (1, 3)]}}
    B.put_json(arc, f"analyses/{a.uid}/results.json", res)
    write_atomic(str(path), arc.to_bytes())
    b = Document.open(str(path)).project.analyses[0]
    assert [x["id"]["col"]["idx"] for x in b.results["content"]["tests"]] == [0, 2]


def test_the_control_is_written_after_the_data_sets_moved_and_were_renamed(tmp_path):
    doc, t, a = new(column(), "one_way", None, compare="CONTROL_VS_ALL", control=1, test="DUNNET")
    stored(doc, a, tmp_path / "a.prism")
    beta = t.datasets[1]
    doc.add_dataset(t, 0, "New")
    content, _ = stored(doc, a, tmp_path / "a.prism")
    assert design(content)["controlID"]["col"] == {"idx": 2, "title": "Beta", "uid": beta.uid}
    doc.rename_dataset(t, beta, "Other")
    content, sheet = stored(doc, a, tmp_path / "a.prism")
    assert design(content)["controlID"]["col"]["title"] == "Other"
    assert [i["title"] for i in sheet["inputDataSets"]] == ["New", "Alpha", "Other", "Gamma", "Delta"]


def test_a_deleted_control_is_named_as_it_was_called_last(tmp_path):
    from refract.ui.document import Document

    doc, t, a = new(column(), "one_way", compare="CONTROL_VS_ALL", control=1, test="DUNNET")
    stored(doc, a, tmp_path / "a.prism")
    doc = Document.open(str(tmp_path / "a.prism"))
    t, a = doc.project.tables[0], doc.project.analyses[0]
    doc.rename_dataset(t, t.datasets[1], "Placebo")
    doc.delete_datasets(t, [t.datasets[1]])
    assert "data set Placebo, used by this analysis, has been deleted" in doc.results(a)["error"]


def test_the_sheet_of_chosen_data_sets_follows_a_rename_and_a_deletion(tmp_path):
    doc, t, a = new(column(), "one_way", [0, 2, 3])
    stored(doc, a, tmp_path / "a.prism")
    doc.rename_dataset(t, t.datasets[2], "Other")
    doc.delete_datasets(t, [t.datasets[0]])
    _, sheet = stored(doc, a, tmp_path / "a.prism")
    assert [(i["title"], i["idx"]) for i in sheet["inputDataSets"]] == [("Other", "B"), ("Delta", "C")]
    doc.undo.undo()
    _, sheet = stored(doc, a, tmp_path / "a.prism")
    assert [(i["title"], i["idx"]) for i in sheet["inputDataSets"]] == [("Alpha", "A"), ("Other", "C"), ("Delta", "D")]


# ------------------------------------------------------------------ rows
@pytest.mark.parametrize("key", ["two_way", "three_way"])
def test_the_control_row_and_typed_rows_follow_their_rows(key, tmp_path):
    for values in ({"against": "CONTROL_VS_ALL", "control_row": 1, "test": "DUNNET"},
                   {"against": "SELECTED_VS_SELECTED", "pair_text": "2 vs 3", "test": "BONFERRONI_DUNN"}):
        doc, t, a = new(grouped(), key, compare="COMPARE_ROWS", **values)
        want = compared(doc, a)
        assert all("r two" in p for p in want)
        assert doc.insert_rows(t, 0)
        assert compared(doc, a) == want
        content, _ = stored(doc, a, tmp_path / "a.prism")
        ref = design(content)["controlID"] if "control_row" in values else design(content)["selectedPairIDList"][0][0]
        assert ref["row"] == {"idx": 2, "title": "r two"}
        doc.undo.undo()
        doc.delete_rows(t, {0})
        assert compared(doc, a) == [p for p in want if "r one" not in p]


def test_a_deleted_control_row_asks_for_a_new_choice():
    doc, t, a = new(grouped(), "two_way", compare="COMPARE_ROWS", against="CONTROL_VS_ALL", control_row=1, test="DUNNET")
    doc.delete_rows(t, {1})
    assert "row r two, used by this analysis, has been deleted" in doc.results(a)["error"]
    c = catalog.by_key("two_way")
    shown = catalog.options_of(c, a.parameters["content"])
    doc.set_parameters(a, c, shown, dict(shown))  # Change Parameters, accepted: the row it shows
    assert compared(doc, a) == [("r four", "r one"), ("r one", "r three")]
    doc.undo.undo()
    doc.undo.undo()
    assert ("r one", "r two") in compared(doc, a)


def test_a_pair_with_a_deleted_row_goes_while_others_remain():
    doc, t, a = new(grouped(), "two_way", compare="COMPARE_CELLS", against="SELECTED_VS_SELECTED",
                    pair_text="A1 vs B1, A2 vs B2", test="BONFERRONI_DUNN")
    doc.delete_rows(t, {0})
    assert compared(doc, a) == [("r two/Alpha", "r two/Beta")]


def test_the_row_of_a_control_that_compares_columns_does_not_matter():
    doc, t, a = new(grouped(), "two_way", compare="COMPARE_COLUMNS", against="CONTROL_VS_ALL", control=2, test="DUNNET")
    content = json.loads(json.dumps(a.parameters["content"]))
    design(content)["controlID"]["row"] = {"idx": 0, "title": "r one"}  # as Prism writes it
    doc.set_content(a, content)
    doc.delete_rows(t, {0})
    assert all("Gamma" in p for p in compared(doc, a))


# ------------------------------------------------------------------ levels of variables
def test_compared_levels_follow_their_variable(tmp_path):
    for post, extra in (("CONTROL_VS_ALL", {"level": "mid"}), ("SELECTED_VS_SELECTED", {"pair_text": "mid vs high"})):
        doc, t, a = new(variables(), "nway", [0, 1, 2], y=0, factor=2, post=post, **extra)
        before = report.text(report.build(doc.results(a), a.parameters["content"]))
        doc.add_dataset(t, 0, "New")
        assert "error" not in doc.results(a)
        assert report.text(report.build(doc.results(a), a.parameters["content"])) == before
        content, _ = stored(doc, a, tmp_path / "a.prism")
        assert f'"idx": 3, "title": "Dose", "uid": "{t.datasets[3].uid}"' in json.dumps(content["postTests"])


def test_the_comparisons_name_a_variable_as_it_is_called_now():
    doc, t, a = new(variables(), "nway", [0, 1, 2], y=0, factor=2, post="ALL_VS_ALL")
    doc.rename_dataset(t, t.datasets[2], "Amount")
    text = json.dumps(doc.results(a)["multipleComparisons"])
    assert "Amount" in text and "Dose" not in text


def test_the_control_of_a_survival_analysis_of_variables(tmp_path):
    table = variables()
    table.datasets[2].subcolumns[0] = [{"low": "1", "mid": "2", "high": "3"}[x] for x in table.datasets[2].subcolumns[0]]
    doc, t, a = new(table, "mv_survival", None, y=4, factor=2, x=3, post="CONTROL_VS_ALL")
    before = doc.results(a)
    assert "error" not in before
    doc.add_dataset(t, 0, "New")
    var = design(a.parameters["content"])["controlID"]["var"]
    assert (var["response"]["idx"], var["factorList"][0]["var"]["idx"]) == (5, 3)
    assert var["factorList"][0]["value"] == "1"  # text, as Prism writes a level
    assert "error" not in doc.results(a)
    content = json.loads(json.dumps(a.parameters["content"]))
    design(content)["controlID"]["var"]["factorList"][0]["value"] = "9"
    doc.set_content(a, content)
    assert "control group 9 has no values" in doc.results(a)["error"]  # not another group instead


def test_comparisons_without_a_factor_are_refused_in_words():
    c = catalog.by_key("nway")
    with pytest.raises(ValueError, match="no factor"):
        catalog.build(c, {**catalog.initial(c), "y": 1, "post": "ALL_VS_ALL"}, variables(), [0, 1])


# ------------------------------------------------------------------ saving
def test_a_save_remembers_the_parameters_of_the_stored_results(tmp_path):
    from refract.ui.document import Document

    doc, _, a = new(column(), "one_way", None, compare="NONE")
    doc.save(str(tmp_path / "a.prism"))
    doc = Document.open(str(tmp_path / "a.prism"))
    a = doc.project.analyses[0]
    c = catalog.by_key("one_way")
    doc.set_parameters(a, c, {**catalog.options_of(c, a.parameters["content"]), "compare": "ALL_VS_ALL"})
    doc.save(str(tmp_path / "a.prism"))
    assert not doc._computed_from(a)
    doc.undo.undo()
    assert doc._computed_from(a)


def test_default_subcolumn_titles_follow_a_renamed_data_set(tmp_path):
    from refract.ui.document import Document

    doc = Document.new()
    t = doc.add_table(templates.make("nested", "N", sample=True), with_graph=False)
    doc.save(str(tmp_path / "a.prism"))
    doc.rename_dataset(t, t.datasets[0], "Renamed")
    doc.save(str(tmp_path / "a.prism"))
    arc = ZipArchive.open(str(tmp_path / "a.prism"))
    texts = next(arc.read(n) for n in arc.names() if n.startswith("data/sets/") and b"SubColumnTitlesDataSet" in arc.read(n))
    names = [r["name"]["string"] for r in json.loads(texts)["titles"][0]["replicates"]]
    assert names[:2] == ["Renamed 1", "Renamed 2"]


# ------------------------------------------------------------------ comparisons Prism does not know
@pytest.mark.parametrize("key", ["two_way", "three_way", "one_way"])
def test_unknown_comparisons_do_not_refuse_the_anova(key):
    t = column() if key == "one_way" else grouped()
    c = catalog.by_key(key)
    p = catalog.build(c, {**catalog.initial(c, t), "compare": "ALL_VS_ALL" if key == "one_way" else "COMPARE_CELLS"}, t)
    if key == "one_way":
        design(p)["type"] = "UNKNOWN"
    else:
        p["postTests"]["pairwiseTests"]["meansDesignType"] = "UNKNOWN"
    out = inputs.run(c.analysis_class, p, t)
    body = next(v for v in out.values() if isinstance(v, dict) and "anovaTable" in v)
    assert body["multipleComparisons"]["status"] == "UNKNOWN"
    assert "multiple comparisons were not computed" in report.text(report.build(out, p))


# ------------------------------------------------------------------ files
def test_a_damaged_part_is_named(tmp_path, capsys):
    doc, _, a = new(column(), "one_way")
    doc.save(str(tmp_path / "a.prism"))
    arc = ZipArchive.open(str(tmp_path / "a.prism"))
    name = f"analyses/{a.uid}/constants.json"  # read only when needed, if at all
    arc.put(name, b'{"half": ')
    with pytest.raises(ValueError, match=f"damaged: its part {name}"):
        open_document(arc.to_bytes())
    arc.remove("document.json")
    with pytest.raises(ValueError, match="no document.json"):
        open_document(arc.to_bytes())
    for data in (b"<GraphPadPrismFile><half", b"PK\x03\x04 and no more", b""):
        with pytest.raises(ValueError):
            open_document(data)


def test_run_of_something_that_is_no_script(tmp_path, capsys):
    f = tmp_path / "a.prism"
    f.write_bytes(b"PK\x03\x04\x00\x00")
    assert cli.main(["run", str(f)]) == 2
    err = capsys.readouterr().err
    assert "not a Python script" in err and len(err.strip().splitlines()) == 1


def test_anonymize_clears_every_text_and_the_sheet_titles(tmp_path):
    who = "Qq Nobody"
    doc, t, _ = new(column(), "one_way", None, compare="NONE")
    ng = doc.add_native_graph(t)
    doc.set_native_options(ng, format={"title": f"By {who}", "titles": {"x": f"{who} axis", "y": "Qq Nobody"}})
    doc.rename_table(t, f"Data of {who}")
    info = doc.project.infos[0]
    doc.save(str(tmp_path / "a.prism"))
    arc = ZipArchive.open(str(tmp_path / "a.prism"))

    def fill(j):
        for c in j["constants"]:
            if (c["name"].get("string") if isinstance(c["name"], dict) else c["name"]) == "Experimenter":
                c["value"] = who
    B.edit_json(arc, f"info/{info.uid}/sheet.json", fill)
    anonymize(arc)
    assert not [n for n in arc.names() if who.encode() in arc.read(n)]
    p = open_document(arc.to_bytes())
    assert p.tables[0].title == "Data of" and [d.title for d in p.tables[0].datasets] == SETS
    assert p.native_graphs[0].style == ng.style and p.native_graphs[0].format["titles"]["x"].strip() == "axis"


# ------------------------------------------------------------------ Fisher's exact test
def every_table(rows, cols):
    if len(cols) == 1:
        yield [[r] for r in rows]
        return
    for x in itertools.product(*(range(r + 1) for r in rows)):
        if sum(x) == cols[0]:
            for rest in every_table([r - v for r, v in zip(rows, x, strict=True)], cols[1:]):
                yield [[v, *q] for v, q in zip(x, rest, strict=True)]


@pytest.mark.parametrize("t", [[[3, 0, 2], [1, 4, 1], [0, 2, 3]], [[4, 1, 0, 2], [1, 2, 3, 0]], [[2, 1, 0], [0, 2, 1], [1, 0, 2], [3, 0, 0]]])
def test_fisher_sums_every_table_no_more_probable(t):
    def p(x):
        lf = math.lgamma
        return math.exp(sum(lf(sum(r) + 1) for r in x) + sum(lf(sum(c) + 1) for c in zip(*x, strict=True))
                        - lf(sum(map(sum, x)) + 1) - sum(lf(v + 1) for r in x for v in r))

    all_ = [p(x) for x in every_table([sum(r) for r in t], [sum(c) for c in zip(*t, strict=True)])]
    assert sum(all_) == pytest.approx(1, rel=1e-12)
    assert fisher_rxc(t) == pytest.approx(sum(q for q in all_ if q <= p(t) * (1 + 1e-7)), rel=1e-12)


def test_fisher_of_a_large_table():
    """Hundreds of counts in 3 x 3 (it took over 10 s); the same table turned gives the same tail of 1e-19."""
    t = [[12, 52, 20], [40, 50, 11], [55, 8, 33]]
    p = fisher_rxc(t)
    assert 1e-20 < p < 1e-15
    assert fisher_rxc([list(c) for c in zip(*t, strict=True)][::-1]) == pytest.approx(p, rel=1e-9)


def test_chosen_pairs_of_a_two_way_anova_with_an_empty_row_and_data_set():
    """Rows and data sets without values are left out; the chosen cells stay the chosen ones."""
    t = grouped(["", *ROWS], ["none", *SETS])
    t.datasets[0].subcolumns = [[""] * 5, [""] * 5]
    for d in t.datasets[1:]:
        d.subcolumns = [["", *c[1:]] for c in d.subcolumns]
    doc, _, a = new(t, "two_way", compare="COMPARE_CELLS", against="SELECTED_VS_SELECTED", pair_text="B2 vs C3",
                    test="BONFERRONI_DUNN")
    assert compared(doc, a) == [("r one/Alpha", "r two/Beta")]


# ------------------------------------------------------------------ locked and grouped objects of graphs
def test_a_locked_or_grouped_bracket_and_legend_follow_their_data_sets():
    doc, t, _ = new(column(), "one_way", None, compare="ALL_VS_ALL", test="TUKEY")
    for c, d in enumerate(t.datasets):  # far apart: every pair gets its bracket
        doc.set_cells(t, [(d, 0, r, str(100 * c + r)) for r in range(5)])
    ng = doc.add_native_graph(t)
    pairs = doc._comparisons(ng)
    beta, delta = id(t.datasets[1]), id(t.datasets[3])
    at = next(i for i, p in enumerate(pairs) if set(p[1:3]) == {beta, delta})
    fmt = {"notes": [{"text": "n", "x": 1.0, "y": 1.0}], "locked": [f"bracket.{at}", "legend.3"],
           "groups": [[f"bracket.{at}", "note.0"], ["legend.0", "legend.1"]]}
    doc.set_native_options(ng, format=fmt)
    doc.delete_datasets(t, [t.datasets[0]])
    now = next(i for i, p in enumerate(doc._comparisons(ng)) if set(p[1:3]) == {beta, delta})
    assert now != at
    assert ng.format["locked"] == [f"bracket.{now}", "legend.2"]
    assert ng.format["groups"] == [[f"bracket.{now}", "note.0"]]  # (the other lost one of its two)
    doc.undo.undo()
    assert ng.format == fmt


def test_the_looks_of_a_title_come_back_with_it(tmp_path):
    from refract.ui.document import Document

    doc, t, _ = new(column(), "one_way")
    path = str(tmp_path / "a.prism")
    doc.save(path)
    arc = ZipArchive.open(path)
    entry = f"data/sets/{t.datasets[1].uid}.json"
    title = {"string": "Beta", "version": 1, "formatting": [{"range": "1~2", "attributes": {"fontStyle": "italic"}}]}
    B.edit_json(arc, entry, lambda j: j.update(title=title))
    write_atomic(path, arc)
    doc = Document.open(path)
    t = doc.project.tables[0]
    for edit in (lambda: doc.rename_dataset(t, t.datasets[1], "Be"), lambda: doc.delete_datasets(t, [t.datasets[1]])):
        edit()
        doc.save(path)
        arc = ZipArchive.open(path)
        if arc.has(entry):  # renamed: no look reaches beyond the title
            assert [f["range"] for f in B.get_json(arc, entry)["title"]["formatting"]] == ["1~1"]
        doc.undo.undo()
        doc.save(path)
        assert B.get_json(ZipArchive.open(path), entry)["title"] == title
