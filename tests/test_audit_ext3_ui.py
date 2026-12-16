"""Regression tests for the third external audit of data paths, staleness and
dialogs: chosen data sets deleted before the first save, partly deleted
column pairs and post-test pairs (never replaced by other data sets), role
selectors of the multivariable analyses, all-data variable lists after a
column turns text, Change Parameters after rows were added, staleness from
content rather than edit history, and repeated exclusion rows in an edited
exported CSV. Synthetic data only."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from refract import export_scripts, reproduce
from refract.formats import bundle
from refract.formats.zipio import ZipArchive
from refract.model.document import DataSet, DataTable
from refract.render import native
from refract.stats import catalog, inputs


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    from refract.render import qt

    return qt.ensure_app()


def _table(*cols, kind="column"):
    sets = [DataSet(chr(65 + i), [["" if v is None else str(v) for v in c]]) for i, c in enumerate(cols)]
    return DataTable("T", kind, "y_single", sets, max(len(c) for c in cols))


def _run(t, key, sets=None, **opts):
    choice = catalog.by_key(key)
    values = {**catalog.initial(choice), **opts}
    return inputs.run(choice.analysis_class, catalog.build(choice, values, t, sets), t, sets)


def _doc():
    from refract.ui.document import Document

    return Document.new()


def _four(d):
    return d.add_table(_table([1, 2, 3], [101, 102, 103], [3, 4, 5], [4, 5, 6]), with_graph=False)


# --------------------------------------- G06: chosen sets deleted before the first save
def test_selection_deleted_before_the_first_save_stays_empty(tmp_path):
    from refract.ui.document import Document

    d = _doc()
    t = _four(d)
    a = d.add_analysis(t, catalog.by_key("t_test"), {}, [1, 3])
    d.delete_datasets(t, [t.datasets[1], t.datasets[3]])
    assert "deleted" in d.results(a)["error"]
    path = str(tmp_path / "gone.prism")
    d.save(path)
    d = Document.open(path)
    a = d.project.analyses[0]
    assert not a.all_data and d.source_of(a)[1] == []  # never every data set (A and C)
    assert "deleted" in d.results(a)["error"]


# --------------------------------------- G07: one of two required columns deleted
@pytest.mark.parametrize("key", ["bland_altman", "roc"])
def test_partly_deleted_column_pair_is_refused(key):
    d = _doc()
    t = _four(d)
    a = d.add_analysis(t, catalog.by_key(key), {}, [1, 3])
    good = d.results(a)
    assert "error" not in good
    d.delete_datasets(t, [t.datasets[1]])
    out = d.results(a)
    assert "error" in out and "B" in out["error"]  # never A in place of B
    d.undo.undo()
    assert d.results(a) == good
    d.undo.redo()
    from refract.ui.analyze import parameters_dialog

    p = parameters_dialog(d, a)  # the dialog still opens on the unresolved analysis
    assert p is None or isinstance(p.values(), dict)


def test_partly_deleted_variable_of_a_model_is_refused():
    d = _doc()
    t = d.add_table(_table([1, 2, 3, 4, 5, 6], [3, 4, 5, 1, 2, 3], [2, 5, 1, 6, 3, 1], [9, 8, 9, 7, 9, 8],
                           kind="multivariable"), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("mv_linear"), {"y": 0}, [0, 1, 2])
    assert "error" not in d.results(a)
    d.delete_datasets(t, [t.datasets[2]])  # a predictor: not replaced by A (the response) or D
    assert "C" in d.results(a)["error"]


# --------------------------------------- G08: chosen post-test pairs follow their data sets
def test_post_test_pair_losing_a_member_is_never_remapped():
    d = _doc()
    t = _four(d)
    a = d.add_analysis(t, catalog.by_key("one_way"),
                       {"compare": "SELECTED_VS_SELECTED", "pairs": [[1, 3]], "test": "HOLM_SIDAK"})
    assert len(native.comparisons(d.results(a))) == 1
    d.delete_datasets(t, [t.datasets[1]])
    out = d.results(a)
    assert not native.comparisons(out) and "B" in out["error"]  # no A-C test in place of B-D
    # with another chosen pair: that one survives, by its data sets
    d = _doc()
    t = _four(d)
    a = d.add_analysis(t, catalog.by_key("one_way"),
                       {"compare": "SELECTED_VS_SELECTED", "pairs": [[1, 3], [0, 2]], "test": "HOLM_SIDAK"})
    d.delete_datasets(t, [t.datasets[1]])
    pairs = a.parameters["content"]["postTests"]["pairwiseTests"]["pairwiseDesign"]["selectedPairIDList"]
    assert [[t.datasets[r["col"]["idx"]].title for r in p] for p in pairs] == [["A", "C"]]
    assert len(native.comparisons(d.results(a))) == 1


def test_deleted_control_is_unresolved_but_an_unused_one_is_not():
    d = _doc()
    t = _four(d)
    ctl = d.add_analysis(t, catalog.by_key("one_way"), {"compare": "CONTROL_VS_ALL", "control": 1, "test": "DUNNETT"})
    every = d.add_analysis(t, catalog.by_key("one_way"), {"compare": "ALL_VS_ALL", "test": "TUKEY"})
    d.delete_datasets(t, [t.datasets[0], t.datasets[1]])
    assert "B" in d.results(ctl)["error"]
    assert "error" not in d.results(every)  # its stored control (A) is not used by the comparisons
    from refract.ui.analyze import parameters_dialog

    p = parameters_dialog(d, ctl)  # Change Parameters shows a control; OK chooses it
    d.set_parameters(ctl, p.choice, p.values(), p.shown)
    assert "error" not in d.results(ctl)
    assert _control_title(t, ctl) == t.datasets[p.values()["control"]].title


def _control_title(t, a):
    i = a.parameters["content"]["postTests"]["pairwiseTests"]["pairwiseDesign"]["controlID"]["col"]["idx"]
    return t.datasets[i].title


# --------------------------------------- G09: role selectors of the multivariable analyses
def test_mv_t_roles_pick_among_the_chosen_variables():
    from refract.ui.analyze import ParametersDialog

    t = _table([10, 12, 13, 14, 15, 16], [0] * 3 + [1] * 3, [1, 2, 3, 20, 23, 25], kind="multivariable")
    p = ParametersDialog(catalog.by_key("mv_t"), t, [0, 1])
    v = p.values()
    assert v["y"] in (0, 1) and v["factor"] in (0, 1) and v["y"] != v["factor"]
    assert {p.widgets["y"].itemData(k) for k in range(p.widgets["y"].count())} == {0, 1}  # never unchecked C
    out = _run(t, "mv_t", None, y=v["y"], factor=v["factor"])
    assert out["unpairedTTestModel"]["unpairedTTest"]["status"] == "VALID"


@pytest.mark.parametrize("key", ["mv_nonlinear", "mv_survival", "nway"])
def test_other_multivariable_roles_pick_among_the_chosen_variables(key):
    from refract.ui.analyze import ParametersDialog

    t = _table([1, 2, 3, 4], [0, 1, 0, 1], ["a", "b", "a", "b"], [5, 6, 7, 8], [9, 9, 9, 9], kind="multivariable")
    p = ParametersDialog(catalog.by_key(key), t, [1, 2, 3])
    for f in catalog.by_key(key).fields:
        if f.kind == "variable":
            w = p.widgets[f.key]
            assert {w.itemData(k) for k in range(w.count())} == {1, 2, 3}


def test_one_variable_in_two_roles_is_refused():
    t = _table([10, 12, 13, 14], [0, 0, 1, 1], kind="multivariable")
    with pytest.raises(ValueError, match="same variable"):
        _run(t, "mv_t", None, y=1, factor=1)


# --------------------------------------- G04: a new column typed into with text
def test_all_data_pca_drops_a_column_that_turns_text():
    d = _doc()
    t = d.add_table(_table([2, 5, 1, 4, 2, 1], [4, 5, 6, 2, 1, 2], kind="multivariable"), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("pca"), {})
    z = d.add_dataset(t, title="Label")
    for i, value in enumerate("ABCDEF"):
        d.set_cell(t, z, 0, i, value)
    assert [r["col"]["idx"] for r in a.parameters["content"]["data"]["variables"]] == [0, 1]
    assert d.results(a)["dataSummary"] == _run(t, "pca")["dataSummary"]
    for _ in range(5):  # back to "A" alone: still a text column
        d.undo.undo()
    assert [r["col"]["idx"] for r in a.parameters["content"]["data"]["variables"]] == [0, 1]
    d.undo.undo()  # the first text cell and the list change: one step
    assert [r["col"]["idx"] for r in a.parameters["content"]["data"]["variables"]] == [0, 1, 2]
    # a list of chosen variables is kept as chosen
    d = _doc()
    t = d.add_table(_table([2, 5, 1, 4], [4, 5, 6, 2], [1, 3, 2, 4], kind="multivariable"), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("pca"), {}, [0, 1])
    d.set_cell(t, t.datasets[2], 0, 0, "x")  # not one of its variables
    assert [r["col"]["idx"] for r in a.parameters["content"]["data"]["variables"]] == [0, 1]


# --------------------------------------- G05: Change Parameters after a row was added
def test_expected_values_change_after_a_category_was_added():
    from refract.ui.analyze import parameters_dialog

    d = _doc()
    t = d.add_table(_table([10, 90]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("observed_expected"), {"expected": "10,90"})
    d.set_cell(t, t.datasets[0], 0, 2, "10")
    p = parameters_dialog(d, a)
    d.set_parameters(a, p.choice, {**p.values(), "expected": "10,80,10"}, p.shown)
    out = d.results(a)
    assert out["status"]["error"] == "VALID"
    outcomes = a.parameters["content"]["calc"]["outcomes"]
    assert [o["expectedPercentage"] for o in outcomes] == [10, 80, 10]
    with pytest.raises(ValueError, match="2 given for 3"):  # the proposed values are still checked
        d.set_parameters(a, p.choice, {**p.values(), "expected": "50,50"}, p.shown)


# --------------------------------------- G11: staleness from content, not edit history
def _stored_file(path: Path) -> str:
    d = _doc()
    t = d.add_table(_table([1, 2, 3]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("column_stats"), {})
    d.save(str(path))
    arc = ZipArchive.from_bytes(path.read_bytes())
    bundle.put_json(arc, f"analyses/{a.uid}/results.json", {"@class": "AnalysisResults", "content": d.results(a)})
    path.write_bytes(arc.to_bytes())
    return a.uid


@pytest.mark.parametrize("how", ["undo", "typed back"])
def test_an_edit_undone_keeps_the_stored_results(tmp_path, how):
    from refract.ui.document import Document

    path = tmp_path / "original.prism"
    _stored_file(path)
    d = Document.open(str(path))
    t = d.project.tables[0]
    d.set_cell(t, t.datasets[0], 0, 2, "30")
    assert not d.stored_is_current(d.project.analyses[0])
    if how == "undo":
        d.undo.undo()
    else:
        d.set_cell(t, t.datasets[0], 0, 2, "3")
    assert t.values(0) == [1, 2, 3] and d.stored_is_current(d.project.analyses[0])
    copy = str(tmp_path / "copy.prism")
    d.save(copy)
    assert "content" in Document.open(copy).project.analyses[0].results
    d.set_cell(t, t.datasets[0], 0, 2, "30")  # an effective edit: they no longer describe the data
    d.save(copy)
    assert "content" not in Document.open(copy).project.analyses[0].results


# --------------------------------------- G12: a repeated exclusion row in the CSV
def _exported(values, excluded_row):
    t = _table(values)
    t.datasets[0].cell_attributes[(0, excluded_row)] = {"EXCLUDED"}
    spec, titles, cells = export_scripts.table_spec(t)
    return spec, titles, cells


def test_a_duplicated_exclusion_row_is_refused_even_in_place(tmp_path):
    spec, titles, _ = _exported([1, 999, 3], 1)
    p = str(tmp_path / "duplicate.csv")
    export_scripts.write_csv(p, titles, [["1", "999", "999", "3"]])
    with pytest.raises(ValueError, match="2 times"):
        reproduce.load_table(spec, p)


def test_genuine_duplicates_round_trip_and_follow_inserted_rows(tmp_path):
    spec, titles, cells = _exported([999, 999, 3], 1)  # the second 999 is the excluded one
    p = str(tmp_path / "same.csv")
    export_scripts.write_csv(p, titles, cells)
    t = reproduce.load_table(spec, p)
    assert t.datasets[0].cell_attributes == {(0, 1): {"EXCLUDED"}}
    export_scripts.write_csv(p, titles, [["5", "999", "999", "3"]])  # a row inserted above both
    t = reproduce.load_table(spec, p)
    assert t.datasets[0].cell_attributes == {(0, 2): {"EXCLUDED"}}
    export_scripts.write_csv(p, titles, [["999", "3"]])  # one of the twins gone: which one is unknown
    with pytest.raises(ValueError, match="exported: 2"):
        reproduce.load_table(spec, p)
