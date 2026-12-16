"""Regression tests for the second external audit of data paths, staleness and
dialogs: deleted data-set selections, excluded X values, exclusions in an
edited exported CSV, all-data variable lists, role defaults of models of the
chosen variables, staleness of chained analyses before saving, the low-level
writer's stored results, and the X-with-each-Y complete-rows option.
Synthetic data only."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from refract.formats import bundle
from refract.formats.zipio import ZipArchive
from refract.model.document import DataSet, DataTable
from refract.stats import catalog, inputs


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    from refract.render import qt

    return qt.ensure_app()


def _table(*cols, x=None, kind="column"):
    sets = [DataSet(chr(65 + i), [["" if v is None else str(v) for v in c]]) for i, c in enumerate(cols)]
    return DataTable("T", kind if x is None else "xy", "y_single", sets, max(len(c) for c in cols),
                     x=DataSet("X", [list(map(str, x))], role="X") if x is not None else None)


def _run(t, key, sets=None, **opts):
    choice = catalog.by_key(key)
    values = {**catalog.initial(choice), **opts}
    return inputs.run(choice.analysis_class, catalog.build(choice, values, t, sets), t, sets)


def _stored(path: Path, doc) -> None:
    """Fill every analysis's results.json as Prism does when it saves the file."""
    arc = ZipArchive.from_bytes(path.read_bytes())
    for a in doc.project.analyses:
        bundle.put_json(arc, f"analyses/{a.uid}/results.json", {"@class": "AnalysisResults", "content": doc.results(a)})
    path.write_bytes(arc.to_bytes())


def _mean(results):
    return results["samples"]["col0"]["value"]["descriptiveStatistics"]["mean"]


# ------------------------------------------- F05: chosen data sets deleted
def test_deleted_chosen_data_sets_stay_unresolved_after_reopening(tmp_path):
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_table([1, 2, 3], [100, 200, 300], [4, 5, 6], [900, 750, 950]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("t_test"), catalog.initial(catalog.by_key("t_test")), [1, 3])
    path = str(tmp_path / "deleted.prism")
    d.save(path)
    d.delete_datasets(t, [t.datasets[1], t.datasets[3]])
    assert "deleted" in d.results(a)["error"]
    d.save()
    d = Document.open(path)
    a = d.project.analyses[0]
    assert d.source_of(a)[1] == []  # never every data set (A and C) instead
    assert "deleted" in d.results(a)["error"]


def test_partly_deleted_selection_keeps_the_remaining_data_set(tmp_path):
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_table([1, 2, 3], [4, 5, 6], [7, 8, 9]), with_graph=False)
    d.add_analysis(t, catalog.by_key("column_stats"), catalog.initial(catalog.by_key("column_stats")), [1, 2])
    path = str(tmp_path / "partly.prism")
    d.save(path)
    d.delete_datasets(t, [t.datasets[2]])
    d.save()
    d = Document.open(path)
    a = d.project.analyses[0]
    assert d.source_of(a)[1] == [1]
    assert _mean(d.results(a)) == 5


# ------------------------------------------------ F06: an excluded X value
def _excluded_x(doc):
    t = doc.add_table(_table([2, 3, 4], x=[1, 100, 3]), with_graph=False)
    doc.set_excluded(t, [(t.x, 0, 1)], True)
    return t


def test_excluded_x_leaves_its_row_out_of_transforms():
    from refract.ui.document import Document

    t = _excluded_x(Document.new())
    assert t.x_values() == [1.0, None, 3.0]
    assert t.x_values(include_excluded=True) == [1.0, 100.0, 3.0]
    rows = _run(t, "transform", y="Y*X")["_tables"]["Result"]["rows"]
    assert [r[1] for r in rows] == [2.0, None, 12.0]


def test_excluded_x_is_not_plotted():
    from refract.render import graph_types, native
    from refract.ui.document import Document

    d = Document.new()
    t = _excluded_x(d)
    g = native.graph(d.project, d.add_native_graph(t), d.results, d.source_of)
    assert g.series[0].xs == [1.0, 3.0]
    _rows, _titles, _vals, kept = graph_types.kept_cells(t, keep_empty=True)
    assert kept == [0, 2]


def test_excluded_x_is_left_out_of_linear_regression():
    from refract.ui.document import Document

    t = _excluded_x(Document.new())
    assert _run(t, "linear") == _run(_table([2, None, 4], x=[1, "", 3]), "linear")


# ------------------------------------------- F07: exclusions in an edited CSV
def _exported(tmp_path, values, excluded_row):
    from refract import export_scripts as X

    t = _table(values, [10 * (i + 1) for i in range(len(values))])
    t.datasets[0].cell_attributes[(0, excluded_row)] = {"EXCLUDED"}
    spec, titles, cells = X.table_spec(t)
    return spec, titles, cells, str(tmp_path / "t.csv")


def test_exclusion_follows_its_row_when_a_row_above_is_deleted(tmp_path):
    from refract import export_scripts as X
    from refract import reproduce as R

    spec, titles, cells, path = _exported(tmp_path, [1, 999, 3], 1)
    X.write_csv(path, titles, [c[1:] for c in cells])
    t = R.load_table(spec, path)
    assert t.values(0, 0) == [None, 3]
    assert t.datasets[0].cell_attributes == {(0, 0): {"EXCLUDED"}}


def test_exclusion_stays_when_rows_are_appended(tmp_path):
    from refract import export_scripts as X
    from refract import reproduce as R

    spec, titles, cells, path = _exported(tmp_path, [1, 999, 3], 1)
    X.write_csv(path, titles, [c + [v] for c, v in zip(cells, ["7", "40"], strict=True)])
    t = R.load_table(spec, path)
    assert t.values(0, 0) == [1, None, 3, 7]


def test_an_edited_excluded_row_stops_loading(tmp_path):
    from refract import export_scripts as X
    from refract import reproduce as R

    spec, titles, cells, path = _exported(tmp_path, [1, 999, 3], 1)
    X.write_csv(path, titles, [[c[0], "5", c[2]] for c in cells])
    with pytest.raises(ValueError, match="excluded"):
        R.load_table(spec, path)
    X.write_csv(path, titles, [[c[0], c[2]] for c in cells])  # the excluded row itself deleted
    with pytest.raises(ValueError, match="excluded"):
        R.load_table(spec, path)


def test_exported_numbers_rewritten_by_a_spreadsheet_still_match(tmp_path):
    from refract import export_scripts as X
    from refract import reproduce as R

    spec, titles, _cells, path = _exported(tmp_path, ["1.50", "999.0", "3"], 1)
    X.write_csv(path, titles, [["999", "3"], ["20", "30"]])  # first row deleted, numbers reformatted
    t = R.load_table(spec, path)
    assert t.datasets[0].cell_attributes == {(0, 0): {"EXCLUDED"}}


# ------------------------------------------------- F12: all-data PCA variables
def _mv(*cols):
    return _table(*cols, kind="multivariable")


def test_all_data_pca_takes_an_added_variable(tmp_path):
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_mv([2, 5, 3, 4, 2, 1, 6, 5], [0, 4, 2, 4, 1, 5, 6, 7]), with_graph=False)
    d.add_analysis(t, catalog.by_key("pca"), catalog.initial(catalog.by_key("pca")))
    path = str(tmp_path / "pca.prism")
    d.save(path)
    e = d.add_dataset(t, title="Z")
    for r, v in enumerate([4, 7, 2, 3, 2, 8, 1, 1]):
        d.set_cell(t, e, 0, r, str(v))
    assert d.results(d.project.analyses[0])["dataSummary"]["variablesCount"] == 3
    d.save()
    d = Document.open(path)
    a = d.project.analyses[0]
    assert d.results(a)["dataSummary"]["variablesCount"] == 3
    refs = a.parameters["content"]["data"]["variables"]
    assert [r["col"].get("uid") for r in refs] == [ds.uid for ds in d.project.tables[0].datasets]


def test_a_deleted_variable_leaves_a_chosen_list_without_a_stand_in():
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_mv([2, 5, 3, 4, 2, 1], [0, 4, 2, 4, 1, 5], [3, 1, 4, 1, 5, 9], [2, 7, 1, 8, 2, 8]),
                    with_graph=False)
    a = d.add_analysis(t, catalog.by_key("pca"), catalog.initial(catalog.by_key("pca")), [1, 2, 3])
    assert [r["col"]["idx"] for r in a.parameters["content"]["data"]["variables"]] == [1, 2, 3]
    d.delete_datasets(t, [t.datasets[2]])
    assert [r["col"]["idx"] for r in a.parameters["content"]["data"]["variables"]] == [1, 2]


# --------------------------------------- F13: roles among the chosen variables
def test_outcome_defaults_to_a_chosen_variable():
    from refract.ui.analyze import ParametersDialog

    t = _mv([0, 1, 0, 1, 0, 1, 1, 0], [0, 4, 3, 1, 2, 2, 5, 6], [2, 3, 6, 4, 1, 2, 5, 7])
    dlg = ParametersDialog(catalog.by_key("mv_logistic"), t, [1, 2])
    w = dlg.widgets["y"]
    assert [w.itemData(k) for k in range(w.count())] == [1, 2]
    assert dlg.values()["y"] == 1
    cox = ParametersDialog(catalog.by_key("cox"), _mv([1], [2], [3], [4]), [1, 2, 3])
    assert (cox.values()["time"], cox.values()["event"]) == (1, 2)


def test_a_stored_outcome_outside_the_chosen_variables_stays_shown():
    from refract.ui.analyze import ParametersDialog

    t = _mv([0, 1, 0, 1], [0, 4, 3, 1], [2, 3, 6, 4])
    dlg = ParametersDialog(catalog.by_key("mv_logistic"), t, [1, 2], {"y": 0})
    assert dlg.values()["y"] == 0


# ------------------------------------- F14: chained analyses stale at edit time
def _chained_file(path: Path) -> None:
    from refract.ui.document import Document

    d = Document.new()
    d.add_table(_table([1, 2, 3]), with_graph=False)
    d.add_analysis(d.project.tables[0], catalog.by_key("column_stats"), catalog.initial(catalog.by_key("column_stats")))
    d.save(str(path))
    _stored(path, d)
    arc = ZipArchive.from_bytes(path.read_bytes())
    first = d.project.analyses[0].uid
    bundle.edit_json(arc, f"analyses/{first}/sheet.json", lambda s: s.update(resultSheets=[{"uid": "RS-1"}]))
    bundle.put_json(arc, "analyses/CHAINED-1/sheet.json", {
        "@class": "AnalysisSheet", "uid": "CHAINED-1", "fenID": 8, "title": "Second", "analysisClass":
        "COLUMN_STATISTICS", "isAllDataAnalyzed": True, "resultSheets": [{"uid": "RS-2", "title": ""}],
        "inputDataSets": [], "inputSheets": [{"uid": "RS-1", "title": ""}]})
    bundle.put_json(arc, "analyses/CHAINED-1/parameters.json", {"content": {}})
    bundle.put_json(arc, "analyses/CHAINED-1/results.json", {"@class": "AnalysisResults", "content": {"old": 1}})
    bundle.edit_json(arc, "document.json", lambda j: j["sheets"]["analyses"].append("CHAINED-1"))
    path.write_bytes(arc.to_bytes())


def test_a_chained_analysis_is_stale_as_soon_as_the_first_table_is_edited(tmp_path):
    from refract.ui.document import Document
    from refract.ui.views import ResultView

    path = tmp_path / "chain.prism"
    _chained_file(path)
    d = Document.open(str(path))
    t = d.project.tables[0]
    down = next(a for a in d.project.analyses if a.uid == "CHAINED-1")
    assert d.stored_is_current(down)
    view = ResultView(d, down)
    told = []
    d.analysisChanged.connect(told.append)
    d.set_cell(t, t.datasets[0], 0, 2, "30")
    assert any(a is down for a in told)  # its view refreshed at once
    assert not d.stored_is_current(down)
    assert "Showing Prism's stored results" not in view.info.text()


# --------------------------------------- F15: the low-level writer's stored results
def test_save_project_empties_the_results_of_a_changed_table(tmp_path):
    from refract.formats import open_document, prism_writer
    from refract.ui.document import Document

    path = tmp_path / "writer.prism"
    _chained_file(path)
    project = open_document(str(path))
    project.tables[0].datasets[0].subcolumns[0][2] = "30"
    _out, touched = prism_writer.save_project(str(path), project, str(path))
    first = project.analyses[0].uid
    assert f"analyses/{first}/results.json" in touched
    assert all(not a.results.get("content") for a in project.analyses)
    arc = ZipArchive.from_bytes(path.read_bytes())
    for uid in (first, "CHAINED-1"):
        assert json.loads(arc.read(f"analyses/{uid}/results.json")) == {"@class": "AnalysisResults"}
    d = Document.open(str(path))
    a = next(a for a in d.project.analyses if a.uid == first)
    assert not d.stored_is_current(a)
    assert _mean(d.results(a)) == 11


def test_save_project_keeps_the_results_of_unchanged_tables(tmp_path):
    from refract.formats import open_document, prism_writer

    path = tmp_path / "same.prism"
    _chained_file(path)
    project = open_document(str(path))
    _out, touched = prism_writer.save_project(str(path), project, None)
    assert touched == []
    assert all(a.results.get("content") for a in project.analyses)


# ------------------------------------- F20: complete rows with X and each Y
def test_complete_rows_is_disabled_and_explained_for_x_with_each_y():
    from refract.ui.analyze import ParametersDialog

    t = _table([1, 2, 3], [4, None, 2], x=range(3))
    dlg = ParametersDialog(catalog.by_key("correlation"), t, [0, 1], {"complete": True, "pairs": "CONTROL_VS_ALL"})
    w = dlg.widgets["complete"]
    assert not w.isEnabled() and "ignores" in w.toolTip()
    assert dlg.values()["complete"] is True  # the stored setting round-trips
    dlg.set_value("pairs", "ALL_VS_ALL")
    assert w.isEnabled() and not w.toolTip()
