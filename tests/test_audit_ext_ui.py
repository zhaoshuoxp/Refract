"""Regression tests for the external audit of saving, graphs, Change Parameters
and exported scripts: stored results after a data edit, significance stars
when empty rows are left out of a grouped graph, every analysis' parameter
dialog accepted unchanged, analyses of all data sets after data sets are
added, and rows appended to an exported CSV. Synthetic data only."""

from __future__ import annotations

import contextlib
import copy
import csv
import io
import json
import os
from pathlib import Path

import pytest

from refract.formats import bundle
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.model.document import DataSet, DataTable
from refract.stats import catalog


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    from refract.render import qt

    return qt.ensure_app()


def _column(*cols):
    return DataTable("T", "column", "y_single", [DataSet(chr(65 + i), [list(map(str, c))]) for i, c in enumerate(cols)],
                     max(len(c) for c in cols))


def _with_stored_results(path: Path, doc) -> None:
    """Fill every analysis's results.json as Prism does when it saves the file."""
    arc = ZipArchive.from_bytes(path.read_bytes())
    for a in doc.project.analyses:
        bundle.put_json(arc, f"analyses/{a.uid}/results.json", {"@class": "AnalysisResults", "content": doc.results(a)})
    path.write_bytes(arc.to_bytes())


def _mean(results):
    return results["samples"]["col0"]["value"]["descriptiveStatistics"]["mean"]


# ------------------------------------------------- 04: stored results after a data edit
def test_saving_a_data_edit_empties_the_stored_results(tmp_path):
    from refract.ui.document import Document
    from refract.ui.views import ResultView

    d = Document.new()
    t = d.add_table(_column([1, 2, 3]), with_graph=False)
    other = d.add_table(_column([5, 6, 7]), with_graph=False)
    d.add_analysis(t, catalog.by_key("column_stats"), {})
    d.add_analysis(other, catalog.by_key("column_stats"), {})
    path = tmp_path / "stored.prism"
    d.save(str(path))
    _with_stored_results(path, d)
    d = Document.open(str(path))
    t, other = d.project.tables
    a, b = d.project.analyses
    assert d.stored_is_current(a) and d.stored_is_current(b)
    d.set_cell(t, t.datasets[0], 0, 2, "30")
    touched = d.save()
    assert f"analyses/{a.uid}/results.json" in touched
    arc = ZipArchive.from_bytes(path.read_bytes())
    assert json.loads(arc.read(f"analyses/{a.uid}/results.json")) == {"@class": "AnalysisResults"}
    assert "content" in json.loads(arc.read(f"analyses/{b.uid}/results.json"))  # another table's: kept
    d = Document.open(str(path))
    a, b = d.project.analyses
    assert not d.stored_is_current(a) and d.stored_is_current(b)
    assert _mean(d.results(a)) == 11
    view = ResultView(d, a)
    assert view.source.isHidden() or view.source.currentData() != "stored"
    assert d.save() == []  # nothing more to empty


def test_analyses_chained_off_an_edited_table_are_emptied_too(tmp_path):
    """An analysis of another analysis's result sheet (Prism chains them) shows
    results of the old data as well."""
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_column([1, 2, 3], [2, 4, 9]), with_graph=False)
    d.add_analysis(t, catalog.by_key("transform"), {"y": "Y*K", "k": 2.0})
    path = tmp_path / "chained.prism"
    d.save(str(path))
    arc = ZipArchive.from_bytes(path.read_bytes())
    first = d.project.analyses[0].uid
    result_sheet, chained, deeper = "RESULT-SHEET-1", "CHAINED-1", "CHAINED-2"

    def sheet(uid, reads):
        return {"@class": "AnalysisSheet", "uid": uid, "fenID": 9, "title": uid, "analysisClass": "COLUMN_STATISTICS",
                "isAllDataAnalyzed": True, "resultSheets": [{"uid": uid + "-R", "title": ""}],
                "inputDataSets": [], "inputSheets": [{"uid": reads, "title": ""}]}
    bundle.edit_json(arc, f"analyses/{first}/sheet.json",
                     lambda s: s.__setitem__("resultSheets", [{"uid": result_sheet, "title": ""}]))
    for uid, reads in ((chained, result_sheet), (deeper, chained + "-R")):
        bundle.put_json(arc, f"analyses/{uid}/sheet.json", sheet(uid, reads))
        bundle.put_json(arc, f"analyses/{uid}/parameters.json", {"content": {}})
        bundle.put_json(arc, f"analyses/{uid}/results.json", {"@class": "AnalysisResults", "content": {"old": 1}})
        bundle.edit_json(arc, "document.json", lambda j, uid=uid: j["sheets"]["analyses"].append(uid))
    path.write_bytes(arc.to_bytes())
    d = Document.open(str(path))
    t = d.project.tables[0]
    d.set_cell(t, t.datasets[0], 0, 0, "10")
    d.save()
    arc = ZipArchive.from_bytes(path.read_bytes())
    for uid in (chained, deeper):
        assert json.loads(arc.read(f"analyses/{uid}/results.json")) == {"@class": "AnalysisResults"}


# ------------------------------------------- 06: stars when empty rows are left out
def _grouped_with_an_empty_row():
    return DataTable("Groups", "grouped", "y_replicates", [
        DataSet(name, [[str(s), "", str(20 * i + s), str(30 * i + s + 2)] for s in range(3)])
        for i, name in enumerate(["A", "B"])], 4, 3,
        row_titles=DataSet("Rows", [["before", "", "effect", "after"]], role="RT"))


@pytest.mark.parametrize("style", ["grp_bars", "grp_box", "grp_violin_h", "grp_means", "grp_scatter_sep",
                                   "grp3_bars", "default"])
def test_stars_stay_on_their_row(style):
    from refract.render import native
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_grouped_with_an_empty_row(), with_graph=False)
    d.add_analysis(t, catalog.by_key("two_way"), {"compare": "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SINGLE_FAMILY"})
    g = native.graph(d.project, d.add_native_graph(t, style=style), d.results, d.source_of)
    places = g.places or range(len(g.categories))

    def at(x: float) -> str:
        return min(zip(places, g.categories, strict=True), key=lambda p: abs(p[0] - x))[1]

    labels = sorted((at(b["x1"]), at(b["x2"])) for b in g.significance)
    assert labels == [("after", "after"), ("effect", "effect")]  # the last row's comparison is drawn too


# ------------------------------------------------- 07: Change Parameters, every choice
MV = DataTable("MV", "multivariable", "y_single", [
    DataSet("Time", [["3", "5", "8", "2", "9", "4", "7", "6"]]),
    DataSet("Event", [["1", "0", "1", "1", "0", "1", "0", "1"]]),
    DataSet("Dose", [["1", "2", "3", "1", "2", "3", "1", "2"]]),
    DataSet("Response", [["2.1", "4.0", "3.6", "1.8", "4.4", "3.1", "2.2", "3.9"]]),
    DataSet("Sex", [["F", "M", "F", "M", "F", "M", "F", "M"]]),
    DataSet("Subject", [["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"]])], 8)


def _table(kind: str) -> DataTable:
    if kind == "column":
        return _column([0.01, 0.2, 0.03, 0.04, 0.3], [0.5, 0.6, 0.7, 0.65, 0.4], [0.2, 0.25, 0.3, 0.1, 0.15],
                       [0.9, 0.8, 0.85, 0.7, 0.75])
    if kind == "xy":
        return DataTable("T", "xy", "y_single", [DataSet(chr(65 + i), [[str(v * (i + 1) + i) for v in (1, 3, 4, 8, 9)]])
                                                 for i in range(3)], 5,
                         x=DataSet("X", [["1", "2", "3", "4", "5"]], role="X"))
    if kind == "grouped":
        return DataTable("T", "grouped", "y_replicates",
                         [DataSet(chr(65 + i), [[str(r * 3 + s + i) for r in range(3)] for s in range(2)])
                          for i in range(4)], 3, 2, row_titles=DataSet("Rows", [["r1", "r2", "r3"]], role="RT"))
    if kind == "multivariable":
        return copy.deepcopy(MV)
    if kind == "nested":
        return T.make("nested", "T", n_sets=3)
    return T.make(kind, "T", sample=True)


# (choice, table kind, data sets (None: as many as it takes), options other than the defaults)
CASES = [
    ("column_stats", "column", None, {"level": 90.0}),
    ("t_test", "column", None, {"design": "WELCH_T_TEST", "alpha": 0.01}),
    ("one_way", "column", None, {"design": "REPEATED_MEASURES_ANOVA", "compare": "SELECTED_VS_SELECTED",
                                 "test": "HOLM_SIDAK", "control": 2, "pairs": [[1, 2]], "alpha": 0.01}),
    ("one_way", "column", None, {"design": "BROWN_FORSYTHE_ANOVA", "test": "DUNNET_T3"}),
    ("one_way", "column", None, {"compare": "CONTROL_VS_ALL", "test": "FISHER_LSD", "control": 1, "alpha": 0.02}),
    ("one_sample", "column", None, {"design": "WILCOXON_SIGNED_RANK_TEST", "mu": 2.5, "alpha": 0.01}),
    ("normality", "column", None, {"andersonDarling": False, "kolmogorovSmirnov": False, "alpha": 0.01}),
    ("frequency", "column", None, {"cumulative": True, "tabulate": "RELATIVE_PERCENTAGES", "bin": 0.5}),
    ("outliers", "column", None, {"method": "GRUBBS_MULTIPLE", "q": 5.0, "grubbs_alpha": 0.01}),
    ("bland_altman", "column", None, {"calc": "B_DIV_A"}),
    ("roc", "column", None, {"ci": "CLOPPER_PEARSON", "as": "FRACTION", "level": 90.0}),
    ("corr_matrix", "column", None, {"design": "NONPARAMETRIC", "one_tailed": True, "complete": True, "level": 90.0}),
    ("observed_expected", "column", None, {"expected": "1, 2, 3, 4, 5.5", "as": "COUNTS", "test": "BINOMIAL_TEST",
                                           "ci": "CI_PROPORTION_METHOD_CLOPPER_PEARSON"}),
    ("p_values", "column", None, {"method": "BENJAMINI_HOCHBERG", "q": 5.0}),
    ("p_values", "column", None, {"method": "HOLM_SIDAK", "alpha": 0.01}),
    ("three_way", "grouped", None, {"means": True}),
    ("two_way", "grouped", None, {"design": "REPEATED_MEASURES_BY_ROWS", "interaction": False,
                                  "compare": "COMPARE_ROWS", "test": "HOLM_SIDAK", "alpha": 0.01}),
    ("multiple_t", "grouped", None, {"design": "MULTIPLE_MANN_WHITNEY_TESTS", "correction": "STATISTICAL"}),
    ("linear", "xy", None, {}),
    ("correlation", "xy", None, {"pairs": "ALL_VS_ALL", "design": "NONPARAMETRIC", "one_tailed": True,
                                 "complete": True, "level": 90.0}),
    ("correlation", "xy", None, {"design": "NONPARAMETRIC", "one_tailed": True}),
    ("nonlinear", "xy", None, {"equation": "line", "level": 99.0}),
    ("interpolate", "xy", None, {"equation": "quadratic"}),
    ("spline", "xy", None, {"type": "SMOOTHING_SPLINE", "resolution": "FINE", "knots": 6.0}),
    ("deming", "xy", None, {"sd": "DIFFERENT_SD", "xsd": 2.0, "ysd": 3.0, "reps": "AVERAGE"}),
    ("smooth", "xy", None, {"what": "INTEGRAL", "smooth": False, "neighbors": 3.0, "order": "0", "y0": 1.5}),
    ("auc", "xy", None, {"baseline": 1.5, "positive": False}),
    ("logistic", "xy", None, {"level": 90.0}),
    ("nested_t", "nested", None, {"alpha": 0.01}),
    ("nested_one_way", "nested", None, {}),
    ("select", "multivariable", None, {"defs": "A, log(B)", "first": 2.0, "last": 5.0}),
    ("extract", "multivariable", None, {"y": 3, "rows": 4, "cols": 5, "prefix": True}),
    ("extract", "multivariable", None, {"fmt": "COLUMN", "y": 3, "rows": 4}),
    ("mv_corr", "multivariable", [0, 2, 3], {"design": "NONPARAMETRIC", "one_tailed": True, "complete": True,
                                             "level": 90.0}),
    ("mv_linear", "multivariable", [2, 3, 0], {"y": 3}),
    ("mv_logistic", "multivariable", [1, 2, 3], {"y": 2}),  # default: the first chosen variable
    ("cox", "multivariable", [0, 1, 2, 3], {"time": 2}),
    ("pca", "multivariable", [0, 2, 3], {"method": "SPECIFIC_NUMBER", "components": 3.0}),
    ("mv_desc", "multivariable", None, {"level": 90.0, "more": True}),
    ("mv_t", "multivariable", None, {"design": "WELCH_T_TEST", "alpha": 0.01, "y": 3, "factor": 4}),
    ("mv_t", "multivariable", None, {"design": "PAIRED_T_TEST", "y": 3, "factor": 4, "subject": 5}),
    ("mv_nonlinear", "multivariable", None, {"equation": "line", "level": 99.0, "x": 2, "y": 3, "factor": 4}),
    ("mv_survival", "multivariable", None, {"x": 0, "y": 1, "factor": 4, "post": "ALL_VS_ALL"}),
    ("hclust", "multivariable", [0, 2, 3, 5], {"linkage": "COMPLETE", "transform": "ROW_CENTER", "clusters": 2.0,
                                               "columns": True}),
    ("kmeans", "multivariable", [0, 2, 3], {"min": 2.0, "max": 5.0, "transform": "NONE"}),
    ("nway", "multivariable", [4, 5, 3], {"y": 3}),  # default: the first chosen variable
    ("transform", "column", None, {"y": "Y*K", "k": 3.0}),
    ("transform", "xy", None, {"y": "Y*K", "x": "LOG10(X)", "k": 3.0}),
    ("transform", "xy", None, {"y": "", "x": "X*K", "k": 2.0}),
    ("normalize", "column", None, {"zero": "CUSTOM", "zero_value": 1.5, "hundred": "SUM_OF_VALUES",
                                   "fractions": True}),
    ("normalize", "xy", None, {"zero": "FIRST", "hundred": "CUSTOM", "hundred_value": 50.0}),
    ("baseline", "xy", None, {"where": "LAST_ROW", "expr": "PERCENT"}),
    ("row_stats", "grouped", None, {"stat": "MEDIAN_WITH_RANGE", "per_set": True, "level": 90.0}),
    ("transpose", "xy", None, {}),
    ("fraction", "column", None, {"of": "ROW", "pct": True, "ci": True, "method": "CLOPPER_PEARSON",
                                  "level": 90.0}),
    ("prune", "xy", None, {"mode": "GROUPS", "from": 2.0, "to": 4.0, "n": 4.0, "above": True, "threshold": 2.0}),
    ("survival", "survival", None, {}),
    ("contingency", "contingency", None, {"method": "CHI_SQUARE_TEST", "alpha": 0.01}),
]


def test_every_choice_has_a_round_trip_case():
    assert {c.key for _, cs in catalog.CATALOG for c in cs} == {k for k, *_ in CASES}


@pytest.mark.parametrize("key,kind,sets,opts", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_change_parameters_accepted_unchanged(key, kind, sets, opts, monkeypatch):
    """Open an analysis's parameter dialog the way the window does: it is the
    dialog that made the analysis, it shows every option as chosen, and OK
    without touching anything leaves the parameters as they were."""
    from refract.ui import analyze as AN
    from refract.ui.main_window import MainWindow

    choice = catalog.by_key(key)
    assert kind in choice.kinds
    t = _table(kind)
    n = len(t.datasets)
    sets = sets if sets is not None else list(range(min(n, choice.max_sets or n)))
    made = AN.ParametersDialog(choice, t, sets, opts).values()  # what the user chose in the dialog
    defaults = AN.ParametersDialog(choice, t, sets).values()
    assert all(made[k] != defaults[k] for k in opts), "the case must choose options other than the defaults"
    w = MainWindow()
    w.new_project(t)
    t = w.doc.project.tables[-1]
    a = w.analyze(t, key, made, sets)
    before = copy.deepcopy(a.parameters["content"])
    p = AN.parameters_dialog(w.doc, a)
    assert p.choice.key == key
    assert p.values() == made  # every option the dialog shows is read back from the parameters
    monkeypatch.setattr(AN.ParametersDialog, "exec", lambda self: True)
    w.change_parameters(a)
    assert a.parameters["content"] == before
    w.doc.set_parameters(a, p.choice, p.values())  # also without saying what the dialog showed
    assert a.parameters["content"] == before
    w.doc.undo.setClean()
    w.close()


def test_a_changed_option_keeps_what_the_dialog_does_not_show():
    """Parameters hold more than a dialog shows (a Multiple variables design,
    Prism's own settings): changing one option changes only what it builds."""
    from refract.ui import analyze as AN
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(copy.deepcopy(MV), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("mv_t"), {"y": 3, "factor": 4})
    a.parameters["content"]["prismOnly"] = {"kept": True}
    before = copy.deepcopy(a.parameters["content"])
    p = AN.parameters_dialog(d, a)
    p.set_value("alpha", 0.01)
    d.set_parameters(a, p.choice, p.values(), p.shown)
    after = a.parameters["content"]
    assert after["options"]["significanceLevel"] == 0.01
    assert after["variableDesign"] == before["variableDesign"]
    assert after["report"] == before["report"] and after["prismOnly"] == {"kept": True}
    assert {k: v for k, v in after.items() if k != "options"} == {k: v for k, v in before.items() if k != "options"}


def test_change_parameters_picks_the_choice_by_table_and_parameters():
    assert catalog.for_class("CORRELATION", {}, "xy").key == "correlation"
    assert catalog.for_class("CORRELATION", {}, "column").key == "corr_matrix"
    assert catalog.for_class("CORRELATION", {}, "multivariable").key == "mv_corr"
    assert catalog.for_class("T_TESTS_AND_NONPARAMETRIC", {"variableDesign": {}}, "multivariable").key == "mv_t"
    assert catalog.for_class("T_TESTS_AND_NONPARAMETRIC", {}, "column").key == "t_test"
    assert catalog.for_class("NONLINEAR_REGRESSION", {"variableDesign": {}}, "multivariable").key == "mv_nonlinear"
    assert catalog.for_class("SURVIVAL", {}, "survival").key == "survival"


# ---------------------------------------------- 19: analyses of all data sets
def test_data_sets_added_later_stay_analysed_after_saving(tmp_path):
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_column([1, 2, 3], [3, 4, 6]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("column_stats"), {})  # all data sets (what the window passes)
    path = tmp_path / "all.prism"
    d.save(str(path))
    c = d.add_dataset(t, title="C")
    d.set_cell(t, c, 0, 0, "7")
    d.save()
    sheet = json.loads(ZipArchive.from_bytes(path.read_bytes()).read(f"analyses/{a.uid}/sheet.json"))
    assert sheet["isAllDataAnalyzed"] is True
    assert [(x["title"], x["idx"]) for x in sheet["inputDataSets"]] == [("A", "A"), ("B", "B"), ("C", "C")]
    d = Document.open(str(path))
    a = d.project.analyses[0]
    assert a.all_data and len(d.results(a)["samples"]) == 3
    t = d.project.tables[0]
    x = d.add_dataset(t, title="D")  # in a reopened session (also a file Prism saved)
    d.set_cell(t, x, 0, 0, "9")
    assert len(d.results(a)["samples"]) == 4
    d.save()
    d = Document.open(str(path))
    assert len(d.results(d.project.analyses[0])["samples"]) == 4


def test_analyses_of_chosen_data_sets_do_not_take_new_ones(tmp_path):
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_column([1, 2, 3], [3, 4, 6], [5, 5, 6]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("column_stats"), {}, [0, 1])
    path = tmp_path / "some.prism"
    d.save(str(path))
    d.add_dataset(t, title="D")
    d.save()
    d = Document.open(str(path))
    a = d.project.analyses[0]
    assert not a.all_data and len(d.results(a)["samples"]) == 2


# ---------------------------------------------- 21: rows appended to an exported CSV
@pytest.mark.parametrize("edit", ["append", "below_a_shorter_column", "delete"])
def test_exported_scripts_read_the_csv_as_edited(tmp_path, edit):
    from refract import export_scripts, reproduce
    from refract.cli import run_script
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_column([1, 2, 3, 4], [5, 6]), with_graph=False)
    d.add_analysis(t, catalog.by_key("column_stats"), {})
    folder = Path(export_scripts.export_document_table(d, t, str(tmp_path)).folder)
    path = next(folder.glob("*.csv"))
    with path.open(newline="", encoding=reproduce.ENCODING) as f:
        rows = list(csv.reader(f))
    if edit == "append":
        rows.append(["100", "200"])
    elif edit == "below_a_shorter_column":
        rows[3][1] = "60"
    else:
        rows.pop()
    with path.open("w", newline="", encoding=reproduce.ENCODING) as f:
        csv.writer(f).writerows(rows)
    table = reproduce.load_table(export_scripts.table_spec(t)[0], str(path))
    assert table.n_rows == {"append": 5, "below_a_shorter_column": 4, "delete": 3}[edit]
    assert table.datasets[1].subcolumns[0] == {"append": ["5", "6", "", "", "200"],
                                               "below_a_shorter_column": ["5", "6", "60"], "delete": ["5", "6"]}[edit]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = run_script(str(folder / "analyses.py"))
    assert code != 0 and "DIFFERENT" in out.getvalue() and "identical" not in out.getvalue()


def test_exported_scripts_unchanged_csv_is_identical(tmp_path):
    from refract import export_scripts
    from refract.cli import run_script
    from refract.ui.document import Document

    d = Document.new()
    t = d.add_table(_column([1, 2, 3, 4], [5, 6, ""]), with_graph=False)
    d.add_analysis(t, catalog.by_key("column_stats"), {})
    folder = Path(export_scripts.export_document_table(d, t, str(tmp_path)).folder)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = run_script(str(folder / "analyses.py"))
    assert code == 0 and "identical" in out.getvalue()
