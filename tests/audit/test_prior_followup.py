"""Earlier external checks: synthetic follow-up regression probes (26 cases).

Ported from the audit-4 bundle (test_followup.py); node ids are mapped in tests/audit/MANIFEST.csv.
A test that ends early on a ValueError now requires a domain refusal (support.is_domain_refusal):
a LinAlgError or an arithmetic message such as "math domain error" fails."""

import math
from pathlib import Path

import pytest
from scipy.stats import chi2

from refract import export_scripts, reproduce
from refract.formats import bundle, open_document, prism_writer
from refract.formats.zipio import ZipArchive
from refract.model import templates
from refract.model.document import DataSet, DataTable
from refract.stats import catalog, report
from refract.ui.analyze import ParametersDialog
from refract.ui.document import Document
from refract.ui.views import ResultView

from . import support
from .support import is_domain_refusal, run, table


def test_single_constant_decimal():
    result = run(table([0.1] * 3), "one_sample")
    test = result["samples"]["col0"]["value"]["tTestModel"]["tTest"]
    assert test["status"] == "SD_ZERO", test


def test_two_constant_decimals():
    result = run(table([0.1] * 3, [0.2] * 3), "t_test")
    test = result["unpairedTTestModel"]["unpairedTTest"]
    assert test["status"] == "SD_ZERO", test


def test_constant_decimal_fdr():
    t = DataTable("T", "grouped", "y_replicates", [
        DataSet("A", [["0.1"]] * 3), DataSet("B", [["0.2"]] * 3)], 1, 3)
    summary = run(t, "multiple_t")["summary"]
    assert (summary["validTestCount"], summary["discoveryCount"]) == (0, 0)


def test_one_pair_cannot_be_significant():
    t = table([1, None, None, 2, 3, 4], [10, 11, 12, None, None, None], [20, 22, 21, 19, 17, 16])
    out = run(t, "one_way", design="REPEATED_MEASURES_ANOVA", test="HOLM_SIDAK")
    model = out.get("repeatedMeasuresRemlAnovaModel", {})
    tests = model.get("multipleComparisons", {}).get("tests", {})
    ab = tests.get("col0", {}).get("value", {}).get("col1", {}).get("value", {})
    assert not ab.get("pValueAdjusted", {}).get("isSignificant"), ab


def test_constant_difference_does_not_abort_anova():
    t = table([1, 2, 3, 4], [2, 3, 4, 5], [3, 6, 5, 1])
    out = run(t, "one_way", design="REPEATED_MEASURES_ANOVA", test="HOLM_SIDAK")
    assert "repeatedMeasuresAnovaModel" in out or any(k.endswith("Model") for k in out)


def test_summary_auc():
    t = DataTable("T", "xy", "y_sd_n", [DataSet("A", [["1", "3", "1"], ["1"] * 3, ["10"] * 3])],
                  3, x=DataSet("X", [["0", "1", "2"]], role="X"))
    summary = run(t, "auc")["samples"]["col0"]["value"]["summary"]
    assert summary["totalArea"] == pytest.approx(4)


def test_summary_leading_blank():
    d = Document.new()
    t = d.add_table(templates.make("column", "T", data_format="y_sd_n", sample=True), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("t_test"), {}, [0, 1])
    def test():
        return d.results(a)["unpairedTTestModel"]["unpairedTTest"]
    before = test()
    assert before["status"] == "VALID"
    d.insert_rows(t, 0)
    assert test() == before


def test_deleted_selected_inputs_stay_missing(tmp_path):
    d = Document.new()
    t = d.add_table(table([1, 2, 3], [100, 200, 300], [4, 5, 6], [900, 750, 950]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("t_test"), {}, [1, 3])
    path = str(tmp_path / "delete.prism")
    d.save(path)
    d.delete_datasets(t, [t.datasets[1], t.datasets[3]])
    assert "error" in d.results(a)
    d.save()
    reopened = Document.open(path)
    if reopened.project.analyses:
        result = reopened.results(reopened.project.analyses[0])
        assert result.get("unpairedTTestModel", {}).get("unpairedTTest", {}).get("status") != "VALID", result


def test_csv_deletion_preserves_exclusion(tmp_path):
    t = table([1, 999, 3])
    t.datasets[0].cell_attributes[(0, 1)] = {"EXCLUDED"}
    spec, titles, cells = export_scripts.table_spec(t)
    path = str(tmp_path / "edited.csv")
    export_scripts.write_csv(path, titles, [col[1:] for col in cells])
    try:
        edited = reproduce.load_table(spec, path)
    except ValueError as exc:
        assert is_domain_refusal(exc), exc
        return
    assert edited.values(0, 0) == [None, 3]


def test_x50_confidence_region():
    y = [1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0]
    model = run(table(y, x=[i // 2 for i in range(12)]), "logistic")["models"]["col0"]["value"]["model"]
    # The line with both coefficients zero is feasible at every candidate X50.
    delta = 2 * len(y) * math.log(2) - model["goodnessOfFit"]["deviance"]
    assert delta < chi2.ppf(.95, 1)
    ci = model["parameters"]["X when Y=50%"].get("ci") or {}
    assert all(not isinstance(ci.get(k), (int, float)) or not math.isfinite(ci[k])
               for k in ("lower", "upper")), ci


@pytest.mark.parametrize("key,y", [("mv_linear", [2, 5, 1, 2]), ("mv_logistic", [0, 1, 0])])
def test_undefined_aicc_does_not_abort_fit(key, y):
    result = run(table(y, range(len(y)), kind="multivariable"), key, y=0)
    assert "models" in result


def test_cox_invalid_event_coding():
    data = [range(1, 13), [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2], [0, 1] * 6]
    counts = []
    for order in (range(12), [1, 0, *range(2, 12)]):
        t = table(*[[c[i] for i in order] for c in data], kind="multivariable")
        try:
            result = run(t, "cox")
        except ValueError as exc:
            assert is_domain_refusal(exc), exc
            return
        if result["status"]["error"] != "VALID":
            return
        counts.append(result["dataSummary"]["eventsCount"])
    assert counts[0] == counts[1], counts


def test_duplicate_subject_factor():
    p_values = []
    for a, b in ((1, 100), (100, 1)):
        t = table([a, b, 2, 4, 5, 6, 7, 9, 11], [0, 0, 1, 0, 1, 0, 1, 0, 1],
                  [1, 1, 1, 2, 2, 3, 3, 4, 4], kind="multivariable")
        try:
            result = run(t, "mv_t", y=0, factor=1, subject=2, design="PAIRED_T_TEST")
        except ValueError as exc:
            assert is_domain_refusal(exc), exc
            return
        if result["status"]["error"] != "VALID":
            return
        p_values.append(result["pairedTTestModel"]["pairedTTest"]["pValue"]["value"])
    assert p_values[0] == pytest.approx(p_values[1])


def test_zero_spread_multivariable_paired():
    t = table([1, 2] * 3, [0, 1] * 3, [1, 1, 2, 2, 3, 3], kind="multivariable")
    result = run(t, "mv_t", y=0, factor=1, subject=2, design="PAIRED_T_TEST")
    assert result["pairedTTestModel"]["pairedTTest"]["status"] == "SD_ZERO"


@pytest.mark.parametrize("obs,expected", [([-1, 10], "50,50"), ([10, 90], "10,abc")])
def test_invalid_observed_expected(obs, expected):
    try:
        result = run(table(obs), "observed_expected", expected=expected)
    except ValueError as exc:
        assert is_domain_refusal(exc), exc
        return
    assert result["status"]["error"] != "VALID", result


def test_inactive_xy_option_is_explained():
    t = table([1, 2, 3], [4, None, 2], x=range(3))
    dialog = ParametersDialog(catalog.by_key("correlation"), t, [0, 1], {"complete": True})
    w = dialog.widgets["complete"]
    assert w.isHidden() or not w.isEnabled() or w.toolTip().strip()


def test_explain_failure_in_report():
    out = run(table([1, 1, 1], [2, 2, 2]), "t_test")
    assert out["unpairedTTestModel"]["unpairedTTest"]["status"] == "SD_ZERO"
    assert report.text(report.build(out)).strip()


def stored_file(path: Path):
    """Save a one-column project with stored results (shared builder, see support.stored_file)."""
    return support.stored_file(path, Document)


def test_writer_invalidates_results(tmp_path):
    path = str(tmp_path / "cached.prism")
    stored_file(Path(path))
    project = open_document(path)
    project.tables[0].datasets[0].subcolumns[0][2] = "30"
    prism_writer.save_project(path, project, path)
    doc = Document.open(path)
    a = doc.project.analyses[0]
    def mean(r):
        return r["samples"]["col0"]["value"]["descriptiveStatistics"]["mean"]
    assert mean(doc.results(a)) == 11
    if doc.stored_is_current(a):
        assert mean(a.results["content"]) == 11


def test_unsaved_chain_staleness(tmp_path):
    path = tmp_path / "chain.prism"
    first = stored_file(path)
    arc = ZipArchive.from_bytes(path.read_bytes())
    bundle.edit_json(arc, f"analyses/{first}/sheet.json", lambda s: s.update(resultSheets=[{"uid": "RS"}]))
    child = {"@class": "AnalysisSheet", "uid": "CHILD", "fenID": 8, "title": "Second",
             "analysisClass": "COLUMN_STATISTICS", "isAllDataAnalyzed": True,
             "resultSheets": [{"uid": "RS2", "title": ""}], "inputDataSets": [],
             "inputSheets": [{"uid": "RS", "title": ""}]}
    bundle.put_json(arc, "analyses/CHILD/sheet.json", child)
    bundle.put_json(arc, "analyses/CHILD/parameters.json", {"content": {}})
    bundle.put_json(arc, "analyses/CHILD/results.json", {"@class": "AnalysisResults", "content": {"old": 1}})
    bundle.edit_json(arc, "document.json", lambda j: j["sheets"]["analyses"].append("CHILD"))
    path.write_bytes(arc.to_bytes())
    doc = Document.open(str(path))
    t = doc.project.tables[0]
    downstream = doc.project.analyses[1]
    assert doc.stored_is_current(downstream)
    doc.set_cell(t, t.datasets[0], 0, 2, "30")
    view = ResultView(doc, downstream)
    assert not doc.stored_is_current(downstream), view.info.text()


def test_excluded_x_in_transform():
    d = Document.new()
    t = d.add_table(table([2, 3, 4], x=[1, 100, 3]), with_graph=False)
    d.set_excluded(t, [(t.x, 0, 1)], True)
    rows = run(t, "transform", y="Y*X")["_tables"]["Result"]["rows"]
    assert all(row[1] != 300 for row in rows), rows


def test_excluded_x_in_graph():
    from refract.render import native
    d = Document.new()
    t = d.add_table(table([2, 3, 4], x=[1, 100, 3]), with_graph=False)
    d.set_excluded(t, [(t.x, 0, 1)], True)
    g = native.graph(d.project, d.add_native_graph(t), d.results, d.source_of)
    assert 100 not in g.series[0].xs


def test_all_data_pca(tmp_path):
    d = Document.new()
    t = d.add_table(table([2, 5, 3, 4, 2, 1, 6, 5], [0, 4, 2, 4, 1, 5, 6, 7], kind="multivariable"),
                    with_graph=False)
    d.add_analysis(t, catalog.by_key("pca"), {})
    path = str(tmp_path / "pca.prism")
    d.save(path)
    e = d.add_dataset(t, title="Z")
    for r, v in enumerate([4, 7, 2, 3, 2, 8, 1, 1]):
        d.set_cell(t, e, 0, r, str(v))
    d.save()
    d = Document.open(path)
    a = d.project.analyses[0]
    if getattr(a, "all_data", True):
        assert d.results(a)["dataSummary"]["variablesCount"] == 3
        assert len(a.input_datasets) == 3


def test_selected_response_variable():
    t = table([0, 1, 0, 1, 0, 1, 1, 0], [0, 4, 3, 1, 2, 2, 5, 6], [2, 3, 6, 4, 1, 2, 5, 7],
              kind="multivariable")
    dialog = ParametersDialog(catalog.by_key("mv_logistic"), t, [1, 2])
    assert dialog.values()["y"] in [1, 2]


def test_survival_zero_median():
    t = table([1, 1, 1, None, None, None], [None, None, None, 1, 1, 1], x=[0, 0, 2, 1, 2, 3])
    t.kind = "survival"
    result = run(t, "survival")
    # Stored Prism reference in audit1/f/sv_zero_median.
    assert result["status"]["error"] == "VALID"
    assert "X_NOT_TIME" in result["status"]["warning"]
    assert result["dataSummary"]["col0"]["value"]["impossibleDataRowCount"] == 2
    assert result["dataSummary"]["col0"]["value"]["medianSurvival"] == 2
    assert result["ratios"]["ratio"]["value"]["medianSurvivalRatio"] == 1
