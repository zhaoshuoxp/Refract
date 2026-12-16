"""Earlier external checks: audit-verified behaviour (30 cases).

Ported from the audit-4 bundle (test_audit_verified.py); node ids are mapped in tests/audit/MANIFEST.csv.
A test that ends early on a ValueError now requires a domain refusal (support.is_domain_refusal):
a LinAlgError or an arithmetic message such as "math domain error" fails."""

import pytest
from scipy import stats

from refract.formats import bundle
from refract.formats.zipio import ZipArchive
from refract.model.document import DataSet, DataTable
from refract.stats import catalog, inputs
from refract.ui.analyze import ParametersDialog
from refract.ui.document import Document
from refract.ui.views import ResultView

from .support import is_domain_refusal, run, table


def test_saved_results_after_data_edit(tmp_path):
    d = Document.new()
    t = d.add_table(table([1, 2, 3]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("column_stats"), {})
    path = tmp_path / "synthetic.prism"
    d.save(str(path))
    arc = ZipArchive.from_bytes(path.read_bytes())
    bundle.put_json(arc, f"analyses/{a.uid}/results.json", {
        "@class": "AnalysisResults", "content": d.results(a)})
    path.write_bytes(arc.to_bytes())
    d = Document.open(str(path))
    t = d.project.tables[0]
    d.set_cell(t, t.datasets[0], 0, 2, "30")
    d.save()
    d = Document.open(str(path))
    a = d.project.analyses[0]
    view = ResultView(d, a)
    def mean(results):
        return results["samples"]["col0"]["value"]["descriptiveStatistics"]["mean"]
    print(view.info.text(), view.source.currentData())
    assert mean(d.results(a)) == 11
    if d.stored_is_current(a):
        assert mean(a.results["content"]) == 11


def test_all_columns_after_second_save(tmp_path):
    d = Document.new()
    t = d.add_table(table([1, 2, 3], [3, 4, 6]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("column_stats"), {})
    d.save(str(tmp_path / "columns.prism"))
    extra = d.add_dataset(t, title="C")
    d.set_cell(t, extra, 0, 0, "7")
    assert len(d.results(a)["samples"]) == 3
    d.save()
    d = Document.open(d.path)
    assert len(d.project.tables[0].datasets) == 3
    a = d.project.analyses[0]
    assert len(d.results(a)["samples"]) == 3


def test_multiple_paired_no_false_discoveries():
    t = DataTable("Pairs", "grouped", "y_replicates", [
        DataSet("A", [["1", "1"], ["1", "2"], ["1", "3"]]),
        DataSet("B", [["1", "100"], ["1", "101"], ["1", "104"]])], 2, replicates=3)
    out = run(t, "multiple_t", design="MULTIPLE_PAIRED_TWO_SAMPLE_TESTS")
    print(out["summary"], out["rows"]["row0"]["value"])
    assert out["summary"]["discoveryCount"] == 1


def test_repeated_factor_matches_label():
    # Across a row, the same subject is measured in every column.
    t = DataTable("Matched", "grouped", "y_replicates", [
        DataSet("A", [["1", "30"], ["10", "15"], ["25", "3"]]),
        DataSet("B", [["3", "31"], ["11", "17"], ["28", "5"]])], 2, replicates=3)
    key = next(k for k, label in catalog.TWO_WAY_DESIGNS if "across a row" in label)
    out = run(t, "two_way", design=key, compare="NO_TESTS")
    p = out["repeatedMeasuresGlmAnovaModel"]["anovaTable"]["colFactor"]["fTest"]["pValue"]["value"]
    # Two rows (between-subject groups) with three paired differences each.
    # F = grand mean difference squared * N / within-group MS of differences.
    diffs = [[2, 1, 3], [1, 2, 2]]
    sse = sum(sum((v - sum(g) / 3) ** 2 for v in g) for g in diffs)
    expected = stats.f.sf((11 / 6) ** 2 * 6 / (sse / 4), 1, 4)
    assert p == pytest.approx(expected)


def test_exclusion_in_multivariable_analysis():
    t = table([1, 2, 3, 999], [2, 3, 4, 5], kind="multivariable")
    d = Document.new()
    d.add_table(t, with_graph=False)
    a = d.add_analysis(t, catalog.by_key("pca"), {})
    d.set_excluded(t, [(t.datasets[0], 0, 3)], True)
    print(inputs.gather(a.analysis_class, t).columns, d.results(a).get("dataSummary"))
    assert inputs.gather(a.analysis_class, t).columns[0] == [1, 2, 3, None]


def test_selected_variables_only():
    t = table([1, 2, 3], [2, 3, 4], kind="multivariable")
    assert list(run(t, "mv_desc", sets=[1])["samples"]) == ["col1"]


def test_xy_one_tail():
    x, y = list(range(1, 7)), [1, 2, 3, 6, 5, 4]
    v = run(table(y, x=x), "correlation", one_tailed=True)["pearsonTestModel"]["x"]["value"]["col0"]["value"]
    assert v["pValue"]["value"] == pytest.approx(stats.pearsonr(x, y, alternative="greater").pvalue)


def test_xy_complete_cases_prism_each_y():
    t = table([1, 2, 3, 6, 5, 4], [None, 4, 5, 2, 1, 3], x=range(1, 7))
    v = run(t, "correlation", complete=True)["pearsonTestModel"]["x"]["value"]
    assert [c["value"]["n"] for c in v.values()] == [6, 5]  # Prism 11.1, e/corr_xy_complete


@pytest.mark.parametrize("key,opts", [
    ("correlation", {"design": "NONPARAMETRIC", "one_tailed": True}),
    ("nonlinear", {"equation": "line", "level": 99.0}),
    ("one_way", {"compare": "SELECTED_VS_SELECTED", "pairs": [[1, 2]], "test": "HOLM_SIDAK"}),
    ("p_values", {"method": "BENJAMINI_HOCHBERG", "q": 5}),
    ("mv_t", {"y": 2, "factor": 1}),
    ("transform", {"y": "Y*K", "k": 3.0}),
])
def test_accepting_unchanged_dialog(key, opts):
    t = table([1, 2, 3], [2, 3, 4], [4, 5, 6], x=range(3) if key in ("correlation", "nonlinear") else None,
              kind="multivariable" if key == "mv_t" else "column")
    d = Document.new()
    d.add_table(t, with_graph=False)
    a = d.add_analysis(t, catalog.by_key(key), opts)
    before = a.parameters["content"]
    choice = catalog.for_class(a.analysis_class)
    dialog = ParametersDialog(choice, t, [0, 1, 2], catalog.options_of(choice, before))
    print(key, opts, "=>", choice.key, dialog.values())
    d.set_parameters(a, choice, dialog.values())
    assert a.parameters["content"] == before


def test_zero_expected_positive_observed():
    out = run(table([1, 99]), "observed_expected", expected="0,100")
    assert out["status"]["error"] == "INVALID_PARAMETER_EXPECTED_ZERO"
    assert "chiSquareTest" not in out


def test_constant_column_in_one_sample():
    out = run(table([1, 1, 1], [1, 2, 3]), "one_sample")
    assert out["samples"]["col1"]["value"]["tTestModel"]["status"] == "VALID"


def test_logistic_event_coding_is_invariant_to_row_order():
    y = [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]
    def slope(order):
        t = table([y[i] for i in order], list(order), kind="multivariable")
        result = run(t, "mv_logistic", y=0)
        print(result["dataSummary"])
        return result["models"]["Model 1"]["model"]["parameters"]["β1"]["estimate"]
    assert slope(range(12)) == pytest.approx(slope([1, 0, *range(2, 12)]))


@pytest.mark.parametrize("key", ["mv_logistic", "logistic"])
def test_binary_outcomes(key):
    y = [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2]
    t = table(y, range(12), kind="multivariable") if key == "mv_logistic" else table(y, x=range(12))
    try:
        out = run(t, key)
    except ValueError as exc:
        assert is_domain_refusal(exc), exc
        return
    print(out.get("dataSummary", out.get("models", {}).get("col0", {}).get("value", {}).get("dataSummary")))
    assert out["status"]["error"] != "VALID" or out["status"]["warning"]


def test_regression_with_time_offset():
    x = list(range(10))
    y = [1, 4, 4, 9, 9, 11, 14, 13, 17, 20]
    t = table([v + 10**9 for v in x], y, kind="multivariable")
    result = run(t, "mv_linear", y=1)["models"]["Model 1"]
    print(result["goodnessOfFit"], result["model"]["isFitStable"])
    assert result["model"]["parameters"]["β1"]["estimate"] == pytest.approx(stats.linregress(x, y).slope)


def test_uncensored_median():
    t = table([1] * 24, x=range(1, 25))
    t.kind = "survival"
    assert run(t, "survival")["dataSummary"]["col0"]["value"]["medianSurvival"] == 12.5


@pytest.mark.parametrize("style", ["grp_bars", "grp_box"])
def test_stars_follow_original_row(style):
    from refract.render import native

    d = Document.new()
    t = d.add_table(DataTable("Groups", "grouped", "y_replicates", [
        DataSet(name, [[str(s), "", str(20 * i + s), str(s+2)] for s in range(3)])
        for i, name in enumerate(["A", "B"])], 4, 3,
        row_titles=DataSet("Rows", [["before", "", "effect", "after"]], role="RT")), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("two_way"), {
        "compare": "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SINGLE_FAMILY"})
    print(native.comparisons(d.results(a)))
    g = native.graph(d.project, d.add_native_graph(t, style=style), d.results, d.source_of)
    b, = g.significance
    assert g.categories[round((b["x1"] + b["x2"]) / 2)] == "effect"


def test_multirow_summary_not_silently_truncated():
    from refract.model.templates import make
    t = make("grouped", "Summary", data_format="y_sd_n", sample=True)
    try:
        before = run(t, "t_test")
        t.datasets[0].subcolumns[0][1:] = ["1000", "2000"]
        after = run(t, "t_test")
    except (ValueError, NotImplementedError) as exc:
        assert is_domain_refusal(exc), exc
        return
    print(before["unpairedTTestModel"]["unpairedTTest"], after["unpairedTTestModel"]["unpairedTTest"])
    assert before["status"]["warning"] or before != after


def test_bad_p_values():
    out = run(table([-0.1, 0.6, 1.1]), "p_values", method="BENJAMINI_HOCHBERG", q=5)
    assert out["status"]["error"] == "INVALID_DATA_NOT_P_VALUES"
    assert "summary" not in out and "rows" not in out


def test_appended_csv_observation(tmp_path, capsys):
    import csv
    from pathlib import Path

    from refract import export_scripts, reproduce
    from refract.cli import run_script

    d = Document.new()
    t = d.add_table(table([1, 2, 3]), with_graph=False)
    d.add_analysis(t, catalog.by_key("column_stats"), {})
    folder = Path(export_scripts.export_document_table(d, t, str(tmp_path)).folder)
    path = next(folder.glob("*.csv"))
    with path.open("a", encoding=reproduce.ENCODING, newline="") as f:
        csv.writer(f).writerow(["100"])
    code = run_script(str(folder / "analyses.py"))
    message = capsys.readouterr().out
    print(message)
    assert code != 0 and "identical" not in message


@pytest.mark.parametrize("n", [2000, 3000])
def test_extreme_anderson_darling(n):
    t = table([0, 1] * (n // 2))
    out = run(t, "normality", dAgostinoPearson=False, shaproWilks=False, kolmogorovSmirnov=False)
    m = out["samples"]["col0"]["value"]["normalityModel"]
    print(m)
    assert m["andersonDarlingTest"]["pValue"]["isSignificant"] or m["status"] != "VALID"


def test_summary_with_missing_sd():
    t = DataTable("Summary", "column", "y_sd_n", [
        DataSet("A", [["10"], [""], ["10"]]), DataSet("B", [["11"], ["1"], ["10"]])], 1)
    try:
        out = run(t, "t_test")
    except ValueError as exc:
        assert is_domain_refusal(exc), exc
        return
    print(out["unpairedTTestModel"]["unpairedTTest"])
    assert out["unpairedTTestModel"]["unpairedTTest"]["status"] != "VALID" or out["status"]["warning"]


def test_no_replication_post_tests_use_fitted_model():
    t = table([1, 2, 3, 4], [3, 4, 6, 5], kind="grouped")
    def analysis(interaction):
        return run(t, "two_way", interaction=interaction, compare="COMPARE_CELLS",
                   test="HOLM_SIDAK")["ordinaryAnovaModel"]
    auto, explicit = analysis(True), analysis(False)
    assert auto["anovaTable"] == explicit["anovaTable"]
    def difference(m):
        return m["multipleComparisons"]["tests"]["item0"]["value"]["item1"]["value"]["meansDifferenceSE"]
    assert difference(auto) == pytest.approx(difference(explicit))
