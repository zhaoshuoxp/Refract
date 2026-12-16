"""Earlier external checks: third-round synthetic counterexamples (38 cases), with the four
documented Prism expectations (G21 test_bad_summary, G25 test_x50_disconnected_profile, G26
test_nonfinite_mle) as revised from saved Prism outputs.

Ported from the audit-4 bundle (test_third.py); node ids are mapped in tests/audit/MANIFEST.csv.
A test that ends early on a ValueError now requires a domain refusal (support.is_domain_refusal):
a LinAlgError or an arithmetic message such as "math domain error" fails."""

import math

import pytest
from scipy import stats

from refract import export_scripts, reproduce
from refract.model.document import DataSet, DataTable
from refract.render import native
from refract.stats import catalog
from refract.ui.analyze import ParametersDialog, parameters_dialog
from refract.ui.document import Document

from . import support
from .support import is_domain_refusal, run, table


def identical_rm(method):
    d = Document.new()
    t = d.add_table(table([1, 2, 3, 4], [1, 2, 3, 4], [3, 6, 5, 1]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("one_way"), {"design": "REPEATED_MEASURES_ANOVA", "test": method})
    return d, t, a


@pytest.mark.parametrize("method", ["HOLM_SIDAK", "FDR", "TUKEY", "FISHER_LSD"])
def test_identical_pairs(method):
    d, _, a = identical_rm(method)
    result = d.results(a)
    model = next(v for k, v in result.items() if k.endswith("Model"))
    mc = model["multipleComparisons"]
    ab = mc["tests"]["col0"]["value"]["col1"]["value"]
    assert not any(p.get("isSignificant") or p.get("isDiscovery") for p in ab.values() if isinstance(p, dict)), ab


def test_identical_graph():
    d, t, _ = identical_rm("HOLM_SIDAK")
    graph = native.graph(d.project, d.add_native_graph(t, style="bars"), d.results, d.source_of)
    assert not any(b["x1"] == 0 and b["x2"] == 1 and "*" in b["label"] for b in graph.significance)


def test_shifted_t():
    a, b = [-5, 0, 5], [4, 10, 16]
    t = table(*[[10**13 + v for v in col] for col in (a, b)])
    test = run(t, "t_test")["unpairedTTestModel"]["unpairedTTest"]
    assert test["pValue"]["value"] == pytest.approx(stats.ttest_ind(a, b).pvalue)


def test_spearman_rank_direction():
    x, y = [10**13 + i for i in range(20)], list(reversed(range(20)))
    v = run(table(y, x=x), "correlation", design="NONPARAMETRIC")
    pair = v["spearmanTestModel"]["x"]["value"]["col0"]["value"]
    assert pair["r"] == pytest.approx(-1), pair


def test_linear_shift():
    y = [0, 1, 2, 0, 1, 2]
    v = run(table([10**13 + val for val in y], x=range(6)), "linear")
    fit = v["models"]["col0"]["value"]["model"]
    assert fit["goodnessOfFit"]["r2"] == pytest.approx(stats.linregress(range(6), y).rvalue**2)


def test_grouped_summary_matrix():
    t = DataTable("T", "grouped", "y_sd_n", [
        DataSet("A", [["1", "2", "3", "4"], ["1"] * 4, ["100", "5", "5", "5"]]),
        DataSet("B", [["1", "2", "3", "4"], ["1"] * 4, ["5", "5", "5", "100"]])], 4)
    out = run(t, "corr_matrix")
    assert out["pearsonTestModel"]["col0"]["value"]["col1"]["value"]["r"] == pytest.approx(1)


def test_auc_descending():
    def compute(x):
        t = DataTable("T", "xy", "y_sd_n", [DataSet("A", [["1", "3", "1"], ["1"] * 3, ["10"] * 3])],
                      3, x=DataSet("X", [list(x)], role="X"))
        return run(t, "auc")["samples"]["col0"]["value"]["summary"]
    reference = compute("012")
    try:
        result = compute("210")
    except ValueError as exc:
        assert is_domain_refusal(exc), exc
        return
    assert result["totalAreaStdError"] == pytest.approx(reference["totalAreaStdError"]), result


def test_auc_blank_companion():
    t = table([1, 3, 1], [None] * 3, x=range(3))
    assert run(t, "auc")["samples"]["col0"]["value"]["summary"]["totalArea"] == pytest.approx(4)


def four_columns():
    d = Document.new()
    t = d.add_table(table([1, 2, 3], [101, 102, 103], [3, 4, 5], [4, 5, 6]), with_graph=False)
    return d, t


def test_removed_before_first_save(tmp_path):
    d, t = four_columns()
    a = d.add_analysis(t, catalog.by_key("t_test"), {}, [1, 3])
    d.delete_datasets(t, [t.datasets[1], t.datasets[3]])
    assert "error" in d.results(a)
    path = str(tmp_path / "gone.prism")
    d.save(path)
    d = Document.open(path)
    if d.project.analyses:
        out = d.results(d.project.analyses[0])
        assert out.get("unpairedTTestModel", {}).get("unpairedTTest", {}).get("status") != "VALID", out


@pytest.mark.parametrize("key", ["bland_altman", "roc"])
def test_partial_deletion(key):
    d, t = four_columns()
    a = d.add_analysis(t, catalog.by_key(key), {}, [1, 3])
    d.delete_datasets(t, [t.datasets[1]])
    out = d.results(a)
    assert out.get("status", {}).get("error") != "VALID", out


def test_deleted_posttest():
    d, t = four_columns()
    a = d.add_analysis(t, catalog.by_key("one_way"),
                       {"compare": "SELECTED_VS_SELECTED", "pairs": [[1, 3]], "test": "HOLM_SIDAK"})
    d.delete_datasets(t, [t.datasets[1]])
    assert not native.comparisons(d.results(a))


def test_mv_t_response():
    t = table([10, 12, 13, 14, 15, 16], [0] * 3 + [1] * 3, [1, 2, 3, 20, 23, 25], kind="multivariable")
    dialog = ParametersDialog(catalog.by_key("mv_t"), t, [0, 1])
    assert dialog.values()["y"] in [0, 1]


def test_pca_after_label():
    d = Document.new()
    t = d.add_table(table([2, 5, 1, 4, 2, 1], [4, 5, 6, 2, 1, 2], kind="multivariable"), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("pca"), {})
    z = d.add_dataset(t, title="Label")
    for i, value in enumerate("ABCDEF"):
        d.set_cell(t, z, 0, i, value)
    assert d.results(a).get("dataSummary") == run(t, "pca")["dataSummary"], d.results(a)


def test_undo_preserves_stored_results(tmp_path):
    path = tmp_path / "original.prism"
    support.stored_file(path, Document)
    d = Document.open(str(path))
    t = d.project.tables[0]
    d.set_cell(t, t.datasets[0], 0, 2, "30")
    d.undo.undo()
    assert d.undo.isClean() and t.values(0) == [1, 2, 3]
    copy = str(tmp_path / "copy.prism")
    d.save(copy)
    assert "content" in Document.open(copy).project.analyses[0].results


def test_csv_ambiguous_duplicate(tmp_path):
    t = table([1, 999, 3])
    t.datasets[0].cell_attributes[(0, 1)] = {"EXCLUDED"}
    spec, titles, _ = export_scripts.table_spec(t)
    p = str(tmp_path / "duplicate.csv")
    export_scripts.write_csv(p, titles, [["1", "999", "999", "3"]])
    with pytest.raises(ValueError):
        reproduce.load_table(spec, p)


def test_update_expected_after_row_change():
    d = Document.new()
    t = d.add_table(table([10, 90]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("observed_expected"), {"expected": "10,90"})
    d.set_cell(t, t.datasets[0], 0, 2, "10")
    p = parameters_dialog(d, a)
    d.set_parameters(a, p.choice, {**p.values(), "expected": "10,80,10"}, p.shown)
    assert d.results(a)["status"]["error"] == "VALID"


def test_single_category():
    result = run(table([100]), "observed_expected", expected="100")
    if result["status"]["error"] == "VALID":
        test = result["chiSquareTest"]
        assert test["status"] != "VALID" or math.isfinite(test["pValueTwoTailed"]["value"]), test


@pytest.mark.parametrize("err,n", [("-1", "10"), ("1", "2.5")])
def test_bad_summary(err, n):
    t = DataTable("T", "column", "y_sd_n", [DataSet("A", [["1"], [err], [n]]),
                                          DataSet("B", [["4"], ["1"], ["10"]])], 1)
    model = run(t, "t_test")["unpairedTTestModel"]["unpairedTTest"]
    count = 10 if n == "10" else 3
    assert model["status"] == "VALID" and model["df"] == count + 8
    expect = stats.ttest_ind_from_stats(1, abs(float(err)), count, 4, 1, 10)
    assert model["pValue"]["value"] == pytest.approx(expect.pvalue, rel=1e-10)


def test_invalid_q():
    t = table([0.4, 0.8])
    p = ParametersDialog(catalog.by_key("p_values"), t, [0], {"method": "BENJAMINI_HOCHBERG", "q": 150})
    if p.values()["q"] > 100:
        try:
            out = run(t, "p_values", **p.values())
        except ValueError as exc:
            assert is_domain_refusal(exc), exc
            return
        assert out["status"]["error"] != "VALID", out["summary"]


def test_holm_sidak_tiny():
    out = run(table([1e-20, 0.5]), "p_values", method="HOLM_SIDAK")
    adjusted = out["rows"]["row0"]["value"]["pValueAdjusted"]["value"]
    assert adjusted == pytest.approx(-math.expm1(2 * math.log1p(-1e-20)), abs=1e-32)


@pytest.mark.parametrize("a", [1, 0.1])
def test_zero_residual_anova(a):
    try:
        result = run(table([a] * 3, [2 * a] * 3, [3 * a] * 3), "one_way")
    except ValueError as exc:
        assert is_domain_refusal(exc), exc
        return
    m = result.get("ordinaryAnovaModel", {})
    f = m.get("anovaTable", {}).get("colFactor", {}).get("fTest", {})
    assert f.get("status") != "VALID" or not math.isfinite(f.get("f", math.nan)), f


def test_zero_slope():
    y = [1, 2, 3, 2, 1]
    fit = run(table(y, x=range(5)), "linear")["models"]["col0"]["value"]["model"]
    assert fit["parameters"]["Slope"]["significanceTest"]["pValue"]["value"] == pytest.approx(1)


def test_duplicate_predictor_titles():
    t = table([1, 2, 3, 4, 5, 6], [3, 4, 5, 1, 2, 3], [2, 5, 1, 6, 3, 1], kind="multivariable")
    original = run(t, "mv_linear", y=0)["models"]["Model 1"]
    t.datasets[1].title = t.datasets[2].title = "Sample"
    try:
        result = run(t, "mv_linear", y=0)["models"]["Model 1"]
    except ValueError as exc:
        assert is_domain_refusal(exc), exc
        return
    assert len(result["anovaTable"]["componentList"]) == 2
    assert original["goodnessOfFit"]["r2"] == pytest.approx(result["goodnessOfFit"]["r2"])


def test_x50_disconnected_profile():
    x = list(range(10))
    y = [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    result = run(table(y, x=x), "logistic")["models"]["col0"]["value"]["model"]
    # This feasible point has p=0.5 at X=1000. The optimum can only improve its deviance.
    v = 1000
    eta = [(xi - v) * math.log(4) / v for xi in x]
    dev = 2 * sum(math.log1p(math.exp(e)) - yi * e for yi, e in zip(y, eta, strict=True))
    assert dev - result["goodnessOfFit"]["deviance"] < stats.chi2.ppf(.95, 1)
    ci = result["parameters"]["X when Y=50%"]["ci"]
    assert ci["upper"] == pytest.approx(3.815437261002466)
    assert ci["lower"] == "undefined"
    assert "disconnected" in str(run(table(y, x=x), "logistic")["_notes"])


@pytest.mark.parametrize("key,x", [("logistic", [0, 1, 2, 2, 3, 4]), ("mv_logistic", list(range(6)))])
def test_nonfinite_mle(key, x):
    y = [0, 0, 0, 1, 1, 1]
    t = table(y, x=x) if key == "logistic" else table(y, x, kind="multivariable")
    try:
        out = run(t, key)
    except ValueError as exc:
        assert "singular matrix" not in str(exc).lower()
        return
    if key == "mv_logistic":
        model = out["models"]["Model 1"]["model"]
        assert model["status"] == model["fitStatus"] == "INTERRUPTED"
    else:
        assert out["status"]["warning"] or out["status"]["error"] != "VALID"


def multivar():
    return support.multivar()


def test_extract_subset():
    out = run(multivar(), "extract", [1, 2, 3], fmt="COLUMN", y=1, rows=2)
    assert out["_tables"]["Result"]["rows"] == [[5, 7], [8, 6]], out


def test_select_subset():
    out = run(multivar(), "select", [1, 2, 3], defs="B")
    result = out["_tables"]["Result"]
    assert result["columns"] == ["B"]
    assert result["rows"] == [[5], [8], [7], [6]]


def test_auc_data_set_name():
    t = table([1, 3, 1], [2, 3, 4], [4, 6, 9], x=[0, 1, 2])
    t.datasets[2].title = "Dose"
    out = run(t, "auc", [2])
    assert out["samples"]["col0"]["id"]["col"]["title"] == "Dose"


def test_no_complete_rows():
    t = table([None, 2, 3, 4], [1, None, None, None])
    v = run(t, "corr_matrix", complete=True)
    diag = v.get("pearsonTestModel", {}).get("col0", {}).get("value", {}).get("col0", {}).get("value", {})
    assert not diag.get("pValue", {}).get("isSignificant"), diag


@pytest.mark.parametrize("equation", ["line", "log_4p"])
def test_nonlinear_blank_companion(equation):
    y = [1, 1.3, 2, 3, 5, 6, 6.5, 7]
    original = run(table(y, x=range(8)), "nonlinear", equation=equation)
    assert original["models"]["col0"]["value"]["status"] == "COMPLETED"
    extended = run(table(y, [None] * 8, x=range(8)), "nonlinear", equation=equation)
    assert extended["models"]["col0"]["value"]["status"] == "COMPLETED"
