"""Analyses of data with gaps, exclusions, few values or none that vary, and the values a text on a graph links to."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from refract.model import templates as T
from refract.model.document import DataSet, DataTable
from refract.render import links, qt
from refract.stats import catalog as C
from refract.stats import inputs
from refract.ui.document import Document


@pytest.fixture(autouse=True)
def app():
    return qt.ensure_app()


def new(kind="column", **k):
    d = Document.new()
    d.new_graph_style = "default"
    t = T.make(kind, "Data", sample=True, **k)
    d.add_table(t)
    return d, t


# ------------------------------------------------------------------ results
def test_expected_values_stay_with_their_rows_when_one_is_excluded():
    d, t = new("parts_of_whole")
    d.set_cells(t, [(t.datasets[0], 0, r, v) for r, v in enumerate(["10", "20", "50", "20"])])
    a = d.add_analysis(t, C.by_key("observed_expected"), {"expected": "10,20,50,20", "as": "COUNTS"}, [0])
    assert d.results(a)["chiSquareTest"]["pValueTwoTailed"]["value"] == pytest.approx(1.0)
    d.set_excluded(t, [(t.datasets[0], 0, 1)], True)
    res = d.results(a)
    assert "error" not in res and res["chiSquareTest"]["pValueTwoTailed"]["value"] == pytest.approx(1.0)


def _ps(j, path=()):
    """Every P value of a result: where, and how much."""
    for k, v in j.items() if isinstance(j, dict) else []:
        if k.startswith("pValue") and isinstance(v, dict) and isinstance(v.get("value"), float):
            yield (*path, k), v["value"]
        else:
            yield from _ps(v, (*path, k))


@pytest.mark.parametrize(("design", "which"), [
    ("UNPAIRED_T_TEST", "unpairedTTest"), ("WELCH_T_TEST", ""), ("PAIRED_T_TEST", "pairedTTest"),
    ("MANN_WHITNEY_TEST", "mannWhitneyTest"), ("WILCOXON_TEST", "")])
def test_one_tailed_p_is_half_the_two_tailed(design, which):
    """As in the Mann-Whitney tests Prism stored in the local corpus."""
    d, t = new("column")
    a = d.add_analysis(t, C.by_key("t_test"), {"design": design}, [0, 1])
    content = json.loads(json.dumps(a.parameters["content"]))
    content["options"]["pValueTailType"] = "P_VALUE_ONE_TAILED"
    one = inputs.run(a.analysis_class, content, t, [0, 1])
    x, y = dict(_ps(d.results(a))), dict(_ps(one))
    halves = [k for k in x if y[k] == pytest.approx(x[k] / 2)]
    assert halves and (not which or any(which in k for k in halves)), (x, y)


def test_means_with_sd_and_n_give_the_anova_of_their_replicates():
    """The table of replicates and the table of their mean, SD and N hold the same information."""
    import statistics

    reps = [[[3.1, 4.0, 4.4], [5.2, 6.1, 5.5]], [[7.0, 7.9, 8.8], [9.1, 8.2, 9.9]]]  # data set, row
    raw = DataTable("R", "grouped", "y_replicates", [
        DataSet(f"S{i}", [[str(row[k]) for row in ds] for k in range(3)]) for i, ds in enumerate(reps)], 2, replicates=3)
    sd = DataTable("M", "grouped", "y_sd_n", [
        DataSet(f"S{i}", [[repr(statistics.mean(r)) for r in ds], [repr(statistics.stdev(r)) for r in ds], ["3", "3"]])
        for i, ds in enumerate(reps)], 2)
    ch = C.by_key("two_way")

    a, b = (dict(_ps(inputs.run(ch.analysis_class, C.build(ch, {"compare": "NO_TESTS"}, t), t))) for t in (raw, sd))
    main = [k for k in a if "anova" in str(k).lower()] or list(a)
    assert len(main) >= 3 and [a[k] for k in main] == pytest.approx([b[k] for k in main], rel=1e-6)


def _binding(x, y):
    t = DataTable("T", "xy", "y_single", [DataSet("A", [[str(v) for v in y]])], len(x))
    t.x = DataSet("X", [[str(v) for v in x]], role="X")
    ch = C.by_key("nonlinear")
    return inputs.run(ch.analysis_class, C.build(ch, {"equation": "binding"}, t), t)


def test_a_binding_curve_with_a_zero_dose_is_fitted():
    import numpy as np

    rng = np.random.default_rng(1)
    x = np.array([0, 1, 2, 5, 10, 20, 50.0])
    for _ in range(12):
        y = (100 * x / (1.5 + x) + rng.normal(0, 12, 7)).round(1)
        assert _binding(list(x), list(y))["models"]["col0"]["value"]["parameters"]


@pytest.mark.parametrize("test", ["BONFERRONI_SIDAK", "HOLM_SIDAK", "FISHER_LSD"])
def test_a_chosen_pair_without_values_is_no_crash(test):
    d, t = new("column")
    d.add_dataset(t)
    d.set_cells(t, [(t.datasets[-1], 0, r, str(r + 3)) for r in range(6)])
    d.set_cells(t, [(t.datasets[0], 0, r, "") for r in range(t.n_rows)])
    a = d.add_analysis(t, C.by_key("one_way"), {"compare": "SELECTED_VS_SELECTED", "pairs": [[0, 1]], "test": test})
    assert "Error" not in str(d.results(a).get("error", ""))


@pytest.mark.parametrize("key", ["cox", "mv_linear", "nway", "pca"])
def test_an_error_names_the_reason_in_words(key):
    d, t = new("multivariable")
    d.set_cell(t, t.datasets[0], 0, 2, "n.d.")
    for c in range(len(t.datasets)):
        d.set_cell(t, t.datasets[c], 0, 2, "n.d.")
    a = d.add_analysis(t, C.by_key(key), {})
    error = d.results(a).get("error")
    assert error is None or not error.startswith(("ValueError", "ZeroDivisionError", "KeyError", "IndexError", "TypeError"))


# ------------------------------------------------------------------ links to a value
def _mean_link(d, a, group):
    for pi, p in enumerate(links.pages(a, d.results)):
        for ti, tb in enumerate(p.tables):
            for ri, r in enumerate(tb.rows):
                if r.label == "Mean":
                    return links.to_cell(d.project, a, d.results, pi, ti, ri, group)
    raise AssertionError("no mean")


def test_a_linked_value_follows_its_data_set():
    d, t = new()
    a = d.add_analysis(t, C.by_key("column_stats"), {})
    link = _mean_link(d, a, 1)
    shown = lambda: links.value(link, d.project, t, d.results)
    before = shown()
    assert before.startswith("Mean: ")
    d.delete_datasets(t, [t.datasets[0]])
    assert shown() == before
    d.undo.undo()
    d.add_dataset(t, 0)
    assert shown() == before
    d.undo.undo()
    d.rename_dataset(t, t.datasets[1], "Other name")
    assert shown() == before


def test_each_row_of_a_result_links_to_itself():
    """Several rows of a page share a label ("P value"): the link means the one that was chosen."""
    for kind, key in (("grouped", "two_way"), ("survival", "survival"), ("multivariable", "mv_linear")):
        d, t = new(kind)
        a = d.add_analysis(t, C.by_key(key), {})
        for pi, p in enumerate(links.pages(a, d.results)):
            for ti, tb in enumerate(p.tables):
                for ri, r in enumerate(tb.rows):
                    for c, x in enumerate(r.cells):
                        if x.strip():
                            link = links.to_cell(d.project, a, d.results, pi, ti, ri, c)
                            assert links.value(link, d.project, t, d.results) == f"{r.label}: {x}", (key, tb.title, ri, c)


# ------------------------------------------------------------------ scripts
def test_exported_scripts_reproduce_weeks_and_frozen_results(tmp_path):
    from refract import export_scripts as ES
    from refract import reproduce as RP

    t = T.make("xy", "Dates", sample=True)
    t.x.format = "date"
    t.x.subcolumns[0] = ["2026-01-01", "2026-01-08", "2026-01-15", "2026-01-29", "2026-02-12", "2026-03-26"]
    t.x.raw = {"dateTimeConversion": {"units": "Weeks", "zeroDate": "2026-01-01 00:00:00"}}
    spec, titles, cells = ES.table_spec(t)
    ES.write_csv(str(tmp_path / "c.csv"), titles, cells)
    assert RP.load_table(spec, str(tmp_path / "c.csv")).x_values() == t.x_values()

    d, t = new()
    a = d.add_analysis(t, C.by_key("one_way"), {})
    d.freeze(a, True)
    d.set_cell(t, t.datasets[0], 0, 0, "9")
    r = ES.export_document_table(d, t, str(tmp_path / "out"))
    root = os.path.dirname(os.path.dirname(os.path.abspath(ES.__file__)))
    run = subprocess.run([sys.executable, "-B", "analyses.py"], check=False, cwd=r.folder, capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": root}, timeout=100)
    assert run.returncode == 0 and "DIFFERENT" not in run.stdout + run.stderr
    assert any("frozen" in s for s in r.skipped)
