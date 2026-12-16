"""The 49 audit-4 reproductions (H01-H31): desired behaviour, one test per original case.

Each node id keeps the original name (tests/audit/cases.csv maps the finding ids). They fail until
the fixes land; they are never skipped or marked xfail. Compared with the bundle:

* ``except ValueError: return`` is gone. A run must end in a handled outcome
  (support.assert_handled): a result whose VALID parts hold no NaN/inf and no P outside [0, 1]
  and which is not empty, or a domain refusal - never a LinAlgError, a ZeroDivisionError or a
  generic arithmetic message such as "math domain error".
* H01/H02 also undo and redo the structural edit; H04 requires the shifted interval to keep the
  estimate; H05 checks the transformed intercept; H24 checks the displayed table as well; H26
  checks the unavailable A-B comparison and the A-C/B-C contrasts against an independent log-rank
  (group sizes 4, 6 and 10, every assignment of the event group, shuffled rows) and the graph's
  star source; H29 checks the unaffected contrast against an independent paired t test.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy import stats
from statsmodels.duration.survfunc import survdiff

from refract.model.document import DataSet, DataTable
from refract.render import native
from refract.stats import catalog, one_way, two_sample, xy_basic
from refract.ui.document import Document

from .support import (
    assert_handled,
    case,
    configured,
    evaluate,
    holm_sidak,
    level,
    logrank_two,
    multivar,
    rem,
    rm_by_columns_simple_effects,
    run,
    table,
    top_status,
)


def example(key):
    return case(key)


# ----------------------------------------------------------------- H01, H02
@pytest.mark.parametrize("key", ["select", "extract"])
@pytest.mark.parametrize("step", ["delete_first", "delete_used", "insert", "reopen"])
def test_h01_h02_column_identity(key, step, tmp_path):
    d = Document.new()
    t = d.add_table(multivar(), with_graph=False)
    opts = {"fmt": "COLUMN", "y": 1, "rows": 2} if key == "extract" else {"defs": "B"}
    a = d.add_analysis(t, catalog.by_key(key), opts, [1, 2, 3])
    result = d.results(a)["_tables"]["Result"]
    baseline = result["rows"]
    assert baseline == ([[5, 7], [8, 6]] if key == "extract" else [[5], [8], [7], [6]])
    if key == "select":
        assert result["columns"] == ["B"]
    if step == "insert":
        d.add_dataset(t, 0, "New")
    else:
        d.delete_datasets(t, [t.datasets[int(step == "delete_used")]])
    if step == "reopen":
        path = str(tmp_path / "modified.prism")
        d.save(path)
        d = Document.open(path)
        a = d.project.analyses[0]
    current = d.results(a)
    if step == "delete_used":
        # the referenced variable is gone: an explicit error, never a neighbour's values
        assert current.get("error") or current["status"]["error"] != "VALID", current
    else:
        assert current["_tables"]["Result"]["rows"] == baseline
        if key == "select":
            assert current["_tables"]["Result"]["columns"] == ["B"]
    if step != "reopen":
        d.undo.undo()
        assert d.results(a)["_tables"]["Result"]["rows"] == baseline
        d.undo.redo()
        again = d.results(a)
        if step == "delete_used":
            assert again.get("error") or again["status"]["error"] != "VALID", again
        else:
            assert again["_tables"]["Result"]["rows"] == baseline


# ----------------------------------------------------------------- H03
def test_h03_duplicate_suffix():
    t = table(*np.random.default_rng(333).normal(size=(4, 25)), kind="multivariable")
    for d, name in zip(t.datasets, ["y", "X", "X", "X (2)"], strict=True):
        d.title = name
    model = run(t, "mv_linear", y=0)["models"]["Model 1"]
    assert len(model["anovaTable"]["componentList"]) == 3
    assert len(model["model"]["parameters"]) == 4
    assert len({v["variableName"] for v in model["model"]["parameters"].values()}) == 4


# ----------------------------------------------------------------- H04
@pytest.mark.parametrize("base", [10**8, 10**9])
def test_h04_inverse_ci(base):
    def fit(s):
        return run(table([1, 2, 4, 4, 6, 7, 9, 9], x=np.arange(8) + s), "linear")["models"]["col0"]["value"][
            "model"
        ]["parameters"]["X-intercept"]

    ref, shifted = fit(0), fit(base)
    lo, hi = ref["ci"], shifted["ci"]
    assert lo["lower"] == pytest.approx(-1.73249, abs=1e-5) and lo["upper"] == pytest.approx(-0.13921, abs=1e-5)
    for k in ("lower", "upper"):
        assert isinstance(hi[k], (int, float)) and math.isfinite(hi[k]), hi
        assert hi[k] - base == pytest.approx(lo[k], abs=1e-6), hi
    assert hi["lower"] <= shifted["estimate"] <= hi["upper"], (shifted["estimate"], hi)


# ----------------------------------------------------------------- H05-H08
def test_h05_logistic_origin():
    def params(shift):
        t = table([0, 1, 0, 0, 1, 1], x=np.arange(6) + shift)
        return run(t, "logistic")["models"]["col0"]["value"]["model"]["parameters"]

    ref = params(0)
    out = params(2000)
    b1 = out["β1"]["estimate"]
    assert b1 == pytest.approx(ref["β1"]["estimate"])
    # the intercept transforms with the origin: b0(shift) = b0 - shift * b1
    assert out["β0"]["estimate"] == pytest.approx(ref["β0"]["estimate"] - 2000 * ref["β1"]["estimate"], rel=1e-6)


@pytest.mark.parametrize("key", ["mv_logistic", "cox"])
def test_h06_h07_predictor_origin(key):
    _, t, ss, o = example(key)

    def beta():
        return run(t, key, ss, **o)["models"]["Model 1"]["model"]["parameters"]["β1"]["estimate"]

    ref = beta()
    t.datasets[2].subcolumns[0] = [str(int(x) + 2000) for x in t.datasets[2].subcolumns[0]]
    assert beta() == pytest.approx(ref)


def test_h08_no_intercept():
    t = table([0, 0, 0, 1, 1, 1], [1, 2, 3, 4, 5, 6], kind="multivariable")

    def remove(p):
        m = p["model"]
        m["modelDef"] = [r for r in m["modelDef"] if r["componentType"] != "INTERCEPT"]

    m = configured(t, "mv_logistic", remove)["models"]["Model 1"]["model"]
    assert m["parameters"]["β1"]["estimate"] == pytest.approx(0.21636908, abs=1e-7)


# ----------------------------------------------------------------- H09-H11
def test_h09_summary_precision():
    t = DataTable(
        "T",
        "column",
        "y_sd_n",
        [DataSet(k, [[str(1e14 + i)], ["0.001"], ["10"]]) for i, k in enumerate("AB")],
        1,
    )
    m = run(t, "t_test")["unpairedTTestModel"]["unpairedTTest"]
    assert m["status"] == "VALID" and m["t"] == pytest.approx(math.sqrt(5) * 1000), m


def test_h10_paired_small_spread():
    a = np.arange(8) / 64 + 10**14
    delta = np.array([1, 2, 3, 2, 4, 1, 2, 3]) / 64
    b = a + delta
    np.testing.assert_array_equal(b - a, delta)
    m = two_sample.paired_t(a, b)["pairedTTestModel"]["pairedTTest"]
    expected = stats.ttest_1samp(delta, 0).pvalue
    assert expected == pytest.approx(0.00046838, rel=1e-4)
    assert m["status"] == "VALID" and m["pValue"]["value"] == pytest.approx(expected), m


def test_h11_spearman():
    a = 10**14 + np.arange(8) / 64
    assert len(set(a)) == 8
    assert xy_basic.spearman(a, np.arange(8))["r"] == pytest.approx(1.0)


# ----------------------------------------------------------------- H12-H14
@pytest.mark.parametrize(
    "name,i",
    [
        ("one_sample", 40),
        ("multiple_t", 2),
        ("pearson", 13),
        ("bf", 12),
        ("welch", 6),
        ("two_way", 22),
        ("ad", 6),
        ("ks", 6),
    ],
)
def test_h12_shift(name, i):
    y = np.random.default_rng(20261215).integers(-6, 7, (i + 1, 3, 10))[-1]
    y[0] += 2
    v = y / 64
    shift = 10**14
    np.testing.assert_array_equal(v + shift - shift, v)
    a = dict(evaluate(v, 0))[name]
    b = dict(evaluate(v + shift, shift))[name]
    assert math.isfinite(a) and b == pytest.approx(a, abs=1e-7), (name, a, b)


def test_h13_mixed():
    y = np.array([[7, 5, 6, 2, 4, 6], [6, 3, 2, -1, 0, -5], [4, 5, 1, -4, -2, 3]])
    a, b = rem(y, 0), rem(y, 10**14)
    assert a == pytest.approx(0.052004, abs=1e-6)
    assert a == pytest.approx(b, abs=1e-6), (a, b)


def test_h14_subject_baseline():
    y = np.array([[1, 2, 3, 4, 5, 6], [4, 4, 6, 6, 9, 8], [8, 6, 6, 7, 8, 10]])

    def f(y):
        return one_way.repeated_measures(y)["repeatedMeasuresGlmAnovaModel"]["anovaTable"]["colFactor"]["fTest"]["f"]

    a = f(y)
    assert a == pytest.approx(24.3478, rel=1e-5)
    assert f(y + np.arange(6) * 10**8) == pytest.approx(a)


# ----------------------------------------------------------------- H15-H17
def test_h15_brown_welch_decimal():
    v = assert_handled(run, table([0.1] * 3, [0.2] * 3, [0.4] * 3), "one_way", design="BROWN_FORSYTHE_ANOVA")
    if v is None:
        return
    m = v.get("brownForsytheAnovaModel", {})
    for name in ["anovaBrownForsytheTest", "anovaWelchTest"]:
        assert m.get(name, {}).get("status") != "VALID", m


def test_h15_welch_one_constant():
    v = assert_handled(run, table([1] * 4, [2, 6, 7, 8], [3, 5, 6, 8]), "one_way", design="BROWN_FORSYTHE_ANOVA")
    if v is None:
        return
    w = v.get("brownForsytheAnovaModel", {}).get("anovaWelchTest", {})
    assert w.get("status") != "VALID" or math.isfinite(w["pValue"]["value"]), w


def test_h16_levene():
    v = assert_handled(run, table(*([[0, 1] * 3] * 3)), "one_way")
    b = v.get("ordinaryAnovaModel", {}).get("brownForsytheTest", {})
    assert b.get("status") != "VALID" or math.isfinite(b["pValue"]["value"]), b


@pytest.mark.parametrize("design", ["BROWN_FORSYTHE_ANOVA", "REPEATED_MEASURES_ANOVA", "two_way", "nested_t"])
def test_h17_zero_residual(design):
    if design in ("two_way", "nested_t"):
        _, t, ss, o = example(design)
        for d in t.datasets:
            for col in d.subcolumns:
                col[:] = ["0"] * len(col)
        assert_handled(run, t, design, ss, **o)
    else:
        g = [[1] * 4, [2] * 4, [3] * 4] if design.startswith("BROWN") else [[1, 2, 3], [2, 3, 4], [3, 4, 5]]
        assert_handled(run, table(*g), "one_way", design=design)


# ----------------------------------------------------------------- H18-H23
def test_h18_cox_empty():
    _, t, ss, o = example("cox")
    t.datasets[0].subcolumns[0] = [""] * t.n_rows
    out = assert_handled(run, t, "cox", ss, **o)
    # no usable row: Prism's INVALID_DATA for the whole analysis (probe set j, E-audit6), not a VALID model
    assert out is not None and top_status(out) == "INVALID_DATA", out


def test_h19_linear_constant_decimal():
    v = assert_handled(run, table([2, 3, 5], x=[0.1] * 3), "linear")
    if v is None:
        return
    assert v.get("models", {}).get("col0", {}).get("value", {}).get("model", {}).get("status") != "COMPLETED"


def test_h20_compare_perfect_lines():
    v = assert_handled(
        configured,
        table([1, 2, 3], [2, 4, 6], x=[1, 2, 3]),
        "linear",
        lambda p: p["calc"].update(modelComparisonTest=True),
    )
    if v is None:
        return
    for col, slope in (("col0", 1.0), ("col1", 2.0)):  # each valid fit is kept
        model = v["models"][col]["value"]["model"]
        assert model["parameters"]["Slope"]["estimate"] == pytest.approx(slope), model


def test_h21_bland_altman():
    v = assert_handled(run, table([1, None, 2, None], [None, 1, None, 2]), "bland_altman")
    # no complete pair: an explicit insufficient-data status, no bias, SD or limits (Prism stores VALID
    # with an SD of -1, a sentinel; KNOWN_FIELDS ("j", "ba_none"))
    assert v is not None and v["status"]["error"] == "NOT_ENOUGH_DATA", v
    assert not any(k in v for k in ("bias", "sd", "ci")), v
    # the valid neighbour: two complete pairs still give a bias and limits
    ok = run(table([1, 3, 2, None], [2, 5, None, 2]), "bland_altman")
    assert ok["status"]["error"] == "VALID" and ok["bias"] == pytest.approx(-1.5), ok


def test_h22_logistic_flat():
    v = run(table([0, 1, 1, 0], x=range(4)), "logistic")
    p = v["models"]["col0"]["value"]["model"]["parameters"]["X when Y=50%"]
    assert p["estimate"] in (None, "undefined") and p["se"] in (None, "undefined"), p


def test_h23_auc_single():
    out = assert_handled(run, table([3], x=[1]), "auc")
    if out is None:
        return
    m = out["samples"]["col0"]["value"]
    assert (
        m["status"] != "VALID" or not m.get("peaks") or m["peaks"]["Peak 1"]["areaPercentage"] in (None, "undefined")
    ), m


# ----------------------------------------------------------------- H24, H25
def test_h24_threshold():
    v = run(table([0.025, 0.4]), "p_values", method="BONFERRONI_DUNN")
    r = v["rows"]["row0"]["value"]
    flag = r["pValueAdjusted"]["isSignificant"]
    assert r["pValue"]["isSignificant"] == flag == bool(v["summary"]["significantCount"]), r
    shown = v["_tables"]["Adjusted P values"]["rows"][0][0]
    assert shown == ("Yes" if flag else "No"), v["_tables"]


def test_h25_contingency_fractional():
    def configure(p):
        p["calc"].update(
            method="CHI_SQUARE_TEST",
            relativeRisk={"calculate": True, "ciMethod": "CI_RELATIVE_RISK_METHOD_KATZ_LOG"},
        )

    v = assert_handled(configured, table([1.9, 2], [10, 10], kind="contingency"), "contingency", configure)
    if v is None:
        return
    if "relativeRiskModel" in v:
        assert v["relativeRiskModel"]["relativeRisk"]["value"] == pytest.approx((1.9 / 11.9) / (2 / 12))


# ----------------------------------------------------------------- H26, H27
def test_h26_two_censored_curves():
    """A and B censored at n+1..2n (no events), C with events at 1..n: A-B has no events, so it is
    unavailable (no P, not significant, not counted, no star); A-C and B-C keep their log-rank P,
    Holm-Sidak corrected over the estimable pairs. Group sizes 4, 6 and 10, each assignment of the
    event group to A, B or C, rows shuffled."""
    rng = np.random.default_rng(26)
    for n, event_group in itertools.product((4, 6, 10), "ABC"):
        censored = [g for g in "ABC" if g != event_group]
        rows = []
        for g in "ABC":
            for i in range(n):
                rows.append((i + 1, 1, g) if g == event_group else (n + i + 1, 0, g))
        rows = [rows[i] for i in rng.permutation(len(rows))]
        t = table(*map(list, zip(*rows, strict=True)), kind="multivariable")
        out = run(t, "mv_survival", x=0, y=1, factor=2, post="ALL_VS_ALL")
        m = out["multipleComparisons"]
        pairs = {}
        for e in m["tests"].values():
            for f in e["value"].values():
                pairs[frozenset((level(e["id"]), level(f["id"])))] = f["value"]
        # independent reference: the two estimable contrasts, each censored group vs the event group
        tc, ec = np.arange(1, n + 1), np.ones(n, int)
        ta, ea = np.arange(n + 1, 2 * n + 1), np.zeros(n, int)
        chi = logrank_two(ta, ea, tc, ec)
        sm_chi, _ = survdiff(np.r_[ta, tc], np.r_[ea, ec], np.r_[np.zeros(n), np.ones(n)])
        assert chi == pytest.approx(sm_chi, rel=1e-12)  # the hand log-rank agrees with statsmodels
        raw = stats.chi2.sf(chi, 1)
        adj = holm_sidak([raw, raw])
        alpha = 0.05
        # the comparison without events: unavailable - no P, not significant, not counted
        ab = pairs.get(frozenset(censored), {})
        p_ab = (ab.get("pValueAdjusted") or {}).get("value")
        assert not (isinstance(p_ab, (int, float)) and math.isfinite(p_ab)), (n, event_group, ab)
        assert not (ab.get("pValueAdjusted") or {}).get("isSignificant"), (n, event_group, ab)
        assert ab.get("status", "unavailable") != "VALID", (n, event_group, ab)
        for g in censored:
            v = pairs[frozenset((g, event_group))]
            assert v.get("status") == "VALID", (n, event_group, v)
            assert v["statistic"] == pytest.approx(chi, rel=1e-9), (n, event_group, v)
            assert v["pValueAdjusted"]["value"] == pytest.approx(adj[0], rel=1e-9), (n, event_group, v)
            assert v["pValueAdjusted"]["isSignificant"] == (adj[0] < alpha)
        assert m["significantCount"] == sum(a < alpha for a in adj), (n, event_group, m["significantCount"])
        stars = [(level(a), level(b)) for a, b, p in native.comparisons(out) if math.isfinite(p)]
        assert frozenset(censored) not in {frozenset(s) for s in stars}, (n, event_group, stars)


def test_h27_singular_logrank():
    t = table(
        [0, None, None, None, None],
        [None, 1, None, 1, None],
        [None, None, 1, None, 0],
        x=[1, 2, 3, 4, 5],
    )
    t.kind = "survival"
    assert_handled(run, t, "survival")


def test_h28_friedman_ties():
    out = assert_handled(run, table(*([list(range(12))] * 3)), "one_way", design="FRIEDMAN_TEST")
    if out is None:
        return
    m = out.get("friedmanTestModel", {}).get("friedmanTest", {})
    assert m.get("status") != "VALID" or math.isfinite(m["pValue"]["value"]), m


# ----------------------------------------------------------------- H29
def test_h29_two_way_identical_row():
    """Row 0 made identical across the paired columns (zero differences): the within-row family
    must still be computed; the unaffected row 2 keeps its paired t test."""
    _, t, _, _ = example("two_way")
    for a, b in zip(t.datasets[0].subcolumns, t.datasets[1].subcolumns, strict=True):
        b[0] = a[0]
    opts = {"design": "REPEATED_MEASURES_BY_COLS", "test": "HOLM_SIDAK"}
    assert run(t, "two_way", compare="NO_TESTS", **opts)["status"]["error"] == "VALID"
    out = assert_handled(
        run, t, "two_way", compare="COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SINGLE_FAMILY", **opts
    )
    assert out is not None and out["status"]["error"] == "VALID", out
    model = next(v for k, v in out.items() if k.endswith("Model"))
    tests = model["multipleComparisons"]["tests"]
    found = {f["id"]["row"]["idx"]: f["value"] for e in tests.values() for f in e["value"].values()}
    assert sorted(found) == list(range(t.n_rows)), found
    # independent reference: the pooled residual MS of the within-subject stratum, Prism's rule for two
    # repeated levels (verified in Prism 11.1 with and without the identical row, E-audit6)
    ref = rm_by_columns_simple_effects(t)
    for row, (diff, se, df, p) in enumerate(ref):
        got = found[row]
        assert got["status"] == "VALID", got
        assert abs(got["meansDifference"]) == pytest.approx(abs(diff), abs=1e-9)
        assert got["meansDifferenceSE"] == pytest.approx(se, rel=1e-9) and got["df"] == df
        assert got["pValueIndividual"]["value"] == pytest.approx(p, rel=1e-9), got
    adj = holm_sidak([r[3] for r in ref])
    for row in range(t.n_rows):
        assert found[row]["pValueAdjusted"]["value"] == pytest.approx(adj[row], rel=1e-9)
        assert found[row]["pValueAdjusted"]["isSignificant"] == (adj[row] < 0.05)


# ----------------------------------------------------------------- H30, H31
def test_h30_lilliefors_limit():
    from statsmodels.stats.diagnostic import lilliefors

    y = np.arange(12)
    d, p = lilliefors(y)
    assert p > 0.2
    v = run(table(y), "normality", alpha=0.2, dAgostinoPearson=False, shaproWilks=False, andersonDarling=False)
    m = v["samples"]["col0"]["value"]["normalityModel"]["kolmogorovSmirnovTest"]
    if m["status"] == "VALID":
        assert m["distance"] == pytest.approx(d)
        assert not m["pValue"]["isSignificant"], m


def test_h31_derivative_repeated_x():
    t = table([1, 2, 40, 5], x=[1, 2, 2, 3])
    out = assert_handled(run, t, "smooth", what="FIRST_DERIVATIVE", smooth=False)
    if out is None:
        return
    rows = out.get("_tables", {}).get("X Y coordinates", {}).get("rows", [])
    assert all(y is None or (isinstance(y, (int, float)) and math.isfinite(y)) for _, y in rows), rows

