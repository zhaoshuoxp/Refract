"""Regression tests for the second external review (F04, F08, F09, F17, F18, F21, the
UNSTABLE_PARAMETERS warning and three report clarifications). Synthetic data only; the
numbers marked "Prism" were read from Prism 11.1 results of the same synthetic tables."""

import copy
import math

import numpy as np
import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, engine, inputs, report
from refract.stats import logistic as LG


def _table(*columns, x=None, kind="column"):
    sets = [DataSet(chr(65 + i), [["" if v is None else str(v) for v in col]]) for i, col in enumerate(columns)]
    return DataTable("T", kind if x is None else "xy", "y_single", sets, len(columns[0]),
                     x=DataSet("X", [[str(v) for v in x]], role="X") if x is not None else None)


def _params(t, key, sets=None, **opts):
    return catalog.build(catalog.by_key(key), opts, t, sets)


def _run(t, key, sets=None, params=None, **opts):
    choice = catalog.by_key(key)
    return inputs.run(choice.analysis_class, params or catalog.build(choice, opts, t, sets), t, sets)


# --- F08: X at 50 % of a logistic fit whose likelihood region is unbounded --------------------------

def test_x50_interval_is_undefined_when_the_region_is_unbounded():
    y = [1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0]
    x = [i // 2 for i in range(12)]
    params = {"options": {"confidenceLevel": 95.0}, "calc": {}}
    model = LG.simple_logistic(params, x, y)["models"]["col0"]["value"]["model"]
    # both coefficients zero is feasible for every X50 and lies inside the 95 % region
    assert 2 * len(y) * math.log(2) - model["goodnessOfFit"]["deviance"] < stats.chi2.ppf(0.95, 1)
    ci = model["parameters"]["X when Y=50%"]["ci"]
    assert (ci["lower"], ci["upper"]) == ("undefined", "undefined")  # Prism: both ends undefined
    assert model["parameters"]["X when Y=50%"]["estimate"] == pytest.approx(2.5)
    # a clear slope keeps a finite interval around the estimate
    rng = np.random.default_rng(11)
    x = np.round(rng.uniform(0, 10, 60), 2)
    y = (rng.random(60) < 1 / (1 + np.exp(-(x - 5) * 1.2))).astype(int)
    model = LG.simple_logistic({"options": {"confidenceLevel": 95.0}}, list(x), list(y))
    m = model["models"]["col0"]["value"]["model"]
    ci = m["parameters"]["X when Y=50%"]["ci"]
    assert isinstance(ci["lower"], float) and isinstance(ci["upper"], float)
    assert ci["lower"] < m["parameters"]["X when Y=50%"]["estimate"] < ci["upper"]


# --- F09: Cox regression with a value outside the two outcome codes ---------------------------------

COX_TIME = list(range(1, 13))
COX_EVENT = [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2]
COX_X = [0, 1] * 6


def test_cox_skips_rows_outside_the_outcome_codes_whatever_the_row_order():
    fits = []
    for order in (range(12), [1, 0, *range(2, 12)]):
        t = _table(*[[c[i] for i in order] for c in (COX_TIME, COX_EVENT, COX_X)], kind="multivariable")
        p = _params(t, "cox")
        assert (p["model"]["outcome0"]["value"], p["model"]["outcome1"]["value"]) == ("0", "1")
        out = _run(t, "cox", params=p)
        s = out["dataSummary"]
        assert (s["rowsSkipped"], s["rowsAnalyzed"], s["eventsCount"], s["censoredCount"]) == (1, 11, 6, 5)
        fits.append(out["models"]["Model 1"]["model"]["parameters"]["β1"]["estimate"])
    assert fits[1] == pytest.approx(0.5253037724866019, rel=1e-6)  # Prism, second row order


def test_cox_keeps_an_explicit_reversed_coding():
    t = _table(COX_TIME, COX_EVENT, COX_X, kind="multivariable")
    p = _params(t, "cox")
    p["model"]["outcome0"], p["model"]["outcome1"] = {"value": "1", "label": "1"}, {"value": "0", "label": "0"}
    out = _run(t, "cox", params=p)
    assert (out["dataSummary"]["eventsCount"], out["dataSummary"]["rowsSkipped"]) == (5, 1)
    assert out["models"]["Model 1"]["model"]["parameters"]["β1"]["estimate"] == pytest.approx(-0.17201473710039744,
                                                                                              rel=1e-6)  # Prism


# --- F17: multivariable paired t test with constant differences -------------------------------------

def test_multivariable_paired_t_with_constant_differences_reports_sd_zero():
    t = _table([1, 2] * 3, [0, 1] * 3, [1, 1, 2, 2, 3, 3], kind="multivariable")
    out = _run(t, "mv_t", y=0, factor=1, subject=2, design="PAIRED_T_TEST")
    model = out["pairedTTestModel"]
    assert model["pairedTTest"]["status"] == "SD_ZERO"
    assert "effectSizes" not in model


# --- F04: duplicate subject x condition records in a paired multivariable design --------------------

def test_duplicate_subject_level_is_refused_not_overwritten():
    t = _table([1, 100, 2, 4, 5, 6, 7, 9, 11], [0, 0, 1, 0, 1, 0, 1, 0, 1], [1, 1, 1, 2, 2, 3, 3, 4, 4],
               kind="multivariable")
    with pytest.raises(ValueError, match="subject 1"):
        _run(t, "mv_t", y=0, factor=1, subject=2, design="PAIRED_T_TEST")
    t = _table([1, 2, 4, 5, 6, 7, 9, 11], [0, 1] * 4, [1, 1, 2, 2, 3, 3, 4, 4], kind="multivariable")
    out = _run(t, "mv_t", y=0, factor=1, subject=2, design="PAIRED_T_TEST")
    d = np.array([2 - 1, 5 - 4, 7 - 6, 11 - 9], float)
    assert out["pairedTTestModel"]["pairedTTest"]["pValue"]["value"] == pytest.approx(stats.ttest_1samp(d, 0).pvalue)


# --- F18: AICc with n = k + 1 ------------------------------------------------------------------------

def test_linear_regression_with_no_room_for_aicc_keeps_the_fit():
    out = _run(_table([2, 5, 1, 2], [0, 1, 2, 3], kind="multivariable"), "mv_linear", y=0)
    gof = out["models"]["Model 1"]["goodnessOfFit"]
    assert gof["aicc"] == "undefined"  # Prism
    assert gof["ss"] == pytest.approx(8.2) and gof["r2"] == pytest.approx(0.08888888888888902)


def test_logistic_regression_with_no_room_for_aicc_keeps_the_fit():
    out = _run(_table([0, 1, 0], [0, 1, 2], kind="multivariable"), "mv_logistic", y=0)
    diag = out["models"]["Model 1"]["modelDiagnostics"]
    assert diag["selectedModel"]["aicc"] == "undefined"  # Prism
    assert diag["nullModel"]["aicc"] == pytest.approx(9.819085009768877)  # Prism


# --- UNSTABLE_PARAMETERS --------------------------------------------------------------------------------

FOUR_PL = {"name": "log(agonist) vs. response -- Variable slope (four parameters)",
           "definition": "Y=Bottom + (Top-Bottom)/(1+10^((LogEC50-X)*HillSlope))\r\n",
           "parameters": ["Bottom", "Top", "LogEC50", "HillSlope"],
           "initialValueRules": {"Bottom": {"value": 1.0, "rule": "*YMIN"}, "Top": {"value": 1.0, "rule": "*YMAX"},
                                 "LogEC50": {"value": 1.0, "rule": "X_AT_YMID"},
                                 "HillSlope": {"value": 1.0, "rule": "SIGN(YatXMax - YatXMin)"}}, "transforms": []}


def _nl(cons):
    return {"data": {"handleReplicatesAs": "INDIVIDUAL",
                     "range": {"minX": {"enabled": False, "value": "undefined"},
                               "maxX": {"enabled": False, "value": "undefined"}}},
            "model": {"equation": copy.deepcopy(FOUR_PL), "constraints": cons, "initialValues": {}},
            "confidence": {"ciMethod": "WALD", "confidenceLevel": 95.0}, "method": {"fittingMethod": "LS"}}


def _has_unstable(o):
    if isinstance(o, dict):
        return o.get("status") == "UNSTABLE" or any(_has_unstable(v) for v in o.values())
    return isinstance(o, list) and any(_has_unstable(v) for v in o)


def test_unstable_parameter_carries_the_warning():
    x = [-9.0, -8.0, -7.0, -6.0, -5.0, -4.0, -3.0]
    sets = [[[0.0, 2.0, 10.0, 50.0, 90.0, 98.0, 100.0]], [[0.0, 0.0, 0.0, 0.0, 100.0, 100.0, 100.0]]]  # B: a step
    out = engine.compute("NONLINEAR_REGRESSION", _nl({"LogEC50": {"type": "SHARE"}}), sets, ["A", "B"], None, x)
    assert _has_unstable(out["models"])
    assert out["status"]["warning"][0] == "UNSTABLE_PARAMETERS"
    smooth = [[[0.0, 2.0, 10.0, 50.0, 90.0, 98.0, 100.0]], [[1.0, 4.0, 15.0, 45.0, 85.0, 97.0, 99.0]]]
    out = engine.compute("NONLINEAR_REGRESSION", _nl({"LogEC50": {"type": "SHARE"}}), smooth, ["A", "B"], None, x)
    assert not _has_unstable(out["models"]) and "UNSTABLE_PARAMETERS" not in out["status"]["warning"]


# --- F21: nested non-valid status in the plain report --------------------------------------------------

def test_report_explains_a_nested_failure():
    out = _run(_table([1, 1, 1], [2, 2, 2]), "t_test")
    assert out["unpairedTTestModel"]["unpairedTTest"]["status"] == "SD_ZERO"
    text = report.text(report.build(out))
    assert "standard deviation is zero" in text


# --- report clarifications --------------------------------------------------------------------------------

def _rows_table(pages, name):
    page = next(p for p in pages if p.name == name)
    return page.tables[0]


def test_report_shows_the_ratio_when_prism_stores_its_log():
    t = DataTable("T", "grouped", "y_replicates",
                  [DataSet(n, [[str(v)] for v in vals]) for n, vals in (("A", [1, 2, 4]), ("B", [2, 4, 8]))], 1, 3)
    out = _run(t, "multiple_t", design="MULTIPLE_RATIO_PAIRED_TWO_SAMPLE_TESTS")
    pairs = out["rows"]["row0"]["value"]["ratioPairedTTestModel"]["ratioOfPairs"]
    assert pairs["geometricMeanOfRatios"] == pytest.approx(math.log10(0.5))  # the stored (Prism) field is unchanged
    tab = _rows_table(report.build(out), "Rows")
    cells = dict(zip(tab.columns, tab.rows[0].cells, strict=True))
    assert cells["Geometric mean of ratios"] == "0.5000"
    assert cells["Mean of log10 ratios"] == "-0.3010"


def test_report_states_the_effective_survival_interval_levels():
    t = _table([1] * 15 + [None] * 15, [None] * 15 + [1] * 15, x=list(range(1, 16)) + list(range(5, 20)))
    t.kind = "survival"
    params = _params(t, "survival")
    params["calc"]["ciLevel"] = 90
    out = inputs.run("SURVIVAL", params, t)
    assert out["ratios"]["ratio"]["value"]["logrankHazardRatioConfidenceInterval"]["level"] == 90  # stored as Prism
    text = report.text(report.build(out, params))
    assert "95% CI of log-rank hazard ratio" in text and "90% CI of log-rank hazard ratio" not in text
    assert "90% CI of median survival" in text and "95% CI of median survival\t" not in text


def test_report_names_the_logistic_event_level():
    y = [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]
    t = _table([["No", "Yes"][v] for v in y], list(range(12)), kind="multivariable")
    out = _run(t, "mv_logistic", y=0)
    summary = report.build(out, {})[0].tables[0]
    rows = {r.label: r.cells[0] for r in summary.rows}
    assert rows["Event (outcome 1, modelled)"] == out["dataSummary"]["outcome1Label"] == "No"
    assert rows["Reference (outcome 0)"] == "Yes"
