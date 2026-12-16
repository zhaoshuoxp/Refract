"""Regression tests for the third external review, model analyses (G03, G10, G17, G24, G25, G26,
G27), with invariance checks: area under the curve against the row order of the complete records,
logistic and multiple regression against the row and predictor order, nonlinear regression against
empty data sets anywhere. Synthetic data only; values marked "Prism" were read from Prism 11.1's
results for the same synthetic tables."""

import math

import numpy as np
import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, inputs, report
from refract.stats import logistic as LG
from refract.stats import multiple_regression as MR


def _table(*columns, x=None, kind="column", fmt="y_single"):
    sets = [DataSet(chr(65 + i), [["" if v is None else str(v) for v in col]]) for i, col in enumerate(columns)]
    return DataTable("T", kind if x is None else "xy", fmt, sets, len(columns[0]),
                     x=DataSet("X", [["" if v is None else str(v) for v in x]], role="X") if x is not None else None)


def _run(t, key, sets=None, **opts):
    choice = catalog.by_key(key)
    return inputs.run(choice.analysis_class, catalog.build(choice, opts, t, sets), t, sets)


def _sd_table(x, means, sds, ns):
    ds = DataSet("A", [[str(v) for v in means], [str(v) for v in sds], [str(v) for v in ns]])
    return DataTable("T", "xy", "y_sd_n", [ds], len(means), x=DataSet("X", [[str(v) for v in x]], role="X"))


# --- G03: area under the curve, row order of the complete records ------------------------------------

def test_auc_area_and_se_do_not_depend_on_the_row_order():
    def summary(x, means):
        return _run(_sd_table(x, means, [1] * len(x), [10] * len(x)), "auc")["samples"]["col0"]["value"]["summary"]

    up, down = summary([0, 1, 2], [1, 3, 1]), summary([2, 1, 0], [1, 3, 1])
    assert up["totalArea"] == down["totalArea"] == pytest.approx(4)
    # each trapezoid adds (width / 2)^2 (SD_a^2 + SD_b^2): 2 * 0.25 * 2 = 1
    # Prism, both orders: SE 1, 95 % interval 2.04003601545995 to 5.95996398454005
    for s in (up, down):
        assert s["totalAreaStdError"] == pytest.approx(1)
        ci = s["totalAreaConfidenceInterval"]
        assert (ci["lower"], ci["upper"]) == pytest.approx((2.04003601545995, 5.95996398454005))

    rng = np.random.default_rng(3)
    x = np.round(np.sort(rng.uniform(0, 20, 9)), 3)
    means = np.round(rng.normal(2, 3, 9), 3)
    sds = np.round(rng.uniform(0.2, 2, 9), 3)
    ns = rng.integers(3, 12, 9)

    def full(order):
        return _run(_sd_table(x[order], means[order], sds[order], ns[order]), "auc")["samples"]["col0"]["value"]

    ref = full(np.arange(9))
    for seed in range(4):
        got = full(np.random.default_rng(seed).permutation(9))
        for k in ("totalArea", "totalAreaStdError", "totalPeakArea", "peakCount"):
            assert got["summary"][k] == pytest.approx(ref["summary"][k]), k
        assert got["peaks"].keys() == ref["peaks"].keys()
        for name, p in ref["peaks"].items():
            for k in ("firstX", "lastX", "peakX", "area", "areaStdError"):
                assert got["peaks"][name][k] == pytest.approx(p[k]), (name, k)


# --- G17: empty additional data sets and data set names -----------------------------------------------

def test_auc_skips_an_empty_data_set_and_keeps_the_names():
    out = _run(_table([1, 3, 1], [None] * 3, x=[0, 1, 2]), "auc")
    assert out["status"] == {"error": "VALID", "warning": []}
    assert out["samples"]["col0"]["value"]["summary"]["totalArea"] == pytest.approx(4)
    assert out["samples"]["col1"] == {"id": {"col": {"title": "B", "idx": 1}},
                                      "value": {"status": "TOO_FEW_POINTS"}}  # Prism
    # an empty first data set: the valid one keeps its own index and title
    out = _run(_table([None] * 3, [1, 3, 1], x=[0, 1, 2]), "auc")
    assert out["samples"]["col0"]["value"] == {"status": "TOO_FEW_POINTS"}
    assert out["samples"]["col1"]["id"]["col"] == {"title": "B", "idx": 1}
    assert out["samples"]["col1"]["value"]["summary"]["totalArea"] == pytest.approx(4)
    t = _table([1, 3, 1], [2, 3, 4], [4, 6, 9], x=[0, 1, 2])
    t.datasets[2].title = "Dose"
    out = _run(t, "auc", [2])
    assert out["samples"]["col0"]["id"]["col"]["title"] == "Dose"
    assert out["samples"]["col0"]["value"]["summary"]["totalArea"] == pytest.approx(12.5)


# --- G27: nonlinear regression with empty data sets anywhere ------------------------------------------

Y_CURVE = [1, 1.3, 2, 3, 5, 6, 6.5, 7]


@pytest.mark.parametrize("equation", ["line", "log_4p"])
def test_nonlinear_fits_ignore_empty_data_sets_anywhere(equation):
    blank = [None] * 8
    alone = _run(_table(Y_CURVE, x=range(8)), "nonlinear", equation=equation)["models"]["col0"]["value"]
    assert alone["status"] == "COMPLETED"
    for cols, pos in (((Y_CURVE, blank), 0), ((blank, Y_CURVE), 1), ((blank, Y_CURVE, blank), 1),
                      ((Y_CURVE, blank, Y_CURVE), 0)):
        out = _run(_table(*cols, x=range(8)), "nonlinear", equation=equation)
        models = out["models"]
        assert all(m["id"]["col"]["idx"] != i for i, c in enumerate(cols) if c is blank for m in models.values())
        m = models[f"col{pos}"]
        assert m["id"]["col"] == {"title": chr(65 + pos), "idx": pos}
        assert m["value"]["status"] == "COMPLETED"
        for name, par in alone["parameters"].items():
            assert m["value"]["parameters"][name]["estimate"] == pytest.approx(par["estimate"], rel=1e-6)
            assert m["value"]["parameters"][name]["dsList"] == [pos]  # Prism: the data set's own index
        # Prism's form: each data set's counts beside the models, keyed like them, ids kept
        assert set(out["dataSummary"]) == set(models) and "dataSummary" not in m["value"]
        assert out["dataSummary"][f"col{pos}"] == {"id": {"col": {"title": chr(65 + pos), "idx": pos}},
                                                   "value": {"xValuesAnalyzed": 8.0, "yValuesAnalyzed": 8.0,
                                                             "yValuesSkipped": 0.0}}
        curve = out["_tables"]["Curve"]
        assert curve["columns"][1:] == [m["id"]["col"]["title"] for m in models.values()]
    # no data set with a point: Prism's INVALID_DATA (its own results for such tables); an empty data
    # set beside a valid one is left out of the models (Prism)
    out = _run(_table(blank, blank, x=range(8)), "nonlinear", equation=equation)
    assert out == {"status": {"error": "INVALID_DATA", "warning": []}}


# --- G24: two predictors with the same title -----------------------------------------------------------

MV_Y = [1.2, 2.3, 2.9, 4.1, 5.2, 5.8, 7.4, 8.1]
MV_B = [3, 4, 5, 1, 2, 3, 6, 2]
MV_C = [2, 5, 1, 6, 3, 1, 4, 4]


def test_multiple_regression_tracks_predictors_by_column():
    t = _table(MV_Y, MV_B, MV_C, kind="multivariable")
    ref = _run(t, "mv_linear", y=0)["models"]["Model 1"]
    t.datasets[1].title = t.datasets[2].title = "Sample"
    got = _run(t, "mv_linear", y=0)["models"]["Model 1"]
    comps = got["anovaTable"]["componentList"]
    assert len(comps) == 2
    assert got["goodnessOfFit"]["r2"] == pytest.approx(ref["goodnessOfFit"]["r2"])
    # each component tests its own predictor: the same F as with distinct titles
    assert sorted(c["fStatistic"]["f"] for c in comps.values()) == \
        pytest.approx(sorted(c["fStatistic"]["f"] for c in ref["anovaTable"]["componentList"].values()))
    names = [p["variableName"] for p in got["model"]["parameters"].values()]
    assert len(set(names)) == len(names) and names[1] == "Sample"


def test_multiple_regression_does_not_depend_on_row_or_predictor_order():
    ref = _run(_table(MV_Y, MV_B, MV_C, kind="multivariable"), "mv_linear", y=0)["models"]["Model 1"]
    coef = sorted(p["estimate"] for p in ref["model"]["parameters"].values())
    order = np.random.default_rng(5).permutation(8)
    variants = [_table(MV_Y, MV_C, MV_B, kind="multivariable"),
                _table(*[[c[i] for i in order] for c in (MV_Y, MV_B, MV_C)], kind="multivariable")]
    for t in variants:
        t.datasets[1].title = t.datasets[2].title = "Sample"  # the titles cannot tell the predictors apart
        got = _run(t, "mv_linear", y=0)["models"]["Model 1"]
        assert got["goodnessOfFit"]["r2"] == pytest.approx(ref["goodnessOfFit"]["r2"])
        assert sorted(p["estimate"] for p in got["model"]["parameters"].values()) == pytest.approx(coef)


# --- G25: X at 50 % with a disconnected likelihood region ----------------------------------------------

def test_x50_disconnected_region_keeps_prisms_limit_and_says_so():
    x, y = list(range(10)), [0, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    out = LG.simple_logistic({"options": {"confidenceLevel": 95.0}}, x, y)
    model = out["models"]["col0"]["value"]["model"]
    # X50 = 1000 (slope log 4 / 1000, intercept -log 4) lies inside the 95 % region
    eta = [(xi - 1000) * math.log(4) / 1000 for xi in x]
    dev = 2 * sum(math.log1p(math.exp(e)) - yi * e for yi, e in zip(y, eta, strict=True))
    assert dev - model["goodnessOfFit"]["deviance"] < stats.chi2.ppf(0.95, 1)
    ci = model["parameters"]["X when Y=50%"]["ci"]
    # Prism: lower undefined, upper 3.815437261002466 (the first crossing from the estimate)
    assert ci["lower"] == "undefined"
    assert ci["upper"] == pytest.approx(3.815437261002466, rel=1e-8)
    assert len(out["_notes"]) == 1 and "disconnected" in out["_notes"][0] and "upper" in out["_notes"][0]
    rows = [r for page in report.build(out) for t in page.tables for r in t.rows if r.label == "Note"]
    assert rows and "disconnected" in rows[0].cells[0]
    # a significant slope: no note
    rng = np.random.default_rng(11)
    xs = np.round(rng.uniform(0, 10, 60), 2)
    ys = (rng.random(60) < 1 / (1 + np.exp(-(xs - 5) * 1.2))).astype(int)
    assert "_notes" not in LG.simple_logistic({"options": {"confidenceLevel": 95.0}}, list(xs), list(ys))
    # with a significant slope the interval bounds the whole region:
    rng = np.random.default_rng(8)
    x = np.round(rng.uniform(0, 10, 50), 2)
    y = (rng.random(50) < 1 / (1 + np.exp(-(x - 4) * 0.9))).astype(int)
    m = LG.simple_logistic({"options": {"confidenceLevel": 95.0}}, list(x), list(y))["models"]["col0"]["value"]
    ci = m["model"]["parameters"]["X when Y=50%"]["ci"]
    b0, b1 = m["model"]["parameters"]["β0"]["estimate"], m["model"]["parameters"]["β1"]["estimate"]
    ll = LG._loglik(np.array([b0, b1]), x, y)
    cut = ll - stats.chi2.ppf(0.95, 1) / 2
    # outside the interval, every X50 on a wide grid has a profile below the cut
    for v in np.concatenate([np.linspace(ci["upper"] + 1e-6, 1e4, 200), np.linspace(-1e4, ci["lower"] - 1e-6, 200)]):
        best = max(LG._loglik(np.array([-v * s, s]), x, y) for s in np.linspace(-5, 5, 401))
        assert best < cut + 1e-9, v


# --- G26: separation ------------------------------------------------------------------------------------

def test_quasi_complete_separation_is_reported_as_not_converged():
    out = LG.simple_logistic({"options": {"confidenceLevel": 95.0}}, [0, 1, 2, 2, 3, 4], [0, 0, 0, 1, 1, 1])
    assert out["status"]["warning"] == ["NOT_CONVERGED"]  # Prism
    value = out["models"]["col0"]["value"]
    assert value["model"]["status"] == "INTERRUPTED"
    assert value["hypothesisTests"]["likelihoodRatioTest"] == {"status": "INVALID"}
    # the same rows in another order: still separated, and an ordinary fit is unchanged by the row order
    out = LG.simple_logistic({"options": {"confidenceLevel": 95.0}}, [3, 2, 0, 4, 2, 1], [1, 0, 0, 1, 1, 0])
    assert out["status"]["warning"] == ["NOT_CONVERGED"]
    rng = np.random.default_rng(2)
    x = np.round(rng.uniform(0, 10, 30), 2)
    y = (rng.random(30) < 1 / (1 + np.exp(-(x - 5) * 0.8))).astype(int)
    params = {"options": {"confidenceLevel": 95.0}}
    ref = LG.simple_logistic(params, list(x), list(y))["models"]["col0"]["value"]["model"]["parameters"]
    order = rng.permutation(30)
    got = LG.simple_logistic(params, list(x[order]), list(y[order]))["models"]["col0"]["value"]["model"]["parameters"]
    for k, p in ref.items():
        assert got[k]["estimate"] == pytest.approx(p["estimate"], rel=1e-9)
        for e in ("lower", "upper"):
            assert got[k]["ci"][e] == pytest.approx(p["ci"][e], rel=1e-7)


@pytest.mark.parametrize("x", [list(range(6)), [0, 1, 2, 2, 3, 4]])
def test_multiple_logistic_separation_is_reported_as_interrupted(x):
    out = _run(_table([0, 0, 0, 1, 1, 1], x, kind="multivariable"), "mv_logistic")
    m = out["models"]["Model 1"]
    # Prism (complete separation): the fit INTERRUPTED, every estimate undefined, no classification table
    assert out["status"] == {"error": "VALID", "warning": []}
    assert m["model"]["status"] == m["model"]["fitStatus"] == "INTERRUPTED"
    assert m["model"]["isFitStable"] is False
    assert {p["estimate"] for p in m["model"]["parameters"].values()} == {"undefined"}
    assert m["modelDiagnostics"]["selectedModel"]["df"] == 4.0 and m["rocAnalysis"] == {"status": "INVALID"}
    assert "classificationTable" not in m
    assert out["dataSummary"]["rowsAnalyzed"] == 6 and out["dataSummary"]["outcome1Count"] == 3
    # a category holding one outcome only (quasi-complete separation by a dummy variable)
    xx = np.array([[1, 0, 0.3], [1, 0, 1.2], [1, 1, 0.7], [1, 1, 2.0], [1, 0, 1.5], [1, 1, 0.1]])
    assert MR.separation(xx, np.array([0, 1, 0, 0, 1, 0]))


MVL_Y = [0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0]
MVL_B = [1.0, 2.5, 1.7, 3.1, 0.6, 2.2, 2.9, 1.1, 1.9, 3.3, 2.4, 0.8]
MVL_C = [4, 3, 5, 1, 2, 6, 2, 4, 3, 5, 1, 2]


def test_multiple_logistic_does_not_depend_on_row_or_predictor_order():
    assert not MR.separation(np.column_stack([np.ones(12), MVL_B, MVL_C]), np.array(MVL_Y, float))
    ref = _run(_table(MVL_Y, MVL_B, MVL_C, kind="multivariable"), "mv_logistic")["models"]["Model 1"]
    coef = {p["variableName"]: p["estimate"] for p in ref["model"]["parameters"].values()}
    swapped = _table(MVL_Y, MVL_C, MVL_B, kind="multivariable")
    swapped.datasets[1].title, swapped.datasets[2].title = "C", "B"
    order = np.random.default_rng(9).permutation(12)
    shuffled = _table(*[[c[i] for i in order] for c in (MVL_Y, MVL_B, MVL_C)], kind="multivariable")
    for t in (swapped, shuffled):
        got = _run(t, "mv_logistic")["models"]["Model 1"]
        for p in got["model"]["parameters"].values():
            assert p["estimate"] == pytest.approx(coef[p["variableName"]], rel=1e-7)


# --- G10: Select and Transform / Extract and Rearrange on a subset of the variables ----------------------

def _mv4():
    return _table([0, 0, 0, 0], [5, 8, 7, 6], [1, 1, 2, 2], [100, 200, 300, 400], kind="multivariable")


def test_select_transform_on_a_subset_reads_the_named_variable():
    result = _run(_mv4(), "select", [1, 2, 3], defs="B,D")["_tables"]["Result"]
    assert result["columns"] == ["B", "D"]
    assert result["rows"] == [[5, 100], [8, 200], [7, 300], [6, 400]]


def test_extract_rearrange_on_a_subset_reads_the_named_variables():
    out = _run(_mv4(), "extract", [1, 2, 3], fmt="COLUMN", y=1, rows=2)
    assert out["_tables"]["Result"]["rows"] == [[5, 7], [8, 6]]
    assert out == _run(_mv4(), "extract", None, fmt="COLUMN", y=1, rows=2)
