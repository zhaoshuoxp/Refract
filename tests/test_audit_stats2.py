"""Regression tests for the second statistics audit (nonlinear and global fits, multifactor and
three-way ANOVA, survival, Cox, clustering, PCA and the inputs that used to crash them). Every
input is built here; the reference values come from scipy or from an independent computation."""

import copy
import math
import warnings

import numpy as np
import pytest
from scipy import optimize, stats
from scipy.cluster import hierarchy as H
from scipy.spatial.distance import pdist

from refract.stats import engine, nway
from refract.stats.three_way import three_way

HYPERBOLA = {"name": "One site binding (hyperbola)", "definition": "Y=Bmax*X/(Kd+X)\r\n", "parameters": ["Bmax", "Kd"],
             "initialValueRules": {"Bmax": {"value": 1.0, "rule": "*YMAX"}, "Kd": {"value": 1.0, "rule": "X_AT_YMID"}},
             "transforms": []}
DECAY = {"name": "One phase decay", "definition": "Y=(Y0 - Plateau)*exp(-K*X) + Plateau\r\n",
         "parameters": ["Y0", "Plateau", "K"],
         "initialValueRules": {"K": {"value": 1.0, "rule": "/X_AT_YMID"}, "Plateau": {"value": 1.0, "rule": "*YMIN"},
                               "Y0": {"value": 1.0, "rule": "*YMAX"}}, "transforms": []}


def _nl_params(eq, cons=None, ci="WALD", **extra):
    p = {"data": {"handleReplicatesAs": "INDIVIDUAL",
                  "range": {"minX": {"enabled": False, "value": "undefined"}, "maxX": {"enabled": False, "value": "undefined"}}},
         "model": {"equation": copy.deepcopy(eq), "constraints": cons or {}, "initialValues": {}},
         "confidence": {"ciMethod": ci, "confidenceLevel": 95.0}, "method": {"fittingMethod": "LS"}}
    p.update(extra)
    return p


def _hyperbola(x, bmax, kd):
    return bmax * x / (kd + x)


def test_nonlinear_se_does_not_depend_on_the_units_of_x():
    """X in mol/L puts Kd near 1e-8 next to Bmax near 100: the SEs used to collapse to ~0."""
    rng = np.random.default_rng(3)
    x_nm = np.array([1, 3, 10, 30, 100, 300, 1000.0])
    y = _hyperbola(x_nm, 100, 50) + rng.normal(size=len(x_nm)) * 3
    out = {}
    for unit in (1.0, 1e-9):
        v = engine.compute("NONLINEAR_REGRESSION", _nl_params(HYPERBOLA), [[list(map(float, y))]], ["A"], None,
                           list(map(float, x_nm * unit)))["models"]["col0"]["value"]["parameters"]
        out[unit] = (v["Bmax"]["se"], v["Kd"]["se"])
    _popt, pcov = optimize.curve_fit(_hyperbola, x_nm, y, p0=[100, 50])
    ref = np.sqrt(np.diag(pcov))
    assert out[1.0][0] == pytest.approx(ref[0], rel=1e-5)
    assert out[1e-9][0] == pytest.approx(ref[0], rel=1e-5)
    assert out[1e-9][1] == pytest.approx(ref[1] * 1e-9, rel=1e-5)


def _two_decays(rng, n=8):
    x = np.linspace(0, 10, n)
    sets = [[list((90 * np.exp(-k * x) + 10 + rng.normal(size=n) * 2).astype(float))] for k in (0.4, 0.6)]
    return list(map(float, x)), sets


def test_global_fit_honours_the_x_range():
    rng = np.random.default_rng(5)
    x, sets = _two_decays(rng, 13)
    shared = {"K": {"type": "SHARE"}}
    p = _nl_params(DECAY, shared)
    p["data"]["range"] = {"minX": {"enabled": True, "value": 2.0}, "maxX": {"enabled": True, "value": 8.0}}
    ranged = engine.compute("NONLINEAR_REGRESSION", p, sets, ["A", "B"], None, x)
    keep = [i for i, v in enumerate(x) if 2.0 <= v <= 8.0]
    cut = engine.compute("NONLINEAR_REGRESSION", _nl_params(DECAY, shared),
                         [[[s[0][i] for i in keep]] for s in sets], ["A", "B"], None, [x[i] for i in keep])

    def k_df(o):
        m = next(iter(o["models"].values()))["value"]
        return m["parameters"]["K"]["shared"]["estimate"], m["goodnessOfFit"]["df"]

    assert k_df(ranged)[1] == k_df(cut)[1] == len(keep) * 2 - 5
    assert k_df(ranged)[0] == pytest.approx(k_df(cut)[0], rel=1e-9)


def test_global_fit_can_be_robust():
    rng = np.random.default_rng(6)
    x, sets = _two_decays(rng)
    p = _nl_params(DECAY, {"K": {"type": "SHARE"}})
    clean = engine.compute("NONLINEAR_REGRESSION", p, sets, ["A", "B"], None, x)
    sets[0][0][3] += 500.0  # one wild point
    p["method"] = {"fittingMethod": "ROBUST"}
    robust = engine.compute("NONLINEAR_REGRESSION", p, sets, ["A", "B"], None, x)

    def shared(r):
        return next(iter(r["models"].values()))["value"]["parameters"]["K"]["shared"]["estimate"]

    assert shared(robust) == pytest.approx(shared(clean), rel=0.1)


def test_model_comparison_of_exact_fits_explains_itself():
    x = [0.0, 1.0, 2.0, 3.0]
    sets = [[[1.0, 3.0, 5.0, 7.0]], [[2.0, 4.0, 6.0, 8.0]]]
    line = {"name": "Straight line", "definition": "Y= YIntercept + Slope*X\r\n", "parameters": ["YIntercept", "Slope"],
            "initialValueRules": {"Slope": {"value": 1.0, "rule": "(YMAX-YMIN)/(XMAX-XMIN)"},
                                  "YIntercept": {"value": 1.0, "rule": "VALUE"}}, "transforms": []}
    p = _nl_params(line, modelComparison={"type": "SHARED_PARAMETERS", "method": "STAT_TEST", "alpha": 0.05,
                                          "options": {"sharedParameters": ["Slope"]},
                                          "modelToCompare": {"constraints": {"Slope": {"type": "SHARE"}}}})
    with pytest.raises(ValueError, match="exactly"):
        engine.compute("NONLINEAR_REGRESSION", p, sets, ["A", "B"], None, x)


def _nway_params(nf, terms, control=None):
    p = {"model": {"response": {"variable": {"id": {"col": {"idx": 0}}}},
                   "predictor": {"variables": [{"id": {"col": {"idx": 1 + j}}, "effectType": "FIXED"} for j in range(nf)],
                                 "definition": [[{"varIdx": j} for j in t] for t in terms]}},
         "postTests": {"type": "NO_TESTS"}}
    if control:
        p["postTests"] = {"type": "PAIRWISE_TESTS", "pairwiseTests": {"design": "CONTROL_VS_ALL", "ctrlVsAll": {
            "controlID": {"var": {"factorList": [{"var": {"idx": 1}, "value": control}]}},
            "multipleComparisons": {"type": "STATISTICAL", "statistical": {"test": "DUNNET",
                                                                           "options": {"significanceLevel": 0.05}}}}}}
    return p


def test_multifactor_dunnett_with_groups_of_unequal_size():
    rng = np.random.default_rng(14)
    groups = [rng.normal(size=n) + 0.8 * i for i, n in enumerate((3, 12, 5, 20))]
    y = [float(v) for g in groups for v in g]
    f = [f"g{i}" for i, g in enumerate(groups) for _ in g]
    out = engine.compute("MULTI_FACTOR_ANOVA", _nway_params(1, [[], [0]], "g0"), [y, f], ["y", "F"])
    ours = [t["value"]["pValueAdjusted"]["value"] for t in out["multipleComparisons"]["tests"].values()]
    ref = stats.dunnett(*groups[1:], control=groups[0], random_state=1).pvalue
    assert ours == pytest.approx(list(ref), abs=5e-4)


def test_multifactor_interaction_df_with_an_empty_cell():
    rng = np.random.default_rng(3)
    a, b, y = [], [], []
    for i in range(3):
        for j in range(3):
            if (i, j) == (1, 1):
                continue
            for _ in range(3):
                a.append(f"a{i}")
                b.append(f"b{j}")
                y.append(float(rng.normal() + i + 2 * j))
    out = engine.compute("MULTI_FACTOR_ANOVA", _nway_params(2, nway.full_factorial(2)), [y, a, b], ["y", "A", "B"])
    inter = out["ordinaryModel"]["anovaTable"]["fixedEffects"][-1]
    # reference: the cell-means model (8 cells) against the additive model
    yv, ai, bi = np.array(y), np.array([int(s[1]) for s in a]), np.array([int(s[1]) for s in b])
    cells = sorted(set(zip(ai, bi, strict=True)))
    xc = np.column_stack([((ai == p) & (bi == q)).astype(float) for p, q in cells])
    xa = np.column_stack([np.ones(len(yv)), ai == 1, ai == 2, bi == 1, bi == 2]).astype(float)

    def sse(x):
        r = yv - x @ np.linalg.lstsq(x, yv, rcond=None)[0]
        return float(r @ r)

    dfi, dfe = len(cells) - 5, len(yv) - len(cells)
    f = (sse(xa) - sse(xc)) / dfi / (sse(xc) / dfe)
    assert inter["df"] == dfi == 3
    assert inter["fTest"]["f"] == pytest.approx(f, rel=1e-9)


@pytest.mark.parametrize("ys, factors, match", [
    ([1.0] * 8, [list("aabbaabb"), list("xxxxyyyy")], "does not vary"),
    ([1.0, 2.0, 3.0, 4.0], [list("abcd"), list("wxyz")], "residual"),
    ([1.0, 2.0, 3.0, 4.0], [list("aaaa"), list("xyxy")], "only one level"),
])
def test_multifactor_inputs_that_cannot_be_analysed(ys, factors, match):
    with pytest.raises(ValueError, match=match):
        nway.multifactor(ys, factors, ["A", "B"], [[], [0], [1]])


def _three_way_columns(seed=1):
    rng = np.random.default_rng(seed)
    return [[[float(rng.normal() + r + j) for r in range(3)] for _ in range(2)] for j in range(4)]


def test_three_way_with_an_empty_cell_reports_prisms_status_not_p_1():
    c = _three_way_columns()
    c[3][0][1] = c[3][1][1] = None
    assert three_way({}, c, list("ABCD"))["status"]["error"] == "INVALID_DATA_MISSING_TREATMENT_COMBINATION"


def test_three_way_blank_replicate_column_is_still_one_value_per_cell():
    c = _three_way_columns()
    for ds in c:
        ds[1] = [None] * 3
    assert three_way({}, c, list("ABCD"))["status"]["error"] == "INVALID_DATA_TABLE_FORMAT_NO_REPLICATES"


def test_survival_ignores_an_empty_data_set():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 2.5, 3.5, 6.0, 7.0, 8.0]
    a = [1, 1, 0, 1, 1, None, None, None, None, None]
    b = [None, None, None, None, None, 1, 1, 0, 1, 1]
    empty = [None] * 10
    two = engine.compute("SURVIVAL", {}, [a, b], ["a", "b"], None, x)["curveComparison"]["logrankMantelCoxTest"]
    for groups in ([a, b, empty], [empty, a, b], [a, empty, b]):
        out = engine.compute("SURVIVAL", {}, groups, ["g0", "g1", "g2"], None, x)
        three = out["curveComparison"]
        assert three["logrankMantelCoxTest"]["df"] == 1.0
        assert three["logrankMantelCoxTest"]["chiSquared"] == pytest.approx(two["chiSquared"])
        # Prism leaves the empty data set out altogether: two groups, ratios, the others' own indices
        live = [i for i, g in enumerate(groups) if g is not empty]
        assert sorted(out["dataSummary"]) == [f"col{i}" for i in live]
        assert [r["col"]["idx"] for r in out["ratios"]["ratio"]["id"]] == live
    out = engine.compute("SURVIVAL", {}, [[0, 0, 0, None], [None, None, None, 0]], ["a", "b"], None, [1.0, 2.0, 3.0, 4.0])
    # no event at all: Prism still stores the comparison (chi-square 0, P 1, E-audit6); Refract states that
    # the tests cannot be computed instead of claiming P = 1
    cc = out["curveComparison"]
    assert cc["logrankMantelCoxTest"] == {"status": "NOT_ENOUGH_DATA"}
    assert "pValue" not in repr(cc)


def _cox_params(ties):
    return {"model": {"timeVariable": {"col": {"idx": 0}}, "dependentVariable": {"col": {"idx": 1}},
                      "outcome1": {"value": "1"}, "tiesMethod": ties,
                      "modelDef": [{"componentType": "ADDITIVE", "variables": [{"col": {"idx": 2}}]}],
                      "variableInfo": [{"variable": {"col": {"idx": 2}}, "variableType": "CONTINUOUS"}]},
            "confidence": {"ciMethod": "WALD", "confidenceLevel": 95.0}, "diagnostics": {"hazardRatio": True}}


def test_cox_breslow_ties():
    rng = np.random.default_rng(17)
    n = 40
    x = rng.normal(size=n)
    t = np.ceil(rng.exponential(1 / np.exp(0.5 * x)) * 2) / 2  # many ties
    d = (rng.random(n) < 0.75).astype(float)

    def breslow_nll(beta):
        eta = beta[0] * x
        ll = 0.0
        for tt in np.unique(t[d == 1]):
            ev = (t == tt) & (d == 1)
            ll += eta[ev].sum() - ev.sum() * math.log(np.exp(eta[t >= tt]).sum())
        return -ll

    ref = optimize.minimize(breslow_nll, [0.0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12}).x[0]
    cols = [list(map(float, t)), list(map(float, d)), list(map(float, x))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {ties: engine.compute("MULTIPLE_COX_REGRESSION", _cox_params(ties), cols, ["t", "e", "x"])["models"]["Model 1"]
               for ties in ("BRESLOW", "EFRON")}
    assert out["BRESLOW"]["tiesMethod"] == "BRESLOW"
    assert out["BRESLOW"]["model"]["parameters"]["β1"]["estimate"] == pytest.approx(ref, abs=1e-6)
    assert out["EFRON"]["model"]["parameters"]["β1"]["estimate"] != pytest.approx(ref, abs=1e-4)


def test_cox_without_a_finite_estimate_says_so():
    t = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    cols = [t, [1.0] * 8, [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]]  # the covariate orders the events exactly
    with pytest.raises(ValueError, match="infinity"):
        engine.compute("MULTIPLE_COX_REGRESSION", _cox_params("EFRON"), cols, ["t", "e", "x"])


def _kmeans_params(k, lo=1, hi=8):
    return {"data": {"variables": [{"col": {"idx": j}} for j in range(k)]}, "calc": {"clusterCount": {"min": lo, "max": hi}}}


def test_kmeans_with_few_distinct_rows_and_a_constant_variable():
    cols = [[0.0, 0, 0, 0, 5, 5, 5, 9, 9, 9], [1.0, 1, 1, 1, 2, 2, 2, 7, 7, 7]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = engine.compute("K_MEANS_CLUSTERING", _kmeans_params(2), cols, ["a", "b"])
        assert sorted(int(k) for k in out["models"]) == [1, 2, 3]  # at most 3 clusters of 3 distinct points
        const = engine.compute("K_MEANS_CLUSTERING", {**_kmeans_params(2, 2, 2), "calc": {
            "clusterCount": {"min": 2, "max": 2}, "transform": "NONE"}}, [cols[0], [4.0] * 10], ["a", "b"])
    test = const["models"]["2"]["anovaTable"]["var1"]["value"]["fTest"]
    assert test["status"] == "UNKNOWN"  # was F = inf, P = 0, "significant"


def test_ward_linkage_uses_the_chosen_distance():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((8, 3))
    p = {"data": {"variables": [{"col": {"idx": j}} for j in range(3)], "inputType": "ROWS", "label": {"type": "NO"}},
         "calc": {"linkage": "WARD", "distance": {"type": "MANHATTAN"}, "columnTransform": "NONE", "rowTransform": "NONE"},
         "defineClusters": {"rows": {"method": "NONE"}, "columns": {"method": "NONE"}}, "report": {}, "graph": {"plots": []}}
    out = engine.compute("HIERARCHICAL_CLUSTERING", p, [list(map(float, x[:, j])) for j in range(3)], ["v0", "v1", "v2"])
    ours = sorted(m["distance"] for m in out["rows"]["dendrogram"])
    ref = sorted(H.linkage(pdist(x, "cityblock"), "ward")[:, 2])
    assert ours == pytest.approx(ref, rel=1e-12)


def test_pca_with_fewer_rows_than_variables():
    rng = np.random.default_rng(2)
    cols = [list(map(float, rng.normal(size=4))) for _ in range(6)]
    p = {"data": {"variables": [{"col": {"idx": j}} for j in range(6)]}, "calc": {"method": "ALL_COMPONENTS"}}
    out = engine.compute("PCA", p, cols, [f"v{j}" for j in range(6)])
    eig = out["eigenvalues"]
    assert len(eig) == 6 and eig["PC6"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert eig["PC6"]["cumulativeExplainedVariance"] == pytest.approx(100.0)


def test_parallel_analysis_keeps_components_above_the_upper_percentile():
    """Prism 11.1 (E-audit2): an eigenvalue between the simulated mean and upper percentile stops
    the count."""
    rng = np.random.default_rng(4)
    for seed in range(6):
        cols = [list(map(float, rng.normal(size=25))) for _ in range(5)]
        cols[1] = [a + 0.6 * b for a, b in zip(cols[1], cols[0], strict=True)]
        p = {"data": {"variables": [{"col": {"idx": j}} for j in range(5)]},
             "calc": {"method": "PARALLEL_ANALYSIS", "parallelAnalysis": {"randomSeed": seed, "simulationCount": 200}}}
        out = engine.compute("PCA", p, cols, [f"v{j}" for j in range(5)])
        eig = list(out["eigenvalues"].values())
        expect = next((j for j, e in enumerate(eig) if e["value"] <= e["parallelAnalysisValue"]["percentile"]["upper"]), 5)
        assert out["dataSummary"]["selectedComponentsCount"] == expect
