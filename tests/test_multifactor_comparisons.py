"""Multifactor ANOVA: comparisons of the levels of one factor or of combinations, random factors, tests and
graphs of the residuals (refract.stats.nway, E-anova-posttests). Prism does not compute this analysis under a
script, so the references are Refract's two-way ANOVA (itself equal to Prism's), the expected mean squares of
balanced designs, scipy and statsmodels."""

import math

import numpy as np
import pytest
from scipy import stats

from refract.stats import engine, nway


def _rows(seed=3, sizes=((3, 4, 2), (4, 3, 5))):
    rng = np.random.default_rng(seed)
    return [(float(rng.normal() + 1.5 * i + j * (1 + i)), f"a{i}", f"b{j}")
            for i, line in enumerate(sizes) for j, n in enumerate(line) for _ in range(n)]


def _var(i):
    return {"idx": i, "title": "yAB"[i], "uid": f"U{i}"}


def _mean(**levels):
    return {"var": {"response": _var(0), "factorList": [{"var": _var("yAB".index(f)), "value": v}
                                                        for f, v in levels.items()]}}


def _params(design=None, method="TUKEY", between=(), within=(), single=False, control=None, pairs=(), kind="STATISTICAL",
            effects=("FIXED", "FIXED"), swap=False, fdr="BENJAMINI_KRIEGER_YEKUTIELI", residuals=None):
    mc = {"type": kind, "statistical": {"test": method, "options": {"significanceLevel": 0.05}},
          "fdr": {"test": fdr, "options": {"discoveryLevel": 5.0}}, "noCorrection": {"options": {"significanceLevel": 0.05}}}
    pt = {"type": "NO_TESTS"} if design is None else {
        "type": "PAIRWISE_TESTS", "betweenFactorList": [{"varIdx": i} for i in between],
        "withinFactorList": [{"varIdx": i} for i in within], "withinAsSingleFamily": single,
        "pairwiseTests": {"design": design, "allVsAll": {"multipleComparisons": mc},
                          "ctrlVsAll": {"controlID": control, "multipleComparisons": mc},
                          "selVsSel": {"selectedPairIDList": [list(p) for p in pairs], "multipleComparisons": mc},
                          "graph": {"confidenceIntervals": True}, "options": {"swapDirection": swap}}}
    return {"model": {"response": {"variable": {"id": {"col": _var(0)}}},
                      "predictor": {"variables": [{"id": {"col": _var(i + 1)}, "effectType": e} for i, e in enumerate(effects)],
                                    "definition": [[{"varIdx": j} for j in t] for t in nway.full_factorial(2)]}},
            "postTests": pt, "residuals": residuals or {}}


def _run(params, rows):
    return engine.compute("MULTI_FACTOR_ANOVA", params, [list(c) for c in zip(*rows, strict=True)], ["y", "A", "B"])


def _two_way(rows, means, method, design="ALL_VS_ALL", kind="STATISTICAL", fdr="BENJAMINI_KRIEGER_YEKUTIELI", control=None):
    """The same comparisons by the two-way ANOVA: A the rows, B the data sets."""
    at = {}
    for y, a, b in rows:
        at.setdefault((int(a[1]), int(b[1])), []).append(y)
    k = max(len(v) for v in at.values())
    cols = [[[at[r, c][s] if s < len(at[r, c]) else None for r in range(2)] for s in range(k)] for c in range(3)]
    p = {"experimentalDesign": "ORDINARY_ANOVA", "options": {"includeInteractionTerm": True}, "postTests": {
        "type": "PAIRWISE_TESTS", "pairwiseTests": {
            "meansDesignType": means, "pairwiseDesign": {"type": design, "controlID": control or {}}, "multipleComparisons": {
                "type": kind, "statistical": {"test": method, "options": {"significanceLevel": 0.05}},
                "fdr": {"test": fdr, "options": {"discoveryLevel": 0.05}}}}}}
    mc = engine.compute("TWO_WAY_ANOVA", p, cols, ["b0", "b1", "b2"])["ordinaryAnovaModel"]["multipleComparisons"]
    return [t["value"] for g in mc["tests"].values() for t in g["value"].values()], mc


def _tests(out):
    return [t["value"] for t in out["multipleComparisons"]["tests"].values()]


def _same(ours, theirs):
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs, strict=True):
        for key in ("meansDifference", "meansDifferenceSE", "statistic", "df"):
            assert a[key] == pytest.approx(b[key], rel=1e-9)
        for key in ("pValueAdjusted", "qValue", "pValueIndividual"):
            if key in a:
                assert a[key]["value"] == pytest.approx(b[key]["value"], rel=1e-8)
        assert ("meansDifferenceCI" in a) == ("meansDifferenceCI" in b)


@pytest.mark.parametrize("method", ["TUKEY", "BONFERRONI_SIDAK", "HOLM_SIDAK", "BONFERRONI_DUNN"])
def test_every_pair_of_levels_and_of_cells_as_the_two_way_anova(method):
    rows = _rows()
    _same(_tests(_run(_params("ALL_VS_ALL", method, between=[1]), rows)), _two_way(rows, "COMPARE_COLUMNS", method)[0])
    _same(_tests(_run(_params("ALL_VS_ALL", method, between=[0, 1]), rows)), _two_way(rows, "COMPARE_CELLS", method)[0])
    out = _run(_params("ALL_VS_ALL", method, between=[1], within=[0]), rows)["multipleComparisons"]
    ref, mc = _two_way(rows, "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SEPARATE_FAMILIES", method)
    assert (out["familyCount"], out["comparisonPerFamilyCount"]) == (2, 3) == (mc["familyCount"], mc["comparisonPerFamilyCount"])
    _same([t["value"] for t in out["tests"].values()], ref)


@pytest.mark.parametrize("fdr", ["BENJAMINI_KRIEGER_YEKUTIELI", "BENJAMINI_HOCHBERG", "BENJAMINI_YEKUTIELI"])
def test_false_discovery_rate(fdr):
    rows = _rows()
    out = _run(_params("ALL_VS_ALL", kind="FDR", fdr=fdr, between=[0, 1]), rows)
    ref, mc = _two_way(rows, "COMPARE_CELLS", "TUKEY", kind="FDR", fdr=fdr)
    _same(_tests(out), ref)
    assert out["multipleComparisons"]["method"] == mc["method"]


def test_one_family_of_all_the_comparisons_within_levels():
    rows = _rows()
    out = _run(_params("ALL_VS_ALL", "TUKEY", between=[1], within=[0], single=True), rows)["multipleComparisons"]
    ref, mc = _two_way(rows, "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SINGLE_FAMILY", "TUKEY")
    assert out["familyCount"] == 1 and out["method"] == mc["method"] == "Bonferroni-Šídák"
    _same([t["value"] for t in out["tests"].values()], ref)


def test_control_combination_within_each_level():
    rows = _rows(sizes=((4, 4, 4), (4, 4, 4)))  # equal groups: one definition of Dunnett's correlations
    out = _run(_params("CONTROL_VS_ALL", "DUNNET", between=[1], within=[0], control=_mean(B="b1")), rows)
    ref, _ = _two_way(rows, "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SEPARATE_FAMILIES", "DUNNET", "CONTROL_VS_ALL",
                      control={"col": {"idx": 1}, "row": {"idx": 0}})
    _same(_tests(out), ref)
    first = next(iter(out["multipleComparisons"]["tests"].values()))["id"][0]["var"]["factorList"]
    assert [e["value"] for e in first] == ["a0", "b1"]


def test_selected_pairs_and_their_direction():
    rows = _rows()
    pairs = [(_mean(A="a0", B="b0"), _mean(A="a1", B="b2")), (_mean(A="a0", B="b1"), _mean(A="a1", B="b1"))]
    t1, t2 = _tests(_run(_params("SELECTED_VS_SELECTED", "BONFERRONI_SIDAK", pairs=pairs), rows))
    y = {q: np.array([v for v, a, b in rows if (a, b) == q]) for q in {(a, b) for _, a, b in rows}}
    ms = sum(((v - v.mean()) ** 2).sum() for v in y.values()) / (len(rows) - 6)
    a, b = y["a0", "b0"], y["a1", "b2"]
    t = abs(a.mean() - b.mean()) / math.sqrt(ms * (1 / len(a) + 1 / len(b)))
    assert t1["statistic"] == pytest.approx(t, rel=1e-10) and t1["df"] == len(rows) - 6
    assert t1["pValueAdjusted"]["value"] == pytest.approx(1 - (1 - 2 * stats.t.sf(t, len(rows) - 6)) ** 2, rel=1e-9)
    assert t2["sample1"]["value"] == {"mean": pytest.approx(y["a0", "b1"].mean()), "n": 4}
    back = _tests(_run(_params("SELECTED_VS_SELECTED", "BONFERRONI_SIDAK", pairs=pairs, swap=True), rows))[0]
    assert back["meansDifference"] == -t1["meansDifference"]
    assert back["meansDifferenceCI"]["lower"] == pytest.approx(-t1["meansDifferenceCI"]["upper"])


def test_a_combination_without_values_is_not_estimated():
    rows = [r for r in _rows(sizes=((3, 4, 2), (4, 3, 5), (3, 3, 3))) if r[1:] != ("a1", "b2")]
    tests = _tests(_run(_params("ALL_VS_ALL", "HOLM_SIDAK", between=[0, 1]), rows))
    bad = [t for t in tests if t["status"] == "INVALID"]
    assert len(tests) == 36 and len(bad) == 8
    good = [t["pValueAdjusted"]["value"] for t in tests if t["status"] == "VALID"]
    assert len(good) == 28 and all(0 <= p <= 1 for p in good)


def test_comparisons_that_cannot_be_made():
    rows = _rows()
    with pytest.raises(ValueError, match="no factor"):
        _run(_params("ALL_VS_ALL"), rows)
    with pytest.raises(ValueError, match="control level"):
        _run(_params("CONTROL_VS_ALL", "DUNNET", between=[1], control=_mean(B="gone")), rows)
    with pytest.raises(ValueError, match="selected pairs"):
        _run(_params("SELECTED_VS_SELECTED", "HOLM_SIDAK"), rows)
    with pytest.raises(ValueError, match="random factor"):
        _run(_params("ALL_VS_ALL", between=[1], effects=("FIXED", "RANDOM")), _balanced())


# --------------------------------------------------------------------- random factors
def _balanced(na=3, nb=5, n=4, seed=5):
    rng = np.random.default_rng(seed)
    b, ab = rng.normal(size=nb) * 2, rng.normal(size=(na, nb)) * 1.5
    return [(float(10 + i + b[j] + ab[i, j] + rng.normal()), f"a{i}", f"b{j}")
            for i in range(na) for j in range(nb) for _ in range(n)]


def test_a_random_factor_against_the_expected_mean_squares():
    rows = _balanced()
    y = np.array([r[0] for r in rows]).reshape(3, 5, 4)
    gm, ma, mb, mc = y.mean(), y.mean((1, 2)), y.mean((0, 2)), y.mean(2)
    ms_a, ms_b = 20 * ((ma - gm) ** 2).sum() / 2, 12 * ((mb - gm) ** 2).sum() / 4
    ms_ab = 4 * ((mc - ma[:, None] - mb + gm) ** 2).sum() / 8
    ms_e = ((y - mc[..., None]) ** 2).sum() / 45
    model = _run(_params(effects=("FIXED", "RANDOM")), rows)["remlModel"]
    (fixed,) = model["anovaTable"]["fixedEffects"]
    assert fixed["fTest"]["f"] == pytest.approx(ms_a / ms_ab, rel=1e-8)
    assert fixed["fTest"]["dfDenominator"] == pytest.approx(8, rel=1e-6)
    assert [e["variance"] for e in model["randomEffects"]] == pytest.approx(
        [(ms_b - ms_ab) / 12, (ms_ab - ms_e) / 4, ms_e], rel=1e-7)
    t = _tests(_run(_params("ALL_VS_ALL", "TUKEY", between=[0], effects=("FIXED", "RANDOM")), rows))[0]
    assert t["meansDifferenceSE"] == pytest.approx(math.sqrt(2 * ms_ab / 20), rel=1e-8)
    assert t["df"] == pytest.approx(8, rel=1e-6)


def test_unbalanced_random_factor_against_statsmodels():
    smf = pytest.importorskip("statsmodels.formula.api")
    pd = pytest.importorskip("pandas")
    rows = _balanced(nb=6)
    drop = set(np.random.default_rng(1).permutation(len(rows))[:11].tolist())
    rows = [r for i, r in enumerate(rows) if i not in drop]
    model = _run(_params(effects=("FIXED", "RANDOM")), rows)["remlModel"]
    d = pd.DataFrame(rows, columns=["y", "a", "b"])
    m = smf.mixedlm("y ~ C(a, Sum)", d, groups="b", re_formula="1", vc_formula={"ab": "0 + C(a)"}).fit(reml=True)
    assert 2 * model["goodnessOfFit"]["remlCriterion"] == pytest.approx(-2 * m.llf, abs=1e-5)
    assert [e["variance"] for e in model["randomEffects"]] == pytest.approx(
        [float(m.cov_re.iloc[0, 0]), float(m.vcomp[0]), m.scale], rel=1e-2)


def test_a_random_effect_estimated_at_zero_is_left_out():
    rng = np.random.default_rng(0)
    y = rng.normal(size=(2, 4, 5))
    y -= y.mean((1, 2), keepdims=True) - np.array([0.0, 3.0])[:, None, None]
    y -= y.mean(2, keepdims=True) - y.mean((1, 2), keepdims=True)  # the levels of B do not differ at all
    rows = [(float(y[i, j, s]), f"a{i}", f"b{j}") for i in range(2) for j in range(4) for s in range(5)]
    out = _run(_params(effects=("FIXED", "RANDOM")), rows)
    assert out["status"]["warning"] == ["RANDOM_EFFECTS_REMOVED"]
    assert [e["variance"] for e in out["remlModel"]["randomEffects"][:2]] == [0.0, 0.0]
    f = out["remlModel"]["anovaTable"]["fixedEffects"][0]["fTest"]
    ref = stats.f_oneway(y[0].ravel(), y[1].ravel())
    assert f["f"] == pytest.approx(ref.statistic, rel=1e-8) and f["dfDenominator"] == pytest.approx(38, rel=1e-6)


# --------------------------------------------------------------------- residuals and graphs
def test_residual_tests_and_the_graphs_tables():
    rows = _rows()
    want = {"diagnostics": {"normalityTests": True, "heteroscedasticityTests": True},
            "graphs": {"residualsPlot": True, "homoscedasticityPlot": True, "qqPlot": True}}
    out = _run(_params("ALL_VS_ALL", "TUKEY", between=[1], residuals=want), rows)
    mean = {q: np.mean([v for v, a, b in rows if (a, b) == q]) for q in {r[1:] for r in rows}}
    res = np.array([v - mean[a, b] for v, a, b in rows])
    m = out["ordinaryModel"]
    assert m["normalityTests"]["shapiroWilkTest"]["pValue"]["value"] == pytest.approx(stats.shapiro(res).pvalue, rel=1e-4)
    # (the two values of a cell are equally far from their mean, though not in the last bit)
    rho = stats.spearmanr([mean[a, b] for _, a, b in rows], np.round(np.abs(res), 12)).statistic
    assert m["spearmanTestForHetroscedasticity"]["r"] == pytest.approx(rho, rel=1e-9)
    t = out["_tables"]
    assert {"Residual plot", "Homoscedasticity plot", "QQ plot", "Mul. comp. CI plot"} <= set(t)
    assert [r[1] for r in t["Residual plot"]["rows"]] == pytest.approx(res.tolist(), abs=1e-12)
    ci = _tests(out)[0]["meansDifferenceCI"]
    assert t["Mul. comp. CI plot"]["rows"][0][1:] == [ci["upper"], ci["lower"]]
    assert t["Mul. comp. CI plot"]["row_titles"][0] == "b0 - b1"
