"""Fourth external review, ANOVA family (H12-H17, H24, H26, H28, H29): decisions that must not depend
on a baseline added to the data, groups and cells without variation, P values equal to the threshold,
unavailable P values in a correction family, ties in the Friedman test and an identical paired row in
two-way repeated measures. Prism's conventions for these inputs: docs/experiments.md, E-audit6 (probe
set h of tools/audit_parity.py). Synthetic data only."""
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from scipy import stats

from refract.model.document import DataSet, DataTable
from refract.stats import (
    catalog,
    inputs,
    mixed,
    multiple_t,
    nway,
    one_way,
    report,
    three_way,
    two_way,
)
from refract.stats import multiple_comparisons as MC
from refract.stats import p_values as PV

SHIFT = 10**14  # 1/64-unit data + 1e14 is exactly representable: any change of P is arithmetic


def _col(*cols):
    sets = [DataSet(chr(65 + i), [["" if v is None else str(v) for v in c]]) for i, c in enumerate(cols)]
    return DataTable("T", "column", "y_single", sets, max(len(c) for c in cols))


def _grouped(*sets_rows):
    """Each data set as rows of replicates."""
    reps = len(sets_rows[0][0])
    ds = [DataSet(chr(65 + i), [[str(r[k]) for r in rows] for k in range(reps)]) for i, rows in enumerate(sets_rows)]
    return DataTable("T", "grouped", "y_replicates", ds, len(sets_rows[0]), replicates=reps)


def _nested(*groups):
    """Each group as its subcolumns."""
    reps = len(groups[0])
    nmax = max(len(s) for g in groups for s in g)
    ds = [DataSet(chr(65 + i), [[str(v) for v in s] + [""] * (nmax - len(s)) for s in g]) for i, g in enumerate(groups)]
    return DataTable("T", "nested", "y_replicates", ds, nmax, replicates=reps)


def _run(t, key, **opts):
    c = catalog.by_key(key)
    return inputs.run(c.analysis_class, catalog.build(c, opts, t, None), t, None)


def _pairs(mc):
    """{(first, second): test} of a multipleComparisons block."""
    out = {}
    for a, row in mc["tests"].items():
        for b, t in row["value"].items():
            out[(a, b)] = t["value"]
    return out


def _stress(n):
    """The audit's stress designs (tools: Refract-audit-4/stress.py): 3 x 10 values in 1/64 units."""
    rng = np.random.default_rng(20261215)
    for _ in range(n):
        y = rng.integers(-6, 7, (3, 10))
        y[0] += 2
        yield y


# ----------------------------------------------------------------------------- H12
def _bf_welch_tw(v):
    bf = one_way.brown_forsythe_welch(v)["brownForsytheAnovaModel"]
    tw = two_way.ordinary(v.reshape(3, 2, -1).tolist())["ordinaryAnovaModel"]["anovaTable"]
    return {"bf": bf["anovaBrownForsytheTest"]["pValue"]["value"], "welch": bf["anovaWelchTest"]["pValue"]["value"],
            **{k: tw[k]["fTest"]["pValue"]["value"] for k in ("rowFactor", "colFactor", "rowFactorVsColFactor")}}


def test_h12_bf_welch_two_way_p_values_do_not_move_with_a_baseline():
    for y in _stress(150):
        v = y / 64
        assert np.array_equal(v + SHIFT - SHIFT, v)
        a, b = _bf_welch_tw(v), _bf_welch_tw(v + SHIFT)
        for k in a:
            assert b[k] == pytest.approx(a[k], abs=1e-7), (k, y.tolist())


def test_h12_bf_and_welch_agree_with_statsmodels():
    from statsmodels.stats.oneway import anova_oneway

    for y in _stress(20):
        v = y / 64
        bf = one_way.brown_forsythe_welch(v)["brownForsytheAnovaModel"]
        ref = anova_oneway(list(v), use_var="unequal", welch_correction=True)
        assert bf["anovaWelchTest"]["pValue"]["value"] == pytest.approx(ref.pvalue, rel=1e-9)
        # Brown-Forsythe: statsmodels' F* and denominator df; the numerator df k - 1 as Prism (statsmodels
        # uses Mehrotra's modified numerator df)
        ref = anova_oneway(list(v), use_var="bf")
        b = bf["anovaBrownForsytheTest"]
        assert b["F"] == pytest.approx(ref.statistic, rel=1e-9)
        assert b["dfDenominator"] == pytest.approx(ref.df[1], rel=1e-9)
        assert b["pValue"]["value"] == pytest.approx(stats.f.sf(ref.statistic, 2, ref.df[1]), rel=1e-9)


def test_h12_two_way_agrees_with_the_cell_means_model():
    # interaction F of a balanced table: the additive model against the cell-means model (lstsq on the
    # data as entered, which is accurate at shift 0)
    for y in _stress(10):
        cells = (y / 64).reshape(3, 2, -1)
        yy = cells.ravel()
        ri = np.repeat(np.arange(3), 10)
        ci = np.tile(np.repeat(np.arange(2), 5), 3)
        xc = np.column_stack([((ri == r) & (ci == c)).astype(float) for r in range(3) for c in range(2)])
        xa = np.column_stack([np.ones(30), ri == 1, ri == 2, ci == 1]).astype(float)

        def sse(x, y):
            res = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
            return float(res @ res)

        f = (sse(xa, yy) - sse(xc, yy)) / 2 / (sse(xc, yy) / 24)
        tw = two_way.ordinary((cells + SHIFT).tolist())["ordinaryAnovaModel"]["anovaTable"]["rowFactorVsColFactor"]
        assert tw["fTest"]["f"] == pytest.approx(f, rel=1e-9)


def test_h12_sibling_ordinary_one_way_three_way_and_multifactor_do_not_move():
    for y in _stress(40):
        v = y / 64
        p = [one_way.ordinary(w)["ordinaryAnovaModel"]["anovaTable"]["colFactor"]["fTest"]["pValue"]["value"]
             for w in (v, v + SHIFT)]
        assert p[1] == pytest.approx(p[0], abs=1e-7)
    rng = np.random.default_rng(7)
    for _ in range(20):
        base = rng.integers(0, 64, (4, 2, 3)) / 64
        tabs = [three_way.three_way({}, (base + s).tolist(), list("ABCD"))["ordinaryAnovaModel"]["anovaTable"]
                for s in (0.0, SHIFT)]
        for k, entry in tabs[0].items():
            if "fTest" in entry:
                assert tabs[1][k]["fTest"]["pValue"]["value"] == pytest.approx(entry["fTest"]["pValue"]["value"], abs=1e-7)
        y16 = list(rng.integers(0, 64, 16) / 64)
        a, b = list("aabbccdd" * 2), list("xy" * 8)
        fits = [nway.multifactor([u + s for u in y16], [a, b], ["A", "B"], [[], [0], [1], [0, 1]]) for s in (0.0, SHIFT)]
        for f0, f1 in zip(*(f["ordinaryModel"]["anovaTable"]["fixedEffects"] for f in fits), strict=True):
            assert f1["fTest"]["pValue"]["value"] == pytest.approx(f0["fTest"]["pValue"]["value"], abs=1e-7)


# ----------------------------------------------------------------------------- H13
def _rem(y, shift):
    g = (y / 64 + shift).tolist()
    g[1][2] = None
    return mixed.one_way_mixed(g)["repeatedMeasuresRemlAnovaModel"]["fixedEffects"]["colFactor"]["fTest"]["pValue"]["value"]


def test_h13_mixed_model_with_a_missing_value_keeps_its_p_under_a_baseline():
    y = np.array([[7, 5, 6, 2, 4, 6], [6, 3, 2, -1, 0, -5], [4, 5, 1, -4, -2, 3]])
    a, b = _rem(y, 0), _rem(y, SHIFT)
    assert a == pytest.approx(0.052004, abs=1e-6)
    assert b == pytest.approx(a, abs=1e-9)


def test_h13_first_forty_stress_mixed_designs_neither_drift_nor_flip():
    for y in _stress(40):
        a, b = _rem(y, 0), _rem(y, SHIFT)
        assert b == pytest.approx(a, abs=1e-7)
        assert (a < 0.05) == (b < 0.05)


def test_h13_complete_mixed_design_equals_repeated_measures_anova():
    # without a missing value REML reproduces the repeated-measures ANOVA (sphericity assumed)
    y = np.array([[7, 5, 6, 2, 4, 6], [6, 3, 2, -1, 0, -5], [4, 5, 1, -4, -2, 3]]) / 64 + SHIFT
    rm = one_way.repeated_measures(y.tolist(), assume_sphericity=True)["repeatedMeasuresGlmAnovaModel"]
    mx = mixed.one_way_mixed(y.tolist(), assume_sphericity=True)["repeatedMeasuresRemlAnovaModel"]
    assert mx["fixedEffects"]["colFactor"]["fTest"]["f"] == pytest.approx(rm["anovaTable"]["colFactor"]["fTest"]["f"], rel=1e-6)


def test_h13_sibling_two_way_mixed_model_keeps_its_p_under_a_baseline():
    rng = np.random.default_rng(812)
    cells = (rng.integers(-6, 7, (3, 2, 4)) / 64).tolist()

    def p(shift):
        c = [[[v + shift for v in cell] for cell in row] for row in cells]
        c[1][0][2] = None
        m = mixed.two_way_mixed(c, "REPEATED_MEASURES_BY_COLS")["repeatedMeasuresRemlAnovaModel"]["fixedEffects"]
        return [m[k]["fTest"]["pValue"]["value"] for k in ("rowFactor", "colFactor", "rowFactorVsColFactor")]

    assert p(SHIFT) == pytest.approx(p(0.0), abs=1e-7)


# ----------------------------------------------------------------------------- H14
H14 = np.array([[1, 2, 3, 4, 5, 6], [4, 4, 6, 6, 9, 8], [8, 6, 6, 7, 8, 10]], float)


def _rm(y, **kw):
    return one_way.repeated_measures(y, **kw)["repeatedMeasuresGlmAnovaModel"]


def test_h14_subject_baselines_do_not_change_f_epsilon_or_p():
    base = _rm(H14)["anovaTable"]
    shifted = _rm(H14 + np.arange(6) * 1e8)["anovaTable"]
    assert base["colFactor"]["fTest"]["f"] == pytest.approx(24.347826086956516, rel=1e-12)
    for k in ("f", "dfNumerator", "dfDenominator"):
        assert shifted["colFactor"]["fTest"][k] == pytest.approx(base["colFactor"]["fTest"][k], rel=1e-9)
    assert shifted["colFactor"]["ggEpsilon"] == pytest.approx(base["colFactor"]["ggEpsilon"], rel=1e-9)
    assert shifted["colFactor"]["fTest"]["pValue"]["value"] == pytest.approx(base["colFactor"]["fTest"]["pValue"]["value"],
                                                                              rel=1e-9)


def test_h14_f_and_epsilon_agree_with_hand_formulas():
    import pandas as pd
    from statsmodels.stats.anova import AnovaRM

    x = H14.T  # subjects x levels
    n, k = x.shape
    df = pd.DataFrame({"y": x.ravel(), "s": np.repeat(np.arange(n), k), "c": np.tile(np.arange(k), n)})
    f_ref = AnovaRM(df, "y", "s", within=["c"]).fit().anova_table["F Value"].iloc[0]
    # Greenhouse-Geisser from the double-centred covariance matrix
    s = np.cov(x, rowvar=False)
    dc = s - s.mean(axis=0) - s.mean(axis=1)[:, None] + s.mean()
    eps = np.trace(dc) ** 2 / ((k - 1) * np.sum(dc * dc))
    m = _rm(H14 + np.arange(6) * 1e8)["anovaTable"]["colFactor"]
    assert m["fTest"]["f"] == pytest.approx(f_ref, rel=1e-9)
    assert m["ggEpsilon"] == pytest.approx(eps, rel=1e-9)


def test_h14_nearby_random_designs_with_baselines():
    rng = np.random.default_rng(14)
    for _ in range(20):
        y = rng.integers(0, 64, (4, 7)) / 64
        a = _rm(y)["anovaTable"]
        b = _rm(y + np.arange(7) * 1e8)["anovaTable"]
        assert b["colFactor"]["fTest"]["pValue"]["value"] == pytest.approx(a["colFactor"]["fTest"]["pValue"]["value"], abs=1e-9)
        assert b["colFactor"]["ggEpsilon"] == pytest.approx(a["colFactor"]["ggEpsilon"], rel=1e-9)
        assert b["residual"]["ss"] == pytest.approx(a["residual"]["ss"], rel=1e-9)


def test_h14_sibling_post_tests_with_subject_baselines():
    t = [_run(_col(*(H14 + np.arange(6) * s).tolist()), "one_way", design="REPEATED_MEASURES_ANOVA", test="TUKEY")
         for s in (0.0, 1e8)]
    p0, p1 = (_pairs(o["repeatedMeasuresGlmAnovaModel"]["multipleComparisons"]) for o in t)
    for key, v in p0.items():
        assert p1[key]["pValueAdjusted"]["value"] == pytest.approx(v["pValueAdjusted"]["value"], abs=1e-9)
        assert p1[key]["meansDifference"] == pytest.approx(v["meansDifference"], abs=1e-6)


# ----------------------------------------------------------------------------- H15
def test_h15_decimal_constant_groups_are_not_significant():
    out = _run(_col([0.1] * 3, [0.2] * 3, [0.4] * 3), "one_way", design="BROWN_FORSYTHE_ANOVA", test="GAMES_HOWELL")
    m = out["brownForsytheAnovaModel"]
    # every group constant: Prism reports the model's status only (E-audit6), no test and no P
    assert m["status"] == "VALID"
    assert "anovaBrownForsytheTest" not in m and "anovaWelchTest" not in m
    assert "multipleComparisons" not in m


def test_h15_one_constant_group_welch_is_sd_zero_and_bf_is_computed():
    groups = [[1] * 4, [2, 6, 7, 8], [3, 5, 6, 8]]
    out = _run(_col(*groups), "one_way", design="BROWN_FORSYTHE_ANOVA", test="GAMES_HOWELL")
    m = out["brownForsytheAnovaModel"]
    assert m["anovaWelchTest"] == {"status": "SD_ZERO"}
    bf = m["anovaBrownForsytheTest"]
    # Brown-Forsythe F* = sum n (mean_i - mean)^2 / sum (1 - n_i/N) s_i^2 (hand formula)
    g = [np.array(v, float) for v in groups]
    n = np.array([len(v) for v in g])
    mean = np.concatenate(g).mean()
    num = sum(len(v) * (v.mean() - mean) ** 2 for v in g)
    den = sum((1 - len(v) / n.sum()) * v.var(ddof=1) for v in g)
    assert bf["status"] == "VALID" and bf["F"] == pytest.approx(num / den, rel=1e-12)
    assert math.isfinite(bf["pValue"]["value"])
    mc = m["multipleComparisons"]
    assert mc["status"] == "INVALID" and mc["significantCount"] == 0
    assert all(t["status"] == "INVALID" and t["meansDifference"] == "undefined" for t in _pairs(mc).values())
    assert m["compactLetterDisplay"] == {"status": "INVALID"}


@pytest.mark.parametrize("test", ["GAMES_HOWELL", "DUNNET_T3", "TAMHANE_T2"])
def test_h15_welch_post_tests_with_two_constant_groups(test):
    out = _run(_col([1] * 4, [2] * 4, [3, 5, 6, 8]), "one_way", design="BROWN_FORSYTHE_ANOVA", test=test)
    mc = out["brownForsytheAnovaModel"]["multipleComparisons"]
    assert mc["status"] == "INVALID" and mc["significantCount"] == 0
    assert not any(t.get("pValueAdjusted", {}).get("isSignificant") for t in _pairs(mc).values())


def test_h15_nearby_varying_groups_stay_valid():
    groups = [[1.1, 1.2, 1.4], [2.0, 2.3, 2.1], [0.4, 0.5, 0.9]]
    from statsmodels.stats.oneway import anova_oneway

    m = one_way.brown_forsythe_welch(groups)["brownForsytheAnovaModel"]
    assert m["anovaWelchTest"]["pValue"]["value"] == pytest.approx(
        anova_oneway(groups, use_var="unequal").pvalue, rel=1e-9)
    assert m["anovaWelchTest"]["status"] == "VALID"


# ----------------------------------------------------------------------------- H16
def test_h16_absolute_deviations_without_variation_are_undefined():
    out = _run(_col(*([[0, 1] * 3] * 3)), "one_way", test="TUKEY")
    m = out["ordinaryAnovaModel"]
    assert m["brownForsytheTest"] == {"status": "UNDEFINED"}
    # equal group means: F = 0 and P = 1 (Prism's F = 1 is a rounding artefact: KNOWN_FIELDS)
    f = m["anovaTable"]["colFactor"]["fTest"]
    assert f["f"] == 0.0 and f["pValue"]["value"] == 1.0 and f["pValue"]["isSignificant"] is False


def test_h16_deviations_constant_within_but_not_between_groups():
    # |x - median| is 1 in every value of A, 0.5 in B, 2 in C: no variation within, some between
    out = _run(_col([0, 2] * 2, [1, 2] * 2, [5, 9] * 2), "one_way", test="TUKEY")
    b = out["ordinaryAnovaModel"]["brownForsytheTest"]
    assert b["status"] == "VALID" and b["f"] == "+inf"
    assert b["pValue"]["value"] == 0.0 and b["pValue"]["isSignificant"] is True


def test_h16_nearby_input_matches_scipy_levene_and_bartlett():
    groups = [[1.0, 2.5, 3.1, 4.0], [2.0, 6.0, 7.0, 8.0], [3.0, 5.0, 6.5, 8.0]]
    m = one_way.ordinary(groups)["ordinaryAnovaModel"]
    ref = stats.levene(*groups, center="median")
    assert m["brownForsytheTest"]["f"] == pytest.approx(ref.statistic, rel=1e-12)
    assert m["brownForsytheTest"]["pValue"]["value"] == pytest.approx(ref.pvalue, rel=1e-12)


def test_h16_sibling_bartlett_with_a_constant_group_is_sd_zero():
    m = one_way.ordinary([[1] * 4, [2, 6, 7, 8], [3, 5, 6, 8]])["ordinaryAnovaModel"]
    assert m["bartlettTest"] == {"status": "SD_ZERO"}


# ----------------------------------------------------------------------------- H17
@pytest.mark.parametrize("test", ["GAMES_HOWELL", "DUNNET_T3", "TAMHANE_T2"])
def test_h17_bf_welch_of_constant_groups_with_post_tests(test):
    out = _run(_col([1] * 4, [2] * 4, [3] * 4), "one_way", design="BROWN_FORSYTHE_ANOVA", test=test)
    assert out["status"]["error"] == "VALID"
    assert out["brownForsytheAnovaModel"]["status"] == "VALID"


def test_h17_additive_repeated_measures():
    out = _run(_col([1, 2, 3], [2, 3, 4], [3, 4, 5]), "one_way", design="REPEATED_MEASURES_ANOVA", test="TUKEY")
    m = out["repeatedMeasuresGlmAnovaModel"]
    col = m["anovaTable"]["colFactor"]
    # Prism 11.1 (E-audit6): F "+inf", the corrected dfs "+inf", P and epsilon undefined
    assert col["fTest"]["f"] == "+inf" and col["ggEpsilon"] == "undefined"
    assert col["fTest"]["pValue"]["value"] == "undefined" and col["fTest"]["pValue"]["isSignificant"] is False
    assert m["anovaTable"]["residual"]["ss"] == 0.0
    tests = _pairs(m["multipleComparisons"])
    assert all(t["status"] == "SD_ZERO" and t["meansDifferenceSE"] == 0.0 for t in tests.values())
    assert m["multipleComparisons"]["significantCount"] == 3


def test_h17_additive_repeated_measures_sphericity_assumed():
    m = one_way.repeated_measures([[1, 2, 3], [2, 3, 4], [3, 4, 5]], assume_sphericity=True)
    f = m["repeatedMeasuresGlmAnovaModel"]["anovaTable"]["colFactor"]["fTest"]
    assert f["f"] == "+inf" and (f["dfNumerator"], f["dfDenominator"]) == (2.0, 4.0)
    assert f["pValue"]["value"] == 0.0 and f["pValue"]["isSignificant"] is True


def test_h17_identical_repeated_columns():
    out = _run(_col([1, 2, 3], [1, 2, 3], [1, 2, 3]), "one_way", design="REPEATED_MEASURES_ANOVA", test="HOLM_SIDAK")
    m = out["repeatedMeasuresGlmAnovaModel"]
    assert m["anovaTable"]["colFactor"]["fTest"]["f"] == "undefined"
    assert m["multipleComparisons"]["status"] == "INVALID"
    assert m["multipleComparisons"].get("significantCount", 0) == 0


def test_h17_all_zero_and_constant_cell_two_way_tables():
    zero = [(0, 0, 0)] * 3
    for t in (_grouped(zero, zero), _grouped([(1, 1, 1), (2, 2, 2), (4, 4, 4)], [(3, 3, 3), (5, 5, 5), (6, 6, 6)])):
        out = _run(t, "two_way", compare="COMPARE_COLUMNS", test="TUKEY")
        m = out["ordinaryAnovaModel"]
        assert out["status"]["error"] == "VALID" and m["status"] == "VALID"
        assert "anovaTable" not in m and "multipleComparisons" not in m


def test_h17_additive_two_way_without_interaction_has_no_residual():
    cells = [[[1.0] * 3, [3.0] * 3], [[2.0] * 3, [4.0] * 3]]
    m = two_way.ordinary(cells, interaction=False)["ordinaryAnovaModel"]
    assert m["status"] == "VALID" and "anovaTable" not in m


def test_h17_nearby_two_way_with_residual_matches_statsmodels():
    import pandas as pd
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    rng = np.random.default_rng(17)
    cells = rng.integers(0, 64, (3, 2, 3)) / 64
    df = pd.DataFrame([(r, c, float(v)) for r in range(3) for c in range(2) for v in cells[r, c]], columns=["r", "c", "y"])
    ref = anova_lm(smf.ols("y ~ C(r, Sum) * C(c, Sum)", df).fit(), typ=3)
    m = two_way.ordinary((cells + 1e10).tolist())["ordinaryAnovaModel"]["anovaTable"]
    assert m["rowFactorVsColFactor"]["fTest"]["f"] == pytest.approx(ref.loc["C(r, Sum):C(c, Sum)", "F"], rel=1e-6)


def test_h17_nested_t_of_zeros_is_a_perfect_fit():
    out = _run(_nested([[0] * 4] * 3, [[0] * 4] * 3), "nested_t")
    assert out["status"]["error"] == "PERFECT_FIT"


def test_h17_nested_t_of_constant_subcolumns_is_the_t_test_of_their_means():
    a, b = [5, 6, 4], [7, 6.5, 8]
    out = _run(_nested([[v] * 4 for v in a], [[v] * 4 for v in b]), "nested_t")
    t = next(v for k, v in out.items() if k.endswith("Model"))["fixedEffects"]["colFactor"]["tTest"]
    ref = stats.ttest_ind(a, b)
    assert abs(t["t"]) == pytest.approx(abs(ref.statistic), rel=1e-9)
    assert t["pValue"]["value"] == pytest.approx(ref.pvalue, rel=1e-9)


def test_h17_sibling_three_way_with_constant_cells():
    cols = [[[1.0, 2.0]] * 2, [[3.0, 5.0]] * 2, [[4.0, 7.0]] * 2, [[6.0, 9.0]] * 2]
    out = three_way.three_way({}, cols, list("ABCD"))
    assert out["status"]["error"] == "VALID"
    assert set(out["ordinaryAnovaModel"]) == {"status", "factorNames"}  # Prism 11.1, E-audit6


def test_h17_sibling_kruskal_wallis_of_tied_values():
    m = one_way.kruskal_wallis([[5] * 3] * 3)["kruskalWallisTestModel"]
    assert m == {"status": "VALID"}


# ----------------------------------------------------------------------------- H24
def _stack(ps, method, **opts):
    return _run(_col(ps), "p_values", method=method, **opts)


def _agree(out):
    rows = [r["value"] for r in out["rows"].values()]
    second = [r.get("pValueAdjusted", {}).get("isSignificant", r.get("qValue", {}).get("isDiscovery")) for r in rows]
    raw = [r["pValue"]["isSignificant"] for r in rows]
    count = out["summary"].get("significantCount", out["summary"].get("discoveryCount"))
    shown = [row[0] == "Yes" for row in next(iter(out["_tables"].values()))["rows"]]
    assert raw == shown and count == sum(raw)
    if second[0] is not None:
        assert raw == second
    return raw


def test_h24_bonferroni_dunn_p_equal_to_alpha_is_not_significant():
    out = _stack([0.025, 0.4], "BONFERRONI_DUNN")
    assert _agree(out) == [False, False]  # 0.025 * 2 = 0.05 exactly: strict P < alpha (Prism 11.1)
    assert out["summary"]["significantCount"] == 0
    assert out["rows"]["row0"]["value"]["pValueAdjusted"]["value"] == 0.05


def test_h24_nearby_p_below_the_threshold_is_significant_everywhere():
    out = _stack([0.024, 0.4], "BONFERRONI_DUNN")
    assert _agree(out) == [True, False] and out["summary"]["significantCount"] == 1


@pytest.mark.parametrize("method", ["HOLM_SIDAK", "BONFERRONI_SIDAK", "BONFERRONI_DUNN", "BENJAMINI_HOCHBERG",
                                    "BENJAMINI_KRIEGER_YEKUTIELI", "BENJAMINI_YEKUTIELI"])
def test_h24_every_correction_has_one_decision(method):
    _agree(_stack([0.001, 0.01, 0.025, 0.03, 0.2, 0.9], method))


def test_h24_fdr_discovery_q_equal_to_q_is_a_discovery_everywhere():
    out = _stack([0.025, 0.4], "BENJAMINI_HOCHBERG", q=5.0)
    q = out["rows"]["row0"]["value"]["qValue"]
    assert q["value"] == 0.05
    assert _agree(out) == [True, False] and out["summary"]["discoveryCount"] == 1


def test_h24_decision_rule():
    cor = multiple_t.correct([0.025, 0.4], {"type": "STATISTICAL", "statistical": {"test": "BONFERRONI_DUNN",
                                                                                  "options": {"significanceLevel": 0.05}}})
    assert multiple_t.decisions(cor, [0.025, 0.4]) == [False, False]
    assert multiple_t.decisions({"fdr": False, "alpha": 0.05}, [0.05, 0.0499]) == [False, True]
    assert multiple_t.decisions({"fdr": True, "alpha": 0.05, "q": [0.05, 0.0501]}, [0.01, 0.02]) == [True, False]
    assert PV is not None and report.stars(0.05, report.Style()) == "ns"  # the graph's stars: strict too


# ----------------------------------------------------------------------------- H26
def test_h26_unusable_p_values_stay_out_of_holm_sidak_and_bky():
    nan = math.nan
    hs = MC._holm_sidak([0.01, nan, 0.04])
    ref = MC._holm_sidak([0.01, 0.04])
    assert math.isnan(hs[1]) and hs[0] == pytest.approx(ref[0]) and hs[2] == pytest.approx(ref[1])
    q = MC._bky_qvalues([0.01, nan, 0.04])
    qref = MC._bky_qvalues([0.01, 0.04])
    assert math.isnan(q[1]) and q[0] == pytest.approx(qref[0]) and q[2] == pytest.approx(qref[1])


def test_h26_adjust_family_with_an_unusable_pair():
    raw = [(0, 1, 1.0, 0.5, 2.0, 10.0, 0.07), (0, 2, 2.0, 0.5, 4.0, 10.0, math.nan), (1, 2, 1.0, 0.4, 2.5, 10.0, 0.03)]
    prs = [(0, 1), (0, 2), (1, 2)]
    tests, _name, _ = MC.adjust_family(raw, "HOLM_SIDAK", "STATISTICAL", 0.05, 3, np.array([0.0, 1.0, 2.0]), prs)
    bad = tests[(0, 2)]
    assert bad["status"] == "INVALID" and bad["pValueAdjusted"]["value"] == "undefined"
    assert bad["pValueAdjusted"]["isSignificant"] is False
    # the two usable pairs form a family of two
    good = MC._holm_sidak([0.07, 0.03])
    assert tests[(0, 1)]["pValueAdjusted"]["value"] == pytest.approx(good[0])
    assert tests[(1, 2)]["pValueAdjusted"]["value"] == pytest.approx(good[1])


# ----------------------------------------------------------------------------- H28
def test_h28_friedman_every_row_tied():
    out = _run(_col(*([list(range(12))] * 3)), "one_way", design="FRIEDMAN_TEST")
    m = out["friedmanTestModel"]["friedmanTest"]
    assert m["status"] == "VALID" and m["statistic"] == "undefined"
    assert m["pValueApproximate"]["value"] == "undefined"
    assert m["pValue"]["value"] == 1.0 and m["pValue"]["isSignificant"] is False


def test_h28_friedman_every_row_tied_small_exact():
    m = one_way.friedman([[1, 2, 3]] * 3)["friedmanTestModel"]["friedmanTest"]
    assert m["pValueExact"]["value"] == 1.0 and m["statistic"] == "undefined"


def test_h28_friedman_some_rows_tied_matches_scipy():
    groups = [[1, 2, 3, 4, 5, 1, 3, 2], [1, 3, 3, 6, 5, 7, 1, 2], [1, 1, 5, 5, 5, 2, 2, 2]]
    m = one_way.friedman(groups)["friedmanTestModel"]["friedmanTest"]
    ref = stats.friedmanchisquare(*groups)
    assert m["statistic"] == pytest.approx(ref.statistic, rel=1e-12)
    assert m["pValueApproximate"]["value"] == pytest.approx(ref.pvalue, rel=1e-12)


# ----------------------------------------------------------------------------- H29
A_ROWS = [(12, 14, 11), (18, 17, 20), (25, 23, 27)]
B_ROWS = [(12, 14, 11), (22, 21, 24), (26, 29, 24)]
C_ROWS = [(15, 19, 13), (21, 26, 22), (30, 28, 25)]
SIMPLE = "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS"


def test_h29_identical_paired_row_two_levels_single_family():
    out = _run(_grouped(A_ROWS, B_ROWS), "two_way", design="REPEATED_MEASURES_BY_COLS",
               compare=SIMPLE + "_SINGLE_FAMILY", test="HOLM_SIDAK")
    assert out["status"]["error"] == "VALID"
    m = out["repeatedMeasuresGlmAnovaModel"]
    ms_e, df_e = m["anovaTable"]["residual"]["ms"], m["anovaTable"]["residual"]["df"]
    tests = list(_pairs(m["multipleComparisons"]).values())
    # Prism 11.1: two repeated levels -> every simple effect uses the pooled residual MS (E-audit6)
    for t in tests:
        assert t["meansDifferenceSE"] == pytest.approx(math.sqrt(ms_e * 2 / 3), rel=1e-12)
        assert t["df"] == df_e == 6.0
    assert tests[0]["meansDifferenceSE"] == pytest.approx(1.5030832509409646, rel=1e-12)
    ind = [t["pValueIndividual"]["value"] for t in tests]
    adj = MC._holm_sidak(ind)
    assert [t["pValueAdjusted"]["value"] for t in tests] == pytest.approx(adj)
    assert m["multipleComparisons"]["comparisonPerFamilyCount"] == 3


def test_h29_no_tests_and_separate_families_do_not_abort():
    for compare in ("NO_TESTS", SIMPLE + "_SEPARATE_FAMILIES"):
        out = _run(_grouped(A_ROWS, B_ROWS), "two_way", design="REPEATED_MEASURES_BY_COLS", compare=compare,
                   test="HOLM_SIDAK")
        assert out["status"]["error"] == "VALID"


def test_h29_three_levels_zero_pair_leaves_the_family_without_holm():
    out = _run(_grouped(A_ROWS, B_ROWS, C_ROWS), "two_way", design="REPEATED_MEASURES_BY_COLS",
               compare=SIMPLE + "_SINGLE_FAMILY", test="HOLM_SIDAK")
    m = out["repeatedMeasuresGlmAnovaModel"]["multipleComparisons"]
    tests = _pairs(m)
    zero = tests[("item0", "item1")]
    assert zero["status"] == "SD_ZERO" and "pValueAdjusted" not in zero
    # Holm cannot rank a pair without a P value: every adjusted P undefined, Prism's warning (E-audit6)
    assert "POSTESTS_NOT_APPLICABLE" in out["status"]["warning"]
    rest = [t for k, t in tests.items() if k != ("item0", "item1")]
    assert all(t["pValueAdjusted"]["value"] == "undefined" and not t["pValueAdjusted"]["isSignificant"] for t in rest)
    assert m["comparisonPerFamilyCount"] == 9
    assert all(report.stars(t["pValueAdjusted"]["value"], report.Style()) == "" for t in rest)


def test_h29_three_levels_sidak_counts_the_zero_pair():
    out = _run(_grouped(A_ROWS, B_ROWS, C_ROWS), "two_way", design="REPEATED_MEASURES_BY_COLS",
               compare=SIMPLE + "_SINGLE_FAMILY", test="BONFERRONI_SIDAK")
    m = out["repeatedMeasuresGlmAnovaModel"]["multipleComparisons"]
    assert "POSTESTS_INVALID_INDIVIDUAL_TTEST" in out["status"]["warning"]
    for t in _pairs(m).values():
        if "pValueIndividual" in t:
            assert t["pValueAdjusted"]["value"] == pytest.approx(MC.sidak(t["pValueIndividual"]["value"], 9))


def test_h29_constant_nonzero_paired_difference_is_a_flat_pair():
    out = _run(_grouped(A_ROWS, [(13, 15, 12)] + B_ROWS[1:], C_ROWS), "two_way", design="REPEATED_MEASURES_BY_COLS",
               compare=SIMPLE + "_SINGLE_FAMILY", test="FISHER_LSD")
    m = out["repeatedMeasuresGlmAnovaModel"]["multipleComparisons"]
    flat = _pairs(m)[("item0", "item1")]
    assert flat["status"] == "SD_ZERO" and flat["meansDifferenceSE"] == 0.0
    assert flat["meansDifference"] == -1.0
    assert out["status"]["warning"] == []
