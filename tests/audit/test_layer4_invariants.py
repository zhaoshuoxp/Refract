"""Layer 4 - statistical invariants. Each check compares estimates, statuses and decisions, not
only whether a threshold was crossed.

* integer shifts (was shift_check.py): 400 integer pairs at offsets 0, 1e12, 1e13, 1e14 - unpaired
  t against SciPy on the unshifted data, Spearman sign, no false perfect fit, and (stricter than
  the original, which skipped it) no exception from the regression.
* finer shifts (was stress.py; H12): 500 matrices of 1/64 units x 8 methods shifted by 1e14,
  every shift exactly reversible; status, decision at alpha 0.05 and P (abs 1e-7) must agree.
  4,000 comparisons; full run only. They fail until the H12 fixes land.
* mixed REML (H13): the first 40 stress designs and the seed-812 search (200 designs), drift
  bound abs 1e-6 on P and identical decisions; full run only.
* valid row and group permutations, reversible unit changes (powers of two, so exact) and subject
  baselines of moderate size: estimates, statuses and decisions unchanged (or scaled as the model
  says).
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest
from scipy import stats

from refract.stats import one_way, two_sample, xy_basic

from .support import (
    STRESS_METHODS,
    compare_leaves,
    evaluate,
    is_domain_refusal,
    leaves,
    rem,
    run,
    table,
)

ALPHA = 0.05
STRESS_SHIFT = 10**14
STRESS_P_BOUND = 1e-7  # the documented drift bound (same as test_h12_shift)
MIXED_P_BOUND = 1e-6  # (same as test_h13_mixed)


# ----------------------------------------------------------------- integer shifts
@pytest.mark.parametrize("shift", [0, 10**12, 10**13, 10**14])
def test_integer_shift(shift):
    rng = np.random.default_rng(90827)
    samples = rng.integers(-15, 16, (400, 2, 8))
    problems = []
    for n, (a, b) in enumerate(samples):
        expected = stats.ttest_ind(a, b).pvalue
        v = two_sample.unpaired_t(a + shift, b + shift)["unpairedTTestModel"]["unpairedTTest"]
        if v["status"] != "VALID":
            problems.append((n, "unavailable", v["status"]))
        else:
            actual = v["pValue"]["value"]
            if abs(expected - actual) > 1e-9:
                problems.append((n, "changed_p", expected, actual))
            if (actual < ALPHA) != (expected < ALPHA):
                problems.append((n, "decision", expected, actual))
        x = np.arange(len(a))
        ref = stats.spearmanr(x, a).statistic
        observed = xy_basic.spearman(x + shift, a)["r"]
        if ref * observed < 0:
            problems.append((n, "reversed_ranks", ref, observed))
        if abs(stats.linregress(x, a).rvalue) < 0.999:
            try:
                fit = xy_basic.linear_regression({}, x, [[list(a + shift)]], ["Y"])
            except Exception as exc:  # noqa: BLE001 - reported
                problems.append((n, "regression_exception", f"{type(exc).__name__}: {exc}"))
                continue
            if fit["models"]["col0"]["value"]["model"]["status"] == "PERFECT_FIT":
                problems.append((n, "false_perfect"))
    assert not problems, f"{len(problems)} problems at shift {shift}: {problems[:5]}"


# ----------------------------------------------------------------- finer shifts (H12)
@functools.cache
def stress_matrices():
    rng = np.random.default_rng(20261215)
    out = []
    for _ in range(500):
        y = rng.integers(-6, 7, (3, 10))
        y[0] += 2
        out.append(y)
    return out


@functools.cache
def stress_results():
    """(unshifted, shifted) P values of all eight methods per matrix, computed once for the 8 tests."""
    out = []
    for y in stress_matrices():
        v = y / 64
        np.testing.assert_array_equal(v + STRESS_SHIFT - STRESS_SHIFT, v)
        out.append((dict(evaluate(v, 0)), dict(evaluate(v + STRESS_SHIFT, STRESS_SHIFT))))
    return out


@pytest.mark.full
@pytest.mark.parametrize("method", STRESS_METHODS)
def test_stress_shift(method):
    flips, drift, bad = [], [], []
    for i, (p0, p1) in enumerate(stress_results()):
        p, q = p0[method], p1[method]
        if math.isfinite(p) != math.isfinite(q):
            bad.append((i, p, q))
            continue
        if not math.isfinite(p):
            continue
        if (p < ALPHA) != (q < ALPHA):
            flips.append((i, p, q))
        if abs(p - q) > STRESS_P_BOUND:
            drift.append((i, p, q))
    assert not (flips or drift or bad), (
        f"{method}: {len(flips)} decision flips, {len(drift)} drifts > {STRESS_P_BOUND}, "
        f"{len(bad)} status changes out of 500; first flip {flips[:1]}, drift {drift[:1]}, status {bad[:1]}; "
        f"reproduce: matrix index i of numpy default_rng(20261215), integers(-6, 7, (3, 10)), row 0 + 2, / 64"
    )


def _mixed_pair(y):
    out = []
    for shift in (0, STRESS_SHIFT):
        try:
            out.append(("value", rem(y, shift)))
        except Exception as exc:  # noqa: BLE001 - classified
            out.append(("refused" if is_domain_refusal(exc) else "crash", f"{type(exc).__name__}: {exc}"))
    return out


@pytest.mark.full
def test_mixed_first_40_designs():
    problems = []
    for i, y in enumerate(stress_matrices()[:40]):
        (ka, a), (kb, b) = _mixed_pair(y)
        if "crash" in (ka, kb) or ka != kb:
            problems.append((i, ka, a, kb, b))
        elif ka == "value" and ((a < ALPHA) != (b < ALPHA) or abs(a - b) > MIXED_P_BOUND):
            problems.append((i, a, b))
    assert not problems, f"{len(problems)} of 40 mixed designs changed: {problems[:5]}"


@pytest.mark.full
def test_mixed_seed_812_search():
    rng = np.random.default_rng(812)
    problems = []
    for i in range(200):
        y = rng.integers(-6, 7, (3, 6))
        y[0] += 4
        (ka, a), (kb, b) = _mixed_pair(y)
        if "crash" in (ka, kb) or ka != kb:
            problems.append((i, ka, a, kb, b, y.tolist()))
        elif ka == "value" and ((a < ALPHA) != (b < ALPHA) or abs(a - b) > MIXED_P_BOUND):
            problems.append((i, a, b, y.tolist()))
    assert not problems, f"{len(problems)} of 200 seed-812 designs changed: {problems[:3]}"


# ----------------------------------------------------------------- permutations
def _strip_order(lv: dict) -> dict:
    """Leaves that do not depend on the row order of the input (result tables are listed by row)."""
    return {p: v for p, v in lv.items() if "/_tables" not in p and "/rank" not in p}


ROW_INVARIANT = [
    ("column_stats", {}, "column"),
    ("t_test", {}, "column"),
    ("t_test", {"design": "MANN_WHITNEY_TEST"}, "column"),
    ("one_way", {}, "column"),
    ("one_way", {"design": "KRUSKAL_WALLIS_TEST"}, "column"),
    ("one_sample", {}, "column"),
    ("normality", {}, "column"),
    ("correlation", {}, "xy"),
    ("linear", {}, "xy"),
    ("mv_linear", {"y": 0}, "multivariable"),
    ("mv_logistic", {"y": 2}, "multivariable"),
]


def _data(seed):
    rng = np.random.default_rng(seed)
    a, b, c = np.round(rng.normal(size=(3, 14)) * 4, 2)
    return a, b + 1, c


@pytest.mark.parametrize("key,opts,kind", ROW_INVARIANT, ids=[f"{k}-{i}" for i, (k, _, _) in enumerate(ROW_INVARIANT)])
def test_row_permutation(key, opts, kind):
    a, b, c = _data(41)
    order = np.random.default_rng(7).permutation(len(a))

    def build(o):
        if kind == "xy":
            return table(a[o], b[o], x=c[o])
        if kind == "multivariable":
            u = (c > 0).astype(int)
            return table(a[o], b[o], u[o], kind=kind)
        if key == "t_test":
            return table(a[o], b[o])
        return table(a[o], b[o], c[o])

    ref = _strip_order(leaves(run(build(np.arange(len(a))), key, **opts)))
    got = _strip_order(leaves(run(build(order), key, **opts)))
    diffs = compare_leaves(ref, got, rel=1e-8, abs_=1e-10)
    # medians/quartiles and fitted estimates are order-free; only the per-row listings are not
    assert not diffs, diffs[:10]


@pytest.mark.parametrize("design", ["ORDINARY_ANOVA", "BROWN_FORSYTHE_ANOVA", "KRUSKAL_WALLIS_TEST"])
def test_group_permutation_one_way(design):
    a, b, c = _data(43)

    def table_stats(cols):
        out = run(table(*cols), "one_way", design=design)
        model = next(v for k, v in out.items() if k.endswith("Model"))
        model = {k: v for k, v in model.items() if k not in ("multipleComparisons", "dataSummary", "columnStatistics")}
        return out["status"], leaves(model)

    s0, ref = table_stats([a, b, c])
    for perm in ([c, a, b], [b, c, a], [c, b, a]):
        s1, got = table_stats(perm)
        assert s1 == s0
        assert not compare_leaves(ref, got, rel=1e-9), compare_leaves(ref, got)[:5]


def test_group_swap_t_test():
    a, b, _ = _data(44)
    m1 = run(table(a, b), "t_test")["unpairedTTestModel"]["unpairedTTest"]
    m2 = run(table(b, a), "t_test")["unpairedTTestModel"]["unpairedTTest"]
    assert m1["status"] == m2["status"] == "VALID"
    assert m1["pValue"]["value"] == pytest.approx(m2["pValue"]["value"], rel=1e-12)
    assert m1["pValue"]["isSignificant"] == m2["pValue"]["isSignificant"]
    assert abs(m1["t"]) == pytest.approx(abs(m2["t"]), rel=1e-12)


def test_group_permutation_survival():
    rng = np.random.default_rng(45)
    times = rng.integers(1, 20, 30)
    event = rng.binomial(1, 0.7, 30)
    g = rng.integers(0, 3, 30)

    def chi(order):
        cols = [[e if gi == j else None for e, gi in zip(event, g, strict=True)] for j in order]
        t = table(*cols, x=times)
        t.kind = "survival"
        out = run(t, "survival")
        return out["curveComparison"]["logrankMantelCoxTest"]

    ref = chi([0, 1, 2])
    for order in ([2, 0, 1], [1, 2, 0]):
        got = chi(order)
        assert got["chiSquared"] == pytest.approx(ref["chiSquared"], rel=1e-10)
        assert got["pValue"]["isSignificant"] == ref["pValue"]["isSignificant"]


# ----------------------------------------------------------------- unit changes
SCALE = 1024.0  # a power of two: multiplying and dividing back is exact


def test_unit_change_is_reversible():
    a, b, c = _data(46)
    for v in (a, b, c):
        np.testing.assert_array_equal(v * SCALE / SCALE, v)


@pytest.mark.parametrize("key,opts", [("t_test", {}), ("one_way", {}), ("one_sample", {"mu": 0.0}), ("normality", {})])
def test_unit_change_column_tests(key, opts):
    cols = _data(47)[: 2 if key == "t_test" else 3]
    ref = leaves(run(table(*cols), key, **opts))
    got = leaves(run(table(*[v * SCALE for v in cols]), key, **opts))
    pvals = {p: v for p, v in ref.items() if "pValue" in p or "isSignificant" in p or p.endswith("status")}
    for p, v in pvals.items():
        w = got[p]
        if isinstance(v, float):
            assert w == pytest.approx(v, rel=1e-9, abs=1e-14), p
        else:
            assert w == v, p
    for stat in ("/t", "/F", "/f", "/w"):
        for p, v in ref.items():
            if p.endswith(stat) and isinstance(v, float) and math.isfinite(v):
                assert got[p] == pytest.approx(v, rel=1e-9), p


def test_unit_change_regression():
    a, b, _ = _data(48)
    base = run(table(b, x=a), "linear")["models"]["col0"]["value"]["model"]
    scaled = run(table(b * SCALE, x=a / SCALE), "linear")["models"]["col0"]["value"]["model"]
    s0, s1 = base["parameters"]["Slope"], scaled["parameters"]["Slope"]
    assert s1["estimate"] == pytest.approx(s0["estimate"] * SCALE * SCALE, rel=1e-10)
    assert base["parameters"]["Y-intercept"]["estimate"] * SCALE == pytest.approx(
        scaled["parameters"]["Y-intercept"]["estimate"], rel=1e-10
    )
    assert base["goodnessOfFit"]["r2"] == pytest.approx(scaled["goodnessOfFit"]["r2"], rel=1e-10)
    assert s0["significanceTest"]["pValue"]["value"] == pytest.approx(
        s1["significanceTest"]["pValue"]["value"], rel=1e-9
    )
    assert base["status"] == scaled["status"]
    r0 = xy_basic.pearson(a, b)["r"]
    assert xy_basic.pearson(a * SCALE, b / SCALE)["r"] == pytest.approx(r0, rel=1e-12)


def test_unit_change_logistic():
    a, _, c = _data(49)
    u = (c + 0.5 * a > 0).astype(int)

    def slope(x):
        return run(table(u, x=x), "logistic")["models"]["col0"]["value"]["model"]["parameters"]["β1"]["estimate"]

    assert slope(a * SCALE) * SCALE == pytest.approx(slope(a), rel=1e-6)


# ----------------------------------------------------------------- subject baselines
BASELINE = 2.0**10  # moderate, exactly representable; the 1e8 baseline is finding H14


def test_subject_baseline_repeated_measures():
    rng = np.random.default_rng(50)
    y = np.round(rng.normal(size=(3, 8)) * 4, 1)
    y[1] += 2

    def anova(z):
        m = one_way.repeated_measures(z)["repeatedMeasuresGlmAnovaModel"]["anovaTable"]
        return m["colFactor"]["fTest"], m["residual"]["ss"]

    (f0, ss0) = anova(y)
    (f1, ss1) = anova(y + np.arange(8) * BASELINE)
    assert f1["f"] == pytest.approx(f0["f"], rel=1e-9)
    assert ss1 == pytest.approx(ss0, rel=1e-9)
    assert f1["pValue"]["value"] == pytest.approx(f0["pValue"]["value"], rel=1e-9)
    assert f1["pValue"]["isSignificant"] == f0["pValue"]["isSignificant"]


def test_subject_baseline_paired_and_friedman():
    rng = np.random.default_rng(51)
    y = np.round(rng.normal(size=(3, 10)) * 4, 1)
    y[2] += 1.5
    base = np.arange(10) * BASELINE
    p0 = two_sample.paired_t(y[0], y[2])["pairedTTestModel"]["pairedTTest"]
    p1 = two_sample.paired_t(y[0] + base, y[2] + base)["pairedTTestModel"]["pairedTTest"]
    assert p1["status"] == p0["status"] == "VALID"
    assert p1["pValue"]["value"] == pytest.approx(p0["pValue"]["value"], rel=1e-9)
    assert p1["pValue"]["isSignificant"] == p0["pValue"]["isSignificant"]

    def friedman(z):
        out = run(table(*z), "one_way", design="FRIEDMAN_TEST")
        return out["friedmanTestModel"]["friedmanTest"]

    f0, f1 = friedman(y), friedman(y + base)
    assert f1["status"] == f0["status"]
    assert f1["pValue"]["value"] == pytest.approx(f0["pValue"]["value"], rel=1e-12)


def test_r02_response_shift_preserves_full_and_reduced_models():
    rng = np.random.default_rng(812)
    x = np.arange(8)
    for y in [np.array([-2, -2, -2, 1, 2, 1, 5, 4]) / 64, *rng.integers(-5, 6, (100, 8)) / 64]:
        ref = stats.linregress(x, y)
        for offset in (0, STRESS_SHIFT):
            assert np.array_equal((y + offset) - offset, y)
            fitted = run(table(y + offset, x, kind="multivariable"), "mv_linear", y=0)["models"]["Model 1"]
            slope = fitted["model"]["parameters"]["β1"]
            assert slope["estimate"] == pytest.approx(ref.slope, abs=1e-14)
            assert fitted["goodnessOfFit"]["r2"] == pytest.approx(ref.rvalue ** 2, abs=1e-13)
            test = slope["significanceTest"]
            anova = fitted["anovaTable"]
            for term in (anova["regression"], anova["componentList"]["B"]):
                f = term["fStatistic"]
                assert f["f"] == pytest.approx(test["statistic"] ** 2, abs=1e-12)
                assert f["pValue"]["value"] == pytest.approx(ref.pvalue, abs=1e-12)
                assert f["pValue"]["isSignificant"] == bool(ref.pvalue < ALPHA)


@pytest.mark.parametrize("offset", [0, 10**9, -10**9, 10**14])
def test_r10_rout_finds_same_observation(offset):
    from refract.stats.outliers import rout

    values = [v + offset for v in [1, 2, 3, 4, 5, 100]]
    assert rout(values, 1) == [5]
    assert run(table(values), "outliers")["summary"]["totalOutlierCount"] == 1
