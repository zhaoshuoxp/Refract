"""What Prism reports beside a nonlinear fit when its diagnostics ask for it: normality of the
residuals, runs, replicates and homoscedasticity tests, each parameter's dependency and Hougaard's
skewness, and the flagging of an uncertain fit. Every formula was checked against Prism 11.1 with
synthetic data (docs/format/findings.md, weighting and diagnostics of the curve fits)."""

from __future__ import annotations

import math

import numpy as np

from . import normality as NT
from ._scipy import stats
from .two_sample import _spearman_exact_distribution
from .xy_basic import _p, runs_test, spearman

NORMALITY = (("normalityTestDP", *NT.TESTS[0][1:]), ("normalityTestAD", *NT.TESTS[1][1:]),
             ("normalityTestSW", *NT.TESTS[2][1:]), ("normalityTestKS", *NT.TESTS[3][1:]))


def alpha_of(params: dict) -> float:
    return float((params.get("diagnostics") or {}).get("alpha", 0.05) or 0.05)


def dependency(j: np.ndarray, cov_u: np.ndarray) -> np.ndarray:
    """1 - 1 / (C_ii (J'J)_ii): 0 when the other parameters do not matter, near 1 when they can
    compensate for this one."""
    with np.errstate(divide="ignore", invalid="ignore"):
        d = 1 - 1 / (np.diag(cov_u) * (j * j).sum(axis=0))
    return np.where(np.isfinite(d), np.clip(d, 0.0, 1.0), np.nan)


def skewness(fit, q: np.ndarray, j: np.ndarray, cov_u: np.ndarray, s2: float) -> np.ndarray:
    """Hougaard's skewness of each free parameter (weights held at the best-fit curve)."""
    k = len(q)
    h3 = np.empty((len(fit.xs), k, k))
    for b, h in enumerate(fit.steps(q, 1e-5)):
        up, dn = q.copy(), q.copy()
        up[b] += h
        dn[b] -= h
        h3[:, :, b] = (fit.jacobian(up) - fit.jacobian(dn)) / (2 * h)
    h3 = (h3 + h3.transpose(0, 2, 1)) / 2
    if fit.weights is not None:  # the curvature counts an entered mean once, whatever its N (verified)
        h3 = h3 / np.sqrt(fit.weights.count)[:, None, None]
    w = np.einsum("mj,mkl->jkl", j, h3)
    w = w + w.transpose(1, 0, 2) + w.transpose(2, 0, 1)
    out = np.full(k, np.nan)
    for i in range(k):
        v = s2 * cov_u[i, i]
        if v > 0:
            out[i] = -s2 * s2 * np.einsum("j,k,l,jkl", cov_u[i], cov_u[i], cov_u[i], w) / v ** 1.5
    return out


def normality_tests(diag: dict, r: np.ndarray, alpha: float) -> dict:
    out = {}
    for flag, name, test, least in NORMALITY:
        if not diag.get(flag):
            continue
        if len(r) < least:
            out[name] = {"status": "TOO_FEW_POINTS"}
        elif np.ptp(r) == 0:
            out[name] = {"status": "INVALID"}
        else:
            out[name] = test(r, alpha)
    return out


def no_scatter(diag: dict) -> dict:
    """The tests of the residuals of a curve through every point: asked for, and with nothing to test."""
    out: dict = {}
    tests = {name: {"status": "INVALID"} for flag, name, _, _ in NORMALITY if diag.get(flag)}
    if tests:
        out["normalityTests"] = tests
    if diag.get("runsTest"):
        out["runsTest"] = {"status": "INVALID", "pointsAboveCount": 0, "pointsBelowCount": 0, "runsCount": 0}
    for key in ("replicatesTest", "homoscedasticityTest"):
        if diag.get(key):
            out[key] = {"status": "INVALID"}
    return out


def homoscedasticity(r: np.ndarray, fitted: np.ndarray, alpha: float) -> dict:
    """Spearman's correlation of the residuals' size with the fitted Y, one-tailed: the chance of a
    correlation at least this far on the side observed (exact up to 17 points, as spearman)."""
    a = np.abs(r)
    if len(a) and a.max() > 0:  # residuals of one size and either sign differ by rounding: a tie (verified)
        order = np.argsort(a)
        a[order] = np.cumsum(np.diff(a[order], prepend=-1.0) > 1e-11 * a.max())
    try:
        t = spearman(a.tolist(), fitted.tolist())
    except ValueError:
        return {"status": "INVALID"}
    p = t["pValue"]["value"] / 2
    if len(a) <= 17:
        ra, rb = stats.rankdata(a), stats.rankdata(fitted)
        dist, scale = _spearman_exact_distribution(ra, rb)
        s = round(float(((ra - rb) ** 2).sum()) * scale)
        p = float(min(1.0, dist[:s + 1].sum() if t["r"] >= 0 else dist[s:].sum()))  # a small sum: a positive correlation
    return {"status": "VALID", "r": t["r"], "pValue": _p(p, alpha), "pValueExact": _p(p, alpha)}


def on_curve(r: np.ndarray, scale: float) -> np.ndarray:
    """The residuals with those that are only rounding set to 0 (a point on the curve is on neither side)."""
    r = np.array(r, float)
    r[np.abs(r) <= 1e-9 * scale] = 0.0
    return r


def replicates_test(xs, ys, fitted, k: int, alpha: float, w=None, count=None, within=None) -> dict:
    """The replicates (lack-of-fit) test: scatter of the replicates about their means against the scatter
    of those means about the curve. w: each point's weight; count and within: a table of entered means,
    each row's N and weighted sum of squares about its mean."""
    n = len(xs)
    w = np.ones(n) if w is None else np.asarray(w, float)
    count = np.ones(n) if count is None else np.asarray(count, float)
    ss_pure = 0.0 if within is None else float(np.sum(within))
    ss_res = float((w * (ys - fitted) ** 2).sum()) + ss_pure
    groups: dict[float, list[int]] = {}
    for i, x in enumerate(np.asarray(xs, float).tolist()):
        groups.setdefault(x, []).append(i)
    for g in map(np.array, groups.values()):
        if len(g) > 1:
            d = ys[g] - ys[g[0]]  # centred on a value of the group: a large baseline stays out
            m = float((w[g] * d).sum() / w[g].sum())
            ss_pure += float((w[g] * (d - m) ** 2).sum())
    df_pure = float(count.sum()) - len(groups)
    df_lof = len(groups) - k
    if df_pure <= 0:
        return {"status": "INVALID"}
    if df_lof <= 0 or ss_pure <= 0:
        return {"status": "NOT_ENOUGH_DATA"}
    ms_pure, ms_lof = ss_pure / df_pure, max(ss_res - ss_pure, 0.0) / df_lof
    f = ms_lof / ms_pure
    return {"status": "VALID", "sdReplicates": math.sqrt(ms_pure), "sdLackOfFit": math.sqrt(ms_lof),
            "f": f, "dfNumerator": float(df_lof), "dfDenominator": float(df_pure),
            "pValue": _p(float(stats.f.sf(f, df_lof, df_pure)), alpha)}


def runs(diag: dict, xs, r, alpha: float, warn: list) -> dict | None:
    if not diag.get("runsTest"):
        return None
    out = runs_test(np.asarray(xs, float), r, alpha)
    if out["status"] == "SAMPLE_HAS_REPLICATES" and "RUNS_TEST_EQUAL_X" not in warn:
        warn.append("RUNS_TEST_EQUAL_X")
    return out


def flagged(params: dict, value: dict, n_points: float, outliers: int | None) -> bool:
    """Whether the analysis's flagging rules call this fit uncertain (Prism's model status UNCERTAIN)."""
    fl = params.get("flagging") or {}

    def on(key):
        f = fl.get(key) or {}
        return f.get("threshold") if f.get("enabled") and isinstance(f.get("threshold"), (int, float)) else None

    def whole(v):  # a layered value of a global fit: the one of all data
        return v.get("global") if isinstance(v, dict) and "global" in v else v

    gof = value.get("goodnessOfFit") or {}
    r2 = whole(gof.get("r2", gof.get("r2Weighted")))
    if on("r2") is not None and isinstance(r2, float) and r2 < on("r2"):
        return True
    if on("pointCount") is not None and n_points < on("pointCount"):
        return True
    # Prism compares the number of outliers the wrong way round (fewer than the limit is flagged); kept as it is
    if on("outliersCount") is not None and outliers is not None and outliers < on("outliersCount"):
        return True

    def ps(o):  # every P value of a test, layered or not; one only known as "> 0.1" says nothing
        if isinstance(o, dict):
            if "isSignificant" in o and isinstance(o.get("value"), float):
                if o.get("state") != "P_VALUE_GREATER":
                    yield o["value"]
            else:
                for k, v in o.items():
                    if k != "pValueExact":
                        yield from ps(v)

    # the Anderson-Darling test and the runs test do not count for these two rules
    normality = {k: v for k, v in (value.get("normalityTests") or {}).items() if k != "andersonDarlingTest"}
    if on("normalityTest") is not None and any(p < on("normalityTest") for p in ps(normality)):
        return True
    if on("curveDeviationTest") is not None and any(p < on("curveDeviationTest") for p in ps(value.get("replicatesTest"))):
        return True
    if on("parDependency") is not None:
        def deps(o):
            if isinstance(o, dict):
                if isinstance(o.get("dependency"), float):
                    yield o["dependency"]
                for v in o.values():
                    yield from deps(v)
        if any(d > on("parDependency") for d in deps(value.get("parameters"))):
            return True
    return False
