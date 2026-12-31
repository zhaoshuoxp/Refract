"""Smooth, differentiate or integrate a curve (SMOOTH_CURVE), as Prism 11.1
computes it (E-stats8, Prism's own results on even and uneven X):

  * CURVE: Savitzky-Golay smoothing over neighborCount points each side,
    by row (X spacing ignored), the window padded with the end values; the
    curve is smoothed whatever smoothing.enabled says;
  * FIRST_DERIVATIVE / SECOND_DERIVATIVE: differences between neighbours at
    their midpoints (twice), then smoothed when smoothing is enabled;
  * INTEGRAL: the trapezoidal running area from integralY0, then smoothed.

Smoothing polynomials of order 0 to 3 are the Savitzky-Golay ones. From order
4 on Prism's weights are others: those that come out of its normal equations
when the elimination leaves the upper triangle unreduced (`_weights`; found
from Prism's own values for orders 4, 5, 6 and 8, to rounding). They still
keep a constant as it is, but not a polynomial of their order."""

from __future__ import annotations

import math

import numpy as np

from ._scipy import integrate, signal


def _weights(k: int, order: int) -> np.ndarray:
    """Prism's smoothing weights of an order above 3 for the points -k..k: the normal equations of the
    polynomial solved by Crout's method with scaled row pivoting, except that the elements above the
    diagonal keep the values of the matrix instead of being reduced by the rows above them."""
    at = np.arange(-k, k + 1, dtype=float)
    a = np.array([[(at ** (i + j)).sum() for j in range(order + 1)] for i in range(order + 1)])
    n, scale, b = order + 1, 1 / np.abs(a).max(axis=1), np.eye(order + 1)[0]
    rows = np.arange(n)
    for j in range(n):
        for i in range(j, n):
            a[i, j] -= a[i, :j] @ a[:j, j]
        p = j + int(np.argmax(scale[j:] * np.abs(a[j:, j])))
        if p != j:
            a[[j, p]], rows[[j, p]] = a[[p, j]], rows[[p, j]]
            scale[p] = scale[j]
        a[j + 1:, j] /= a[j, j]
    c = b[rows]
    for i in range(n):
        c[i] -= a[i, :i] @ c[:i]
    for i in range(n - 1, -1, -1):
        c[i] = (c[i] - a[i, i + 1:] @ c[i + 1:]) / a[i, i]
    return np.vander(at, n, increasing=True) @ c


def _smooth(y: np.ndarray, k: int, order: int) -> np.ndarray:
    if order < 0:
        raise ValueError("the order of the smoothing polynomial cannot be negative")
    if len(y) == 0:
        return y.copy()
    w = 2 * k + 1  # also wider than the data: the end values pad it (as Prism)
    if order > 3:  # (odd orders equal the even one below)
        order -= order % 2
        if order > 2 * k:
            raise ValueError(f"a smoothing polynomial of order {order} needs at least {order // 2} neighbours on each side")
        return np.convolve(np.pad(y, k, mode="edge"), _weights(k, order), mode="valid")
    return signal.savgol_filter(y, w, min(order, w - 1), mode="nearest")


def _merge_equal_x(xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The points sorted by X, the ones sharing an X replaced by one point at that X with the mean of
    their Y values. Prism smooths, differentiates and integrates a curve this way (Prism 11.1, E-audit6:
    X = 1, 2, 2, 3 with Y = 1, 2, 40, 5 gives the derivative 20 and -16 at 1.5 and 2.5, the smoothed
    curve one point per X; X = 1, 3, 2, 4 is differentiated in X order), so two points at one X never
    divide by a zero step (fourth external review H31)."""
    keys, inv = np.unique(xs, return_inverse=True)
    if len(keys) == len(xs) and np.all(np.diff(xs) > 0):
        return xs, ys
    return keys, np.bincount(inv, weights=ys, minlength=len(keys)) / np.bincount(inv, minlength=len(keys))


def smooth_curve(params: dict, x: list, columns: list, titles: list[str]) -> dict:
    calc = params.get("calc", {})
    kind = calc.get("type", "CURVE")
    sm = calc.get("smoothing", {}) or {}
    k, order = int(sm.get("neighborCount", 4)), int(sm.get("polynomialOrder", 2))
    smooth = kind == "CURVE" or bool(sm.get("enabled", True))
    cols, warn = [], []
    for col in columns:
        pts = [(float(a), float(b)) for a, b in zip(x or [], col, strict=False)
               if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        if smooth and len(xs) > 2 and not np.allclose(np.diff(xs), np.diff(xs)[0], atol=1e-8 * np.ptp(xs)) and "NON_EQUAL_SPACING" not in warn:
            warn.append("NON_EQUAL_SPACING")  # (the spacing as entered: Prism warns for X = 1, 2, 2, 3)
        xs, ys = _merge_equal_x(xs, ys)
        if kind == "CURVE":
            vx, vy = xs, _smooth(ys, k, order)
        elif kind in ("FIRST_DERIVATIVE", "SECOND_DERIVATIVE"):
            vx, vy = xs, ys
            for _ in range(1 if kind == "FIRST_DERIVATIVE" else 2):
                vy = np.diff(vy) / np.diff(vx)  # (distinct increasing X: midpoints stay distinct)
                vx = (vx[1:] + vx[:-1]) / 2
            if smooth:
                vy = _smooth(vy, k, order)
        elif kind == "INTEGRAL":
            vx = xs
            area = integrate.cumulative_trapezoid(ys, xs, initial=0) if len(xs) else ys  # (an empty data set: nothing)
            vy = float(calc.get("integralY0", 0.0)) + area
            if smooth:
                vy = _smooth(vy, k, order)
        else:
            raise NotImplementedError(f"smooth type {kind}")
        cols.append(([float(v) for v in vx], [float(v) for v in vy]))
    # Prism's table: the data sets one below the other, each in its own column (E-stats8)
    rows = [[xv, *(yv if j == jj else None for jj in range(len(cols)))]
            for j, (cx, cy) in enumerate(cols) for xv, yv in zip(cx, cy, strict=True)]
    return {"status": {"error": "VALID", "warning": warn},
            "_tables": {"X Y coordinates": {"columns": ["X", *titles], "rows": rows, "row_titles": None}}}
