"""Deming (model II) linear regression (DEMING_REGRESSION), as Prism 11.1
reports it (E-stats8, Prism's own results): per data set the Deming slope
and intercept for the ratio of the Y and X error SDs (EQUAL_SD: 1), their
SEs by the jackknife (leaving out each point), t-based CIs on n - 2 df, the
X-intercept, and - as Prism - the test of a non-zero slope and the goodness
of fit from ordinary least squares (F of the correlation, residual SS and
Sy.x)."""

from __future__ import annotations

import math

import numpy as np

from ._scipy import stats
from .numeric import finite, reference

U = "undefined"


def _fit(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, float]:
    """Deming slope and intercept. The sums are formed after subtracting a value of the data (a large
    common offset of X or Y stays out of their rounding), and the slope's root is taken in the form
    without cancellation: with S = sqrt(d^2 + 4 lam Sxy^2), d = Syy - lam Sxx, the slope is
    (d + S) / (2 Sxy) = 2 lam Sxy / (S - d). Uncorrelated X and Y (Sxy = 0) give a slope of 0 when X
    varies more (d < 0), and an infinite (vertical) slope otherwise (nan when d = 0 too)."""
    rx, ry = reference(x), reference(y)
    xc, yc = x - rx, y - ry
    mx, my = xc.mean(), yc.mean()
    sxx, syy, sxy = ((xc - mx) ** 2).sum(), ((yc - my) ** 2).sum(), ((xc - mx) * (yc - my)).sum()
    d = syy - lam * sxx
    root = math.sqrt(d * d + 4 * lam * sxy * sxy)
    if d <= 0:
        b = 2 * lam * sxy / (root - d) if root - d > 0 else math.nan
    else:
        b = (d + root) / (2 * sxy) if sxy != 0 else math.inf
    return float(b), float(ry + my - b * (rx + mx)) if math.isfinite(b) else math.nan


def _p(v: float, alpha: float = 0.05) -> dict:
    return {"value": float(v), "level": alpha, "isSignificant": bool(v < alpha), "state": "P_VALUE_EQUAL"}


def _fmt(v: float) -> str:
    return f"{v:.4g}"


def deming(params: dict, x: list, columns: list, titles: list[str]) -> dict:
    model = params.get("model", {})
    if model.get("sdType", "EQUAL_SD") != "EQUAL_SD" and not (float(model.get("xSD", 1.0)) > 0 and float(model.get("ySD", 1.0)) > 0):
        raise ValueError("Deming regression: the SDs of X and Y must be positive")
    lam = 1.0 if model.get("sdType", "EQUAL_SD") == "EQUAL_SD" else \
        (float(model.get("ySD", 1.0)) / float(model.get("xSD", 1.0))) ** 2
    level = 95.0
    models, lines, warn = {}, {}, []
    individual = (params.get("data") or {}).get("handleReplicatesAs", "INDIVIDUAL") == "INDIVIDUAL"
    replicated = any(c and isinstance(c[0], (list, tuple)) and len(c) > 1 for c in columns)
    for j, col in enumerate(columns):
        subs = col if col and isinstance(col[0], (list, tuple)) else [col]  # [subcolumn][row] or one column
        if individual or len(subs) == 1:  # every replicate is a point
            pts = [(float(a), float(b)) for sub in subs for a, b in zip(x or [], sub, strict=False)
                   if a is not None and b is not None and math.isfinite(a) and math.isfinite(b)]
            pts.sort(key=lambda p: p[0])
        else:  # the mean of each row
            pts = []
            for r, a in enumerate(x or []):
                vals = [s[r] for s in subs if r < len(s) and s[r] is not None and math.isfinite(s[r])]
                if a is not None and math.isfinite(a) and vals:
                    pts.append((float(a), float(np.mean(vals))))
        xs, ys = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        n = len(xs)
        if n == 0:  # an empty data set is not analysed (as in the other analyses)
            continue
        if n < 3 or np.ptp(xs) == 0 or np.ptp(ys) == 0:
            raise ValueError(f"Deming regression of {titles[j]}: needs at least three points whose X and Y both vary")
        # Prism counts the table's rows up to this data set's last value
        last = max((i for sub in subs for i, v in enumerate(sub) if v is not None), default=-1)
        rows = sum(1 for v in (x or [])[:last + 1] if v is not None)
        slots = rows * (len(subs) if individual else 1)  # Prism: X values = the point slots
        b, a = _fit(xs, ys, lam)
        df = n - 2
        tc = stats.t.ppf(1 - (1 - level / 100) / 2, df)
        # the least-squares statistics from centred sums (no rounding of a large X or Y offset)
        xc, yc = xs - reference(xs), ys - reference(ys)
        xc, yc = xc - xc.mean(), yc - yc.mean()
        sxx, syy, sxy = float(xc @ xc), float(yc @ yc), float(xc @ yc)
        r2 = sxy * sxy / (sxx * syy)
        ss = max(syy - sxy * sxy / sxx, 0.0)
        gof = {"df": float(df), "lfv": ss, "r2": r2, "syx": math.sqrt(ss / df)}
        none = {"lower": U, "upper": U, "level": level}
        if not finite(b):
            # X and Y uncorrelated with Y varying more: the line is vertical, at the mean X (Prism 11.1 calls
            # it VERTICAL_LINE, E-audit6, but stores X = -1, a sentinel; the least-squares fit is kept)
            if not math.isinf(b):
                raise ValueError(f"Deming regression of {titles[j]}: X and Y are uncorrelated and vary equally "
                                 "(relative to the SD ratio), so no line is better than another")
            xm = float(np.mean(xs))
            model_v = {"status": "VERTICAL_LINE", "equation": f"X = {xm:#.4g}", "parameters": {
                "Slope": {"estimate": U, "se": U, "ci": dict(none), "significanceTest": {"status": "INVALID"}},
                "Y-intercept": {"estimate": U, "se": U, "ci": dict(none)},
                "X-intercept": {"estimate": xm, "se": U, "ci": dict(none)}}, "goodnessOfFit": gof}
        elif ss <= 1e-24 * syy:
            # every point on one line: the line without SEs, intervals or test (Prism 11.1: PERFECT_FIT)
            model_v = {"status": "PERFECT_FIT", "equation": f"Y = {_fmt(b)}*X {'+' if a >= 0 else '-'} {_fmt(abs(a))}",
                       "parameters": {
                           "Slope": {"estimate": b, "se": U, "ci": dict(none), "significanceTest": {"status": "INVALID"}},
                           "Y-intercept": {"estimate": a, "se": U, "ci": dict(none)},
                           "X-intercept": {"estimate": -a / b if b != 0 else U, "se": U, "ci": dict(none)}},
                       "goodnessOfFit": {**gof, "lfv": 0.0, "r2": 1.0, "syx": 0.0}}
        else:
            jk = [_fit(np.delete(xs, i), np.delete(ys, i), lam) for i in range(n)]
            if all(finite(v) for w in jk for v in w):
                se = [math.sqrt((n - 1) / n * sum((v[k] - np.mean([w[k] for w in jk])) ** 2 for v in jk))
                      for k in (0, 1)]
            else:  # a point whose omission leaves no finite slope: no jackknife SE
                se = [U, U]
            test = {"status": "VALID", "f": r2 / (1 - r2) * df, "dfNumerator": 1.0, "dfDenominator": float(df),
                    "pValue": _p(stats.f.sf(r2 / (1 - r2) * df, 1, df))}

            def ci(v, e, tc=tc, none=none):
                return {"lower": v - tc * e, "upper": v + tc * e, "level": level} if finite(e) else dict(none)
            sign = "+" if a >= 0 else "-"
            model_v = {"status": "COMPLETED", "equation": f"Y = {_fmt(b)}*X {sign} {_fmt(abs(a))}", "parameters": {
                "Slope": {"estimate": b, "se": se[0], "ci": ci(b, se[0]), "significanceTest": test},
                "Y-intercept": {"estimate": a, "se": se[1], "ci": ci(a, se[1])},
                # a slope of 0 never meets Y = 0 (as linear regression: E-audit5)
                "X-intercept": {"estimate": -a / b if b != 0 else U, "se": U, "ci": dict(none)}},
                "goodnessOfFit": gof}
        models[f"col{j}"] = {"id": {"col": {"idx": j, "title": titles[j]}}, "value": {
            "model": model_v,
            "dataSummary": {"xValues": slots, "yReplicates": len(subs) if individual else 1, "pointsAnalyzed": n,
                            "pointsSkipped": slots - n}}}
        lo, hi = float(xs.min()), float(xs.max())
        if finite(b):  # (a vertical line has no Y for the line table)
            lines[titles[j]] = (lo, hi, b, a)
    # Prism's line: one X series across all the data (200 segments for more than one data set of single
    # Y values, else 100); each line is blank outside its own X range
    seg = 200 if len(lines) > 1 and not replicated else 100
    rows = []
    if lines:
        x0 = min(v[0] for v in lines.values())
        x1 = max(v[1] for v in lines.values())
        step = (x1 - x0) / seg
        eps = abs(step) * 1e-9
        for k in range(seg + 1):
            xv = x0 + k * step
            rows.append([xv, *((a + b * xv) if lo - eps <= xv <= hi + eps else None
                                for lo, hi, b, a in lines.values())])
    return {"status": {"error": "VALID", "warning": warn}, "models": models,
            "_tables": {"Line": {"columns": ["X", *titles], "rows": rows, "row_titles": None}}}
