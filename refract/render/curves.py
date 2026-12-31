"""Fitted curves as Prism draws them.

A curve's result table holds points evenly spaced in X. On a logarithmic X
axis their first interval can span decades and would be a straight line;
Prism computes the curve anew along the axis (E-curves in
docs/format/findings.md). resample() does the same: from the equation whose
parameters give the stored points, else smoothly between them. clipped()
ends a line where it leaves the axes.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator

from ..model.document import Project
from .model import Graph, Series

WIDE = 0.02  # decades between neighbouring points from which a straight line shows
PER_DECADE = 100
MATCH = 1e-6  # of the curve's height: the equation gives the stored points
Box = tuple[float, float, float, float]


def clipped(pts: list[tuple[float, float]], boxes: list[Box]) -> list[list[tuple[float, float]]]:
    """The parts of the line through pts inside each box (left, top, right, bottom)."""
    out: list[list[tuple[float, float]]] = []
    for box in boxes:
        part: list[tuple[float, float]] = []
        for a, b in itertools.pairwise(pts):
            cut = _segment(a, b, box)
            if cut is None:
                continue
            if part and part[-1] != cut[0]:
                out.append(part)
                part = []
            part = part or [cut[0]]
            part.append(cut[1])
        if part:
            out.append(part)
    return out


def _segment(a: tuple[float, float], b: tuple[float, float], box: Box):
    """The part of a straight line inside a box (Liang-Barsky), ends that are inside unchanged."""
    if not all(map(math.isfinite, (*a, *b))):
        return None
    lo, hi = 0.0, 1.0
    d = (b[0] - a[0], b[1] - a[1])
    slack = 1e-6  # points on the edge are inside, whatever the rounding
    for k in (0, 1):
        for step, room in ((-d[k], a[k] - box[k] + slack), (d[k], box[k + 2] - a[k] + slack)):
            if step == 0:
                if room < 0:
                    return None
            elif step < 0:
                lo = max(lo, room / step)
            else:
                hi = min(hi, room / step)
    if lo > hi:
        return None
    return (a if lo == 0.0 else (a[0] + lo * d[0], a[1] + lo * d[1]),
            b if hi == 1.0 else (a[0] + hi * d[0], a[1] + hi * d[1]))


def resample(g: Graph, project: Project, curves: list[Series]) -> None:
    """On a logarithmic X axis: the curves' points evenly spaced along it."""
    import numpy as np

    if not g.x_axis.log:
        return
    fits = None
    for s in curves:
        pts = [(x, y) for x, y in zip(s.xs, s.ys, strict=False) if x is not None and y is not None and math.isfinite(y)]
        if len(pts) < 3 or any(b[0] <= a[0] for a, b in itertools.pairwise(pts)):
            continue
        xs, ys = (np.array(v, float) for v in zip(*pts, strict=True))
        first = xs[0]
        if first <= 0:  # from X = 0: from the axis's left end
            ahead = xs[xs > 0]
            if not len(ahead):
                continue
            first = g.x_axis.min if g.x_axis.min and 0 < g.x_axis.min < ahead[0] else ahead[0]
        inside = np.concatenate([[first], xs[xs > first]])
        if len(inside) < 2 or np.max(np.diff(np.log10(inside))) < WIDE:
            continue
        grid = np.geomspace(first, xs[-1], max(int(math.log10(xs[-1] / first) * PER_DECADE), 50) + 1)
        grid[0], grid[-1] = first, xs[-1]
        if fits is None:
            fits = list(_fits(project))
        new = _from_equation(fits, xs, ys, grid)
        if new is None:
            new = _between(xs, ys, grid)
        old = list(s.xs)
        for name in ("err_lo", "err_hi"):
            side = getattr(s, name)
            if any(v is not None for v in side):
                known = [(x, v) for x, v in zip(old, side, strict=False) if x is not None and v is not None]
                a, b = (np.array(v, float) for v in zip(*known, strict=True))
                setattr(s, name, [float(v) for v in _between(a, b, grid)] if len(known) > 2 else [])
        s.xs, s.ys = [float(x) for x in grid], [float(y) if math.isfinite(y) else None for y in new]


def _between(xs, ys, grid):
    from ..stats._scipy import interpolate

    return interpolate.PchipInterpolator(xs, ys)(grid)


def _fits(project: Project) -> Iterator[tuple]:
    """(model, parameter values) of each curve the project's nonlinear regressions fitted."""
    from ..stats.equation import Model

    for a in project.analyses:
        eq = (((a.parameters or {}).get("content") or {}).get("model") or {}).get("equation") or {}
        names = eq.get("parameters")
        if not names or not eq.get("definition"):
            continue
        first = next(iter((((a.parameters["content"]["model"]).get("initialValues")) or {}).values()), None) or []
        at = {((e.get("dataSet") or {}).get("col") or {}).get("idx") for e in first} if "<" in eq["definition"] else {0}
        try:  # (a definition with <A> prefixes is another curve for each data set)
            models = [Model(eq["definition"], names, d) for d in sorted(i for i in at if isinstance(i, int))]
        except (ValueError, SyntaxError):
            continue
        for found in _parameters(a.results, set(names)):
            for model in models:
                yield model, [found[n] for n in names]


def _parameters(o, names: set[str]) -> Iterator[dict[str, float]]:
    """Every set of estimates in the results: {name: ... "estimate": number ...} for all the names."""
    if isinstance(o, dict):
        p = o.get("parameters")
        if isinstance(p, dict) and names <= set(p):
            each = {n: list(_estimates(p[n])) for n in names}
            count = max(map(len, each.values()))
            for k in range(count):  # (one value for a parameter that data sets share)
                if all(len(v) in (1, count) for v in each.values()):
                    yield {n: v[k if len(v) > 1 else 0] for n, v in each.items()}
            return
        for v in o.values():
            yield from _parameters(v, names)
    elif isinstance(o, list):
        for v in o:
            yield from _parameters(v, names)


def _estimates(o) -> Iterator[float]:
    if isinstance(o, dict):
        if isinstance(o.get("estimate"), (int, float)):
            yield float(o["estimate"])
        else:
            for v in o.values():
                yield from _estimates(v)


def _from_equation(fits: list[tuple], xs, ys, grid):
    """The curve at grid by the fit that gives the stored points. The parameters are followed to them
    from the stored ones, so a curve computed again from edited data finds its own."""
    import numpy as np

    pick = np.unique(np.linspace(0, len(xs) - 1, min(len(xs), 60)).astype(int))
    x, y = xs[pick], ys[pick]
    size = max(float(np.ptp(y)), 1e-9 * float(np.max(np.abs(y))), 1e-300)

    def off(model, p) -> float:
        r = np.abs(np.asarray(model(x, p), float) - y)
        return float(np.max(r)) / size if np.all(np.isfinite(r)) else math.inf

    ranked = sorted(((off(m, p), k) for k, (m, p) in enumerate(fits)))
    for start, k in ranked[:3]:
        model, p = fits[k][0], np.array(fits[k][1], float)
        if start > MATCH and math.isfinite(start):
            p = _follow(model, p, x, y)
        if off(model, p) <= MATCH:
            new = np.asarray(model(grid, p), float)
            return new if np.all(np.isfinite(new)) else None
    return None


def _follow(model, p, x, y, steps: int = 40):
    """Least squares from p (Levenberg-Marquardt); the points lie on a curve of the model."""
    import numpy as np

    damp, r = 1e-3, np.asarray(model(x, p), float) - y
    for _ in range(steps):
        j = np.empty((len(x), len(p)))
        for k in range(len(p)):
            h = 1e-6 * max(abs(p[k]), 1e-6)
            q = p.copy()
            q[k] += h
            j[:, k] = (np.asarray(model(x, q), float) - y - r) / h
        if not np.all(np.isfinite(j)):
            break
        scale = np.maximum(np.linalg.norm(j, axis=0), 1e-300)
        a = np.vstack([j / scale, math.sqrt(damp) * np.eye(len(p))])
        q = p - np.linalg.lstsq(a, np.concatenate([r, np.zeros(len(p))]), rcond=None)[0] / scale
        new = np.asarray(model(x, q), float) - y
        if np.all(np.isfinite(new)) and new @ new < r @ r:
            done = r @ r - new @ new <= 1e-12 * (r @ r)
            p, r, damp = q, new, max(damp / 10, 1e-15)
            if done:
                break
        else:
            damp *= 10
            if damp > 1e8:
                break
    return p
