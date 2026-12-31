"""Fitted curves: computed anew along a logarithmic X axis, ended at the axes (E-curves)."""

from types import SimpleNamespace

import numpy as np
import pytest

from refract.render import curves
from refract.render.model import Axis, Graph, Series

HILL = "Y=100/(1+(IC50/X)^HillSlope)"


def _project(*fits, definition=HILL, names=("IC50", "HillSlope")):
    models = {str(k): {"value": {"parameters": {n: {"d": {"value": {"estimate": v}}} for n, v in zip(names, f, strict=True)}}}
              for k, f in enumerate(fits)}
    a = SimpleNamespace(parameters={"content": {"model": {"equation": {"definition": definition, "parameters": list(names)}}}},
                        results={"content": {"models": models}})
    return SimpleNamespace(analyses=[a])


def _curve(ic50, slope, lo=0.1, hi=1000.0, n=1000):
    x = np.linspace(lo, hi, n)
    with np.errstate(divide="ignore"):
        y = 100 / (1 + (ic50 / x) ** slope)
    return Series("A", "line", x.tolist(), [float(v) if np.isfinite(v) else 0.0 for v in y], connect=True, symbol="none")


def _graph(s, **axis):
    return Graph(series=[s], x_axis=Axis(**axis), y_axis=Axis())


@pytest.mark.parametrize("fit", [(11.76, -0.87), (0.5, -1.2)])
def test_log_axis_curve_follows_its_equation(fit):
    s = _curve(*fit)
    curves.resample(_graph(s, log=True), _project((60.0, -1.0), fit), [s])
    x, y = np.array(s.xs), np.array(s.ys)
    assert np.max(np.diff(np.log10(x))) < curves.WIDE and (x[0], x[-1]) == (0.1, 1000.0)
    assert y == pytest.approx(100 / (1 + (fit[0] / x) ** fit[1]), rel=1e-9)


def test_curve_of_edited_data_finds_its_parameters():
    s = _curve(0.8, -1.4)  # the stored fits are of the data before the edit
    curves.resample(_graph(s, log=True), _project((1.1, -1.1)), [s])
    x = np.array(s.xs)
    assert np.array(s.ys) == pytest.approx(100 / (1 + (0.8 / x) ** -1.4), rel=1e-5)


def test_curve_without_an_equation_is_smoothed():
    x = np.linspace(0.1, 1000, 1000)
    s = Series("A", "line", x.tolist(), (3 + 2 * x).tolist(), connect=True, symbol="none", err_hi=(4 + 2 * x).tolist())
    curves.resample(_graph(s, log=True), SimpleNamespace(analyses=[]), [s])
    assert np.array(s.ys) == pytest.approx(3 + 2 * np.array(s.xs)) and len(s.err_hi) == len(s.xs)


def test_curve_from_zero_starts_at_the_axis():
    s = _curve(10.0, -1.0, lo=0.0)
    s.ys[0] = 100.0
    curves.resample(_graph(s, log=True, min=0.01, max=1000.0), _project((10.0, -1.0)), [s])
    assert s.xs[0] == 0.01 and s.ys[0] == pytest.approx(100 / (1 + 0.001))


def test_linear_axis_and_even_points_are_left():
    s = _curve(10.0, -1.0)
    before = list(s.xs)
    curves.resample(_graph(s), _project((10.0, -1.0)), [s])
    even = Series("A", "line", np.geomspace(1, 1000, 600).tolist(), [1.0] * 600, connect=True, symbol="none")
    curves.resample(_graph(even, log=True), _project((10.0, -1.0)), [even])
    assert s.xs == before and len(even.xs) == 600


def test_line_ends_at_the_axes():
    box = (0.0, 0.0, 10.0, 10.0)
    assert curves.clipped([(1, 1), (5, 5)], [box]) == [[(1, 1), (5, 5)]]
    (part,) = curves.clipped([(5, 5), (5, 20)], [box])
    assert part[1] == pytest.approx((5, 10), abs=1e-5)
    out = curves.clipped([(-5, 5), (5, 5), (5, 15), (8, 15), (8, 5)], [box])  # leaves and comes back
    assert [len(p) for p in out] == [3, 2]
    assert curves.clipped([(0, 0), (10, 0)], [box]) == [[(0, 0), (10, 0)]]  # along the edge: whole
    assert curves.clipped([(11, 0), (20, 5)], [box]) == [] and curves.clipped([(1, 1)], [box]) == []
    assert len(curves.clipped([(0, 5), (10, 5)], [(0, 0, 4, 10), (6, 0, 10, 10)])) == 2  # a broken axis: a gap
