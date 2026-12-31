"""Tables made from settings instead of data: a curve drawn from an equation
(Prism: PLOT_FUNCTION, "generate a theoretical curve") and simulated values
(SIMULATE_COLUMN_DATA, SIMULATE_CONTINGENCY_TABLE), with Prism's parameter
names. Simulated XY tables are ours: Prism's name for that analysis is not known.

What each setting does was measured in Prism 11.1 (docs/experiments.md, E-sim):
the scatter of thousands of simulated values, and the curves point by point.
The random numbers themselves are Refract's own: the same settings and seed
give the same values here, and other values in Prism.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .equation import EquationError, Model

CURVES = {"FUNCTION": "Function", "FIRST_DERIVATIVE": "First derivative", "SECOND_DERIVATIVE": "Second derivative",
          "INTEGRAL": "Integral"}
SCATTER = {"NO_ERROR": "No", "GAUSSIAN_ABSOLUTE": "Gaussian, absolute", "GAUSSIAN_RELATIVE": "Gaussian, relative",
           "DOUBLE_GAUSSIAN": "Double Gaussian", "T": "t distribution", "CAUCHY": "Lorentzian", "BINOMIAL": "Binomial",
           "POISSON": "Poisson"}
COUNTS = {"BINOMIAL", "POISSON"}  # whole numbers drawn around the mean, instead of the mean plus an error
CAUCHY_WIDTH = 0.544  # half width at half height for SD 1 (50,000 values from Prism: 0.5443 +- 0.002)
MAX_POINTS = 10000
APPROACHES = {"CROSS_SECTIONAL": "crossSectionalApproach", "PROSPECTIVE": "prospectiveApproach",
              "EXPERIMENTAL": "experimentalApproach", "RETROSPECTIVE": "retrospectiveApproach"}


def _number(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise ValueError(f"{what} is not set")
    return float(v)


def _whole(v, what: str, low: int, high: int) -> int:
    n = _number(v, what)
    if n != int(n) or not low <= n <= high:
        raise ValueError(f"{what} must be a whole number from {low} to {high}")
    return int(n)


# ---------------------------------------------------------------- curves
def grid(low, high, points) -> list[float]:
    low, high = _number(low, "the smallest X"), _number(high, "the largest X")
    n = _whole(points, "the number of points", 2, MAX_POINTS)
    if not low < high:
        raise ValueError("the largest X must be greater than the smallest X")
    return [low + i * (high - low) / (n - 1) for i in range(n)]


class Curve:
    """An equation with its parameters' values: its Y, slope, curvature and area at any X."""

    def __init__(self, equation: dict, parameters: dict[str, float], scale: float):
        names = list(equation.get("parameters") or [])
        try:
            self.model = Model(equation.get("definition") or "", names)
        except EquationError as e:
            raise ValueError(f"the equation cannot be used: {e}") from e
        self.p = np.array([_number(parameters.get(n), f"the parameter {n}") for n in names], float)
        self.scale = scale  # the X range: what a small step is

    def y(self, x) -> np.ndarray:
        return np.broadcast_to(self.model(x, self.p), np.shape(x)).astype(float)

    def slope(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        if self.model.analytic:  # the complex step: exact to rounding
            with np.errstate(all="ignore"):
                d, other = (np.broadcast_to(np.asarray(self.model._f(x + 1j * h, self.p.astype(complex))).imag / h, x.shape)
                            for h in (1e-30, 1e-20))
                finite = np.abs(d) <= 1.001 * np.abs(other)  # an infinite slope (sqrt(X) at 0) grows as h shrinks
            return np.where(np.isfinite(self.y(x)) & finite, d + 0.0, np.nan)
        return self._limit(lambda h: (self.y(x + h) - self.y(x - h)) / (2 * h), self.scale * 1e-6, x, 1)

    def _limit(self, quotient, h: float, x, order: int) -> np.ndarray:
        """A difference quotient at the step h; blank where it grows as the step shrinks: at a jump of the
        curve or, for the second derivative, at a corner."""
        with np.errstate(all="ignore"):
            d, half, y = quotient(h), quotient(h / 2), np.abs(self.y(x))
            grows = (np.abs(half) > 1.5 * np.abs(d)) & (np.abs(d) * h ** order > 1e-9 * np.nanmax(y, initial=0.0))
        return np.where(grows, np.nan, d)

    def curvature(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        if self.model.analytic:
            h = self.scale * 1e-5
            return (self.slope(x + h) - self.slope(x - h)) / (2 * h)
        return self._limit(lambda h: (self.y(x + h) - 2 * self.y(x) + self.y(x - h)) / (h * h), self.scale * 1e-4, x, 2)

    def area(self, x, start: float) -> np.ndarray:
        """start plus the area under the curve from the first X."""
        x = np.asarray(x, float)
        nodes, weights = np.polynomial.legendre.leggauss(20)
        half = np.diff(x) / 2
        at = x[:-1, None] + half[:, None] * (nodes[None, :] + 1)
        parts = (self.y(at) * weights).sum(axis=1) * half
        return start + np.concatenate([[0.0], np.cumsum(parts)])


def curve_titles(model: dict) -> list[str]:
    """The curves' titles. Prism names every curve by a parameter's value once curveTitlePrefix is set (by
    the first parameter when it is not one of them)."""
    names = list((model.get("equation") or {}).get("parameters") or [])
    by = model.get("curveTitlePrefix")
    out = []
    for c in model.get("curveInfo") or []:
        title = c.get("title") or ""
        if by and names:
            n = by if by in names else names[0]
            v = (c.get("parameters") or {}).get(n)
            title = f"{n} = {v:g}" if isinstance(v, int | float) else title
        out.append(title)
    return out


def _cells(values) -> list[float | None]:
    return [float(v) if np.isfinite(v) else None for v in values]


def plot_function(content: dict) -> dict[str, Any]:
    calc = content.get("calc") or {}
    xs, ys = calc.get("xValues") or {}, calc.get("yValues") or {}
    model = ys.get("model") or {}
    x = grid(xs.get("min"), xs.get("max"), xs.get("pointCount"))
    curves = model.get("curveInfo") or []
    if not curves:
        raise ValueError("no curve is defined")
    made = [Curve(model.get("equation") or {}, c.get("parameters") or {}, x[-1] - x[0]) for c in curves]
    start = model.get("y0Value")
    out = {}
    for kind in [k for k in CURVES if k in (ys.get("curveTypes") or ["FUNCTION"])]:
        if kind == "FUNCTION":
            cols = [_cells(c.y(x)) for c in made]
        elif kind == "FIRST_DERIVATIVE":
            cols = [_cells(c.slope(x)) for c in made]
        elif kind == "SECOND_DERIVATIVE":
            cols = [_cells(c.curvature(x)) for c in made]
        elif isinstance(start, int | float):
            cols = [_cells(c.area(x, float(start))) for c in made]
        else:  # Prism: an empty sheet until the integral's starting Y is given
            cols = [[None] * len(x) for _ in made]
        out[CURVES[kind]] = _table(["X", *curve_titles(model)], [x, *cols])
    return _valid(out)


def _table(columns: list[str], cols: list[list], rows: list[str] | None = None) -> dict:
    n = max((len(c) for c in cols), default=0)
    return {"columns": columns, "rows": [[c[r] if r < len(c) else None for c in cols] for r in range(n)], "row_titles": rows}


def _valid(tables: dict) -> dict:
    return {"status": {"error": "VALID", "warning": []}, "_tables": tables}


# --------------------------------------------------------------- scatter
def _setting(error: dict, block: str, key: str, what: str, low: float = 0.0) -> float:
    v = _number((error.get(block) or {}).get(key), what)
    if v < low:
        raise ValueError(f"{what} must not be less than {low:g}")
    return v


def scattered(means: np.ndarray, error: dict, rng: np.random.Generator) -> np.ndarray:
    """A random value around each mean."""
    kind = error.get("type") or "NO_ERROR"
    means = np.asarray(means, float)
    n = means.shape
    ok = np.isfinite(means)
    if kind == "NO_ERROR":
        return means.copy()
    if kind == "GAUSSIAN_ABSOLUTE":
        return means + rng.standard_normal(n) * _setting(error, "gaussianAbsolute", "sd", "the SD")
    if kind == "GAUSSIAN_RELATIVE":  # percent of each mean
        return means + rng.standard_normal(n) * _setting(error, "gaussianRelative", "sd", "the relative SD") / 100 * means
    if kind == "DOUBLE_GAUSSIAN":  # that percentage of the values has the first SD, the others the second
        first = rng.random(n) * 100 < _setting(error, "doubleGaussian", "percent", "the percentage with the first SD")
        sd = np.where(first, _setting(error, "doubleGaussian", "sd1", "the first SD"),
                      _setting(error, "doubleGaussian", "sd2", "the second SD"))
        return means + rng.standard_normal(n) * sd
    if kind == "T":
        return means + rng.standard_t(_setting(error, "tDistribution", "df", "the degrees of freedom", 1), n) \
            * _setting(error, "tDistribution", "sd", "the SD")
    if kind == "CAUCHY":
        return means + rng.standard_cauchy(n) * CAUCHY_WIDTH * _setting(error, "cauchy", "sd", "the SD")
    if kind == "BINOMIAL":  # the number of successes among n; the mean is their probability
        b = error.get("binomial") or {}
        p = means / (100.0 if b.get("valueAs") == "PERCENTAGES" else 1.0)
        if np.any((p[ok] < 0) | (p[ok] > 1)):
            raise ValueError("binomial scatter needs means that are probabilities: "
                             + ("from 0 to 100 %" if b.get("valueAs") == "PERCENTAGES" else "from 0 to 1"))
        k = _whole(b.get("n"), "the binomial N", 1, 10 ** 9)
        return np.where(ok, rng.binomial(k, np.where(ok, p, 0)), np.nan)
    if kind == "POISSON":
        if np.any(means[ok] < 0):
            raise ValueError("Poisson scatter needs means that are not negative")
        return np.where(ok, rng.poisson(np.where(ok, np.minimum(means, 1e15), 0)), np.nan)
    raise NotImplementedError(f"random scatter {kind}")


def with_outliers(values: np.ndarray, means: np.ndarray, outliers: dict | None, rng: np.random.Generator) -> np.ndarray:
    """The chosen number of values (in each data set) moved away from their mean by a distance between the limits."""
    if not (outliers or {}).get("enabled"):
        return values
    lo, hi = _number(outliers.get("errorRangeLower"), "the outliers' smallest distance"), \
        _number(outliers.get("errorRangeUpper"), "the outliers' largest distance")
    if not 0 <= lo <= hi:
        raise ValueError("the outliers' largest distance must not be less than the smallest")
    out = np.array(values, float)
    flat, at = out.reshape(-1), np.flatnonzero(np.isfinite(np.asarray(means, float).reshape(-1)))
    k = min(_whole(outliers.get("count"), "the number of outliers", 0, 10 ** 6), len(at))
    pick = rng.choice(at, size=k, replace=False)
    flat[pick] = np.asarray(means, float).reshape(-1)[pick] + rng.uniform(lo, hi, k) * rng.choice([-1.0, 1.0], k)
    return out


def generator(calc: dict) -> np.random.Generator:
    seed = calc.get("randomSeed")
    return np.random.default_rng(abs(int(seed)) if isinstance(seed, int | float) and math.isfinite(seed) else 0)


# ---------------------------------------------------------- column tables
def simulate_columns(content: dict) -> dict[str, Any]:
    calc = content.get("calc") or {}
    y, error, outliers = calc.get("yValues") or {}, calc.get("error") or {}, calc.get("outliers") or {}
    model = y.get("model") or {}
    info = (model.get("dataSetInfo") or [])[:_whole(model.get("dataSetCount"), "the number of data sets", 1, 1024)]
    if not info:
        raise ValueError("no data set is defined")
    rng = generator(calc)
    if y.get("columnMeansFromGaussianDistribution"):
        sd = _number(y.get("gaussianSD"), "the SD of the means")
        if sd < 0:
            raise ValueError("the SD of the means must not be less than 0")
        means = [float(m) for m in rng.normal(_number(y.get("gaussianMean"), "the mean of the means"), sd, len(info))]
    else:
        means = [_number(e.get("columnMean"), f"the mean of data set {i + 1}") for i, e in enumerate(info)]
    sizes = [_whole(e.get("numberOfRows"), f"the number of values of data set {i + 1}", 1, 100000)
             for i, e in enumerate(info)]
    cols = []
    for m, n in zip(means, sizes, strict=True):
        at = np.full(n, m)
        cols.append(_cells(with_outliers(scattered(at, error, rng), at, outliers, rng)))
    titles = [e.get("columnTitle") or "" for e in info]
    rows = [("Simulate", ["Column Data"]), ("", []), ("Random Scatter", [SCATTER.get(error.get("type"), "")]),
            *_scatter_rows(error), ("", []), ("Column", []), ("  Mean", [f"{m:.5g}" for m in means]),
            ("  N", [str(n) for n in sizes]), ("", []), *_outlier_rows(outliers)]
    settings = {"columns": titles, "row_titles": [r for r, _ in rows],
                "rows": [[v[k] if k < len(v) else "" for k in range(len(info))] for _, v in rows]}
    return _valid({"Simulated data": _table(titles, cols), "Parameters": settings})


def _scatter_rows(error: dict) -> list[tuple[str, list[str]]]:
    kind = error.get("type")
    e = {"GAUSSIAN_ABSOLUTE": "gaussianAbsolute", "GAUSSIAN_RELATIVE": "gaussianRelative", "DOUBLE_GAUSSIAN":
         "doubleGaussian", "T": "tDistribution", "CAUCHY": "cauchy", "BINOMIAL": "binomial"}.get(kind)
    b = error.get(e) or {} if e else {}
    if kind == "DOUBLE_GAUSSIAN":
        return [("  %SD1", [f"{b.get('percent'):g}%"]), ("  SD1", [f"{b.get('sd1'):g}"]), ("  SD2", [f"{b.get('sd2'):g}"])]
    if kind == "T":
        return [("  SD", [f"{b.get('sd'):g}"]), ("  df", [f"{b.get('df'):g}"])]
    if kind == "BINOMIAL":
        return [("  Values are", ["Percentages" if b.get("valueAs") == "PERCENTAGES" else "Fractions"]),
                ("  N", [f"{b.get('n'):g}"])]
    if e:
        return [("  SD", [f"{b.get('sd'):g}" + ("%" if kind == "GAUSSIAN_RELATIVE" else "")])]
    return []


def _outlier_rows(o: dict) -> list[tuple[str, list[str]]]:
    if not o.get("enabled"):
        return [("Outliers", ["No"])]
    return [("Outliers", ["Yes"]), ("  N (for each data set)", [f"{o.get('count'):g}"]),
            ("  Lower limit", [f"{o.get('errorRangeLower'):g}"]), ("  Upper limit", [f"{o.get('errorRangeUpper'):g}"])]


# ----------------------------------------------------- contingency tables
def simulate_contingency(content: dict) -> dict[str, Any]:
    """Counts of a 2 x 2 table. Probabilities are percentages, the split between the groups a fraction (as
    Prism stores them)."""
    calc = content.get("calc") or {}
    design = calc.get("experimentalDesign") or {}
    approach = design.get("approach")
    if approach not in APPROACHES:
        raise NotImplementedError(f"study design {approach}")
    n = _whole(design.get("sampleSize"), "the number of subjects", 1, 10 ** 9)
    b = calc.get(APPROACHES[approach]) or {}
    rows = b.get("rowsRiskFactor") or b.get("rowsTreatment") or {}
    cols = b.get("columnsOutcome") or {}
    rng = generator(calc)

    def share(d: dict, key: str, what: str, whole: float) -> float:
        v = _number(d.get(key), what)
        if not 0 <= v <= whole:
            raise ValueError(f"{what} must be from 0 to {whole:g}")
        return v / whole

    if approach == "RETROSPECTIVE":  # the outcomes' numbers are chosen, the exposure is found
        a = round(n * share(cols, "fractionColumnA", "the fraction of subjects in the first column", 1.0))
        top = [int(rng.binomial(a, share(rows, "probabilityRow1ColumnA", "the percentage in the first row (first column)", 100.0))),
               int(rng.binomial(n - a, share(rows, "probabilityRow1ColumnB", "the percentage in the first row (second column)",
                                             100.0)))]
        counts = [top, [a - top[0], n - a - top[1]]]
    else:
        if approach == "CROSS_SECTIONAL":  # subjects are taken as they come
            r1 = int(rng.binomial(n, share(rows, "probabilityRow1", "the percentage of subjects in the first row", 100.0)))
        else:
            r1 = round(n * share(rows, "fractionRow1", "the fraction of subjects in the first row", 1.0))
        first = [int(rng.binomial(k, share(cols, f"probabilityColumnARow{i + 1}",
                                           f"the percentage in the first column (row {i + 1})", 100.0)))
                 for i, k in enumerate((r1, n - r1))]
        counts = [[first[0], r1 - first[0]], [first[1], n - r1 - first[1]]]
    return _valid({"Simulated data": {
        "columns": [cols.get("titleColumnA") or "", cols.get("titleColumnB") or ""], "rows": counts,
        "row_titles": [rows.get("titleRow1") or "", rows.get("titleRow2") or ""]}})


# -------------------------------------------------------------- XY tables
def simulate_xy(x: list[float], equation: dict, curves: list[dict], replicates: int, error: dict,
                outliers: dict | None = None, seed: int = 0) -> list[list[list[float | None]]]:
    """[data set][replicate][row]: random values around each curve at the X values."""
    replicates = _whole(replicates, "the number of replicates", 1, 256)
    rng = generator({"randomSeed": seed})
    out = []
    span = (max(x) - min(x)) or 1.0
    for c in curves:
        y = Curve(equation, c.get("parameters") or {}, span).y(np.asarray(x, float))
        at = np.tile(np.where(np.isfinite(y), y, np.nan), (replicates, 1))
        values = with_outliers(scattered(at, error, rng), at, outliers, rng)
        out.append([_cells(r) for r in values])
    return out


def compute(analysis_class: str, content: dict) -> dict[str, Any]:
    return {"PLOT_FUNCTION": plot_function, "SIMULATE_COLUMN_DATA": simulate_columns,
            "SIMULATE_CONTINGENCY_TABLE": simulate_contingency}[analysis_class](content)
