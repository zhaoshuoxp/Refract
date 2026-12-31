"""The result tables of a curve fit (Prism's result sheets beside the numbers): the curve, the X values read
off it with their confidence intervals, the summary of chosen parameters, outliers and cleaned data, and the
residual plots; and the parts of a fit's results that need the whole analysis (flagging, input checks).

Checked against Prism 11.1 with synthetic data (docs/format/findings.md, weighting and diagnostics of
the curve fits)."""

from __future__ import annotations

import math

import numpy as np

from . import fit_diagnostics as FD
from . import nonlinear as NL
from ._scipy import optimize, stats
from .equation import Model, problem
from .numeric import Entered, stored
from .transforms import variable_letter

FITTING = ("LS", "ROBUST", "POISSON", "DO_NOT_FIT")
EXTEND = 0.5  # Prism reads off X up to half the standards' X range beyond either end (verified)
STACKED, REPLICATES = "STACKED", "REPLICATES"


def check_method(params: dict, what: str) -> None:
    """Refuse a fitting method or weighting that is not known: fitting it as least squares would give
    numbers that look right and are not."""
    m = params.get("method") or {}
    if m.get("fittingMethod", "LS") not in FITTING:
        raise NotImplementedError(f"{what} with the {m['fittingMethod']} fitting method")
    if NL.weighting_of(params) not in NL.WEIGHTINGS:
        raise NotImplementedError(f"{what} with weighting ({NL.weighting_of(params)})")


def wrong_equation(params: dict, sets: list[int]) -> str | None:
    """What is wrong with the equation, or the one it is compared with (Prism: INVALID_EQUATION); None: nothing."""
    other = params.get("modelComparison") or {}
    equations = [(params.get("model") or {}).get("equation") or {}]
    if other.get("type", "NO_COMPARISON") != "NO_COMPARISON":
        equations.append((other.get("modelToCompare") or {}).get("equation"))
    at = [NL.place(params, d) for d in sets]
    return next((w for w in (problem(e, at) for e in equations if e is not None) if w), None)


def not_counts(params: dict, x, columns: list, fmt: str) -> bool:
    """Whether a Poisson regression meets a Y that is no count (Prism: INVALID_DATA_POISSON)."""
    if (params.get("method") or {}).get("fittingMethod") != "POISSON":
        return False
    return any(np.any((ys < 0) | (ys != np.round(ys))) for ys in (NL.Data(params, x, c, fmt).ys for c in columns))


def finish(out: dict, params: dict, x, columns: list, titles: list[str], fmt: str) -> dict:
    """Flag the uncertain fits, add the result tables and drop what only they needed."""
    models = out["models"]
    outliers = {v["id"]["col"]["idx"]: v["value"] for v in (out.get("outliers") or {}).values()}
    for m in models.values():
        v, col = m["value"], (m["id"].get("col") or {}).get("idx")
        n = sum(len(f["xs"]) for f in v.get("_fit") or [])
        found = sum(o["outliersCount"] for i, o in outliers.items() if col in (None, i)) if outliers else None
        if v["status"] == "COMPLETED" and FD.flagged(params, v, n, found):
            v["status"] = "UNCERTAIN"
    fits = preferred(out, params)
    for f in fits:
        f["set"] = NL.place(params, f["ds"])
    tables = {}
    if fits:
        own = [columns[f["ds"]] for f in fits]
        names = [titles[f["ds"]] for f in fits]
        tables["Curve"] = NL.curve_table(params, x, own, names, fits)
        ip = params.get("interpolation") or {}
        if ip.get("enabled"):
            t, skipped = interpolated(params, x, columns, titles, {f["ds"]: f for f in fits},
                                      ip.get("xOutputFormat", STACKED))
            tables.update(t)
            if skipped:
                out["status"]["warning"].append("UNKNOWNS_SKIPED")  # Prism's spelling
        summary = summary_table(params, models, titles)
        if summary is not None:
            tables["Summary table"] = summary
        plots = (params.get("graph") or {}).get("plots") or []
        if "QQ_PLOT" in plots:
            tables["QQ plot"] = _stacked(fits, titles, *_qq(fits))
        if "ACTUAL_VS_PREDICTED" in plots:
            tables["Actual vs Predicted plot"] = _stacked(fits, titles, [f["ys"] for f in fits], [_fitted(f) for f in fits])
    if outliers:
        tables.update(outlier_tables(params, x, columns, titles, outliers))
    for ident, m in models.items():
        if "_better" in m["value"]:
            out.setdefault("_better", {})[ident] = m["value"]["_better"]
        for key in [k for k in m["value"] if k.startswith("_")]:
            m["value"].pop(key)
        m["value"] = _finite(m["value"])
    if "modelComparison" in out:
        out["modelComparison"] = _finite(out["modelComparison"])
    if tables:
        out["_tables"] = tables
    return out


def _finite(o):
    """The results with infinities and NaN as Prism stores them (10^LogEC50 of a far-off LogEC50)."""
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_finite(v) for v in o]
    return stored(o) if isinstance(o, float) and not math.isfinite(o) else o


def preferred(out: dict, params: dict) -> list[dict]:
    """Each data set's fit to draw and read from (nonlinear.fitted_points): of a comparison, the
    preferred model's."""
    robust = (params.get("method") or {}).get("fittingMethod") == "ROBUST"
    models: dict = {}
    for m in out["models"].values():
        models.setdefault(m["id"]["model"]["name"], []).append(m)
    found: dict = {}
    for m in out["models"].values():
        for f in m["value"].get("_fit") or []:
            if np.all(np.isfinite(f["p"])):
                found.setdefault(f["ds"], {})[m["id"]["model"]["name"]] = f
    fits = []
    tests = out.get("modelComparison") or {}
    for d, own in sorted(found.items()):
        t = (tests.get("global") or tests.get(f"col{d}") or {}).get("value") or {}
        want = next((v["preferredModelKey"] for v in t.values() if v.get("preferredModelKey")), None)
        if want is None and robust and len(models) == 2:  # not compared; the closer fit is drawn (verified)
            want = min(models, key=lambda m: _merit(models[m], None if "global" in tests else d))
        fits.append(own.get(want) or next(iter(own.values())))
    return fits


def _merit(models: list[dict], d: int | None) -> float:
    """The robust merit of one model: of data set d, or (None) of all of them, compared together."""
    ss = {(m["id"].get("col") or {}).get("idx"): (m["value"].get("goodnessOfFit") or {}) for m in models}
    ss = {i: g.get("ss", g.get("ssWeighted")) for i, g in ss.items()}
    each = [v["global"] if isinstance(v, dict) else v for i, v in ss.items() if d in (None, i)]
    return sum(v for v in each if isinstance(v, float))


def _model(f: dict) -> Model:
    return Model(f["eq"]["definition"], list(f["eq"]["parameters"]), f["set"])


def _fitted(f: dict) -> np.ndarray:
    return np.asarray(_model(f)(f["xs"], f["p"]), float)


# ------------------------------------------------------------ interpolation
def limits(known: list[float]) -> tuple[float, float]:
    """The X range Prism reports interpolated values in: the standards' range extended by half of it on
    each side, but not below zero when every standard's X is at least zero (verified, E-stats8b)."""
    lo, hi = min(known), max(known)
    r = hi - lo
    return (max(lo - EXTEND * r, 0.0) if lo >= 0 else lo - EXTEND * r), hi + EXTEND * r


def inverse(model: Model, p: np.ndarray, y: float, lo: float, hi: float) -> float | None:
    """The X in [lo, hi] where the curve reaches y."""
    grid = np.linspace(lo, hi, 4001)
    f = np.asarray(model(grid, p), float) - y
    if np.allclose(np.diff(f, 2), 0, atol=1e-12 * (float(np.abs(f).max()) + abs(y))):  # a straight line
        slope = (f[-1] - f[0]) / (hi - lo) if hi != lo else 0.0
        v = None if slope == 0 else float(lo - f[0] / slope)
        return v if v is not None and lo <= v <= hi else None
    for i in range(len(grid) - 1):
        if f[i] == 0:
            return float(grid[i])
        if f[i] * f[i + 1] < 0:
            return float(optimize.brentq(lambda v: float(model(np.array([v]), p)[0]) - y, grid[i], grid[i + 1],
                                         xtol=1e-16 * (hi - lo), rtol=1e-14))
    return None


class _Reader:
    """Reads X off one data set's curve, with the interval over which the curve's confidence band
    contains the Y (inside the standards' own X range; a side the band does not leave has no limit)."""

    def __init__(self, fit: dict, known: list[float], level: float | None):
        self.fit, self.model, self.level = fit, _model(fit), level if fit.get("cov") is not None else None
        self.range = limits(known)
        self.lo, self.hi = min(known), max(known)
        if self.level is not None:
            self.grid = np.linspace(self.lo, self.hi, 4001)
            self.f = np.asarray(self.model(self.grid, fit["p"]), float)
            self.h = NL.band_width(fit, self.model, self.grid, level)

    def _gap(self, at: float, y: float) -> float:
        """How far y lies outside the band at X `at` (negative: inside it)."""
        a = np.array([at])
        return float(abs(self.model(a, self.fit["p"])[0] - y) - NL.band_width(self.fit, self.model, a, self.level)[0])

    def __call__(self, y: float) -> tuple[float | None, float | None, float | None]:
        """(X, upper limit, lower limit)"""
        v = inverse(self.model, self.fit["p"], y, *self.range)
        if v is None or self.level is None or not self.lo <= v <= self.hi:
            return v, None, None
        gap = np.abs(self.f - y) - self.h
        k = int(np.searchsorted(self.grid, v))
        ends = []
        for idx in (range(k, len(self.grid)), range(k - 1, -1, -1)):
            last, found = v, None
            for i in idx:
                at = float(self.grid[i])
                if gap[i] >= 0:
                    found = at if at == last or gap[i] == 0 else float(optimize.brentq(
                        self._gap, min(last, at), max(last, at), args=(y,), xtol=1e-16 * (self.hi - self.lo), rtol=1e-13))
                    break
                last = at
            ends.append(found)
        return v, ends[0], ends[1]


def interpolated(params: dict, x, columns: list, titles: list[str], fits: dict, layout: str) -> tuple[dict, bool]:
    """The X of every unknown (a row with a Y and no X), read off each data set's curve; and whether one
    could not be read. fits: {data set: fitted_points}."""
    ip = params.get("interpolation") or {}
    level = float(ip.get("confidenceLevel", 95.0)) if ip.get("calcCI") else None
    average = (params.get("data") or {}).get("handleReplicatesAs", "INDIVIDUAL") != "INDIVIDUAL"
    xv = list(x or [])
    known = [float(v) for v in xv if v is not None and math.isfinite(v)]
    n_sub = max((len(c) for c in columns), default=1)
    rows = [r for r in range(max((len(s) for c in columns for s in c), default=0))
            if (r >= len(xv) or xv[r] is None) and any(r < len(s) and s[r] is not None for c in columns for s in c)]
    if not rows or not known:
        return {}, False
    skipped = False
    means, each = {}, {}
    for d in range(len(columns)):
        read = _Reader(fits[d], known, level) if d in fits else None

        def cell(y, read=read):
            nonlocal skipped
            if y is None:
                return None, None, None, None
            v = (None, None, None) if read is None else read(y)
            skipped = skipped or (read is not None and v[0] is None)
            return (*v, y)

        vals = [[s[r] if r < len(s) and s[r] is not None and math.isfinite(s[r]) else None for s in columns[d]] for r in rows]
        each[d] = [[cell(v) for v in row] for row in vals]
        good = [[v for v in row if v is not None] for row in vals]
        means[d] = [[cell(float(np.mean(g)) if g else None)] for g in good]
    ci = level is not None and any(f.get("cov") is not None for f in fits.values())
    put = _side_by_side if layout == REPLICATES else _one_below_other
    if n_sub == 1:
        return {"Interpolated X values": put(each, titles, ci)}, skipped
    return {"Interpolated X values" if average else "Interpolated X mean values": put(means, titles, ci),
            "Interpolated  X replicates": put(each, titles, ci)}, skipped  # Prism's title, with its two spaces


def _one_below_other(found: dict, titles: list[str], ci: bool) -> dict:
    """The data sets one below the other, each Y in its own column (as Prism)."""
    rows = []
    for d, cells in found.items():
        for row in cells:
            for v, hi, lo, y in row:
                own: list = [None] * len(titles)
                own[d] = y
                rows.append([v, *([hi, lo] if ci else []), *own])
    while rows and all(v is None for v in rows[-1]):
        rows.pop()
    return {"columns": ["X", *(["X (upper limit)", "X (lower limit)"] if ci else []), *(f"{t}(Entered)" for t in titles)],
            "rows": rows, "row_titles": None}


def _side_by_side(found: dict, titles: list[str], ci: bool) -> dict:
    """A row per unknown, a column per data set: single values and means with their limits, replicates
    side by side without them (as Prism)."""
    width = max((len(row) for cells in found.values() for row in cells), default=1)
    head, cols = [], []
    for d, cells in found.items():
        name = f"{titles[d]}(Interpolated)"
        if width > 1:
            head += [f"{name} {k + 1}" for k in range(width)]
            cols += [[row[k][0] if k < len(row) else None for row in cells] for k in range(width)]
        else:
            head += [name, *([f"{name} (upper limit)", f"{name} (lower limit)"] if ci else [])]
            cols += [[row[0][k] for row in cells] for k in range(3 if ci else 1)]
    return {"columns": head, "rows": [list(r) for r in zip(*cols, strict=True)], "row_titles": None}


# ----------------------------------------------------- summary, outliers, plots
def summary_table(params: dict, models: dict, titles: list[str]) -> dict | None:
    """Prism's summary table: the chosen parameters of every data set, a row each, with their standard
    errors or the distances to their confidence limits; for an XY graph, X is the number in the data
    set's title."""
    st = params.get("summaryTable") or {}
    chosen = [p for p in st.get("parameters") or [] if isinstance(p, str)]
    if not st.get("enabled") or not chosen:
        return None
    what = st.get("outputFormat", "PARAMETERS_AND_SE")
    xy = st.get("graph") == "XY_GRAPH"  # a row per data set: X, its title or its letter (verified)
    letters = st.get("graph") == "BAR_GRAPH_COLUMN_LABELS"
    rows, names = [], []
    for i, title in enumerate(titles):
        own = next((m["value"] for m in models.values() if (m["id"].get("col") or {"idx": i}).get("idx") == i), None)
        if own is None:
            continue
        row: list = []
        for p in chosen:
            e = (own.get("parameters") or {}).get(p) or {}
            if "estimate" not in e:  # a global fit's: shared, or one entry per data set
                e = e.get("shared") or e.get(str(i)) or {}
            v, se, ci = _num(e.get("estimate")), _num(e.get("se")), e.get("ci") or {}
            lo, hi = _num(ci.get("lower")), _num(ci.get("upper"))
            row.append(v)
            if what == "PARAMETERS_AND_SE":
                row.append(se)
            elif what == "PARAMETERS_AND_CI":
                row += [None if v is None or hi is None else hi - v, None if v is None or lo is None else v - lo]
        if xy:
            row.insert(0, _title_number(title))
        rows.append(row)
        names.append(variable_letter(i) if letters else title)
    extra = {"PARAMETERS_AND_SE": [" (SE)"], "PARAMETERS_AND_CI": [" (+)", " (-)"]}.get(what, [])
    return {"columns": [*(["X"] if xy else []), *(p + s for p in chosen for s in ("", *extra))], "rows": rows,
            "row_titles": None if xy else names}


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def _title_number(title: str):
    try:
        v = float(str(title).strip())
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def outlier_tables(params: dict, x, columns: list, titles: list[str], outliers: dict) -> dict:
    """The eliminated points, and (when asked) the data without them."""
    average = (params.get("data") or {}).get("handleReplicatesAs", "INDIVIDUAL") != "INDIVIDUAL"
    entered = any(isinstance(c, Entered) for c in columns)
    width = 1 if average or entered else max((len(c) for c in columns), default=1)
    head = ["X", *(t if width == 1 else f"{t} {k + 1}" for t in titles for k in range(width))]
    rows = []
    for d, o in sorted(outliers.items()):
        for e in o["outliersList"]:
            row: list = [e["x"], *([None] * (len(head) - 1))]
            row[1 + d * width + (e["id"][2] if width > 1 else 0)] = e["y"]
            rows.append(row)
    out = {"Outliers": {"columns": head, "rows": rows, "row_titles": None}}
    if ((params.get("method") or {}).get("outliers") or {}).get("outputCleanedData"):
        gone = {(d, e["id"][1], e["id"][2]) for d, o in outliers.items() for e in o["outliersList"]}
        n = max(len(x or []), *(len(s) for c in columns for s in c))

        def left(d, c, r):  # the mean of the replicates that stay, as Prism's table has it (verified)
            own = [s[r] for k, s in enumerate(c) if r < len(s) and s[r] is not None and (d, r, k) not in gone
                   and (d, r, 0 if average else k) not in gone]
            return float(np.mean(own)) if own else None

        rows = [[x[r] if r < len(x or []) else None, *(left(d, c, r) for d, c in enumerate(columns))] for r in range(n)]
        out["Cleaned data"] = {"columns": ["X", *titles], "rows": rows, "row_titles": None}
    return out


def _qq(fits: list[dict]) -> tuple[list, list]:
    """Each data set's residuals, with the value a normal distribution of their SD would give at each one's rank."""
    xs, ys = [], []
    for f in fits:
        r = np.asarray(f["r"], float)
        n, rank = len(r), np.argsort(np.argsort(r, kind="stable"), kind="stable")
        sd = float(np.std(r, ddof=1)) if n > 1 else 0.0
        xs.append(r)
        ys.append(stats.norm.ppf((rank + 0.5) / n) * sd)
    return xs, ys


def _stacked(fits: list[dict], titles: list[str], xs: list, ys: list) -> dict:
    rows = []
    for k, (a, b) in enumerate(zip(xs, ys, strict=True)):
        for u, v in zip(a, b, strict=True):
            row: list = [float(u), *([None] * len(fits))]
            row[k + 1] = float(v)
            rows.append(row)
    return {"columns": ["X", *(titles[f["ds"]] for f in fits)], "rows": rows, "row_titles": None}
