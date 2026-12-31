"""The result sheets that graphs plot (a fitted curve, a histogram's bins, a ROC
curve, a residual plot...), computed anew from an analysis's current data. Each
is compared with the sheet Prism stored for the unedited data (E-views).

    compute(analysis class, sheet title, parameters, table, data sets, results)
        -> {"x": [...] | None, "sets": [(title, [subcolumn, ...]), ...]}
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import inputs as INP
from . import nonlinear as NL
from ._scipy import special, stats

LINE_POINTS = 101  # Prism's line of a linear or Deming regression
CURVE_POINTS = 1000
RENAMED = {("K_MEANS_CLUSTERING", "Gap plot"): ("Gap statistics", ["X", "Statistic", "SD"])}


class NoView(NotImplementedError):
    """Refract cannot compute this result sheet."""


def compute(cls: str, view: str, content: dict, t, sets: list[int] | None, results: dict[str, Any],
            has_x: bool, subcolumns: int = 1) -> dict:
    """has_x, subcolumns: the stored sheet's shape (an X column; subcolumns of each data set)."""
    if "error" in results and len(results) == 1:
        raise NoView(results["error"])
    err = (results.get("status") or {}).get("error", "VALID")
    if err not in ("VALID", None):
        raise NoView(f"the analysis has no result for the current data ({err})")
    own = VIEWS.get((cls, view))
    if own is not None:
        return own(content, t, sets, results, subcolumns)
    tables = results.get("_tables") or {}
    name, columns = RENAMED.get((cls, view), (view, None))
    tb = tables.get(name) or (tables.get("Result") if cls in INP.TABLE_OUT else None)
    if tb is None:
        raise NoView(f"Refract does not compute this result sheet yet ({view})")
    head = tb["columns"]
    take = [head.index(c) for c in columns] if columns else list(range(len(head)))
    cols = [[r[k] for r in tb["rows"]] for k in take]
    titles = [head[k] for k in take]
    x = None
    if has_x:
        x, cols, titles = cols[0], cols[1:], titles[1:]
    k = max(subcolumns, 1)
    if len(cols) % k:
        raise NoView("the result table's layout has changed")
    if k > 1 and cls in INP.TABLE_OUT:  # "<data set> 1", "<data set> 2", ...: the data sets' own names
        names = [t.datasets[i].title or "" for i in (range(len(t.datasets)) if sets is None else sets)]
        groups = [titles[i] for i in range(0, len(cols), k)]
        titles = names if len(names) == len(groups) else [g.rsplit(" ", 1)[0] for g in groups]
    else:
        titles = titles[::k]
    return {"x": x, "sets": [(titles[j], cols[j * k:j * k + k]) for j in range(len(cols) // k)]}


# --------------------------------------------------------------- the views
def _models(results: dict):
    """(data set index, title, value) of a per-data-set fit's models."""
    for m in (results.get("models") or {}).values():
        col = (m.get("id") or {}).get("col") or {}
        yield col.get("idx"), col.get("title", ""), m.get("value") or {}


def _range(content: dict, xs) -> tuple[float, float]:
    known = [float(v) for v in xs if isinstance(v, (int, float)) and math.isfinite(v)]
    if not known:
        raise NoView("no X values")
    r = (content.get("graph") or {}).get("regressionLineRange") or {}
    lo, hi = min(known), max(known)
    for key in ("minX", "maxX"):
        e = r.get(key) or {}
        if e and not e.get("isAuto", True) and isinstance(e.get("value"), (int, float)):
            lo, hi = (float(e["value"]), hi) if key == "minX" else (lo, float(e["value"]))
    return lo, hi


def _estimate(value: dict, name: str) -> float:
    e = (((value.get("model") or {}).get("parameters") or {}).get(name) or {}).get("estimate")
    if not isinstance(e, (int, float)):
        raise NoView("the current data give no line")
    return float(e)


def _line(content, t, sets, results, k):
    from .xy_basic import _points

    data = INP.gather("SIMPLE_LINEAR_REGRESSION", t, sets)
    grid = np.linspace(*_range(content, data.x_values or []), LINE_POINTS)
    bands = (content.get("graph") or {}).get("regressionLineBands") or {}
    fixed = (content.get("model") or {}).get("constrainLineToFixedPoint")
    point = (content.get("model") or {}).get("fixedPoint") or {}
    average = (content.get("data") or {}).get("handleReplicatesAs") == "AVERAGE"
    out = []
    for i, title, value in _models(results):
        slope, icpt = _estimate(value, "Slope"), _estimate(value, "Y-intercept")
        subs = [(slope * grid + icpt).tolist()]
        if k > 1:  # with its confidence or prediction band
            c = data.columns[i]
            c = c if c and isinstance(c[0], list) else [c]
            xa, ya, _ = _points(data.x_values or [], c, average)
            half = _band(xa, ya, slope, icpt, grid, bands, float(point.get("x", 0)) if fixed else None)
            subs += [half] * (k - 1)
        out.append((title, subs))
    return {"x": grid.tolist(), "sets": out}


def _band(xa, ya, slope, icpt, grid, bands, x0):
    n, xm = len(xa), xa.mean() if x0 is None else x0
    df = n - (2 if x0 is None else 1)
    if df <= 0:
        raise NoView("too few points for the line's band")
    ss = float(((ya - slope * xa - icpt) ** 2).sum())
    sxx = float(((xa - xm) ** 2).sum())
    v = (grid - xm) ** 2 / sxx + (1 / n if x0 is None else 0) + (1 if bands.get("type") == "PREDICTION" else 0)
    tc = stats.t.ppf(0.5 + bands.get("level", 95.0) / 200, df)
    return (tc * np.sqrt(ss / df * v)).tolist()


def _logistic_curve(content, t, sets, results, _k):
    data = INP.gather("SIMPLE_LOGISTIC_REGRESSION", t, sets)
    grid = np.linspace(*_range(content, data.x_values or []), CURVE_POINTS)
    out = [(title, [special.expit(_estimate(v, "β0") + _estimate(v, "β1") * grid).tolist()])
           for _i, title, v in _models(results)]
    return {"x": grid.tolist(), "sets": out}


def _simple_logistic_roc(content, t, sets, results, _k):
    data = INP.gather("SIMPLE_LOGISTIC_REGRESSION", t, sets)
    y = data.columns[0][0] if data.columns[0] and isinstance(data.columns[0][0], list) else data.columns[0]
    pts = [(a, b) for a, b in zip(data.x_values or [], y, strict=False) if a is not None and b in (0.0, 1.0)]
    title, value = next(((title, v) for _i, title, v in _models(results)), ("", {}))
    pr = special.expit(_estimate(value, "β0") + _estimate(value, "β1") * np.array([p[0] for p in pts], float))
    x, s = _roc_points(pr, np.array([p[1] for p in pts]))
    return {"x": x, "sets": [(title, [s])]}


def _roc_points(pr: np.ndarray, y: np.ndarray) -> tuple[list[float], list[float]]:
    """1 - specificity and sensitivity at each cut-off, from everything positive to nothing."""
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    cuts = [-math.inf, *np.unique(pr).tolist()]
    return [float((pr[y == 0] > c).sum() / n0) for c in cuts], [float((pr[y == 1] > c).sum() / n1) for c in cuts]


def _roc(content, t, sets, results, _k):
    pct = 100.0 if (content.get("options") or {}).get("reportResultsAs", "PERCENTAGE") == "PERCENTAGE" else 1.0
    rows = results.get("sensitivitySpecificity") or []
    return {"x": [pct - r["specificity"]["value"] for r in rows],
            "sets": [("Sensitivity%", [[r["sensitivity"]["value"] for r in rows]])]}


def _bland_altman(content, t, sets, _results, _k):
    from .outliers import bland_altman

    tb = next(iter(bland_altman(content, INP.gather("BLAND_ALTMAN", t, sets).columns)["tables"].values()))
    return {"x": tb["x"], "sets": [(s["title"], s["subs"]) for s in tb["sets"]]}


def _values(cls, t, sets):
    """Each data set's values with their rows: [(row, value), ...]."""
    out = []
    for i in range(len(t.datasets)) if sets is None else sets:
        out.append((t.datasets[i].title or "", [(r, float(v)) for r, v in enumerate(t.values(i, 0)) if v is not None]))
    return out


def _qq(content, t, sets, _results, _k):
    """Each value against the normal quantile of its place, (i - 1/2) / n, at the data set's mean and
    SD; the data sets below each other, sharing the X column."""
    cols = _values("NORMALITY_TESTS", t, sets)
    x: list = []
    ys: list[list] = [[] for _ in cols]
    for j, (_title, vals) in enumerate(cols):
        v = np.array([b for _, b in vals], float)
        if len(v) < 2:
            continue
        place = np.argsort(np.argsort(v, kind="stable"), kind="stable")
        q = v.mean() + v.std(ddof=1) * stats.norm.ppf((place + 0.5) / len(v))
        x += v.tolist()
        for m, y in enumerate(ys):
            y += q.tolist() if m == j else [None] * len(v)
    return {"x": x, "sets": [(c[0], [y]) for c, y in zip(cols, ys, strict=True)]}


def _ranks(content, t, sets, _results, _k):
    """The values' ranks: over all of them, or within each row of a matched design."""
    cols = _values("", t, sets)
    design = str(content.get("experimentalDesign", ""))
    out: list[list] = [[None] * t.n_rows for _ in cols]
    if "FRIEDMAN" in design:
        for r in range(t.n_rows):
            row = [dict(vals).get(r) for _, vals in cols]
            if all(v is not None for v in row):
                for o, q in zip(out, stats.rankdata(row), strict=True):
                    o[r] = float(q)
    else:
        flat = [v for _, vals in cols for _, v in vals]
        ranks = iter(stats.rankdata(flat).tolist() if flat else [])
        for o, (_, vals) in zip(out, cols, strict=True):
            for r, _v in vals:
                o[r] = next(ranks)
    return {"x": None, "sets": [(c[0], [o]) for c, o in zip(cols, out, strict=True)]}


def _comparisons(_content, _t, _sets, results, k):
    """The pairwise comparisons' mean differences with the distances to their confidence limits."""
    rows = []

    def walk(o):
        if isinstance(o, dict):
            d, ci = o.get("meanDifference"), o.get("ci")
            if isinstance(d, (int, float)) and isinstance(ci, dict) and isinstance(ci.get("upper"), (int, float)):
                rows.append((float(d), float(ci["upper"]) - float(d), float(d) - float(ci["lower"])))
                return
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(results)
    if not rows:
        raise NoView("no comparison with a confidence interval")
    return {"x": None, "sets": [("Mean difference", [[r[j] for r in rows] for j in range(min(max(k, 1), 3))])]}


def _pca_variance(_content, _t, _sets, results, _k):
    e = list((results.get("eigenvalues") or {}).values())
    return {"x": None, "sets": [("% Individual", [[v["explainedVariance"] for v in e]]),
                                ("% Cumulative", [[v["cumulativeExplainedVariance"] for v in e]])]}


def _pca_table(name):
    def view(content, t, sets, _results, _k):
        from .pca import pca

        i = INP.gather("PCA", t, sets)
        tb = pca(content, i.columns, i.titles)["tables"][name]
        return {"x": None, "sets": [(s["title"], s["subs"]) for s in tb["sets"]]}
    return view


def _pca_loadings(content, t, sets, _results, _k):
    """The variables' names, then their loading on each component."""
    from .pca import pca

    i = INP.gather("PCA", t, sets)
    tb = pca(content, i.columns, i.titles)["tables"]["Loadings"]
    return {"x": None, "sets": [("Var", [list(tb["rows"])]), *((s["title"], s["subs"]) for s in tb["sets"])]}


def _biplot(content, t, sets, _results, _k):
    """The scores, then the loadings stretched to them: on each side of zero, to 0.9 of the largest score
    (4 of 4 stored biplots; E-mv-results)."""
    from .pca import pca

    i = INP.gather("PCA", t, sets)
    tb = pca(content, i.columns, i.titles)["tables"]
    names, out = list(tb["Loadings"]["rows"]), []
    n = 0
    for load, score in zip(tb["Loadings"]["sets"], tb["PC scores"]["sets"], strict=True):
        a, b = load["subs"][0], score["subs"][0]
        n = len(b)

        def side(end, a=a, b=b):
            return 0.9 * end(b) / end(a) if end(a) else 0.0
        up, down = side(max), side(min)
        out.append((load["title"], [[*b, *(v * (up if v > 0 else down) for v in a)]]))
    return {"x": None, "sets": [("Label", [[""] * n + names]), ("Group", [["PC scores"] * n + ["Loadings"] * len(names)]),
                                *out]}


def _cox(what):
    def view(content, t, sets, results, _k):
        from .cox import residuals

        i = INP.gather("MULTIPLE_COX_REGRESSION", t, sets)
        return {"x": None, "sets": [(name, [vals]) for name, vals in residuals(content, i.columns, i.titles, results)[what]]}
    return view


def _predictions(cls, content, t, sets, results):
    """Rows used, their linear predictor and response of a multiple regression."""
    from .multiple_regression import _matrix

    i = INP.gather(cls, t, sets)
    x, _names, keep, yi, _icpt, _c = _matrix(content, i.columns, i.titles)
    model = next(iter((results.get("models") or {}).values()), {}).get("model") or {}
    b = [p.get("estimate") for p in (model.get("parameters") or {}).values()]
    if len(b) != x.shape[1] or not all(isinstance(v, (int, float)) for v in b):
        raise NoView("the current data give no fit")
    return i, keep, x @ np.array(b, float), [i.columns[yi][r] for r in keep]


def _spread(rows, values, n):
    out: list = [None] * n
    for r, v in zip(rows, values, strict=True):
        out[r] = float(v)
    return out


def _linear_plot(residual: bool):
    def view(content, t, sets, results, _k):
        i, keep, pred, y = _predictions("MULTIPLE_LINEAR_REGRESSION", content, t, sets, results)
        n = max(len(c) for c in i.columns)
        y = np.array([float(v) for v in y])
        p = _spread(keep, pred, n)
        if residual:
            return {"x": p, "sets": [("Residual", [_spread(keep, y - pred, n)])]}
        return {"x": _spread(keep, y, n), "sets": [("Predicted Y", [p])]}
    return view


def _covariance(_content, _t, _sets, results, _k):
    c = next(iter((results.get("models") or {}).values()), {}).get("model", {}).get("covariance")
    if not c:
        raise NoView("no covariance matrix")
    return {"x": None, "sets": [(a, [[row[a] for row in c.values()]]) for a in c]}


def _outcomes(content, t, sets, results):
    from .multiple_regression import _level

    i, keep, eta, y = _predictions("MULTIPLE_LOGISTIC_REGRESSION", content, t, sets, results)
    ref = (results.get("dataSummary") or {}).get("outcome0Label")
    return i, keep, special.expit(eta), np.array([0.0 if _level(v) == ref else 1.0 for v in y])


def _logistic_roc(content, t, sets, results, _k):
    _i, _keep, pr, y = _outcomes(content, t, sets, results)
    x, s = _roc_points(pr, y)
    return {"x": x, "sets": [("Sensitivity", [s])]}


def _observed(content, t, sets, results, _k):
    i, keep, pr, y = _outcomes(content, t, sets, results)
    n, d = max(len(c) for c in i.columns), results.get("dataSummary") or {}
    out = []
    for value, key in ((0.0, "outcome0Label"), (1.0, "outcome1Label")):
        rows = [(r, p) for r, p, v in zip(keep, pr, y, strict=True) if v == value]
        out.append((f"Observed {d.get(key, '')}", [_spread([r for r, _ in rows], [p for _, p in rows], n)]))
    return {"x": None, "sets": out}


def _groups(content, t, _sets, _results, k):
    """A multifactor ANOVA's data by its factors: a data set per level of the primary factor, a row per
    combination of the others' levels, the values side by side."""
    model = content.get("model") or {}

    def ix(ref):
        i = ((ref or {}).get("col") or {}).get("idx")
        if not isinstance(i, int) or not 0 <= i < len(t.datasets):
            raise NoView("a variable of the analysis is not in the table")
        return i

    resp = ix(((model.get("response") or {}).get("variable") or {}).get("id"))
    factors = [ix(v.get("id")) for v in (model.get("predictor") or {}).get("variables") or []]
    first = ix(((content.get("graph") or {}).get("primaryFactor") or {}).get("varID"))
    others = [f for f in factors if f != first]
    n = t.n_rows
    y, by = INP._variable(t, resp, n), {f: INP._variable(t, f, n) for f in {first, *others}}
    rows = [r for r in range(n) if isinstance(y[r], (int, float)) and all(c[r] not in (None, "") for c in by.values())]
    levels = {f: list(dict.fromkeys(by[f][r] for r in rows)) for f in by}
    combos: list[tuple] = [()]
    for f in others:
        combos = [(*c, lv) for c in combos for lv in levels[f]]
    cells: dict = {}
    for r in rows:
        cells.setdefault((by[first][r], tuple(by[f][r] for f in others)), []).append(y[r])
    width = max(k, *(len(v) for v in cells.values()))
    return {"x": None, "sets": [
        (lv if isinstance(lv, str) else f"{lv:g}",
         [[(c[j] if j < len(c := cells.get((lv, q), [])) else None) for q in combos] for j in range(width)])
        for lv in levels[first]]}


def _design(content, t, _sets, _results, k):
    """The XY table a fit of a Multiple variables table reads: a row per X, replicates side by side."""
    shaped = INP.mv_design("NONLINEAR_REGRESSION", content, t)
    if shaped is None:
        raise NoView("not a Multiple variables design")
    xs = shaped.x_values()
    rows = sorted({v for v in xs if v is not None})
    out = []
    for j, ds in enumerate(shaped.datasets):
        cells: dict = {}
        for x, y in zip(xs, shaped.values(j, 0), strict=False):
            if x is not None and y is not None:
                cells.setdefault(x, []).append(y)
        width = max([k, *(len(v) for v in cells.values())])
        out.append((ds.title, [[(c[m] if m < len(c := cells.get(x, [])) else None) for x in rows] for m in range(width)]))
    return {"x": rows, "sets": out}


def _curve(content, t, sets, results, k):
    """A nonlinear fit's curves; of a comparison, each data set's preferred model."""
    tb = (results.get("_tables") or {}).get("Curve")
    if tb is not None:  # each data set fitted on its own
        cols = [list(c) for c in zip(*tb["rows"], strict=True)]
        own = 3 if NL.band_level(content) is not None and len(cols) > 1 and tb["columns"][-1].endswith("(-)") else 1
        return {"x": cols[0], "sets": [(tb["columns"][j], (cols[j:j + own] + [[0.0] * len(cols[0])] * k)[:max(k, 1)])
                                       for j in range(1, len(cols), own)]}
    shaped = INP.mv_design("NONLINEAR_REGRESSION", content, t)
    data = INP.gather("NONLINEAR_REGRESSION", *((shaped, None) if shaped is not None else (t, sets)))
    other = (content.get("modelComparison") or {}).get("modelToCompare") or {}
    first = content["model"]["equation"]
    lo, hi, n = NL.curve_range(content, first, data.x_values or [])
    grid = np.linspace(lo, hi, n)
    models = results.get("models") or {}
    out = []
    for i, title in enumerate(data.titles):
        found = {m["id"]["model"]["name"]: m for key, m in models.items() if key.endswith((f"|col{i}", "|global"))}
        if not found:
            continue
        cmp_ = results.get("modelComparison") or {}
        tests = (cmp_.get("global") or cmp_.get(f"col{i}") or {}).get("value") or {}
        want = next((v["preferredModelName"] for v in tests.values()
                     if isinstance(v, dict) and v.get("preferredModelName")), None)
        name = next((nm for nm, m in found.items() if m["id"]["model"].get("title") == want), next(iter(found)))
        eq = other.get("equation") or first if name == "Model 2" else first
        pars = (found[name].get("value") or {}).get("parameters") or {}
        p = []
        for nm in eq["parameters"]:
            e = pars.get(nm) or {}
            if "estimate" not in e:  # a global fit's: shared, or one entry per data set
                e = next((v for v in e.values() if isinstance(v, dict) and i in (v.get("dsList") or [])), {})
            p.append(e.get("estimate"))
        if not all(isinstance(v, (int, float)) for v in p):
            continue
        y = np.asarray(NL.Model(eq["definition"], list(eq["parameters"]))(grid, np.array(p, float)), float)
        end = NL.curve_end(content, data.x_values or [], data.columns[i])
        out.append((title, [[float(v) if at <= end else None for at, v in zip(grid, y, strict=True)],
                            *([[0.0] * n] * (k - 1))]))
    if not out:
        raise NoView("the current data give no fit")
    return {"x": grid.tolist(), "sets": out}


VIEWS = {
    ("NONLINEAR_REGRESSION", "Curve"): _curve,
    ("SIMPLE_LINEAR_REGRESSION", "Line"): _line,
    ("SIMPLE_LOGISTIC_REGRESSION", "Logistic plot"): _logistic_curve,
    ("SIMPLE_LOGISTIC_REGRESSION", "ROC curve"): _simple_logistic_roc,
    ("ROC_CURVE", "ROC curve"): _roc,
    ("BLAND_ALTMAN", "Difference vs. average"): _bland_altman,
    ("BLAND_ALTMAN", "Ratio vs. average"): _bland_altman,
    ("BLAND_ALTMAN", "% Difference vs. average"): _bland_altman,
    ("NORMALITY_TESTS", "Normal QQ plot"): _qq,
    ("ONE_WAY_ANOVA", "Ranks plot"): _ranks,
    ("T_TESTS_AND_NONPARAMETRIC", "Ranks plot"): _ranks,
    ("PCA", "Proportion of variance"): _pca_variance,
    ("PCA", "PC scores"): _pca_table("PC scores"),
    ("PCA", "Loadings"): _pca_loadings,
    ("PCA", "Biplot"): _biplot,
    ("MULTIPLE_COX_REGRESSION", "Baseline functions"): _cox("baseline"),
    ("MULTIPLE_COX_REGRESSION", "Deviance vs HR"): _cox("hazard"),
    ("MULTIPLE_COX_REGRESSION", "Deviance vs Covariate"): _cox("covariate"),
    ("MULTIPLE_COX_REGRESSION", "Scaled Schoenfeld vs Time"): _cox("schoenfeld"),
    ("MULTIPLE_LINEAR_REGRESSION", "Actual vs Predicted plot"): _linear_plot(False),
    ("MULTIPLE_LINEAR_REGRESSION", "Residual plot"): _linear_plot(True),
    ("MULTIPLE_LINEAR_REGRESSION", "Parameter covariance"): _covariance,
    ("MULTIPLE_LOGISTIC_REGRESSION", "Parameter covariance"): _covariance,
    ("MULTIPLE_LOGISTIC_REGRESSION", "ROC curve"): _logistic_roc,
    ("MULTIPLE_LOGISTIC_REGRESSION", "Predicted vs Observed"): _observed,
    ("MULTI_FACTOR_ANOVA", "Grouped"): _groups,
    ("MULTI_FACTOR_ANOVA", "Mul. comp. CI plot"): _comparisons,
    ("NONLINEAR_REGRESSION", "XY data"): _design,
}
