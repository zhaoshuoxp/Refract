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
from ._scipy import special, stats
from .numeric import number_title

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


def _normal_scores(v: np.ndarray) -> np.ndarray:
    """What each value would be were they normal: the quantile of its rank, (i - 1/2) / n, at their mean and SD
    (equal values share their mean rank)."""
    return v.mean() + v.std(ddof=1) * stats.norm.ppf((stats.rankdata(v) - 0.5) / len(v))


def _qq(content, t, sets, _results, _k):
    """Each value against its normal score; the data sets below each other, sharing the X column."""
    cols = _values("NORMALITY_TESTS", t, sets)
    x: list = []
    ys: list[list] = [[] for _ in cols]
    for j, (_title, vals) in enumerate(cols):
        v = np.array([b for _, b in vals], float)
        if len(v) < 2:
            continue
        q = _normal_scores(v)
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


def _intervals(_content, _t, _sets, results, k):
    """The comparisons' mean differences with the distances to their confidence limits (as a view of limits
    holds them)."""
    tb = (results.get("_tables") or {}).get("Mul. comp. CI plot")
    if tb is None:
        raise NoView("no comparison with a confidence interval")
    subs = [[d for d, _, _ in tb["rows"]], [up - d for d, up, _ in tb["rows"]], [d - lo for d, _, lo in tb["rows"]]]
    return {"x": None, "sets": [(tb["columns"][0], subs[:min(max(k, 1), 3)])]}


def _pca_variance(_content, _t, _sets, results, _k):
    e = list((results.get("eigenvalues") or {}).values())
    return {"x": None, "sets": [("% Individual", [[v["explainedVariance"] for v in e]]),
                                ("% Cumulative", [[v["cumulativeExplainedVariance"] for v in e]])]}


def _pca_eigenvalues(_content, _t, _sets, results, _k):
    return {"x": None, "sets": [("Eigenvalue", [[v["value"] for v in (results.get("eigenvalues") or {}).values()]])]}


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
    from .multiple_regression import _matrix, compared_model, preferred

    i = INP.gather(cls, t, sets)
    own, other, best = content["model"]["modelDef"], compared_model(content) or (), preferred(results)
    own, other = (other, own) if best == "Model 2" else (own, other)
    x, _names, keep, yi, _icpt, _c = _matrix(content, i.columns, i.titles, own, other)
    model = ((results.get("models") or {}).get(best) or {}).get("model") or {}
    b = [p.get("estimate") for p in (model.get("parameters") or {}).values()]
    if len(b) != x.shape[1] or not all(isinstance(v, (int, float)) for v in b):
        raise NoView("the current data give no fit")
    return i, keep, x @ np.array(b, float), [i.columns[yi][r] for r in keep]


def _spread(rows, values, n):
    out: list = [None] * n
    for r, v in zip(rows, values, strict=True):
        out[r] = None if v is None else float(v)
    return out


def _linear_plot(what: str):
    """A graph of a multiple linear (or Poisson) regression's fitted rows, of the model preferred."""
    def view(content, t, sets, results, _k):
        rows = ((results.get("_tables") or {}).get("Predicted values and residuals") or {}).get("rows")
        if not rows:
            raise NoView("the current data give no fit")
        poisson = (content.get("model") or {}).get("regressionType") == "POISSON"
        weighted = ((content.get("model") or {}).get("weighting") or {}).get("type", "NO_WEIGHTING") != "NO_WEIGHTING"
        at = [int(r[0]) - 1 for r in rows]
        i = INP.gather("MULTIPLE_LINEAR_REGRESSION", t, sets)
        n = max(len(c) for c in i.columns)
        y, pred = _spread(at, [r[1] for r in rows], n), _spread(at, [r[2] for r in rows], n)
        res = _spread(at, [None if poisson and not r[1] else r[3] for r in rows], n)  # blank for a count of 0
        name = "Weighted residual" if weighted and not poisson else "Residual"
        size = [None if v is None else abs(v) for v in res]
        if what == "actual":
            return {"x": y, "sets": [("Predicted Y", [pred])]}
        if what == "order":
            return {"x": [float(r) if r in set(at) else None for r in range(n)], "sets": [(name, [res])]}
        if what == "size":
            return {"x": pred, "sets": [(f"Abs({name})", [size])]}
        if what == "qq":
            q = _normal_scores(np.array([r[3] for r in rows]))
            return {"x": res, "sets": [(f"Predicted\r{name.lower()}" if weighted else "Predicted residual", [_spread(at, q, n)])]}
        return {"x": pred, "sets": [(name, [res])]}
    return view


def _covariance(_content, _t, _sets, results, _k):
    from .multiple_regression import preferred

    c = ((results.get("models") or {}).get(preferred(results)) or {}).get("model", {}).get("covariance")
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


def _one_predictor_curve(content, t, sets, results, _k, points=False):
    """The predicted probability over the range of the model's only variable."""
    from . import terms as TM
    from .multiple_regression import _level, compared_model, point_design, preferred

    i, _keep, _eta, _y = _outcomes(content, t, sets, results)
    best, info = preferred(results), content["model"].get("variableInfo", [])
    model_def = compared_model(content) if best == "Model 2" else content["model"]["modelDef"]
    comps = TM.predictors(model_def)
    used = TM.used(comps)
    if len(used) != 1 or TM.coding(used[0], i.columns, info) is not None:
        raise NoView("a logistic curve needs a model of one continuous variable")
    b = [p["estimate"] for p in results["models"][best]["model"]["parameters"].values()]
    known = [float(v) for v in i.columns[used[0]] if v not in (None, "")]
    if points:  # Prism's second sheet of that name: the data
        d, outcome = results.get("dataSummary") or {}, i.columns[content["model"]["dependentVariable"]["col"]["idx"]]
        code = {d.get("outcome0Label"): 0.0, d.get("outcome1Label"): 1.0}
        return {"x": list(i.columns[used[0]]), "sets": [("Predicted outcome", [[code.get(_level(v)) for v in outcome]])]}
    grid = np.linspace(min(known), max(known), CURVE_POINTS)
    one = [1.0] if TM.has_intercept(model_def) else []
    p = [float(special.expit(np.dot([*one, *point_design({used[0]: float(v)}, comps, i.columns, i.titles, info)], b))) for v in grid]
    return {"x": grid.tolist(), "sets": [("Predicted outcome", [p])]}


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
        (lv if isinstance(lv, str) else number_title(lv),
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
    """A nonlinear fit's curves (of a comparison, each data set's preferred model) with their bands."""
    tb = _sheet(results, "Curve")
    cols = [list(c) for c in zip(*tb["rows"], strict=True)]
    own = 3 if len(cols) > 1 and tb["columns"][-1].endswith("(-)") else 1
    return {"x": cols[0], "sets": [(tb["columns"][j], (cols[j:j + own] + [[0.0] * len(cols[0])] * k)[:max(k, 1)])
                                   for j in range(1, len(cols), own)]}


def _sheet(results, name: str) -> dict:
    tb = (results.get("_tables") or {}).get(name)
    if tb is None or not tb["rows"]:
        raise NoView("the current data give no such results")
    return tb


def _unknowns(name: str):
    """The unknowns' X values: below one another, X first (its limits are not plotted), or side by side."""
    def view(_content, _t, _sets, results, k):
        tb = _sheet(results, name)
        head, cols = tb["columns"], [list(c) for c in zip(*tb["rows"], strict=True)]
        x = cols[0] if head[0] == "X" else None
        kept = [i for i, h in enumerate(head) if i or x is None]
        if x is not None:
            kept = [i for i in kept if head[i] not in ("X (upper limit)", "X (lower limit)")]
            return {"x": x, "sets": [(head[i], ([cols[i]] + [[None] * len(x)] * k)[:max(k, 1)]) for i in kept]}
        if len(head) > 1 and head[1].endswith("(upper limit)"):  # each with the distances to its limits
            def off(a, b):
                return [None if u is None or v is None else abs(u - v) for u, v in zip(a, b, strict=True)]
            return {"x": None, "sets": [(head[i], [cols[i], off(cols[i + 1], cols[i]), off(cols[i], cols[i + 2])][:max(k, 1)])
                                        for i in kept[::3]]}
        return {"x": None, "sets": [(_plain(head[i]) if k > 1 else head[i], cols[i:i + max(k, 1)]) for i in kept[::max(k, 1)]]}
    return view


def _plain(title: str) -> str:
    return title.removesuffix(" 1")


def _by_replicate(name: str):
    """Points as they were entered: replicates side by side, "<data set> 1", "<data set> 2"..."""
    def view(_content, _t, _sets, results, k):
        tb = (results.get("_tables") or {}).get(name)
        if tb is None:
            raise NoView("the current data give no such results")
        head = tb["columns"]
        cols = [[r[i] for r in tb["rows"]] for i in range(len(head))]  # (without a row: no outlier now)
        k = max(k, 1)
        return {"x": cols[0], "sets": [(_plain(head[i]) if k > 1 else head[i], cols[i:i + k]) for i in range(1, len(cols), k)]}
    return view


VIEWS = {
    ("NONLINEAR_REGRESSION", "Curve"): _curve,
    ("NONLINEAR_REGRESSION", "Outliers"): _by_replicate("Outliers"),
    ("INTERPOLATION", "Outliers"): _by_replicate("Outliers"),
    ("INTERPOLATION", "Curve"): _curve,
    **{(c, name): _unknowns(name) for c in ("NONLINEAR_REGRESSION", "INTERPOLATION", "SIMPLE_LINEAR_REGRESSION")
       for name in ("Interpolated X values", "Interpolated X mean values", "Interpolated  X replicates")},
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
    ("PCA", "Eigenvalues"): _pca_eigenvalues,
    ("PCA", "Proportion of variance"): _pca_variance,
    ("PCA", "Loadings"): _pca_loadings,
    ("PCA", "Biplot"): _biplot,
    ("MULTIPLE_COX_REGRESSION", "Parameter covariance"): _covariance,
    ("MULTIPLE_COX_REGRESSION", "Baseline functions"): _cox("baseline"),
    ("MULTIPLE_COX_REGRESSION", "Deviance vs HR"): _cox("hazard"),
    ("MULTIPLE_COX_REGRESSION", "Deviance vs Covariate"): _cox("covariate"),
    ("MULTIPLE_COX_REGRESSION", "Scaled Schoenfeld vs Time"): _cox("schoenfeld"),
    ("MULTIPLE_COX_REGRESSION", "Schoenfeld vs Time"): _cox("schoenfeld plain"),
    ("MULTIPLE_COX_REGRESSION", "Martingale vs HR"): _cox("martingale"),
    ("MULTIPLE_COX_REGRESSION", "Martingale vs Covariate"): _cox("martingale covariate"),
    ("MULTIPLE_LINEAR_REGRESSION", "Actual vs Predicted plot"): _linear_plot("actual"),
    ("MULTIPLE_LINEAR_REGRESSION", "Residual plot"): _linear_plot("residual"),
    ("MULTIPLE_LINEAR_REGRESSION", "Residual vs order plot"): _linear_plot("order"),
    ("MULTIPLE_LINEAR_REGRESSION", "Homoscedasticity plot"): _linear_plot("size"),
    ("MULTIPLE_LINEAR_REGRESSION", "QQ plot"): _linear_plot("qq"),
    ("MULTIPLE_LINEAR_REGRESSION", "Parameter covariance"): _covariance,
    ("MULTIPLE_LOGISTIC_REGRESSION", "Parameter covariance"): _covariance,
    ("MULTIPLE_LOGISTIC_REGRESSION", "ROC curve"): _logistic_roc,
    ("MULTIPLE_LOGISTIC_REGRESSION", "Logistic plot"): _one_predictor_curve,
    ("MULTIPLE_LOGISTIC_REGRESSION", "Logistic plot, data"): lambda *a: _one_predictor_curve(*a, points=True),
    ("MULTIPLE_LOGISTIC_REGRESSION", "Predicted vs Observed"): _observed,
    ("MULTI_FACTOR_ANOVA", "Grouped"): _groups,
    **{(c, "Mul. comp. CI plot"): _intervals for c in ("ONE_WAY_ANOVA", "TWO_WAY_ANOVA", "THREE_WAY_ANOVA",
                                                       "ONE_WAY_NESTED_ANOVA", "MULTI_FACTOR_ANOVA")},
    ("NONLINEAR_REGRESSION", "XY data"): _design,
}
