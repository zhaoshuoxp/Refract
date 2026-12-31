"""Prism's graphs of a Multiple-variables table (E-mv).

Prism stores these not as a PCFF blob but as JSON in the graph sheet
(graphs/<uid>/sheet.json, "graph": {"@class": "MVGraph", ...}):

  * xVariables / yVariables: the data-set uids of the X and Y variables;
    dataSheet: the table's sheet uid;
  * gdoTypes.defaults: the figures ("symbols": bubbles, "lines": lines
    through the points); gdoSettings.<figure>: its colour variable and
    colormap (SingleColormap: one colour; CategoricalColormap: one colour per
    category from a Prism colour scheme; GradientColormap: a named gradient
    over a numeric variable, with colorsTransparencyPercent) and its size
    variable and evaluator (SymbolSizeEvaluator: one size; CategoricalSize-
    Evaluator: a size per category; ContinuousSizeEvaluator: a size range);
  * axisX / axisY: titles and segments (lowerLimit, upperLimit, interval).

read() draws one as Refract's bubble graph of the table.
"""

from __future__ import annotations

import json
import math

from . import rich
from .color import to_srgb
from .model import Axis, Graph, Series, TextStyle

GRADIENTS = {"Viridis": "viridis", "Magma": "magma", "Inferno": "inferno", "Plasma": "plasma", "Grays": "grays",
             "Blues": "blues", "Rainbow": "rainbow"}
LEGEND_SYMBOL = 10.0  # pt: the symbols of a legend whose graph does not say (a biplot as Prism makes it)
CATEGORY_FILLS = [to_srgb(c) for c in ((0, 0, 0, 255), (160, 160, 164, 255), (93, 126, 169, 255),
                                       (233, 164, 154, 255), (164, 197, 182, 255), (240, 198, 170, 255))]


def sheet_graph(archive, uid: str | None) -> dict | None:
    """The MVGraph JSON of graph sheet `uid`, or None."""
    if archive is None or not uid or not archive.has(f"graphs/{uid}/sheet.json"):
        return None
    try:
        g = json.loads(archive.read(f"graphs/{uid}/sheet.json")).get("graph")
    except ValueError:
        return None
    return g if isinstance(g, dict) and g.get("@class") == "MVGraph" else None


def _text(o) -> str:
    return ((o or {}).get("text") or {}).get("string", "") if isinstance(o, dict) else ""


def _rich(o) -> str:
    """The same text with the looks of its parts (sub- and superscripts, words in italics)."""
    return rich.from_json((o or {}).get("text")) if isinstance(o, dict) else ""


def _limits(axis: dict) -> tuple[float | None, float | None, float | None]:
    seg = ((axis or {}).get("segments") or [{}])[0]
    vals = [seg.get(k) for k in ("lowerLimit", "upperLimit", "interval")]
    return tuple(v if isinstance(v, int | float) else None for v in vals)  # type: ignore[return-value]


def _placed(leg: dict) -> tuple | None:
    """Where a legend was moved to (points from the plot's top left); None: beside the plot."""
    at = (leg.get("x"), leg.get("y")) if leg.get("dockPosition") == "custom" else ()
    return at if at and all(isinstance(v, int | float) for v in at) else None


def _title_style(o) -> dict:
    """The look a title's stored text gives it: {} where it says nothing."""
    first = next(iter(((o or {}).get("text") or {}).get("formatting") or []), None)
    look = (first or {}).get("attributes")
    if look is None:
        return {}
    size = look.get("fontSize")
    return {"bold": look.get("fontWeight") == "bold", "italic": look.get("fontStyle") == "italic",
            "size": float(size) if isinstance(size, int | float) else None}


def _own_legend(mv: dict) -> dict:
    """What the graph's own symbols legend sets: its title, its symbols' size and colours (which stand for the
    colour scheme the file only numbers), its place when it was moved."""
    listed = ((mv.get("legend") or {}).get("children") or []) + (mv.get("legends") or [])
    leg = next((c for c in listed if c.get("@class") == "CategoricalSymbolsLegend"), None)
    if leg is None:
        return {}
    first = (leg.get("children") or [{}])[0]
    return {"title": _text(leg.get("title")), "size": first.get("symbolSize"),
            "colours": {_text(c.get("title")).strip().lower(): c["symbolFillColor"] for c in leg.get("children") or []
                        if isinstance(c.get("symbolFillColor"), str)},
            "at": _placed(leg)}


def _ellipses(g: Graph, mv: dict, xs, ys, index, text, result: bool) -> None:
    """Confidence ellipses of the groups, behind the symbols, and their legend."""
    figure = "confidence ellipses"
    if figure not in ((mv.get("gdoTypesExt") or {}).get("defaults") or []):
        return
    own = (mv.get("gdoSettingsExt") or {}).get(figure) or {}
    gi = index(own.get("groupingVariable"))
    cats = text(gi) if gi is not None else [""] * len(xs)
    names = sorted(set(cats[:len(xs)])) if result else list(dict.fromkeys(cats[:len(xs)]))
    border = own.get("borderAppearanceMap") or {}
    entries = []

    def colour(cmap: dict | None, name: str):
        c = (cmap or {}).get("color") or {str(k).lower(): v for k, v in
                                          ((cmap or {}).get("colorsDictionary") or {}).items()}.get(name.lower())
        return _rgba(c) if isinstance(c, str) else (0, 0, 0, 64 if cmap is own.get("colormap") else 255)

    for name in names:
        rows = [r for r in range(min(len(xs), len(ys))) if r < len(cats) and cats[r] == name
                and xs[r] is not None and ys[r] is not None]
        path = _ellipse([xs[r] for r in rows], [ys[r] for r in rows], float(own.get("confidenceLevel") or 95.0))
        if path is None:
            continue
        fill, edge = colour(own.get("colormap"), name), colour(own.get("borderColormap"), name)
        s = Series("", "line", *path, symbol="none", connect=True, closed=True, in_legend=False,
                   line_width=float(border.get("strokeThickness") or 1.0), line_color=edge)
        s.fill = fill if own.get("isFillEnabled", True) else (0, 0, 0, 0)
        g.series.append(s)
        entries.append((name, s.fill, edge))
    if entries and gi is not None and own.get("isColorLegendEnabled", True):
        g.ellipse_legend = entries


def read(project, mv: dict, title: str, archive=None, results=None, cached: bool = True) -> Graph:
    """The MV graph of a data table, or of an analysis's result sheet (PCA, Cox regression, clustering): with the
    values Prism stored (cached), or computed from the data as they are now."""
    sheet = mv.get("dataSheet")
    t = next((t for t in project.tables if t.sheet_uid == sheet), None)
    if t is not None:
        return read_table(t, mv, title)
    if archive is None or not archive.has(f"data/sheets/{sheet}/sheet.json"):
        raise NotImplementedError("the table this graph plots is not in the file")
    if set((mv.get("gdoTypesExt") or {}).get("defaults") or []) & {"dendrogram", "heatmap"}:
        from . import cluster_graphs

        return cluster_graphs.read(project, mv, title, archive, results)
    from ..formats.prism_reader import read_table as stored_table

    if not mv.get("xVariables") or not mv.get("yVariables"):
        raise NotImplementedError("the analysis has no values for this graph")
    t = stored_table(archive, sheet, [])
    if not cached or not any(c for d in t.datasets for sub in d.subcolumns for c in sub):
        from .result_tables import Fresh

        t = Fresh(project, archive, results).table(sheet)
    return read_table(t, mv, title, True)


def _rgba(h: str, alpha: int = 255) -> tuple[int, int, int, int]:
    v = h.lstrip("#")
    r, g, b = (int(v[k:k + 2], 16) for k in (0, 2, 4))
    return to_srgb((r, g, b, int(v[6:8], 16) if len(v) >= 8 else alpha))


def _axis(ax: Axis, spec: dict, values: list, g: Graph, name: str) -> None:
    """Range, ticks and the lines at chosen values. A range Prism chose itself holds only for
    the data it was chosen for (lowerDataLimit, upperDataLimit); a stale one is left automatic."""
    seg = ((spec or {}).get("segments") or [{}])[0]
    lo, hi, tick = _limits(spec)
    known = [v for v in values if v is not None]
    fixed = seg.get("isLowerLimitFixed") and seg.get("isUpperLimitFixed")
    if known and not fixed and "lowerDataLimit" in seg:
        a, b = min(known), max(known)
        near = 1e-6 * max(abs(a), abs(b), b - a)
        if abs(seg["lowerDataLimit"] - a) > near or abs(seg.get("upperDataLimit", b) - b) > near:
            lo = hi = tick = None
    ax.min, ax.max, ax.tick = lo, hi, tick
    for t in seg.get("customTicks") or []:
        line = t.get("gridLine") or {}
        if line.get("isVisible") and isinstance(t.get("value"), int | float):
            g.lines.append({"axis": name, "at": float(t["value"]), "width": float(line.get("strokeThickness") or 1.0),
                            "style": line.get("strokeStyle") or "solid",
                            "color": _rgba(line.get("strokeColor") or "#000000ff")})


def _thickness(mv: dict, width: float, height: float) -> float:
    """The axes' line: their own, or Prism's automatic one (1 pt; 2 pt on the larger plots: 500 x 144,
    513 x 339 and 144 x 538 pt against 216 x 144; where between is not known)."""
    own = (mv.get("axisY") or {}).get("strokeThickness")
    if isinstance(own, int | float) and own > 0:
        return float(own)
    return 2.0 if max(width, height) > 360 else 1.0


ELLIPSE_POINTS = 120


def _ellipse(xs: list[float], ys: list[float], level: float) -> tuple[list[float], list[float]] | None:
    """The normal distribution's ellipse holding `level` percent (Prism's confidence ellipses: the sample's
    mean and covariance, the chi-square quantile with 2 df; E-mv-results)."""
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs) / (n - 1)
    syy = sum((y - my) ** 2 for y in ys) / (n - 1)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / (n - 1)
    if not sxx > 0 or not syy > 0:
        return None
    k = math.sqrt(-2 * math.log(1 - level / 100))
    r = max(-1.0, min(1.0, sxy / math.sqrt(sxx * syy)))
    phase = math.acos(r)
    at = [2 * math.pi * i / ELLIPSE_POINTS for i in range(ELLIPSE_POINTS + 1)]
    return [mx + k * math.sqrt(sxx) * math.cos(a) for a in at], [my + k * math.sqrt(syy) * math.cos(a - phase) for a in at]


def read_table(t, mv: dict, title: str, result: bool = False) -> Graph:
    """The MV graph `mv` of table t; its variables named by data-set uid (or
    by index: Refract's own bubble graphs, refract.render.graph_types)."""
    from .qt import colormap

    uids = {ds.uid: j for j, ds in enumerate(t.datasets) if ds.uid}

    def index(k) -> int | None:  # a variable: its data set's uid, or its index
        return k if isinstance(k, int) and 0 <= k < len(t.datasets) else uids.get(k)

    xi = index((mv.get("xVariables") or [None])[0])
    yi = index((mv.get("yVariables") or [None])[0])
    if xi is None or yi is None:
        raise NotImplementedError("the graph's X or Y variable is not in its table")
    figures = (mv.get("gdoTypes") or {}).get("defaults") or ["symbols"]
    settings = (mv.get("gdoSettings") or {}).get("symbols") or (mv.get("gdoSettings") or {}).get("lines") or {}
    ci, si = index(settings.get("colorVariable")), index(settings.get("sizeVariable"))
    cmap, sizes = settings.get("colormap") or {}, settings.get("sizeEvaluator") or {}
    xs, ys = t.values(xi, 0), t.values(yi, 0)
    n = min(len(xs), len(ys))
    def text(j):
        return [c.strip() for c in t.datasets[j].included_text()]

    g = Graph(title=title, family="xy")
    g.x_axis = Axis(title=_rich(mv.get("axisX", {}).get("title")) or (t.datasets[xi].title or ""))
    g.y_axis = Axis(title=_rich(mv.get("axisY", {}).get("title")) or (t.datasets[yi].title or ""))
    g.frame = mv.get("frameType") == "plain"
    if g.frame:  # the box's own left and bottom sides, also where the data run through zero
        g.x_axis.cross = g.y_axis.cross = -math.inf
    stored = "shapeType" in mv
    if stored:
        for ax, spec in ((g.x_axis, mv.get("axisX")), (g.y_axis, mv.get("axisY"))):
            look = _title_style((spec or {}).get("title"))
            if look:
                ax.title_style = TextStyle(**look)
    g.x_axis.bare_zero = g.y_axis.bare_zero = stored
    g.title = _rich(mv.get("title")) or title
    # the size of each point
    base = float(sizes.get("symbolSize") or 6.0)
    size_of = [base] * n
    size_legend = None
    if si is not None and sizes.get("@class") == "CategoricalSizeEvaluator":
        cats = text(si)
        table = {str(k).lower(): float(v) for k, v in (sizes.get("sizesDictionary") or {}).items()}
        size_of = [table.get(cats[r].lower(), base) if r < len(cats) else base for r in range(n)]
    elif si is not None and sizes.get("@class") == "ContinuousSizeEvaluator":
        sv = t.values(si, 0)
        ok = [v for v in sv[:n] if v is not None]
        lo = sizes.get("customMinimalValue")
        lo = float(lo) if isinstance(lo, int | float) and lo > 0 else min(ok, default=1.0)
        big = float(sizes.get("largestSymbolSize") or base * 3)
        if sizes.get("method") == "Smallest" and "skipBelowMinimalSize" in sizes:  # only the smallest size is set
            big = math.inf
        if sizes.get("skipBelowMinimalSize"):  # smaller values are left out, of the axes' range too
            for r in range(n):
                if r < len(sv) and sv[r] is not None and sv[r] < lo:
                    xs[r] = ys[r] = None
        # the area in proportion to the value from the smallest one (E-mv: 10, 20, 30 -> 3.9, 5.5, 7 pt)
        size_of = [min(big, base * (sv[r] / lo) ** 0.5) if r < len(sv) and sv[r] is not None and lo > 0
                   and sv[r] > 0 else base for r in range(n)]
        hi = max(ok, default=lo)
        if settings.get("isSizeLegendEnabled", True) and hi > lo > 0:
            # Prism's sizes legend: the smallest, the geometric middle and the largest value, two decimals
            # (E-mv: 1.80, 3.26, 5.90 at 6, 8.07, 10.86 pt)
            vals = (lo, (lo * hi) ** 0.5, hi)
            moved = next((c for c in (mv.get("legend") or {}).get("children") or []
                          if c.get("@class") == "ContinuousSizesLegend"), {})
            size_legend = {"title": t.datasets[si].title or "", "at": _placed(moved),
                           "entries": [(f"{v:.2f}", min(big, base * (v / lo) ** 0.5)) for v in vals]}
    _axis(g.x_axis, mv.get("axisX", {}), xs, g, "x")
    _axis(g.y_axis, mv.get("axisY", {}), ys, g, "y")
    # the colour of each point, and the legend's groups
    alpha = round(255 * (1 - float(cmap.get("colorsTransparencyPercent") or 0) / 100))
    groups: dict[str, list[int]] = {}
    colour: dict[str, tuple[int, int, int, int]] = {}
    if ci is not None and cmap.get("@class") == "GradientColormap":
        cv = t.values(ci, 0)
        ok = [v for v in cv[:n] if v is not None]
        lo, hi = (min(ok), max(ok)) if ok else (0.0, 1.0)
        name = GRADIENTS.get(cmap.get("colorScheme", ""), "viridis")
        for r in range(n):
            f = (cv[r] - lo) / (hi - lo) if r < len(cv) and cv[r] is not None and hi > lo else 0.0
            key = f"\x00{r}"
            groups[key] = [r]
            c = colormap(name, f)
            colour[key] = (*c[:3], alpha)
        g.color_bar = {"cmap": name, "lo": lo, "hi": hi, "alpha": alpha, "title": t.datasets[ci].title or ""}
        g.legend = si is not None and sizes.get("@class") == "CategoricalSizeEvaluator"
    elif ci is not None and cmap.get("@class") == "CategoricalColormap":
        cats = text(ci)
        for r in range(n):
            groups.setdefault(cats[r] if r < len(cats) else "", []).append(r)
        if result:  # an analysis's groups are listed by name
            groups = dict(sorted(groups.items()))
        named = {str(k).lower(): v for k, v in (cmap.get("colorsDictionary") or {}).items()}
        listed = cmap.get("colorSchemeColors") or []
        own = _own_legend(mv)
        shown = own.get("colours") or {}
        for k, key in enumerate(groups):
            h = named.get(key.lower()) or shown.get(key.lower()) or (listed[k % len(listed)] if listed else None)
            if isinstance(h, str) and len(h.lstrip("#")) >= 6:  # the colours written out (Prism's or Refract's)
                colour[key] = _rgba(h, alpha)
            elif result and "colorScheme" not in cmap and "colorSchemeID" not in cmap:
                colour[key] = (0, 0, 0, 255)  # no colours chosen (a biplot as Prism makes it)
            else:
                colour[key] = (*CATEGORY_FILLS[k % len(CATEGORY_FILLS)][:3], alpha)
        g.legend = False  # Prism's: titled, first, the sizes after it (E-mv)
        if settings.get("isColorLegendEnabled", True):
            g.category_legend = {"title": own.get("title") or t.datasets[ci].title or "", "at": own.get("at"), "entries": [
                (key, colour[key], own.get("size") or (LEGEND_SYMBOL if result else max(size_of, default=base))) for key in groups]}
    else:
        groups[t.datasets[yi].title or ""] = list(range(n))
        single = str(cmap.get("color") or ("#00000080" if result and not cmap else "#000000ff"))
        colour[next(iter(groups))] = _rgba(single) if len(single.lstrip("#")) >= 8 else (0, 0, 0, 255)
        g.legend = False
    g.size_legend = size_legend
    if mv.get("width") and mv.get("height"):  # the plot's size in points
        g.x_length, g.y_length = float(mv["width"]), float(mv["height"])
        if mv.get("shapeType") == "auto":  # older files hold another width beside it
            g.x_length = 1.5 * g.y_length
        if stored:
            g.axis_width = _thickness(mv, g.x_length, g.y_length)
    for name in ("x", "y"):
        if mv.get(f"drawMajorGridLines{name.upper()}"):
            line = mv.get("majorLinesSettings") or {}
            style = line.get("lineStyle") or "solid"
            g.grid.append({"axis": name, "minor": False, "width": float(line.get("lineThickness") or 1.0),
                           "style": style if style in ("solid", "dash", "dot") else "dash",
                           "color": _rgba(line.get("lineColor") or "#000000ff")})
    look = (mv.get("gdoSettings") or {}).get("lines") or {}
    options = look.get("linesOptions") or {}
    spokes = "lines" in figures and look.get("connectingStrategy") == "alwaysStartFromAxesZero"
    stairs = "lines" in figures and (options.get("@common") or {}).get("waypoints") == "step"
    lines = "lines" in figures and not spokes and not stairs
    li = index(settings.get("labelsVariable"))
    texts = text(li) if li is not None and settings.get("labelsVariable") else None
    _ellipses(g, mv, xs, ys, index, text, result)
    for key, rows in groups.items():
        rows = [r for r in rows if xs[r] is not None and ys[r] is not None]
        if lines or stairs:
            rows.sort(key=lambda r: xs[r])
        s = Series("" if key.startswith("\x00") else key, "points", [xs[r] for r in rows], [ys[r] for r in rows],
                   symbol="circle", symbol_size=base, connect=lines, in_legend=not key.startswith("\x00"))
        s.fill = s.color = s.point_color = colour[key]
        s.sizes = [size_of[r] for r in rows]
        own_line = {**(options.get("@common") or {}), **(options.get(key) or {})}
        width = float(own_line.get("strokeThickness") or 1.0)
        shade = look.get("colormap") or {}
        s.line_color = _rgba(shade["color"]) if shade.get("color") else colour[key]
        if result:
            s.line_width = width
        if stairs and rows:
            px, py = [xs[rows[0]]], [ys[rows[0]]]
            for r in rows[1:]:
                px += [xs[r], xs[r]]
                py += [py[-1], ys[r]]
            g.series.append(Series("", "steps", px, py, color=s.line_color, step_width=width, in_legend=False,
                                   colored_as=len(g.series) + 1))
        if spokes:
            s.spokes = "arrow" if own_line.get("endShapeType") == "arrow" else "line"
        if texts is not None:
            s.labels = [texts[r] if r < len(texts) else "" for r in rows]
            s.label_size = float((settings.get("labelsFont") or {}).get("size") or 8.0)
        if "symbols" not in figures:
            s.symbol = "none"
        g.series.append(s)
    if si is not None and sizes.get("@class") == "CategoricalSizeEvaluator":  # the sizes' legend: one per category
        seen: list[str] = []
        for c, size in zip(text(si), size_of, strict=False):  # (a column can be longer than the X one)
            if c and c not in seen:
                seen.append(c)
                s = Series(c, "points", [], [], symbol="circle", symbol_size=size)
                s.fill = s.color = s.point_color = (0, 0, 0, 255)
                g.series.append(s)
        g.legend = True
    return g
