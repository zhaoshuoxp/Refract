"""The graphs of a hierarchical clustering: the dendrogram, and the heat map of the clustered values with a
tree beside its rows and one above its columns (E-mv-results; line for line against Prism's own exports of its
two clustering samples).

Prism stores what they show as links into the analysis's results ("/rows/dendrogram"); the trees and the
transformed values are computed from the data here (refract.stats.clustering).
"""

from __future__ import annotations

from .model import Axis, Graph

PAD = 4.0  # dendrogram: plot end -> the first leaf's slot
TREE_GAP = 2.0  # heat map: frame -> the ends of a tree's branches
LABEL_GAP = 3.3
ICON = 10.0
BLACK = (0, 0, 0, 255)


def tree(side: dict, colours: list, single=None) -> dict:
    """{"labels": [leaves in drawing order], "ids", "links": [[(leaf position, height, joined height), ...]]}: of
    a merge's two sides the tighter cluster (the smaller mean of the merge distances within it) comes first, a
    cluster before a leaf, and of two leaves the later row (all 86 readable merges of the samples); each half of a merge has the colour of the cluster it leads to, black above
    the clusters."""
    merges = side["dendrogram"]
    n = len(merges) + 1
    cluster = {p["id"]: k for k, c in enumerate(side.get("clusters") or []) for p in c["points"]}
    inside: dict[int, list[float]] = {i: [] for i in range(n)}  # the distances of the merges within each node

    def place(i: int) -> tuple:
        h = inside[i]
        return (0, sum(h) / len(h), i) if h else (1, 0.0, -i)

    kids = {}
    for j, m in enumerate(merges):
        a, b = sorted((m["node1"]["id"], m["node2"]["id"]), key=place)
        kids[n + j] = (a, b)
        inside[n + j] = [*inside[a], *inside[b], float(m["distance"])]
    names = {m[k]["id"]: str(m[k]["label"]) for m in merges for k in ("node1", "node2")}
    order: list[int] = []
    stack = [2 * n - 2] if merges else [0]
    while stack:
        i = stack.pop()
        if i in kids:
            stack += kids[i][::-1]
        else:
            order.append(i)
    at: dict[int, float] = {leaf: float(k) for k, leaf in enumerate(order)}
    height: dict[int, float] = dict.fromkeys(order, 0.0)
    of: dict[int, int | None] = {leaf: cluster.get(leaf) for leaf in order}
    links = []
    for j, m in enumerate(merges):
        a, b = kids[n + j]
        h, mid = float(m["distance"]), (at[a] + at[b]) / 2
        for c in (a, b):
            k = of[c]
            rgba = single or (colours[k] if k is not None and k < len(colours) else BLACK)
            links.append((at[c], height[c], h, mid, rgba))
        at[n + j], height[n + j] = mid, h
        of[n + j] = of[a] if of[a] == of[b] else None
    return {"labels": [names.get(i, "") for i in order], "ids": order, "links": links, "high": max(height.values())}


def _colours(cmap: dict, n: int) -> tuple[list, tuple | None]:
    from .mv_prism import _rgba

    if cmap.get("color"):
        return [], _rgba(cmap["color"])
    named = {str(k).lower(): v for k, v in (cmap.get("colorsDictionary") or {}).items()}
    listed = cmap.get("colors") or {}
    out = []
    for k in range(n):
        c = named.get(f"cluster {k + 1}") or listed.get(str(k))
        # Prism's own default: the samples' trees carry a transparency they are drawn without
        out.append((*_rgba(c)[:3], 255) if isinstance(c, str) else BLACK)
    return out, None


def _axis_end(axis: dict, high: float) -> tuple[float, float | None]:
    """The tree axis's far end and tick: the stored one while it is that of these data."""
    from .autoscale import auto_range

    seg = ((axis or {}).get("segments") or [{}])[0]
    if seg.get("upperLimit") and abs(seg.get("upperDataLimit", high) - high) <= 1e-6 * (high or 1.0):
        return float(seg["upperLimit"]), seg.get("interval")
    hi, tick = auto_range(0.0, high)[1:3]
    return hi, tick


def read(project, mv: dict, title: str, archive, results) -> Graph:
    from ..stats import clustering as CL
    from ..stats import inputs as INP
    from . import mv_prism as M
    from .result_tables import Fresh

    fresh = Fresh(project, archive, results)
    s = fresh.sheets.get(mv.get("dataSheet"))
    a = next((a for a in project.analyses if s is not None and a.uid == s.analysis), None)
    if a is None or a.analysis_class != "HIERARCHICAL_CLUSTERING":
        raise NotImplementedError("the clustering this graph shows is not in the file")
    t, sets = fresh.source(a)
    content = a.parameters.get("content", {})
    asked = {**content, "report": {**(content.get("report") or {}), "standardizedData": True}}
    got = INP.gather(a.analysis_class, t, sets)
    r = CL.hierarchical(asked, got.columns, got.titles)
    if r["status"]["error"] != "VALID":
        raise NotImplementedError("the clustering has no result for these data")
    figure = ((mv.get("gdoTypesExt") or {}).get("defaults") or [""])[0]
    own = (mv.get("gdoSettingsExt") or {}).get(figure) or {}
    g = Graph(title=M._text(mv.get("title")) or title, family="xy")
    g.x_length, g.y_length = float(mv.get("width") or 216.0), float(mv.get("height") or 144.0)
    g.axis_width = M._thickness(mv, g.x_length, g.y_length)
    g.legend = False

    def side(link: str | None):
        k = str(link or "").strip("/").split("/")[0]
        if k not in r:
            raise NotImplementedError("the clustering has no result for this graph")
        return r[k]

    if figure == "dendrogram":
        part = side(own.get("branchesLink"))
        colours, single = _colours(own.get("colormap") or {}, len(part.get("clusters") or []))
        tr = tree(part, colours, single)
        hi, tick = _axis_end(mv.get("axisY") or {}, tr["high"])
        g.y_axis = Axis(min=0.0, max=hi, tick=tick, bare_zero=True, minor_auto=False)
        g.cluster = {"kind": "dendrogram", "tree": tr}
        if own.get("isColorLegendEnabled", True) and colours:
            legend = next((c for c in mv.get("legends") or [] if c.get("@class") == "CategoricalSymbolsLegend"), {})
            g.category_legend = {"title": M._text(legend.get("title")) or "Clusters", "icon": "tree", "at": None,
                                 "entries": [(f"Cluster {k + 1}", c, ICON) for k, c in enumerate(colours)]}
        return g
    table = r["_tables"]["Standardized/centered data"]["rows"]
    trees: dict = {}
    for c in mv.get("components") or []:
        if c.get("@class") != "DendrogramGraphComponent" or not c.get("isVisible", True):
            continue
        which = str(c.get("levelsSourceType"))
        part = side(c.get("branchesLink"))
        tr = tree(part, *_colours(c.get("colormap") or {}, len(part.get("clusters") or [])))
        tr["length"], tr["end"] = float(c.get("length") or 50.0), _axis_end(c.get("axis") or {}, tr["high"])[0]
        trees[which] = tr
    # the rows and columns stand in their trees' order, also where a tree is hidden
    rows = tree(r["rows"], [])["ids"]
    cols = tree(r["columns"], [])["ids"] if "columns" in r else list(range(len(table[0]) - 1))
    names = [got.titles[v["col"]["idx"]] for v in content["data"]["variables"]]
    values = [[table[i][1 + j] for j in cols] for i in rows]
    known = [v for row in values for v in row]
    bar = next((c for c in mv.get("legends") or [] if c.get("@class") == "GradientColorLegend"), {})
    cmap = own.get("colormap") or {}
    g.cluster = {"kind": "heatmap", "values": values, "rows": [table[i][0] for i in rows], "cols": [names[j] for j in cols],
                 "trees": trees, "cmap": M.GRADIENTS.get(cmap.get("colorScheme", ""), "viridis"),
                 "lo": min(known), "hi": max(known), "bar": bool(own.get("isColorLegendEnabled", True)),
                 "bar_at": bar.get("x"), "bar_width": float(bar.get("width") or 24.75), "bar_title": M._text(bar.get("title"))}
    return g


# ------------------------------------------------------------------ drawing
def _fonts(g: Graph, st):
    from . import qt

    return (qt._sfont(g, g.y_axis.label_style, st.tick_label_size, True), qt._sfont(g, g.x_axis.label_style, st.tick_label_size, False),
            qt._sfont(g, g.legend_style, st.legend_size, False), qt._sfont(g, g.title_style, st.title_size, True))


def layout(g: Graph, st):
    from . import qt

    qt.ensure_app()
    c = g.cluster
    bold, plain, legend, big = (qt._metrics(f) for f in _fonts(g, st))
    width, height = g.x_length * qt.DRAWN, g.y_length * qt.DRAWN
    boxes = [(0.0, 0.0, width, height)]
    if c["kind"] == "dendrogram":
        ys = qt.y_scale(g, 0.0, g.y_axis.max, g.y_axis.tick or g.y_axis.max, height, 0.0)
        numbers = max(qt.text_width(bold, qt.tick_label(g.y_axis, v, ys.tick)) for v in qt.axis_ticks(g.y_axis, ys))
        boxes.append((-st.tick_length - st.y_label_gap - numbers, -bold.ascent() / 2, 0.0, height))
        boxes.append((0.0, height, width, height + LABEL_GAP + 2 + max(qt.text_width(plain, x) for x in c["tree"]["labels"])))
        title_up = st.title_gap + big.descent()
        if g.category_legend:
            n = len(g.category_legend["entries"])
            title_up = qt.MV_TITLE_LEGENDS
            boxes.append((width, -qt.MV_TITLE_UP - legend.ascent(), width + qt.MV_GAP + qt._entries_width(g, g.category_legend, st),
                          qt.MV_SIZE_FIRST + (n - 1) * qt.MV_SIZE_PITCH + 8))
    else:
        tick = st.tick_length + g.axis_width / 2
        rows, cols = c["trees"].get("rows"), c["trees"].get("columns")
        right = width + tick + LABEL_GAP + max(qt.text_width(plain, x) for x in c["rows"])
        boxes.append((-(rows["length"] + TREE_GAP + 2) if rows else 0.0, -(cols["length"] + TREE_GAP + 2) if cols else 0.0, right,
                      height + tick + LABEL_GAP + max(qt.text_width(plain, x) for x in c["cols"])))
        title_up = (cols["length"] if cols else 0.0) + 21.0
        if c["bar"]:
            c["bar_x"] = x = float(c["bar_at"]) * qt.DRAWN if c["bar_at"] else right + 18.0
            step, ticks = qt._heat_ticks(c["lo"], c["hi"], qt.MV_TICK_PARTS)
            numbers = max((qt.text_width(legend, qt.fmt_tick(v, step)) for v in ticks), default=0.0)
            boxes.append((x, -qt.MV_TITLE_UP - legend.ascent(), x + max(c["bar_width"] + LABEL_GAP + numbers,
                                                                        qt.text_width(legend, c["bar_title"])), height))
            title_up = max(title_up, qt.MV_TITLE_LEGENDS)
    if g.title:
        tw = qt.text_width(big, g.title, qt.TRACK_TEXT)
        boxes.append((width / 2 - tw / 2, -title_up - big.ascent(), width / 2 + tw / 2, 0.0))
    left, top = st.margin - min(b[0] for b in boxes), st.margin - min(b[1] for b in boxes)
    n = len(c["tree"]["labels"]) if c["kind"] == "dendrogram" else len(c["cols"])
    lay = qt.Layout(round(left + max(b[2] for b in boxes) + st.margin), round(top + max(b[3] for b in boxes) + st.margin),
                    (left, top, left + width, top + height), qt.Scale(-0.5, n - 0.5, 1.0, left, left + width),
                    qt.Scale(0.0, 1.0, 1.0, top + height, top), top - title_up)
    if c["kind"] == "dendrogram":
        lay.y = qt.y_scale(g, 0.0, g.y_axis.max, g.y_axis.tick or g.y_axis.max, top + height, top)
    lay.title_cx = left + width / 2 + qt._off(g, "title")[0]
    lay.title_baseline += qt._off(g, "title")[1]
    return lay


def draw(p, g: Graph, lay, st) -> None:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QLinearGradient, QPen

    from . import qt

    c = g.cluster
    left, top, right, bottom = lay.plot
    bold, plain, legend, big = _fonts(g, st)
    ink = QPen(qt._qcolor(BLACK), g.axis_width)
    ink.setCapStyle(Qt.FlatCap)
    ink.setJoinStyle(Qt.MiterJoin)
    hw = g.axis_width / 2

    def branches(tr, place) -> None:  # place(leaf position, height) -> a page point
        for at, low, high, mid, rgba in tr["links"]:
            pen = QPen(qt._qcolor(rgba), 1.0)
            pen.setCapStyle(Qt.SquareCap)
            p.setPen(pen)
            p.drawPolyline([place(at, low), place(at, high), place(mid, high)])

    def upright(x: float, y: float, text: str) -> None:  # reads bottom up, ending at y
        m = qt._metrics(plain)
        p.save()
        p.translate(x + m.capHeight() / 2, y + qt.text_width(m, text))
        p.rotate(-90)
        qt.draw_text(p, 0.0, 0.0, text)
        p.restore()

    p.setBrush(Qt.NoBrush)
    if c["kind"] == "dendrogram":
        tr = c["tree"]
        pitch = (right - left - 2 * PAD) / len(tr["labels"])
        branches(tr, lambda k, h: QPointF(left + PAD + (k + 0.5) * pitch, lay.y(h)))
        p.setPen(ink)
        p.drawLine(QPointF(left, top - hw), QPointF(left, bottom + hw))
        m = qt._metrics(bold)
        qt.set_font(p, bold)
        for v in qt.axis_ticks(g.y_axis, lay.y):
            p.setPen(ink)
            p.drawLine(QPointF(left - st.tick_length, lay.y(v)), QPointF(left, lay.y(v)))
            text = qt.tick_label(g.y_axis, v, lay.y.tick)
            p.setPen(qt._qcolor(g.y_axis.label_style.color))
            qt.draw_text(p, left - st.tick_length - st.y_label_gap - qt.text_width(m, text), lay.y(v) + m.capHeight() / 2, text)
        qt.set_font(p, plain)
        p.setPen(qt._qcolor(g.x_axis.label_style.color))
        for k, text in enumerate(tr["labels"]):
            upright(left + PAD + (k + 0.5) * pitch, bottom + LABEL_GAP + 2, text)
        if g.category_legend:
            qt._draw_entries(p, g, g.category_legend, right + qt.MV_GAP, top, st)
    else:
        nr, nc = len(c["rows"]), len(c["cols"])
        cw, ch = (right - left) / nc, (bottom - top) / nr
        span = (c["hi"] - c["lo"]) or 1.0
        p.setPen(Qt.NoPen)
        for i, row in enumerate(c["values"]):
            for j, v in enumerate(row):
                p.setBrush(qt._qcolor(qt.colormap(c["cmap"], (v - c["lo"]) / span)))
                p.drawRect(QRectF(left + j * cw, top + i * ch, cw + 0.3, ch + 0.3))
        p.setBrush(Qt.NoBrush)
        off = hw + TREE_GAP
        if "rows" in c["trees"]:
            tr = c["trees"]["rows"]
            branches(tr, lambda k, h: QPointF(left - off - h / tr["end"] * tr["length"], top + (k + 0.5) * ch))
        if "columns" in c["trees"]:
            tc = c["trees"]["columns"]
            branches(tc, lambda k, h: QPointF(left + (k + 0.5) * cw, top - off - h / tc["end"] * tc["length"]))
        p.setPen(ink)
        p.drawRect(QRectF(left, top, right - left, bottom - top))
        tick, m = st.tick_length, qt._metrics(plain)
        qt.set_font(p, plain)
        for i, name in enumerate(c["rows"]):
            y = top + (i + 0.5) * ch
            p.setPen(ink)
            p.drawLine(QPointF(right, y), QPointF(right + tick, y))
            p.setPen(qt._qcolor(g.y_axis.label_style.color))
            qt.draw_text(p, right + tick + LABEL_GAP, y + m.capHeight() / 2, name)
        for j, name in enumerate(c["cols"]):
            x = left + (j + 0.5) * cw
            p.setPen(ink)
            p.drawLine(QPointF(x, bottom), QPointF(x, bottom + tick))
            p.setPen(qt._qcolor(g.x_axis.label_style.color))
            upright(x, bottom + tick + LABEL_GAP, name)
        if c["bar"]:
            bar = QRectF(left + c["bar_x"], top, c["bar_width"], bottom - top)
            grad = QLinearGradient(QPointF(0, bottom), QPointF(0, top))
            for k in range(11):
                grad.setColorAt(k / 10, qt._qcolor(qt.colormap(c["cmap"], k / 10)))
            thin = QPen(qt._qcolor(BLACK), 0.5)
            p.setPen(thin)
            p.setBrush(grad)
            p.drawRect(bar)
            m = qt._metrics(legend)
            qt.set_font(p, legend)
            step, ticks = qt._heat_ticks(c["lo"], c["hi"], qt.MV_TICK_PARTS)
            for v in ticks:
                y = bottom - (v - c["lo"]) / span * (bottom - top)
                p.setPen(thin)
                p.drawLine(QPointF(bar.left(), y), QPointF(bar.left() + 4, y))
                p.drawLine(QPointF(bar.right() - 4, y), QPointF(bar.right(), y))
                p.setPen(qt._qcolor(BLACK))
                qt.draw_text(p, bar.right() + LABEL_GAP, y + m.capHeight() / 2, qt.fmt_tick(v, step))
            if c["bar_title"]:
                qt.draw_text(p, bar.left(), top - qt.MV_TITLE_UP, c["bar_title"])
    if g.title:
        qt.set_font(p, big)
        p.setPen(qt._qcolor(g.title_style.color))
        qt.draw_text(p, lay.title_cx - qt.text_width(qt._metrics(big), g.title, qt.TRACK_TEXT) / 2, lay.title_baseline,
                     g.title, qt.TRACK_TEXT)
