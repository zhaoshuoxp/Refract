"""Build a render Graph for a graph sheet of a Prism document: the data its
data sets point at (Prism's default graph for the table type, from
refract.render.build), then the graph's own settings as far as they are
decoded from its PCFF blob (docs/format/findings.md):

* texts (0x002C, in stream order): graph title, X title, Y title, right Y
  title, then one legend entry per data set; the placeholders "XTitle",
  "YTitle" and "Y1Title" are hidden titles (verified on the default graphs);
* axis range and major tick (0x8025, honoured when 0x00A5 says manual);
* colours (0x0852 property store, per data set: fill, symbol, error bar and
  bar border), converted from Generic RGB to sRGB (refract.render.color);
* text formatting (0x002D runs: 1 size, 2 style bits 1 bold / 2 italic,
  4 colour 0x00BBGGRR, 6 rotation in 0.1 deg) and tick / category label
  fonts (0x8025 main segment: +38 size, +42 style bits, +44 R G B), and the
  category label angle (X 0x8025 +26: 0 horizontal, 0x40 90 deg, 0x80 auto).

Everything else (plot type, symbol shapes and sizes, error-bar kind, axis
lengths, fonts) still comes from Prism's defaults.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import math
import struct
from dataclasses import replace
from statistics import NormalDist

from ..formats import prism_letters
from ..formats.pcff import fields as F
from ..formats.pcff import propstore as PS
from ..formats.pcff import walker
from ..model import dates
from ..model.document import DataSet, DataTable, Project
from ..stats import inputs as INP
from . import axis_marks as AM
from . import build, curves, rich
from .color import to_srgb
from .model import Axis, Graph, TextStyle

PLACEHOLDERS = {"XTitle", "YTitle", "Y1Title", "Y2Title"}


def _table_for(project: Project, uids: list[str], archive=None, fresh=None) -> DataTable | None:
    """The data table holding the graph's data sets, restricted to them (in
    the graph's order); for survival curves the analysis's input table, for
    graphs of other analysis results the result table as Prism last stored it
    (kind "result")."""
    for t in project.tables:
        mine = {ds.uid: ds for ds in t.datasets}
        sel = [mine[u] for u in uids if u in mine]
        if sel:
            idx = [t.datasets.index(ds) for ds in sel]
            return replace(t, datasets=[t.datasets[i] for i in idx])
    s = _result_sheet(uids, archive)
    if s is None or any(t.sheet_uid and t.sheet_uid == s["uid"] and not t.is_result for t in project.tables):
        return None  # (data sets of a table, deleted since the file was saved)
    t = _input_table(project, s, archive)
    if t is not None and t.kind == "multivariable":  # survival curves are drawn from the table the analysis read
        from .result_tables import Fresh

        t = (fresh or Fresh(project, archive)).survival(s["uid"], t)
    if t is not None and t.kind == "survival":
        return _curves_table(t, s, uids, archive)
    return _result_table(s, uids, archive, fresh)


def _curves_table(t: DataTable, sheet: dict, uids: list[str], archive) -> DataTable:
    """A survival analysis's input table with the fen ids of the curves it
    wrote (what the graph's plots name), the groups the graph shows."""
    view = _result_table(sheet, uids, archive)
    fens = {(ds.title or ""): ds.fen for ds in view.datasets} if view is not None else {}
    sets = [replace(ds, fen=fens[ds.title or ""]) for ds in t.datasets if (ds.title or "") in fens]
    return replace(t, datasets=sets) if view is not None and len(sets) == len(view.datasets) else t


HEAT_LABELS = 27  # 0x8025 +27 of a heat map's first Y segment: 1 numbers, else the row titles
HEAT_LETTERS = 0x01  # 0x80F4 +168 of a heat map: letters below the columns, else the data sets' titles
HIDDEN_AXES_WIDTH = 1.0  # pt: the frame of a heat map whose axes have no line of their own (E-heat-real)


def _heat_settings(g: Graph, t: DataTable, ch, rect, objs: dict, use_cached: bool) -> None:
    """A heat map's names, size, line width and colour bar as Prism has them (E-heat-real): the bar is the 0x80FA of
    type 16 (+10 its box), its labels those of type 2 (their texts by id in 0x00F9 +60: 1, id, 1/600 inch from the
    bar's top; +56 their number)."""
    h = g.heatmap
    segs = [c.payload for c in F.axis_settings(ch) if c.payload and len(c.payload) > HEAT_LABELS]
    own = next((c.payload for c in ch if c.tag == 0x80F4 and c.payload and len(c.payload) >= 184), None)
    if own is not None:
        if not own[168] & HEAT_LETTERS:
            h["cols"] = [ds.title or "" for ds in t.datasets][:len(h["cols"])]
        decimals, = struct.unpack_from("<i", own, 128)  # the cells' values written in them; -1: not
        size, = struct.unpack_from("<f", own, 180)
        if 0 <= decimals <= 15 and 1 <= size <= 200:
            h["values_shown"] = (decimals, round(size, 2))
    if len(segs) > 3 and segs[3][HEAT_LABELS] != 1:
        titles = t.row_titles.subcolumns[0] if t.row_titles is not None and t.row_titles.subcolumns else []
        h["rows"] = [titles[r] if r < len(titles) else "" for r in _heat_rows(t, len(h["rows"]))]
    if rect is not None:
        h["size"] = ((rect[2] - rect[0]) * U, (rect[3] - rect[1]) * U)
    pen = AM.axis_pen(ch)
    g.axis_width = pen[0] if pen is not None else HIDDEN_AXES_WIDTH
    parts = [(k, c.payload) for k, c in enumerate(ch) if c.tag == 0x80FA and c.payload and len(c.payload) >= 26]
    bar = next((struct.unpack_from("<4h", p, 10) for _k, p in parts if p[0] == 16), None)
    if rect is None or bar is None or bar[2] <= bar[0] or bar[3] <= bar[1]:
        return
    h["bar"] = ((bar[0] - rect[2]) * U, (bar[1] - rect[1]) * U, (bar[2] - bar[0]) * U, (bar[3] - bar[1]) * U)
    at = next((c.payload for c in ch if c.tag == 0x00F9 and c.payload and len(c.payload) >= 60), b"")
    n = min(struct.unpack_from("<I", at, 56)[0], (len(at) - 60) // 12) if at else 0
    labels = [struct.unpack_from("<3I", at, 60 + 12 * k)[1:] for k in range(n)]
    labels = [(*objs[tid], y * U) for tid, y in labels if tid in objs]
    if labels:
        h["bar_style"] = labels[0][1]
        first = next((struct.unpack_from("<h", p, 18)[0] for _k, p in parts if p[0] == 2), None)
        if first is not None:
            h["bar_gap"] = (first - bar[2]) * U
        if use_cached:
            h["bar_labels"] = [(txt, y) for txt, _style, y in labels]


def _heat_rows(t: DataTable, n: int) -> list[int]:
    """The table's rows a heat map shows."""
    from .graph_types import kept_cells

    rows = kept_cells(t)[3]
    return rows if rows is not None and len(rows) == n else list(range(n))


def _more_tables(project: Project, uids: list[str], archive, t: DataTable, fresh=None, results=None) -> list[DataTable]:
    """The other tables an XY graph plots data sets of: more data tables and
    analysis results, e.g. the curve a fit wrote (computed here when Prism has
    not; one that cannot be computed from the edited data is left out)."""
    from .result_tables import Fresh

    left = [u for u in uids if u not in {ds.uid for ds in t.datasets}]
    out = []
    while left:
        x = next((x for x in project.tables if any(ds.uid == left[0] for ds in x.datasets)), None)
        if x is not None:
            x = replace(x, datasets=[ds for u in left for ds in x.datasets if ds.uid == u])
        else:
            sheet = _result_sheet(left, archive)
            try:
                x = _result_table(sheet, left, archive, fresh) if sheet is not None else None
                if x is None and sheet is not None and fresh is None:  # results not computed yet
                    x = _result_table(sheet, left, archive, Fresh(project, archive, results))
            except NotImplementedError:
                x = None
        done = {left[0]} if x is None else {ds.uid for ds in x.datasets}
        left = [u for u in left if u not in done]
        if x is not None and x.kind in ("xy", RESULT):
            out.append(replace(x, kind="xy"))
    return out


def _result_table(s: dict, uids: list[str], archive, fresh=None) -> DataTable | None:
    """The result sheet as Prism last stored it, or (`fresh`: result_tables.Fresh,
    after an edit) computed from the current data."""
    from ..formats.prism_reader import read_table

    view = fresh.table(s["uid"]) if fresh is not None else read_table(archive, s["uid"], [])
    mine = {ds.uid: ds for ds in view.datasets}
    sel = [mine[u] for u in uids if u in mine]
    if not any(v.strip() for ds in sel for sub in ds.subcolumns for v in sub):  # results Prism has not computed
        return None
    return replace(view, datasets=sel, kind=RESULT)


RESULT = "result"


def _identity(t: DataTable) -> DataTable:
    """The diagonal of a ROC curve, from 0 to 1 or 100 %."""
    top = "1" if all(v is None or v <= 1 for v in t.x_values()) else "100"
    ends = [["0", top]]
    return DataTable("", "xy", "y_single", [DataSet("", ends, fen=IDENTITY)], 2, x=DataSet("", ends, role="X"))


def _result_sheet(uids: list[str], archive) -> dict | None:
    """The analysis result sheet holding a graph's first data set."""
    if archive is None or not uids:
        return None
    return archive.derived(_sheet_of_sets).get(uids[0])


def _sheet_of_sets(archive) -> dict[str, dict]:
    """Every data set uid -> its data sheet's sheet.json."""
    out: dict[str, dict] = {}
    for n in archive.names():
        if n.startswith("data/sheets/") and n.endswith("/sheet.json"):
            s = json.loads(archive.read(n))
            for u in (s.get("table") or {}).get("dataSets", []):
                out.setdefault(u, s)
    return out


def _input_table(project: Project, sheet: dict, archive=None) -> DataTable | None:
    """The data table at the start of the analyses that wrote a result sheet."""
    from .result_tables import input_table

    return input_table(project, archive, sheet["uid"])


ESTIMATION_VIEW = ":Estimation Plot"


SPACED = ("bar", "scatter", "box", "violin", "floating")
EDGE = 0.5  # the axis's ends -> the first and last bar, in bar widths, unless the stored width says otherwise


def _spacing(g: Graph, plots: list[dict], head: bytes | None, length: int, kind: int) -> bool:
    """Where the bars (columns, boxes, points) of a graph with categories are (E-bar-spacing), in bar widths:
    0x0013 +18 the gap between bars in percent, each data set's 0x8028 +102 in percent of that gap, +36 what is
    added between groups, +47 bit 0x40: a group has no room for its missing values. +16 is a bar's width when Prism
    drew it, which gives the room at the ends. False: spaced by the graph's own type."""
    extra = g.series[len(plots):]
    if plots and extra and g.family == "grouped" and not any(v is not None for s in extra for v in s.ys):
        g.series = g.series[:len(plots)]  # an empty data set that is not on the graph takes no room
    if head is None or len(head) < 48 or not length or g.x_columns_length or g.places or g.heatmap is not None or \
            kind == XY_KIND or not g.series or len(plots) != len(g.series) or any(s.kind not in (*SPACED, "points") for s in g.series):
        return False
    width, gap, apart = (struct.unpack_from("<H", head, k)[0] for k in (16, 18, 36))
    gap, apart, rows = gap / 100, apart / 100, len(g.series[0].xs)
    if gap > 5 or apart > 10 or any(len(s.xs) != rows for s in g.series):
        return False
    slots: list[list[int]] = []  # the data sets at each place of a group
    for j, ps in enumerate(plots):
        slots[-1].append(j) if slots and ps["arrange"] == OVERLAID else slots.append([j])
    after = [gap * plots[x[-1]]["gap_after"] for x in slots]
    one_row = len(g.categories) == len(g.series) and [s.xs[0] for s in g.series] == [float(j) for j in range(len(plots))]
    apart_sets = g.family == "grouped" and rows > 1 and len(plots) > 1 and all(ps["arrange"] == 0 for ps in plots)
    if apart_sets:  # separated: each data set a block of every row
        slots = [[j] for j in range(len(plots))]
        groups = [[j] for j in range(len(plots)) for _ in range(rows)]
        between = [gap + (apart if k % rows == 0 else 0.0) for k in range(1, len(groups))]
    elif g.family == "column" or (rows == 1 and one_row):
        if rows != 1 or len(slots) != len(g.series):
            return False
        groups = [[k] for k in range(len(slots))]
        between = [after[k - 1] + (apart if plots[k]["arrange"] == 0 and g.family == "grouped" else 0.0) for k in range(1, len(slots))]
    else:
        def shown(r: int, k: int) -> bool:
            return any(g.series[j].ys[r] is not None or r < len(g.series[j].points) and g.series[j].points[r] for j in slots[k])

        full = list(range(len(slots)))
        groups = [([k for k in full if shown(r, k)] or full) if head[47] & 0x40 else full for r in range(rows)]
        between = [after[-1] + (apart if len(slots) > 1 else 0.0)] * (rows - 1)
    at: dict[tuple[int, int], float] = {}
    middles, x = [], 0.0
    for r, group in enumerate(groups):
        x += 1 + between[r - 1] if r else 0.0
        first = x
        for n, k in enumerate(group):
            x += 1 + after[group[n - 1]] if n else 0.0
            at[r, k] = x
        middles.append((first + x) / 2)
    end = (length / width - x - 1) / 2 if width else -1.0
    loose = length / width ** 2 / 2 + 0.02 if width else 0.0  # the width is a whole number
    if not 0 <= end <= 1.5 or abs(end - EDGE) <= loose:
        end = EDGE
    unit = (middles[-1] - middles[0]) / (len(middles) - 1) if len(middles) > 1 else 1 + gap + apart
    places = [(m - middles[0]) / unit for m in middles]
    if any(abs(p - i) > 1e-6 for i, p in enumerate(places)):
        g.places = places
    g.x_slots = (x + 1 + 2 * end) / unit, (middles[0] + 0.5 + end) / unit
    if apart_sets:
        g.categories = g.categories * len(plots)
        at = {(r % rows, k): x for (r, k), x in at.items()}
    for k, sets in enumerate(slots):
        for j in sets:
            s = g.series[j]
            if len(groups) == len(plots) and rows == 1:
                s.xs = [(at[j, k] - middles[0]) / unit]
            else:
                s.xs = [(at.get((r, k), middles[r]) - middles[0]) / unit for r in range(rows)]
            if s.kind in SPACED:
                s.width = 1 / unit
    return True


def _bar_gap(g: Graph, head: bytes | None) -> None:
    """The gap between columns, 0x0013 +18 in percent of a bar's width (50: Prism's default)."""
    gap = struct.unpack_from("<H", head, 18)[0] / 100 if head is not None else 0.5
    if gap == 0.5 or gap > 5 or g.bar_gap == 0 or not (g.family == "column" or g.x_as_columns):
        return
    g.bar_gap = gap
    for s in g.series:
        if s.kind in ("bar", "scatter", "box", "violin", "floating"):
            s.width = 1 / (1 + gap)


def _estimation_view(project: Project, uids: list[str], archive=None):
    """(view table, paired, confidence level) when the graph plots a t test's
    estimation-plot view (an analysis view sheet titled "<analysis>:Estimation
    Plot" with three data sets), else None."""
    if archive is None or not uids:
        return None
    from ..formats.prism_reader import read_table

    for n in archive.names():
        if n.startswith("data/sheets/") and n.endswith("/sheet.json"):
            s = json.loads(archive.read(n))
            if uids[0] not in s.get("table", {}).get("dataSets", []):
                continue
            title = s.get("title", "")
            if not title.endswith(ESTIMATION_VIEW) or len(s["table"]["dataSets"]) < 3:
                return None
            a = next((a for a in project.analyses if title.startswith(a.title + ":")), None)
            content = (a.parameters.get("content") or {}) if a is not None else {}
            paired = content.get("experimentalDesign") == "PAIRED_T_TEST"
            level = content.get("confidenceLevel") or 95
            level = level / 100 if level > 1 else level
            return read_table(archive, s["uid"], []), paired, level, a
    return None


def estimation_from_data(project: Project, a, view: DataTable, level: float) -> DataTable | None:
    """The estimation view recomputed from the analysis's input data as it is
    now (after edits): its two data sets (grouped tables: each row's mean, as
    Prism analyses them), and B - A: each subject's difference (paired), or
    the difference of the means with its t confidence interval (unpaired:
    pooled SD; Welch: Welch's SE and df)."""
    import math

    from ..model.document import DataSet
    from ..stats._scipy import stats

    if a is None or not a.input_sheets:
        return None
    t = next((x for x in project.tables if x.sheet_uid == a.input_sheets[0]), None)
    if t is None:
        return None
    shaped = INP.mv_design(a.analysis_class, a.parameters.get("content") or {}, t)
    if shaped is not None and len(shaped.datasets) == 2:  # a Multiple variables table: the groups it compares
        t, idx = shaped, [0, 1]
    else:
        idx = [next((j for j, d in enumerate(t.datasets) if d.uid == u), None) for u in a.input_datasets[:2]]
    if len(idx) < 2:
        return None
    if None in idx:
        return None

    def col(j: int) -> list[float | None]:
        out = []
        for r in range(t.n_rows):
            vals = [t.values(j, s)[r] for s in range(t.subcolumns_per_dataset)
                    if r < len(t.values(j, s)) and t.values(j, s)[r] is not None]
            out.append(sum(vals) / len(vals) if vals else None)
        return out

    ca, cb = col(idx[0]), col(idx[1])
    design = (a.parameters.get("content") or {}).get("experimentalDesign")
    if design == "PAIRED_T_TEST":
        diff = [(y - x) if x is not None and y is not None else None for x, y in zip(ca, cb, strict=True)]
    else:
        va, vb = [x for x in ca if x is not None], [x for x in cb if x is not None]
        if len(va) < 2 or len(vb) < 2:
            return None
        ma, mb = sum(va) / len(va), sum(vb) / len(vb)
        sa = sum((x - ma) ** 2 for x in va) / (len(va) - 1)
        sb = sum((x - mb) ** 2 for x in vb) / (len(vb) - 1)
        if design == "WELCH_T_TEST":
            se = math.sqrt(sa / len(va) + sb / len(vb))
            df = (sa / len(va) + sb / len(vb)) ** 2 / ((sa / len(va)) ** 2 / (len(va) - 1)
                                                       + (sb / len(vb)) ** 2 / (len(vb) - 1))
        else:
            df = len(va) + len(vb) - 2
            sp = ((len(va) - 1) * sa + (len(vb) - 1) * sb) / df
            se = math.sqrt(sp * (1 / len(va) + 1 / len(vb)))
        h = float(stats.t.ppf(0.5 + level / 2, df)) * se
        diff = [mb - ma - h, mb - ma, mb - ma + h]

    def text(vs):
        return [["" if v is None else repr(float(v)) for v in vs]]

    n = max(len(ca), len(diff))
    sets = [DataSet(view.datasets[k].title if k < len(view.datasets) else "", text(v)) for k, v in
            enumerate((ca, cb, diff))]
    return DataTable(view.title, "view", "y_single", sets, n)
    return None


def _store(chunks) -> PS.Dict | None:
    for c in chunks:
        if c.tag == PS.TAG and c.payload and c.payload[:4] == b"Zval":
            return PS.decode_payload(c.payload)[0]
    return None


def _rgba(v) -> tuple[int, int, int, int] | None:
    if isinstance(v, PS.Scalar) and len(v.raw) == 4:
        return to_srgb(tuple(v.raw))
    return None


def plot_colors(store: PS.Dict | None) -> list[dict[str, tuple[int, int, int, int]]]:
    """Per plotted data set (SEDObject_Array entries with an XYPlot_Map, in
    order): {fill, symbol, symbol_border, error, bar_border, line}."""
    out = []
    arr = store.get("SEDObject_Array") if store is not None else None
    for obj in (arr.items if isinstance(arr, PS.Array) else []):
        plot = obj.get("XYPlot_Map") if isinstance(obj, PS.Dict) else None
        if not isinstance(plot, PS.Dict):
            continue
        names = {"fill": "PCFF_Plot::fillcolor", "symbol": "PCFF_Plot::symbolcolor",
                 "symbol_border": "PCFF_Plot::symbolBorderColor", "error": "PCFF_Plot::errorcolor",
                 "bar_border": "PCFF_Plot::BarBoxBordercolor", "line": "PCFF_Plot::connectlinecolor",
                 "pattern": "PCFF_Plot::patterncolor"}
        out.append({k: c for k, n in names.items() if (c := _rgba(plot.get(n))) is not None})
    return out


def plot_area_fill(store: PS.Dict | None) -> tuple[int, int, int, int] | None:
    """The colour behind the data: the fill of the first SEDObject, the plot's frame (E-axis-marks)."""
    arr = store.get("SEDObject_Array") if store is not None else None
    first = arr.items[0] if isinstance(arr, PS.Array) and arr.items else None
    return _rgba(first.get("PCFF_FillStyle::fillcolor")) if isinstance(first, PS.Dict) and first.get("XYPlot_Map") is None \
        else None


def page_fill(store: PS.Dict | None) -> tuple[int, int, int, int] | None:
    """The page's colour; None: white, or none."""
    c = _rgba(store.get("PCFF_Graph::bkgndcolor")) if store is not None else None
    return c if c is not None and c[3] and c[:3] != (255, 255, 255) else None


def label_colors(store: PS.Dict | None) -> list[tuple[int, int, int, int] | None]:
    """The labels' colour of the X, Y and right Y axes: their first segments' (0x8025 +44 is a copy, not always
    kept up)."""
    axes = store.get("IPGAxis_Array") if store is not None else None
    out = []
    for segs in axes.items if isinstance(axes, PS.Array) else []:
        first = segs.items[0] if isinstance(segs, PS.Array) and segs.items else None
        c = _rgba(first.get("IPGAxSeg::textcolor")) if isinstance(first, PS.Dict) else None
        out.append(c if c is not None and c[3] else None)
    return out


def slice_fills(store: PS.Dict | None) -> list[tuple[int, int, int, int]]:
    """Pie slices' fills (PCFF_PieSlice_Array of the pie plot), sRGB."""
    arr = store.get("SEDObject_Array") if store is not None else None
    for obj in (arr.items if isinstance(arr, PS.Array) else []):
        plot = obj.get("XYPlot_Map") if isinstance(obj, PS.Dict) else None
        sl = plot.get("PCFF_PieSlice_Array") if isinstance(plot, PS.Dict) else None
        if isinstance(sl, PS.Array):
            return [c for x in sl.items if isinstance(x, PS.Dict) and (c := _rgba(x.get("PCFF_PieSlice::fillcolor"))) is not None]
    return []


def _pie_border(store: PS.Dict | None, name: str = "clOuterBorderColor") -> tuple[int, int, int, int] | None:
    arr = store.get("SEDObject_Array") if store is not None else None
    for obj in (arr.items if isinstance(arr, PS.Array) else []):
        plot = obj.get("XYPlot_Map") if isinstance(obj, PS.Dict) else None
        if isinstance(plot, PS.Dict) and plot.get(f"PCFF_PiePlotData::{name}") is not None:
            return _rgba(plot.get(f"PCFF_PiePlotData::{name}"))
    return None


def legend_entries(chunks) -> list[dict]:
    """Legend entries (0x8020 type 12) in order: their text object id (the
    0x802B among the children), the plot (0x002F: 0x8028 +0) or pie slice
    (0x00db +4) they stand for and whether the swatch is hidden (0x0084 byte 1 bit 0x02:
    PROVISIONAL, one pie whose legend labels the slices)."""
    import struct

    out = []
    for k, c in enumerate(chunks):
        if c.tag != 0x8020 or not c.payload or len(c.payload) < 10 or struct.unpack_from("<H", c.payload, 0)[0] != 12:
            continue
        e = {"text": None, "index": len(out), "swatch": True, "plot": None}
        for x in chunks[k + 1:k + 14]:
            if x.tag == 0x8020:
                break
            if x.tag == 0x802B and x.payload and e["text"] is None:
                e["text"] = struct.unpack_from("<H", x.payload, 0)[0]
            elif x.tag == 0x002F and x.payload and len(x.payload) >= 2:
                e["plot"] = struct.unpack_from("<H", x.payload, 0)[0]
            elif x.tag == 0x00DB and x.payload and len(x.payload) >= 8:
                e["index"] = struct.unpack_from("<I", x.payload, 4)[0]
            elif x.tag == 0x0084 and x.payload and len(x.payload) >= 2:
                e["swatch"] = not x.payload[1] & 0x02
        out.append(e)
    return out


def text_runs(payload: bytes) -> list[tuple[int, dict[int, int]]]:
    """0x002D: [(start, {attribute: value})] formatting runs of a text object
    (u16 runs; per run u16 count, u32 start, then (u16 id, u32 value)s)."""
    import struct

    n = struct.unpack_from("<H", payload, 0)[0]
    i, out = 2, []
    for _ in range(n):
        cnt, start = struct.unpack_from("<HI", payload, i)
        i += 6
        attrs = {}
        for _ in range(cnt):
            k, v = struct.unpack_from("<HI", payload, i)
            i += 6
            attrs[k] = v
        out.append((start, attrs))
    return out


UNSIZED = 10  # pt: a text whose runs give no size (Prism's exports: 14 texts)


def _style(attrs: dict[int, int]) -> TextStyle:
    c = attrs.get(4)
    color = to_srgb((c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF, 255)) if c is not None else (0, 0, 0, 255)
    bits = attrs.get(2, 0)
    return TextStyle(size=attrs.get(1, UNSIZED if attrs else None), bold=bool(bits & 1), italic=bool(bits & 2), color=color)


def rich_text(text: str, runs: list[tuple[int, dict[int, int]]]) -> str:
    """A stored text with the looks its formatting runs give its parts (attributes 1 size, 2 bold / italic bits,
    4 colour, 7 script: 1 super, -1 sub). A run gives what changes; the text's own style is its first run's."""
    if len(runs) < 2:
        return text
    first, now, parts = runs[0][1], {}, []
    for start, attrs in runs:
        now.update(attrs)
        bits, bits0 = now.get(2, 0), first.get(2, 0)
        script = now.get(7, 0)
        c = now.get(4)
        parts.append((start, rich.Look(
            1 if script == 1 else -1 if script == 0xFFFFFFFF else 0,
            None if bits & 1 == bits0 & 1 else bool(bits & 1),
            None if bits & 2 == bits0 & 2 else bool(bits & 2),
            now[1] / first[1] if now.get(1) and first.get(1) else 1.0,
            None if c is None or c == first.get(4, 0) else to_srgb((c & 0xFF, (c >> 8) & 0xFF, (c >> 16) & 0xFF, 255)))))
    return rich.from_runs(text, parts)


def _flat(box: tuple[int, int, int, int]) -> bool:
    """A Y title's box wider than high: it reads left to right (the text run's angle is not always stored)."""
    return box[2] - box[0] > 1.2 * (box[3] - box[1])


def hidden_texts(chunks) -> set[int]:
    """Ids of text objects whose graph object (0x8020 type 2) is hidden: its
    header byte +28 has bit 0x02 (verified: hidden titles "32 03", shown
    "30 01")."""
    import struct

    out = set()
    for k, c in enumerate(chunks):
        if c.tag == 0x8020 and c.payload and len(c.payload) >= 30 and struct.unpack_from("<H", c.payload, 0)[0] == 2:
            t = next((x for x in chunks[k + 1:k + 12] if x.tag == 0x802B and x.payload), None)
            if t is not None and c.payload[28] & 0x02:
                out.add(struct.unpack_from("<H", t.payload, 0)[0])
    return out


def _never_shown(ch: list) -> bool:
    """A graph Prism has not drawn yet: its Y axis still has the range every graph starts with, 0 to 100 by 10,
    and is automatic. Prism's own choice for such data has a tick of 20 (a survival graph's X axis can have 10)."""
    modes, sets = F.axis_modes(ch), F.axis_settings(ch)
    if len(modes) < 2 or len(sets) < 4:
        return False
    m, s = F.AxisMode.read(modes[1]), F.AxisSettings.read(sets[3])
    return not m.flags & (F.AxisMode.MANUAL_RANGE | F.AxisMode.MANUAL_TICK) and not s.log10 and \
        (s.min, s.max, s.major_tick) == (0.0, 100.0, 10.0)


def _derived(chunks, tid: int) -> bool:
    """A text Prism words itself (refract.formats.pcff.texts)."""
    import struct

    from ..formats.pcff import texts as TX

    i = TX.index(chunks, tid)
    return i is not None and bool(struct.unpack_from("<H", chunks[i].payload, 8)[0] & TX.AUTO)


def text_objects(chunks) -> dict[int, tuple[str, TextStyle]]:
    """Text objects by id (0x802B +0): (text, style of its first run); hidden
    ones have an empty text."""
    import struct

    from ..formats.pcff import texts as TX

    out = {}
    hidden = hidden_texts(chunks)
    for i, c in enumerate(chunks):
        if c.tag == 0x802B and c.payload and i + 1 < len(chunks) and chunks[i + 1].tag == F.TAG_TEXT:
            txt = TX.read(chunks, i)
            fmt = chunks[i + 2] if i + 2 < len(chunks) else None
            runs = text_runs(fmt.payload) if fmt is not None and fmt.tag == 0x002D and fmt.payload else []
            tid = struct.unpack_from("<H", c.payload, 0)[0]
            out[tid] = ("" if tid in hidden else rich_text(txt, runs), _style(runs[0][1] if runs else {}))
    return out


def object_angles(chunks, kind: int = 2) -> list[tuple[int | None, float]]:
    """(text id, degrees counterclockwise) of the text (2) or legend (12) objects: 0x0031, in tenths of a degree
    (E-text-angle)."""
    import struct

    out: list[tuple[int | None, float]] = []
    for k, c in enumerate(chunks):
        if c.tag != 0x8020 or not c.payload or struct.unpack_from("<H", c.payload, 0)[0] != kind:
            continue
        tid, angle = None, 0.0
        for x in chunks[k + 1:k + 14]:
            if x.tag == 0x8020:
                break
            if x.tag == 0x0031 and x.payload and len(x.payload) >= 4:
                angle = struct.unpack_from("<i", x.payload, 0)[0] / 10 % 360
            elif x.tag == 0x802B and x.payload:
                tid = struct.unpack_from("<H", x.payload, 0)[0]
        out.append((tid, angle))
    return out


def text_angles(chunks) -> dict[int, float]:
    """Text objects by id that are turned: degrees counterclockwise (attribute 6 of the first run, in tenths; the
    object's own angle where the run has none)."""
    out = {t: a for t, a in object_angles(chunks) if t is not None and 0.5 < a < 359.5}
    for c, _text, fmt in zip(chunks, chunks[1:], chunks[2:], strict=False):
        if c.tag == 0x802B and c.payload and fmt.tag == 0x002D and fmt.payload:
            runs = text_runs(fmt.payload)
            angle = (runs[0][1].get(6, 0) if runs else 0) / 10 % 360
            if 0.5 < angle < 359.5:
                out[struct.unpack_from("<H", c.payload, 0)[0]] = angle
    return out


def left_texts(chunks) -> set[int]:
    """Ids of the texts whose lines start at the left (0x002E, one paragraph: u16 0, u16 count, then (u16 id,
    u16 value)s; id 0x64 = 6 centred, absent left)."""
    out = set()
    for c, _text, _runs, para in zip(chunks, chunks[1:], chunks[2:], chunks[3:], strict=False):
        if c.tag == 0x802B and c.payload and para.tag == 0x002E and len(para.payload or b"") >= 4:
            n = struct.unpack_from("<H", para.payload, 2)[0]
            pairs = [struct.unpack_from("<2H", para.payload, 4 + 4 * k) for k in range(min(n, (len(para.payload) - 4) // 4))]
            if 0x64 not in dict(pairs):
                out.add(struct.unpack_from("<H", c.payload, 0)[0])
    return out


def text_styles(chunks) -> list[TextStyle]:
    """Style of each text object (its first run), in stream order."""
    out = []
    for i, c in enumerate(chunks):
        if c.tag == F.TAG_TEXT and i + 1 < len(chunks) and chunks[i + 1].tag == 0x002D and chunks[i + 1].payload:
            runs = text_runs(chunks[i + 1].payload)
            out.append(_style(runs[0][1] if runs else {}))
        elif c.tag == F.TAG_TEXT:
            out.append(TextStyle())
    return out


def _axis_label_style(payload: bytes) -> TextStyle:
    import struct

    size = struct.unpack_from("<H", payload, 38)[0]
    bits = payload[42]
    return TextStyle(size=size or None, bold=bool(bits & 1), italic=bool(bits & 2),
                     color=to_srgb((payload[44], payload[45], payload[46], 255)))


# 0x009c +133 plot style. 3: column tables, scatter of the values (Prism's
# default column graph); grouped tables, bars with the values (its default
# grouped graph). 7, 8: the mean as a symbol with error bars, no bars or
# individual values. 1, 2, 4, 5, 9: bars. XY: 0. (Corpus statistics, 285
# graphs; findings.md.)
COLUMN_SCATTER = {3, 7, 8}
SCATTER_STYLES = {7, 8}
SCATTER, MEANS, VALUES = 3, 7, 8  # 0x009C +133: the values; the mean as a symbol; the values without a centre
GROUPED_SCATTER_STEP = 2.6  # as graph_types draws a grouped scatter
XY_KIND = 0  # 0x0013 +14 of XY graphs, and of grouped ones drawn as points joined across the rows


# 0x8028 +59 a plot's centre (0 mean, 4 median), +12 its error bars, by centre (E-compare
# error probe: Prism's drawing of each code on column bars)
MEDIAN_CENTRES = (4, 5, 6, 7)
XY_AREA = 8  # on an XY plot: the area below its line filled
MEAN_PLOTS = {0: "mean", 1: "mean_sd", 2: "mean_sem", 3: "mean_ci", 4: "mean_range"}
MEDIAN_PLOTS = {0: "median", 3: "median_iqr", 4: "median_range"}
# neither centre line nor error bars (a bar still ends at the mean): the bundled QC graph, time line and
# scatter plot with bars samples
NO_CENTRE = 0x40
GEOMETRIC = 0x20  # 0x8028 +112: the geometric mean (both graphs of the bundled sample, no other corpus graph)
GEOMETRIC_PLOTS = {0: "geomean", 3: "geomean_ci"}  # +12, as for the mean
OVERLAID = 3  # 0x009C +32: drawn at the previous data set's place (bundled rainbow scatter, points and bars)
BUILT_PLOTS = ("mean_sd", "mean_sem", "mean_ci")  # drawn by build from the error kind


def _plot_choice(head: bytes | None) -> str | None:
    """The plot's centre and error bars as a Refract plot choice (None: unknown)."""
    if not head or len(head) <= 59:
        return None
    centre = head[59] & 0x7F  # +59 bit 0x80: set by Prism on horizontal graphs (E-compare re-save)
    if centre & NO_CENTRE and centre & 0x3F == 0:
        return "none"
    if centre == 0 and len(head) > 112 and head[112] & GEOMETRIC and head[12] in GEOMETRIC_PLOTS:
        return GEOMETRIC_PLOTS[head[12]]
    if centre in MEDIAN_CENTRES:
        return MEDIAN_PLOTS.get(head[12], "median")
    return MEAN_PLOTS.get(head[12]) if centre in (0, 1, 2, 3) else None


# 0x009C +32: how a grouped plot sits with the next data set's (E-types: Prism's interleaved graphs
# 0, 1, 1, ...; separated 0, 0, ...; stacked 2, ..., 2, 0)
BESIDE, STACKED = 1, 2
EACH = 0x10  # 0x8028 +58: every replicate plotted (XY; E-types)
TAG_PIE = 0x80D6  # a pie's own settings: without it a plot of style 9 is no pie (E-compare style probe)
GROUPED_KINDS = (1, 2)  # 0x0013 +14: one group of marks per row, upright or horizontal, whatever the table's kind
HEAT_MAP = 0x28  # 0x0013 +42: a heat map (99 of 99 graphs with the HEAT flag, and older ones without it)
HEAT = 0x02  # 0x009C +15 on a grouped plot: drawn as a heat map (E-types, one reference graph)
RIGHT_AXIS = 2  # 0x8028 +6: the plot's Y axis, 1 left, 2 right (every corpus graph with a right axis, no other)
VECTOR = 5  # 0x009C +8: a line between the points with an arrow head (the bundled vector plot; drawn without the head)
BAR_SYMBOL = 15  # 0x8028 +60: the symbol is a bar from the axis (XY bars; E-types)
# 0x0013 +42 of a survival graph: the wizard's choice (E-types, Prism's own graph of each)
SURVIVAL_TYPES = {11: "surv_ticks", 12: "surv_points", 14: "surv_steps_symbols", 16: "surv_inverted_ticks",
                  17: "surv_inverted_points"}
SPREAD_OUT = 1  # 0x009C +268: points that would overlap are set side by side; else all lie on one line (the bundled QC
# graph and scatter plot with bars, and every before-after graph)
BAR_STYLES = (1, 2, 5)  # 0x009C +133 of bars; 2 on horizontal graphs (E-types round 2)


def plot_settings(chunks) -> list[dict]:
    """Per data-set plot object (0x8020 type 9, in order): from its 0x009c
    record +133 plot style, +66 individual points (0 = shown, 255 = not:
    68/70 and 176/181 corpus graphs), +81 symbol size code (diameter 1.58 pt
    per step: 3 -> 4.73, 4 -> 6.32, 97 %), and from its 0x8028 header: +94
    the bar border (0 none, 8.. -> (code - 7) * 0.72 pt; PROVISIONAL), +12 the
    error bars (1 SD, 2 SEM; 3 CI provisional), +8 their direction (2 both,
    0 away from the baseline) and +10 = 0 none (provisional) - from 43
    graphs labelled by their PDFs' error-bar lengths; +112 bit 0x40: hidden. 0x009c +8 = 1: the
    means are connected (never set on the 293 corpus graphs whose PDF has no
    such line), +145 its width, coded like the bar border (27 of 27)."""
    out = []
    for k, c in enumerate(chunks):
        if c.tag != 0x8020 or not c.payload or c.payload[:2] != b"\x09\x00":
            continue
        head = rec = None
        for x in chunks[k + 1:k + 8]:
            if x.tag == 0x8028:
                head = x.payload
            elif x.tag == 0x009C and x.payload and len(x.payload) > 140:
                rec = x.payload
                break
        if rec is None:
            continue
        code = head[94] if head and len(head) > 94 else 0
        kind = {1: "sd", 2: "sem", 3: "ci"}.get(head[12], "sd") if head and len(head) > 12 else "sd"
        direction = "both"
        if head and len(head) > 10:
            direction = "none" if head[10] == 0 else {0: "up", 2: "both"}.get(head[8], "both")
        if head and len(head) > 112 and head[112] & 0x40:  # error bars hidden (14 of 15 such graphs, 0 of 115 others)
            direction = "none"
        style = rec[133]
        if style == BOX_STYLE and (rec[67] == VIOLIN or (head and len(head) > 126 and head[126] == VIOLIN)):
            style = VIOLIN  # a violin as Prism saves it: the box code in its drawing copies (E-compare)
        out.append({"id": struct.unpack_from("<H", head, 0)[0] if head and len(head) > 58 else None,
                    "in_legend": bool(head) and len(head) > 58 and bool(head[58] & 0x02),
                    # its text in the legend was edited; else it follows the data set's title (E-legend-text)
                    "own_text": bool(head) and len(head) > 58 and not head[58] & 0x08,
                    "style": style, "points": rec[66] == 0, "bar": bool(rec[15] & 0x10),
                    # the fields of the types read from Prism's own graphs (E-types)
                    "floating": rec[125:129] == b"\xff\xff\xff\xff", "arrange": rec[32],
                    "gap_after": struct.unpack_from("<H", head, 102)[0] / 100 if len(head or b"") > 103 else 1.0,
                    "each_line": rec[12] == 1, "each": bool(head) and len(head) > 60 and bool(head[58] & EACH),
                    "right": bool(head) and len(head) > 7 and head[6] == RIGHT_AXIS,
                    "bar_symbol": bool(head) and len(head) > 60 and head[60] == BAR_SYMBOL,
                    "heat": bool(rec[15] & HEAT) and rec[133] == 1, "error": kind, "direction": direction,
                    "symbol_size": 1.58 * rec[81] if 0 < rec[81] < 20 else None,
                    "size_code": rec[81] if 0 < rec[81] < 20 else None,
                    "border": 0.0 if code == 0 else (code - 7) * 0.72 if code >= 8 else None,
                    "symbol_border": (rec[157] - 7) * 0.72 if len(rec) > 157 and rec[157] >= 8 else None,
                    "connect": rec[8] in (1, VECTOR), "join": rec[8], "shape": rec[34],
                    # E-elements: the error bars' width code (as the border's), the hatch (drawn when its
                    # colour, +221, is opaque) and its colour
                    "error_width": (head[122] - 7) * 0.72 if head and len(head) > 122 and head[122] >= 8 else None,
                    "pattern": _pattern(rec),
                    "whiskers": WHISKERS.get(rec[WHISKERS_AT], "min_max"),
                    "plot": _plot_choice(head),
                    # a line's own colour (white: the connecting line's), a fitted curve's band
                    "line_own": to_srgb((*rec[16:19], 255)) if rec[13] != 2 and rec[16:19] != b"\xff\xff\xff" else None,
                    "band_fill": rec[13] == 1, "band_low": rec[13] & 0x7F, "band_dash": rec[15] == 0x20,
                    "area": bool(head) and len(head) > 59 and head[59] == XY_AREA,
                    "pie": head[99] if head and len(head) > 99 else 0,
                    "lined": len(rec) > 268 and not rec[268] & SPREAD_OUT,
                    "nudge": struct.unpack_from("<2d", head, 128) if head and len(head) >= 144 else (0.0, 0.0),
                    "fen": int.from_bytes(rec[313:317], "little", signed=True) if len(rec) >= 317 else None, "line_width": 0.36 if rec[145] == 7 else (rec[145] - 7) * 0.72 if rec[145] >= 8 else None})
    return out


def _pattern(rec: bytes) -> str | None:
    """The hatch code 0x009C +85 as a pattern name (graph() draws it only with an opaque pattern colour)."""
    from ..formats.graph_patch import PATTERN_CODES

    return next((k for k, v in PATTERN_CODES.items() if v == rec[85]), None) if len(rec) > 85 else None


def plot_rect(chunks) -> tuple[int, int, int, int] | None:
    """0x0013 +0: the plot rectangle (x0, y0, x1, y1) in 1/600 inch, page
    coordinates, y down (verified: 1800 x 1200 for Prism's default XY graph)."""
    import struct

    for c in chunks:
        if c.tag == F.TAG_GRAPH_KIND and c.payload and len(c.payload) >= 8:
            r = struct.unpack_from("<4h", c.payload, 0)
            return r if r[2] > r[0] and r[3] > r[1] else None
    return None


def object_boxes(chunks, kind: int) -> list[tuple[int, int, int, int]]:
    """Boxes (x0, y0, x1, y1; 1/600 inch) of the graph objects (0x8020) of a
    type: 2 text, 8 axis, 9 data-set plot, 10 frame, 12 legend entry."""
    import struct

    out = []
    for c in chunks:
        if c.tag == 0x8020 and c.payload and len(c.payload) >= 10 and struct.unpack_from("<H", c.payload, 0)[0] == kind:
            out.append(struct.unpack_from("<4h", c.payload, 2))
    return out


PICTURE, EMBEDDED = 4, 13  # 0x8020 types
OUTDATED = "Results table: update it in Prism"


def pictures(chunks, rect, archive, uid: str | None, current: bool = True) -> list[dict]:
    """Pictures (0x8020 type 4) and result tables or other programs' objects (type 13) placed on the graph,
    as annotations: a 0x20C7 names one in the sheet's mediaCollection, a bitmap or a Windows metafile. The
    object's third box holds it, 0x0022 its frame's line. current False: the data were edited, so the
    drawing Prism keeps of a table no longer holds; its place says so, unless what it shows can be told
    (refract.render.placed_tables). table: the archive entry of a results table's drawing."""
    import json
    import struct

    out, media = [], None
    for k, c in enumerate(chunks):
        if c.tag != 0x8020 or not c.payload or len(c.payload) < 26 or struct.unpack_from("<H", c.payload, 0)[0] not in (PICTURE, EMBEDDED):
            continue
        table = struct.unpack_from("<H", c.payload, 0)[0] == EMBEDDED
        own = {}
        for x in chunks[k + 1:k + 14]:
            if x.tag == 0x8020:
                break
            own.setdefault(x.tag, x.payload or b"")
        if len(own.get(0x20C7, b"")) < 4 or archive is None or not uid or not archive.has(f"graphs/{uid}/sheet.json"):
            continue
        if media is None:
            media = {m.get("fenID"): m for m in json.loads(archive.read(f"graphs/{uid}/sheet.json")).get("mediaCollection") or []}
        shown = media.get(struct.unpack_from("<I", own[0x20C7], 0)[0]) or {}
        name = next((n for ext in ("png", "jpg", "jpeg", "bmp", "tif", "tiff", "wmf") for r in shown.get("representations") or []
                     if archive.has(n := f"media/{r.get('uid')}.{ext}") and len(archive.read(n)) > 1), None)
        if name is None and not table:
            continue
        x0, y0, x1, y1 = struct.unpack_from("<4h", c.payload, 18)
        border, line = None, own.get(0x0022, b"")
        if len(line) >= 20 and line[0]:
            width = struct.unpack_from("<f", line, 16)[0]
            border = (width * U, (line[6], line[5], line[4], 255)) if 0 < width < 200 else None
        if x1 > x0 and y1 > y0:
            out.append({"kind": "picture", "data": archive.read(name) if name and (current or not table) else b"", "border": border,
                        "note": OUTDATED if table else "", **({"table": name} if name and table else {}),
                        "box": tuple((v - o) * U for v, o in zip((x0, y0, x1, y1), rect[:2] * 2, strict=True))})
    return out


def text_boxes(chunks) -> dict[int, tuple[int, int, int, int]]:
    """Boxes (1/600 inch, page coordinates) of the text objects (0x8020 type
    2), by text id (the 0x802B that follows)."""
    import struct

    out = {}
    for k, c in enumerate(chunks):
        if c.tag == 0x8020 and c.payload and len(c.payload) >= 10 and struct.unpack_from("<H", c.payload, 0)[0] == 2:
            for x in chunks[k + 1:k + 12]:
                if x.tag == 0x8020:
                    break
                if x.tag == 0x802B and x.payload:
                    out.setdefault(struct.unpack_from("<H", x.payload, 0)[0], struct.unpack_from("<4h", c.payload, 2))
                    break
    return out


U = 72 / 600  # points per file unit (1/600 inch)
TURNED = (-6.9, 2.6)  # a turned legend entry's box, bottom left -> its symbol's centre (pt; one real graph)
# symbol shape, 0x009c +34 (from 1600 symbols matched by colour in the corpus
# PDFs): 1-5 filled, 6-10 the same filled with a border; 0 none
SHAPES = {0: "none", 1: "square", 2: "triangle", 3: "triangle_down", 4: "diamond", 5: "circle",
          6: "square", 7: "triangle", 8: "triangle_down", 9: "diamond", 10: "circle"}
BORDERED = {6, 7, 8, 9, 10}
REVERSED_KINDS = {"xy", "survival"}
PIE_STYLE = 9  # 0x009c +133 on parts-of-whole tables; 0x8028 +99: 0 pie, 1 dot plot, 3 donut
DONUT_HOLE = 0.5
# 0x80D6 +20: the parts-of-whole chart (1 pie, 2 donut, 4 stacked bar, 5 percentage dot plot)
# - the one setting that differs between Prism's own pie and donut of the same table (E-donut)
PIE_PIE, PIE_DONUT, PIE_STACKED_BAR = 1, 2, 4  # 4: Prism's parts-of-whole stacked bar (E-types)
PIE_STACKED_BAR_H = 3  # the same on its side (E-types round 2)
DELETED = -3  # 0x009c +313 of a plot whose data set was deleted
IDENTITY = -1  # and of the diagonal of a logistic regression's ROC curve, which is no data set
UNKNOWN = "4294967295"  # an axis title Prism has not worked out yet (its results are not computed): the data set's
EMPTY_WIDTH = 144.0  # pt: the X axis of a graph without data
TEXT_PAD = 62.5  # text objects: box = line box padded by ~7.5 pt
# 0x0017 +46 and 0x00A5 +64: a probability axis, and its whole. 3 is "Probability (0..100%)" (Prism's own graph:
# the type reference); 4, between it and the times (5), is taken for the one of fractions (no file here has it)
PROBABILITY = {3: 100.0, 4: 1.0}
SD_MAX = 6.5  # standard deviations: no probability axis reaches further
TITLE_SNAP = 1.5  # graph title: stored height used within this of Prism's rule (pt)
BRACKET_INSET = 36  # brackets without an inner box: the bar runs this far inside the box top


AUTO = 0x4000  # 0x802B +8: a text Prism writes itself (refract.formats.pcff.texts)


STAR = "\u2731"  # Prism's own significance star, drawn in Zapf Dingbats


def comparison_label(text: str) -> str:
    """A comparison's stored label as Prism draws it. Prism's own star is a
    character outside the text's code page, there "?", one per star: "??" is
    two stars (every such label of the corpus and of a Prism 11 screenshot; a
    newer file also stores the text in UTF-8, refract.formats.pcff.texts). The
    label is what Prism decided, so it is not derived from the analysis again."""
    return STAR * len(text) if text and not text.strip("?") else text


def _styled_titles(t: DataTable, archive) -> DataTable:
    """The table with the looks its data sets' titles have in the file (data/sets/<uid>.json: a gene's name in
    italics); a title edited since is plain."""
    def styled(ds):
        name = f"data/sets/{ds.uid}.json"
        if not ds.title or not ds.uid or not archive.has(name):
            return ds
        raw = archive.read(name)
        if not any(k in raw for k in (b'"italic"', b'"fontWeight"', b'"baseline"', b'"fontStyle"')):
            return ds
        try:
            title = rich.from_json(json.loads(raw).get("title"), own=False)
        except (ValueError, AttributeError):
            return ds
        return replace(ds, title=title) if title == ds.title else ds

    return replace(t, datasets=[styled(ds) for ds in t.datasets])


def _placed_text(txt: str) -> str:
    """A free text as drawn: empty lines before its words move them down, those after them do not count."""
    lines = rich.lines(txt)
    while lines and not lines[-1].strip():
        lines.pop()
    if len(lines) == 1:
        return lines[0].strip()
    return rich.join("\n", lines)


def annotations(chunks, rect, used: set) -> list[dict]:
    """Lines and brackets (0x8020 type 3: a bracket's leg ends and its label's
    anchor in three 0x00d9 (+4 x, +8 y), the bar at the top of the object's
    inner box (+10; E-stars); a line's two ends; 0x0023 +0 width
    code, +4 R G B, +8 = 1 an arrow head), rectangles and ellipses (types 1,
    6: refract.formats.graph_objects) and free texts (type 2 objects that
    are no title), in points relative to the plot rectangle's top-left corner. Hidden objects (header +28 bit
    0x02, as hidden texts) are left out; a bracket (0x80D8) is followed by its
    label (comparison_label)."""
    import struct

    x0, y0 = rect[0], rect[1]
    hidden, letters = hidden_texts(chunks), prism_letters.text_ids(chunks)
    objs, turns, left = text_objects(chunks), text_angles(chunks), left_texts(chunks)
    out = []
    label_next = False  # the object before was a line or bracket: a text now is its label
    for k, c in enumerate(chunks):
        if c.tag != 0x8020 or not c.payload or len(c.payload) < 10:
            continue
        kind = struct.unpack_from("<H", c.payload, 0)[0]
        box = struct.unpack_from("<4h", c.payload, 2)
        kids = []
        for x in chunks[k + 1:k + 14]:
            if x.tag == 0x8020:
                break
            kids.append(x)
        is_label, label_next = label_next, False
        if kind == 3:
            if len(c.payload) > 28 and c.payload[28] & 0x02:  # hidden (Prism: comparisons not shown)
                continue
            label_next = any(x.tag == 0x80D8 for x in kids)
            ends = [struct.unpack_from("<2I", x.payload, 4) for x in kids if x.tag == 0x00D9 and x.payload and len(x.payload) >= 12]
            line = next((x.payload for x in kids if x.tag == 0x0023 and x.payload and len(x.payload) >= 8), None)
            code = struct.unpack_from("<H", line, 0)[0] if line else 8
            dash = line is not None and line[2] == 1
            color = to_srgb((line[4], line[5], line[6], 255)) if line else (0, 0, 0, 255)
            width = max(code - 7, 1) * 0.72 if code >= 8 else 0.72
            if len(ends) >= 3:  # a bracket: its legs' ends (and its label's anchor); the bar BRACKET_INSET
                bar = struct.unpack_from("<h", c.payload, 12)[0] if len(c.payload) >= 18 else 0  # its own box's top
                bar = bar if box[1] < bar < box[3] else box[1] + BRACKET_INSET
                (ax, ay), (bx, by), (lx, ly) = ends[:3]
                if not min(ax, bx) <= lx <= max(ax, bx) and min(ay, by) < ly < max(ay, by):  # upright, beside its ends
                    pts = [(ax, ay), (lx, ay), (lx, by), (bx, by)]
                else:
                    pts = [(ax, ay), (ax, bar), (bx, bar), (bx, by)]
            elif len(ends) == 2:  # a straight line: drawn, or Prism 11's pairwise comparison (E-elements)
                pts = [ends[0], ends[1]]
            else:
                continue
            heads = line[8] if line is not None and len(line) > 8 else 0  # 1: at the end, 3: at both ends
            out.append({"kind": "bracket", "points": [((x - x0) * U, (y - y0) * U) for x, y in pts],
                        "width": width, "color": color, "arrow": heads in (1, 3), "both": heads == 3, "dash": dash,
                        "bars": heads == 3 and len(line) > 12 and line[12] == 3})  # both ends: bars, not heads
        elif kind in (1, 6):  # a rectangle, an ellipse: their box, border (0x0022) and fill (0x0021)
            inner = struct.unpack_from("<4h", c.payload, 10) if len(c.payload) >= 18 else box
            border = next((x.payload for x in kids if x.tag == 0x0022 and x.payload and len(x.payload) >= 8), None)
            fill = next((x.payload for x in kids if x.tag == 0x0021 and x.payload and len(x.payload) >= 6), None)
            code = struct.unpack_from("<I", border, 0)[0] if border else 8
            out.append({"kind": "shape", "shape": {
                "kind": "rect" if kind == 1 else "ellipse",
                "x1": (inner[0] - x0) * U, "y1": (inner[1] - y0) * U, "x2": (inner[2] - x0) * U, "y2": (inner[3] - y0) * U,
                "width": (code - 7) * 0.72 if code >= 8 else 0.0,
                "color": to_srgb((border[4], border[5], border[6], 255)) if border else (0, 0, 0, 255),
                **({"fill": to_srgb((fill[2], fill[3], fill[4], 255))} if fill and fill[5] == 0 else {})}})
        elif kind == 2:
            t = next((x for x in kids if x.tag == 0x802B and x.payload), None)
            if t is None:
                continue
            tid = struct.unpack_from("<H", t.payload, 0)[0]
            if tid in used or tid in hidden or tid not in objs:
                continue
            txt, style = objs[tid]
            txt = _placed_text(txt)
            if is_label:
                txt = comparison_label(txt.replace("\r", "\n"))
                if out and out[-1]["kind"] == "bracket" and len(t.payload) >= 10 and \
                        struct.unpack_from("<H", t.payload, 8)[0] & AUTO:
                    out[-1]["comparison"] = True  # Prism's own label: an analysis's comparison, not a drawn bracket
            if txt and txt not in PLACEHOLDERS:
                a = {"kind": "text", "cx": ((box[0] + box[2]) / 2 - x0) * U, "top": (box[1] + TEXT_PAD - y0) * U,
                     "text": rich.join("\n", [x.strip(" \t") for x in rich.lines(txt)]), "style": style,
                     **({"letters": True} if tid in letters else {})}
                if turns.get(tid):
                    a["angle"], a["cy"] = turns[tid], ((box[1] + box[3]) / 2 - y0) * U
                    if turns[tid] % 90:  # the box is the level text's: the turned one starts at the same top
                        w, h, r = (box[2] - box[0]) * U, (box[3] - box[1]) * U, math.radians(turns[tid])
                        a["cy"] = (box[1] - y0) * U + (w * abs(math.sin(r)) + h * abs(math.cos(r))) / 2
                elif "\n" in a["text"] and tid in left:
                    a["left"] = (box[0] + TEXT_PAD - x0) * U
                border = next((x.payload for x in kids if x.tag == 0x0022 and x.payload and len(x.payload) >= 8), None)
                code = struct.unpack_from("<I", border, 0)[0] if border else 0
                if code >= 8:  # a text box's border (E-elements: Prism's own text box, code 9)
                    a["frame"] = ((code - 7) * 0.72, to_srgb((border[4], border[5], border[6], 255)))
                out.append(a)
    return out


def _data_uids(project: Project, gs, plots: list[dict]) -> list[str]:
    """The graph's data sets: the sheet's inputDataSets, or else the ones its
    plots name by fen id (0x009c +313; equals the input data sets' fen on 300
    of 301 graphs), in the table's order."""
    uids = list(gs.input_datasets)
    if not uids and plots:
        order = [ds for tb in project.tables for ds in tb.datasets]
        want = {ps["fen"] for ps in plots}
        uids = [ds.uid for ds in order if ds.fen is not None and ds.fen in want]
    return uids


LABEL_ANGLES = {0x00: 0.0, 0x40: 90.0, 0x80: 45.0}  # 0x8025 +26, its top two bits (E-label-angle)


def _label_angle(ch: list, use_cached: bool) -> tuple[float | None, float | None]:
    """The X labels' angle: (as set, None), or, where Prism chooses it (0x00AD +29 bit 0x04), (None, what it chose
    when it drew the graph)."""
    k = next(i for i, c in enumerate(ch) if c.tag == F.TAG_AXIS_SETTINGS and c.payload)
    angle = LABEL_ANGLES.get(ch[k].payload[26] & 0xC0)
    more = next((c.payload for c in ch[k + 1:] if c.tag == 0x00AD and c.payload), b"")
    if len(more) > 29 and not more[29] & 0x04:
        return angle, None
    return None, angle if use_cached else None


def _legend_by_plot(g: Graph, plots: list[dict], entries: list[dict]) -> bool:
    """Pair the legend's entries with the series by the plot each names. False: not every plot shown in the legend has
    one (a graph Refract added data sets to)."""
    at = {e["plot"]: pos for e, pos in zip(entries, g.legend_pos, strict=False) if e["plot"] is not None}
    mine = plots[:len(g.series)]
    if len(at) != len(g.legend_pos) or len(mine) < len(g.series) or \
            any(ps["id"] not in at and ps["in_legend"] for ps in mine):
        return False
    for s, ps in zip(g.series, mine, strict=True):
        s.in_legend = ps["id"] in at
    g.legend_pos = [at.get(ps["id"], (0.0, 0.0)) for ps in mine]
    return True


def _legend_by_name(g: Graph, names: list[str]) -> None:
    """Pair the legend's entries (positions and texts, in the data sets' order
    unless entries were removed and restored) with the series by their text; a
    series without an entry is not in the legend."""
    if len(names) != len(g.legend_pos):
        return
    left = [(s.title or "").strip() for s in g.series]
    at: dict[int, tuple[float, float]] = {}
    for name, pos in zip(names, g.legend_pos, strict=True):
        if name.strip() not in left:
            return
        j = left.index(name.strip())  # of two with the same title (data and their fitted curve) the first
        left[j] = None
        at[j] = pos
    for j, s in enumerate(g.series):
        s.in_legend = j in at
    g.legend_pos = [at.get(j, (0.0, 0.0)) for j in range(len(g.series))]


def _in_plot_order(t: DataTable, plots: list[dict]) -> DataTable:
    """The table with its data sets in the graph's own order, that of its
    plots (when their fen ids name each of the table's data sets)."""
    by_fen = {ds.fen: ds for ds in t.datasets}
    fens = [ps["fen"] for ps in plots]
    if len(by_fen) != len(t.datasets) or len(set(fens)) != len(fens) or not set(by_fen) <= set(fens):
        return t
    return replace(t, datasets=[by_fen[f] for f in fens if f in by_fen])


def _single_row(t: DataTable) -> DataTable:
    """A grouped table drawn as a column graph: only its one row with values
    (each data set is then a category), when it has just one."""
    cols = [sub for ds in t.datasets for sub in ds.subcolumns]
    rows = [r for r in range(t.n_rows) if any(r < len(c) and c[r].strip() for c in cols)]
    if len(rows) != 1 or t.n_rows == 1:
        return t
    r = rows[0]

    def cut(ds):
        return replace(ds, subcolumns=[c[r:r + 1] for c in ds.subcolumns],
                       cell_attributes={(k, 0): v for (k, q), v in ds.cell_attributes.items() if q == r})

    return replace(t, datasets=[cut(ds) for ds in t.datasets], n_rows=1,
                   row_titles=cut(t.row_titles) if t.row_titles is not None else None)


def _plot_order(fens: list[int | None], plots: list[dict], reverse: bool) -> list[int]:
    """The plots' positions in the order of the drawn data sets (their fen
    ids): by id when they name each of those (a plot of a data set that is not
    drawn is left out), else as stored (last first if `reverse`)."""
    at = {ps["fen"]: i for i, ps in enumerate(plots)}
    if len(at) == len(plots) and len(set(fens)) == len(fens) and set(fens) <= set(at):
        return [at[f] for f in fens]
    order = list(range(len(plots)))
    return order[::-1] if reverse else order


def _mv_sheet(gs, archive) -> str | None:
    """The data sheet a Multiple-variables graph plots (None: the graph is not one)."""
    if archive is None or (gs.blob or b"")[:8] == b"PCFFGRA4":
        return None
    from . import mv_prism

    mv = mv_prism.sheet_graph(archive, gs.uid)
    return mv.get("dataSheet") if mv is not None else None


def source_tables(project: Project, index: int, archive=None) -> list[DataTable]:
    """The project's data tables (the objects themselves) that graph `index`
    plots, for invalidating it when they are edited; for an analysis's
    results (with the archive), the analysis's input table."""
    gs = project.graphs[index]
    sheet = _mv_sheet(gs, archive)
    if sheet is not None:
        own = [t for t in project.tables if t.sheet_uid == sheet]
        if own:
            return own
        from .result_tables import input_table

        t = input_table(project, archive, sheet)
        return [t] if t is not None else []
    try:
        plots = plot_settings(walker.parse(gs.blob)) if gs.blob else []
    except ValueError:
        plots = []
    uid_list = _data_uids(project, gs, plots)
    uids = set(uid_list)
    out = [t for t in project.tables if any(ds.uid in uids for ds in t.datasets)]
    if not out and archive is not None:
        est = _estimation_view(project, uid_list, archive)
        a = est[3] if est is not None else None
        if a is not None and a.input_sheets:
            out = [t for t in project.tables if t.sheet_uid == a.input_sheets[0]]
        elif est is None:
            sheet = _result_sheet(uid_list, archive)
            t = _input_table(project, sheet, archive) if sheet is not None else None
            if t is not None:
                out = [t]
    return out


def source_analyses(project: Project, index: int, archive=None) -> list:
    """The analyses whose results graph `index` plots, and those they read."""
    from .result_tables import behind

    gs = project.graphs[index]
    sheet = _mv_sheet(gs, archive)
    if sheet is not None:
        return [] if any(t.sheet_uid == sheet for t in project.tables) else list(behind(project, archive, sheet))
    try:
        plots = plot_settings(walker.parse(gs.blob)) if gs.blob else []
    except ValueError:
        plots = []
    own = {ds.uid for t in project.tables for ds in t.datasets}
    out: list = []
    for u in _data_uids(project, gs, plots):
        s = _result_sheet([u], archive) if u not in own else None
        if s is not None:
            out += [a for a in behind(project, archive, s["uid"]) if not any(a is x for x in out)]
    return out


def graph(project: Project, index: int, archive=None, use_cached: bool = True, results=None) -> Graph:
    """Render model of the project's graph sheet `index` (document order).
    use_cached: take automatic axis ranges from Prism's cache (what it drew
    last) and analysis results as it stored them; False recomputes both, e.g.
    after edits. results: an analysis -> its results for the current data
    (Document.results; None: computed here)."""
    gs = project.graphs[index]
    if not gs.blob or gs.blob[:8] != b"PCFFGRA4":  # a Multiple-variables graph: JSON in its sheet (mv_prism)
        from . import mv_prism

        mv = mv_prism.sheet_graph(archive, gs.uid)
        if mv is not None:
            return mv_prism.read(project, mv, gs.title, archive, results, use_cached)
    try:
        ch = walker.parse(gs.blob) if gs.blob else None
    except ValueError as e:  # e.g. the older Cox-regression graph blobs
        raise NotImplementedError(f"graph blob not decoded: {e}") from e
    plots = plot_settings(ch) if ch is not None else []
    uids = _data_uids(project, gs, plots)
    est = _estimation_view(project, uids, archive)
    if est is not None and not use_cached:  # its data were edited: Prism's stored view is out of date
        fresh = estimation_from_data(project, est[3], est[0], est[2])
        if fresh is not None:
            est = (fresh, *est[1:])
    fresh = None
    if not use_cached and archive is not None:
        from .result_tables import Fresh

        fresh = Fresh(project, archive, results)
    t = est[0] if est is not None else _table_for(project, uids, archive, fresh)
    if t is None and fresh is None and _result_sheet(uids, archive) is not None:  # results not computed yet
        from .result_tables import Fresh

        fresh = Fresh(project, archive, results)
        t = _table_for(project, uids, archive, fresh)
    if t is None and ch is not None and not uids and all(ps["fen"] == DELETED for ps in plots):
        # its data sets were deleted: Prism draws what is left, the axes and the drawn objects
        t = DataTable(gs.title or "", "xy", "y_single", [], 0)
    more: list[DataTable] = []
    if t is None or (t.kind == RESULT and ch is None):
        raise NotImplementedError("graph data not found (layout, analysis result or embedded object)")
    if t.kind == RESULT:
        k = F.graph_kind(ch)
        t = replace(t, kind="xy" if k == XY_KIND else "grouped" if k in GROUPED_KINDS else "column")
    elif est is None and t.kind == "column" and ch is not None and F.graph_kind(ch) == XY_KIND:
        raise NotImplementedError("an XY graph of a column table")
    if ch is None:
        return build.from_table(t, title=gs.title)
    if archive is not None:
        t = _styled_titles(t, archive)
    # plots whose data set was deleted (fen -3) are not drawn
    live = [i for i, ps in enumerate(plots) if ps["fen"] != DELETED]
    plots = [plots[i] for i in live]
    error = plots[0]["error"] if plots else "sd"
    if t.kind == "xy" and est is None:
        if t.x is not None and t.x.generated is None and not any(v.strip() for sub in t.x.subcolumns for v in sub):
            t = replace(t, x=replace(t.x, generated={"start": 1, "interval": 1}))  # no X values: the row numbers
        more = _more_tables(project, uids, archive, t, fresh, results)
        if any(ps["fen"] == IDENTITY for ps in plots):
            more.append(_identity(t))
        if t.datasets and not any(v is not None for x in (t, *more) for v in x.x_values()):
            raise NotImplementedError("X values that are not numbers, dates or times")
    # XY and survival graphs store their plots last data set first (19 of 19
    # corpus graphs matched by legend colours; grouped and column in order)
    # (so do grouped graphs of the XY kind, points joined across the rows, and
    # stacked ones)
    reverse = t.kind in REVERSED_KINDS or F.graph_kind(ch) == XY_KIND or STACKED in [ps["arrange"] for ps in plots[:-1]]
    if t.kind not in REVERSED_KINDS and est is None:  # the graph's own order of the data sets, left to right
        t = _in_plot_order(t, plots[::-1] if reverse else plots)
    if t.kind == "grouped" and F.graph_kind(ch) not in (XY_KIND, *GROUPED_KINDS):
        t = _single_row(t)
    head = next((c.payload for c in ch if c.tag == F.TAG_GRAPH_KIND and c.payload and len(c.payload) >= 34), None)
    pie = t.kind in ("parts_of_whole", "grouped", "column") and bool(plots) and \
        plots[0]["style"] == PIE_STYLE and any(c.tag == TAG_PIE for c in ch)
    if est is not None:
        g = build.estimation_graph(t, est[1], gs.title, est[2])
    elif pie:
        g = build.pie_graph(t, title=gs.title)
        if plots[0]["pie"] == 1 and g.series:
            g.series[0].dots = True
    else:
        if t.kind in ("parts_of_whole", "contingency") or (t.kind == "column" and F.graph_kind(ch) in GROUPED_KINDS):
            # drawn as bars: rows are the categories, as on a grouped table (a contingency table: Refract
            # writes it so, E-compare; a column table: the graph's kind says so, not the table's)
            t = replace(t, kind="grouped")
        if t.kind == "nested":  # Refract's nested graphs (Prism's: E-types)
            from . import graph_types as GT

            g = GT.make(t, GT.BY_KEY[type_of(t, plots, None) or "nest_scatter"], None, gs.title)
        else:
            g = build.from_table(t, error=error, title=gs.title)
    for x in more:
        g.series += build.from_table(x, error=error).series
    # the fen ids name each plot's data set where they are known
    order = _plot_order([ds.fen for x in (t, *more) for ds in x.datasets], plots, reverse)
    n_plots = len(plots)
    plots = [plots[i] for i in order]
    # texts by role: the graph title is the text object referenced by 0x0013
    # +32, the X / Y / right Y titles those referenced by the 0x0017 axis
    # chunks +48 (verified on 4 graphs whose stream order differs)
    objs = text_objects(ch)
    import struct

    axes_refs = [struct.unpack_from("<H", c.payload, 48)[0] for c in F.axes(ch) if c.payload and len(c.payload) >= 50]
    title_ref = struct.unpack_from("<H", head, 32)[0] if head is not None else None
    if title_ref in objs:
        g.title, g.title_style = objs[title_ref]
        g.title = rich.join("\n", [x.strip(" ") for x in rich.lines(g.title.strip("\r\n"))])
        if g.title == "Title" and _derived(ch, title_ref):  # never shown: Prism puts the graph's name there
            g.title = gs.title or ""
    horizontal = head is not None and len(head) > 29 and bool(head[29] & HORIZONTAL) and \
        g.family in ("column", "grouped")
    # a horizontal graph's stored X axis is its value axis (bottom), its Y axis the categories (left)
    axes_pair = (g.y_axis, g.x_axis) if horizontal else (g.x_axis, g.y_axis)
    for ax, ref in zip(axes_pair, axes_refs, strict=False):
        if ref in objs:
            txt, ts = objs[ref]
            txt = _one_line(txt) if horizontal else rich.join("\n", [x.strip() for x in rich.lines(txt.strip("\r\n "))])
            if txt == UNKNOWN and t.datasets:
                txt = (t.datasets[0].title or "").split(" - ")[0]
            ax.title = "" if txt in PLACEHOLDERS else txt
            ax.title_space = bool(txt.strip())  # placeholder: kept; deleted / hidden: none
            ax.title_style = ts
    by_text = {txt: ts for txt, ts in objs.values()}
    for s in g.series:
        if s.title in by_text:
            if s is not g.series[0] and by_text[s.title] != g.legend_style:  # a look of its own
                s.legend_style = by_text[s.title]
            else:
                g.legend_style = by_text[s.title]
            s.title = next(x for x in by_text if x == s.title)  # with the looks of its parts
            s.legend_color = by_text[s.title].color
    drawn = use_cached and not _never_shown(ch)  # the file tells what Prism chose
    raw_sets = [c.payload for c in F.axis_settings(ch)]
    if len(raw_sets) > 3 and len(raw_sets[0]) > 46:
        g.x_axis.label_style = _axis_label_style(raw_sets[0])
        g.y_axis.label_style = _axis_label_style(raw_sets[3])
        for ax, c in zip((g.x_axis, g.y_axis), label_colors(_store(ch)), strict=False):
            ax.label_style.color = c or ax.label_style.color
        if head is not None and len(head) > 29 and head[29] & HORIZONTAL:
            g.x_axis.label_style, g.y_axis.label_style = g.y_axis.label_style, g.x_axis.label_style
        g.x_axis.label_angle, g.x_axis.auto_angle = _label_angle(ch, drawn)
    # axes: manual range / tick
    modes = [F.AxisMode.read(c) for c in F.axis_modes(ch)]
    sets = [F.AxisSettings.read(c) for c in F.axis_settings(ch)]
    formats = AM.axis_formats(ch, _store(ch))
    broken_x = None
    for ax, i in (((g.y_axis, 0),) if horizontal else ((g.x_axis, 0), (g.y_axis, 1))):
        if i < len(modes) and 3 * i < len(sets) and not (g.family in ("column", "grouped") and i == 0
                                                          and not horizontal):
            m, s = modes[i], _data_segment(sets, 3 * i)
            if i == 0 and not horizontal and s is not sets[0]:  # a broken X axis: drawn whole, over both segments
                low = sets[0]
                if 60 <= low.length <= 12000 and low.major_tick > 0 and low.log10 == s.log10 == 0 and s.max > s.min >= low.max:
                    # its own ticks only (0x8025 +88): none of the regular ones on the first part
                    tick = 1e12 if formats and formats[0].only_custom else low.major_tick
                    ax.segments = [(low.min, low.max, tick, low.length * U),
                                   (s.min, s.max, s.major_tick, (s.length & 0xFFFF) * U)]
                s = replace(s, min=sets[0].min, length=sets[0].length + (s.length & 0xFFFF))
                broken_x = s
            elif horizontal and s is not sets[0] and sets[0].log10 == s.log10 and s.min >= sets[0].max:
                # a broken value axis of a graph on its side: drawn whole too, without the break
                s = replace(s, min=sets[0].min, length=(sets[0].length & 0xFFFF) + (s.length & 0xFFFF))
                broken_x = s
            # the stored range is what Prism drew (manual, or its automatic choice
            # cached when the graph was last shown); used for display
            base = AM.LOG_BASES.get(s.log10)
            ax.cached = drawn and not m.flags & F.AxisMode.MANUAL_RANGE and s is sets[3 * i]
            if (m.flags & F.AxisMode.MANUAL_RANGE or drawn) and s.max > s.min and not base:
                ax.min, ax.max = s.min, s.max
            if (m.flags & F.AxisMode.MANUAL_TICK or drawn) and s.major_tick > 0 and not base:
                ax.tick = s.major_tick
            # minor intervals per major tick (0x8025 +52): set, or Prism's own
            # choice cached with the graph (E-pairs: 5 -> four minor ticks)
            raw = F.axis_settings(ch)[3 * i].payload
            ax.minor_auto = False  # what Prism chose is in the file
            if len(raw) > 52 and 0 < raw[52] <= 20 and not base:
                ax.minor = raw[52]
            if base:  # log axis: the stored range is in exponents (0.1 .. 1e5 = -1 .. 5)
                ax.log, ax.base = True, base
                if (m.flags & F.AxisMode.MANUAL_RANGE or drawn) and s.max > s.min:
                    ax.min, ax.max = float(base) ** s.min, float(base) ** s.max
    for ax, i in ((g.y_axis, 0), (g.x_axis, 1)) if horizontal else ((g.x_axis, 0), (g.y_axis, 1)):
        if 3 * i < len(sets):
            _probability(ax, ch, i, replace(sets[3 * i], max=_data_segment(sets, 3 * i).max))
    if len(sets) > 3:  # axis lengths, 1/600 inch (plausible values only: 0.1-20 in)
        g.x_length, g.y_length = (v * U if 60 <= v <= 12000 else None
                                  for v in ((broken_x or sets[0]).length & 0xFFFF, _data_segment(sets, 3).length & 0xFFFF))
        if g.x_axis.segments and g.x_length:
            from .qt import AXIS_BREAK_GAP

            g.x_length += AXIS_BREAK_GAP
        top = _data_segment(sets, 3)
        if top is not sets[3] and not horizontal and 60 <= sets[3].length <= 12000 and sets[3].major_tick > 0:
            low = sets[3]  # a broken Y axis: the main setting is its bottom segment
            g.y_axis.segments = [(low.min, low.max, low.major_tick, low.length * 72 / 600),
                                 (top.min, top.max, top.major_tick, (top.length & 0xFFFF) * 72 / 600)]
            g.y_axis.min, g.y_axis.max, g.y_axis.tick = low.min, top.max, top.major_tick
            from .qt import AXIS_BREAK_GAP

            g.y_length = sum(sg[3] for sg in g.y_axis.segments) + AXIS_BREAK_GAP
        if horizontal:  # x_length is the category axis, y_length the values'
            g.x_length, g.y_length = g.y_length, g.x_length
    for ax in (g.x_axis, g.y_axis):
        if ax.probability:  # drawn whole
            ax.segments = None
    if not t.datasets and F.graph_kind(ch) != XY_KIND:  # nothing left to draw: Prism's empty square (13 PDFs)
        g.x_axis.min, g.x_axis.max, g.x_axis.tick, g.x_axis.label_angle = 1.0, 2.0, 1.0, 0.0
        g.y_axis.min, g.y_axis.max, g.y_axis.tick, g.x_length = 0.0, 1.0, 0.2, EMPTY_WIDTH
        g.x_axis.log = g.y_axis.log = False
        g.x_axis.segments = g.y_axis.segments = None
    if g.x_axis.clock is not None and formats and formats[0].clock and sets and modes and not horizontal:
        _clock_axis(g, sets[0], F.axis_modes(ch)[0].payload, formats[0].marks,
                    bool(drawn or modes[0].flags & F.AxisMode.MANUAL_RANGE),
                    bool(drawn or modes[0].flags & F.AxisMode.MANUAL_TICK))
    if g.family == "xy":  # where the axes cross (0x0017 +32, on log axes an exponent)
        for ax, c in zip((g.x_axis, g.y_axis), F.axes(ch), strict=False):
            v = AM.crossing(c.payload)
            if v is not None and ax.probability:
                v = ax.probability * NormalDist().cdf(v)
            ax.cross = v if v is None or not ax.log else float(ax.base) ** v
    # legend: entry boxes (0x8020 type 12) relative to the plot rectangle
    # (0x0013 +0: x0, y0, x1, y1 in 1/600 inch); no entries -> no legend
    rect = plot_rect(ch)
    boxes = object_boxes(ch, 12)
    if rect is not None:
        if boxes:
            g.legend_pos = [((b[0] - rect[2]) * 72 / 600, (b[1] - rect[1]) * 72 / 600) for b in boxes]
            if g.family != "pie" and all(a == 90.0 for _, a in object_angles(ch, 12)):
                g.legend_turned = True
                g.legend_pos = [((b[0] - rect[2]) * U + TURNED[0], (b[3] - rect[1]) * U + TURNED[1]) for b in boxes]
            entries = legend_entries(ch)
            if g.family == "pie" or not _legend_by_plot(g, plots, entries):
                _legend_by_name(g, [objs.get(e["text"], ("",))[0] for e in entries])
        elif g.family != "survival":
            g.legend = False
    if rect is not None:
        g.annotations = annotations(ch, rect, used={t for t in (title_ref, *axes_refs)})
        g.annotations += pictures(ch, rect, archive, gs.uid, use_cached)
        placed = {str(a.get("text") or "").strip() for a in g.annotations}
        if g.family == "survival" and not boxes and all(x.title.strip() in placed for x in g.series if x.title):
            g.legend = False  # its curves are named beside them instead (Insert_a_picture)
        # titles where Prism placed them: box = line box padded TEXT_PAD (verified on
        # the 4 default graphs to 0.2 pt; the Y title's box is the rotated line box).
        # The graph title's stored height is often stale (6 pt high in older files):
        # Prism draws it by its own rule, just above the topmost element (127 of 146
        # corpus titles within 1.5 pt, the stored box 73); the stored height is
        # kept only when it agrees with the rule to TITLE_SNAP (then it is exact).
        hidden = hidden_texts(ch)
        tb = {k: v for k, v in text_boxes(ch).items() if k not in hidden}
        if title_ref in tb:
            b = tb[title_ref]
            g.title_pos = (((b[0] + b[2]) / 2 - rect[0]) * U, (b[1] + TEXT_PAD - rect[1]) * U)
            g.title_snap = TITLE_SNAP
        if axes_refs and axes_refs[0] in tb:
            b = tb[axes_refs[0]]
            g.x_axis.title_pos = (((b[0] + b[2]) / 2 - rect[0]) * U, (b[1] + TEXT_PAD - rect[1]) * U)
        if len(axes_refs) > 1 and axes_refs[1] in tb:
            b = tb[axes_refs[1]]
            g.y_axis.title_pos = ((b[0] + TEXT_PAD - rect[0]) * U, ((b[1] + b[3]) / 2 - rect[1]) * U)
            g.y_axis.title_angle = 0 if _flat(b) and not horizontal else None
    if g.estimation is not None:
        return _estimation_settings(g, ch, plots, axes_refs, objs, live)
    # per data set: plot style, points, symbol size, bar border, error bars (findings.md)
    _plot_styles(g, t, plots, error, F.graph_kind(ch))
    _plot_centres(g, t, plots)
    shown = [ds.uid for x in (t, *more) for ds in x.datasets]
    for s, ps, i, uid in zip(g.series, plots, order, shown + [None] * len(plots), strict=False):
        s.plot, s.uid = live[i], uid
        if ps["symbol_size"]:
            s.symbol_size = ps["symbol_size"]
        if ps["shape"] in SHAPES:
            s.symbol = SHAPES[ps["shape"]]
        if ps.get("error_width"):
            s.error_width = ps["error_width"]
        if s.kind == "bar":
            if not ps["points"]:
                s.points = []  # not drawn, and not part of the autoscale extent
            s.border_width = ps["border"]
        if ps["direction"] == "up":  # away from the baseline only
            s.err_lo = [None if (y is not None and y >= 0) else lo for y, lo in zip(s.ys, s.err_lo, strict=False)]
            s.err_hi = [hi if (y is not None and y >= 0) else None for y, hi in zip(s.ys, s.err_hi, strict=False)]
        elif ps["direction"] == "none":
            s.err_lo, s.err_hi = [], []
    # colours
    colors = plot_colors(_store(ch))
    if len(colors) >= (live[-1] + 1 if live else 0):  # parallel to the plot objects, deleted ones included
        colors = [colors[i] for i in live]
    if len(colors) == n_plots:
        colors = [colors[i] for i in order]
    elif reverse:
        colors = colors[::-1]
    for s, c in zip(g.series, colors, strict=False):
        if s.kind == "bar":
            s.fill = c.get("fill", s.fill)
            s.color = c.get("bar_border", s.color)
        else:
            s.color = c.get("symbol", s.color)
        s.point_color = c.get("symbol")
        s.error_color = c.get("error")
    for s, ps, c in zip(g.series, plots, colors + [{}] * len(plots), strict=False):
        if ps["shape"] in BORDERED:
            s.symbol_border = c.get("symbol_border", (0, 0, 0, 255))
            s.symbol_border_width = ps["symbol_border"] or s.symbol_border_width
        # a hatch: its code, drawn when its colour in the store is opaque (none: ffffff00; E-elements)
        hatch, area = c.get("pattern"), g.family == "xy" and ps.get("area")
        if area:  # filled in the plot's fill colour, whatever its line's and symbols'
            s.fill = c.get("fill", s.fill)
        if ps.get("pattern") and hatch is not None and hatch[3] > 0 and hatch != s.fill and \
                (area or s.kind in ("bar", "box", "violin", "floating")):
            s.pattern, s.pattern_color = ps["pattern"], hatch
    # connecting lines: within each data set; a column graph joins the data
    # sets' means, left to right, in the first data set's line style
    for s, ps, c in zip(g.series, plots, colors + [{}] * len(plots), strict=False):
        if s.kind == "steps":
            s.step_width = ps["line_width"]
            if t.kind == "survival" and s.xs and ps["direction"] != "none" and ps["error"] in ("ci", "sem"):
                from .graph_types import km_band

                s.band = {"fill": c.get("fill") if ps["band_low"] == 1 else None, "dash": True,
                          **km_band(t, g.series.index(s), "ci" if ps["error"] == "ci" else "se")}
        if ps["connect"] and g.family != "column":
            s.connect = True
            if ps["band_fill"] or ps["band_dash"]:
                s.band = {"fill": c.get("fill") if ps["band_fill"] else None, "dash": ps["band_dash"]}
            s.line_width = ps["line_width"] or s.line_width
            s.line_color = (ps["line_own"] if ps["shape"] == 0 else None) or c.get("line")
            s.arrow = ps["join"] == VECTOR
            s.dash = s.dash or ps["fen"] == IDENTITY
        if g.family == "xy" and ps["bar_symbol"]:  # bars from the axis at the X values
            s.kind, s.fill, s.border_width = "bar", c.get("symbol", s.fill), ps["border"] or 0.0
            ax = g.x_axis
            s.width = XY_BAR_WIDTH * _x_step(g)
            if ps["size_code"] and ax.min is not None and ax.max is not None and not ax.log:  # its width is the symbol size's
                s.width = max(ps["size_code"] - 2, 0.5) * XY_BAR_STEP * (ax.max - ax.min) / (g.x_length or 216.0)
        if g.family == "xy" and ps.get("area"):  # 0x8028 +59 = 8: the area below the line (E-compare probe 11)
            s.connect, s.fill_area = bool(ps["connect"]), True  # (an area may have no line above it)
            s.line_width = ps["line_width"] or s.line_width
            s.line_color = c.get("line")
    if g.family == "column" and plots and plots[0]["connect"] and BEFORE_AFTER not in [ps["style"] for ps in plots]:
        pts = [(s.xs[0], s.ys[0]) for s in g.series if s.xs and s.ys and s.ys[0] is not None]
        if len(pts) > 1:
            c = colors[0] if colors else {}
            # first, so it lies under the symbols
            g.series.insert(0, build.Series(title="", kind="line", xs=[x for x, _ in pts], ys=[y for _, y in pts],
                                         connect=True, line_width=plots[0]["line_width"] or 1.0, plot=g.series[0].plot,
                                         line_color=c.get("line")))
    if pie:
        _pie_settings(g, ch, plots[0], rect, objs)
    if not horizontal:
        _right_axis(g, ch, plots, sets, modes, [p[52] if len(p) > 52 and p[52] <= 20 else 0 for p in raw_sets], axes_refs, objs,
                    _axis_label_style(raw_sets[6]) if len(raw_sets) > 6 else None, drawn)
        if g.right_axis is not None and len(axes_refs) > 2 and rect is not None and axes_refs[2] in tb:
            b = tb[axes_refs[2]]
            g.right_axis.title_pos = ((b[0] + TEXT_PAD - rect[0]) * U, ((b[1] + b[3]) / 2 - rect[1]) * U)
            if len(raw_sets) > 6 and len(raw_sets[6]) > 26 and raw_sets[6][26] & 0xC0 == 0x40:
                g.right_axis.label_angle = 90.0  # its numbers read bottom up (one real graph)
            up = dict(object_angles(ch)).get(axes_refs[2]) == 90.0
            g.right_axis.title_angle = 0 if _flat(b) else 90.0 if up else None
    _plot_kinds(g, t, plots)
    g.horizontal = horizontal or g.horizontal
    _point_looks(g, t, plots, ch, live, order)
    _row_names(g, t, ch)
    renamed: dict[str, list[str]] = {}
    own_texts = {e["plot"]: e["text"] for e in legend_entries(ch)} if g.family != "pie" else {}
    for s, ps in zip([s for s in g.series if s.kind != "line" or s.title], plots, strict=False):
        s.lined = ps["lined"]
        if ps["own_text"] and (txt := objs.get(own_texts.get(ps["id"]), ("",))[0].strip()) and s.title:
            renamed.setdefault(s.title, []).append(txt)
        if g.family == "xy" and any(ps["nudge"]):
            _nudge(s, *ps["nudge"])
    key = type_of(t, plots, head)
    if key is not None and g.right_axis is None:
        rest = g.series[len(t.datasets):] if more else []  # the data sets of the other tables (fitted curves)
        g = as_type(g, t, key, plots, bool(modes and modes[0].flags & F.AxisMode.MANUAL_RANGE),
                    bool(len(modes) > 1 and modes[1].flags & F.AxisMode.MANUAL_RANGE))
        if g.heatmap is not None:
            from ..formats.graph_patch import heat_colors

            g.heatmap["cmap"] = heat_colors(ch)
            _heat_settings(g, t, ch, rect, objs, use_cached)
        if g.legend_pos is not None:
            g.legend_pos = g.legend_pos[:len(g.series)] + [(0.0, 0.0)] * len(rest)
        g.series += rest
    if t.kind == "survival":
        from . import risk_table

        shown = risk_table.settings(ch)
        if shown is not None:
            g.risk = {**shown, "groups": risk_table.groups(t)}
    if g.family == "xy":
        for s in g.series:  # a fitted curve's line runs through its data's symbol in the legend
            curve = next((c for c in g.series if c is not s and c.title == s.title and c.connect and c.symbol == "none"
                          and len(c.xs) >= CURVE_POINTS), None)
            if curve is not None and s.title and s.in_legend and not s.connect and s.symbol != "none":
                s.legend_curve = (curve.line_color or curve.color, curve.line_width)
        curves.resample(g, project, [s for s in g.series if s.connect and s.symbol == "none" and len(s.xs) >= CURVE_POINTS])
        _bands(g)
        for s in g.series:
            if s.band is not None and "lo" not in s.band:
                s.band = None
    for s in g.series:  # last: until here a series is found by its data set's title
        if texts := renamed.get(s.title):
            s.title = texts.pop(0) if len(texts) > 1 else texts[0]
    long = 0 if rect is None else rect[3] - rect[1] if horizontal else rect[2] - rect[0]
    if g.estimation is not None or not _spacing(g, plots, head, long, F.graph_kind(ch)):
        _bar_gap(g, head)
    _axis_marks(g, t, ch, formats, objs, horizontal, set(tb) if rect is not None else set())
    return g


DATE_EPOCHS = (dates.EPOCH, dt.datetime(1899, 12, 30), dt.datetime(1970, 1, 1), dt.datetime(1, 1, 1))


def _probability(ax: Axis, ch: list, i: int, s) -> bool:
    """Axis i (X, Y, right Y) with main setting s: a probability axis where the file says so."""
    axis, mode = (next(itertools.islice(f(ch), i, None), None) for f in (F.axes, F.axis_modes))
    codes = [axis.payload[46] if axis is not None and len(axis.payload or b"") > 46 else 0,
             F.AxisMode.read(mode).scale if mode is not None else 0]
    whole = next((PROBABILITY[c] for c in codes if c in PROBABILITY), None)
    if whole is None:
        return False
    ax.probability, ax.log, ax.segments, ax.tick, ax.minor = whole, False, None, None, 0
    ax.min = ax.max = None
    if -SD_MAX <= s.min < s.max <= SD_MAX:  # its range is stored in standard deviations
        ax.min, ax.max = (whole * NormalDist().cdf(v) for v in (s.min, s.max))
    return True


def _clock_axis(g: Graph, s, mode: bytes | None, marks: list, ranged: bool, ticked: bool) -> None:
    """The range of a scale of dates or elapsed times in the X values' units: from the ends the axis keeps as whole
    numbers, else from its two ends as numbers, whichever starting date has them around the data. ranged, ticked:
    they are up to date (or set by hand); else, or found nowhere: Prism's automatic rule."""
    ax, ext = g.x_axis, g.extent()
    ax.min = ax.max = ax.tick = None
    placed = [m for m in marks if m.when is not None]
    for m in placed:
        m.value, m.when = ax.clock.from_file_time(m.when), None
    if ext is None or not s.max > s.min:
        return
    clock = ax.clock
    slack = max(ext[1] - ext[0], 1.0)

    def around(lo: float, hi: float) -> bool:  # the axis shows some of the data, neither far wider nor far narrower
        return slack / 1000 <= hi - lo <= 50 * slack and lo <= ext[1] and hi >= ext[0]

    ends = [(s.min, s.max)]
    whole = AM.clock_ends(mode)
    if whole is not None:
        ends.insert(0, tuple(clock.from_file_time(v) for v in whole))
    ends.append((s.min / 1000 / clock.seconds, s.max / 1000 / clock.seconds))
    if clock.dates:
        for epoch in DATE_EPOCHS:
            for size in (86400.0, clock.seconds, 1.0):
                k, at = size / clock.seconds, clock.of(epoch)
                ends.append((at + s.min * k, at + s.max * k))
    found = next((e for e in ends if around(*e)), None)
    if found is None:
        return
    k = (found[1] - found[0]) / (s.max - s.min)  # its ticks, its own marks and lines are in the ends' numbers
    for m in marks:
        if not any(m is x for x in placed):
            m.value = found[0] + (m.value - s.min) * k
    if ranged:
        ax.min, ax.max = found
        if ticked and s.major_tick > 0 and 1 <= (s.max - s.min) / s.major_tick <= 100:
            ax.tick = s.major_tick * k


def _nudge(s, dx: float, dy: float) -> None:
    """A data set drawn beside its values, by this much in the axes' units (0x8028 +128 X, +136 Y: the bundled
    waterfall graph, the only one with it; both are the same there, so which is which is an assumption)."""
    def by(values, d):
        return [None if v is None else v + d for v in values]

    s.xs, s.ys, s.err_lo, s.err_hi = by(s.xs, dx), by(s.ys, dy), by(s.err_lo, dy), by(s.err_hi, dy)
    s.points = [by(p, dy) for p in s.points]


def _one_line(txt: str) -> str:
    return rich.join(" ", [x.strip() for x in rich.lines(txt.strip("\r\n "))])


def _axis_marks(g: Graph, t: DataTable, ch, formats: list, objs: dict, horizontal: bool, placed: set[int]) -> None:
    """What the graph draws on and between its axes (refract.render.axis_marks).
    placed: the text objects drawn where Prism has them (annotations)."""
    if g.family == "pie" or any(x is not None for x in (g.heatmap, g.waffle, g.cluster, g.estimation)):
        return
    hidden = hidden_texts(ch)
    written = {_one_line(a["text"]).replace(AM.NBSP, " ").strip() for a in g.annotations if a["kind"] == "text"}
    pen = AM.axis_pen(ch)
    if pen is not None:
        g.axis_width = pen[0] if abs(pen[0] - DEFAULT_AXIS_WIDTH) > 0.01 else None
        g.axis_color = pen[1] if pen[1][:3] != (0, 0, 0) else None
    g.frame = AM.framed(ch)
    g.background = page_fill(_store(ch))
    fill = plot_area_fill(_store(ch))
    if fill is not None and fill[3] > 0 and fill[:3] != (255, 255, 255):
        g.plot_fill = fill
    g.grid = AM.grid(ch)
    if horizontal:  # its stored X axis is the values'
        g.grid = [{**ln, "axis": "y" if ln["axis"] == "x" else "x"} for ln in g.grid]
    pairs = [("y", g.y_axis), ("x", g.x_axis)] if horizontal else [("x", g.x_axis), ("y", g.y_axis), ("right", g.right_axis)]
    for (name, ax), a in zip(pairs, formats, strict=False):
        if any(m.when is not None for m in a.marks):  # not on a scale of dates or times here: no place for them
            a.marks.clear()
        if ax is None:
            continue
        categories = name == "x" and g.family in ("column", "grouped")
        if not categories:
            ax.reverse, ax.notation, ax.decimals = a.reverse, a.notation, a.decimals if a.notation == "scientific" else None
            if a.clock:  # a scale of dates or times (a linear one shows their numbers)
                ax.notation, ax.clock_format = "date" if ax.clock is not None and ax.clock.dates else "time", a.clock_format
            ax.prefix, ax.suffix, ax.only_labels = a.prefix, a.suffix, a.only_custom and any(m.tick for m in a.marks)
            if ax.segments and name == "x":
                ax.only_labels = False
                second = AM.axis_formats(ch, segment=1)
                ax.notation = second[0].notation if second else None
        ax.gap, ax.ticks, ax.numbers = a.gap, a.ticks, a.numbers
        if a.row_titles and name == "x" and g.family == "xy" and t.row_titles and ax.tick and ax.min is not None:
            rows = {x: r for x, r in zip(t.x_values(), t.row_titles.subcolumns[0], strict=False) if x is not None}
            first, last = math.ceil(ax.min / ax.tick - 1e-9), math.floor(ax.max / ax.tick + 1e-9)
            at = [i * ax.tick for i in range(first, last + 1)] if last - first <= 200 else []
            ax.labels = [(v, "" if (row := rows.get(round(v, 9), "").strip()) in written else row) for v in at]
        for m in a.marks:
            text = _one_line(objs[m.text_id][0] if m.text_id in objs and objs[m.text_id][0].strip() else m.text or "")
            if m.text_id in hidden and not m.tick:  # its text is not shown there
                text = ""
            blank = bool(text) or (a.only_custom and m.text_id is not None)  # a text of blanks: a tick without a number
            text = text.replace(AM.NBSP, " ").strip(" ")
            if m.label and m.line is None and not categories:
                if text or (blank and m.text_id not in hidden):  # (no text at all: the regular number)
                    ax.labels = [*ax.labels, (m.value, text)]
                    ax.bare = ax.bare if m.tick else [*ax.bare, m.value]
                continue
            if name == "right":
                continue
            width, style, color = m.line or (0.0, "solid", (0, 0, 0, 255))
            if text in written:  # placed as a text of its own as well
                text = ""
            if a.clock and text:  # stands in for the tick's number there, not at the line's end (Time_scale_axis)
                ax.labels, ax.bare, text = [*ax.labels, (m.value, text)], [*ax.bare, m.value], ""
            if width or text:
                g.lines.append({"axis": name, "at": m.value, "width": width, "style": style, "color": color,
                                **({"text": text, "text_style": objs[m.text_id][1] if m.text_id in objs else ax.label_style}
                                   if text and m.text_id not in placed else {})})
        if name != "right":
            g.zones += AM.zones(a, name)
    if g.places and not horizontal:  # blocks set apart: Prism counts the slots, the line between blocks among them
        for ln in g.lines:
            if ln["axis"] == "x":
                ln["at"] = _in_blocks(g.places, ln["at"])
    if t.kind == "nested":  # Prism's lines between groups, which it places again itself: drawn as g.dividers
        g.lines = [ln for ln in g.lines if ln["axis"] != "x" or ln.get("text")]


def _in_blocks(places: list[float], at: float) -> float:
    """A position counted in evenly spaced slots, among categories that stand in blocks set apart."""
    k = min(max(math.floor(at), 0), len(places) - 1)
    after = places[k + 1] - places[k] if k + 1 < len(places) and at > k else 1.0
    return places[k] + (at - k) * after


DEFAULT_AXIS_WIDTH = 1.44
TAG_POINT_LOOKS = 0x00AE  # per plot: u32 plot, rows, record size; a record per row: byte +0 not 0: set, +8 the
#                           row, +36 symbol shape, +40 its colour (+43 = 0: set)


TAG_ROW_NAMES, ROW_NAME_SIZE = 0x00A1, 10.0  # +4 u32 = 1: row titles beside the points (one real file, two graphs)


def _point_looks(g: Graph, t: DataTable, plots: list[dict], ch, live: list[int], order: list[int]) -> None:
    """Points with a symbol or colour of their own (Format This Point)."""
    import struct

    looks: dict[int, dict[int, dict]] = {}
    for c in ch:
        if c.tag != TAG_POINT_LOOKS or not c.payload or len(c.payload) < 12:
            continue
        plot, n, size = struct.unpack_from("<3I", c.payload, 0)
        if size < 48:
            continue
        for k in range(min(n, (len(c.payload) - 12) // size)):
            r = c.payload[12 + k * size:12 + (k + 1) * size]
            row, = struct.unpack_from("<i", r, 8)
            if r[0] == 0 or row < 0:
                continue
            own = {}
            if r[36] in SHAPES and r[36]:
                own["symbol"], own["border"] = SHAPES[r[36]], r[36] in BORDERED
            if r[43] == 0:
                own["color"] = to_srgb((r[40], r[41], r[42], 255))
            if own:
                looks.setdefault(plot, {})[row] = own
    if not looks or t.datasets is None:
        return
    x = t.x_values() if t.kind == "xy" else None
    for j, s in enumerate(g.series[:len(t.datasets)]):
        own = looks.get(live[order[j]]) if j < len(order) and order[j] < len(live) else None
        if not own or not s.xs:
            continue
        rows = [r for r, v in enumerate(t.values(j)) if v is not None and (x is None or (r < len(x) and x[r] is not None))]
        s.point_styles = {(i, 0) if t.kind == "xy" else (0, i): own[r] for i, r in enumerate(rows) if r in own}


def _row_names(g: Graph, t: DataTable, ch) -> None:
    """The row titles written beside the points of a column scatter graph."""
    if g.family != "column" or t.kind != "column" or not t.row_titles or not t.row_titles.subcolumns:
        return
    if not any(c.tag == TAG_ROW_NAMES and c.payload and len(c.payload) > 7 and c.payload[4:8] == b"\x01\0\0\0" for c in ch):
        return
    titles = t.row_titles.subcolumns[0]
    for j, s in enumerate(g.series[:len(t.datasets)]):
        rows = [r for r, v in enumerate(t.values(j)) if v is not None]
        if s.kind == "scatter" and s.points and len(s.points[0]) == len(rows):
            s.labels = [str(titles[r] or "") if r < len(titles) else "" for r in rows]
            s.label_size = ROW_NAME_SIZE


def type_of(t: DataTable, plots: list[dict], head: bytes | None) -> str | None:
    """The Refract graph type of a Prism graph whose look Refract draws only
    as that type (separated, stacked, floating, XY replicates and bars,
    nested; E-types: the fields of Prism's own graphs of each type)."""
    if not plots:
        return None
    p = plots[0]
    st = p["style"]
    if t.kind == "survival":
        key = SURVIVAL_TYPES.get(head[42]) if head is not None and len(head) > 42 else None
        return None if key == "surv_ticks" else key
    if t.kind == "column" and st == BOX_STYLE and p["floating"]:
        return "col_floating"
    if t.kind in ("grouped", "contingency"):
        if st == BOX_STYLE and p["floating"]:
            return "grp_floating"
        arrange = [q["arrange"] for q in plots]
        if st in BAR_STYLES and STACKED in arrange and len(plots) > 1:
            return "grp_stacked"
        if len(plots) > 1 and t.n_rows > 1 and all(a == 0 for a in arrange):  # each data set a block of its own: separated
            return {3: "grp_bars_points_sep" if p["bar"] else "grp_scatter_sep", 1: "grp_bars_sep", 2: "grp_bars_sep",
                    5: "grp_bars_sep",
                    7: "grp_means_sep", BOX_STYLE: "grp_box_sep", VIOLIN: "grp_violin_sep"}.get(st)
        if st == 0 and p["connect"] and p["each_line"]:
            return "grp_rep_lines"
        if p["heat"] or (st == 1 and head is not None and len(head) > 42 and head[42] == HEAT_MAP):
            return "grp_heat_viridis"
    if t.kind == "xy":
        if all(q["bar_symbol"] for q in plots):
            return "xy_bars"
        if p["each"]:
            return "xy_rep_lines" if p["each_line"] else "xy_replicates_line" if p["connect"] else "xy_replicates"
    if t.kind == "nested":
        if st == BOX_STYLE:
            return "nest_floating" if p["floating"] else "nest_box"
        if st == VIOLIN:
            return "nest_violin"
        if st == 1:  # bars without the values
            return "nest_bars"
        return "nest_scatter_bar" if p["bar"] else "nest_scatter"
    return None


def as_type(g: Graph, t: DataTable, key: str, plots: list[dict], x_set: bool = False, y_set: bool = False) -> Graph:
    """Graph g (read from Prism) drawn as Refract type `key` from table t,
    keeping what Prism set: titles, their styles, axis ranges and lengths,
    the legend, data-set colours and symbols. x_set: the X range was set by
    hand (bars at X values: else Refract's own, which leaves room for them); y_set: the Y range (data sets side by
    side: else Refract's own)."""
    from dataclasses import replace as _replace

    from . import graph_types as GT

    gt = GT.BY_KEY[key]
    if t.kind == "grouped" and gt.family == "contingency":
        gt = GT.BY_KEY[key.replace("cont_", "grp_")]
    plot = plots[0].get("plot") if plots else None
    out = GT.make(t, gt, plot if plot in [c for c, _ in gt.plots] else None, g.title)
    out.title, out.title_style = g.title, g.title_style
    for a, b in ((out.x_axis, g.x_axis), (out.y_axis, g.y_axis)):
        for k in ("title", "title_style", "label_style", "title_space"):
            setattr(a, k, getattr(b, k))
    out.annotations = [*g.annotations, *out.annotations]
    if y_set or g.y_axis.log or g.y_axis.probability or not key.endswith("_sep"):
        out.y_axis = _replace(out.y_axis, cached=g.y_axis.cached, min=g.y_axis.min, max=g.y_axis.max,
                              tick=g.y_axis.tick, log=g.y_axis.log,
                              base=g.y_axis.base, segments=g.y_axis.segments,
                              minor=g.y_axis.minor, minor_auto=g.y_axis.minor_auto, cross=g.y_axis.cross,
                              probability=g.y_axis.probability)
    if t.kind == "xy" and (key != "xy_bars" or x_set):
        out.x_axis = _replace(out.x_axis, cached=g.x_axis.cached, min=g.x_axis.min, max=g.x_axis.max,
                              tick=g.x_axis.tick, log=g.x_axis.log,
                              base=g.x_axis.base, minor=g.x_axis.minor, minor_auto=g.x_axis.minor_auto,
                              cross=g.x_axis.cross, probability=g.x_axis.probability)
    out.x_length, out.y_length = g.x_length or out.x_length, g.y_length or out.y_length
    out.legend, out.legend_style = g.legend, g.legend_style
    out.horizontal = g.horizontal or out.horizontal
    by_title = {s.title: s for s in reversed(g.series) if s.title}  # of two with the same title the first
    if g.legend_pos is not None and out.legend_pos is None and out.heatmap is None:  # each entry where Prism has it
        at = {s.title: p for s, p in zip(g.series, g.legend_pos, strict=False) if s.in_legend}
        if all(s.title in at or not s.in_legend for s in out.series):
            out.legend_pos = [at.get(s.title, (0.0, 0.0)) for s in out.series]
    k = len(out.series) // max(len(t.datasets), 1)
    lines = key == "xy_rep_lines" and len(out.series) == k * len(t.datasets) <= k * len(g.series)
    for i, s in enumerate(out.series):
        src = g.series[i if s.part_of is None else s.part_of] if lines else by_title.get(s.title)
        if src is not None and key.endswith("stacked"):  # each part's error bar, at the part's end
            for name in ("err_lo", "err_hi"):
                ends = getattr(src, name)
                if len(ends) == len(src.ys) == len(s.ys) and any(e is not None for e in ends):
                    setattr(s, name, [None if e is None or y is None or at is None else at + e - y
                                      for e, y, at in zip(ends, src.ys, s.ys, strict=True)])
        if src is not None:
            s.plot, s.uid = src.plot, src.uid
            s.fill, s.color, s.point_color = src.fill, src.color, src.point_color
            if s.kind == src.kind == "bar" and t.kind == "xy":
                s.width = src.width
            if s.kind in ("box", "violin", "floating") and src.border_width is not None:
                s.border_width = src.border_width
            if s.kind == src.kind == "bar":
                s.border_width, s.pattern, s.pattern_color = src.border_width, src.pattern, src.pattern_color
            if s.symbol != "none" and (out.family == "survival" or src.symbol != "none"):
                s.symbol, s.symbol_border = src.symbol, src.symbol_border  # (survival: drawn at the steps)
                s.symbol_border_width = src.symbol_border_width
                if out.family != "survival":
                    s.symbol_size = src.symbol_size
            s.error_width, s.error_color = src.error_width or s.error_width, src.error_color or s.error_color
            if s.kind in ("bar", "scatter", "points") and not key.endswith("stacked") and \
                    len(src.err_lo) == len(src.err_hi) == len(s.err_lo) == len(s.err_hi):  # error bars on one side only
                one = [(lo is None) != (hi is None) for lo, hi in zip(src.err_lo, src.err_hi, strict=True)]
                s.err_lo = [None if x and lo is None else v for x, lo, v in zip(one, src.err_lo, s.err_lo, strict=True)]
                s.err_hi = [None if x and hi is None else v for x, hi, v in zip(one, src.err_hi, s.err_hi, strict=True)]
            elif s.kind in ("bar", "scatter", "points") and not src.err_lo and not src.err_hi and \
                    any(x["direction"] == "none" for x in plots[:1]):
                s.err_lo, s.err_hi = [], []
            if t.kind == "xy" and s.symbol != "none" and src.symbol == "none":  # lines alone
                s.symbol = "none"
            s.step_width = src.step_width
            if s.kind == src.kind == "steps" and "inverted" not in key:
                s.band = src.band
            if s.connect and src.connect:
                s.line_width, s.line_color = src.line_width, src.line_color
    return out


HORIZONTAL = 0x80  # 0x0013 +29: categories down the left, values along the bottom (7 of 7 sample graphs, 0 of 96)
BOX_STYLE, BEFORE_AFTER = 4, 8  # 0x009C +133 (bundled samples: box and whiskers; a line to the next data set)
VIOLIN = 11  # 0x009C +133: violin (E-compare style probe, column and grouped)
# 0x009C +125: a box plot's whiskers (E-compare whisker probe; the bundled 10-90 sample has 2)
WHISKERS_AT = 125
# a box plot's values are drawn 0.72 pt per 0x009C +81 size step, not 1.58 (Prism's exports of the two
# bundled box samples: size 4 -> 2.7-2.9 pt dots)
BOX_SIZE_STEP = 0.72
WHISKERS = {0: "min_max", 1: "tukey", 2: "p10_90", 3: "p5_95", 6: "min_max_points"}  # 6: all values shown


UNUSED_SEGMENT = (0.0, 100.0, 10.0)  # 0x8025 of a segment the axis does not have (its id is no sign of that)


def _data_segment(sets: list, base: int):
    """A broken axis's segment holding the data: the 0x8025 settings at
    base + 1 / + 2 are segments when they are objects of their own (else
    their ids are their positions, 0 to 100 by 10) and lie above the main
    one (the bundled asterisks sample: 0..40 under 50..80, its length in the
    low 16 bits of +30); graph() keeps both as the axis's segments."""
    main = sets[base] if base < len(sets) else None
    for k in (2, 1):
        if main is None or base + k >= len(sets):
            continue
        seg = sets[base + k]
        unused = (seg.min, seg.max, seg.major_tick) == UNUSED_SEGMENT
        if not unused and seg.object_id != base + k and seg.max > seg.min >= main.max and not seg.log10 and \
                60 <= seg.length & 0xFFFF <= 12000:
            return seg
    return main


XY_BAR_STEP = 1.44  # points per size code above 2 (measured on the PDFs of six graphs, codes 4 and 6)
XY_BAR_WIDTH = 0.45  # of the smallest step between X values (as refract.render.graph_types draws xy_bars)


def _x_step(g: Graph) -> float:
    xs = sorted({x for s in g.series if s.kind == "bar" for x in s.xs})
    return min((b - a for a, b in itertools.pairwise(xs)), default=0.0)  # 0: one X (qt.ONE_BAR)


def _bands(g: Graph) -> None:
    """A fitted curve's confidence band: the limits at each point of a line
    without symbols are lines of their own, not a bar per point."""
    edges = []
    for i, s in enumerate(g.series):
        if not (s.connect and s.symbol == "none" and len(s.xs) >= CURVE_POINTS):
            continue
        for ys in (s.err_lo, s.err_hi):
            if any(y is not None for y in ys):
                edges.append(build.Series("", "line", list(s.xs), list(ys), connect=True, color=s.color,
                                          line_color=s.line_color, line_width=min(s.line_width, 0.72),
                                          in_legend=False, dash=bool(s.band and s.band["dash"]), colored_as=i))
        if s.band is not None:
            s.band = {**s.band, "lo": s.err_lo, "hi": s.err_hi}
        s.err_lo, s.err_hi = [], []
    if edges and g.legend_pos is not None:
        g.legend_pos = g.legend_pos + [(0.0, 0.0)] * len(edges)
    g.series += edges


CURVE_POINTS = 50  # a line with at least this many points is a curve an analysis wrote (Prism's: 150 to 1000)


def _right_axis(g: Graph, ch: list, plots: list[dict], sets: list, modes: list, minors: list[int], refs: list[int],
                objs: dict, label, use_cached: bool) -> None:
    """Data sets plotted on the right Y axis, on its own scale (linear, logarithmic, probability or broken).
    With every data set on the right, its range is the graph's and the left axis is not drawn."""
    on = [ps["right"] for ps in plots[:len(g.series)]]
    if not any(on) or len(sets) < 7 or g.family not in ("xy", "grouped", "column"):
        return
    r, main, y = _data_segment(sets, 6), sets[6], g.y_axis
    if not r.max > r.min:
        return
    ax = Axis(label_style=label or y.label_style, minor_auto=False)
    flags = modes[2].flags if len(modes) > 2 else 0
    base = AM.LOG_BASES.get(r.log10)
    manual = bool(flags & F.AxisMode.MANUAL_RANGE)
    known = use_cached or manual
    ax.cached = use_cached and not manual and r is main
    if _probability(ax, ch, 2, main):
        pass
    elif base:
        ax.log, ax.base = True, base
        if known:
            ax.min, ax.max = float(base) ** r.min, float(base) ** r.max
        ax.minor = minors[6] if len(minors) > 6 else 0
    elif r is not main and 60 <= main.length <= 12000 and main.major_tick > 0:  # broken: two segments
        ax.segments = [(main.min, main.max, main.major_tick, main.length * U),
                       (r.min, r.max, r.major_tick, (r.length & 0xFFFF) * U)]
        ax.min, ax.max, ax.tick = main.min, r.max, r.major_tick
    else:
        if known:
            ax.min, ax.max = r.min, r.max
        if (use_cached or flags & F.AxisMode.MANUAL_TICK) and r.major_tick > 0:
            ax.tick = r.major_tick
        ax.minor = minors[6] if len(minors) > 6 else 0
    if len(refs) > 2 and refs[2] in objs:
        txt, ax.title_style = objs[refs[2]]
        txt = _one_line(txt)
        ax.title = "" if txt in PLACEHOLDERS else txt
    g.right_axis = ax
    if all(on):
        y.min, y.max, y.tick, y.log, y.base, y.segments, y.minor, y.probability = \
            ax.min, ax.max, ax.tick, ax.log, ax.base, ax.segments, ax.minor, ax.probability
        g.left_axis = False
        return
    for s, right in zip(g.series, on, strict=False):
        s.right = right


def _plot_kinds(g: Graph, t: DataTable, plots: list[dict]) -> None:
    """Plot styles drawn by Refract's graph types: box and whiskers (the
    whiskers the plot names, the values beyond them as symbols; all values
    over the box when the plot shows them), violins, and before-
    after lines from each plot with style 8 to the next data set, row by row,
    the values as symbols without centre lines (bundled samples)."""
    from . import graph_types as GT

    if g.family == "grouped" and plots:
        _grouped_boxes(g, t, plots)
    if g.family != "column" or not plots:
        return
    styles = [ps["style"] for ps in plots]
    if BOX_STYLE in styles or VIOLIN in styles:
        for j, (s, ps) in enumerate(zip(g.series, plots, strict=False)):
            if ps["style"] not in (BOX_STYLE, VIOLIN):
                continue
            vals = [v for v in t.values(j, 0) if v is not None] if j < len(t.datasets) else []
            violin = ps["style"] == VIOLIN
            b, out = GT.box_stats(vals, "min_max" if violin else ps.get("whiskers", "min_max"))
            if b is not None and violin:
                b["kde"] = GT.kde(vals)
            s.kind, s.box = ("violin" if violin else "box"), [b]
            if not violin and ps.get("size_code"):
                s.symbol_size = BOX_SIZE_STEP * ps["size_code"]
            s.ys = [b["med"] if b else None]
            s.err_lo, s.err_hi = [b["lo"] if b else None], [b["hi"] if b else None]
            s.points = [vals if ps["points"] else out]
            s.width = s.width or build.COLUMN_BAR_WIDTH
    if BEFORE_AFTER in styles:
        n = max((len(t.values(j, 0)) for j in range(len(t.datasets))), default=0)
        lines = []
        for j, ps in enumerate(plots):
            if ps["style"] != BEFORE_AFTER or j + 1 >= len(g.series) or j + 1 >= len(t.datasets) or \
                    plots[j + 1]["style"] == MEANS:
                continue
            a = t.values(j, 0)
            end = next((k for k in range(j + 1, len(plots)) if plots[k]["style"] == MEANS), len(plots))
            later = range(j + 1, min(end, len(g.series), len(t.datasets)))
            for r in range(n):
                if r >= len(a) or a[r] is None:
                    continue
                for k in later:  # a row's line passes over the columns without a value (Prism, E-frozen)
                    b = t.values(k, 0)
                    if r < len(b) and b[r] is not None:
                        lines.append(build.Series("", "line", [float(j), float(k)], [a[r], b[r]], connect=True,
                                                  color=g.series[j].color, in_legend=False))
                        break
        for j, s in enumerate(g.series):  # the values at their column, no centre line
            if (s.kind == "scatter" or s.kind == "points" and styles[j] == BEFORE_AFTER) and j < len(t.datasets):
                s.kind, s.spread_step = "points", 0.0
                vals = t.values(j, 0)
                s.xs = [float(j)] * len(vals)
                s.ys = list(vals)
                s.err_lo, s.err_hi, s.points = [], [], []
        g.series = lines + g.series


def _plot_styles(g: Graph, t: DataTable, plots: list[dict], error: str, kind: int | None) -> None:
    """The marks of each column or grouped data set by its own plot style (a
    graph can mix them), in place of build's default for the table: bars with
    or without the values, the values alone, the mean as a symbol; and data
    sets drawn at the place of the one before."""
    if g.family == "column":
        for j, (_s, ps) in enumerate(zip(g.series, plots, strict=False)):
            if ps["style"] not in COLUMN_SCATTER or (ps["style"] == SCATTER and ps["bar"]):
                build.column_bars(g, t, error, only=j)
        if plots and all(ps["style"] in SCATTER_STYLES for ps in plots):
            build.mean_symbols(g, error)
        else:
            for j, ps in enumerate(plots[:len(g.series)]):
                if ps["style"] == MEANS:
                    build.mean_symbols(g, error, only=j)
        return
    if g.family != "grouped" or t.kind != "grouped":
        return
    centred = kind == XY_KIND  # every data set at the middle of its row, joined by lines
    slots, at = 0, []
    for j, ps in enumerate(plots[:len(g.series)]):
        slots += j == 0 or ps["arrange"] != OVERLAID
        at.append(slots - 1)
    rows = len(g.categories) if len(g.categories) != len(g.series) or t.n_rows > 1 else 1
    for j, (s, ps) in enumerate(zip(g.series, plots, strict=False)):
        if ps["style"] == MEANS or centred:
            build.mean_symbols(g, error, only=j)
        elif ps["style"] == VALUES or (ps["style"] == SCATTER and not ps["bar"]):
            s.kind, s.spread_step = "scatter", GROUPED_SCATTER_STEP
            if ps["style"] == VALUES:  # no centre line or error bars
                s.ys, s.err_lo, s.err_hi = [None] * len(s.ys), [], []
        if rows > 1 and centred:
            s.xs = [float(r) for r in range(len(s.xs))]
        elif rows > 1 and slots < len(at):
            pitch = 1 / (slots + build.DEFAULT.grouped_gap)
            s.xs = [r + (at[j] - (slots - 1) / 2) * pitch for r in range(len(s.xs))]
            s.width = build.DEFAULT.grouped_bar_fraction * pitch
    if rows > 1 and slots == 1 and plots and not centred and all(s.kind in ("bar", "scatter") for s in g.series):
        g.x_as_columns = True  # one place in each row (a single data set, or bars over bars): as wide as a column graph's
        for s in g.series:
            s.width = 1 / 1.5


def _plot_centres(g: Graph, t: DataTable, plots: list[dict]) -> None:
    """Column and grouped plots whose centre and error bars build does not
    draw from the error kind (mean only, medians, ranges, a column scatter's
    mean, an error kind of its own): recomputed from the values (refract.render.graph_types.summary, Prism's quantiles)."""
    from . import graph_types as GT

    if g.family not in ("column", "grouped") or t.data_format not in ("y_replicates", "y_single") or \
            not plots:
        return
    if g.family == "column":
        groups = GT.groups(t)
        cols = [[vals] for _, vals in groups]
    else:
        _rows, _sets, vals = GT.cells(t, keep_empty=True)  # row by row, as the series' positions
        cols = [[vals[r][j] for r in range(len(vals))] for j in range(len(_sets))]
    for j, (s, ps) in enumerate(zip(g.series, plots, strict=False)):
        plot = ps.get("plot")
        if plot is None or j >= len(cols) or s.kind not in ("bar", "scatter", "points") or \
                (g.family == "grouped" and ps["style"] == VALUES):
            continue
        # build draws the first data set's error kind, and a column scatter at its median
        if plot in BUILT_PLOTS and ps["error"] == plots[0]["error"] and not (g.family == "column" and s.kind == "scatter"):
            continue
        sm = [GT.summary(v, "mean" if plot == "none" and s.kind == "bar" else plot) for v in cols[j][:len(s.xs)]]
        s.ys = [c for c, _, _ in sm]
        s.err_lo, s.err_hi = [lo for _, lo, _ in sm], [hi for _, _, hi in sm]


def _grouped_boxes(g: Graph, t: DataTable, plots: list[dict]) -> None:
    """Grouped plots in box (the plot's whiskers) or violin style: one box per row
    at the data set's place, Prism's colours kept (E-compare style probe)."""
    from . import graph_types as GT

    if not any(ps["style"] in (BOX_STYLE, VIOLIN) for ps in plots):
        return
    _rows, _sets, vals = GT.cells(t, keep_empty=True)  # row by row, as the series' positions
    m = max(len(g.series), 1)
    for j, (s, ps) in enumerate(zip(g.series, plots, strict=False)):
        if ps["style"] not in (BOX_STYLE, VIOLIN) or j >= len(_sets):
            continue
        violin = ps["style"] == VIOLIN
        boxes, outs = [], []
        for r in range(len(s.xs)):
            v = vals[r][j] if r < len(vals) else []
            b, out = GT.box_stats(v, "min_max" if violin else ps.get("whiskers", "min_max"))
            if b is not None and violin:
                b["kde"] = GT.kde(v)
            boxes.append(b)
            outs.append(v if ps["points"] else out)
        s.kind, s.box = ("violin" if violin else "box"), boxes
        if not violin and ps.get("size_code"):
            s.symbol_size = BOX_SIZE_STEP * ps["size_code"]
        s.ys = [b["med"] if b else None for b in boxes]
        s.err_lo, s.err_hi = [b["lo"] if b else None for b in boxes], [b["hi"] if b else None for b in boxes]
        s.points = outs
        s.width = build.DEFAULT.grouped_bar_fraction / (m + build.DEFAULT.grouped_gap)


def _estimation_settings(g: Graph, ch, plots: list[dict], axes_refs: list[int], objs: dict, live: list[int]) -> Graph:
    """An estimation plot's own parts from the file: the right axis title
    (the third axis's text), the symbols' size, shape and colour and the
    pair lines' width (the first plot's settings)."""
    if len(axes_refs) > 2 and axes_refs[2] in objs:
        txt, ts = objs[axes_refs[2]]
        if txt.strip() and txt not in PLACEHOLDERS:
            g.estimation["right_title"] = txt
        g.estimation["right_style"] = ts
    if plots:
        ps = plots[0]
        g.estimation["symbol_size"] = ps["symbol_size"] or g.estimation["symbol_size"]
        g.estimation["line_width"] = ps["line_width"] or g.estimation["line_width"]
        if ps["shape"] in SHAPES:
            g.estimation["symbol"] = SHAPES[ps["shape"]]
    colors = plot_colors(_store(ch))
    if colors and colors[0].get("symbol"):
        g.estimation["color"] = colors[0]["symbol"]
    return g


def _pie_settings(g: Graph, ch, ps: dict, rect, objs) -> None:
    """Pie: the plot rectangle is the pie's square; slice fills; donut hole
    (chart type 3; 0.5 of the radius on the one corpus donut); legend entries
    with Prism's own texts and their slices' fills."""
    if rect is not None:
        g.x_length = g.y_length = (rect[2] - rect[0]) * U
    s = g.series[0]
    s.slice_fills = slice_fills(_store(ch)) or None
    kind = next((struct.unpack_from("<I", c.payload, 20)[0] for c in ch if c.tag == TAG_PIE and c.payload
                 and len(c.payload) >= 24), None)
    s.hole = DONUT_HOLE if kind == PIE_DONUT or ps["pie"] == 3 else 0.0
    s.stacked_bar = kind in (PIE_STACKED_BAR, PIE_STACKED_BAR_H)
    g.horizontal = kind == PIE_STACKED_BAR_H
    # 0x80D6 +16 bit 0: the pie's outer edge and the swatches outlined, bit 1: the lines between
    # slices; their widths f32 +592 / +596 in 1/600 inch (E-borders-prism)
    pie = next((c.payload for c in ch if c.tag == TAG_PIE and c.payload and len(c.payload) >= 600), None)
    if pie is not None:
        outer, inner = (max(0.0, w) * U for w in struct.unpack_from("<2f", pie, 592))
        if pie[16] & 1 and outer:
            s.border_width = outer
            s.symbol_border = _pie_border(_store(ch)) or (0, 0, 0, 255)
        if pie[16] & 2 and inner:
            s.slice_border = _pie_border(_store(ch), "clInnerBorderColor") or (0, 0, 0, 255)
            s.slice_border_width = inner
    texts, fills, rows = [], [], []
    for e in legend_entries(ch):
        txt, ts = objs.get(e["text"], ("", g.legend_style))
        txt, row = txt.replace("\r", " ").strip(), e["index"]
        rows.append(row)
        g.legend_style = ts
        if not (row < len(s.ys) and s.ys[row]):  # Prism shows no entry without a slice (E-borders-prism)
            texts.append("")
            fills.append(None)
            continue
        if txt == f"Row {row + 1}":  # a placeholder: Prism puts the row's title there when it draws
            txt = (g.categories[row] if row < len(g.categories) else "") or "Legend"
        texts.append(txt)
        sf = s.slice_fills or []
        fills.append(sf[row] if e["swatch"] and row < len(sf) else None)
    at = g.legend_pos or []
    if len(at) == len(texts) and len({round(x, 1) for x, _ in at}) == 1 and at == sorted(at, key=lambda p: p[1]):
        shown = [i for i, x in enumerate(texts) if x]  # one column: Prism closes up the ones it shows
        texts, fills, g.legend_pos = [texts[i] for i in shown], [fills[i] for i in shown], at[:len(shown)]
        rows = [rows[i] for i in shown]
    g.legend_texts, g.legend_fills, g.legend_rows = texts, fills, rows
