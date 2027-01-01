"""What Prism keeps of a frozen graph (docs/format/findings.md, "Frozen graphs"): where each plot was drawn, so that
the graph still shows it when its data have changed.

A chunk 0x20D1 per plot, after its 0x009C: nine int32 (kind, points, numbers per point, numbers in all, whether lines
follow, -1, -1, 0, -1), then the numbers: places in 1/600 inch from the axes' lower left corner. Grouped graphs whose
symbols, boxes or violins are drawn row by row have a chunk 0x20D0 per row besides, the same with the row's number at
the sixth place. Prism lays nothing out on a frozen sheet, so this is for graphs it has laid out itself (laid_out);
their places are taken from the graph as Refract draws it.
"""

from __future__ import annotations

import itertools
import struct

from ..render import qt
from ..render.model import Graph, Series
from . import bundle as B
from .graph_patch import plot_records
from .pcff import walker
from .pcff.walker import Chunk

TAG, ROW_TAG = 0x20D1, 0x20D0
XY, GROUPED, GROUPED_H, SCATTER, BOX, BAR, BAR_H, MEANS, LINED, PIE, HEAT, VIOLIN = range(12)
STYLE_AT, PLOT_ID_AT = 133, 158  # in 0x009C and in the plot object's 0x00DB
UNIT = 600 / 72 / qt.DRAWN
NONE = -1  # a place without a value
CENSORED = 0x80000
HEAT_COLUMN = 0x80F6
CENSOR_TICK = 14  # symbol code


class CannotKeep(ValueError):
    """A graph that Prism cannot be made to keep as it is drawn."""


def _record(kind: int, per: int, numbers: list[int], points: int, spare: int, lines: list[int] | None = None,
            row: int | None = None, after: int = 0) -> bytes:
    """spare: how many unused points Prism leaves room for."""
    numbers = numbers + [0] * (per * spare)
    head = (kind, points, per, len(numbers), 1 if lines is not None else 0, -1 if row is None else row, -1, after, -1)
    return struct.pack(f"<{9 + len(numbers) + len(lines or ())}i", *head, *numbers, *(lines or ()))


class _Places:
    """A data set's values as places from the axes' lower left corner, whichever way the graph runs."""

    def __init__(self, g: Graph, lay, s: Series):
        self.g, self.lay, self.s = g, qt.lay_of(lay, s), s
        self.h = lay.horizontal
        self.left, self.top, self.right, self.bottom = lay.plot
        scale = self.lay.x if self.h else self.lay.y
        self.foot = self.value(scale.foot(g.family == "column"))
        along = self.lay.y if self.h else self.lay.x
        self.unit = abs(along(1.0) - along(0.0)) if g.family not in ("xy", "survival") else 1.0

    def value(self, v: float | None) -> int:
        if v is None:
            return NONE
        p = (self.lay.x if self.h else self.lay.y)(v)
        return int(((p - self.left) if self.h else (self.bottom - p)) * UNIT + 0.05)

    def along(self, x: float, off: float = 0.0) -> int:
        """off: points towards higher places."""
        p = (self.lay.y if self.h else self.lay.x)(x)
        return int((((self.bottom - p) if self.h else (p - self.left)) + off) * UNIT + 0.05)

    def crowd(self, i: int) -> list[tuple[int, int]]:
        """The individual values at position i, set apart where they would overlap."""
        s, values = self.s, self.s.points[i] if i < len(self.s.points) else []
        scale = self.lay.x if self.h else self.lay.y
        foot = self.left if self.h else self.bottom
        at = [scale(v) for v in values]
        if self.h:  # counted from the axis upwards, as on an upright graph
            at = [2 * foot - p for p in at]
        step = qt.point_step(self.g, s, self.unit, (lambda v: 2 * foot - scale(v)) if self.h else scale, foot=foot)
        return [(self.along(s.xs[i], o * step), self.value(v))
                for v, o in zip(values, qt.spread(at, s.symbol_size, foot), strict=True)]


def _at(values, i: int):
    return values[i] if i < len(values) else None


def _middle(s: Series, i: int) -> float | None:
    """The value a row's record is at: what is drawn there, or the mean of its values."""
    b, y, values = _at(s.box or [], i), _at(s.ys, i), _at(s.points, i)
    if b:
        return b["med"] if s.kind == "violin" else b["lo"]
    return sum(values) / len(values) if y is None and values else y


def _error(p: _Places, s: Series, i: int) -> list[int]:
    """The bar's upper and lower end; the one that is not drawn too, as far from the value as the other."""
    lo, hi, y = _at(s.err_lo, i), _at(s.err_hi, i), _middle(s, i)
    if y is None or lo is None and hi is None:
        return [0, 0]
    return [p.value(2 * y - lo if hi is None else hi), p.value(2 * y - hi if lo is None else lo)]


def _has_error(s: Series) -> bool:
    return any(v is not None for v in (*s.err_lo, *s.err_hi))


def _five(p: _Places, s: Series, i: int) -> list[int]:
    b = (s.box or [])[i] if i < len(s.box or []) else None
    if not b:
        return [NONE] * 12
    x = p.along(s.xs[i])
    if s.kind == "floating":
        centre = b["mean"] if b.get("centre") == "mean" else b["med"]
        vs = (b["lo"], b["lo"], centre, b["hi"], b["hi"], b["hi"])
    else:
        few = b.get("n", qt.BOX_MIN_N) < qt.BOX_MIN_N  # drawn as a median and its whiskers
        vs = (b["lo"], b["med"] if few else b["q1"], b["med"], b["med"] if few else b["q3"], b["hi"], b["mean"])
    return [n for v in vs for n in (x, p.value(v))]


def _violin(p: _Places, s: Series, i: int) -> list[int]:
    """The outline, a row per 1/600 inch (value, left, right), then the median's and the quartiles' lines."""
    b = (s.box or [])[i] if i < len(s.box or []) else None
    if not b or not b.get("kde"):
        raise CannotKeep("a violin without an outline")
    if p.lay.x.log if p.h else p.lay.y.log:
        raise CannotKeep("violins on a log axis")
    kde, x = sorted(b["kde"]), s.xs[i]
    peak = max(d for _, d in kde) or 1.0
    half = qt._bar_half(s, p.unit, qt.box_border(s), p.g.family)
    lo, hi = p.value(kde[0][0]), p.value(kde[-1][0])
    places = [(p.value(v), d) for v, d in kde]

    def wide(at: float) -> list[int]:
        w = next((da + (db - da) * (at - a) / ((b_ - a) or 1) for (a, da), (b_, db) in itertools.pairwise(places)
                  if a <= at <= b_), 0.0)
        return [p.along(x, -half * w / peak), p.along(x, half * w / peak)]

    rows = [[y, *wide(y)] for y in range(lo, hi + 1)]
    rows += [[y, *wide(y)] for y in (p.value(b[k]) for k in ("med", "q1", "q3"))]
    mid = p.along(x)
    return [n for r in [*rows, [1, mid, mid], [1, mid, mid], [hi - lo + 1, 0, 0]] for n in r]


def _join(kind: int, left: int, right: int, ends: list[tuple[int, int] | None], room: int) -> list[int]:
    """The lines to the next plot's points."""
    out = [kind, 0 if kind == MEANS else len(ends), left, right]
    for i, e in enumerate(ends):
        out += [*(e or (0, 0)), i << 16 | i, 1 if e else 0]
    return out + [0] * (4 * (room - len(ends)))


def _column(g: Graph, lay, series: list[Series], styles: list[int], ids: list[int], rows: int) -> list[list[tuple]]:
    out = []
    for k, s in enumerate(series):
        p, style = _Places(g, lay, s), styles[k]
        x, y, err = p.along(s.xs[0]), _at(s.ys, 0), _error(p, s, 0)
        if s.kind == "violin":
            v = _violin(p, s, 0)
            rec = _record(VIOLIN, 3, v, len(v) // 3, rows + 1)
        elif s.kind in ("box", "floating"):
            rec = _record(BOX, 2, _five(p, s, 0), 6, rows + 1)
        elif style == LINED:
            pts = [(p.along(x_), p.value(v)) for x_, v in zip(s.xs, s.ys, strict=False)]
            mean = [v for v in s.ys if v is not None]
            pts.append((x, p.value(sum(mean) / len(mean)) if mean else NONE))
            after = series[k + 1] if k + 1 < len(series) else None
            later = [(_Places(g, lay, t), t) for t in series[k + 1:]]
            ends = [next(((q.along(t.xs[i]), q.value(t.ys[i])) for q, t in later if _at(t.ys, i) is not None), None)
                    if v is not None else None for i, v in enumerate(s.ys)]  # over a column without the row's value
            rec = _record(LINED, 2, [n for a in pts for n in a], len(pts), 1,
                          _join(LINED, ids[k - 1] if k else -1, ids[k + 1] if after is not None else -1, ends, len(pts) + 1))
        elif style == SCATTER:
            pts = [*p.crowd(0), (x, p.value(y))] + ([tuple(err)] if _has_error(s) else [])
            rec = _record(SCATTER, 2, [n for a in pts for n in a], len(pts), 1)
        elif style == MEANS:
            after = series[k + 1] if k + 1 < len(series) else None
            q = _Places(g, lay, after) if after is not None else None
            end = (q.along(after.xs[0]), q.value(after.ys[0])) if q and _at(after.ys, 0) is not None else None
            rec = _record(MEANS, 4, [x, p.value(y), *err], 1, rows, _join(MEANS, -1, -1, [end], rows + 1))
        elif s.kind == "bar":
            rec = _record(BAR_H if p.h else BAR, 5, [x, p.value(y), 0, 0, 0, x, p.foot, p.value(y), *err], 2, rows)
        else:
            raise CannotKeep("this kind of column graph")
        out.append([(TAG, rec)])
    return out


def _grouped(g: Graph, lay, series: list[Series], styles: list[int], ids: list[int]) -> list[list[tuple]]:
    out = []
    for k, s in enumerate(series):
        p, style, n = _Places(g, lay, s), styles[k], len(s.xs)
        five = _has_error(s) and s.kind not in qt.BOX_KINDS
        base = s.base or []
        nums: list[int] = []
        for i, x in enumerate(s.xs):
            nums += [p.along(x), p.foot if _at(base, i) is None else p.value(base[i]), p.value(_middle(s, i))]
            if five:
                nums += _error(p, s, i)
        chunks = [(TAG, _record(GROUPED_H if p.h else GROUPED, 5 if five else 3, nums, n, 1))]
        if style == MEANS:
            v = [m for i, x in enumerate(s.xs) for m in (p.along(x), p.value(_at(s.ys, i)), *_error(p, s, i))]
            chunks.append((ROW_TAG, _record(MEANS, 4, v, n, 0, after=1)))
        reps = max((len(v) for v in s.points), default=0)
        for i in range(n) if style != MEANS else ():
            if s.kind == "violin":
                v = _violin(p, s, i)
                rec = _record(VIOLIN, 3, v, len(v) // 3, max(reps, 3), row=i, after=i + 1)
            elif s.kind in ("box", "floating"):
                rec = _record(BOX, 2, _five(p, s, i), 6, max(reps, 3), row=i, after=i + 1)
            elif style == LINED:
                rec = _lined_row(g, lay, series, ids, k, i, p)
            elif style == SCATTER and i < len(s.points):
                pts = [*p.crowd(i), (p.along(s.xs[i]), p.value(_middle(s, i))), tuple(_error(p, s, i))]
                rec = _record(SCATTER, 2, [m for a in pts for m in a], len(pts), 0, row=i, after=i + 1)
            else:
                break
            chunks.append((ROW_TAG, rec))
        out.append(chunks)
    return out


def _lined_row(g: Graph, lay, series: list[Series], ids: list[int], k: int, i: int, p: _Places) -> bytes:
    s = series[k]
    x, values = p.along(s.xs[i]), list(_at(s.points, i) or [])
    after = series[k + 1] if k + 1 < len(series) else None
    pts = [(x, p.value(v)) for v in values] + [(x, p.value(_middle(s, i)))]
    ends: list = [None] * len(values)
    if after is not None:
        q, theirs = _Places(g, lay, after), list(_at(after.points, i) or [])
        ends = [(q.along(after.xs[i]), q.value(theirs[j])) if j < len(theirs) else None for j in range(len(values))]
    return _record(LINED, 2, [n for a in pts for n in a], len(pts), 0,
                   _join(LINED, ids[k - 1] if k else -1, ids[k + 1] if after is not None else -1, ends, len(pts)),
                   row=i, after=i + 1)


def _xy(g: Graph, lay, plot: int, table) -> list[tuple]:
    """A data set of an XY graph: every row's point, a row without a value as well."""
    own = [s for s in g.series if s.plot == plot or s.part_of is not None and g.series[s.part_of].plot == plot]
    if not own or any(s.right != own[0].right for s in own):
        raise CannotKeep("this data set")
    s = own[0]
    p = _Places(g, lay, s)
    if s.points and any(len(v) > 1 for v in s.points):
        raise CannotKeep("an XY graph of individual replicates with their means")
    if len(own) > 1 and any(q.connect for q in own):  # Prism keeps these lines in a 0x809E of their own
        raise CannotKeep("a line through each replicate")
    if _has_error(s):
        nums = []
        for i, x in enumerate(s.xs):
            y, ends = p.value(s.ys[i]), _error(p, s, i)
            nums += [NONE] * 4 if s.ys[i] is None else [p.along(x), y, *(ends if any(ends) else (y, y))]
        return [(TAG, _record(XY, 4, nums, len(s.xs), 0))]
    nums = [n for i in range(len(s.xs)) for q in own for n in
            ((p.along(q.xs[i]), p.value(q.ys[i])) if q.ys[i] is not None else (NONE, NONE))]
    return [(TAG, _record(XY, 2, nums, len(nums) // 2, 0))]


def _survival(g: Graph, lay, plot: int, table) -> list[tuple]:
    """A curve: its start, then for each time in the table (of any group) the height it comes to there and whether
    a subject was censored; no place at another group's times."""
    s = next((s for s in g.series if s.plot == plot and s.kind != "line" and s.xs), None)
    j = None if s is None else next((j for j, d in enumerate(table.datasets) if d.uid and d.uid == s.uid), None)
    if j is None or _has_error(s) or s.band is not None:
        raise CannotKeep("this survival curve")
    p, codes = _Places(g, lay, s), table.values(j, 0)
    seen: dict[float, list[float]] = {}  # time -> the group's codes there
    for i, x in enumerate(table.x_values()):
        if x is not None and any(_at(table.values(k, 0), i) is not None for k in range(len(table.datasets))):
            seen.setdefault(x, []).extend(c for c in codes[i:i + 1] if c is not None)
    steps = [(x, y) for x, y in zip(s.xs, s.ys, strict=True) if y is not None]
    nums = [p.along(0.0), p.value(steps[0][1]), 0]
    for x in sorted(seen):
        y = next((y for a, y in reversed(steps) if a <= x + 1e-9), None)
        nums += [p.along(x), p.value(y), 0 if all(seen[x]) else CENSORED] if seen[x] else [NONE, NONE, 0]
    if s.kind == "steps" and s.sizes is None:
        return [(TAG, _record(XY, 3, nums, len(nums) // 3, 0))]
    nums = [n for i, n in enumerate(nums) if i % 3 != 2]  # its symbols do not tell who was censored
    return [(TAG, _record(XY, 2, nums, len(nums) // 2, 0))]


def _heat(g: Graph, ch: list[Chunk]) -> list[Chunk]:
    """A heat map's chunks with the values and colours of its cells (a 0x80F6 per column, 20 bytes per row)."""
    h, out, col = g.heatmap, [], 0
    span = (h["hi"] - h["lo"]) or 1.0
    for c in ch:
        if c.tag == HEAT_COLUMN and c.payload and len(c.payload) >= 64:
            q = bytearray(c.payload)
            rows, = struct.unpack_from("<I", q, 40)
            if rows != len(h["rows"]) or len(q) < 64 + 20 * rows or col >= len(h["cols"]):
                raise CannotKeep("this heat map")
            struct.pack_into("<4i", q, 20, 0, -1, 0, -1)
            for r in range(rows):
                v = _at(h["values"][r], col)
                if v is None:
                    raise CannotKeep("a heat map with empty cells")
                struct.pack_into("<I4BdI", q, 64 + 20 * r, 1, *qt.colormap(h["cmap"], (v - h["lo"]) / span)[:4], v, r)
            c, col = Chunk(c.offset, c.tag, bytes(q), c.depth), col + 1
        elif c.tag == 0x8028 and c.payload and len(c.payload) >= 116:
            q = bytearray(c.payload)
            q[14], q[19], q[112] = 2, 1, 64
            c = Chunk(c.offset, c.tag, bytes(q), c.depth)
        out.append(c)
    return out


def laid_out(ch: list[Chunk]) -> bool:
    """Whether Prism has drawn the graph and kept how (a graph Refract made has none of it before)."""
    tags = {c.tag for c in ch}
    return 0x0016 in tags and 0x8080 in tags


def frozen(g: Graph, ch: list[Chunk], table) -> list[Chunk]:
    """The graph's chunks (as Prism laid it out) with the records of what is drawn: g, made from them and the table.
    CannotKeep: a kind that is not written."""
    if laid_out(ch) and g.heatmap is not None and g.cluster is None:
        blank = [(TAG, struct.pack("<9i", HEAT, 0, 2, 0, 0, 0, -1, 0, -1))]
        ch = _heat(g, ch)
        return _with(ch, [blank for _ in plot_records(ch)])
    out = _with(ch, _records(g, ch, table.n_rows if table is not None else 0, table))
    ticked = [any(s.plot == i and s.kind == "steps" and s.sizes is None for s in g.series)
              for i in range(len(plot_records(ch)))]
    for (head, rec), on in zip(plot_records(out), ticked, strict=True):
        if on and head is not None:  # censored subjects: Prism puts its symbols there on a frozen sheet unless told
            q, h = bytearray(rec.payload), bytearray(head.payload)
            q[34] = q[109] = h[60] = CENSOR_TICK
            rec.payload, head.payload = bytes(q), bytes(h)
    return out


def _records(g: Graph, ch: list[Chunk], rows: int, table) -> list[list[tuple[int, bytes]]]:
    """The chunks of each plot, in the file's order. rows: the table's."""
    if not laid_out(ch):
        raise CannotKeep("Prism has not drawn it yet")
    if g.estimation is not None or g.waffle is not None or g.cluster is not None or g.risk is not None:
        raise CannotKeep("this kind of graph")
    lay = qt.layout(g)
    recs = plot_records(ch)
    ids = [struct.unpack_from("<I", d.payload, PLOT_ID_AT)[0] for d in _plot_ids(ch)]
    if len(ids) != len(recs):
        raise CannotKeep("its plots")
    styles = [r.payload[STYLE_AT] for _h, r in recs]
    if g.family == "xy" or not any(styles) and g.family == "grouped":  # (a line per replicate)
        return [_xy(g, lay, i, table) for i in range(len(recs))]
    if g.family == "pie":  # the slices themselves are in the laid-out graph's other chunks
        n = len(g.series[0].ys)
        return [[(TAG, _record(PIE, 2, [n_ for k in range(n) for n_ in (184 + 277 * k, NONE)], n, 0))] for _ in recs]
    if g.family == "survival" and table is not None:
        return [_survival(g, lay, i, table) for i in range(len(recs))]
    if g.family not in ("column", "grouped"):
        raise CannotKeep("this kind of graph")
    series = []
    for i in range(len(recs)):
        s = next((s for s in g.series if s.plot == i and s.part_of is None and s.kind != "line"), None)
        if s is None or s.right:
            raise CannotKeep("a data set that is not drawn")
        series.append(s)
    nested = any(len(s.xs) > 1 for s in series) and LINED not in styles
    return _column(g, lay, series, styles, ids, rows) if g.family == "column" and not nested else _grouped(g, lay, series, styles, ids)


def _plot_ids(ch: list[Chunk]) -> list[Chunk]:
    out = []
    for k, c in enumerate(ch):
        if c.tag == 0x8020 and c.payload and c.payload[:2] == b"\x09\x00":
            out += [next(d for d in ch[k + 1:k + 8] if d.tag == 0x00DB)]
    return out


def _with(ch: list[Chunk], chunks: list[list[tuple[int, bytes]]]) -> list[Chunk]:
    out, todo = [], {id(r): (h, c) for (h, r), c in zip(plot_records(ch), chunks, strict=True)}
    for c in release(ch):
        out.append(c)
        if id(c) in todo:
            _head, new = todo[id(c)]
            out += [Chunk(c.offset, tag, data, c.depth) for tag, data in new]
    return out


def _signs(c: Chunk) -> list[float]:
    """What of a record tells the data it was made from: without the order in which crowded points sit side by side,
    and of a violin the median and the quartiles."""
    if c.tag == HEAT_COLUMN:
        return [struct.unpack_from("<d", c.payload, 72 + 20 * r)[0] for r in range((len(c.payload) - 64) // 20)]
    v = struct.unpack(f"<{len(c.payload) // 4}i", c.payload)
    numbers = v[9:9 + v[1] * max(v[2], 1)]
    if v[0] == VIOLIN:
        return [VIOLIN, *numbers[-18::3][:3]]
    if v[0] == SCATTER:
        return [SCATTER, v[1], *sorted(numbers[1::2])]
    if v[0] in (GROUPED, GROUPED_H):  # with the ends of error bars that are not drawn, or without
        return [v[0], v[1], *(n for k, n in enumerate(numbers) if k % v[2] < 3)]
    return [v[0], v[1], v[2], *numbers]


def alike(ours: list[Chunk], theirs: list[Chunk]) -> bool:
    """Both show the same: the same records, their places within two units (1/300 inch) of each other."""
    a, b = ([c for c in ch if c.tag in (TAG, ROW_TAG, HEAT_COLUMN)] for ch in (ours, theirs))
    if [c.tag for c in a] != [c.tag for c in b] or not a:
        return False
    for x, y in zip(a, b, strict=True):
        v, w = _signs(x), _signs(y)
        if len(v) != len(w) or any(abs(p - q) > (1e-9 * max(abs(p), abs(q)) if x.tag == HEAT_COLUMN else 2)
                                   for p, q in zip(v, w, strict=True)):
            return False
    return True


def release(ch: list[Chunk]) -> list[Chunk]:
    """The graph's chunks without them."""
    return [c for c in ch if c.tag not in (TAG, ROW_TAG)]


def write(arc, uid: str, chunks: list[Chunk] | None) -> list[str]:
    """Freeze a graph sheet of a file with its chunks (frozen) (None: let it follow its data again). Returns the entries changed."""
    name, sheet = f"graphs/{uid}/data.bin", f"graphs/{uid}/sheet.json"
    arc.put(name, walker.serialize(release(walker.parse(arc.read(name))) if chunks is None else chunks))

    def flag(d):
        if chunks is not None:
            d["isFrozen"] = True
        else:
            d.pop("isFrozen", None)

    B.edit_json(arc, sheet, flag)
    title = B.get_json(arc, sheet).get("title") or ""
    B.edit_json(arc, "document.json",
                lambda d: flag(d.setdefault("sheetAttributesMap", {}).setdefault(uid, {"title": title})))
    return [name, sheet, "document.json"]
