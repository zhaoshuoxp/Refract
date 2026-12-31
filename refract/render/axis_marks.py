"""What a Prism graph draws on and between its axes besides the ticks: grid
lines, a frame, lines and shaded zones at chosen values, own tick labels, and
the numbers' format (E-axis-marks in docs/format/findings.md).

Where Prism keeps them:
  0x8025 (each axis's main setting)  +27 what labels the axis (XY: 3 the row titles), +32 its distance from the plot
                                     (u16, 1/600 inch), +78 ticks and +80 numbers (0: none), +28 scale (0 linear, 1 log10, 2 log2, 5 time),
                                     +82 reversed, +84 number format, +86 decimals, +88 which ticks are drawn,
                                     +102 suffix, +112 prefix
  0x0026 (0x00F1 on category axes)   one custom tick: f64 value, +8 kind, +10 its text
  0x00A2 (0x00F2)                    the same tick's line and zone, in the same order
  0x0017 +32                         f64: where the other axis crosses (log axes: the exponent)
  0x0013 +30                         bit 0 a frame, bit 1 grid lines
  0x00A4                             the major, then the minor grid lines: +8 style, +12 colour, +16 on X,
                                     +18 on Y, +24 width
  0x8020 type 8, its 0x0023          an axis line: +4 colour, +22 width
Widths are f32 in 1/600 inch.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

from ..formats.pcff import fields as F
from ..model.dates import DATE_FORMATS
from .color import to_srgb

U = 72 / 600  # points per file unit
STYLES = {1: "dash", 2: "dot"}  # line style codes; others solid
FRAME, GRID = 1, 2  # 0x0013 +30
ROW_TITLES = (2, 3)  # 0x8025 +27
LOG_BASES = {1: 10, 2: 2}  # 0x8025 +28
TIME, FIRST_CLOCK = 5, 3  # 0x8025 +28: elapsed times; no code from 3 on is a scale of plain numbers
FIRST_DATE_FORMAT = 40  # 0x8025 +84 on a scale of dates: 40 to 54 (E-dates-prism, every code drawn by Prism)
TIME_FORMATS = {20: 3, 21: 4, 22: 2, 23: 1}  # and on one of elapsed times -> how many parts are shown
FORMATS = {1: "scientific", 2: "power", 3: "antilog"}  # 0x8025 +84
ONLY_CUSTOM = 0x02  # 0x8025 +88: the regular ticks are not drawn
TAG_TICK, TAG_TICK_LINE, TAG_CATEGORY_TICK, TAG_CATEGORY_LINE = 0x0026, 0x00A2, 0x00F1, 0x00F2
LABEL_KIND = 3  # 0x0026 +8: a text (or a zone's edge) alone
TICK_KINDS = (0, 4, 5)  # 0x0026 +8: a tick (with a line: 4, 5); others: a line or zone edge without one
UNSET_ALPHA = 16  # a line colour stored with this opacity is drawn opaque (the bundled samples)
AXIS_OBJECT = 8  # 0x8020 type
NBSP = "\xa0"


@dataclass
class Mark:
    """One custom tick of an axis."""

    value: float  # axis units (log axes: the value itself); category axes: position, the first category = 0
    tick: bool  # drawn as a tick of the axis, its text as the tick's label
    label: bool  # its text stands where a tick's number would (else at the end of its line)
    text: str | None  # None: the regular number
    text_id: int | None  # its text object
    line: tuple[float, str, tuple[int, int, int, int]] | None  # width pt, style, colour
    zone_to: int | None  # shaded up to this mark (index)
    zone_color: tuple[int, int, int, int]
    when: int | None = None  # dates and times: the place as Prism counts them, until `value` is set from it


@dataclass
class AxisFormat:
    base: int = 0  # 0: linear
    clock: bool = False  # a scale of dates or elapsed times
    clock_format: int | None = None  # which date format, or how many parts of a time
    reverse: bool = False
    notation: str | None = None  # None: plain numbers
    decimals: int = 0
    prefix: str = ""
    suffix: str = ""
    gap: float = 0.0  # points between the axis and the plot
    ticks: bool = True
    numbers: bool = True
    row_titles: bool = False  # XY: a tick shows the title of the row with its X value
    only_custom: bool = False
    marks: list[Mark] = field(default_factory=list)


def _rgb(b: bytes, i: int) -> tuple[int, int, int, int]:
    return to_srgb((b[i], b[i + 1], b[i + 2], 255))


def _affix(p: bytes, at: int, end: int) -> str:
    """The characters written before or after each number: Windows-1252 text, NUL-ended."""
    return p[at:end].split(b"\0")[0].decode("cp1252", "replace") if len(p) >= end else ""


def axis_formats(chunks, store=None, segment: int = 0) -> list[AxisFormat]:
    """Per axis (X, left Y, right Y): from its main setting (the first of its three segments), or another segment's."""
    colors = tick_colors(store)
    at = [i for i, c in enumerate(chunks) if c.tag == F.TAG_AXIS_SETTINGS]
    out = []
    for k in range(segment, len(at), 3):
        p = chunks[at[k]].payload
        end = at[k + 1] if k + 1 < len(at) else min(at[k] + 200, len(chunks))
        a = _axis_format(p, chunks[at[k] + 1:end])
        for i, m in enumerate(a.marks):
            own = colors.get((k // 3, i), {})
            m.zone_color = own.get("zone", m.zone_color)
            if m.line is not None and own.get("line", (0, 0, 0, 0))[3] > UNSET_ALPHA:
                m.line = (*m.line[:2], own["line"])
        out.append(a)
    return out


def _clock_format(scale: int, code: int) -> int | None:
    if scale == TIME:
        return TIME_FORMATS.get(code, 3)
    k = code - FIRST_DATE_FORMAT
    return k if 0 <= k < len(DATE_FORMATS) else 0


def clock_ends(mode: bytes | None) -> tuple[int, int] | None:
    """0x00A5 +48: the ends of an axis of dates or times as whole numbers (dates.Clock.from_file_time); before
    them, +32, the first and last value."""
    if not mode or len(mode) < 64:
        return None
    v = struct.unpack_from("<4q", mode, 32)
    if not (v[1] >= v[0] and v[3] > v[2] and any(v)):
        return None
    return v[2], v[3]


def _axis_format(p: bytes, inner) -> AxisFormat:
    if len(p) < 134:  # older files: a shorter record without these fields
        return AxisFormat(base=LOG_BASES.get(p[28], 0))
    a = AxisFormat(base=LOG_BASES.get(p[28], 0), clock=p[28] >= FIRST_CLOCK, clock_format=_clock_format(p[28], p[84]), reverse=p[82] == 1, notation=FORMATS.get(p[84]),
                   decimals=p[86], prefix=_affix(p, 112, 122), suffix=_affix(p, 102, 112),
                   only_custom=p[88] == ONLY_CUSTOM,
                   gap=struct.unpack_from("<H", p, 32)[0] * U, ticks=p[78] != 0, numbers=p[80] != 0, row_titles=p[27] in ROW_TITLES)
    ticks = [c.payload for c in inner if c.tag in (TAG_TICK, TAG_CATEGORY_TICK) and c.payload and len(c.payload) >= 26]
    lines = [(c.tag, c.payload) for c in inner if c.tag in (TAG_TICK_LINE, TAG_CATEGORY_LINE) and c.payload
             and len(c.payload) >= 110]
    paired = len(ticks) == len(lines)
    for i, t in enumerate(ticks):
        v, = struct.unpack_from("<d", t, 0)
        when = None
        if not abs(v) < 1e300:  # an axis of dates or times: its line's record has the place, in 100 ns
            if not (a.clock and paired and lines[i][0] == TAG_TICK_LINE):
                continue
            when, = struct.unpack_from("<q", lines[i][1], 82)
        own = lines[i] if paired else next(((g, b) for g, b in lines if b[2:10] == t[:8]), None)
        text = t[10:26].split(b"\0")[0].decode("cp1252", "replace")
        m = Mark(v, t[8] in TICK_KINDS, t[8] in TICK_KINDS or t[8] == LABEL_KIND, text or None, None, None, None, (0, 0, 0, 255), when=when)
        if own is not None:
            tag, b = own
            tid, = struct.unpack_from("<I", b, 12)
            m.text_id = tid if tid != 0xFFFFFFFF else None
            code, = struct.unpack_from("<H", b, 28)
            width, = struct.unpack_from("<f", b, 98)
            style, = struct.unpack_from("<H", b, 34)
            if code:
                m.line = (width * U if 0 < width < 200 else max(code - 7, 0.5) * 0.72, STYLES.get(style, "solid"), _rgb(b, 30))
            to, = struct.unpack_from("<i", b, 36)
            m.zone_to, m.zone_color = to if 0 <= to < len(ticks) and to != i else None, _rgb(b, 40)
            if tag == TAG_CATEGORY_LINE:
                m.value = struct.unpack_from("<d", b, 102)[0] - 1.0
                m.tick = m.label = False
        a.marks.append(m)
    return a


def tick_colors(store) -> dict[tuple[int, int], dict[str, tuple[int, int, int, int]]]:
    """(axis, custom tick) -> its line's and zone's colours with their opacity,
    from the property store (IPGAxis_Array; the main segment's ticks)."""
    from ..formats.pcff import propstore as PS

    out = {}
    axes = store.get("IPGAxis_Array") if store is not None else None
    for k, segments in enumerate(axes.items if isinstance(axes, PS.Array) else []):
        main = segments.items[0] if isinstance(segments, PS.Array) and segments.items else None
        ticks = main.get("IPGAxSeg::addticks") if isinstance(main, PS.Dict) else None
        for i, t in enumerate(ticks.items if isinstance(ticks, PS.Array) else []):
            for key, name in (("zone", "PCFF_ATick::fillcolor"), ("line", "PCFF_ATick::gridcolor")):
                v = t.get(name) if isinstance(t, PS.Dict) else None
                if isinstance(v, PS.Scalar) and len(v.raw) == 4:
                    out.setdefault((k, i), {})[key] = to_srgb(tuple(v.raw))
    return out


def grid(chunks) -> list[dict]:
    """The grid lines a graph draws: {"axis": "x" | "y", "minor", "width", "style", "color"}."""
    head = next((c.payload for c in chunks if c.tag == F.TAG_GRAPH_KIND and c.payload and len(c.payload) >= 34), None)
    if head is None or not head[30] & GRID:
        return []
    out = []
    for minor, c in enumerate([c for c in chunks if c.tag == 0x00A4 and c.payload and len(c.payload) >= 28][:2]):
        b = c.payload
        width, = struct.unpack_from("<f", b, 24)
        for axis, at in (("x", 16), ("y", 18)):
            if struct.unpack_from("<H", b, at)[0] and 0 < width < 200:
                out.append({"axis": axis, "minor": bool(minor), "width": width * U, "style": STYLES.get(b[8], "solid"),
                            "color": _rgb(b, 12)})
    return out


def crossing(axis: bytes | None) -> float | None:
    """0x0017 +32: where the other axis crosses this one."""
    if not axis or len(axis) < 40:
        return None
    v, = struct.unpack_from("<d", axis, 32)
    return v if abs(v) < 1e300 else None


def framed(chunks) -> bool:
    head = next((c.payload for c in chunks if c.tag == F.TAG_GRAPH_KIND and c.payload and len(c.payload) >= 34), None)
    return head is not None and bool(head[30] & FRAME)


def axis_pen(chunks) -> tuple[float, tuple[int, int, int, int]] | None:
    """Width (pt) and colour of the first axis line (Prism's dialog sets all the axes' together)."""
    for k, c in enumerate(chunks):
        if c.tag == 0x8020 and c.payload and struct.unpack_from("<H", c.payload, 0)[0] == AXIS_OBJECT:
            for x in chunks[k + 1:k + 8]:
                if x.tag == 0x8020:
                    break
                if x.tag == 0x0023 and x.payload and len(x.payload) >= 26:
                    width, = struct.unpack_from("<f", x.payload, 22)
                    return (width * U, _rgb(x.payload, 4)) if 0 < width < 200 else None
    return None


def zones(a: AxisFormat, axis: str) -> list[dict]:
    """Shaded zones between two marks, in the marks' order; each pair once (either end can name the other)."""
    out, seen = [], set()
    for i, m in enumerate(a.marks):
        if m.zone_to is None or frozenset((i, m.zone_to)) in seen:
            continue
        seen.add(frozenset((i, m.zone_to)))
        lo, hi = sorted((m.value, a.marks[m.zone_to].value))
        out.append({"axis": axis, "lo": lo, "hi": hi, "color": m.zone_color})
    return out
