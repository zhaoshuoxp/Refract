"""Draw a refract.render.model.Graph with QPainter; export PNG, PDF and SVG.

Drawing happens in points (1/72 inch), y downwards; a PNG at `dpi` scales by
dpi/72. Layout and style follow Prism 11's default graphs as measured on its
own PDF exports (refract.render.style; docs/format/findings.md).

Qt note: Qt cannot find plugins that carry the macOS "hidden" file flag
(QDir skips hidden files); ensure_app() then points Qt at a symlink mirror.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import math
import os
from dataclasses import dataclass, field

from ..model import dates
from . import rich
from .autoscale import DIVISIONS, auto_range, nice_ceil
from .model import Axis, Graph, Series, TextStyle
from .style import BAR_FILLS, DEFAULT, Style

_APP = None

# rotated category labels: the end of the baseline sits this far right of the
# tick and below its end (fitted on the default column and grouped graphs)
ROT_DX, ROT_DY = 2.6, 10.1
TRACK_TEXT = -0.2  # points per character: titles, axis titles, legend


def _visible_plugins() -> str | None:
    """Qt's plugin folder mirrored as symlinks in a non-hidden place: Qt skips
    files carrying the macOS "hidden" flag, which sync tools keep putting on
    a .venv under ~/Documents (verified); the symlinks themselves are not
    hidden. Returns the mirror, or None when nothing needed it."""
    import tempfile

    from PySide6.QtCore import QLibraryInfo

    src = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
    probe = os.path.join(src, "platforms")
    hidden = any(getattr(os.lstat(os.path.join(probe, f)), "st_flags", 0) & 0x8000 for f in os.listdir(probe))
    if not hidden:
        return None
    dst = os.path.join(tempfile.gettempdir(), f"refract-qt-plugins-{os.getuid()}")
    for root, _dirs, files in os.walk(src):
        rel = os.path.relpath(root, src)
        os.makedirs(os.path.join(dst, rel), exist_ok=True)
        for f in files:
            link = os.path.join(dst, rel, f)
            if not os.path.lexists(link):
                os.symlink(os.path.join(root, f), link)
    return dst


def prepare_qt() -> None:
    """Point Qt at visible plugins (see _visible_plugins); call before the
    application object is created."""
    mirror = _visible_plugins()
    if mirror:
        os.environ["QT_PLUGIN_PATH"] = mirror


def ensure_app():
    """The application object; created offscreen (unless a platform is set)
    as a QApplication, so widgets (refract.ui) can share it."""
    global _APP
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        prepare_qt()
        app = _APP = QApplication([])
    return app


# ----------------------------------------------------------------- axes
@dataclass
class Scale:
    lo: float
    hi: float
    tick: float
    p0: float  # page coordinate of lo
    p1: float  # page coordinate of hi
    log: bool = False  # log axis: lo, hi > 0; major ticks at the powers of its base
    base: int = 10
    origin: float = 0.0  # the ticks are counted from here

    def foot(self, columns: bool = False) -> float:
        """The value bars start at: 0, or the end nearest to it. On a log axis the lower end, but a column
        graph's bars start at 1 (Prism: E-log-bars), also when the axis ends below it: they hang down then."""
        if self.log and columns:
            return max(self.lo, 1.0)
        return max(self.lo, min(0.0, self.hi))

    def __call__(self, v: float) -> float:
        if self.log:
            v = max(v, self.lo * 1e-6) if v is not None else self.lo
            return self.p0 + (math.log10(v) - math.log10(self.lo)) / \
                (math.log10(self.hi) - math.log10(self.lo)) * (self.p1 - self.p0)
        return self.p0 + (v - self.lo) / (self.hi - self.lo) * (self.p1 - self.p0)

    def ticks(self, step: float | None = None) -> list[float]:
        """Multiples of `step` (default: the major tick) within lo..hi (an
        axis may start between ticks: survival X starts before 0). Log axes:
        the powers of ten, or with a step the 2..9 multiples between them."""
        if self.log and self.base != 10:
            if step is not None:
                return []
            k0, k1 = math.ceil(math.log(self.lo, self.base) - 1e-9), math.floor(math.log(self.hi, self.base) + 1e-9)
            return [float(self.base) ** k for k in range(k0, k1 + 1)]
        if self.log:
            k0, k1 = math.floor(math.log10(self.lo) + 1e-9), math.ceil(math.log10(self.hi) - 1e-9)
            vals = [10.0 ** k for k in range(k0, k1 + 1)] if step is None else \
                [m * 10.0 ** k for k in range(k0, k1 + 1) for m in range(2, 10)]
            return [v for v in vals if self.lo * (1 - 1e-9) <= v <= self.hi * (1 + 1e-9)]
        t = step or self.tick
        k0 = math.ceil((self.lo - self.origin) / t - 1e-9)
        k1 = math.floor((self.hi - self.origin) / t + 1e-9)
        near = 1e-6 * abs(self.hi - self.lo)  # an interval far longer than the axis (Prism's 1e12: no ticks) has none on it
        return [v for v in (self.origin + k * t for k in range(k0, k1 + 1)) if self.lo - near <= v <= self.hi + near]

    def tick_of(self, v: float) -> float:
        """The major tick that formats the label at v (a broken axis: its segment's)."""
        return self.tick


PRISM_CAP = 1.8  # pt: half an end bar of a line drawn in Prism (its 1/2 pt line in its PDFs)
AXIS_BREAK_GAP = 9.2  # points between the segments of a broken axis (Prism's export of the asterisks sample)


class SegmentedScale(Scale):
    """A broken axis: segments (lo, hi, tick, length in points) from the
    bottom up, each a scale of its own, AXIS_BREAK_GAP apart (drawn length
    units scaled to p0..p1). A value in a gap lands on the lower segment's
    end."""

    def __init__(self, segments: list[tuple[float, float, float, float]], p0: float, p1: float):
        total = sum(s[3] for s in segments) + AXIS_BREAK_GAP * (len(segments) - 1)
        k = (p1 - p0) / total if total else 0.0
        self.parts: list[Scale] = []
        at = p0
        for lo, hi, tick, length in segments:
            self.parts.append(Scale(lo, hi, tick, at, at + length * k))
            at += (length + AXIS_BREAK_GAP) * k
        super().__init__(segments[0][0], segments[-1][1], segments[-1][2], p0, p1)

    def __call__(self, v: float) -> float:
        if v is None:
            return self.parts[0].p0
        for i, sc in enumerate(self.parts):
            nxt = self.parts[i + 1] if i + 1 < len(self.parts) else None
            if v <= sc.hi or nxt is None:
                return sc(max(v, sc.lo) if i else v)
            if v < nxt.lo:
                return sc(sc.hi)
        return self.parts[-1](v)

    def ticks(self, step: float | None = None) -> list[float]:
        out: list[float] = []
        for sc in self.parts:
            out += sc.ticks(None if step is None else step * sc.tick / self.tick)
        return sorted(set(out))

    def tick_of(self, v: float) -> float:
        for sc in self.parts:
            near = 1e-9 * min(abs(sc.tick), abs(sc.hi - sc.lo))
            if sc.lo - near <= v <= sc.hi + near:
                return sc.tick
        return self.tick


PROBABILITIES = (0.01, 0.1, 1.0, 10.0, 30.0, 50.0, 70.0, 90.0, 99.0, 99.9, 99.99)  # a probability axis's ticks, percent


class ProbabilityScale(Scale):
    """A probability axis: percentages (whole 100) or fractions (whole 1) placed at their normal quantiles.
    0 and the whole are on none: their places lie past its ends."""

    def __init__(self, lo: float, hi: float, tick: float, p0: float, p1: float, whole: float = 100.0):
        super().__init__(lo, hi, tick, p0, p1)
        self.whole = whole

        self.ends = self._z(lo), self._z(hi)

    def _z(self, v: float) -> float:
        from statistics import NormalDist

        return NormalDist().inv_cdf(min(max(v / self.whole, 1e-12), 1 - 1e-12))

    def __call__(self, v: float) -> float:
        a, b = self.ends
        return self.p0 + (self._z(v if v is not None else self.lo) - a) / (b - a) * (self.p1 - self.p0)

    def foot(self, columns: bool = False) -> float:
        """The axis's low end; Prism's column graphs start their bars at 50 %, the middle of the normal curve."""
        return max(self.lo, min(self.whole / 2 if columns else 0.0, self.hi))

    def ticks(self, step: float | None = None) -> list[float]:
        if step is not None:
            return []
        at = [v if self.whole == 100 else round(v / 100, 6) for v in PROBABILITIES]
        return [v for v in at if self.lo * (1 - 1e-6) <= v <= self.hi * (1 + 1e-6)]


def probability_range(ax: Axis, data: tuple[float, float] | None = None) -> tuple[float, float, float]:
    """A probability axis's range and smallest tick. Prism's own: 1 to 99 %, 0.1 to 99.9 % or 0.01 to 99.99 %, the
    narrowest with the data in it (E-probability-prism)."""
    whole = ax.probability
    at = PROBABILITIES[0]
    if data is not None:
        room = min(data[0], whole - data[1]) * 100 / whole
        at = next((k for k in (1.0, 0.1) if room >= k * (1 - 1e-9)), at)
    first, last = at * whole / 100, (100 - at) * whole / 100
    lo = first if ax.min is None or not 0 < ax.min < whole else ax.min
    hi = last if ax.max is None or not 0 < ax.max < whole else ax.max
    end = PROBABILITIES[0] * whole / 100
    if not hi > lo and lo != first and hi == last:  # one end typed past the other's automatic place
        hi = whole - end
    elif not hi > lo and hi != last and lo == first:
        lo = end
    return (lo, hi, first) if hi > lo else (first, last, first)


def y_scale(g, lo: float, hi: float, tick: float, p0: float, p1: float) -> Scale:
    """The Y axis's scale: segmented when the axis is broken (refract.render.
    from_prism reads the segments), else one linear or log scale."""
    return _y_scale(g.y_axis, lo, hi, tick, p0, p1)


def _y_scale(ax: Axis, lo: float, hi: float, tick: float, p0: float, p1: float) -> Scale:
    if ax.reverse:
        p0, p1 = p1, p0
    if ax.probability:
        return ProbabilityScale(lo, hi, tick, p0, p1, ax.probability)
    if ax.segments and len(ax.segments) > 1 and not ax.log:
        return SegmentedScale(ax.segments, p0, p1)
    return Scale(lo, hi, tick, p0, p1, ax.log, ax.base)


def right_scale(g: Graph, p0: float, p1: float) -> Scale:
    """The right Y axis's scale: its own range where it has one, else Prism's automatic one for its data sets."""
    ax = g.right_axis
    if ax.probability:
        ext = g.extent(right=True)
        return _y_scale(ax, *probability_range(ax, ext and ext[2:]), p0, p1)
    if ax.log:
        lo, hi, _ = log_range(g, True, right=True)
        lo = ax.min if ax.min is not None and ax.min > 0 else lo
        return _y_scale(ax, lo, ax.max if ax.max is not None and ax.max > lo else max(hi, lo * 10), 10.0, p0, p1)
    ext = g.extent(right=True) or (0.0, 1.0, 0.0, 1.0)
    return _y_scale(ax, *_sane_range(ax, *auto_range(ext[2], ext[3], style=_y_style(g))), p0, p1)


Range = tuple[float, float, float]  # start, end and tick of an axis


def _ranges(g: Graph) -> list[Range | None]:
    right = right_scale(g, 0.0, 1.0) if g.right_axis is not None else None
    return [*resolve_axes(g), (right.lo, right.hi, right.tick) if right is not None else None]


def cached_ranges(g: Graph) -> list[tuple[Range, Range] | None]:
    """X, Y and right axis of a graph as Prism last drew it: the automatic range kept in its file, and the one
    Refract works out for the same data. None: an axis with a range that was set, or one that is not kept."""
    axes = (g.x_axis, g.y_axis, g.right_axis)
    if not any(ax is not None and ax.cached for ax in axes):
        return [None, None, None]
    free = [dataclasses.replace(ax, min=None, max=None, tick=None) if ax is not None and ax.cached else ax for ax in axes]
    own = _ranges(dataclasses.replace(g, x_axis=free[0], y_axis=free[1], right_axis=free[2]))
    return [(a, b) if ax is not None and ax.cached and a is not None and b is not None else None
            for ax, a, b in zip(axes, _ranges(g), own, strict=True)]


def keep_ranges(g: Graph, then: list[tuple[Range, Range] | None]) -> None:
    """The graph after an edit keeps the axes Prism drew where the automatic choice comes out as before
    (`then`: cached_ranges of the graph before) and the data still fit: a small change moves no axis."""
    if not any(then):
        return
    now, ext, right = _ranges(g), g.extent(), g.extent(right=True) if g.right_axis is not None else None
    spans = [ext and ext[:2], ext and ext[2:], right and right[2:]]
    for ax, was, new, span in zip((g.x_axis, g.y_axis, g.right_axis), then, now, spans, strict=True):
        if ax is None or was is None or new is None or ax.min is not None or ax.max is not None or ax.probability:
            continue
        (lo, hi, tick), own = was
        slack = 1e-9 * (hi - lo)
        if all(math.isclose(a, b, rel_tol=1e-9, abs_tol=slack) for a, b in zip(own, new, strict=True)) and \
                (span is None or lo - slack <= span[0] and span[1] <= hi + slack):
            ax.min, ax.max = lo, hi
            if not ax.log and ax.tick is None:
                ax.tick = tick


def lay_of(lay: Layout, s: Series) -> Layout:
    """The layout a data set is drawn on: with the right Y axis's scale when it is plotted there."""
    return dataclasses.replace(lay, y=lay.right_y) if s.right and lay.right_y is not None else lay


def x_scale(ax: Axis, lo: float, hi: float, tick: float, p0: float, p1: float) -> Scale:
    """A value axis along the bottom (broken: refract.render.from_prism reads the segments)."""
    if ax.probability:
        return ProbabilityScale(lo, hi, tick, *((p1, p0) if ax.reverse else (p0, p1)), ax.probability)
    if ax.segments and len(ax.segments) > 1 and not ax.log:
        return SegmentedScale(ax.segments, *((p1, p0) if ax.reverse else (p0, p1)))
    return Scale(lo, hi, tick, *((p1, p0) if ax.reverse else (p0, p1)), ax.log, ax.base, ax.origin)


SUPERSCRIPT = str.maketrans("0123456789-.", "\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079\u207b\u02d9")


def tick_label(ax: Axis, v: float, tick: float) -> str:
    return _tick_text(ax, v, tick) if ax.numbers else ""


def _tick_text(ax: Axis, v: float, tick: float) -> str:
    """The number at a tick as the axis writes it: its own text there, or the
    value in the axis's format."""
    near = abs(v) * 1e-6 if ax.log else abs(tick) * 1e-4
    for at, text in ax.labels:
        if abs(at - v) <= near:
            return text
    if ax.probability:
        text = f"{v:g}" if ax.probability != 100 else f"{v:.{2 if v in (0.01, 99.99) else 1}f}"
        return f"{ax.prefix}{text}{ax.suffix}"
    if ax.bare_zero and abs(v) <= near and not ax.log:
        return f"{ax.prefix}0{ax.suffix}"
    if ax.notation == "power":
        return f"10{fmt_tick(v, tick).translate(SUPERSCRIPT)}"
    if ax.notation == "antilog" and abs(v) < 15:
        s = f"{10.0 ** v:.{max(0, math.ceil(-v - 1e-9), ax.decimals or 0)}f}"
    elif ax.notation == "scientific" and v:
        m, e = f"{v:.{ax.decimals or 0}e}".split("e")
        s = f"{m}\u00d710{str(int(e)).translate(SUPERSCRIPT)}"
    elif ax.notation == "time":
        s = dates.elapsed_text(v * (ax.clock.seconds if ax.clock is not None else 3600.0), ax.clock_format or 3)
    elif ax.notation == "date" and ax.clock is not None:
        d = ax.clock.date(v)
        s = "" if d is None else dates.DATE_FORMATS[ax.clock_format or 0](d)
    elif ax.log and ax.base != 10:
        s = f"{v:.10f}".rstrip("0").rstrip(".")
    else:
        s = fmt_tick(v, tick, ax.log)
        if ax.decimals and not ax.log:
            s = f"{v:.{max(ax.decimals, len(s.partition('.')[2]))}f}"
            s = s.lstrip("-") if s.strip("-0.") == "" else s
    return f"{ax.prefix}{s}{ax.suffix}"


def axis_ticks(ax: Axis, sc: Scale) -> list[float]:
    """Where an axis has a major tick: at its regular ones and its own texts'."""
    regular = [] if ax.only_labels else sc.ticks()
    lo, hi = sorted((sc.lo, sc.hi))
    near = 1e-4 * abs(sc.tick or 1.0)
    return regular + [v for v, _ in ax.labels if lo - near <= v <= hi + near and
                      not any(abs(v - r) <= (abs(v) * 1e-6 if ax.log else near) for r in regular)]


def _unlabelled(ax: Axis, sc: Scale, m, space: float) -> set[float]:
    """Ticks of an axis along the bottom left without their number, where it would run into another's: on a probability
    axis the ones around the middle and its ends come first (Refract's choice: no Prism graph with one is at hand);
    elsewhere every second, third, ... tick from zero (or the first) keeps its number."""
    if not ax.probability:
        ticks = sorted(axis_ticks(ax, sc))
        ends = [(sc(v), text_width(m, tick_label(ax, v, sc.tick)) / 2) for v in ticks]

        def apart(kept, room):
            return all(abs(b - a) >= x + y + room for (a, x), (b, y) in itertools.pairwise(kept))

        zero = next((i for i, v in enumerate(ticks) if v == 0), 0)
        if apart(ends, 0.0):
            return set()
        k = next(k for k in range(2, len(ticks) + 2) if apart([e for i, e in enumerate(ends) if (i - zero) % k == 0], space))
        return {v for i, v in enumerate(ticks) if (i - zero) % k}
    kept: list[tuple[float, float]] = []
    out = set()
    order = (50, 0.01, 99.99, 10, 90, 1, 99, 0.1, 99.9, 30, 70)
    rank = {round(k * ax.probability / 100, 6): i for i, k in enumerate(order)}
    for v in sorted(axis_ticks(ax, sc), key=lambda v: rank.get(round(v, 6), len(rank))):
        half = (text_width(m, tick_label(ax, v, sc.tick)) + space) / 2
        if any(abs(sc(v) - at) < half + other for at, other in kept):
            out.add(v)
        else:
            kept.append((sc(v), half))
    return out


def fmt_tick(v: float, tick: float, log: bool = False) -> str:
    """Tick label: as many decimals as the tick needs, the same on every
    label, zero included ("0.00": 139 of 169 zero labels in the corpus PDFs
    with decimal ticks), no exponent. Log axes: each power of ten as a plain
    number (0.01, 1, 100)."""
    if log:
        k = round(math.log10(v))
        return f"{10.0 ** k:.{max(0, -k)}f}" if k < 7 else f"1e{k}"
    d = max(0, -math.floor(math.log10(tick) + 1e-9)) if 0 < tick < 1 else 0
    for _ in range(3):  # a tick other than 1, 2 or 5 x 10^k (0.25, 2.5): the decimals that show it exactly
        if not tick > 0 or abs(round(tick, d) - tick) <= 1e-9 * tick:
            break
        d += 1
    s = f"{v:.{d}f}"
    return s.lstrip("-") if s.strip("-0.") == "" else s


# survival graphs in percent: Y 0..110, labelled every 50, minor ticks every
# 10 (verified on Prism's default survival graph)
SURVIVAL_Y_PERCENT = (0.0, 110.0, 50.0)
SURVIVAL_Y_MINOR = 5


def survival_x_range(tmax: float) -> tuple[float, float, float]:
    """Survival X axis: the bar rule from 0 to the last time, then both ends
    widened by 0.475 of the major tick (verified: 30 of 30 Prism variants,
    times 0.04-930000; e.g. 0..150 -> -23.75..223.75 / 50)."""
    lo, hi, t = auto_range(0.0, tmax, style="bar")
    return lo - SURVIVAL_X_PAD * t, hi + SURVIVAL_X_PAD * t, t


SURVIVAL_X_PAD = 0.475  # of the major tick


def log_range(g: Graph, y: bool, right: bool = False) -> tuple[float, float, float]:
    """Decades spanning the positive values plotted on an axis (right: of the right Y axis's data sets)."""
    vals = []
    for s in g.series:
        if y:
            if s.right != right:
                continue
            vals += [v for v in s.ys if v is not None]
            vals += [v for e in (s.err_lo, s.err_hi) for v in e if v is not None]
            vals += [v for pts in s.points for v in pts]
        else:
            vals += list(s.xs)
    if y and not right:
        vals += [b["top"] for b in g.significance]
    pos = [v for v in vals if v is not None and v > 0]
    if not pos:
        return 1.0, 10.0, 10.0
    lo = 10.0 ** math.floor(math.log10(min(pos)) + 1e-9)
    hi = 10.0 ** math.ceil(math.log10(max(pos)) - 1e-9)
    return lo, (hi if hi > lo else lo * 10), 10.0


def _y_style(g: Graph) -> str:
    """Bar graphs autoscale like bars, XY like points, column scatter by its
    own margins (refract.render.autoscale)."""
    if g.y_autoscale:
        return g.y_autoscale
    if g.family == "xy":
        return "xy"
    if g.family == "column" and g.series and all(s.kind in ("scatter", "points", "line") + BOX_KINDS
                                                  for s in g.series):
        return "column"  # scatter, symbols, boxes, before-after: the column margins (E-compare)
    if g.family == "column" and g.series and all(s.kind in ("bar", "scatter") for s in g.series):
        return "colbar"  # column bars: the column margins, the bottom one also below 0 (E-pairs)
    return "bar"


MAX_TICK_INTERVALS = 500  # more major ticks than this are never asked for on purpose


def _sane_range(ax: Axis, lo: float, hi: float, t: float) -> tuple[float, float, float]:
    """A linear axis's (lo, hi, tick) from its manual values over the
    automatic ones, kept drawable whatever was typed: a manual end on the
    wrong side of the automatic other end moves that end along (the automatic
    span kept), two manual ends in the wrong order give way to the automatic
    range, and a tick that is not positive or would make more than
    MAX_TICK_INTERVALS intervals gives way to the automatic one."""
    span = hi - lo if hi > lo else 1.0
    mn, mx = ax.min, ax.max
    if mn is not None and mx is not None and not mx > mn:
        mn = mx = None
    if mn is not None and mx is None and not hi > mn:
        hi = mn + span
    if mx is not None and mn is None and not mx > lo:
        lo = mx - span
    lo, hi = (mn if mn is not None else lo), (mx if mx is not None else hi)
    if not hi > lo:
        hi = lo + span
    if (mn is not None or mx is not None) and ax.clock is None:
        t = nice_ceil((hi - lo) / DIVISIONS)  # Prism's own tick for a range that was set (39 of 50 in the corpus)
    tick = ax.tick if ax.tick is not None and ax.tick > 0 else t
    if not tick > 0 or (hi - lo) / tick > MAX_TICK_INTERVALS:
        tick = t if t > 0 and (hi - lo) / t <= MAX_TICK_INTERVALS else (hi - lo) / 10
    return lo, hi, tick


def clock_range(first: float, last: float, clock) -> tuple[float, float, float]:
    """An automatic axis of dates or elapsed times: round numbers of milliseconds, whatever the X values' unit
    (E-dates-prism: 0:00:00, 5:33:20, 11:06:40); dates from the first one, wherever they count from."""
    ms, at = clock.seconds * 1000, first if clock.dates else 0.0
    lo, hi, tick = auto_range((first - at) * ms, (last - at) * ms, style="xy", axis="x")
    return at + lo / ms, at + hi / ms, tick / ms


def resolve_axes(g: Graph) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """((xlo, xhi, xtick), (ylo, yhi, ytick)): manual values where set,
    Prism's automatic range otherwise. Category axes: slots at 0..n-1."""
    known = g.extent()
    ext = known or (0.0, 1.0, 0.0, 1.0)

    def pick(ax: Axis, auto):
        lo, hi, t = auto
        if ax.probability:
            return probability_range(ax, known and (known[:2] if ax is g.x_axis else known[2:]))
        if ax.log:  # whole decades around the positive values; the tick is the decade
            lo, hi, t = log_range(g, ax is g.y_axis)
            mn = ax.min if ax.min is not None and ax.min > 0 else None
            mx = ax.max if ax.max is not None and ax.max > 0 else None
            if mn is not None and mx is not None and not mx > mn:
                mn = mx = None
            if mn is not None and mx is None and not hi > mn:  # as _sane_range: the other end moves along
                hi = mn * (hi / lo)
            if mx is not None and mn is None and not mx > lo:
                lo = mx / (hi / lo)
            return (mn if mn is not None else lo), (mx if mx is not None else hi), 10.0
        return _sane_range(ax, lo, hi, t)

    if g.family == "survival":
        return pick(g.x_axis, survival_x_range(ext[1])), pick(g.y_axis, SURVIVAL_Y_PERCENT)
    y = pick(g.y_axis, auto_range(ext[2], ext[3], style=_y_style(g)))
    if g.family in ("column", "grouped"):
        x = (0.0, max(g.places[-1] if g.places else len(g.categories) - 1.0, 1.0), 1.0)
    else:
        auto = auto_range(ext[0], ext[1], style="xy", axis="x")
        if g.x_axis.notation in ("date", "time") and g.x_axis.clock is not None:
            auto = clock_range(ext[0], ext[1], g.x_axis.clock)
            g.x_axis.origin = ext[0] if g.x_axis.notation == "date" else 0.0
        x = pick(g.x_axis, auto)
    return x, y


# --------------------------------------------------------------- layout
def _font(family: str, size: float, bold: bool = False, italic: bool = False, underline: bool = False):
    from PySide6.QtGui import QFont

    f = QFont(family)
    f.setPointSizeF(size)
    f.setBold(bold)
    f.setItalic(italic)
    f.setUnderline(underline)
    f.setKerning(True)
    # outline (design) metrics on every system: Windows hints glyphs to whole
    # pixels by default, which changes text widths and so the layout (macOS
    # never hints, and Prism lays graphs out in fractional points)
    f.setHintingPreference(QFont.PreferNoHinting)
    return f


def _sfont(g: Graph, ts, size: float, bold: bool):
    """Font for a text role: the graph's TextStyle over Prism's default."""
    f = _font(getattr(ts, "family", None) or g.font, ts.size or size, bold if ts.bold is None else ts.bold,
              ts.italic, getattr(ts, "underline", False))
    f.line_spacing = getattr(ts, "spacing", 1.0)  # _text_lines and _pitch read it
    return f


def _spacing(m) -> float:
    return getattr(getattr(m, "of_font", None), "line_spacing", 1.0)


def _pitch(m) -> float:
    """One line of a text to the next."""
    return m.lineSpacing() * _spacing(m)


def _aligned(ts, start: float, end: float, width: float, centre: float) -> float:
    """The middle of a title `width` wide, set at one end of its axis when it is aligned so."""
    how = getattr(ts, "align", None)
    return start + width / 2 if how == "left" else end - width / 2 if how == "right" else \
        (start + end) / 2 if how == "center" else centre


def _off(g: Graph, key: str) -> tuple[float, float]:
    return g.offsets.get(key, (0.0, 0.0))


def _set_angle(ax: Axis) -> float | None:
    """The angle of an axis's labels as set, or as Prism chose it; None: to be chosen."""
    return ax.label_angle if ax.label_angle is not None else ax.auto_angle


def _angle(g: Graph, m, pitch: float, st: Style) -> float:
    """Category label angle: as stored, else Prism's automatic choice: 45 deg
    when the widest label exceeds AUTO_ROTATE of the category pitch,
    horizontal otherwise (findings.md, E-compare)."""
    if (angle := _set_angle(g.x_axis)) is not None:
        return angle
    w = max((text_width(m, x) for c in g.categories for x in _lines(c)), default=0.0)
    return st.label_angle if w > AUTO_ROTATE * pitch else 0.0


def _lines(text: str) -> list[str]:
    """A label's lines (Prism stores a line break as CR)."""
    return rich.lines(text)


AUTO_ROTATE = 0.9  # Prism's new graphs: 0.86 stays horizontal, 0.97 turns (E-compare); 128 corpus PDFs agree best at 0.9-1.2
LEGEND_BOX_DX, LEGEND_BOX_PAD = 17.66, 7.5  # legend entry box -> symbol centre / text line box


_METRIC_DEVICE = None


def set_font(p, font) -> None:
    """The painter's font. Everything is drawn in points, on a painter scaled to the device; a printer (1200 dots an
    inch, not 72) would scale a font's size a second time."""
    dpi = p.device().logicalDpiY() if p.device() is not None else 72
    if abs(dpi - 72) > 1 and font.pointSizeF() > 0:
        from PySide6.QtGui import QFont

        font = QFont(font)
        font.setPointSizeF(font.pointSizeF() * 72 / dpi)
    p.setFont(font)


def font_of(p):
    """The painter's font in points, whatever the device (see set_font)."""
    font, dpi = p.font(), p.device().logicalDpiY() if p.device() is not None else 72
    if abs(dpi - 72) > 1 and font.pointSizeF() > 0:
        font.setPointSizeF(font.pointSizeF() * dpi / 72)
    return font


def _metrics(font):
    """Font metrics in points: measured against a 72 dpi device (the offscreen
    screen is 96 dpi, which would scale every text width by 4/3)."""
    global _METRIC_DEVICE
    from PySide6.QtGui import QFontMetricsF, QImage

    if _METRIC_DEVICE is None:
        _METRIC_DEVICE = QImage(4, 4, QImage.Format_ARGB32)
        _METRIC_DEVICE.setDotsPerMeterX(round(72 / 0.0254))
        _METRIC_DEVICE.setDotsPerMeterY(round(72 / 0.0254))
    m = QFontMetricsF(font, _METRIC_DEVICE)
    m.of_font = font  # for texts with more than one look
    return m


def _look_font(font, look: rich.Look):
    """The font of a part of a text with its own look, and how far below the text's baseline it stands."""
    f = type(font)(font)
    size = font.pointSizeF() * look.scale
    f.setPointSizeF(size * (rich.SCRIPT if look.script else 1.0))
    if look.bold is not None:
        f.setBold(look.bold)
    if look.italic is not None:
        f.setItalic(look.italic)
    return f, rich.script_shift(look.script, size)


def _advances(m, txt: str, track: float) -> list[float]:
    """Pen advance after each character: Qt's advance with pair kerning, plus
    `track`. Prism sets titles, axis titles and legend text 0.2 pt tighter per
    character at any size (TRACK_TEXT; verified on 4 strings, 11-14 pt,
    regular and bold) and tick and category labels without tracking
    (verified: 6.114 pt per 11 pt digit). Qt's own letter spacing is ignored by
    its PDF and raster engines here, so text is set character by character."""
    out = []
    if isinstance(txt, rich.Rich):
        for part, look in txt.segments():
            out += _advances(m if look == rich.PLAIN else _metrics(_look_font(m.of_font, look)[0]), part, track)
        return out
    for i, ch in enumerate(txt):
        a = m.horizontalAdvance(ch)
        if i + 1 < len(txt):
            a = m.horizontalAdvance(txt[i:i + 2]) - m.horizontalAdvance(txt[i + 1])
        out.append(a + track)
    return out


def text_width(m, txt: str, track: float = 0.0) -> float:
    return sum(_advances(m, txt, track)) - (track if txt else 0.0)


STAR = "\u2731"  # the star Prism draws for a comparison
STAR_GAP = 6.2  # pt from a bracket up to the stars' baseline (8 brackets in Prism's PDFs), on Refract's own brackets


@functools.cache
def _star_family() -> str | None:
    """A font here with Prism's star: the one Prism uses on a Mac, or what Windows and Linux have."""
    from PySide6.QtGui import QFontDatabase, QRawFont

    here = set(QFontDatabase.families())
    for name in ("Zapf Dingbats", "Segoe UI Symbol", "DejaVu Sans", "Noto Sans Symbols2", "Noto Sans Symbols"):
        if name in here and QRawFont.fromFont(_font(name, 12)).supportsCharacter(ord(STAR)):
            return name
    return None


def label_text(text: str) -> str:
    """A comparison's label as drawn: its stars are Prism's own, not asterisks."""
    if not text or text.strip("*" + STAR):
        return text
    return (STAR if _star_family() else "*") * len(text)


def _is_stars(text: str) -> bool:
    return bool(text) and not text.strip(STAR)


def label_font(f, text: str):
    """The font a label is drawn in: `f`, or for Prism's stars the one that has them."""
    if _is_stars(text) and _star_family():
        f = type(f)(f)
        f.setFamily(_star_family())
    return f


def draw_text(p, x: float, y: float, txt: str, track: float = 0.0) -> None:
    """Draw txt with its baseline starting at (x, y), Prism's spacing."""
    from PySide6.QtCore import QPointF

    if isinstance(txt, rich.Rich):
        font, pen = font_of(p), p.pen()
        for part, look in txt.segments():
            f, down = _look_font(font, look)
            set_font(p, f)
            p.setPen(_qcolor(look.color) if look.color else pen)
            draw_text(p, x, y + down, part, track)
            x += sum(_advances(_metrics(f), part, track))
        set_font(p, font)
        p.setPen(pen)
        return
    if track == 0:  # Qt's own spacing; one text run (whole words in SVG / PDF)
        p.drawText(QPointF(x, y), txt)
        return
    m = _metrics(font_of(p))
    for ch, a in zip(txt, _advances(m, txt, track), strict=True):
        p.drawText(QPointF(x, y), ch)
        x += a


@dataclass
class Layout:
    width: float
    height: float
    plot: tuple[float, float, float, float]  # left, top, right, bottom of the axes (page points)
    x: Scale
    y: Scale
    title_baseline: float = 0.0
    y_title_baseline_x: float = 0.0
    x_label_baseline: float = 0.0
    x_title_baseline: float = 0.0
    legend: list[tuple[float, float, float]] = field(default_factory=list)  # (symbol cx, cy, text x)
    label_angle: float = 0.0  # category labels
    title_cx: float = 0.0
    x_title_cx: float = 0.0
    y_title_cy: float = 0.0
    horizontal: bool = False
    right_ticks: list[tuple[float, str]] = field(default_factory=list)  # estimation: (page y, label)
    right_title_left: float = 0.0
    right_y: Scale | None = None  # the right Y axis's scale
    axis_x: float | None = None  # page x of the Y axis when it is not at the plot's left end (inside, or apart)
    axis_y: float | None = None  # page y of the X axis when it is not along the plot's bottom
    risk: dict | None = None  # the "Number at risk" table's texts and rules, from the plot's top left


def crossings(g: Graph, xs: Scale, ys: Scale) -> tuple[float | None, float | None]:
    """(position of the Y axis on the X scale, of the X axis on the Y scale)
    when they cross inside the plot, None at an end (XY graphs only: all the
    377 XY graphs with a Prism export; column and grouped graphs never do)."""
    if g.family != "xy" or g.estimation is not None or g.right_axis is not None or g.dividers:
        return None, None
    linear = not (xs.log or ys.log)
    out = []
    for ax, sc in ((g.x_axis, xs), (g.y_axis, ys)):
        v = ax.cross if ax.cross is not None else 0.0 if linear else None
        if ax.notation == "date" and v is not None:  # at the first date (E-dates-prism)
            v = None if v else ax.origin
        inside = v is not None and sc.lo < v < sc.hi and not isinstance(sc, SegmentedScale)
        out.append(sc(v) if inside else None)
    return out[0], out[1]


def category_at(g: Graph, i: int) -> float:
    """Where a category is on the X axis, in slots."""
    return g.places[i] if i < len(g.places) else float(i)


def _x_geometry(g: Graph, st: Style) -> tuple[float, float, float]:
    """(X axis length, offset of the first category from the axis start,
    category pitch); (length, 0, 0) for XY."""
    n = g.places[-1] + 1 if g.places else max(len(g.categories), 1)
    if g.x_slots is not None and g.x_length:
        length = g.x_length * DRAWN
        slot = length / g.x_slots[0]
        return length, g.x_slots[1] * slot, slot
    if g.family == "column" or g.x_as_columns:
        # columns 2/3 slot in from both ends (verified, 3 columns); stacked and separated graphs have a
        # length of their own (E-types: 95.76 and 143.89 pt whatever the number of slots)
        length = g.x_length * DRAWN if g.x_length else g.x_columns_length or st.column_slot * (n + 1 / 3)
        gap = 0.5 if g.bar_gap is None else g.bar_gap
        slot = length * (1 + gap) / (n * (1 + gap) + gap)
        return length, slot * (gap + 0.5) / (1 + gap), slot
    if g.family == "grouped":
        length = g.x_length * DRAWN if g.x_length else st.grouped_x_length
        k = max(len(g.series), 1)
        units = n * k + (n - 1) * st.grouped_gap + 2 * st.grouped_end
        pitch = length / units  # bar pitch
        return length, st.grouped_end * pitch + k * pitch / 2, k * pitch + st.grouped_gap * pitch
    return (g.x_length * DRAWN if g.x_length else st.xy_x_length), 0.0, 0.0


DRAWN = 215.87 / 216  # Prism draws axes ~0.06 % short of their stored length (measured)


def bar_pitch(g: Graph, st: Style = DEFAULT) -> float:
    """Grouped graphs: distance between neighbouring bars of a group, in X
    data units (category pitch = 1)."""
    k = max(len(g.series), 1)
    return 1 / (k + st.grouped_gap)


def _comparisons_top(g: Graph) -> float:
    """The top of the highest pairwise comparison bracket from Prism and its
    label (inf: none). Prism's title makes room for these, not for brackets
    drawn by hand."""
    tops = []
    for k, a in enumerate(g.annotations):
        if a["kind"] == "bracket" and a.get("comparison"):
            tops += [y for _, y in a["points"]]
            tops += [b["top"] for b in g.annotations[k + 1:k + 2] if b["kind"] == "text"]  # its label
    return min(tops, default=math.inf)


def _covered(g: Graph, cx: float, width: float, top: float, high: float) -> bool:
    """A free text lies where the title would be by default: the title was moved above it."""
    for a in g.annotations:
        if a["kind"] == "text" and "\n" in a["text"] and a["top"] < top + high:
            x0, y0, x1, y1 = _note_box(_metrics(_sfont(g, a["style"], DEFAULT.legend_size, False)), a)
            if x0 < cx + width / 2 and x1 > cx - width / 2 and y0 < top + high and y1 > top:
                return True
    return False


def layout(g: Graph, st: Style = DEFAULT) -> Layout:
    """Everything is placed relative to the plot rectangle (titles, legend and
    annotations from Prism's stored positions when present, else Prism's
    default rules); the page is then the bounding box plus the margin (Prism
    takes the margin from the leftmost / topmost element: verified on the
    default graphs, including a title wider than the plot)."""
    if g.family == "pie":
        return _layout_pie(g, st)
    if g.heatmap is not None:
        return _layout_heat(g, st)
    if g.cluster is not None:
        from . import cluster_graphs

        return cluster_graphs.layout(g, st)
    if g.waffle is not None:
        return _layout_waffle(g, st)
    if g.horizontal and g.family in ("column", "grouped"):
        return _layout_h(g, st)
    ensure_app()
    (xlo, xhi, xt), (ylo, yhi, yt) = resolve_axes(g)
    lab = _metrics(_sfont(g, g.y_axis.label_style, st.tick_label_size, True))  # Y tick labels
    xlab = _metrics(_sfont(g, g.x_axis.label_style, st.tick_label_size, True))
    ttl = _metrics(_sfont(g, g.y_axis.title_style, st.axis_title_size, True))
    xttl = _metrics(_sfont(g, g.x_axis.title_style, st.axis_title_size, True))
    big = _metrics(_sfont(g, g.title_style, st.title_size, True))
    m = st.margin
    ylen = g.y_length * DRAWN if g.y_length else st.y_length
    xlen, first, pitch = _x_geometry(g, st)
    boxes: list[tuple[float, float, float, float]] = [(0.0, 0.0, xlen, ylen)]
    ax_x, ax_y = crossings(g, x_scale(g.x_axis, xlo, xhi, xt, 0.0, xlen), y_scale(g, ylo, yhi, yt, ylen, 0.0))
    if ax_x is None and g.y_axis.gap:  # axes set apart from the plot
        ax_x = -g.y_axis.gap
    if ax_y is None and g.x_axis.gap:
        ax_y = ylen + g.x_axis.gap
    foot = ylen if ax_y is None else ax_y  # the X axis
    # Y tick labels, and how far the top label's line box rises above the axis end
    ysc = y_scale(g, ylo, yhi, yt, 0, 1)
    yticks = axis_ticks(g.y_axis, ysc)
    ylab_w = max((text_width(lab, tick_label(g.y_axis, v, ysc.tick_of(v))) for v in yticks), default=0.0)
    lab_left = -(st.tick_length + st.y_label_gap + ylab_w)
    above = 0.0
    if yticks:
        sy = y_scale(g, ylo, yhi, yt, 0, 1)
        dist = (1 - max(sy(v) for v in yticks)) * (g.y_length or st.y_length)
        above = max(0.0, lab.ascent() - lab.capHeight() / 2 - dist)
    boxes.append((lab_left + (ax_x or 0.0), -above, 0.0, ylen))
    # Y title (line box rotated; its space is kept when the title is empty;
    # from_prism leaves hidden titles out of title_pos)
    yh = _text_lines(ttl, g.y_axis.title)[2]
    if g.y_axis.title_pos is not None:
        yt_left, yt_cy = g.y_axis.title_pos[0] - g.y_axis.gap, g.y_axis.title_pos[1]
    else:
        yt_left, yt_cy = lab_left + min(ax_x or 0.0, 0.0) - st.y_title_gap - yh, ylen / 2
    if g.y_axis.title and g.y_axis.title_angle != 0:  # read bottom up: its left is the axis's foot
        yt_cy = _aligned(g.y_axis.title_style, ylen, 0.0, -_text_lines(ttl, g.y_axis.title)[1], yt_cy)
    yt_left, yt_cy = yt_left + _off(g, "y.title")[0], yt_cy + _off(g, "y.title")[1]
    if g.y_axis.title or g.y_axis.title_space:
        half = _text_lines(ttl, g.y_axis.title)[1] / 2 if g.y_axis.title else 0.0
        if g.y_axis.title_angle == 0:  # reads left to right, from its line box's left end
            boxes.append((yt_left, yt_cy - yh / 2, yt_left + 2 * half, yt_cy + yh / 2))
        else:
            boxes.append((yt_left, yt_cy - half, yt_left + yh, yt_cy + half))
    # panel labels (three-way graphs) above the plot: the title goes above them
    if g.panel_labels:
        pm = _metrics(_sfont(g, g.x_axis.title_style, st.axis_title_size, True))
        boxes.append((0.0, -above - PANEL_GAP - pm.ascent() - pm.descent(), xlen, 0.0))
        above += PANEL_GAP + pm.ascent() + pm.descent()
    # graph title
    _parts, tw, title_high = _text_lines(big, g.title)
    title_cx, title_top = xlen / 2, -above - st.title_gap - title_high
    if g.color_bar is not None or g.size_legend is not None or g.category_legend is not None:  # above the legends' titles
        title_top = min(title_top, -MV_TITLE_LEGENDS - big.ascent())
    if g.title:
        if g.title_pos is not None:
            px, py = g.title_pos
            title_cx = title_cx if px is None else px
            high = title_high
            marks = _comparisons_top(g)
            if py is not None and (g.title_snap is None or abs(py - title_top) <= g.title_snap or py > 0
                                   # nearer to the plot than the default place: kept (13 XY and survival graphs in
                                   # Prism's PDFs; on graphs with categories the default one, 10 of 10)
                                   or py > title_top and g.family in ("xy", "survival")
                                   # comparisons reach the default place: Prism's, when it clears them
                                   or marks < title_top + high and py + high <= marks
                                   or py + high < title_top and _covered(g, title_cx, tw, title_top, high)):
                title_top = py
        title_cx = _aligned(g.title_style, 0.0, xlen, tw, title_cx)
        title_cx, title_top = title_cx + _off(g, "title")[0], title_top + _off(g, "title")[1]
        boxes.append((title_cx - tw / 2, title_top, title_cx + tw / 2, title_top + title_high))
    # X labels
    angle = 0.0
    if g.family in ("column", "grouped") and g.x_axis.numbers:
        angle = _angle(g, xlab, pitch, st)
    names = g.categories
    if g.family not in ("column", "grouped") and g.x_axis.numbers:
        dsc = x_scale(g.x_axis, xlo, xhi, xt, 0.0, xlen)
        names = [tick_label(g.x_axis, v, xt) for v in axis_ticks(g.x_axis, dsc)]
        angle = _set_angle(g.x_axis) or 0.0
        if _set_angle(g.x_axis) is None and not g.x_axis.log and not g.x_axis.probability and not g.x_axis.labels:
            wide = max((text_width(xlab, x) for x in names), default=0.0) > AUTO_ROTATE * xlen * xt / (xhi - xlo)
            angle = st.label_angle if wide else 0.0  # slanted when they would touch
    extra = max((len(_lines(c)) - 1 for c in g.categories), default=0) * xlab.lineSpacing()
    if angle:
        a = math.radians(angle)
        drop = max((text_width(xlab, x) * math.sin(a) for c in names for x in _lines(c)), default=0.0)
        x_label_baseline = ylen + st.tick_length + ROT_DY
        label_bottom = x_label_baseline + drop + (xlab.descent() + extra) * math.cos(a)
    else:
        x_label_baseline = foot + st.tick_length + st.x_label_gap + xlab.ascent()
        label_bottom = x_label_baseline + xlab.descent() + extra
    boxes.append((0.0, ylen, xlen, label_bottom))
    if g.family == "xy" and g.x_axis.numbers and not angle and not isinstance(xsc := x_scale(g.x_axis, xlo, xhi, xt, 0.0, xlen), SegmentedScale):
        for v in axis_ticks(g.x_axis, xsc):
            half = text_width(xlab, tick_label(g.x_axis, v, xt)) / 2
            boxes.append((xsc(v) - half, ylen, xsc(v) + half, ylen))
    # X title (its line is kept when the title is empty)
    xt_cx, xt_top = xlen / 2, label_bottom + st.x_title_gap
    if g.x_axis.title_pos is not None:
        xt_cx, xt_top = g.x_axis.title_pos[0], g.x_axis.title_pos[1] + g.x_axis.gap
    xt_cx = _aligned(g.x_axis.title_style, 0.0, xlen, _text_lines(xttl, g.x_axis.title)[1], xt_cx)
    xt_cx, xt_top = xt_cx + _off(g, "x.title")[0], xt_top + _off(g, "x.title")[1]
    if g.x_axis.title or g.x_axis.title_space:
        _, xw, xh = _text_lines(xttl, g.x_axis.title)
        boxes.append((xt_cx - xw / 2, xt_top, xt_cx + xw / 2, xt_top + xh))
    risk = None
    if g.risk is not None:
        from . import risk_table

        rsc = x_scale(g.x_axis, xlo, xhi, xt, 0.0, xlen)
        at = [] if isinstance(rsc, SegmentedScale) else [(rsc(v), v, tick_label(g.x_axis, v, xt)) for v in axis_ticks(g.x_axis, rsc)]
        if at:
            risk = risk_table.place(g, at, xt_top + _text_lines(xttl, g.x_axis.title)[2])
            boxes.append(risk["box"])
    # legend (relative to the plot's top-right corner)
    legend_rel = []
    # a colour bar and a sizes legend beside the plot (Prism's MV graphs): the legend starts after them
    bar_w, size_x = _mv_columns(g, st)
    for sh in g.shapes + [a["shape"] for a in g.annotations if a["kind"] == "shape"]:  # drawn objects are part of it
        w = float(sh.get("width") or 1.0)
        x0, y0, x1, y1 = shape_box(sh)
        boxes.append((x0 - w, y0 - w, x1 + w, y1 + w))
    if g.color_bar is not None:
        boxes.append((xlen + HEAT_BAR[1], -MV_TITLE_UP - lab.ascent(), xlen + bar_w, ylen))
    if g.category_legend is not None and not g.category_legend.get("at"):
        n = len(g.category_legend["entries"])
        boxes.append((xlen + MV_GAP, -MV_TITLE_UP - lab.ascent(), xlen + bar_w,
                      MV_SIZE_FIRST + max(n - 1, 0) * MV_SIZE_PITCH + lab.descent() + 6))
    if g.size_legend is not None:
        sl = g.size_legend
        leg = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
        n = len(sl["entries"])
        boxes.append((xlen + size_x, -MV_TITLE_UP - leg.ascent(),
                      xlen + _size_legend_right(g, st), MV_SIZE_FIRST + (n - 1) * MV_SIZE_PITCH + leg.descent() + 6))
        bar_w = _size_legend_right(g, st)
    if g.legend and (g.family != "column" or g.legend_on_columns) and g.series:
        leg = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
        n_shown = sum(1 for s in g.series if s.in_legend)
        shown = 0
        for i, s in enumerate(g.series):
            if not s.in_legend:
                legend_rel.append(None)
                continue
            if g.legend_turned and g.legend_pos is not None and i < len(g.legend_pos):
                dx, dy = g.legend_pos[i]
                cxi, base = xlen + dx + _off(g, "legend")[0], dy + leg.capHeight() / 2 + _off(g, "legend")[1]
                shown += 1
                legend_rel.append((cxi, base - leg.capHeight() / 2, cxi + st.legend_text_dx))
                boxes.append((cxi - leg.ascent() / 2, dy - st.legend_text_dx - text_width(leg, s.title, TRACK_TEXT),
                              cxi + leg.ascent() / 2, dy + s.symbol_size / 2))
                continue
            if g.legend_pos is not None and i < len(g.legend_pos):
                # Prism's entry box: the symbol centre 17.66 pt in, the text's line box
                # 7.5 pt down (verified: reproduces the default legend to 0.05 pt)
                dx, dy = g.legend_pos[i]
                dy = g.legend_pos[0][1] + (dy - g.legend_pos[0][1]) * g.legend_style.spacing
                cxi, base = xlen + dx + LEGEND_BOX_DX, dy + LEGEND_BOX_PAD + leg.ascent()
            else:
                slot = n_shown - 1 - shown if g.legend_reverse else shown
                cxi, base = xlen + bar_w + st.legend_symbol_dx, st.legend_first_baseline + slot * st.legend_pitch * g.legend_style.spacing
            shown += 1
            cxi = cxi + _off(g, f"legend.{i}")[0] + _off(g, "legend")[0]
            base = base + _off(g, f"legend.{i}")[1] + _off(g, "legend")[1]
            legend_rel.append((cxi, base - leg.capHeight() / 2, cxi + st.legend_text_dx))
            boxes.append((cxi - s.symbol_size / 2, base - leg.ascent(),
                          cxi + st.legend_text_dx + text_width(leg, s.title, TRACK_TEXT), base + leg.descent()))
    # estimation plots: the right axis (labels and title) beside the plot
    right_ticks: list[tuple[float, str]] = []
    right_title_left = 0.0
    if g.estimation is not None:
        sy = Scale(ylo, yhi, yt, ylen, 0.0, g.y_axis.log)
        base = g.estimation["mean_a"]
        k0, k1 = math.ceil((ylo - base) / yt - 1e-9), math.floor((yhi - base) / yt + 1e-9)
        right_ticks = [(sy(base + k * yt), fmt_tick(k * yt, yt)) for k in range(k0, k1 + 1)]
        rw = max((text_width(lab, txt) for _, txt in right_ticks), default=0.0)
    elif g.right_axis is not None:
        ra = g.right_axis
        sy = right_scale(g, ylen, 0.0)
        right_ticks = [(sy(v), tick_label(ra, v, sy.tick_of(v))) for v in axis_ticks(ra, sy)]
        rw = max((text_width(_metrics(_sfont(g, ra.label_style, st.tick_label_size, True)), txt)
                  for _, txt in right_ticks), default=0.0)
        if ra.label_angle == 90:
            rw = _metrics(_sfont(g, ra.label_style, st.tick_label_size, True)).ascent()
    if right_ticks:
        title, tstyle = (g.right_axis.title, g.right_axis.title_style) if g.right_axis is not None else \
            (g.estimation["right_title"], g.estimation.get("right_style") or g.y_axis.title_style)
        lab_right = xlen + st.tick_length + st.y_label_gap + rw
        boxes.append((xlen, -above, lab_right, ylen))
        rts = _metrics(_sfont(g, tstyle, st.axis_title_size, True))
        right_title_left = lab_right + EST_TITLE_GAP
        half = text_width(rts, title, TRACK_TEXT) / 2
        if g.right_axis is not None and g.right_axis.title_angle == 0 and g.right_axis.title_pos is not None:
            right_title_left, cy = g.right_axis.title_pos  # reads left to right where Prism has it
            boxes.append((right_title_left, cy - rts.ascent(), right_title_left + 2 * half, cy + rts.ascent()))
        else:
            boxes.append((right_title_left, ylen / 2 - half, right_title_left + rts.ascent() + rts.descent(),
                          ylen / 2 + half))
    # texts at the end of lines across the plot
    for ln in g.lines:
        if ln.get("text"):
            lm_ = _metrics(_sfont(g, ln["text_style"], st.tick_label_size, False))
            w = text_width(lm_, ln["text"])
            if ln["axis"] == "y":
                boxes.append((xlen, 0.0, xlen + LINE_TEXT_GAP + w, 0.0))
            else:
                boxes.append((0.0, -LINE_TEXT_GAP - lm_.ascent() - lm_.descent(), 0.0, 0.0))
    # annotations
    am = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
    for a in g.annotations:
        if a["kind"] == "bracket" and a["points"]:
            xs_, ys_ = [x for x, _ in a["points"]], [y for _, y in a["points"]]
            boxes.append((min(xs_), min(ys_), max(xs_), max(ys_)))
        elif a["kind"] == "picture":
            boxes.append(a["box"])
        elif a["kind"] == "text" and a["text"]:
            boxes.append(_note_box(am, a))
    if g.family == "column":  # row titles beside the points
        for s in g.series:
            if s.kind == "scatter" and s.labels and s.xs and s.points:
                nm = _metrics(_font(g.font, s.label_size, False))
                at = first + s.xs[0] * pitch + s.symbol_size / 2 + ROW_NAME_GAP
                boxes.append((at, 0.0, at + max(text_width(nm, x) for x in s.labels), 0.0))
    # page: bounding box + margin
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[2] for b in boxes)
    y1 = max(b[3] for b in boxes)
    ox, oy = m - x0, m - y0
    left, top, right, bottom = ox, oy, ox + xlen, oy + ylen
    if g.family in ("column", "grouped"):
        xs = Scale(xlo, xhi, xt, left + first, left + first + pitch * (xhi - xlo))
    else:
        xs = x_scale(g.x_axis, xlo, xhi, xt, left, right)
    lay = Layout(round(x1 - x0 + 2 * m), round(y1 - y0 + 2 * m), (left, top, right, bottom), xs,
                 y_scale(g, ylo, yhi, yt, bottom, top), oy + title_top + big.ascent(), ox + yt_left + ttl.ascent(),
                 oy + x_label_baseline, oy + xt_top + xttl.ascent(),
                 [(ox + e[0], oy + e[1], ox + e[2]) if e is not None else None for e in legend_rel], angle)
    lay.title_cx, lay.x_title_cx, lay.y_title_cy = ox + title_cx, ox + xt_cx, oy + yt_cy
    lay.right_ticks = [(oy + y, txt) for y, txt in right_ticks]
    lay.right_title_left = ox + right_title_left
    if g.right_axis is not None:
        lay.right_y = right_scale(g, bottom, top)
    lay.risk = risk
    lay.axis_x, lay.axis_y = ax_x if ax_x is None else ox + ax_x, ax_y if ax_y is None else oy + ax_y
    return lay


# ----------------------------------------------------------------- draw
def _text_lines(m, text: str) -> tuple[list[str], float, float]:
    """A free text's lines, its width and its height (lines one line
    spacing apart)."""
    lines = text.split("\n")
    w = max((text_width(m, x, TRACK_TEXT) for x in lines), default=0.0)
    high = [sum(_line_box(m, x)) for x in lines]
    return lines, w, sum(high) + (len(lines) - 1) * m.leading() + (_spacing(m) - 1) * sum(x + m.leading() for x in high[:-1])


def _centred_lines(p, m, text: str, cx: float, baseline: float) -> None:
    """A title's lines, each centred on cx, from its first baseline on."""
    for k, line in enumerate(text.split("\n")):
        draw_text(p, cx - text_width(m, line, TRACK_TEXT) / 2, baseline + k * _pitch(m), line, TRACK_TEXT)


def _main_title(p, g: Graph, lay: Layout, st: Style) -> None:
    if not g.title:
        return
    f = _sfont(g, g.title_style, st.title_size, True)
    set_font(p, f)
    p.setPen(_qcolor(g.title_style.color))
    _centred_lines(p, _metrics(f), g.title, lay.title_cx, lay.title_baseline)


def _line_box(m, line: str) -> tuple[float, float]:
    """How far a line reaches above and below its baseline: further with a script in it."""
    up, down = m.ascent(), m.descent()
    if isinstance(line, rich.Rich):
        for _, look in line.segments():
            f, shift = _look_font(m.of_font, look)
            part = _metrics(f)
            up, down = max(up, part.ascent() - shift), max(down, part.descent() + shift)
    return up, down


def _note_box(m, a: dict) -> tuple[float, float, float, float]:
    """The room a free text takes, turned about its middle when it has an angle."""
    _, w, h = _text_lines(m, a["text"])
    cx, cy = a["cx"], a["top"] + h / 2
    if a.get("angle"):
        cy = a.get("cy", cy)
        s, c = abs(math.sin(math.radians(a["angle"]))), abs(math.cos(math.radians(a["angle"])))
        w, h = w * c + h * s, w * s + h * c
    x = a["left"] if a.get("left") is not None else cx - w / 2
    return x, cy - h / 2, x + w, cy + h / 2


SWATCH = 15.34  # a legend swatch's width; its bottom is on the text's baseline (measured)


def swatch_height(size: float) -> float:
    """A legend swatch's height for the text's size: 5.2 at 10 pt, 8.2 at 12, 12.2 at 16, 17.2 at 20 (Prism's exports)."""
    return max(3.0, math.floor(1.18 * size - 6.0)) + 0.23




def _layout_pie(g: Graph, st: Style) -> Layout:
    """A pie fills the plot rectangle (no axes); title, legend entries and
    annotations as in layout(); page = bounding box + margin."""
    ensure_app()
    m = st.margin
    d = (g.x_length or st.y_length) * DRAWN
    boxes = [(0.0, 0.0, d, d)]
    big = _metrics(_sfont(g, g.title_style, st.title_size, True))
    _parts, tw, title_high = _text_lines(big, g.title)
    title_cx, title_top = d / 2, -st.title_gap - title_high
    if g.title:
        if g.title_pos is not None:
            px, py = g.title_pos
            title_cx = title_cx if px is None else px
            if py is not None and (g.title_snap is None or py >= title_top - g.title_snap):
                title_top = py
        boxes.append((title_cx - tw / 2, title_top, title_cx + tw / 2, title_top + title_high))
    leg = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
    rel = []
    texts = g.legend_texts or []
    for i, (dx, dy) in enumerate(g.legend_pos or []):
        cxi, base = d + dx + LEGEND_BOX_DX, dy + LEGEND_BOX_PAD + leg.ascent()
        txt = texts[i] if i < len(texts) else ""
        swatch = g.legend_fills is not None and i < len(g.legend_fills) and g.legend_fills[i] is not None
        tx = cxi + st.legend_text_dx if swatch else d + dx + LEGEND_BOX_PAD  # a label alone: from the box padding
        rel.append((cxi, base - leg.capHeight() / 2, tx))
        boxes.append((cxi - SWATCH / 2 if swatch else tx, base - leg.ascent(),
                      tx + text_width(leg, txt, TRACK_TEXT), base + leg.descent()))
    am = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
    for a in g.annotations:
        if a["kind"] == "bracket" and a["points"]:
            xs_, ys_ = [x for x, _ in a["points"]], [y for _, y in a["points"]]
            boxes.append((min(xs_), min(ys_), max(xs_), max(ys_)))
        elif a["kind"] == "text" and a["text"]:
            boxes.append(_note_box(am, a))
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    ox, oy = m - x0, m - y0
    lay = Layout(round(x1 - x0 + 2 * m), round(y1 - y0 + 2 * m), (ox, oy, ox + d, oy + d), Scale(0, 1, 1, ox, ox + d),
                 Scale(0, 1, 1, oy + d, oy), oy + title_top + big.ascent(),
                 legend=[(ox + a, oy + b, ox + c) for a, b, c in rel])
    lay.title_cx = ox + title_cx
    return lay


DOT = 0.8  # a percentage dot plot's dots: diameter / pitch (11.5 of 14.4 pt)
STACKED_BAR_WIDTH = 0.5  # of the pie's square (Prism's export of its stacked bar: 306 of 607 px)


def _draw_pie(p, g: Graph, lay: Layout, st: Style) -> None:
    """Slices clockwise from 12 o'clock in row order (verified on the corpus
    pies), a donut's hole cut out; then title, legend swatches and texts,
    annotations."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPainterPath, QPen

    left, top, right, bottom = lay.plot
    cx, cy, r = (left + right) / 2, (top + bottom) / 2, (right - left) / 2
    s = g.series[0] if g.series else None
    vals = [v or 0.0 for v in (s.ys if s else [])]
    total = sum(vals)
    fills = (s.slice_fills if s else None) or []
    outer = QRectF(cx - r, cy - r, 2 * r, 2 * r)
    ri = r * (s.hole if s else 0.0)
    inner = QRectF(cx - ri, cy - ri, 2 * ri, 2 * ri)
    angle = 90.0  # Qt: degrees counter-clockwise from 3 o'clock
    edges: list[float] = []  # where slices start
    outline = QPen(_qcolor(s.symbol_border), s.border_width) if s and s.border_width else QPen(Qt.NoPen)
    outline.setJoinStyle(Qt.MiterJoin)
    if s is not None and s.stacked_bar:  # one bar, the square's height and half its width, parts top down
        w, at = (right - left) * STACKED_BAR_WIDTH, top
        if g.horizontal:  # on its side: the square's width and half its height, parts left to right (E-types)
            w, at = (bottom - top) * STACKED_BAR_WIDTH, left
        for i, v in enumerate(vals):
            if total <= 0 or v <= 0:
                continue
            p.setPen(Qt.NoPen)
            p.setBrush(_qcolor(fills[i] if i < len(fills) else BAR_FILLS[i % len(BAR_FILLS)]))
            if g.horizontal:
                h = (right - left) * v / total
                p.drawRect(QRectF(at, cy - w / 2, h, w))
            else:
                h = (bottom - top) * v / total
                p.drawRect(QRectF(cx - w / 2, at, w, h))
            at += h
        if s.border_width:
            p.setPen(outline)
            p.setBrush(Qt.NoBrush)
            p.drawRect(QRectF(left, cy - w / 2, right - left, w) if g.horizontal else
                       QRectF(cx - w / 2, top, w, bottom - top))
        vals = []  # no slices
    if s is not None and s.dots and total > 0:  # ten rows of ten, filled row by row from the top
        pitch, at, upto = (right - left) / 10, 0, 0.0
        p.setPen(Qt.NoPen)
        for i, v in enumerate(vals):
            upto += v
            p.setBrush(_qcolor(fills[i] if i < len(fills) else BAR_FILLS[i % len(BAR_FILLS)]))
            for k in range(at, round(100 * upto / total)):
                row, col = divmod(k, 10)
                p.drawEllipse(QPointF(left + (col + 0.5) * pitch, top + (row + 0.5) * pitch), DOT * pitch / 2, DOT * pitch / 2)
            at = max(at, round(100 * upto / total))
        vals = []
    for i, v in enumerate(vals):
        if total <= 0 or v <= 0:
            continue
        sweep = 360.0 * v / total
        path = QPainterPath()
        if ri > 0:
            path.arcMoveTo(outer, angle)
            path.arcTo(outer, angle, -sweep)
            path.arcTo(inner, angle - sweep, sweep)
        else:
            path.moveTo(QPointF(cx, cy))
            path.arcTo(outer, angle, -sweep)
        path.closeSubpath()
        p.setBrush(_qcolor(fills[i] if i < len(fills) else BAR_FILLS[i % len(BAR_FILLS)]))
        p.setPen(Qt.NoPen)
        p.drawPath(path)
        edges.append(angle)
        angle -= sweep
    if s and s.slice_border and len(edges) > 1:  # the lines between slices, under the outer border
        p.setPen(QPen(_qcolor(s.slice_border), s.slice_border_width))
        for a in edges:
            ux, uy = math.cos(math.radians(a)), -math.sin(math.radians(a))
            p.drawLine(QPointF(cx + ri * ux, cy + ri * uy), QPointF(cx + r * ux, cy + r * uy))
    if s and s.border_width and not s.stacked_bar and not s.dots:  # the outer border (PCFF_PiePlotData::clOuterBorderColor), a hole
        p.setPen(outline)
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(outer)
        if ri > 0:  # Prism outlines the hole too (E-donut)
            p.drawEllipse(inner)
    _main_title(p, g, lay, st)
    lf = _sfont(g, g.legend_style, st.legend_size, False)
    lm = _metrics(lf)
    texts, lfills = g.legend_texts or [], g.legend_fills or []
    high = swatch_height(g.legend_style.size or st.legend_size)
    for i, (lx, ly, tx) in enumerate(lay.legend):
        base = ly + lm.capHeight() / 2
        if i < len(lfills) and lfills[i] is not None:
            p.setPen(outline)
            p.setBrush(_qcolor(lfills[i]))
            p.drawRect(QRectF(lx - SWATCH / 2, base - high, SWATCH, high))
        set_font(p, lf)
        p.setPen(_qcolor(g.legend_style.color))
        draw_text(p, tx, base, texts[i] if i < len(texts) else "", TRACK_TEXT)
    _draw_annotations(p, g, lay, st)


def _qcolor(c):
    from PySide6.QtGui import QColor

    return QColor(*c)


def _symbol(p, kind: str, cx: float, cy: float, size: float):
    """Prism's symbols, `size` = the circle's diameter; the other shapes fill
    a square of side 0.909 * size (5.75 next to a 6.32 circle; triangles and
    the diamond measured on the corpus PDFs)."""
    from PySide6.QtCore import QPointF, QRectF
    from PySide6.QtGui import QPolygonF

    h = size * SQUARE / 2
    if kind == "none":
        return
    if kind == "square":
        p.drawRect(QRectF(cx - h, cy - h, 2 * h, 2 * h))
    elif kind == "triangle":
        p.drawPolygon(QPolygonF([QPointF(cx, cy - h), QPointF(cx + h, cy + h), QPointF(cx - h, cy + h)]))
    elif kind == "triangle_down":
        p.drawPolygon(QPolygonF([QPointF(cx - h, cy - h), QPointF(cx + h, cy - h), QPointF(cx, cy + h)]))
    elif kind == "diamond":
        p.drawPolygon(QPolygonF([QPointF(cx, cy - h), QPointF(cx + h, cy), QPointF(cx, cy + h), QPointF(cx - h, cy)]))
    else:
        p.drawEllipse(QPointF(cx, cy), size / 2, size / 2)


SQUARE = 5.75 / 6.32


def _symbol_pen(p, s: Series) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPen

    p.setPen(QPen(_qcolor(s.symbol_border), s.symbol_border_width) if s.symbol_border and s.symbol_border_width else Qt.NoPen)


SLOT_STEP = 1.82  # points side by side: their distance in symbol sizes (Prism's PDFs, 3.2-6.3 pt symbols)
SLOT_NEAR = 12 / 1.58  # symbols overlap below 12 units of 1/600 in per step of symbol size (1.58 pt), whole units (E-points)
SLOT_ROOM = (0.9825, 0.76)  # the points of a data set fill at most this share of its column, plus this (pt)


def point_step(g: Graph, s: Series, unit: float, place, own: float | None = None,
               foot: float = 0.0) -> float:
    """How far apart the points of a data set that would overlap are set (pt):
    SLOT_STEP symbols, or less so that its widest row of points stays within
    its column (measured in Prism's PDFs, E-points); one step for all its
    columns. unit: a category's room, place: a value's page coordinate; own:
    the step where the rule does not apply (the data set's own by default);
    foot: see spread."""
    own = 0.0 if s.lined else s.spread_step if own is None else own
    if not own or g.family not in ("column", "grouped"):
        return own
    room = (s.width or 0) * unit if g.family == "grouped" or g.x_slots is not None else \
        unit / (1.5 if g.bar_gap is None else 1 + g.bar_gap)
    if not room:
        return own
    wide = 0.0
    for vals in s.points:
        slots = spread([place(v) for v in vals], s.symbol_size, foot)
        wide = max(wide, max(slots) - min(slots)) if slots else wide
    step = SLOT_STEP * s.symbol_size
    return min(step, max(0.0, SLOT_ROOM[0] * room + SLOT_ROOM[1] - s.symbol_size) / wide) if wide else step


def _sides(k: int):
    """The slots a point tries: its own side (odd ones the right), the other, the middle, then further out."""
    side = 1 if k % 2 else -1
    yield from (side, -side, 0)
    for far in itertools.count(2):
        yield from (side * far, -side * far)


def spread(ys: list[float], size: float, foot: float = 0.0) -> list[float]:
    """Prism's arrangement of a column of points, in slots: from the lowest
    value up, the points take the left and the right side in turn, else the
    other side, the middle or a place further out, whichever is free first (a
    slot is taken where a placed point is closer than one symbol in y). Where
    three or more overlap, the first three of a cluster take left, right and
    middle at the foot of the column, middle, right and left above it. Each
    cluster of overlapping points is then centred (the order of 84 of the 94
    different crowded columns in Prism's PDFs; E-points). ys: page coordinates
    (y downwards); foot: the axis they are counted from, in whole units of
    1/600 inch."""
    if size <= 0:
        return [0.0] * len(ys)
    size = size * SLOT_NEAR - 0.1
    high = [round((foot - y) / 0.12) for y in ys]
    ordered = sorted(range(len(ys)), key=lambda i: (high[i], i))
    out = [0.0] * len(ys)
    start = 0
    while start < len(ordered):  # one cluster: each point overlaps the next
        end = start + 1
        while end < len(ordered) and high[ordered[end]] - high[ordered[end - 1]] < size:
            end += 1
        first, widest = [], 1  # per point: the lowest one it overlaps
        left = start
        for j in range(start, end):
            while high[ordered[j]] - high[ordered[left]] >= size:
                left += 1
            first.append(left)
            widest = max(widest, j - left + 1)
        opening = () if widest < 3 else (-1, 1, 0) if start == 0 else (0, 1, -1)
        slots: list[int] = []
        for j in range(start, end):
            used = set(slots[first[j - start] - start:])
            slots.append(next(x for x in itertools.chain(opening[j - start:j - start + 1], _sides(j)) if x not in used))
        taken = {slot: k for k, slot in enumerate(sorted(set(slots)))}  # side by side: no empty slot between them
        for i, slot in zip(ordered[start:end], slots, strict=True):
            out[i] = taken[slot] - (len(taken) - 1) / 2
        start = end
    return out


def minor_ticks(ax, sc: Scale) -> int:
    """Minor intervals per major tick drawn on an axis: its setting, or what
    Prism chooses when they are automatic (autoscale.auto_minor)."""
    if not ax.minor_auto or sc.log or ax.probability:
        return ax.minor
    from .autoscale import auto_minor

    return auto_minor(sc.lo, sc.hi, sc.tick, abs(sc.p1 - sc.p0))


def draw(p, g: Graph, lay: Layout, st: Style = DEFAULT) -> None:
    """The graph, then the objects drawn on it (lines, arrows, boxes, ellipses)."""
    if g.axis_width is not None:
        from dataclasses import replace

        st = replace(st, axis_width=g.axis_width)
    _draw_graph(p, g, lay, st)
    if g.family != "pie" and (lay.horizontal or g.heatmap is not None or g.waffle is not None or g.cluster is not None):
        _draw_annotations(p, g, lay, st)  # texts added to them (the others draw theirs below the symbols' legend)
    if g.shapes:
        _draw_shapes(p, g.shapes, lay, g)


# hatches over a bar's fill, Prism's 19 (0x009C +85 codes 1-19, refract.formats.graph_patch.PATTERN_CODES):
# key -> (kind, spacing pt, line width pt or dot radius); kinds: lines at an angle ("lines", degrees in
# ANGLES), "dots", "checker", "bricks", "texture"
PATTERNS = {".": ("dots", 2.4, 0.35), "checker": ("checker", 2.0, 0.0), "checker_large": ("checker", 4.0, 0.0),
            "-": ("lines", 3.0, 0.5), "|": ("lines", 3.0, 0.5), "/": ("lines", 3.0, 0.5), "\\": ("lines", 3.0, 0.5),
            "+": ("lines", 3.0, 0.5), "x": ("lines", 3.0, 0.5), "\\ bold": ("lines", 6.0, 1.6),
            "/ bold": ("lines", 6.0, 1.6), "| bold": ("lines", 6.0, 1.6), "- bold": ("lines", 6.0, 1.6),
            "+ bold": ("lines", 6.0, 1.6), "x bold": ("lines", 6.0, 1.6), "bricks_dark": ("bricks", 4.0, 0.8),
            "bricks": ("bricks", 4.0, 0.5), "scatter": ("dots", 5.0, 0.6), "texture": ("texture", 3.0, 0.5)}
ANGLES = {"-": (0.0,), "|": (90.0,), "/": (45.0,), "\\": (-45.0,), "+": (0.0, 90.0), "x": (45.0, -45.0)}


def _hatch(p, r, pattern: str | None, color, fill=None, within=None) -> None:
    """Prism's hatch `pattern` over rectangle r in `color` (black when None),
    clipped to it, or to the path `within`; fill: the bar's own fill (a dark pattern's mortar)."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPen

    spec = PATTERNS.get(pattern or "")
    if spec is None or r.width() <= 0 or r.height() <= 0:
        return
    kind, step, w = spec
    p.save()
    if within is not None:
        p.setClipPath(within, Qt.IntersectClip)
    else:
        p.setClipRect(r, Qt.IntersectClip)
    c = _qcolor(color or (0, 0, 0, 255))
    pen = QPen(c, w)
    pen.setCapStyle(Qt.FlatCap)
    if kind in ("dots", "checker"):
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        row, y = 0, r.top()
        while y < r.bottom():
            x = r.left() + ((step / 2 if row % 2 else 0.0) if kind == "dots" else (step if row % 2 else 0.0))
            while x < r.right():
                if kind == "dots":
                    p.drawEllipse(QPointF(x + step / 2, y + step / 2), w, w)
                    x += step
                else:
                    p.drawRect(QRectF(x, y, step, step))
                    x += 2 * step
            y += step
            row += 1
    elif kind == "bricks":
        if pattern == "bricks_dark":  # dark bricks, the fill's mortar between them
            p.fillRect(r, c)
            pen.setColor(_qcolor(fill or (255, 255, 255, 255)))
        p.setPen(pen)
        row, y = 0, r.top()
        while y < r.bottom():
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            x = r.left() + (step if row % 2 else 0.0)
            while x < r.right():
                p.drawLine(QPointF(x, y), QPointF(x, y + step))
                x += 2 * step
            y += step
            row += 1
    elif kind == "texture":
        p.setPen(pen)
        row, y = 0, r.top() + step / 2
        while y < r.bottom():
            x = r.left() + (step / 2 if row % 2 else 0.0)
            while x < r.right():
                p.drawLine(QPointF(x, y), QPointF(x + step / 2, y))
                x += step
            y += step
            row += 1
    else:
        p.setPen(pen)
        span = r.width() + r.height()
        for a in ANGLES[pattern.split(" ")[0]]:
            if a == 0.0:
                y = r.top() + step / 2
                while y < r.bottom():
                    p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
                    y += step
            elif a == 90.0:
                x = r.left() + step / 2
                while x < r.right():
                    p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
                    x += step
            else:  # diagonals spaced `step` across
                d, k = step * math.sqrt(2), -span
                while k < span:
                    if a > 0:  # "/": up to the right
                        p.drawLine(QPointF(r.left() + k, r.bottom()), QPointF(r.left() + k + span, r.bottom() - span))
                    else:
                        p.drawLine(QPointF(r.left() + k, r.top()), QPointF(r.left() + k + span, r.top() + span))
                    k += d
    p.restore()


NOTE_PAD = 3.0  # a text box written for Prism: its words and this much room around them (pt)
NOTE_ROOM = 1.15  # and some width to spare, so that Prism's own text metrics do not wrap the line


def note_size(note: dict) -> tuple[float, float]:
    """(width, height) pt of a text box (formatting NOTE) with its padding, as drawn."""
    from . import formatting

    m = _metrics(_sfont(Graph(), formatting.styled(TextStyle(), note), DEFAULT.legend_size, False))
    _, w, h = _text_lines(m, str(note.get("text", "")))
    return w * NOTE_ROOM + 2 * NOTE_PAD, h + 2 * NOTE_PAD


def shape_box(sh: dict) -> tuple[float, float, float, float]:
    """(x0, y0, x1, y1) of a drawn object (its marks), points from the plot's top-left."""
    from .shape_kinds import primitives

    xs, ys = [], []
    for pr in primitives(sh):
        x1, y1, x2, y2 = (float(pr.get(k) or 0.0) for k in ("x1", "y1", "x2", "y2"))
        xs += [x1, x2]
        ys += [y1, y2]
    return min(xs), min(ys), max(xs), max(ys)


LABEL_SIZE = 12.0  # pt: a drawn object's text (lines with text), Prism's default text size


def _shape_label(p, g, sh: dict, lay: Layout) -> None:
    from .shape_kinds import label_anchor

    text = str(sh.get("label") or "")
    if not text:
        return
    gg = g if g is not None else Graph()
    base = gg.sig_style or gg.legend_style
    ts = TextStyle(family=getattr(base, "family", None), size=float(sh.get("label_size") or LABEL_SIZE),
                   color=sh.get("label_color") or (0, 0, 0, 255))
    f = _sfont(gg, ts, ts.size, False)
    m = _metrics(f)
    x, y, side = label_anchor(sh)
    x, y = lay.plot[0] + x, lay.plot[1] + y
    w = text_width(m, text)
    set_font(p, f)
    p.setPen(_qcolor(ts.color))
    if side == "above":
        draw_text(p, x - w / 2, y, text)
    elif side == "right":
        draw_text(p, x, y + (m.ascent() - m.descent()) / 2, text)
    else:
        draw_text(p, x - w, y + (m.ascent() - m.descent()) / 2, text)


def _draw_shapes(p, shapes: list[dict], lay: Layout, g=None) -> None:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPen, QPolygonF

    from .shape_kinds import PRIMITIVE, primitives

    left, top = lay.plot[0], lay.plot[1]
    for sh in shapes:
        kind = sh.get("kind", "line")
        if kind not in PRIMITIVE and kind != "roundrect_draw":
            if kind == "roundrect":  # drawn rounded here (a rectangle for Prism)
                _draw_shapes(p, [{**sh, "kind": "roundrect_draw"}], lay)
            else:
                _draw_shapes(p, primitives(sh), lay)
            _shape_label(p, g, sh, lay)
            continue
        x1, y1, x2, y2 = (left + float(sh.get("x1") or 0), top + float(sh.get("y1") or 0),
                          left + float(sh.get("x2") or 0), top + float(sh.get("y2") or 0))
        width = float(sh.get("width") or 1.0)
        col = _qcolor(sh.get("color") or (0, 0, 0, 255))
        pen = QPen(col, width) if width > 0 else QPen(Qt.NoPen)
        pen.setCapStyle(Qt.FlatCap)
        pen.setJoinStyle(Qt.MiterJoin)
        if sh.get("dash"):
            pen.setStyle(Qt.DashLine)
        p.setPen(pen)
        fill = sh.get("fill")
        p.setBrush(_qcolor(fill) if fill is not None and kind in ("rect", "ellipse", "roundrect_draw") else Qt.NoBrush)
        if kind == "roundrect_draw":
            r = QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized()
            rad = min(8.0, r.width() / 4, r.height() / 4)
            p.setBrush(_qcolor(fill) if fill is not None else Qt.NoBrush)
            p.drawRoundedRect(r, rad, rad)
        elif kind == "rect":
            p.drawRect(QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized())
        elif kind == "ellipse":
            p.drawEllipse(QRectF(QPointF(x1, y1), QPointF(x2, y2)).normalized())
        else:
            head = 3.0 + 2.5 * width if kind == "arrow" else 0.0
            d = math.hypot(x2 - x1, y2 - y1)
            if head and d > 0:  # the line stops at the head's base; a filled head at (x2, y2)
                ux, uy = (x2 - x1) / d, (y2 - y1) / d
                bx, by = x2 - ux * head, y2 - uy * head
                p.drawLine(QPointF(x1, y1), QPointF(bx, by))
                w = head * 0.45
                p.setPen(Qt.NoPen)
                p.setBrush(col)
                p.drawPolygon(QPolygonF([QPointF(x2, y2), QPointF(bx - uy * w, by + ux * w),
                                         QPointF(bx + uy * w, by - ux * w)]))
            else:
                p.drawLine(QPointF(x1, y1), QPointF(x2, y2))
        _shape_label(p, g, sh, lay)


def _draw_graph(p, g: Graph, lay: Layout, st: Style = DEFAULT) -> None:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPen

    if g.background is not None:
        p.fillRect(QRectF(0, 0, lay.width, lay.height), _qcolor(g.background))

    if g.family == "pie":
        _draw_pie(p, g, lay, st)
        return
    if g.heatmap is not None:
        _draw_heat(p, g, lay, st)
        return
    if g.cluster is not None:
        from . import cluster_graphs

        cluster_graphs.draw(p, g, lay, st)
        return
    if g.waffle is not None:
        _draw_waffle(p, g, lay, st)
        return
    if lay.horizontal:
        _draw_h(p, g, lay, st)
        return
    left, top, right, bottom = lay.plot
    black = _qcolor(g.axis_color or (0, 0, 0, 255))
    if g.plot_fill is not None:
        p.fillRect(QRectF(left, top, right - left, bottom - top), _qcolor(g.plot_fill))
    _draw_back(p, g, lay, st)
    for s in g.series:
        if s.band is not None and s.band.get("fill"):
            _draw_band(p, s, lay_of(lay, s))
    for s in g.series:  # bars under the axes (Prism's order)
        if s.kind == "bar" and g.estimation is None:
            _draw_bars(p, s, lay_of(lay, s), st, g.family)
    pen = QPen(black, st.axis_width)
    pen.setCapStyle(Qt.FlatCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    hw = st.axis_width / 2
    foot = bottom if lay.axis_y is None else lay.axis_y  # the X axis
    post = left if lay.axis_x is None else lay.axis_x  # the Y axis
    if isinstance(lay.x, SegmentedScale):  # a broken X axis
        for i, sc in enumerate(lay.x.parts):
            p.drawLine(QPointF(sc.p0 - (hw if i == 0 else 0.0), bottom), QPointF(sc.p1, bottom))
            for end in ([sc.p1] if i + 1 < len(lay.x.parts) else []) + ([sc.p0] if i else []):
                p.drawLine(QPointF(end, bottom - st.tick_length), QPointF(end, bottom + st.tick_length))
    else:
        p.drawLine(QPointF(left - hw, foot), QPointF(right, foot))
    if isinstance(lay.y, SegmentedScale):  # a broken Y axis: a line per segment, a cap on each lower one
        for i, sc in enumerate(lay.y.parts):
            p.drawLine(QPointF(left, sc.p0 + (hw if i == 0 else 0.0)), QPointF(left, sc.p1))
            if i + 1 < len(lay.y.parts):
                p.drawLine(QPointF(left - st.tick_length, sc.p1), QPointF(left + st.tick_length, sc.p1))
    elif g.left_axis:
        p.drawLine(QPointF(post, bottom + hw), QPointF(post, top))
    if g.frame and not g.dividers:
        p.drawLine(QPointF(left - hw, top), QPointF(right + hw, top))
        if not g.left_axis:
            p.drawLine(QPointF(left, top), QPointF(left, bottom + hw))
        if foot != bottom:  # the axis runs through the plot, or apart from it
            p.drawLine(QPointF(left - hw, bottom), QPointF(right + hw, bottom))
        if g.right_axis is None:
            p.drawLine(QPointF(right, top), QPointF(right, bottom + hw))
    if g.right_axis is not None:
        ra = g.right_axis
        parts = lay.right_y.parts if isinstance(lay.right_y, SegmentedScale) else []
        for i, sc in enumerate(parts):  # broken: a line per segment, a cap on each lower one
            p.drawLine(QPointF(right, sc.p0 + (hw if i == 0 else 0.0)), QPointF(right, sc.p1))
            if i + 1 < len(parts):
                p.drawLine(QPointF(right - st.tick_length, sc.p1), QPointF(right + st.tick_length, sc.p1))
        if not parts:
            p.drawLine(QPointF(right, bottom + hw), QPointF(right, top))
        minor = minor_ticks(ra, lay.right_y) if ra.ticks else 0
        if minor:
            step = 1.0 if lay.right_y.log else lay.right_y.tick / minor
            majors = [lay.right_y(v) for v in lay.right_y.ticks()]
            for yy in map(lay.right_y, lay.right_y.ticks(step)):
                if all(abs(yy - v) > 0.05 for v in majors):
                    p.drawLine(QPointF(right - hw, yy), QPointF(right + st.minor_tick_length, yy))
        _draw_right_axis(p, g, lay, st, pen, ra.title, ra.title_style, ra.label_style)
        p.setPen(pen)
    lab_f = _sfont(g, g.y_axis.label_style, st.tick_label_size, True)
    set_font(p, lab_f)
    m = _metrics(lab_f)
    y_minor = minor_ticks(g.y_axis, lay.y) if g.left_axis and g.y_axis.ticks else 0
    if lay.y.log and y_minor:
        for v in lay.y.ticks(1.0):
            p.drawLine(QPointF(post - st.minor_tick_length, lay.y(v)), QPointF(post + hw, lay.y(v)))
    elif y_minor:
        majors = {round(v / lay.y.tick) for v in lay.y.ticks()}
        for v in lay.y.ticks(lay.y.tick / y_minor):
            if round(v / lay.y.tick, 9) in majors:
                continue
            p.drawLine(QPointF(post - st.minor_tick_length, lay.y(v)), QPointF(post + hw, lay.y(v)))
    x_minor = minor_ticks(g.x_axis, lay.x) if g.family not in ("column", "grouped") and g.x_axis.ticks else 0
    if x_minor and not lay.x.log:  # below the X axis, like its major ticks
        majors = {round((v - lay.x.origin) / lay.x.tick) for v in lay.x.ticks()}
        for v in lay.x.ticks(lay.x.tick / x_minor):
            if round((v - lay.x.origin) / lay.x.tick, 9) in majors:
                continue
            p.drawLine(QPointF(lay.x(v), foot - hw), QPointF(lay.x(v), foot + st.minor_tick_length))
    for v in axis_ticks(g.y_axis, lay.y) if g.left_axis else ():
        yy = lay.y(v)
        p.setPen(pen)
        if g.y_axis.ticks and v not in g.y_axis.bare:
            p.drawLine(QPointF(post - st.tick_length, yy), QPointF(post + hw, yy))
        if post > left and abs(yy - foot) < 0.5:  # the X axis runs through this number: not written
            continue
        txt = tick_label(g.y_axis, v, lay.y.tick_of(v))
        p.setPen(_qcolor(g.y_axis.label_style.color))
        draw_text(p, post - st.tick_length - st.y_label_gap - text_width(m, txt), yy + m.capHeight() / 2, txt)
    xf = _sfont(g, g.x_axis.label_style, st.tick_label_size, True)
    set_font(p, xf)
    xm = _metrics(xf)
    xticks = [category_at(g, i) for i in range(len(g.categories))] if g.family in ("column", "grouped") else axis_ticks(g.x_axis, lay.x)
    bare = set() if lay.label_angle or g.family in ("column", "grouped") else _unlabelled(g.x_axis, lay.x, xm, LABEL_SPACE)
    for i, v in enumerate(xticks):
        xx = lay.x(v)
        p.setPen(pen)
        if g.x_axis.ticks and v not in g.x_axis.bare:
            p.drawLine(QPointF(xx, foot - hw), QPointF(xx, foot + st.tick_length))
        if foot < bottom and abs(xx - post) < 0.5:  # the Y axis runs through this number
            continue
        txt = g.categories[i] if g.family in ("column", "grouped") else tick_label(g.x_axis, v, lay.x.tick)
        p.setPen(_qcolor(g.x_axis.label_style.color))
        if not g.x_axis.numbers or v in bare:
            continue
        lines = _lines(txt)
        if lay.label_angle:
            # the block's lines centred on the widest; its end at the tick
            wmax = max(text_width(xm, x) for x in lines)
            p.save()
            p.translate(xx + ROT_DX, lay.x_label_baseline)
            p.rotate(-lay.label_angle)
            for k, line in enumerate(lines):
                draw_text(p, -(wmax + text_width(xm, line)) / 2, k * xm.lineSpacing(), line)
            p.restore()
        else:
            for k, line in enumerate(lines):
                draw_text(p, xx - text_width(xm, line) / 2, lay.x_label_baseline + k * xm.lineSpacing(), line)
    tf = _sfont(g, g.x_axis.title_style, st.axis_title_size, True)
    tm = _metrics(tf)
    set_font(p, tf)
    p.setPen(_qcolor(g.x_axis.title_style.color))
    for k, line in enumerate(g.x_axis.title.split("\n") if g.x_axis.title else ()):
        draw_text(p, lay.x_title_cx - text_width(tm, line, TRACK_TEXT) / 2, lay.x_title_baseline + k * _pitch(tm), line,
                  TRACK_TEXT)
    tf = _sfont(g, g.y_axis.title_style, st.axis_title_size, True)
    tm = _metrics(tf)
    set_font(p, tf)
    p.setPen(_qcolor(g.y_axis.title_style.color))
    if g.y_axis.title and g.y_axis.title_angle == 0:
        lines, _, high = _text_lines(tm, g.y_axis.title)
        for k, line in enumerate(lines):
            draw_text(p, lay.y_title_baseline_x - tm.ascent(), lay.y_title_cy - high / 2 + tm.ascent() + k * _pitch(tm),
                      line, TRACK_TEXT)
    elif g.y_axis.title:
        p.save()
        p.translate(lay.y_title_baseline_x, lay.y_title_cy)
        p.rotate(-90)
        for k, line in enumerate(g.y_axis.title.split("\n")):
            draw_text(p, -text_width(tm, line, TRACK_TEXT) / 2, k * _pitch(tm), line, TRACK_TEXT)
        p.restore()
    _main_title(p, g, lay, st)
    if g.panel_labels:
        pf = _sfont(g, g.x_axis.title_style, st.axis_title_size, True)
        pmet = _metrics(pf)
        set_font(p, pf)
        p.setPen(_qcolor(g.x_axis.title_style.color))
        for cx, label in g.panel_labels:
            draw_text(p, lay.x(cx) - text_width(pmet, label, TRACK_TEXT) / 2, top - PANEL_GAP - pmet.descent(), label,
                      TRACK_TEXT)
    if g.dividers:  # groups side by side: a frame on top and a line between groups
        dpen = QPen(black, st.axis_width)
        dpen.setCapStyle(Qt.FlatCap)
        p.setPen(dpen)
        p.drawLine(QPointF(left - hw, top), QPointF(right + hw, top))
        p.drawLine(QPointF(right, top), QPointF(right, bottom))
        for d in g.dividers:
            p.drawLine(QPointF(lay.x(d), top), QPointF(lay.x(d), bottom))
    if g.estimation is not None:
        _draw_estimation(p, g, lay, st)
    else:
        # filled areas: Prism draws each plot whole, the last data set first, so the first one's
        # area lies on top (E-compare probe 11)
        order = g.series[::-1] if any(s.fill_area for s in g.series) else g.series
        for s in order:  # each one's error bars lie on the line its bars start at
            _bar_line(p, g, s, lay_of(lay, s), pen)
            _draw_marks(p, g, s, lay_of(lay, s), st)
    if g.color_bar is not None:
        _draw_color_bar(p, g, lay, st)
    if g.category_legend is not None:
        at = g.category_legend.get("at")
        x = lay.plot[2] + MV_GAP
        _draw_entries(p, g, g.category_legend, *((lay.plot[0] + at[0] - MV_SIZE_IN, lay.plot[1] + at[1]) if at else
                                                 (x, lay.plot[1])), st)
        if g.ellipse_legend:
            x += _entries_width(g, g.category_legend, st) + MV_GAP
            _draw_entries(p, g, {**g.category_legend, "entries": [(t, f, ELLIPSE_ICON) for t, f, _e in g.ellipse_legend]},
                          x, lay.plot[1], st, [e for *_x, e in g.ellipse_legend])
    if g.size_legend is not None:
        _draw_size_legend(p, g, lay, st)
    if lay.risk is not None:
        from . import risk_table

        risk_table.draw(p, g, lay)
    _draw_annotations(p, g, lay, st)
    _draw_significance(p, g, lay, st)
    _draw_legend(p, g, lay, st)


def _draw_legend(p, g: Graph, lay: Layout, st: Style) -> None:
    """The data sets' symbols and names."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPen

    lf = _sfont(g, g.legend_style, st.legend_size, False)
    lm = _metrics(lf)
    for s, entry in zip(g.series, lay.legend, strict=False):
        if entry is None:
            continue
        cx, cy, tx = entry
        if s.kind == "steps":  # a line with a censor mark (verified)
            lp = QPen(_qcolor(s.color), s.step_width or st.error_width)
            lp.setCapStyle(Qt.FlatCap)
            p.setPen(lp)
            p.drawLine(QPointF(cx - st.legend_line / 2, cy), QPointF(cx + st.legend_line / 2, cy))
            if s.sizes is not None:  # a symbol at each step: the legend shows the symbol (Prism, E-types)
                _symbol_pen(p, s)
                p.setBrush(_qcolor(s.point_color or s.color))
                _symbol(p, s.symbol, cx, cy, s.symbol_size)
            else:
                _censor(p, s, cx, cy, st)
        elif (s.kind == "bar" and (not any(s.points) or g.family == "xy")) or s.kind in BOX_KINDS:
            edge = border_width(s, st)
            p.setPen(QPen(_qcolor(s.color), edge) if edge > 0 else Qt.NoPen)
            own = s.legend_style if s.legend_style is not None else g.legend_style
            foot, high = cy + lm.capHeight() / 2, swatch_height(own.size or st.legend_size)
            r = QRectF(cx - SWATCH / 2, foot - high, SWATCH, high)
            if s.pattern:  # hatched as the bars are
                p.fillRect(r, _qcolor(s.fill))
                _hatch(p, r, s.pattern, s.pattern_color, s.fill)
            p.setBrush(Qt.NoBrush if s.pattern else _qcolor(s.fill))
            p.drawRect(r)
        else:
            if s.connect and g.family in ("xy", "grouped"):  # (a column graph joins the data sets' means)
                p.setPen(QPen(_qcolor(s.line_color or s.color), s.line_width))
                p.drawLine(QPointF(cx - st.legend_line / 2, cy), QPointF(cx + st.legend_line / 2, cy))
            elif s.legend_curve is not None:
                p.setPen(QPen(_qcolor(s.legend_curve[0]), s.legend_curve[1]))
                p.drawLine(QPointF(cx - st.legend_line / 2, cy), QPointF(cx + st.legend_line / 2, cy))
            _symbol_pen(p, s)
            p.setBrush(_qcolor(s.point_color or s.color))
            _symbol(p, s.symbol, cx, cy, s.symbol_size)
        own = s.legend_style
        ef = _sfont(g, own, st.legend_size, False) if own is not None else lf
        if g.legend_turned:
            p.save()
            p.translate(cx, cy)
            p.rotate(-90)
            p.translate(-cx, -cy)
        p.setPen(QPen(_qcolor(own.color if own is not None else (s.legend_color or g.legend_style.color)), 1))
        set_font(p, ef)
        draw_text(p, tx, cy + _metrics(ef).capHeight() / 2, s.title, TRACK_TEXT)
        if g.legend_turned:
            p.restore()


def _draw_band(p, s: Series, lay: Layout) -> None:
    """The area between a curve's confidence limits."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPolygonF

    rows = [(x, lo, hi) for x, lo, hi in zip(s.band.get("xs", s.xs), s.band["lo"], s.band["hi"], strict=False)
            if lo is not None and hi is not None]
    if len(rows) < 2:
        return
    left, top, right, bottom = lay.plot
    p.save()
    p.setClipRect(QRectF(left, top, right - left, bottom - top))
    p.setPen(Qt.NoPen)
    p.setBrush(_qcolor(s.band["fill"]))
    p.drawPolygon(QPolygonF([QPointF(lay.x(x), lay.y(hi)) for x, _, hi in rows]
                            + [QPointF(lay.x(x), lay.y(lo)) for x, lo, _ in reversed(rows)]))
    p.restore()


LINE_TEXT_GAP = 5.0  # plot edge -> the text at the end of a line across it


def _pen(color, width: float, style: str = "solid"):
    """A line's pen: Prism's dashes are 4 on, 3 off, its dots 1 on, 1 off (line widths; E-axis-marks)."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPen

    pen = QPen(_qcolor(color), width)
    pen.setCapStyle(Qt.FlatCap)
    if style in DASHES:
        pen.setDashPattern(DASHES[style])
    return pen


DASHES = {"dash": [4.0, 3.0], "dot": [1.0, 1.0]}


def _draw_back(p, g: Graph, lay: Layout, st: Style) -> None:
    """Behind the data: shaded zones, grid lines, then the lines at chosen
    values with their texts. On a horizontal graph the "y" (value) axis runs
    along the bottom."""
    from PySide6.QtCore import QPointF, QRectF

    if not (g.zones or g.grid or g.lines):
        return
    left, top, right, bottom = lay.plot
    values, others = (lay.x, lay.y) if lay.horizontal else (lay.y, lay.x)
    upright = "x" if not lay.horizontal else "y"  # the axis along the bottom

    def scale(axis):
        return values if axis == "y" else others

    def across(axis, at):  # a line through the plot at page position `at`
        return (QPointF(at, bottom), QPointF(at, top)) if axis == upright else (QPointF(left, at), QPointF(right, at))

    def inside(axis, at):
        lo, hi = (left, right) if axis == upright else (top, bottom)
        return min(max(at, lo), hi)

    for z in g.zones:
        sc = scale(z["axis"])
        a, b = sorted(inside(z["axis"], sc(v)) for v in (z["lo"], z["hi"]))
        r = QRectF(a, top, b - a, bottom - top) if z["axis"] == upright else QRectF(left, a, right - left, b - a)
        p.fillRect(r, _qcolor(z["color"]))
    for ln in sorted(g.grid, key=lambda ln: not ln["minor"]):  # the major lines over the minor ones
        sc, ax = scale(ln["axis"]), g.y_axis if ln["axis"] == "y" else g.x_axis
        if ln["axis"] == "x" and g.family in ("column", "grouped"):
            at = [] if ln["minor"] else [category_at(g, i) for i in range(len(g.categories))]
        elif ln["minor"]:
            n = minor_ticks(ax, sc)
            at = sc.ticks(1.0 if sc.log else sc.tick / n) if n else []
        else:
            at = axis_ticks(ax, sc)
        p.setPen(_pen(ln["color"], ln["width"], ln["style"]))
        for v in at:
            p.drawLine(*across(ln["axis"], sc(v)))
    for ln in g.lines:
        sc = scale(ln["axis"])
        lo, hi = sorted((sc.p0, sc.p1)) if ln["axis"] == "y" or g.family not in ("column", "grouped") else \
            ((top, bottom) if lay.horizontal else (left, right))
        at = sc(ln["at"])
        if not lo - 0.5 <= at <= hi + 0.5:
            continue
        a, b = across(ln["axis"], at)
        if ln["width"] > 0:
            p.setPen(_pen(ln["color"], ln["width"], ln["style"]))
            p.drawLine(a, b)
        if ln.get("text"):
            f = _sfont(g, ln["text_style"], st.tick_label_size, False)
            m = _metrics(f)
            set_font(p, f)
            p.setPen(_qcolor(ln["text_style"].color))
            if ln["axis"] == upright:
                draw_text(p, at - text_width(m, ln["text"]) / 2, top - LINE_TEXT_GAP - m.descent(), ln["text"])
            else:
                draw_text(p, right + LINE_TEXT_GAP, at + m.capHeight() / 2, ln["text"])


PANEL_GAP = 6.0  # plot top -> the panel labels' line box
EST_TITLE_GAP = 12.0  # right tick labels -> the right title's line box (Prism PDF)
EST_MEAN_BAR = 31.66 / 43.17  # mean-difference bar width, in category pitches (Prism PDF)
EST_CAP = 15.83 / 43.17  # its confidence interval's caps


def _draw_right_axis(p, g: Graph, lay: Layout, st: Style, pen, title: str, title_style, label_style) -> None:
    """The right Y axis's ticks, labels and title (the axis line is the caller's)."""
    from PySide6.QtCore import QPointF

    _left, top, right, bottom = lay.plot
    lab_f = _sfont(g, label_style, st.tick_label_size, True)
    m = _metrics(lab_f)
    set_font(p, lab_f)
    for y, txt in lay.right_ticks:
        p.setPen(pen)
        if g.right_axis is None or g.right_axis.ticks:
            p.drawLine(QPointF(right - st.axis_width / 2, y), QPointF(right + st.tick_length, y))
        p.setPen(_qcolor(label_style.color))
        if g.right_axis is not None and g.right_axis.label_angle == 90:
            p.save()
            p.translate(right + st.tick_length + st.y_label_gap + m.ascent(), y + text_width(m, txt) / 2)
            p.rotate(-90)
            draw_text(p, 0, 0, txt)
            p.restore()
            continue
        draw_text(p, right + st.tick_length + st.y_label_gap, y + m.capHeight() / 2, txt)
    tf = _sfont(g, title_style, st.axis_title_size, True)
    tm = _metrics(tf)
    set_font(p, tf)
    p.setPen(_qcolor(title_style.color))
    if g.right_axis is not None and g.right_axis.title_angle == 0 and g.right_axis.title_pos is not None:
        cy = top + g.right_axis.title_pos[1]
        draw_text(p, lay.right_title_left, cy + (tm.ascent() - tm.descent()) / 2, title, TRACK_TEXT)
        return
    if g.right_axis is not None and g.right_axis.title_angle == 90:  # turned by hand: reads bottom up
        p.save()
        p.translate(lay.right_title_left + tm.ascent(), (top + bottom) / 2 + text_width(tm, title, TRACK_TEXT) / 2)
        p.rotate(-90)
        draw_text(p, 0, 0, title, TRACK_TEXT)
        p.restore()
        return
    p.save()  # reads top to bottom
    p.translate(lay.right_title_left + tm.descent(), (top + bottom) / 2 - text_width(tm, title, TRACK_TEXT) / 2)
    p.rotate(90)
    draw_text(p, 0, 0, title, TRACK_TEXT)
    p.restore()


def _draw_estimation(p, g: Graph, lay: Layout, st: Style) -> None:
    """The parts of an estimation plot (measured on Prism's PDF of a paired
    t test's plot): a frame line on top, a divider between the groups and the
    difference, the right axis (zero at group A's mean, same scale) with its
    ticks, labels and title, dotted lines at both groups' means across the
    plot; the groups' values (paired: each subject's two values joined); the
    differences, their mean as a bar and its confidence interval."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPen

    e = g.estimation
    left, top, right, bottom = lay.plot
    black = _qcolor((0, 0, 0, 255))
    pen = QPen(black, st.axis_width)
    pen.setCapStyle(Qt.FlatCap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    hw = st.axis_width / 2
    p.drawLine(QPointF(left - hw, top), QPointF(right + hw, top))
    p.drawLine(QPointF(right, top), QPointF(right, bottom + hw))
    div = lay.x(1.5)
    p.drawLine(QPointF(div, top), QPointF(div, bottom))
    _draw_right_axis(p, g, lay, st, pen, e["right_title"], e.get("right_style") or g.y_axis.title_style,
                     g.y_axis.label_style)
    dots = QPen(black, st.axis_width)
    dots.setCapStyle(Qt.RoundCap)
    dots.setDashPattern([0.01, 1.6])  # round dots (pattern in pen widths)
    p.setPen(dots)
    for v in (e["mean_a"], e["mean_b"]):
        p.drawLine(QPointF(left + hw, lay.y(v)), QPointF(right - hw, lay.y(v)))
    color = _qcolor(e["color"])
    size, shape = e["symbol_size"], e.get("symbol", "circle")
    line = QPen(color, e["line_width"])
    line.setCapStyle(Qt.FlatCap)
    x0, x1, x2 = lay.x(0), lay.x(1), lay.x(2)

    def dot(x, y):
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        _symbol(p, shape, x, y, size)

    if e["paired"]:
        for a, b in e["pairs"]:
            p.setPen(line)
            p.drawLine(QPointF(x0, lay.y(a)), QPointF(x1, lay.y(b)))
        for a, b in e["pairs"]:
            dot(x0, lay.y(a))
            dot(x1, lay.y(b))
    else:
        unit = abs(lay.x(1) - lay.x(0))
        for xc, vals, mean_ in ((x0, e["a"], e["mean_a"]), (x1, e["b"], e["mean_b"])):
            for slot, v in zip(spread([lay.y(v) for v in vals], size, lay.plot[3]), vals, strict=False):
                dot(xc + slot * size * 1.36, lay.y(v))  # slots one symbol and a gap apart
            p.setPen(line)
            p.drawLine(QPointF(xc - unit * EST_MEAN_BAR / 2, lay.y(mean_)), QPointF(xc + unit * EST_MEAN_BAR / 2, lay.y(mean_)))
    unit = abs(lay.x(1) - lay.x(0))
    ma = e["mean_a"]
    for d in e["diffs"]:
        dot(x2, lay.y(ma + d))
    p.setPen(pen)
    p.drawLine(QPointF(x2 - unit * EST_MEAN_BAR / 2, lay.y(ma + e["mean"])),
               QPointF(x2 + unit * EST_MEAN_BAR / 2, lay.y(ma + e["mean"])))
    ci = QPen(black, 1.0)
    ci.setCapStyle(Qt.FlatCap)
    p.setPen(ci)
    lo, hi = lay.y(ma + e["lo"]), lay.y(ma + e["hi"])
    p.drawLine(QPointF(x2, lo), QPointF(x2, hi))
    for y in (lo, hi):
        p.drawLine(QPointF(x2 - unit * EST_CAP / 2, y), QPointF(x2 + unit * EST_CAP / 2, y))
    if not e["paired"]:
        dot(x2, lay.y(ma + e["mean"]))


BRACKET_LEG = 4.0  # pt: the bracket's ends reach down this far
BRACKET_PEN = 1.0
BRACKET_GAP = 2.0  # pt between the bracket and its label's baseline


def bracket_points(g: Graph, lay: Layout, j: int) -> list[tuple[float, float]]:
    """A significance bracket's line, page points: its first leg's tip, its two ends, the second leg's tip. On a
    graph on its side it runs down the categories, the legs towards the data on the left; its ends are then
    stretched up and down the page."""
    b = g.significance[j]
    bx, by = _off(g, f"bracket.{j}")
    ll, lr = max(0.0, BRACKET_LEG + b.get("ll", 0.0)), max(0.0, BRACKET_LEG + b.get("lr", 0.0))
    if lay.horizontal:
        x, y1, y2 = lay.x(b["y"]) + bx, lay.y(b["x1"]) + by + b.get("dl", 0.0), lay.y(b["x2"]) + by + b.get("dr", 0.0)
        return [(x - ll, y1), (x, y1), (x, y2), (x - lr, y2)]
    y, x1, x2 = lay.y(b["y"]) + by, lay.x(b["x1"]) + bx + b.get("dl", 0.0), lay.x(b["x2"]) + bx + b.get("dr", 0.0)
    return [(x1, y + ll), (x1, y), (x2, y), (x2, y + lr)]


def _draw_significance(p, g: Graph, lay: Layout, st: Style) -> None:
    """Significance brackets (data units) with their labels centred above."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPainterPath, QPen

    if not g.significance:
        return
    pen = QPen(_qcolor((0, 0, 0, 255)), BRACKET_PEN)
    pen.setCapStyle(Qt.FlatCap)
    pen.setJoinStyle(Qt.MiterJoin)
    ts = g.sig_style or g.legend_style
    f = _sfont(g, ts, st.legend_size, False)
    m = _metrics(f)
    for j, b in enumerate(g.significance):
        if b.get("hidden"):
            continue
        pts = bracket_points(g, lay, j)
        (x1, y), (x2, _y) = pts[1:3]
        path = QPainterPath(QPointF(*pts[0]))
        for q in pts[1:]:
            path.lineTo(*q)
        bpen = QPen(pen)
        if b.get("color") is not None:
            bpen.setColor(_qcolor(b["color"]))
        if b.get("width"):
            bpen.setWidthF(float(b["width"]))
        p.setPen(bpen)
        p.setBrush(Qt.NoBrush)
        if not b.get("letters"):
            p.drawPath(path)
        own = b.get("style")
        bf, bm = (_sfont(g, own, st.legend_size, False), None) if own is not None else (f, m)
        label = label_text(b["label"])
        bf = label_font(bf, label)
        bm = _metrics(bf) if bm is None or bf is not f else bm
        set_font(p, bf)
        p.setPen(_qcolor((own or ts).color))
        dx, dy = _off(g, f"sig.{j}")
        draw_text(p, (x1 + x2) / 2 - text_width(bm, label) / 2 + dx, y - _label_gap(b, label) + dy, label)


def _draw_picture(p, a: dict, left: float, top: float) -> None:
    """A picture placed on the graph: as large as its frame holds, from the frame's top left."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QImage

    x0, y0, x1, y1 = a["box"]
    img = QImage.fromData(a["data"])
    if img.isNull():
        from . import metafile

        r = QRectF(left + x0, top + y0, x1 - x0, y1 - y0)
        if not metafile.draw(p, a["data"], (r.left(), r.top(), r.right(), r.bottom())) and a.get("note"):
            p.setPen(_pen((140, 140, 140, 255), 0.72, "dash"))
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)
            f = _font("Arial", 9.0)
            set_font(p, f)
            m = _metrics(f)
            draw_text(p, r.center().x() - text_width(m, a["note"]) / 2, r.center().y() + m.capHeight() / 2, a["note"])
    else:
        k = min((x1 - x0) / img.width(), (y1 - y0) / img.height())
        p.drawImage(QRectF(left + x0, top + y0, img.width() * k, img.height() * k), img)
    if a.get("border"):
        p.setPen(_pen(a["border"][1], a["border"][0]))
        p.setBrush(Qt.NoBrush)
        p.drawRect(QRectF(left + x0, top + y0, x1 - x0, y1 - y0))


def _draw_annotations(p, g: Graph, lay: Layout, st: Style) -> None:
    """Brackets (one path through their points) and free texts (centred on
    their box, line box from its top), as placed in Prism."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPainterPath

    left, top = lay.plot[0], lay.plot[1]
    for a in g.annotations:
        if a["kind"] == "picture":
            _draw_picture(p, a, left, top)
        elif a["kind"] == "shape":  # a rectangle or ellipse placed in Prism
            _draw_shapes(p, [a["shape"]], lay)
        elif a["kind"] == "bracket" and a.get("arrow") and len(a["points"]) == 2:  # an arrow placed in Prism
            (xa, ya), (xb, yb) = a["points"]
            _draw_shapes(p, [{"kind": "ibeam" if a.get("bars") else "arrow2" if a.get("both") else "arrow", "x1": xa, "y1": ya, "x2": xb, "y2": yb,
                              "cap": PRISM_CAP, "color": a["color"], "width": a["width"], "dash": a.get("dash", False)}], lay)
        elif a["kind"] == "bracket" and len(a["points"]) >= 2:
            path = QPainterPath()
            for k, (x, y) in enumerate(a["points"]):
                path.moveTo(left + x, top + y) if k == 0 else path.lineTo(left + x, top + y)
            pen = _pen(a["color"], a["width"], "dash" if a.get("dash") else "solid")
            pen.setJoinStyle(Qt.MiterJoin)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        elif a["kind"] == "text" and a["text"]:
            ts = a["style"]
            f = _sfont(g, ts, st.legend_size, False)
            m = _metrics(f)
            if a.get("frame"):  # a text box's border, placed in Prism
                _, w, h = _text_lines(m, a["text"])
                _draw_shapes(p, [{"kind": "rect", "x1": a["cx"] - w / 2 - NOTE_PAD, "y1": a["top"] - NOTE_PAD,
                                  "x2": a["cx"] + w / 2 + NOTE_PAD, "y2": a["top"] + h + NOTE_PAD,
                                  "width": a["frame"][0], "color": a["frame"][1]}], lay)
            f = label_font(f, a["text"])
            mw = _metrics(f)
            set_font(p, f)
            p.setPen(_qcolor(ts.color))
            lines, wide, h = _text_lines(m, a["text"])
            turned = bool(a.get("angle"))
            if turned:  # about its middle
                p.save()
                p.translate(left + a["cx"], top + a.get("cy", a["top"] + h / 2))
                p.rotate(-a["angle"])
            x, y = (0.0, -h / 2) if turned else (left + a["cx"], top + a["top"])
            how = getattr(ts, "align", None) or ("center" if a.get("left") is None else "left")
            middle = x if turned or a.get("left") is None else left + a["left"] + wide / 2
            for line in lines:  # each line centred, or from the text's left (to its right)
                up, down = _line_box(mw, line)
                w = text_width(mw, line, TRACK_TEXT)
                at = middle - w / 2 if how == "center" else middle - wide / 2 if how == "left" else middle + wide / 2 - w
                draw_text(p, at, y + up, line, TRACK_TEXT)
                y += (up + down + m.leading()) * _spacing(m)
            if turned:
                p.restore()


LABEL_SPACE = 4.0  # pt between two numbers along the bottom where some are left out
OUTSIDE = 0.5  # pt past an axis's end from which a value is off the graph


def _on_plot(lay: Layout, x: float, y: float) -> bool:
    """Whether a symbol at this place is drawn: Prism leaves out the ones whose value is outside the axes."""
    left, top, right, bottom = lay.plot
    return left - OUTSIDE <= x <= right + OUTSIDE and top - OUTSIDE <= y <= bottom + OUTSIDE


def _cut(lay: Layout, s: Series, numeric_x: bool, columns: bool = False):
    """Where a data set's bars, boxes, lines and error bars end: the axis ends its values pass (Prism cuts them
    there, without an end line). None: all its values are within the axes."""
    from PySide6.QtCore import QRectF

    left, top, right, bottom = lay.plot
    value, lo, hi = (lay.x, left, right) if lay.horizontal else (lay.y, top, bottom)
    ends = [v for vs in (s.ys, s.err_lo, s.err_hi, s.base or ()) for v in vs if v is not None]
    ends += [b[k] for b in s.box or () if b for k in ("lo", "hi") if b.get(k) is not None]
    ends += [v for b in s.box or () if b and b.get("kde") for v in (b["kde"][0][0], b["kde"][-1][0])]  # a violin's tails
    if columns and s.kind == "bar":
        ends.append(value.foot(True))  # above a log axis that ends below 1
    at = [value(v) for v in ends if math.isfinite(v)]
    far = 1e4  # past any graph: this side is not cut
    a, b = (min(at, default=lo) < lo - OUTSIDE, max(at, default=hi) > hi + OUTSIDE)
    xs = [lay.x(x) for x in s.xs if x is not None] if numeric_x else []
    c, d = (min(xs, default=left) < left - OUTSIDE, max(xs, default=right) > right + OUTSIDE)
    if not (a or b or c or d):
        return None
    box = [left if c else -far, top - far, right if d else far, bottom + far]
    for k, on, edge in ((0, a, lo), (2, b, hi)) if lay.horizontal else ((1, a, lo), (3, b, hi)):
        if on:
            box[k] = edge
    return QRectF(box[0], box[1], box[2] - box[0], box[3] - box[1])


@contextlib.contextmanager
def _within(p, cut):
    """Painting cut off at the rectangle `cut` (None: not)."""
    from PySide6.QtCore import Qt

    if cut is None:
        yield
        return
    p.save()
    p.setClipRect(cut, Qt.IntersectClip)
    try:
        yield
    finally:
        p.restore()


def _bar_line(p, g: Graph, s: Series, lay: Layout, pen) -> None:
    """The line bars start at, over the whole axis, unless that is the axis's own end (Prism: E-zero-line)."""
    from PySide6.QtCore import QPointF

    value = lay.x if lay.horizontal else lay.y
    v = value.foot(g.family == "column")
    if s.kind != "bar" or abs(value(v) - value(value.lo)) < 0.05 or v > value.hi or g.estimation is not None:
        return
    left, top, right, bottom = lay.plot
    at = value(v)
    p.setPen(pen)
    p.drawLine(QPointF(at, bottom), QPointF(at, top)) if lay.horizontal else \
        p.drawLine(QPointF(left, at), QPointF(right, at))


def _draw_bars(p, s: Series, lay: Layout, st: Style, family: str = "column") -> None:
    with _within(p, _cut(lay, s, False, family == "column")):
        _paint_bars(p, s, lay, st, family)


def _unit(lay: Layout, s: Series) -> float:
    """What a data set's widths are counted in: one unit of X, in points. On an axis where that changes from place
    to place (log, probability), the closest two of its X values keep the share of their distance they have on a
    linear one."""
    if not lay.x.log and not isinstance(lay.x, ProbabilityScale):
        return abs(lay.x(1.0) - lay.x(0.0))
    every = sorted({x for x in s.xs if x is not None})
    xs = [x for x in every if x > 0]
    if len(xs) < 2:
        return (lay.plot[2] - lay.plot[0]) / 4
    return min(abs(lay.x(b) - lay.x(a)) for a, b in itertools.pairwise(xs)) / \
        min(b - a for a, b in itertools.pairwise(every))  # (the widths are shares of this distance)


def _paint_bars(p, s: Series, lay: Layout, st: Style, family: str = "column") -> None:
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QPen

    unit = _unit(lay, s)
    numeric_x = family == "xy"
    y0 = lay.y(lay.y.foot(family == "column"))
    bw = st.bar_border if s.border_width is None else s.border_width
    pen = QPen(_qcolor(s.color), bw)
    pen.setJoinStyle(Qt.MiterJoin)
    zero = y0
    left, right = lay.plot[0] - OUTSIDE, lay.plot[2] + OUTSIDE
    for i, (x, y) in enumerate(zip(s.xs, s.ys, strict=False)):
        if y is None or numeric_x and (not left <= lay.x(x) <= right or lay.x.log and x <= 0):
            continue
        b = s.base[i] if s.base is not None and i < len(s.base) else None
        y0 = lay.y(b) if b is not None else zero
        half = _bar_half(s, unit, bw, family)
        # the border's outer edge sits at the value: the rectangle is inset by
        # half the border at the value end (verified)
        yv = lay.y(y) + (bw / 2 if lay.y(y) < y0 else -bw / 2)
        r = QRectF(lay.x(x) - half, min(y0, yv), 2 * half, abs(yv - y0))
        own = (s.bar_styles or {}).get(i) or {}  # this bar's own look (Format This Bar)
        fill = own.get("fill", s.fill)
        p.setPen(Qt.NoPen)
        p.setBrush(_qcolor(fill))
        p.drawRect(r)
        _hatch(p, r, own.get("pattern", s.pattern), own.get("pattern_color", s.pattern_color), fill)
        bwi = own.get("border_width", bw)
        if bwi > 0:
            bpen = QPen(_qcolor(own.get("border", s.color)), bwi)
            bpen.setJoinStyle(Qt.MiterJoin)
            p.setPen(bpen if own else pen)
            p.setBrush(Qt.NoBrush)
            p.drawRect(r)


def _bar_half(s: Series, unit: float, border: float, family: str) -> float:
    """Half the width of a bar's (a box's) rectangle: a data set's width counts the border's outer edges (Prism,
    E-widths; an XY graph's bars have the width of the rectangle)."""
    if family == "xy" and not s.width:
        return ONE_BAR / 2
    return max(s.width * unit - (0.0 if family == "xy" else border), 0.2) / 2


ONE_BAR = 16.0  # pt: the bars of an XY graph with one X value, which no step between values gives a width


def _cap(g: Graph, s: Series, unit: float, st: Style) -> float:
    """Half an error bar's cap: half as wide as its bar or its data set's place, else (means, XY) a fixed length."""
    if s.kind == "bar" and g.family == "xy" and not s.width:
        return st.bar_cap_fraction * ONE_BAR / 2
    if s.kind == "bar" or s.kind == "scatter" and g.family in ("column", "grouped"):
        return st.bar_cap_fraction * (s.width or st.mean_line_fraction) * unit / 2
    return st.xy_cap_width / 2


def _arrow_head(p, x0: float, y0: float, x1: float, y1: float, width: float, color,
                shape: tuple[float, float] | None = None) -> None:
    """A filled head whose tip is the line's end (Prism's vector plots)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPolygonF

    d = math.hypot(x1 - x0, y1 - y0)
    if d <= 0:
        return
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    size, w = shape or (ARROW_HEAD * width, ARROW_HEAD * width * 0.45)  # its length, half its width
    bx, by = x1 - ux * size, y1 - uy * size
    p.setPen(Qt.NoPen)
    p.setBrush(color)
    p.drawPolygon(QPolygonF([QPointF(x1, y1), QPointF(bx - uy * w, by + ux * w), QPointF(bx + uy * w, by - ux * w)]))


SPOKE_HEAD = (7.0, 3.5)  # the "small" arrow of a loadings plot (pt; E-mv-results)
ROW_NAME_GAP = 2.9  # the same for row titles beside a column scatter graph's points
LABEL_GAP = 2.0  # a symbol's edge -> its label (pt)
ARROW_HEAD = 5.5  # its length in line widths (the bundled vector plot)


def _draw_marks(p, g: Graph, s: Series, lay: Layout, st: Style) -> None:
    """Error bars, centre lines, then symbols."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPainterPath, QPen

    unit = _unit(lay, s)
    epen = QPen(_qcolor(s.error_color or s.color), s.error_width or st.error_width)
    pcol = _qcolor(s.point_color or s.color)
    epen.setCapStyle(Qt.RoundCap)
    cut = _cut(lay, s, g.family in ("xy", "survival"))
    if s.kind in BOX_KINDS:
        _draw_box(p, g, s, lay, st, cut)
        return
    if s.fill_area:
        pts = [(lay.x(x), lay.y(y)) for x, y in zip(s.xs, s.ys, strict=False)
               if y is not None and not (lay.x.log and x <= 0)]  # as its line
        if len(pts) > 1:
            base = lay.y(lay.y.foot(g.family == "column"))
            area = QPainterPath(QPointF(pts[0][0], base))
            for xx, yy in pts:
                area.lineTo(xx, yy)
            area.lineTo(pts[-1][0], base)
            area.closeSubpath()
            p.setPen(Qt.NoPen)
            p.setBrush(_qcolor(s.fill))  # opaque, as Prism's default; a translucent fill keeps its alpha
            with _within(p, cut):
                p.drawPath(area)
                _hatch(p, area.boundingRect(), s.pattern, s.pattern_color, s.fill, area)
    if s.closed:  # an outline of its own (a confidence ellipse)
        path = QPainterPath()
        for k, (x, y) in enumerate(zip(s.xs, s.ys, strict=True)):
            path.moveTo(lay.x(x), lay.y(y)) if k == 0 else path.lineTo(lay.x(x), lay.y(y))
        path.closeSubpath()
        p.save()
        p.setClipRect(lay.plot[0], lay.plot[1], lay.plot[2] - lay.plot[0], lay.plot[3] - lay.plot[1])
        p.setPen(QPen(_qcolor(s.line_color or s.color), s.line_width))
        p.setBrush(_qcolor(s.fill))
        p.drawPath(path)
        p.restore()
        return
    if s.spokes:
        x0, y0 = lay.x(min(max(0.0, lay.x.lo), lay.x.hi)), lay.y(min(max(0.0, lay.y.lo), lay.y.hi))
        color = _qcolor(s.line_color or s.color)
        for x, y in zip(s.xs, s.ys, strict=False):
            if y is None:
                continue
            p.setPen(QPen(color, s.line_width))
            p.drawLine(QPointF(x0, y0), QPointF(lay.x(x), lay.y(y)))
            if s.spokes == "arrow":
                _arrow_head(p, x0, y0, lay.x(x), lay.y(y), s.line_width, color, SPOKE_HEAD)
    if s.connect:
        from .curves import clipped

        path = QPainterPath()
        pts = [(lay.x(x), lay.y(y)) for x, y in zip(s.xs, s.ys, strict=False)
               if y is not None and not (lay.x.log and x <= 0)]  # no place on a log axis: no line to it (Prism)
        left, top, right, bottom = lay.plot  # a curve that leaves the axes' range ends there, with a round end (Prism)
        boxes = [(left, top, right, bottom)]
        if isinstance(lay.x, SegmentedScale):  # nothing is drawn across the break
            boxes = [(min(sc.p0, sc.p1), top, max(sc.p0, sc.p1), bottom) for sc in lay.x.parts]
        for part in clipped(pts, boxes):
            path.moveTo(*part[0])
            for xy in part[1:]:
                path.lineTo(*xy)
        pen = _pen(s.line_color or s.color, s.line_width, "dash") if s.dash else QPen(_qcolor(s.line_color or s.color), s.line_width)
        if not s.dash:
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        if s.arrow and len(pts) > 1:
            _arrow_head(p, *pts[-2], *pts[-1], s.line_width, _qcolor(s.line_color or s.color))
    if s.kind == "line":
        return
    named: list[tuple[float, float, str]] = []
    if s.kind == "steps":
        path = QPainterPath()
        for k, (x, y) in enumerate(zip(s.xs, s.ys, strict=True)):
            path.moveTo(lay.x(x), lay.y(y)) if k == 0 else path.lineTo(lay.x(x), lay.y(y))
        sp = QPen(_qcolor(s.color), s.step_width or st.error_width)
        sp.setCapStyle(Qt.FlatCap)
        sp.setJoinStyle(Qt.MiterJoin)
        if s.dash:
            sp.setStyle(Qt.DotLine)
        p.setBrush(Qt.NoBrush)
        if s.band is not None:  # the confidence limits, as staircases
            from PySide6.QtGui import QPolygonF

            p.setPen(_pen(s.color, st.error_width, "dash"))
            with _within(p, cut):
                for side in ("lo", "hi"):
                    p.drawPolyline(QPolygonF([QPointF(lay.x(x), lay.y(y))
                                              for x, y in zip(s.band["xs"], s.band[side], strict=True)]))
        p.setPen(sp)
        with _within(p, cut):
            p.drawPath(path)
        if s.sizes is None:
            for x, y in s.marks:
                if _on_plot(lay, lay.x(x), lay.y(y)):
                    _censor(p, s, lay.x(x), lay.y(y), st)
        else:  # a symbol at each step (where the curve lands) and at each censored subject (Prism, E-types)
            _symbol_pen(p, s)
            p.setBrush(_qcolor(s.point_color or s.color))
            for k, (x, y) in enumerate(zip(s.xs, s.ys, strict=True)):
                if k and s.xs[k - 1] == x and y is not None and _on_plot(lay, lay.x(x), lay.y(y)):
                    _symbol(p, s.symbol, lay.x(x), lay.y(y), s.symbol_size)
            for x, y in s.marks:
                if _on_plot(lay, lay.x(x), lay.y(y)):
                    _symbol(p, s.symbol, lay.x(x), lay.y(y), s.symbol_size)
        return
    if (s.kind == "points" and not s.points and s.sizes is None and s.symbol == "circle" and not s.point_styles
            and not any(v is not None for v in s.err_lo) and not any(v is not None for v in s.err_hi)):
        # Keep exactly the same QPainter primitives and order, including alpha blending.
        _symbol_pen(p, s)
        p.setBrush(pcol)
        radius = s.symbol_size / 2
        for x, y in zip(s.xs, s.ys, strict=False):
            if y is not None and _on_plot(lay, xx := lay.x(x), yy := lay.y(y)):
                p.drawEllipse(QPointF(xx, yy), radius, radius)
        return
    step = point_step(g, s, unit, lay.y, foot=lay.plot[3])
    for i, x in enumerate(s.xs):
        y = s.ys[i] if i < len(s.ys) else None
        xx = lay.x(x)
        lo = s.err_lo[i] if i < len(s.err_lo) else None
        hi = s.err_hi[i] if i < len(s.err_hi) else None
        cap = _cap(g, s, unit, st)
        p.setPen(epen)
        p.setBrush(Qt.NoBrush)
        ends = [e for e in (lo, hi) if e is not None]
        if ends and y is not None:  # one path per error bar, as Prism writes it
            path = QPainterPath()
            top, bot = max(ends + [y]), min(ends + [y])
            path.moveTo(xx, lay.y(bot))
            path.lineTo(xx, lay.y(top))
            for e in ends:
                path.moveTo(xx - cap, lay.y(e))
                path.lineTo(xx + cap, lay.y(e))
            with _within(p, cut):
                p.drawPath(path)
        if s.kind == "scatter" and y is not None and not s.connect:  # connected: a line through the centres
            mpen = QPen(_qcolor(s.color), st.axis_width)
            mpen.setCapStyle(Qt.FlatCap)
            p.setPen(mpen)
            half = (s.width or st.mean_line_fraction) * unit / 2
            if _on_plot(lay, xx, lay.y(y)):
                p.drawLine(QPointF(xx - half, lay.y(y)), QPointF(xx + half, lay.y(y)))
        if i < len(s.points) and s.points[i]:
            ys = [lay.y(v) for v in s.points[i]]
            _symbol_pen(p, s)
            p.setBrush(pcol)
            for j, (yy, o) in enumerate(zip(ys, spread(ys, s.symbol_size, lay.plot[3]), strict=True)):
                if not _on_plot(lay, xx, yy):
                    continue
                own = (s.point_styles or {}).get((i, j))
                if own:
                    p.setBrush(_qcolor(own.get("color") or s.point_color or s.color))
                    p.setPen(Qt.NoPen) if not own.get("border", True) else None
                _symbol(p, own.get("symbol", s.symbol) if own else s.symbol, xx + o * step, yy, s.symbol_size)
                if own:
                    _symbol_pen(p, s)
                    p.setBrush(pcol)
                if s.kind == "scatter" and s.labels and i == 0 and j < len(s.labels) and s.labels[j]:
                    named.append((xx + o * step, yy, s.labels[j]))
        if s.kind == "points" and y is not None and _on_plot(lay, xx, lay.y(y)):
            _symbol_pen(p, s)
            p.setBrush(pcol)
            size = s.sizes[i] if s.sizes is not None and i < len(s.sizes) else s.symbol_size
            own = (s.point_styles or {}).get((i, 0)) or {}
            if own.get("color"):
                p.setBrush(_qcolor(own["color"]))
            if not own.get("border", True):
                p.setPen(Qt.NoPen)
            _symbol(p, own.get("symbol", s.symbol), xx, lay.y(y), size)
    if named:  # row titles beside the values (a column scatter graph)
        lf = _font(g.font, s.label_size, False)
        set_font(p, lf)
        p.setPen(_qcolor((0, 0, 0, 255)))
        for at, yy, text in named:
            draw_text(p, at + s.symbol_size / 2 + ROW_NAME_GAP, yy + _metrics(lf).capHeight() / 2, text)
    elif s.labels and s.kind != "scatter":  # over all the symbols
        lf = _font(g.font, s.label_size, False)
        m = _metrics(lf)
        set_font(p, lf)
        p.setPen(_qcolor((0, 0, 0, 255)))
        for i, (x, y) in enumerate(zip(s.xs, s.ys, strict=False)):
            if y is not None and i < len(s.labels) and s.labels[i] and _on_plot(lay, lay.x(x), lay.y(y)):
                size = s.sizes[i] if s.sizes is not None and i < len(s.sizes) else s.symbol_size
                draw_text(p, lay.x(x) + size / 2 + LABEL_GAP, lay.y(y) + m.capHeight() / 2, s.labels[i])


BOX_KINDS = ("box", "violin", "floating")
BOX_MIN_N = 4  # fewer values: Prism draws the median and the whiskers' caps, no box (E-compare probe 16)
BOX_BORDER = 1.44  # boxes, violins and floating bars, when no width is stored (E-widths)
VIOLIN_LINES = 0.72  # a violin's quartile lines, and a column graph's its median line (pt)
VIOLIN_MEDIAN = 1.44  # a grouped graph's median line


def _draw_box(p, g: Graph, s: Series, lay: Layout, st: Style, cut=None) -> None:
    """Box and whiskers (box q1..q3, a line at the median, whiskers to lo/hi
    with caps, the values beyond them as symbols), violins (the values'
    density, mirrored, with lines at the quartiles and the median) and floating
    bars (lo..hi with a line at the median or mean)."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPen

    unit = abs(lay.x(1.0) - lay.x(0.0))
    wide, half = s.width * unit / 2, _bar_half(s, unit, box_border(s), g.family)
    pen = QPen(_qcolor(s.color), box_border(s))
    pen.setJoinStyle(Qt.MiterJoin)
    pen.setCapStyle(Qt.FlatCap)
    for i, x in enumerate(s.xs):
        b = s.box[i] if s.box is not None and i < len(s.box) else None
        if not b:
            continue
        xx = lay.x(x)
        if s.kind == "violin" and not b.get("kde"):  # fewer than two values: no density to draw
            continue
        if s.kind == "violin":
            with _within(p, cut):
                _violin(p, g, s, b, pen, half, xx, lay.y, False)
            continue
        with _within(p, cut):
            _box(p, s, b, pen, half, wide, xx, lay.y, False)
        out = s.points[i] if s.kind == "box" and b.get("n", BOX_MIN_N) >= BOX_MIN_N and i < len(s.points) else []
        if out:
            _symbol_pen(p, s)
            p.setBrush(_qcolor(s.point_color or s.color))
            ys = [lay.y(v) for v in out]
            step = point_step(g, s, unit, lay.y, s.symbol_size, lay.plot[3])
            for yy, o in zip(ys, spread(ys, s.symbol_size, lay.plot[3]), strict=True):
                if _on_plot(lay, xx, yy):
                    _symbol(p, s.symbol, xx + o * step, yy, s.symbol_size)


def border_width(s: Series, st: Style = DEFAULT) -> float:
    """The line width drawn around a data set's bars, boxes or violins."""
    return box_border(s) if s.kind in BOX_KINDS else st.bar_border if s.border_width is None else s.border_width


def error_width(s: Series, st: Style = DEFAULT) -> float:
    return s.error_width or st.error_width


def has_error_bars(s: Series) -> bool:
    """Whether a data set has error bars with a look of their own (a box's whiskers are drawn as its border)."""
    return s.kind not in BOX_KINDS and any(e is not None for e in (*s.err_lo, *s.err_hi))


def line_look(s: Series, st: Style = DEFAULT) -> tuple[tuple[int, int, int, int], float]:
    """The colour and width of a data set's line, or staircase."""
    return (s.color, s.step_width or st.error_width) if s.kind == "steps" else (s.line_color or s.color, s.line_width)


def box_border(s: Series) -> float:
    """The line width of a box, a violin or a floating bar."""
    return BOX_BORDER if s.border_width is None else max(s.border_width, 0.5)


def _box(p, s: Series, b: dict, pen, half: float, wide: float, at: float, value, horizontal: bool) -> None:
    """One box with its whiskers, or a floating bar, at `at` (page units across the categories), its values placed by
    `value`. `half`: half the rectangle's width, `wide`: half the width with the border. The border lies inside the
    values and the width; the whiskers' caps are half as wide (E-widths)."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPen

    def pt(v: float, w: float) -> QPointF:
        return QPointF(v, at + w) if horizontal else QPointF(at + w, v)

    def across(v: float, w: float) -> None:
        p.drawLine(pt(value(v), -w), pt(value(v), w))

    lines = QPen(pen)
    lines.setCapStyle(Qt.RoundCap)
    centre = b.get("centre", "median")
    middle = (b["mean"] if centre == "mean" else b["med"]) if centre else None
    if s.kind == "box" and b.get("n", BOX_MIN_N) < BOX_MIN_N:  # too few values: no box (Prism)
        ends = ((b["lo"], b["med"]), (b["hi"], b["med"]))
        middle = b["med"]
    else:
        lo, hi = (b["lo"], b["hi"]) if s.kind == "floating" else (b["q1"], b["q3"])
        u, v = sorted((value(lo), value(hi)))
        inset = min(pen.widthF(), v - u) / 2
        r = QRectF(pt(u + inset, -half), pt(v - inset, half)).normalized()
        if s.pattern:  # under the border
            p.fillRect(r, _qcolor(s.fill))
            _hatch(p, r, s.pattern, s.pattern_color, s.fill)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush if s.pattern else _qcolor(s.fill))
        p.drawRect(r)
        ends = ((b["lo"], b["q1"]), (b["hi"], b["q3"])) if s.kind == "box" else ()
    p.setPen(lines)
    if middle is not None:
        across(middle, half)
    for end, edge in ends:
        p.drawLine(pt(value(edge), 0.0), pt(value(end), 0.0))
        across(end, wide / 2)


def _violin(p, g: Graph, s: Series, b: dict, pen, half: float, at: float, value, horizontal: bool) -> None:
    """One violin: the density mirrored about `at` (page units across the
    categories), its values placed by `value`; a heavy outline and thin
    lines at the quartiles and the median, as Prism draws them."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPainterPath, QPen

    def pt(v: float, w: float) -> QPointF:
        return QPointF(value(v), at - w) if horizontal else QPointF(at + w, value(v))

    peak = max(d for _, d in b["kde"]) or 1.0
    side = [(v, half * d / peak) for v, d in b["kde"]]
    path = QPainterPath(pt(*side[0]))
    for v, w in side[1:]:
        path.lineTo(pt(v, w))
    for v, w in reversed(side):
        path.lineTo(pt(v, -w))
    path.closeSubpath()
    outline = QPen(pen)  # Prism: a heavy outline, thin solid quartile and median lines (E-compare)
    outline.setJoinStyle(Qt.RoundJoin)
    if s.pattern:  # under the outline
        p.fillPath(path, _qcolor(s.fill))
        _hatch(p, path.boundingRect(), s.pattern, s.pattern_color, s.fill, path)
    p.setPen(outline)
    p.setBrush(Qt.NoBrush if s.pattern else _qcolor(s.fill))
    p.drawPath(path)
    thin = QPen(pen)
    thin.setCapStyle(Qt.RoundCap)
    for key in ("q1", "q3", "med"):
        if b.get(key) is None:
            continue
        thin.setWidthF(VIOLIN_MEDIAN if key == "med" and g.family == "grouped" else VIOLIN_LINES)
        p.setPen(thin)
        w = half * _kde_at(b["kde"], b[key]) / peak
        p.drawLine(pt(b[key], w), pt(b[key], -w))


def _kde_at(kde: list[tuple[float, float]], v: float) -> float:
    for (a, da), (b, db) in itertools.pairwise(kde):
        if min(a, b) <= v <= max(a, b):
            return da + (db - da) * ((v - a) / (b - a) if b != a else 0.0)
    return 0.0


def _censor(p, s: Series, x: float, y: float, st: Style) -> None:
    """Censor mark: a vertical tick rising from the curve (verified)."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPen

    pen = QPen(_qcolor(s.color), st.censor_width)
    pen.setCapStyle(Qt.FlatCap)
    p.setPen(pen)
    p.drawLine(QPointF(x, y), QPointF(x, y - st.censor_height))


# --------------------------------------------------------------- export
OVERFLOW_PAD = 2.0  # pt of room kept around objects beyond the graph's box


def overflow(g: Graph, lay: Layout, st: Style = DEFAULT) -> tuple[float, float, float, float]:
    """How far (pt: left, top, right, bottom; 0 when inside) the objects of
    the graph reach beyond its box (0, 0, lay.width, lay.height): drawn
    objects and their texts, objects and texts placed in Prism, and every
    text, wherever it was moved. Prism draws them all; so do the canvas and
    the exports (to_image / to_png / to_pdf / to_svg with them)."""
    left, top = lay.plot[0], lay.plot[1]
    xs, ys = [0.0, lay.width], [0.0, lay.height]
    for sh in g.shapes:
        if not sh:
            continue
        x0, y0, x1, y1 = shape_box(sh)
        w = float(sh.get("width") or 1.0) + 4.0  # the line and an arrow head
        xs += [left + x0 - w, left + x1 + w]
        ys += [top + y0 - w, top + y1 + w]
        if sh.get("label"):
            from .shape_kinds import label_anchor

            size = float(sh.get("label_size") or LABEL_SIZE)
            tw = 0.6 * size * len(str(sh["label"])) + 2
            x, y, side = label_anchor(sh)
            x0 = x - tw / 2 if side == "above" else (x if side == "right" else x - tw)
            xs += [left + x0, left + x0 + tw]
            ys += [top + y - 1.1 * size, top + y + 0.4 * size]
    for a in g.annotations:
        if a["kind"] == "bracket":
            for x, y in a["points"]:
                xs.append(left + x)
                ys.append(top + y)
        elif a["kind"] == "shape" and a.get("shape"):
            x0, y0, x1, y1 = shape_box(a["shape"])
            xs += [left + x0, left + x1]
            ys += [top + y0, top + y1]
    for t in text_items(g, lay, st):
        if t.text:
            xs += [t.rect[0], t.rect[2]]
            ys += [t.rect[1], t.rect[3]]
    if lay.label_angle:  # slanted labels end at their tick
        m = _metrics(_sfont(g, g.x_axis.label_style, st.tick_label_size, True))
        a = math.radians(lay.label_angle)
        if g.heatmap is not None:
            names = [(float(i), x) for i, x in enumerate(g.heatmap["cols"])]
        elif g.family in ("column", "grouped"):
            names = [(category_at(g, i), x) for i, x in enumerate(g.categories)]
        else:
            names = [(v, tick_label(g.x_axis, v, lay.x.tick)) for v in axis_ticks(g.x_axis, lay.x)]
        for at, name in names if g.x_axis.numbers else ():
            w = max(text_width(m, x) for x in _lines(name))
            xs.append(lay.x(at) + ROT_DX - w * math.cos(a) - m.ascent() * math.sin(a))
            ys.append(lay.x_label_baseline + w * math.sin(a) + m.descent())
    for j in range(len(g.significance)):
        b = object_box(g, lay, f"bracket.{j}")
        if b is not None:
            xs += [b[0], b[2]]
            ys += [b[1], b[3]]
    pad = OVERFLOW_PAD

    def out(v: float) -> float:
        return math.ceil(v + pad) if v > 0 else 0.0

    return out(-min(xs)), out(-min(ys)), out(max(xs) - lay.width), out(max(ys) - lay.height)


def to_image(g: Graph, k: float, st: Style = DEFAULT, lay: Layout | None = None,
             margins: tuple[float, float, float, float] | None = None, clear: bool = False):
    """The graph as a QImage, k pixels per point. Drawn on a 72-dpi device so
    fonts are in points, then scaled (the geometry the exports use; a screen
    painter would size text by the screen's dpi). margins (pt: left, top,
    right, bottom; see overflow): room around the graph's box, the graph
    drawn that far in from the image's top-left. clear: nothing behind the
    graph where it has no background of its own, instead of white paper."""
    from PySide6.QtGui import QColor, QImage, QPainter

    lay = lay or layout(g, st)
    ml, mt, mr, mb = margins or (0.0, 0.0, 0.0, 0.0)
    img = QImage(max(1, math.ceil((lay.width + ml + mr) * k)), max(1, math.ceil((lay.height + mt + mb) * k)),
                 QImage.Format_ARGB32)
    img.setDotsPerMeterX(round(72 / 0.0254))
    img.setDotsPerMeterY(round(72 / 0.0254))
    img.fill(QColor(255, 255, 255, 0 if clear else 255))
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    p.setRenderHint(QPainter.TextAntialiasing)
    p.scale(k, k)
    p.translate(ml, mt)
    draw(p, g, lay, st)
    p.end()
    return img


def to_png(g: Graph, path: str, dpi: float = 300, st: Style = DEFAULT, clear: bool = False) -> tuple[int, int]:
    lay = layout(g, st)
    img = to_image(g, dpi / 72, st, lay, overflow(g, lay, st), clear)
    img.setDotsPerMeterX(round(dpi / 0.0254))
    img.setDotsPerMeterY(round(dpi / 0.0254))
    if not img.save(path):
        raise OSError(f"cannot write {path}")
    return img.width(), img.height()


def painter(device, path: str):
    """A painter on the file `path`; OSError when it cannot be written (Qt only prints a warning and draws nothing)."""
    from PySide6.QtGui import QPainter

    p = QPainter(device)
    if not p.isActive():
        raise OSError(f"cannot write {path}")
    return p


def to_pdf(g: Graph, path: str, st: Style = DEFAULT) -> tuple[float, float]:
    from PySide6.QtCore import QMarginsF, QSizeF
    from PySide6.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter

    lay = layout(g, st)
    ml, mt, mr, mb = overflow(g, lay, st)  # objects beyond the graph's box are exported too
    W, H = lay.width + ml + mr, lay.height + mt + mb
    w = QPdfWriter(path)
    w.setResolution(72)
    w.setPageSize(QPageSize(QSizeF(W, H), QPageSize.Point))
    w.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Point)
    w.setCreator("Refract")
    p = painter(w, path)
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(ml, mt)
    draw(p, g, lay, st)
    p.end()
    return W, H


def svg_generator(path: str, w: float, h: float):
    """An SVG file of w x h pt to paint on. SVG 1.1: in SVG Tiny, Qt's default, whatever is clipped (hatches,
    boxes beyond a set axis range) would be drawn whole."""
    from PySide6.QtCore import QRectF, QSize
    from PySide6.QtSvg import QSvgGenerator

    full = getattr(getattr(QSvgGenerator, "SvgVersion", None), "Svg11", None)
    gen = QSvgGenerator() if full is None else QSvgGenerator(full)
    gen.setFileName(path)
    gen.setResolution(72)
    gen.setSize(QSize(math.ceil(w), math.ceil(h)))
    gen.setViewBox(QRectF(0, 0, w, h))
    return gen


def to_svg(g: Graph, path: str, st: Style = DEFAULT) -> tuple[float, float]:
    from PySide6.QtGui import QPainter

    lay = layout(g, st)
    ml, mt, mr, mb = overflow(g, lay, st)
    W, H = lay.width + ml + mr, lay.height + mt + mb
    gen = svg_generator(path, W, H)
    gen.setTitle(g.title or "graph")
    p = painter(gen, path)
    p.setRenderHint(QPainter.Antialiasing)
    p.translate(ml, mt)
    draw(p, g, lay, st)
    p.end()
    return W, H


# ------------------------------------------------------------- hit testing
HIT_SLOP = 6.0  # pt around lines and symbols that still count as a hit


def _seg_dist(x: float, y: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / (dx * dx + dy * dy))) if dx or dy else 0.0
    return math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))


def bracket_handles(g: Graph, lay: Layout, key: str) -> list[tuple[int, float, float]]:
    """A bracket's handles, page points: 1 / 2 its left / right end (wider, narrower), 3 / 4 the tips of
    its legs (longer, shorter): a significance bracket ("bracket.<j>"), one placed in Prism ("abr.<k>")."""
    kind, _, rest = key.partition(".")
    if not rest.isdigit():
        return []
    i = int(rest)
    if kind == "bracket" and i < len(g.significance) and not g.significance[i].get("hidden"):
        return [(n, *q) for n, q in zip((3, 1, 2, 4), bracket_points(g, lay, i), strict=True)]
    if kind == "abr" and i < len(g.annotations) and g.annotations[i]["kind"] == "bracket":
        pts = g.annotations[i]["points"]
        if len(pts) < 2:
            return []
        left, top = lay.plot[0], lay.plot[1]
        lo, hi = min(q[0] for q in pts), max(q[0] for q in pts)
        ys_lo = [q[1] for q in pts if abs(q[0] - lo) < 1e-6]
        ys_hi = [q[1] for q in pts if abs(q[0] - hi) < 1e-6]
        bar = [q[1] for q in pts[1:-1]] or [pts[0][1]]  # the bar: the inner points
        out = [(1, left + lo, top + min(ys_lo, key=lambda v: abs(v - bar[0]))),
               (2, left + hi, top + min(ys_hi, key=lambda v: abs(v - bar[-1])))]
        if len(pts) >= 3:
            out += [(3, left + pts[0][0], top + pts[0][1]), (4, left + pts[-1][0], top + pts[-1][1])]
        return out
    return []


def object_box(g: Graph, lay: Layout, key: str) -> tuple[float, float, float, float] | None:
    """Page box (x0, y0, x1, y1) of a graph object other than a text:
    "shape.<n>", "bracket.<j>", "set.<i>" (its bars or symbols)."""
    kind, _, rest = key.partition(".")
    if not rest.isdigit():
        return None
    i = int(rest)
    left, top = lay.plot[0], lay.plot[1]
    if kind == "shape" and i < len(g.shapes):
        x0, y0, x1, y1 = shape_box(g.shapes[i])
        return left + x0, top + y0, left + x1, top + y1
    if kind == "bracket" and i < len(g.significance) and not g.significance[i].get("hidden") \
            and not g.significance[i].get("letters"):
        xs, ys = zip(*bracket_points(g, lay, i), strict=True)
        return min(xs), min(ys), max(xs), max(ys)
    if kind == "abr" and i < len(g.annotations) and g.annotations[i]["kind"] == "bracket" and \
            len(g.annotations[i]["points"]) >= 2:
        pts = g.annotations[i]["points"]
        return (left + min(q[0] for q in pts), top + min(q[1] for q in pts), left + max(q[0] for q in pts),
                top + max(q[1] for q in pts))
    if kind == "set" and i < len(g.series) and g.family != "pie":
        s = g.series[i]
        marks = [m for x in g.series if x is s or x.part_of == i for m in _marks(lay_of(lay, x), x, g.family)]
        if marks:
            r = s.symbol_size / 2
            return (min(min(m[0], m[2]) for m in marks) - r, min(min(m[1], m[3]) for m in marks) - r,
                    max(max(m[0], m[2]) for m in marks) + r, max(max(m[1], m[3]) for m in marks) + r)
    return None


def _marks(lay: Layout, s: Series, family: str):
    """What a data set draws, as page boxes (x0, y0, x1, y1): its bars, boxes or violins (with a width), then its
    points and means (x0 == x1 and y0 == y1)."""
    def box(at: float, half: float, a: float, b: float) -> tuple[float, float, float, float]:
        c = along(at)
        return (value(a), c - half, value(b), c + half) if lay.horizontal else (c - half, value(a), c + half, value(b))

    value, along = (lay.x, lay.y) if lay.horizontal else (lay.y, lay.x)
    half = ONE_BAR / 2 if family == "xy" and s.kind == "bar" and not s.width else s.width * abs(along(1.0) - along(0.0)) / 2
    zero = value.foot(family == "column")
    for k, at in enumerate(s.xs):
        v = s.ys[k] if k < len(s.ys) else None
        b = s.box[k] if s.box is not None and k < len(s.box) else None
        if s.kind == "bar" and v is not None:
            base = s.base[k] if s.base is not None and k < len(s.base) else None
            yield box(at, half, zero if base is None else base, v)
        elif s.kind in BOX_KINDS and b:
            yield box(at, half, b["lo"], b["hi"])
        points = list(s.points[k]) if k < len(s.points) else []
        for w in ([v] if v is not None and s.kind != "bar" else []) + points:
            yield box(at, 0.0, w, w)


def _spread_reach(g: Graph, lay: Layout) -> float:
    """How far from its column's middle a point may be drawn (points side by side): half the way to the next column."""
    if g.family == "xy":
        return 0.0
    at = sorted({round(x, 6) for s in g.series for x in s.xs})
    scale = lay.y if lay.horizontal else lay.x
    return min((b - a for a, b in itertools.pairwise(at)), default=1.0) * abs(scale(1.0) - scale(0.0)) / 2


def _hits_primitive(sh: dict, x: float, y: float, left: float, top: float) -> bool:
    x1, y1, x2, y2 = (float(sh.get(k) or 0.0) for k in ("x1", "y1", "x2", "y2"))
    x1, x2, y1, y2 = left + x1, left + x2, top + y1, top + y2
    slop = max(HIT_SLOP, float(sh.get("width") or 1.0) / 2 + 2)
    kind = sh.get("kind")
    if kind in ("line", "arrow"):
        return _seg_dist(x, y, x1, y1, x2, y2) <= slop
    x0, xa = sorted((x1, x2))
    y0, ya = sorted((y1, y2))
    inside = x0 - slop <= x <= xa + slop and y0 - slop <= y <= ya + slop
    if kind == "ellipse" and inside:
        rx, ry = max((xa - x0) / 2, 1e-6), max((ya - y0) / 2, 1e-6)
        r = math.hypot((x - (x0 + xa) / 2) / rx, (y - (y0 + ya) / 2) / ry)
        return bool((r <= 1 and sh.get("fill") is not None) or abs(r - 1) * min(rx, ry) <= slop)
    return bool(inside and (sh.get("fill") is not None or
                            min(abs(x - x0), abs(x - xa), abs(y - y0), abs(y - ya)) <= slop))


def object_at(g: Graph, lay: Layout, x: float, y: float) -> str | None:
    """The graph object (not a text) at page point (x, y): a drawn object
    (the topmost), a significance bracket, or a data set's bars or symbols."""
    from .shape_kinds import primitives

    left, top = lay.plot[0], lay.plot[1]
    for n in range(len(g.shapes) - 1, -1, -1):
        if g.shapes[n] and any(_hits_primitive(pr, x, y, left, top) for pr in primitives(g.shapes[n])):
            return f"shape.{n}"
    for k, a in enumerate(g.annotations):  # brackets and arrows placed in Prism
        b = object_box(g, lay, f"abr.{k}")
        if b is not None and b[0] - HIT_SLOP <= x <= b[2] + HIT_SLOP and b[1] - HIT_SLOP <= y <= b[3] + HIT_SLOP and \
                any(_seg_dist(x, y, left + xa, top + ya, left + xb, top + yb) <= HIT_SLOP
                    for (xa, ya), (xb, yb) in zip(a["points"], a["points"][1:], strict=False)):
            return f"abr.{k}"
    for j in range(len(g.significance)):
        b = object_box(g, lay, f"bracket.{j}")
        below = HIT_SLOP if lay.horizontal else 1
        if b is not None and b[0] - HIT_SLOP <= x <= b[2] + HIT_SLOP and b[1] - HIT_SLOP <= y <= b[3] + below:
            return f"bracket.{j}"
    kind, i = hit(g, lay, x, y)
    if kind == "set" and i is not None and lay.plot[0] <= x <= lay.plot[2] and lay.plot[1] - HIT_SLOP <= y \
            <= lay.plot[3]:
        return f"set.{i}"
    return None


def hit(g: Graph, lay: Layout, x: float, y: float, st: Style = DEFAULT) -> tuple[str, int | None]:
    """What is at page point (x, y) (_hit); a replicate's own line is its data set's."""
    kind, i = _hit(g, lay, x, y, st)
    if kind == "set" and i is not None and g.series[i].part_of is not None:
        i = g.series[i].part_of
    return kind, i


def _hit(g: Graph, lay: Layout, x: float, y: float, st: Style) -> tuple[str, int | None]:
    """What is at page point (x, y): ("title", None), ("x", None), ("y", None),
    ("set", i) for a data set (its bars, symbols, line or legend entry), or
    ("graph", None) for anything else on the page."""
    if g.family == "pie" or g.heatmap is not None or g.waffle is not None or g.cluster is not None:
        return "graph", None
    left, top, right, bottom = lay.plot
    if g.title:
        big = _metrics(_sfont(g, g.title_style, st.title_size, True))
        w = text_width(big, g.title, TRACK_TEXT) / 2
        if abs(x - lay.title_cx) <= w + HIT_SLOP and lay.title_baseline - big.ascent() - HIT_SLOP <= y \
                <= lay.title_baseline + big.descent() + HIT_SLOP:
            return "title", None
    for i, entry in enumerate(lay.legend):  # legend entries: their symbol and text
        if entry is None:
            continue
        cx, cy, tx = entry
        if g.legend_turned:
            if i < len(g.series) and abs(x - cx) <= 9 and cy - (tx - cx) - 8 * max(1, len(g.series[i].title)) <= y <= cy + 10:
                return "set", i
            continue
        if i < len(g.series) and cx - 10 <= x <= tx + 8 * max(1, len(g.series[i].title)) and abs(y - cy) <= 9:
            return "set", i
    if left <= x <= right + HIT_SLOP and top - HIT_SLOP <= y <= bottom:
        best, dist, over = None, HIT_SLOP, None
        reach = _spread_reach(g, lay)
        for i, s in enumerate(g.series):
            marks = list(_marks(lay_of(lay, s), s, g.family))
            if s.kind == "line" or s.connect:  # its line, which lies under every symbol
                pts = [(m[0], m[1]) for m in marks if (m[0], m[1]) == (m[2], m[3])]
                d = min((_seg_dist(x, y, *a, *b) for a, b in itertools.pairwise(pts)), default=dist) + 1.0
                if d < dist:
                    best, dist = i, d
            for x0, y0, x1, y1 in marks if s.kind != "line" else ():
                if (x0, y0) == (x1, y1):
                    aside, d = abs(y - y0 if lay.horizontal else x - x0), math.hypot(x - x0, y - y0)
                    if HIT_SLOP < aside <= reach:  # points drawn side by side: anywhere in their column
                        d = abs(x - x0 if lay.horizontal else y - y0) + aside / (reach or 1.0)
                    if d <= max(dist, s.symbol_size / 2 + 2) and (best is None or d < dist):
                        best, dist = i, d
                    continue
                dx = max(min(x0, x1) - x, x - max(x0, x1), 0.0)
                dy = max(min(y0, y1) - y, y - max(y0, y1), 0.0)
                slop = (dy == 0 and dx <= HIT_SLOP) if lay.horizontal else (dx == 0 and dy <= HIT_SLOP)
                if slop and (over is None or (dx, dy) < over[1]):  # inside one, or just beyond its end
                    over = i, (dx, dy)
        if over is not None and (best is None or g.series[best].kind == "bar" or over[0] == best):
            return "set", over[0]
        if best is not None:
            return "set", best
        return "graph", None
    if x < left and top - HIT_SLOP <= y <= bottom + HIT_SLOP:
        return "x" if lay.horizontal else "y", None
    if y > bottom and left - HIT_SLOP <= x <= right + HIT_SLOP:
        return "y" if lay.horizontal else "x", None
    return "graph", None


# ------------------------------------------------------------- heat maps
COLORMAPS = {  # stops, low to high (the viridis family's are samples of the open colour maps)
    "viridis": ["#440154", "#414487", "#2a788e", "#22a884", "#7ad151", "#fde725"],
    "magma": ["#000004", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"],
    "inferno": ["#000004", "#420a68", "#932667", "#dd513a", "#fca50a", "#fcffa4"],
    "plasma": ["#0d0887", "#6a00a8", "#b12a90", "#e16462", "#fca636", "#f0f921"],
    "grays": ["#000000", "#ffffff"],
    "blues": ["#f7fbff", "#9ecae1", "#2171b5", "#08306b"],
    "greenred": ["#1a9850", "#0b3d1f", "#000000", "#5c0f0f", "#d73027"],
    "rainbow": ["#ff00ff", "#0000ff", "#00ffff", "#00ff00", "#ffff00", "#ff0000"],  # Prism's (E-heat-colours)
    "rainbow_r": ["#ff0000", "#ffff00", "#00ff00", "#00ffff", "#0000ff", "#ff00ff"],
}
HEAT_BAR = (20.0, 18.0)  # colour bar width, gap from the cells
# Prism's MV legends (E-mv, its own bubble graphs measured at 300 dpi): titles 8.7 pt above the plot's
# top, left-aligned; a sizes legend in the next column, 18 pt after the colour bar's (its title or
# labels, whichever is wider), its symbols 7.6 pt in from the title's left, rows 18.5 pt apart, the
# first 8.7 pt below the plot's top, texts 4.5 pt after the largest symbol
MV_TITLE_UP, MV_GAP, MV_SIZE_IN, MV_SIZE_FIRST, MV_SIZE_PITCH, MV_SIZE_TEXT = 8.1, 18.0, 7.6, 8.7, 18.5, 4.5
MV_TITLE_LEGENDS = 28.8  # the graph title's baseline above the plot when legends sit beside it


def _entries_width(g: Graph, legend: dict, st: Style) -> float:
    """A titled MV legend's width: its symbols, the texts after the largest, or its title."""
    lf = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
    big = max((e[-1] for e in legend["entries"]), default=0.0)
    texts = max((text_width(lf, e[0]) for e in legend["entries"]), default=0.0)
    return max(MV_SIZE_IN + big / 2 + MV_SIZE_TEXT + texts, text_width(lf, legend.get("title") or ""))


ELLIPSE_ICON = 10.0  # an ellipse in the legend: its long axis (pt)


def _draw_entries(p, g: Graph, legend: dict, x: float, top: float, st: Style, edges: list | None = None) -> None:
    """A titled MV legend at x: its title above the plot's top, then a symbol and text per entry
    (edges: tilted ellipses with these borders)."""
    from PySide6.QtCore import QPointF, Qt

    lf = _sfont(g, g.legend_style, st.legend_size, False)
    m = _metrics(lf)
    big = max((e[-1] for e in legend["entries"]), default=0.0)
    set_font(p, lf)
    p.setPen(_qcolor((0, 0, 0, 255)))
    if legend.get("title"):
        draw_text(p, x, top - MV_TITLE_UP, legend["title"])
    for k, e in enumerate(legend["entries"]):
        text, d = e[0], e[-1]
        rgba = e[1] if len(e) == 3 else (0, 0, 0, 255)
        cy = top + MV_SIZE_FIRST + k * MV_SIZE_PITCH
        p.setPen(Qt.NoPen)
        p.setBrush(_qcolor(rgba))
        if edges is not None:
            p.save()
            p.translate(x + MV_SIZE_IN, cy)
            p.rotate(-45)
            p.setPen(_qcolor(edges[k]))
            p.drawEllipse(QPointF(0, 0), d * 0.6, d * 0.35)
            p.restore()
        elif legend.get("icon") == "tree":  # a dendrogram's branch
            p.setPen(_qcolor(rgba))
            c0, half = x + MV_SIZE_IN - 1.0, d / 2
            p.drawLine(QPointF(c0 - half, cy), QPointF(c0, cy))
            p.drawPolyline([QPointF(c0 + half, cy - half), QPointF(c0, cy - half), QPointF(c0, cy + half),
                            QPointF(c0 + half, cy + half)])
        else:
            _symbol(p, "circle", x + MV_SIZE_IN, cy, d)
        p.setPen(_qcolor((0, 0, 0, 255)))
        draw_text(p, x + MV_SIZE_IN + big / 2 + MV_SIZE_TEXT, cy + m.capHeight() / 2, text)


def _mv_columns(g: Graph, st: Style) -> tuple[float, float]:
    """(right end of the first legend column - the colour bar's, or the
    categories' - and left of the sizes legend's), in points from the plot's
    right edge; (0, gap) with neither."""
    if g.color_bar is None and g.category_legend is not None:
        if g.category_legend.get("at"):  # placed on the graph
            return 0.0, MV_GAP
        right = MV_GAP + _entries_width(g, g.category_legend, st) * (2 if g.ellipse_legend else 1) + \
            (MV_GAP if g.ellipse_legend else 0.0)
        return right, right + MV_GAP
    if g.color_bar is None:
        return 0.0, MV_GAP
    cb = g.color_bar
    lf = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
    step, ticks = _heat_ticks(cb["lo"], cb["hi"], MV_TICK_PARTS)
    tw = max((text_width(lf, fmt_tick(v, step)) for v in ticks), default=0.0)
    right = HEAT_BAR[1] + max(HEAT_BAR[0] + st.y_label_gap + tw, text_width(lf, cb.get("title") or ""))
    return right, right + MV_GAP


def _size_legend_right(g: Graph, st: Style) -> float:
    sl = g.size_legend or {"entries": [], "title": ""}
    lf = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
    x = _mv_columns(g, st)[1]
    big = max((d for _t, d in sl["entries"]), default=0.0)
    texts = max((text_width(lf, t) for t, _d in sl["entries"]), default=0.0)
    if sl.get("at"):
        x = sl["at"][0] - (g.x_length or 0.0) * DRAWN
    return x + max(_size_centre(big) + big / 2 + MV_SIZE_TEXT + texts, text_width(lf, sl.get("title") or ""))


def _size_centre(big: float) -> float:
    """The symbols' centre in the sizes legend's column: it widens for symbols larger than its usual one."""
    return max(MV_SIZE_IN, big / 2 + 3.2)


def _draw_size_legend(p, g: Graph, lay: Layout, st: Style) -> None:
    """The symbol sizes of a graph sized by a numeric variable (Prism's MV
    ContinuousSizesLegend): its title, then the smallest, middle and largest
    values with their symbols."""
    from PySide6.QtCore import Qt

    sl = g.size_legend
    _left, top, right, _bottom = lay.plot
    lf = _sfont(g, g.legend_style, st.legend_size, False)
    m = _metrics(lf)
    x = right + _mv_columns(g, st)[1]
    big = max((d for _t, d in sl["entries"]), default=0.0)
    centre = _size_centre(big)
    if sl.get("at"):  # moved on the graph
        x, top = _left + sl["at"][0], top + sl["at"][1]
    set_font(p, lf)
    p.setPen(_qcolor((0, 0, 0, 255)))
    if sl.get("title"):
        draw_text(p, x, top - MV_TITLE_UP, sl["title"])
    for k, (text, d) in enumerate(sl["entries"]):
        cy = top + MV_SIZE_FIRST + k * MV_SIZE_PITCH
        p.setPen(Qt.NoPen)
        p.setBrush(_qcolor((0, 0, 0, 255)))
        _symbol(p, "circle", x + centre, cy, d)
        p.setPen(_qcolor((0, 0, 0, 255)))
        draw_text(p, x + centre + big / 2 + MV_SIZE_TEXT, cy + m.capHeight() / 2, text)


def colormap(name: str, f: float) -> tuple[int, int, int, int]:
    """The colour at f (0 lowest .. 1 highest) of a colour map: its name, or its own colours ("#aabbcc,#ddeeff,.."),
    low to high."""
    stops = name.split(",") if name.startswith("#") else COLORMAPS.get(name, COLORMAPS["viridis"])
    f = min(1.0, max(0.0, f))
    pos = f * (len(stops) - 1)
    i = min(int(pos), len(stops) - 2)
    t = pos - i
    a, b = stops[i].lstrip("#"), stops[i + 1].lstrip("#")
    ca = [int(a[k:k + 2], 16) for k in (0, 2, 4)]
    cb = [int(b[k:k + 2], 16) for k in (0, 2, 4)]
    return (*(round(x + (y - x) * t) for x, y in zip(ca, cb, strict=True)), 255)


PDF_STRIPS = 256  # of a colour bar in a PDF, each too thin to be seen


def fill_gradient(p, bar, color, over=None) -> None:
    """A colour bar's rectangle, color(0) at its foot to color(1) at its top. In a PDF in strips, each of them up to
    the top, so that no hairline shows between two: macOS (Preview, Quick Look) leaves Qt's PDF gradients empty.
    over: what lies below, to mix translucent colours with there (white)."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QLinearGradient, QPaintEngine

    p.save()
    p.setPen(Qt.NoPen)
    if p.paintEngine().type() == QPaintEngine.Pdf:
        p.setRenderHint(p.RenderHint.Antialiasing, False)
        for k in range(PDF_STRIPS):
            *rgb, a = color((k + 0.5) / PDF_STRIPS)
            rgb = [round((c * a + b * (255 - a)) / 255) for c, b in zip(rgb, over or (255, 255, 255), strict=False)]
            p.setBrush(_qcolor((*rgb, 255)))
            p.drawRect(QRectF(bar.left(), bar.top(), bar.width(), bar.height() * (1 - k / PDF_STRIPS)))
    else:
        grad = QLinearGradient(bar.bottomLeft(), bar.topLeft())
        for k in range(11):
            grad.setColorAt(k / 10, _qcolor(color(k / 10)))
        p.setBrush(grad)
        p.drawRect(bar)
    p.restore()


def _draw_color_bar(p, g: Graph, lay: Layout, st: Style) -> None:
    """The colour bar of a graph coloured by a numeric variable (Prism's
    MV graphs: GradientColorLegend), beside the plot, its title above."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPen

    cb = g.color_bar
    _left, top, right, bottom = lay.plot
    bx = right + HEAT_BAR[1]
    bar = QRectF(bx, top, HEAT_BAR[0], bottom - top)
    fill_gradient(p, bar, lambda f: (*colormap(cb["cmap"], f)[:3], cb.get("alpha", 255)), g.background)
    pen = QPen(_qcolor((0, 0, 0, 255)), 0.5)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawRect(bar)
    lf = _sfont(g, g.legend_style, st.legend_size, False)
    m = _metrics(lf)
    set_font(p, lf)
    span = (cb["hi"] - cb["lo"]) or 1.0
    step, ticks = _heat_ticks(cb["lo"], cb["hi"], MV_TICK_PARTS)
    for v in ticks:
        y = bottom - (v - cb["lo"]) / span * (bottom - top)
        p.setPen(pen)
        p.drawLine(QPointF(bx + HEAT_BAR[0] - st.tick_length, y), QPointF(bx + HEAT_BAR[0], y))
        p.setPen(_qcolor((0, 0, 0, 255)))
        draw_text(p, bx + HEAT_BAR[0] + st.y_label_gap, y + m.capHeight() / 2, fmt_tick(v, step))
    if cb.get("title"):
        draw_text(p, bx, top - MV_TITLE_UP, cb["title"])


MV_TICK_PARTS = 5  # Prism's MV colour bar: 1.8..5.9 ticked by 1 (E-mv), a finer rule than the heat map's


def _heat_ticks(lo: float, hi: float, parts: int = 4) -> tuple[float, list[float]]:
    span = hi - lo or 1.0
    raw = span / parts
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    k0, k1 = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
    return step, [k * step for k in range(k0, k1 + 1)]


HEAT_SIDE = 216.0


def _layout_heat(g: Graph, st: Style) -> Layout:
    """Cells (rows down, columns across) with row labels on the left, column
    labels below and a colour bar on the right."""
    ensure_app()
    h = g.heatmap
    nr, nc = max(len(h["rows"]), 1), max(len(h["cols"]), 1)
    # Prism's heat maps: square cells, the larger side 3 in (E-heat: 2 x 3, 2 x 5, 6 x 5 cells)
    cw = ch = min(HEAT_SIDE / nr, HEAT_SIDE / nc)
    if h.get("size"):  # a graph from Prism: its own
        cw, ch = h["size"][0] * DRAWN / nc, h["size"][1] * DRAWN / nr
    lab = _metrics(_sfont(g, g.y_axis.label_style, st.tick_label_size, True))
    rw = max((text_width(lab, r) for r in h["rows"]), default=0.0)
    bm = _metrics(_sfont(g, h.get("bar_style") or g.y_axis.label_style, st.tick_label_size, True))
    tw = max((text_width(bm, x) for x, _y in _heat_bar_labels(h)), default=0.0)
    big = _metrics(_sfont(g, g.title_style, st.title_size, True))
    m = st.margin
    title_h = (_text_lines(big, g.title)[2] + st.title_gap) if g.title else 0.0
    tick, gap = _heat_tick(g, st)
    ytt = _metrics(_sfont(g, g.y_axis.title_style, st.axis_title_size, True))
    yt_w = _text_lines(ytt, g.y_axis.title)[2] + HEAT_TITLE_GAP if g.y_axis.title else 0.0
    left = m + yt_w + rw + tick + gap
    top = m + title_h
    right, bottom = left + cw * nc, top + ch * nr
    bx, _by, bw, _bh = _heat_bar(h, bottom - top)
    width = right + bx + bw + h.get("bar_gap", HEAT_BAR_GAP) + tw + m
    xlab = _metrics(_sfont(g, g.x_axis.label_style, st.tick_label_size, True))
    widest = max((text_width(xlab, c) for c in h["cols"]), default=0.0)
    # names that would run into each other are slanted, as a graph's categories are
    angle = _set_angle(g.x_axis)
    if angle is None:
        angle = st.label_angle if widest > AUTO_ROTATE * cw else 0.0
    if angle:
        base = bottom + tick + ROT_DY
        foot = base + widest * math.sin(math.radians(angle)) + xlab.descent()
        w = text_width(xlab, h["cols"][0]) if h["cols"] else 0.0  # the first name reaches left of its column
        out = w * math.cos(math.radians(angle)) + xlab.ascent() * math.sin(math.radians(angle)) - cw / 2 - left + m
        left, right, width = left + max(out, 0.0), right + max(out, 0.0), width + max(out, 0.0)
    else:
        base = bottom + tick + st.x_label_gap + xlab.ascent()
        foot = base + xlab.descent()
    xtt = _metrics(_sfont(g, g.x_axis.title_style, st.axis_title_size, True))
    height = foot + (st.x_title_gap + _text_lines(xtt, g.x_axis.title)[2] if g.x_axis.title else 0.0) + m
    lay = Layout(round(width), round(height), (left, top, right, bottom),
                 Scale(-0.5, nc - 0.5, 1.0, left, right), Scale(-0.5, nr - 0.5, 1.0, top, bottom),
                 m + big.ascent() + _off(g, "title")[1], 0.0, base, 0.0, [], angle)
    lay.title_cx = (left + right) / 2 + _off(g, "title")[0]
    lay.x_title_cx = (left + right) / 2 + _off(g, "x.title")[0]
    lay.x_title_baseline = foot + st.x_title_gap + xtt.ascent() + _off(g, "x.title")[1]
    more = _pitch(ytt) * g.y_axis.title.count("\n")  # the last line is the one beside the names
    lay.y_title_baseline_x = left - tick - gap - rw - HEAT_TITLE_GAP - ytt.descent() - more + _off(g, "y.title")[0]
    lay.y_title_cy = (top + bottom) / 2 + _off(g, "y.title")[1]
    return lay


HEAT_TITLE_GAP = 4.1  # pt between the row names and the Y title (one Prism graph; E-heat-real)
HEAT_DARK = 102  # a cell darker than this (0 to 255) has its value in white (Prism's: 99 white, 104 black)
HEAT_BAR_TICK = 3.36  # pt: the colour bar's ticks, inside it at both edges
HEAT_BAR_GAP = 6.48  # pt between the colour bar and its labels


def _heat_tick(g: Graph, st: Style) -> tuple[float, float]:
    """A heat map's tick length and the gap to its row names: shorter where the axes have no line of their own."""
    return (4.4, -0.56) if g.axis_width == 1.0 else (st.tick_length, st.y_label_gap)


def _heat_bar(h: dict, height: float) -> tuple[float, float, float, float]:
    """The colour bar: from the cells' right and top edge, its width and height."""
    if h.get("bar"):
        x, y, w, hh = h["bar"]
        return x * DRAWN, y * DRAWN, w * DRAWN, hh * DRAWN
    return HEAT_BAR[1], 0.0, HEAT_BAR[0], height


def _heat_bar_labels(h: dict) -> list[tuple[str, float]]:
    """The colour bar's labels and where they are, 0 its foot to 1 its top."""
    if h.get("bar_labels") and h.get("bar"):
        return [(txt, 1 - y / h["bar"][3]) for txt, y in h["bar_labels"]]
    step, ticks = _heat_ticks(h["lo"], h["hi"])
    span = (h["hi"] - h["lo"]) or 1.0
    return [(fmt_tick(v, step), (v - h["lo"]) / span) for v in ticks]


def _draw_heat(p, g: Graph, lay: Layout, st: Style) -> None:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPen

    h = g.heatmap
    left, top, right, bottom = lay.plot
    nr, nc = len(h["rows"]), len(h["cols"])
    cw, ch = (right - left) / max(nc, 1), (bottom - top) / max(nr, 1)
    span = (h["hi"] - h["lo"]) or 1.0
    p.setPen(Qt.NoPen)
    for r in range(nr):
        for c in range(nc):
            v = h["values"][r][c] if c < len(h["values"][r]) else None
            if v is None:
                continue
            p.setBrush(_qcolor(colormap(h["cmap"], (v - h["lo"]) / span)))
            p.drawRect(QRectF(left + c * cw, top + r * ch, cw + 0.3, ch + 0.3))
    if h.get("values_shown"):
        decimals, size = h["values_shown"]
        vf = _font(g.font, size)
        vm = _metrics(vf)
        set_font(p, vf)
        for r, c in itertools.product(range(nr), range(nc)):
            v = h["values"][r][c] if c < len(h["values"][r]) else None
            if v is not None:
                rgb = colormap(h["cmap"], (v - h["lo"]) / span)
                light = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                p.setPen(_qcolor((0, 0, 0, 255) if light > HEAT_DARK else (255, 255, 255, 255)))
                txt = f"{v:.{decimals}f}"
                draw_text(p, left + (c + 0.5) * cw - text_width(vm, txt) / 2, top + (r + 0.5) * ch + 0.3 * size, txt)
    tick, gap = _heat_tick(g, st)
    pen = QPen(_qcolor(g.axis_color or (0, 0, 0, 255)), g.axis_width or st.axis_width)
    pen.setJoinStyle(Qt.MiterJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawRect(QRectF(left, top, right - left, bottom - top))
    lf = _sfont(g, g.y_axis.label_style, st.tick_label_size, True)
    m = _metrics(lf)
    set_font(p, lf)
    for r, name in enumerate(h["rows"]):
        y = top + (r + 0.5) * ch
        p.setPen(pen)
        p.drawLine(QPointF(left - tick, y), QPointF(left, y))
        p.setPen(_qcolor(g.y_axis.label_style.color))
        draw_text(p, left - tick - gap - text_width(m, name), y + m.capHeight() / 2, name)
    xf = _sfont(g, g.x_axis.label_style, st.tick_label_size, True)
    xm = _metrics(xf)
    set_font(p, xf)
    for c, name in enumerate(h["cols"]):
        x = left + (c + 0.5) * cw
        p.setPen(pen)
        p.drawLine(QPointF(x, bottom), QPointF(x, bottom + tick))
        p.setPen(_qcolor(g.x_axis.label_style.color))
        if lay.label_angle:
            p.save()
            p.translate(x + ROT_DX, lay.x_label_baseline)
            p.rotate(-lay.label_angle)
            draw_text(p, -text_width(xm, name), 0, name)
            p.restore()
        else:
            draw_text(p, x - text_width(xm, name) / 2, lay.x_label_baseline, name)
    for ax, x, y, turn in ((g.x_axis, lay.x_title_cx, lay.x_title_baseline, 0),
                                (g.y_axis, lay.y_title_baseline_x, lay.y_title_cy, -90)):
        if ax.title:
            tf = _sfont(g, ax.title_style, st.axis_title_size, True)
            tm = _metrics(tf)
            set_font(p, tf)
            p.setPen(_qcolor(ax.title_style.color))
            p.save()
            p.translate(x, y)
            p.rotate(turn)
            for k, line in enumerate(ax.title.split("\n")):
                draw_text(p, -text_width(tm, line, TRACK_TEXT) / 2, k * _pitch(tm), line, TRACK_TEXT)
            p.restore()
    # colour bar
    bx, by, bw, bh = _heat_bar(h, bottom - top)
    bar = QRectF(right + bx, top + by, bw, bh)
    fill_gradient(p, bar, lambda f: colormap(h["cmap"], f))
    pen.setWidthF(st.axis_width)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawRect(bar)
    bs = h.get("bar_style") or g.y_axis.label_style
    bf = _sfont(g, bs, st.tick_label_size, True)
    bm = _metrics(bf)
    set_font(p, bf)
    for txt, at in _heat_bar_labels(h):
        y = bar.bottom() - at * bh
        p.setPen(pen)
        p.drawLine(QPointF(bar.left(), y), QPointF(bar.left() + HEAT_BAR_TICK, y))
        p.drawLine(QPointF(bar.right() - HEAT_BAR_TICK, y), QPointF(bar.right(), y))
        p.setPen(_qcolor(bs.color))
        draw_text(p, bar.right() + h.get("bar_gap", HEAT_BAR_GAP), y + bm.capHeight() / 2, txt)
    _main_title(p, g, lay, st)


# ------------------------------------------------------------- horizontal graphs
def _layout_h(g: Graph, st: Style) -> Layout:
    """Column and grouped graphs turned on their side: the categories down
    the left axis (first on top), the values along the bottom axis; titles,
    labels and the legend placed by the same rules as upright graphs."""
    ensure_app()
    (clo, chi, ct), (vlo, vhi, vt) = resolve_axes(g)
    lab = _metrics(_sfont(g, g.x_axis.label_style, st.tick_label_size, True))  # category labels
    vlab = _metrics(_sfont(g, g.y_axis.label_style, st.tick_label_size, True))  # value labels
    vtt = _metrics(_sfont(g, g.y_axis.title_style, st.axis_title_size, True))
    ctt = _metrics(_sfont(g, g.x_axis.title_style, st.axis_title_size, True))
    big = _metrics(_sfont(g, g.title_style, st.title_size, True))
    m = st.margin
    # Prism turns the upright graph on its side: the categories take the value axis's
    # length, the values the category axis's (E-compare)
    from dataclasses import replace as _replace

    cat_len = g.x_length * DRAWN if g.x_length else st.y_length
    clen, first, pitch = _x_geometry(_replace(g, x_length=cat_len / DRAWN), st)
    vlen = g.y_length * DRAWN if g.y_length else _x_geometry(_replace(g, x_length=None), st)[0]
    cat_w = max((text_width(lab, x) for c in g.categories for x in _lines(c)), default=0.0)
    ct_w = (_text_lines(ctt, g.x_axis.title)[2] + st.y_title_gap) if g.x_axis.title else 0.0
    title_h = (_text_lines(big, g.title)[2] + st.title_gap) if g.title else 0.0
    left = m + ct_w + cat_w + st.tick_length + st.y_label_gap
    title_w = _text_lines(big, g.title)[1] if g.title else 0.0  # centred over the plot: room for it
    left += max(0.0, m + title_w / 2 - (left + vlen / 2))
    top = m + title_h  # no value label above the plot (upright: the top tick label's half) (E-compare)
    right, bottom = left + vlen, top + clen
    vticks = axis_ticks(g.y_axis, x_scale(g.y_axis, vlo, vhi, vt, 0, 1))
    last_w = text_width(vlab, tick_label(g.y_axis, max(vticks), vt)) / 2 if vticks else 0.0
    lab_base = bottom + st.tick_length + st.x_label_gap + vlab.ascent()
    vt_base = lab_base + vlab.descent() + st.x_title_gap + vtt.ascent()
    height = (vt_base - vtt.ascent() + _text_lines(vtt, g.y_axis.title)[2] if g.y_axis.title else
              lab_base + vlab.descent()) + m
    legend = []
    leg_w = 0.0
    if g.legend and g.family != "column" and g.series:
        leg = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
        shown, n_shown = 0, sum(1 for s in g.series if s.in_legend)
        for i, s in enumerate(g.series):
            if not s.in_legend:
                legend.append(None)
                continue
            slot = n_shown - 1 - shown if g.legend_reverse else shown  # stacked bars: last data set first
            cxi = right + last_w + st.legend_symbol_dx + _off(g, "legend")[0] + _off(g, f"legend.{i}")[0]
            base = top + st.legend_first_baseline + slot * st.legend_pitch * g.legend_style.spacing + _off(g, "legend")[1] + \
                _off(g, f"legend.{i}")[1]
            shown += 1
            legend.append((cxi, base - leg.capHeight() / 2, cxi + st.legend_text_dx))
            own = leg if s.legend_style is None else _metrics(_sfont(g, s.legend_style, st.legend_size, False))
            leg_w = max(leg_w, cxi - right + st.legend_text_dx + text_width(own, s.title, TRACK_TEXT))
    width = max(right + max(last_w, leg_w) + m, (left + right) / 2 + title_w / 2 + m)
    lay = Layout(round(width), round(height), (left, top, right, bottom),  # the first category at the bottom (Prism)
                 x_scale(g.y_axis, vlo, vhi, vt, left, right), Scale(clo, chi, ct, bottom - first,
                                                                     bottom - first - pitch * (chi - clo)),
                 m + big.ascent() + _off(g, "title")[1], m + ctt.ascent() + _off(g, "x.title")[0], lab_base,
                 vt_base + _off(g, "y.title")[1], legend, 0.0)
    lay.horizontal = True
    lay.title_cx = _aligned(g.title_style, left, right, title_w, (left + right) / 2) + _off(g, "title")[0]
    lay.x_title_cx = _aligned(g.y_axis.title_style, left, right, _text_lines(vtt, g.y_axis.title)[1],
                              (left + right) / 2) + _off(g, "y.title")[0]
    lay.y_title_cy = _aligned(g.x_axis.title_style, bottom, top, -_text_lines(ctt, g.x_axis.title)[1],
                              (top + bottom) / 2) + _off(g, "x.title")[1]
    return lay


def _minor_at(ax: Axis, sc: Scale) -> list[float]:
    """Where an axis has its minor ticks."""
    n = minor_ticks(ax, sc) if ax.ticks else 0
    if not n:
        return []
    if sc.log:
        return sc.ticks(1.0)
    majors = {round(v / sc.tick) for v in sc.ticks()}
    return [v for v in sc.ticks(sc.tick / n) if round(v / sc.tick, 9) not in majors]


def _draw_h(p, g: Graph, lay: Layout, st: Style) -> None:
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QPainterPath, QPen

    left, top, right, bottom = lay.plot
    V, C = lay.x, lay.y  # value -> page x, category position -> page y
    black = _qcolor(g.axis_color or (0, 0, 0, 255))
    if g.plot_fill is not None:
        p.fillRect(QRectF(left, top, right - left, bottom - top), _qcolor(g.plot_fill))
    _draw_back(p, g, lay, st)
    unit = abs(C(1.0) - C(0.0))
    zero = V(V.foot(g.family == "column"))
    for s in g.series:  # bars first, under the axes
        if s.kind != "bar":
            continue
        bw = st.bar_border if s.border_width is None else s.border_width
        cut = _cut(lay, s, False, g.family == "column")
        for i, (c, v) in enumerate(zip(s.xs, s.ys, strict=False)):
            if v is None:
                continue
            b = s.base[i] if s.base is not None and i < len(s.base) else None
            x0 = V(b) if b is not None else zero
            half = _bar_half(s, unit, bw, g.family)
            end = V(v) - (bw / 2 if V(v) > x0 else -bw / 2)  # as upright
            r = QRectF(min(x0, end), C(c) - half, abs(end - x0), 2 * half)
            own = (s.bar_styles or {}).get(i) or {}  # this bar's own look (Format This Bar)
            fill, edge = own.get("fill", s.fill), own.get("border_width", bw)
            with _within(p, cut):
                p.setPen(Qt.NoPen)
                p.setBrush(_qcolor(fill))
                p.drawRect(r)
                _hatch(p, r, own.get("pattern", s.pattern), own.get("pattern_color", s.pattern_color), fill)
                if edge > 0:
                    pen = QPen(_qcolor(own.get("border", s.color)), edge)
                    pen.setJoinStyle(Qt.MiterJoin)
                    p.setPen(pen)
                    p.setBrush(Qt.NoBrush)
                    p.drawRect(r)
    pen = QPen(black, st.axis_width)
    pen.setCapStyle(Qt.FlatCap)
    hw = st.axis_width / 2
    p.setPen(pen)
    p.drawLine(QPointF(left - hw, bottom), QPointF(right, bottom))
    p.drawLine(QPointF(left, bottom + hw), QPointF(left, top))
    if g.frame:
        p.drawLine(QPointF(left - hw, top), QPointF(right + hw, top))
        p.drawLine(QPointF(right, top), QPointF(right, bottom + hw))
    vf = _sfont(g, g.y_axis.label_style, st.tick_label_size, True)
    vm = _metrics(vf)
    set_font(p, vf)
    bare = _unlabelled(g.y_axis, V, vm, LABEL_SPACE)
    for v in _minor_at(g.y_axis, V):
        p.drawLine(QPointF(V(v), bottom - hw), QPointF(V(v), bottom + st.minor_tick_length))
    for v in axis_ticks(g.y_axis, V):
        xx = V(v)
        p.setPen(pen)
        if g.y_axis.ticks:
            p.drawLine(QPointF(xx, bottom - hw), QPointF(xx, bottom + st.tick_length))
        txt = "" if v in bare else tick_label(g.y_axis, v, V.tick)
        p.setPen(_qcolor(g.y_axis.label_style.color))
        draw_text(p, xx - text_width(vm, txt) / 2, lay.x_label_baseline, txt)
    cf = _sfont(g, g.x_axis.label_style, st.tick_label_size, True)
    cm = _metrics(cf)
    set_font(p, cf)
    for i, name in enumerate(g.categories):
        yy = C(category_at(g, i))
        p.setPen(pen)
        if g.x_axis.ticks:
            p.drawLine(QPointF(left - st.tick_length, yy), QPointF(left + hw, yy))
        if not g.x_axis.numbers:
            continue
        p.setPen(_qcolor(g.x_axis.label_style.color))
        lines = _lines(name)
        for k, line in enumerate(lines):
            dy = (k - (len(lines) - 1) / 2) * cm.lineSpacing()
            draw_text(p, left - st.tick_length - st.y_label_gap - text_width(cm, line), yy + dy + cm.capHeight() / 2,
                      line)
    if g.y_axis.title:  # the values' title, below
        tf = _sfont(g, g.y_axis.title_style, st.axis_title_size, True)
        set_font(p, tf)
        p.setPen(_qcolor(g.y_axis.title_style.color))
        _centred_lines(p, _metrics(tf), g.y_axis.title, lay.x_title_cx, lay.x_title_baseline)
    if g.x_axis.title:  # the categories' title, on the left, bottom up
        tf = _sfont(g, g.x_axis.title_style, st.axis_title_size, True)
        tm = _metrics(tf)
        set_font(p, tf)
        p.setPen(_qcolor(g.x_axis.title_style.color))
        p.save()
        p.translate(lay.y_title_baseline_x, lay.y_title_cy)
        p.rotate(-90)
        _centred_lines(p, tm, g.x_axis.title, 0.0, 0.0)
        p.restore()
    _main_title(p, g, lay, st)
    for s in g.series:
        _bar_line(p, g, s, lay, pen)
        epen = QPen(_qcolor(s.error_color or s.color), s.error_width or st.error_width)
        epen.setCapStyle(Qt.RoundCap)
        pcol = _qcolor(s.point_color or s.color)
        half = s.width * unit / 2
        cut = _cut(lay, s, False)
        if s.connect:
            path = QPainterPath()
            pts = [(V(v), C(c)) for c, v in zip(s.xs, s.ys, strict=False) if v is not None]
            for k, (xx, yy) in enumerate(pts):
                path.moveTo(xx, yy) if k == 0 else path.lineTo(xx, yy)
            p.setPen(QPen(_qcolor(s.line_color or s.color), s.line_width))
            p.setBrush(Qt.NoBrush)
            with _within(p, cut):
                p.drawPath(path)
        for i, c in enumerate(s.xs):
            yy = C(c)
            v = s.ys[i] if i < len(s.ys) else None
            if s.kind in BOX_KINDS:
                b = s.box[i] if s.box is not None and i < len(s.box) else None
                if not b:
                    continue
                bp = QPen(_qcolor(s.color), box_border(s))
                wide, half = s.width * unit / 2, _bar_half(s, unit, box_border(s), g.family)
                bp.setJoinStyle(Qt.MiterJoin)
                bp.setCapStyle(Qt.FlatCap)
                p.setPen(bp)
                p.setBrush(_qcolor(s.fill))
                if s.kind == "violin":
                    if not b.get("kde"):
                        continue
                    with _within(p, cut):
                        _violin(p, g, s, b, bp, half, yy, V, True)
                    continue
                with _within(p, cut):
                    _box(p, s, b, bp, half, wide, yy, V, True)
                if s.kind == "box" and b.get("n", BOX_MIN_N) >= BOX_MIN_N:
                    out = s.points[i] if i < len(s.points) else []
                    if out:  # the values beyond the whiskers (or all of them), as upright
                        _symbol_pen(p, s)
                        p.setBrush(pcol)
                        xs_ = [V(val) for val in out]
                        step = point_step(g, s, unit, lambda v: -V(v), s.symbol_size, -lay.plot[0])
                        for xx, o in zip(xs_, spread([-x for x in xs_], s.symbol_size, -lay.plot[0]), strict=True):
                            if _on_plot(lay, xx, yy):
                                _symbol(p, s.symbol, xx, yy - o * step, s.symbol_size)
                continue
            lo = s.err_lo[i] if i < len(s.err_lo) else None
            hi = s.err_hi[i] if i < len(s.err_hi) else None
            ends = [e for e in (lo, hi) if e is not None]
            if ends and v is not None:
                cap = _cap(g, s, unit, st)
                p.setPen(epen)
                a, z = min(ends + [v]), max(ends + [v])
                with _within(p, cut):
                    p.drawLine(QPointF(V(a), yy), QPointF(V(z), yy))
                    for e in ends:
                        p.drawLine(QPointF(V(e), yy - cap), QPointF(V(e), yy + cap))
            if s.kind == "scatter" and v is not None and not s.connect and _on_plot(lay, V(v), yy):
                mp = QPen(_qcolor(s.color), st.axis_width)
                mp.setCapStyle(Qt.FlatCap)
                p.setPen(mp)
                mh = (s.width or st.mean_line_fraction) * unit / 2
                p.drawLine(QPointF(V(v), yy - mh), QPointF(V(v), yy + mh))
            if i < len(s.points) and s.points[i]:
                xs_ = [V(val) for val in s.points[i]]
                _symbol_pen(p, s)
                p.setBrush(pcol)
                step = point_step(g, s, unit, lambda v: -V(v), foot=-lay.plot[0])
                for j, (xx, o) in enumerate(zip(xs_, spread([-x for x in xs_], s.symbol_size, -lay.plot[0]), strict=True)):
                    if not _on_plot(lay, xx, yy):
                        continue
                    own = (s.point_styles or {}).get((i, j)) or {}
                    p.setBrush(_qcolor(own["color"]) if own.get("color") else pcol)
                    _symbol(p, own.get("symbol", s.symbol), xx, yy + o * step, s.symbol_size)
            if s.kind == "points" and v is not None and _on_plot(lay, V(v), yy):
                own = (s.point_styles or {}).get((i, 0)) or {}
                _symbol_pen(p, s)
                p.setBrush(_qcolor(own["color"]) if own.get("color") else pcol)
                _symbol(p, own.get("symbol", s.symbol), V(v), yy, s.symbol_size)
    _draw_legend(p, g, lay, st)
    _draw_significance_h(p, g, lay, st)


def _label_gap(b: dict, label: str) -> float:
    """From a bracket (or what a group's letter stands over) to its label's baseline."""
    return b["gap"] if "gap" in b else STAR_GAP if _is_stars(label) else BRACKET_GAP


@dataclass
class SideLabel:
    """A horizontal graph's significance label: its text and look, where its baseline starts, its angle and its box."""

    text: str
    style: TextStyle
    origin: tuple[float, float]
    angle: float
    rect: tuple[float, float, float, float]


def _sig_label_h(g: Graph, lay: Layout, st: Style, j: int) -> SideLabel:
    """Where a horizontal graph's significance label is drawn: beside its bracket (past the values), centred on it."""
    b = g.significance[j]
    sts = b.get("style") or g.sig_style or g.legend_style
    font = _sfont(g, sts, st.legend_size, False)
    m, text = _metrics(font), label_text(b["label"])
    w = text_width(_metrics(label_font(font, text)), text)
    dx, dy = _off(g, f"sig.{j}")
    (x, y1), (_x, y2) = bracket_points(g, lay, j)[1:3]
    x, y = x + _label_gap(b, "") + dx, (y1 + y2) / 2 + dy
    if g.sig_turned:
        left, x, y = x, x + (m.xHeight() if text == "ns" else m.capHeight()), y + w / 2
        return SideLabel(text, sts, (x, y), -90.0, (left, y - w, x + m.descent(), y))
    y += m.capHeight() / 2
    return SideLabel(text, sts, (x, y), 0.0, (x, y - m.ascent(), x + w, y + m.descent()))


def labels_run_over(g: Graph, st: Style = DEFAULT) -> bool:
    """Whether a significance label of a graph on its side runs over another bracket or its label."""
    lay = layout(g, st)
    boxes = []
    for j in range(len(g.significance)):
        x0, _y0, x1, _y1 = _sig_label_h(g, lay, st, j).rect
        (x, y1), (_x, y2) = bracket_points(g, lay, j)[1:3]
        boxes.append((x0, x1, (y1 + y2) / 2, x, min(y1, y2), max(y1, y2)))
    high = _metrics(_sfont(g, g.sig_style or g.legend_style, st.legend_size, False)).capHeight()
    return any(a is not b and (a[0] < b[3] < a[1] and b[4] <= a[2] <= b[5]  # another's line, or its label
                               or a[0] < b[1] and b[0] < a[1] and abs(a[2] - b[2]) < high)
               for a in boxes for b in boxes)


def _draw_significance_h(p, g: Graph, lay: Layout, st: Style) -> None:
    """Significance brackets on a graph on its side: along the categories at
    their value, the legs towards the data, the label beside the bracket."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QPainterPath, QPen

    for j, b in enumerate(g.significance):
        if b.get("hidden"):
            continue
        pts = bracket_points(g, lay, j)
        path = QPainterPath(QPointF(*pts[0]))
        for q in pts[1:]:
            path.lineTo(*q)
        pen = QPen(_qcolor(b["color"] if b.get("color") is not None else (0, 0, 0, 255)),
                   float(b["width"]) if b.get("width") else BRACKET_PEN)
        pen.setCapStyle(Qt.FlatCap)
        pen.setJoinStyle(Qt.MiterJoin)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        if not b.get("letters"):
            p.drawPath(path)
        label = _sig_label_h(g, lay, st, j)
        set_font(p, label_font(_sfont(g, label.style, st.legend_size, False), label.text))
        p.setPen(_qcolor(label.style.color))
        p.save()
        p.translate(*label.origin)
        p.rotate(label.angle)
        draw_text(p, 0.0, 0.0, label.text)
        p.restore()


# ------------------------------------------------------------- waffle charts
WAFFLE_CELL, WAFFLE_GAP = 14.0, 2.0


def _layout_waffle(g: Graph, st: Style) -> Layout:
    ensure_app()
    w = g.waffle
    big = _metrics(_sfont(g, g.title_style, st.title_size, True))
    leg = _metrics(_sfont(g, g.legend_style, st.legend_size, False))
    m = st.margin
    title_h = (_text_lines(big, g.title)[2] + st.title_gap) if g.title else 0.0
    left, top = m, m + title_h
    size = w["cols"] * (WAFFLE_CELL + WAFFLE_GAP) - WAFFLE_GAP
    right, bottom = left + size, top + w["rows"] * (WAFFLE_CELL + WAFFLE_GAP) - WAFFLE_GAP
    legend = []
    lw = 0.0
    for i, (name, _v, _f) in enumerate(w["parts"]):
        cx, base = right + 24.0, top + 10 + i * st.legend_pitch
        legend.append((cx, base - leg.capHeight() / 2, cx + 14.0))
        lw = max(lw, 38.0 + text_width(leg, name, TRACK_TEXT))
    lay = Layout(round(right + lw + m), round(max(bottom, top + len(w["parts"]) * st.legend_pitch) + m),
                 (left, top, right, bottom), Scale(0, 1, 1, left, right), Scale(0, 1, 1, bottom, top),
                 m + big.ascent() + _off(g, "title")[1], 0.0, 0.0, 0.0, legend, 0.0)
    lay.title_cx = (left + right) / 2 + _off(g, "title")[0]
    return lay


def _draw_waffle(p, g: Graph, lay: Layout, st: Style) -> None:
    """Parts of a whole as cells of a 10 x 10 grid, filled part by part (rounded to whole cells)."""
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QPen

    w = g.waffle
    total = sum(v for _, v, _ in w["parts"]) or 1.0
    n = w["rows"] * w["cols"]
    ends = [round(x / total * n) for x in itertools.accumulate(v for _, v, _ in w["parts"])]
    counts = [b - a for a, b in itertools.pairwise([0, *ends])]  # none is off by more than a cell
    fills = [f for (_, _, f), c in zip(w["parts"], counts, strict=True) for _ in range(c)]
    left, top = lay.plot[0], lay.plot[1]
    p.setPen(QPen(_qcolor((0, 0, 0, 255)), 0.5))
    for k in range(n):
        r, c = divmod(k, w["cols"])
        p.setBrush(_qcolor(fills[k] if k < len(fills) else (255, 255, 255, 255)))
        p.drawRect(QRectF(left + c * (WAFFLE_CELL + WAFFLE_GAP), top + (w["rows"] - 1 - r) * (WAFFLE_CELL + WAFFLE_GAP),
                          WAFFLE_CELL, WAFFLE_CELL))
    lf = _sfont(g, g.legend_style, st.legend_size, False)
    set_font(p, lf)
    for (name, _v, f), (cx, cy, tx) in zip(w["parts"], lay.legend, strict=False):
        p.setPen(QPen(_qcolor((0, 0, 0, 255)), 0.8))
        p.setBrush(_qcolor(f))
        p.drawRect(QRectF(cx - 6, cy - 6, 12, 12))
        p.setPen(_qcolor(g.legend_style.color))
        draw_text(p, tx, cy + _metrics(lf).capHeight() / 2, name, TRACK_TEXT)
    _main_title(p, g, lay, st)


# ------------------------------------------------------------- text objects
@dataclass
class TextItem:
    """A text on the graph the user can select, move, restyle and (where
    `editable`) retype: its id (refract.render.formatting "texts"), its box in
    page points (x0, y0, x1, y1) and its text."""

    id: str
    rect: tuple[float, float, float, float]
    text: str
    editable: bool = True
    # how it is drawn (for typing over it in place): style, default size and
    # weight, baseline origin (page points) and angle (0, or -90 read bottom up)
    style: object = None
    size: float = 12.0
    bold: bool = False
    origin: tuple[float, float] = (0.0, 0.0)
    angle: float = 0.0
    placeholder: str = ""  # an empty title: the hint the canvas shows in its place (never exported)


def _note_items(g: Graph, lay: Layout, st: Style) -> list[TextItem]:
    """The free texts: placed in Prism, or added in Refract."""
    left, top = lay.plot[:2]
    out = []
    for k, a in enumerate(g.annotations):
        if a["kind"] != "text" or not a["text"]:
            continue
        m = _metrics(_sfont(g, a["style"], st.legend_size, False))
        x0, y0, x1, y1 = _note_box(m, a)
        key = f"note.{a['note']}" if "note" in a else f"ann.{k}"
        _, w, h = _text_lines(m, a["text"])
        turn = float(a.get("angle") or 0.0)
        at = (left + x0, top + y0 + m.ascent())
        if turn:  # where its first line starts, turned about the middle
            r, dx, dy = math.radians(turn), -w / 2, m.ascent() - h / 2
            at = (left + (x0 + x1) / 2 + dx * math.cos(r) + dy * math.sin(r),
                  top + (y0 + y1) / 2 - dx * math.sin(r) + dy * math.cos(r))
        out.append(TextItem(key, (left + x0, top + y0, left + x1, top + y1), a["text"], True, a["style"], st.legend_size,
                            False, at, -turn))
    return out


def text_items(g: Graph, lay: Layout, st: Style = DEFAULT) -> list[TextItem]:
    """Every text object of the graph and where it is drawn (the same
    geometry as draw): titles, legend entries, significance labels, texts
    placed in Prism, text boxes added in Refract, and the tick-label groups
    (style only)."""
    if g.family == "pie":  # the texts put on it
        return _note_items(g, lay, st)
    out: list[TextItem] = []
    if lay.horizontal:  # titles, the axis titles and the legend entries
        if g.title:
            m = _metrics(_sfont(g, g.title_style, st.title_size, True))
            _, w, h = _text_lines(m, g.title)
            out.append(TextItem("title", (lay.title_cx - w / 2, lay.title_baseline - m.ascent(), lay.title_cx + w / 2,
                                          lay.title_baseline - m.ascent() + h), g.title, True, g.title_style,
                                st.title_size, True, (lay.title_cx - w / 2, lay.title_baseline)))
        vm = _metrics(_sfont(g, g.y_axis.title_style, st.axis_title_size, True))
        vt = g.y_axis.title
        _, vw, vh = _text_lines(vm, vt or "Y title")
        if g.x_axis.title:  # the categories' one, on the left, read bottom up
            cm = _metrics(_sfont(g, g.x_axis.title_style, st.axis_title_size, True))
            _, cw, ch = _text_lines(cm, g.x_axis.title)
            x, cy = lay.y_title_baseline_x, lay.y_title_cy
            out.append(TextItem("x.title", (x - cm.ascent(), cy - cw / 2, x - cm.ascent() + ch, cy + cw / 2),
                                g.x_axis.title, True, g.x_axis.title_style, st.axis_title_size, True,
                                (x, cy + cw / 2), -90.0))
        out.append(TextItem("y.title", (lay.x_title_cx - vw / 2, lay.x_title_baseline - vm.ascent(),
                                        lay.x_title_cx + vw / 2, lay.x_title_baseline - vm.ascent() + vh), vt, True,
                            g.y_axis.title_style, st.axis_title_size, True, (lay.x_title_cx - vw / 2,
                                                                             lay.x_title_baseline), 0.0,
                            "" if vt else "Y title"))
        for i, (s, entry) in enumerate(zip(g.series, lay.legend, strict=False)):
            if entry is None:
                continue
            cx, cy, tx = entry
            ts = s.legend_style or g.legend_style
            m = _metrics(_sfont(g, ts, st.legend_size, False))
            base = cy + m.capHeight() / 2
            out.append(TextItem(f"legend.{i}", (tx, base - m.ascent(), tx + text_width(m, s.title, TRACK_TEXT),
                                                base + m.descent()), s.title, True, ts, st.legend_size,
                                False, (tx, base)))
        for j, b in enumerate(g.significance):
            if b.get("hidden"):
                continue
            label = _sig_label_h(g, lay, st, j)
            out.append(TextItem(f"sig.{j}", label.rect, b["label"], True, label.style, st.legend_size, False, label.origin,
                                label.angle))
        return out + _note_items(g, lay, st)
    if g.heatmap is not None or g.waffle is not None or g.cluster is not None:
        if g.title:
            m = _metrics(_sfont(g, g.title_style, st.title_size, True))
            _, w, h = _text_lines(m, g.title)
            out.append(TextItem("title", (lay.title_cx - w / 2, lay.title_baseline - m.ascent(), lay.title_cx + w / 2,
                                          lay.title_baseline - m.ascent() + h), g.title, True, g.title_style,
                                st.title_size, True, (lay.title_cx - w / 2, lay.title_baseline)))
        return out + _note_items(g, lay, st)
    left, top, right, bottom = lay.plot

    def line_box(ts, size, bold, cx, baseline, text):
        m = _metrics(_sfont(g, ts, size, bold))
        w = text_width(m, text, TRACK_TEXT)
        return (cx - w / 2, baseline - m.ascent(), cx + w / 2, baseline + m.descent())

    def centred(key, ts, size, bold, cx, baseline, text):
        r = line_box(ts, size, bold, cx, baseline, text)
        return TextItem(key, r, text, True, ts, size, bold, (r[0], baseline))

    if g.title:
        it = centred("title", g.title_style, st.title_size, True, lay.title_cx, lay.title_baseline, g.title)
        if "\n" in g.title:
            m = _metrics(_sfont(g, g.title_style, st.title_size, True))
            _, w, h = _text_lines(m, g.title)
            it.rect = (lay.title_cx - w / 2, it.rect[1], lay.title_cx + w / 2, it.rect[1] + h)
            it.origin = (it.rect[0], lay.title_baseline)
        out.append(it)
    if g.x_axis.title:
        it = centred("x.title", g.x_axis.title_style, st.axis_title_size, True, lay.x_title_cx, lay.x_title_baseline,
                     g.x_axis.title)
        if "\n" in g.x_axis.title:
            _, w, h = _text_lines(_metrics(_sfont(g, g.x_axis.title_style, st.axis_title_size, True)), g.x_axis.title)
            it.rect = (lay.x_title_cx - w / 2, it.rect[1], lay.x_title_cx + w / 2, it.rect[1] + h)
            it.origin = (it.rect[0], lay.x_title_baseline)
        out.append(it)
    elif g.x_axis.title_space and g.estimation is None:  # an empty title: a place to click and type one
        it = centred("x.title", g.x_axis.title_style, st.axis_title_size, True, lay.x_title_cx, lay.x_title_baseline,
                     "X title")
        it.text, it.placeholder = "", "X title"
        out.append(it)
    if g.y_axis.title or (g.y_axis.title_space and g.estimation is None):
        m = _metrics(_sfont(g, g.y_axis.title_style, st.axis_title_size, True))
        shown = g.y_axis.title or "Y title"
        _, w, high = _text_lines(m, shown)
        x = lay.y_title_baseline_x
        flat = g.y_axis.title_angle == 0
        half = high / 2
        out.append(TextItem("y.title", (x - m.ascent(), lay.y_title_cy - half, x - m.ascent() + w, lay.y_title_cy + half),
                            g.y_axis.title, True, g.y_axis.title_style, st.axis_title_size, True,
                            (x - m.ascent(), lay.y_title_cy - half + m.ascent()), 0.0,
                            "" if g.y_axis.title else "Y title") if flat else TextItem("y.title", (x - m.ascent(), lay.y_title_cy - w / 2, x - m.ascent() + high, lay.y_title_cy + w / 2),
                            g.y_axis.title, True, g.y_axis.title_style, st.axis_title_size, True,
                            (x, lay.y_title_cy + w / 2), -90.0, "" if g.y_axis.title else "Y title"))
    lm = _metrics(_sfont(g, g.y_axis.label_style, st.tick_label_size, True))
    yw = max((text_width(lm, tick_label(g.y_axis, v, lay.y.tick_of(v))) for v in axis_ticks(g.y_axis, lay.y)), default=0.0)
    post = left if lay.axis_x is None else lay.axis_x
    out.append(TextItem("y.labels", (post - st.tick_length - st.y_label_gap - yw, top - lm.ascent() / 2,
                                     post - st.tick_length, bottom + lm.ascent() / 2), "", False))
    xm = _metrics(_sfont(g, g.x_axis.label_style, st.tick_label_size, True))
    drop = (max((text_width(xm, x) for c in g.categories for x in _lines(c)), default=0.0)
            * math.sin(math.radians(lay.label_angle))) if lay.label_angle else 0.0
    out.append(TextItem("x.labels", (left, (bottom if lay.axis_y is None else lay.axis_y) + st.tick_length, right,
                                     lay.x_label_baseline + xm.descent() + drop), "", False))
    entries = []
    for i, (s, entry) in enumerate(zip(g.series, lay.legend, strict=False)):
        if entry is None:
            continue
        cx, cy, tx = entry
        ts = s.legend_style or g.legend_style
        m = _metrics(_sfont(g, ts, st.legend_size, False))
        base = cy + m.capHeight() / 2
        if g.legend_turned:
            low = cy - (tx - cx)
            rect = (cx + m.capHeight() / 2 - m.ascent(), low - text_width(m, s.title, TRACK_TEXT),
                    cx + m.capHeight() / 2 + m.descent(), low)
            out.append(TextItem(f"legend.{i}", rect, s.title, True, ts, st.legend_size, False,
                                (cx + m.capHeight() / 2, low), -90.0))
            entries.append((rect[0], rect[1], rect[2], cy + s.symbol_size / 2 + 2))
            continue
        out.append(TextItem(f"legend.{i}", (tx, base - m.ascent(), tx + text_width(m, s.title, TRACK_TEXT),
                                            base + m.descent()), s.title, True, ts, st.legend_size, False, (tx, base)))
        entries.append((cx - s.symbol_size / 2 - 2, base - m.ascent(), out[-1].rect[2], base + m.descent()))
    if entries:  # the legend as a whole (its symbols too): moved and styled together
        out.append(TextItem("legend", (min(e[0] for e in entries), min(e[1] for e in entries),
                                       max(e[2] for e in entries), max(e[3] for e in entries)), "", False,
                            g.legend_style, st.legend_size, False))
    for j, b in enumerate(g.significance):
        sts = b.get("style") or g.sig_style or g.legend_style
        sm = _metrics(_sfont(g, sts, st.legend_size, False))
        dx, dy = _off(g, f"sig.{j}")
        bx, by = _off(g, f"bracket.{j}")
        cx = (lay.x(b["x1"]) + b.get("dl", 0.0) + lay.x(b["x2"]) + b.get("dr", 0.0)) / 2 + dx + bx
        label = label_text(b["label"])
        base = lay.y(b["y"]) - _label_gap(b, label) + dy + by
        w = text_width(_metrics(label_font(_sfont(g, sts, st.legend_size, False), label)), label)
        out.append(TextItem(f"sig.{j}", (cx - w / 2, base - sm.ascent(), cx + w / 2, base + sm.descent()), b["label"],
                            True, sts, st.legend_size, False, (cx - w / 2, base)))
    return out + _note_items(g, lay, st)


def text_at(items: list[TextItem], x: float, y: float, slop: float = 2.0) -> TextItem | None:
    """The text object under page point (x, y): the smallest box holding it
    (labels groups lose to the texts placed over them)."""
    hits = [t for t in items if t.rect[0] - slop <= x <= t.rect[2] + slop and t.rect[1] - slop <= y <= t.rect[3] + slop]
    return min(hits, key=lambda t: (not t.editable, (t.rect[2] - t.rect[0]) * (t.rect[3] - t.rect[1])), default=None)
