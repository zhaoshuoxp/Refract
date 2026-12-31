"""Formatting made on the canvas, written into a Prism graph: the words and looks of its titles and legend,
the looks of its axes' numbers, the colours of its axes and page (E-canvas-prism in docs/format/findings.md).

A text object: 0x802B +0 its id, its words in the 0x002C after it, their looks in the 0x002D (runs of attributes:
1 size, 9 size x 1000, 2 bold 1 / italic 2, 4 colour 0x00BBGGRR, 8 colour with alpha, 7 raised 1 / lowered -1). The
0x8020 above it holds its box, which Prism works out anew: moved titles and legends go back to their places there, and
it drops the raised and lowered runs of titles (tried with the flags hand-placed ones have, E-canvas-prism).
"""

from __future__ import annotations

import itertools
import struct

from ..render import color, formatting, rich
from .pcff import fields as F
from .pcff import propstore as P
from .pcff import texts as TX
from .pcff.walker import Chunk

TEXT, AXIS_LINE, ENTRY = 2, 8, 12  # 0x8020 +0
OWN_TEXT = 0x08  # 0x8028 +58: clear = the data set's words in the legend are its own, not its title
SIZE, STYLE, COLOR, SCRIPT, COLOR_A, SIZE_1000 = 1, 2, 4, 7, 8, 9
WRITTEN = {"text", "scripts", "scripts_of", "bold", "italic", "color", "size", "dx", "dy"}
LABELS = {"bold", "italic", "color", "size"}


def _objects(ch: list[Chunk]):
    """(kind, its 0x8020, its text's id, its plot's id) of every graph object."""
    for k, c in enumerate(ch):
        if c.tag != 0x8020 or not c.payload or len(c.payload) < 26:
            continue
        tid = plot = None
        for x in ch[k + 1:k + 14]:
            if x.tag == 0x8020:
                break
            if x.tag == 0x802B and x.payload and tid is None:
                tid = struct.unpack_from("<H", x.payload, 0)[0]
            elif x.tag == 0x002F and x.payload and len(x.payload) >= 2:
                plot = struct.unpack_from("<H", x.payload, 0)[0]
        yield struct.unpack_from("<H", c.payload, 0)[0], c, tid, plot


def _rgb(value) -> tuple[int, int, int, int]:
    return color.from_srgb(formatting.rgba(value))


def _dressed(attrs: dict[int, int], f: dict) -> dict[int, int]:
    """A run's attributes with a TEXT dict's looks."""
    out = dict(attrs)
    if size := formatting._num(f.get("size")):
        out[SIZE] = round(size)
        out[SIZE_1000] = round(size * 1000)
    for key, bit in (("bold", 1), ("italic", 2)):
        if key in f:
            out[STYLE] = out.get(STYLE, 0) | bit if f[key] else out.get(STYLE, 0) & ~bit
    if f.get("color"):
        r, g, b, a = _rgb(f["color"])
        out[COLOR] = r | g << 8 | b << 16
        if COLOR_A in out:
            out[COLOR_A] = a << 24 | r << 16 | g << 8 | b
    return out


def _look(ch: list[Chunk], tid: int, f: dict) -> None:
    """The looks of a text: all its runs as f says, its raised and lowered characters in runs of their own."""
    from ..render.from_prism import text_runs

    i = TX.index(ch, tid)
    c = ch[i + 2] if i is not None and i + 2 < len(ch) else None
    if c is None or c.tag != TX.RUNS or not c.payload:
        return
    runs = [(at, _dressed(a, f) if k == 0 or a.keys() & {SIZE, STYLE, COLOR} else dict(a))
            for k, (at, a) in enumerate(text_runs(c.payload))]
    if "scripts" in f and runs:
        base = {k: v for k, v in runs[0][1].items() if k != SCRIPT}
        n = len(ch[i + 1].payload or b"")
        cuts = {0: 0}
        for lo, hi, way in f["scripts"] or []:
            if 0 <= lo < hi <= n:
                cuts[lo] = way
                cuts.setdefault(hi, 0)
        # as Prism writes them: the first run holds everything, the others what changes
        runs = [(at, {**(base if at == 0 else {}), **({SCRIPT: way & 0xFFFFFFFF} if at or way else {})})
                for at, way in sorted(cuts.items()) if at < n or at == 0]
    out = bytearray(struct.pack("<H", len(runs)))
    for at, attrs in runs:
        out += struct.pack("<HI", len(attrs), at)
        for k, v in attrs.items():
            out += struct.pack("<HI", k, v)
    c.payload = bytes(out)


def _store(ch: list[Chunk]):
    """(its chunk, the property store, what follows it) or None."""
    c = next((c for c in ch if c.tag == P.TAG and c.payload), None)
    if c is None:
        return None
    v, _raw, tail = P.decode_payload(c.payload)
    return (c, v, tail) if isinstance(v, P.Dict) else None


def _items(v, name: str) -> list:
    arr = v.get(name) if isinstance(v, P.Dict) else None
    return arr.items if isinstance(arr, P.Array) else []


def _set(d, name: str, rgba: tuple[int, int, int, int]) -> bool:
    old = d.get(name) if isinstance(d, P.Dict) else None
    if not isinstance(old, P.Scalar) or len(old.raw) != 4:
        return False
    old.raw = bytes(rgba)
    return True


def _labels(ch: list[Chunk], which: int, f: dict) -> bool:
    mine = [c for c in F.axis_settings(ch) if c.payload and len(c.payload) > 46][3 * which:3 * which + 3]
    for c in mine:
        p = bytearray(c.payload)
        for key, bit in (("bold", 1), ("italic", 2)):
            if key in f:
                p[42] = p[42] | bit if f[key] else p[42] & ~bit & 0xFF
        if f.get("color"):
            p[44:47] = bytes(_rgb(f["color"])[:3])
        c.payload = bytes(p)
    if f.get("color") and mine and (st := _store(ch)) is not None:  # Prism draws this colour, +44 is a copy
        c, v, tail = st
        axes = _items(v, "IPGAxis_Array")
        for seg in axes[which].items if which < len(axes) and isinstance(axes[which], P.Array) else []:
            _set(seg, "IPGAxSeg::textcolor", _rgb(f["color"]))
        c.payload = P.encode_payload(v, 6, tail)
    return bool(mine)


def _words(ch: list[Chunk], tid: int, f: dict, notes: list[str]) -> dict:
    """The text's words; returns f with the places of its raised and lowered characters in them."""
    i = TX.index(ch, tid)
    text = formatting.worded(TX.read(ch, i), f)
    if "text" in f:
        if not TX.encodable(text):
            notes.append("text: characters no single Windows code page holds (shown as ?)")
        TX.set_text(ch, tid, str(text))
    return {**f, "scripts": rich.scripts(text)} if "scripts" in f else f


def write(ch: list[Chunk], fmt: dict, turned: bool, place, notes: list[str]) -> None:
    """The canvas formatting fmt holds. turned: the values are on the stored X axis. place(i): data set i's plot, its
    place among the graph's. What could not be written goes to notes."""
    texts = {k: v for k, v in (fmt.get("texts") or {}).items() if isinstance(v, dict) and v}
    objects = list(_objects(ch))
    entries = [(c, tid, plot) for kind, c, tid, plot in objects if kind == ENTRY]
    boxes = {tid: c for kind, c, tid, _ in objects if kind == TEXT}
    heads = [c for k, c in enumerate(ch) if c.tag == 0x8028 and c.payload and len(c.payload) > 58]
    left: set[str] = set()
    for key, f in sorted(texts.items(), key=lambda kv: kv[0] != "legend"):  # the whole legend first, then its entries
        kind, _, rest = key.partition(".")
        targets: list[tuple[Chunk | None, int | None]] = []
        if key in ("x.labels", "y.labels"):
            which = int(turned) if kind == "x" else int(not turned)
            if f.keys() & {"bold", "italic", "color"} and not _labels(ch, which, f):
                left |= f.keys() & LABELS
            left |= f.keys() - LABELS
            continue
        if key == "title":
            tid = TX.graph_title_id(ch)
            targets = [(boxes.get(tid), tid)]
        elif key in ("x.title", "y.title"):
            tid = TX.axis_title_id(ch, int(turned) if kind == "x" else int(not turned))
            targets = [(boxes.get(tid), tid)]
        elif key == "legend":
            targets = [(c, tid) for c, tid, _ in entries]
        elif kind == "legend" and rest.isdigit():
            i = int(rest)
            at = place(i)
            head = heads[at] if at is not None and at < len(heads) else None
            plot = struct.unpack_from("<H", head.payload, 0)[0] if head is not None else None
            targets = [(c, tid) for c, tid, p in entries if p == plot and plot is not None]
            if targets and "text" in f:
                q = bytearray(head.payload)
                q[58] &= ~OWN_TEXT & 0xFF
                head.payload = bytes(q)
        targets = [(c, tid) for c, tid in targets if tid is not None and TX.index(ch, tid) is not None]
        if not targets:
            left |= f.keys()
            continue
        left |= f.keys() - WRITTEN
        for c, tid in targets:
            f = _words(ch, tid, f, notes)
            if f.keys() & {"bold", "italic", "color", "size", "scripts"}:
                _look(ch, tid, f)
            left |= {k for k in ("dx", "dy") if formatting._num(f.get(k))}
            if f.get("scripts"):
                left.add("scripts")
    _say(left, notes)
    _colors(ch, fmt, notes)


def _say(left: set[str], notes: list[str]) -> None:
    for keys, what in (({"dx", "dy"}, "texts moved on the graph"), ({"size"}, "text sizes changed on the graph"),
                       ({"bold", "italic", "underline", "color", "family", "text"}, "text styles changed on the graph"),
                       ({"align", "spacing", "angle"}, "texts aligned, turned or with another line spacing"),
                       ({"scripts"}, "raised and lowered characters (Prism shows them on the line)")):
        if left & keys:
            notes.append(what)


def _colors(ch: list[Chunk], fmt: dict, notes: list[str]) -> None:
    """The colours of the axes and the page: in the property store, with copies in the axes' 0x0023."""
    if fmt.get("plot_fill"):  # no file with a filled plotting area shows how Prism stores it
        notes.append("the plotting area's colour")
    if not any(fmt.get(k) for k in ("axis_color", "background")):
        return
    st = _store(ch)
    if st is None:
        notes.append("background or axis colours")
        return
    store, v, tail = st
    objects = [k for k, c in enumerate(ch) if c.tag == 0x8020 and c.payload]
    items = _items(v, "SEDObject_Array")
    paired = len(items) == len(objects)
    for n, k in enumerate(objects):
        kind = struct.unpack_from("<H", ch[k].payload, 0)[0]
        own = itertools.takewhile(lambda x: x.tag != 0x8020, ch[k + 1:])
        if kind == AXIS_LINE and fmt.get("axis_color") and paired:
            rgba = _rgb(fmt["axis_color"])
            _set(items[n], "PCFF_LineStyle::linecolor", rgba)
            for x in own:
                if x.tag == 0x0023 and x.payload and len(x.payload) >= 26:
                    x.payload = x.payload[:4] + bytes(rgba[:3]) + x.payload[7:]
    if fmt.get("background") and not _set(v, "PCFF_Graph::bkgndcolor", _rgb(fmt["background"])):
        notes.append("the page's background colour")
    store.payload = P.encode_payload(v, 6, tail)
