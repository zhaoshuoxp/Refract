"""The "Number at risk" table below a survival graph (E-risk-table).

Prism keeps it in three chunks of the graph: 0x2018 (its settings: +12 bit 0x0400 is set while the table is
hidden, +44 and +160 are the numbers' and the title's size), 0x201A (the counts it wrote last) and 0x2019 (the
cells it drew last). The counts are taken from the data here, one column per number on the X axis: the subjects
followed at least that long, and in brackets those censored before it. The places are those of the one Prism
export with a visible table.
"""

from __future__ import annotations

import struct

TAG_SETTINGS = 0x2018
HIDDEN = 0x0400
TITLE = "Number at risk (number censored)"
PITCH = 151 * 0.12  # row to row at 10 pt; stored in 1/600 inch
TITLE_ROW = 22.2
GAP = 8.7  # X title -> the table
TITLE_BASE = 15.9
PAD = 5.1  # a column's text -> the rules
LABEL_PAD = 7.3  # a group's name -> the rules


def settings(chunks) -> dict | None:
    """{"size", "title_size"} of a table that is shown."""
    p = next((c.payload for c in chunks if c.tag == TAG_SETTINGS and c.payload), b"")
    if len(p) < 164 or struct.unpack_from("<I", p, 12)[0] & HIDDEN:
        return None
    size, title = struct.unpack_from("<f", p, 44)[0], struct.unpack_from("<f", p, 160)[0]
    return {"size": size if 4 <= size <= 72 else 10.0, "title_size": title if 4 <= title <= 72 else 14.0}


def groups(t) -> list[list[tuple[float, int]]]:
    """Each data set's subjects: (time, 1 died / 0 censored)."""
    from ..stats.survival import _subjects
    from .build import _num

    x = t.x_values()
    out = []
    for j in range(len(t.datasets)):
        times, events = _subjects(x, [_num(v) for v in t.values(j, 0)])
        out.append([(float(a), int(b)) for a, b in zip(times, events, strict=True)])
    return out


def counts(subjects: list[tuple[float, int]], at: float) -> tuple[int, int]:
    return sum(t >= at for t, _ in subjects), sum(t < at and not e for t, e in subjects)


def place(g, ticks: list[tuple[float, float, str]], below: float) -> dict:
    """The table's texts and rules, from the plot's top left; ticks: (x, value, number), below: where the X
    title ends. {"box", "texts": [(x, baseline, text, colour, size)], "rules": [(x0, y0, x1, y1)]}"""
    from . import qt
    from .model import TextStyle

    r = g.risk
    size = r["size"]
    m = qt._metrics(qt._sfont(g, TextStyle(size=size, bold=True), size, True))
    pitch, top = PITCH * size / 10, below + GAP
    first = top + TITLE_ROW * r["title_size"] / 14
    shown = g.series if len(g.series) == len(r["groups"]) else \
        [s for s in g.series if s.title or s.kind == "steps"][:len(r["groups"])]
    texts, wide = [], {}
    for k, subjects in enumerate(r["groups"]):
        y = first + (k + 0.5) * pitch + m.capHeight() / 2
        ink = shown[k].color if k < len(shown) else (0, 0, 0, 255)
        for x, at, _number in ticks:
            text = "{} ({})".format(*counts(subjects, at))
            w = qt.text_width(m, text)
            wide[x] = max(wide.get(x, 0.0), w)
            texts.append((x - w / 2, y, text, ink, size))
    foot = first + (len(r["groups"]) + 0.5) * pitch + m.capHeight() / 2
    for x, _at, number in ticks:
        w = qt.text_width(m, number)
        wide[x] = max(wide.get(x, 0.0), w)
        texts.append((x - w / 2, foot, number, (0, 0, 0, 255), size))
    start, end = min(ticks)[0], max(ticks)[0]
    left, right = start - wide[start] / 2 - PAD, end + wide[end] / 2 + PAD
    names = [s.title for s in shown]
    for k, name in enumerate(names):
        w = qt.text_width(m, name)
        texts.append((left - LABEL_PAD - w, first + (k + 0.5) * pitch + m.capHeight() / 2, name, shown[k].color, size))
    edge = left - 2 * LABEL_PAD - max((qt.text_width(m, n) for n in names), default=0.0)
    line, bottom = first + len(r["groups"]) * pitch, first + (len(r["groups"]) + 1) * pitch
    big = qt._metrics(qt._sfont(g, TextStyle(size=r["title_size"], bold=True), r["title_size"], True))
    texts.append((left, top + TITLE_BASE * r["title_size"] / 14, TITLE, (0, 0, 0, 255), r["title_size"]))
    return {"box": (edge, top, max(right, left + qt.text_width(big, TITLE)), bottom), "texts": texts,
            "rules": [(edge, line, right, line), (left, first, left, bottom)]}


def draw(p, g, lay) -> None:
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QPen

    from . import qt
    from .model import TextStyle

    left, top = lay.plot[0], lay.plot[1]
    p.setPen(QPen(qt._qcolor((0, 0, 0, 255)), 0.72))
    for x0, y0, x1, y1 in lay.risk["rules"]:
        p.drawLine(QPointF(left + x0, top + y0), QPointF(left + x1, top + y1))
    for x, y, text, rgba, size in lay.risk["texts"]:
        qt.set_font(p, qt._sfont(g, TextStyle(size=size, bold=True), size, True))
        p.setPen(qt._qcolor(rgba))
        qt.draw_text(p, left + x, top + y, text)


def switch(g, t, shown) -> None:
    """Show (True) or hide (False) the table of a survival graph; None: as it is."""
    if shown is True and g.risk is None and t is not None and t.kind == "survival":
        g.risk = {"size": 10.0, "title_size": 14.0, "groups": groups(t)}
    elif shown is False:
        g.risk = None
