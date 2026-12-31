"""Prism layouts read for display (docs/format/findings.md, phase 4 batch 8).

A layout's PCFF blob holds one 0x8020 container per placed object. For a
placed graph:
  0x8020 payload: u16, then three rectangles of 4 x i16 (left, top, right,
                  bottom) in 1/600 inch from the paper's corner; the first is
                  the object's selection frame, the third (60 further in on
                  each side) the graph's own area
  0x002f (child): u16 fenID of the graph sheet
  0x0030 (child): u16 x 2, the graph's own size in 1/600 inch
The graph is drawn at area / own size (the scale is the same both ways). Its
own size is the box around its visible objects' frames, 24 wider on each side,
so the plot's place in it is known (E-layoutpage: the axes of a six-graph
layout within 0.07 inch of a Prism 11 screenshot). Against Prism's own PDF exports of 26 corpus layouts the drawing
scores a median SSIM of 0.70 (tools/layout_corpus.py); what differs is the
graphs themselves (phase 5), the placement agrees. The page is the placed
objects' bounding box plus a margin, as Prism exports a layout, or with
paper=True the whole sheet, as Prism shows it: US Letter, on its side when the
graphs only fit that way (the stored paper size is not decoded).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

from ..formats.pcff import walker as W
from ..model.document import Project
from . import from_prism, qt
from .page import Page, Placement

UNIT = 72 / 600  # 1/600 inch -> points
MARGIN = 6.0
OWN_PAD = 24  # 1/600 inch: a graph's own size around its objects' frames
PAPER = (612.0, 792.0)


@dataclass
class Placed:
    fen: int | None
    frame: tuple[float, float, float, float]  # points
    own: tuple[float, float] | None  # the graph's own size, points
    area: tuple[float, float, float, float] | None = None  # the graph inside its frame, points


def placed(blob: bytes) -> list[Placed]:
    chunks = W.parse(blob)
    out: list[Placed] = []
    for i, c in enumerate(chunks):
        if c.tag != 0x8020 or not c.payload or len(c.payload) < 10:
            continue
        rect = struct.unpack_from("<4h", c.payload, 2)
        fen = own = None
        for x in chunks[i + 1:]:
            if x.depth <= c.depth:
                break
            if x.depth != c.depth + 1 or x.payload is None:
                continue
            if x.tag == 0x002F and len(x.payload) >= 2:
                fen = struct.unpack_from("<H", x.payload)[0]
            elif x.tag == 0x0030 and len(x.payload) >= 4:
                w, h = struct.unpack_from("<HH", x.payload)
                own = (w * UNIT, h * UNIT)
        area = struct.unpack_from("<4h", c.payload, 18) if len(c.payload) >= 26 else None
        if area is not None and not (rect[0] <= area[0] < area[2] <= rect[2] and rect[1] <= area[1] < area[3] <= rect[3]):
            area = None
        out.append(Placed(fen, tuple(v * UNIT for v in rect), own, tuple(v * UNIT for v in area) if area else None))
    return out


def _plot_in_own(blob: bytes, own: tuple[float, float]) -> tuple[float, float] | None:
    """The plot's top-left corner in the graph's own area (points); None when
    the stored objects do not make up the stored size."""
    chunks = W.parse(blob)
    rect = from_prism.plot_rect(chunks)
    boxes = [struct.unpack_from("<4h", c.payload, 2) for c in chunks
             if c.tag == 0x8020 and c.payload and len(c.payload) > 28 and not c.payload[28] & 0x02]
    if rect is None or not boxes:
        return None
    x0, y0 = min(b[0] for b in boxes) - OWN_PAD, min(b[1] for b in boxes) - OWN_PAD
    w, h = max(b[2] for b in boxes) + OWN_PAD - x0, max(b[3] for b in boxes) + OWN_PAD - y0
    if abs(w * UNIT - own[0]) > 1 or abs(h * UNIT - own[1]) > 1:
        return None
    return (rect[0] - x0) * UNIT, (rect[1] - y0) * UNIT


def _paper(items: list[Placement]) -> tuple[float, float]:
    right, bottom = max(it.box[2] for it in items), max(it.box[3] for it in items)
    w, h = PAPER
    if right > w and right <= h and bottom <= w:
        w, h = h, w
    return max(w, right + MARGIN), max(h, bottom + MARGIN)


def page(project: Project, index: int, archive, paper: bool = False, draw=None) -> Page:
    """The layout's graphs placed as Prism places them (graphs Refract cannot
    draw, and other objects, are listed in page.notes). draw(i) gives a graph of the
    project as it is shown now (Document.prism_graph); without it, as the file has it."""
    lay = project.layouts[index]
    if not lay.blob or lay.blob[:8] != b"PCFFGRA4":
        raise NotImplementedError("this layout is not stored as PCFF")
    by_fen = {g.fen: i for i, g in enumerate(project.graphs) if g.fen is not None}
    items: list[Placement] = []
    notes: list[str] = []
    graphs = {}
    for obj in placed(lay.blob):
        if obj.fen is None or obj.fen not in by_fen:
            notes.append("an object that is not a graph of this project (text, picture or table)")
            continue
        gi = by_fen[obj.fen]
        try:
            if gi not in graphs:
                graphs[gi] = draw(gi) if draw is not None else from_prism.graph(project, gi, archive)
            g = graphs[gi]
        except NotImplementedError as e:
            notes.append(f"graph {project.graphs[gi].title!r}: {e}")
            continue
        x0, y0, x1, y1 = obj.area or obj.frame
        if obj.own and obj.own[0] > 0 and obj.own[1] > 0:
            k = min((x1 - x0) / obj.own[0], (y1 - y0) / obj.own[1])
            at = _plot_in_own(project.graphs[gi].blob, obj.own) if obj.area else None
            if at is not None:  # the plot where Prism has it, whatever room Refract leaves around it
                gl = qt.layout(g)
                x0, y0 = x0 + (at[0] - gl.plot[0]) * k, y0 + (at[1] - gl.plot[1]) * k
        else:
            gl = qt.layout(g)
            k = min((x1 - x0) / gl.width, (y1 - y0) / gl.height)
        items.append(Placement(g, x0, y0, k, key=gi))
    if not items:
        return Page(*PAPER, [], notes or ["no graphs placed"]) if paper else Page(200, 100, [], notes or ["no graphs placed"])
    if paper:
        return Page(*_paper(items), items, notes)
    left = min(it.box[0] for it in items) - MARGIN
    top = min(it.box[1] for it in items) - MARGIN
    for it in items:
        it.x -= left
        it.y -= top
    width = max(it.box[2] for it in items) + MARGIN
    height = max(it.box[3] for it in items) + MARGIN
    return Page(width, height, items, notes)
