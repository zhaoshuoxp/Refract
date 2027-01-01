"""Refract's own icons, drawn here (no third-party artwork): solid little
pictures with a few plain colours, for the toolbar, the side bar and the bar
below. Each is a drawing on a 20-unit square in the current palette."""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF

from . import look

GREEN, RED, BLUE, YELLOW, ORANGE = "#4fb477", "#e2643f", "#5bb8ea", "#f2c744", "#ef8b3a"
PURPLE = "#a56bd0"


def _c(name) -> QColor:
    return name if isinstance(name, QColor) else QColor(name) if name.startswith("#") else look.color(name)


def _pen(p: QPainter, c, w: float = 1.4, cap=Qt.RoundCap) -> None:
    pen = QPen(_c(c), w)
    pen.setJoinStyle(Qt.RoundJoin)
    pen.setCapStyle(cap)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)


def _line(p, *pts) -> None:
    p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in pts]))


def _fill(p, c, *pts) -> None:
    p.setPen(Qt.NoPen)
    p.setBrush(_c(c))
    p.drawPolygon(QPolygonF([QPointF(x, y) for x, y in pts]))


def _rect(p, c, x, y, w, h, r=0.0) -> None:
    p.setPen(Qt.NoPen)
    p.setBrush(_c(c))
    p.drawRoundedRect(QRectF(x, y, w, h), r, r)


def _dot(p, c, x, y, r) -> None:
    p.setPen(Qt.NoPen)
    p.setBrush(_c(c))
    p.drawEllipse(QPointF(x, y), r, r)


def _sheet(p, x=3.0, y=1.5, w=14.0, h=17.0, fold=4.0) -> None:
    """A white page with a turned corner; an edge keeps it visible on light bars."""
    _fill(p, "paper", (x, y), (x + w - fold, y), (x + w, y + fold), (x + w, y + h), (x, y + h))
    _pen(p, "edge", 0.8)
    _line(p, (x, y), (x + w - fold, y), (x + w, y + fold), (x + w, y + h), (x, y + h), (x, y))
    _line(p, (x + w - fold, y), (x + w - fold, y + fold), (x + w, y + fold))


def _card(p, x, y, w, h) -> None:
    _rect(p, "paper", x, y, w, h, 1.2)
    _pen(p, "edge", 0.8)
    p.drawRoundedRect(QRectF(x, y, w, h), 1.2, 1.2)


def _plus(p, x, y, r=4.0, c=GREEN, w=2.6) -> None:
    _pen(p, c, w, Qt.FlatCap)
    _line(p, (x - r, y), (x + r, y))
    _line(p, (x, y - r), (x, y + r))


def _glyph(p, ch, size=15.0, c="ink", *, serif=True, bold=False, italic=False, under=False, box=(0, 0, 20, 20)) -> None:
    f = QFont("Times New Roman" if serif else "Helvetica")
    f.setPixelSize(int(size))
    f.setBold(bold)
    f.setItalic(italic)
    f.setUnderline(under)
    p.setFont(f)
    p.setPen(_c(c))
    p.drawText(QRectF(*box), Qt.AlignCenter, ch)


def _arrow_head(p, c, tip, back, half) -> None:
    (x, y), (dx, dy) = tip, back
    n = (dx * dx + dy * dy) ** 0.5 or 1.0
    px, py = -dy / n * half, dx / n * half
    _fill(p, c, (x, y), (x - dx + px, y - dy + py), (x - dx - px, y - dy - py))


def _bars(p, x, base, heights, colors, w=2.4, gap=0.8) -> None:
    for h, c in zip(heights, colors, strict=True):
        _rect(p, c, x, base - h, w, h)
        x += w + gap


# ------------------------------------------------------------------ sheets
def tables(p):
    _card(p, 2, 2.5, 16, 15)
    _rect(p, BLUE, 2.6, 3.1, 14.8, 3.6)
    _rect(p, "#9fb6c4", 2.6, 3.1, 4.2, 13.8)
    _pen(p, "edge", 0.8)
    for x in (6.8, 12.1):
        _line(p, (x, 2.5), (x, 17.5))
    for y in (6.7, 10.3, 13.9):
        _line(p, (2, y), (18, y))


def infos(p):
    _dot(p, "paper", 10, 10, 8)
    _pen(p, "edge", 0.8)
    p.drawEllipse(QPointF(10, 10), 8, 8)
    _glyph(p, "i", 14, "#2f7fc2", bold=True)


def results(p):
    _rect(p, BLUE, 1.6, 1.6, 14, 14, 2)
    _card(p, 4, 4, 14.4, 14.4)
    _pen(p, "#3b4148", 1.7, Qt.FlatCap)
    for y in (9.2, 13.2):
        _line(p, (7, y), (15.4, y))


def graphs(p):
    _card(p, 2, 2, 16, 16)
    _pen(p, "#7b828b", 1.1)
    _line(p, (4.6, 4), (4.6, 15.4), (16, 15.4))
    _pen(p, PURPLE, 1.3)
    _line(p, (5.6, 13), (8.2, 7), (12, 12.4), (15.4, 6.2))


def layouts(p):
    _card(p, 2, 2, 16, 16)
    _bars(p, 4, 9.6, (3, 5), (BLUE, RED), 2, 0.6)
    _pen(p, "#7b828b", 1.0)
    for y in (4.6, 6.6, 8.6):
        _line(p, (11, y), (16, y))
    _bars(p, 11, 16.4, (3.4, 5.2), (GREEN, BLUE), 2, 0.6)
    _pen(p, PURPLE, 1.1)
    _line(p, (4, 16), (6, 12.6), (8.8, 15.4))


# -------------------------------------------------------------- file, sheet
def new_project(p):
    _sheet(p)


def open_(p):
    _rect(p, YELLOW, 2, 2.5, 12, 15.5, 1)
    _fill(p, "#fbe08a", (5.4, 5), (14.6, 3), (14.6, 18.6), (5.4, 18))
    _pen(p, GREEN, 2.4, Qt.FlatCap)
    _line(p, (8.6, 10.6), (15, 10.6))
    _arrow_head(p, GREEN, (19, 10.6), (4.4, 0), 3.8)


def save(p):
    _fill(p, "#a9a6c8", (2, 2), (16, 2), (18, 4), (18, 18), (2, 18))
    _rect(p, "paper", 5, 2, 10, 6.6)
    _pen(p, "#7d7a9c", 0.9)
    for y in (4, 6):
        _line(p, (6.4, y), (13.6, y))
    _rect(p, "#55536f", 5.6, 11.4, 8.8, 6.6)
    _rect(p, "#d5d3e8", 7, 12.8, 2.4, 5.2)


def save_as(p):
    save(p)
    _rect(p, "paper", 5, 2, 10, 6.6)
    for x in (7, 10, 13):
        _dot(p, "#55536f", x, 5.3, 0.9)


def new_table(p):
    tables(p)
    _plus(p, 15, 15, 4.2)


def new_graph(p):
    _pen(p, "ink", 1.5, Qt.FlatCap)
    _line(p, (3, 2), (3, 17), (18.5, 17))
    _plus(p, 11, 8.6, 5, w=3)


def new_layout(p):
    layouts(p)
    _plus(p, 15, 15, 4.2)


def add(p):
    _plus(p, 10, 10, 7, w=3.6)


def plus(p):
    _pen(p, "muted", 1.2)
    p.drawEllipse(QPointF(10, 10), 7, 7)
    _line(p, (6.4, 10), (13.6, 10))
    _line(p, (10, 6.4), (10, 13.6))


def delete(p):
    _pen(p, RED, 1.5)
    _line(p, (2.8, 5), (17.2, 5))
    _line(p, (7.4, 5), (7.4, 2.4), (12.6, 2.4), (12.6, 5))
    _line(p, (4.6, 5), (5.4, 18), (14.6, 18), (15.4, 5))
    for x in (8, 10, 12):
        _line(p, (x, 8), (x, 15.4))


def undo(p, mirror=False):
    if mirror:
        p.translate(20, 0)
        p.scale(-1, 1)
    _pen(p, "ink", 1.7)
    p.drawArc(QRectF(3, 3.6, 14, 14), 140 * 16, 275 * 16)
    _arrow_head(p, "ink", (3.0, 3.2), (-3.6, -3.4), 3.4)


# ---------------------------------------------------------------- clipboard
def cut(p):
    _pen(p, "ink", 1.6)
    _line(p, (7.6, 12), (15.6, 2.4))
    _line(p, (12.4, 12), (4.4, 2.4))
    p.drawEllipse(QPointF(5.6, 14.6), 2.6, 2.6)
    p.drawEllipse(QPointF(14.4, 14.6), 2.6, 2.6)


def copy(p):
    _fill(p, BLUE, (2, 1.5), (9, 1.5), (12.4, 5), (12.4, 14), (2, 14))
    _sheet(p, 7.4, 6, 10.6, 12.6, 3.4)


def copy_graph(p):
    _card(p, 2, 2, 12, 12)
    _bars(p, 4, 12, (4, 7, 5), (RED, YELLOW, GREEN), 2, 0.8)
    _pen(p, BLUE, 1.5)
    p.drawRoundedRect(QRectF(6.4, 6.4, 12, 12), 1.2, 1.2)


def paste(p):
    _rect(p, RED, 2.6, 2.6, 14.8, 16.2, 1.6)
    _rect(p, "paper", 5, 5.4, 10, 11)
    _rect(p, "#8d949c", 6.6, 1.2, 6.8, 3.6, 1)
    _pen(p, "#7b828b", 1.0)
    for y in (8, 10.6, 13.2):
        _line(p, (6.6, y), (13.4, y))


# ----------------------------------------------------------------- analysis
def _axes(p):
    _pen(p, "ink", 1.2, Qt.FlatCap)
    _line(p, (2.6, 1.8), (2.6, 17.4), (18.4, 17.4))


def _curve(p, *c, color=RED, w=1.5):
    _pen(p, color, w)
    path = QPainterPath(QPointF(*c[0]))
    path.cubicTo(*(QPointF(*q) for q in c[1:]))
    p.drawPath(path)


def fit_line(p):
    _axes(p)
    _pen(p, RED, 1.5)
    _line(p, (3.6, 16), (17, 3))
    for x, y in ((6.4, 10.4), (9.6, 12.4), (12, 6), (15.4, 7.6)):
        _dot(p, "ink", x, y, 0.95)


def fit_curve(p):
    _axes(p)
    _curve(p, (3.6, 16), (5, 7), (10, 4.4), (17.4, 3.6))
    for x, y in ((5, 9.6), (9, 9), (11.4, 3.2), (15.4, 6.2)):
        _dot(p, "ink", x, y, 0.95)


def fit_sigmoid(p):
    _axes(p)
    _curve(p, (4, 15.4), (13.4, 15.4), (8, 3.6), (17.4, 3.6))


def interpolate(p):
    _axes(p)
    _curve(p, (4, 3.6), (12, 3.6), (9, 14.6), (17.6, 14.6))
    _pen(p, "ink", 1.1)
    _line(p, (3, 9), (10.6, 9), (10.6, 14))
    _arrow_head(p, "ink", (10.6, 17), (0, 3.4), 1.9)


def params(p):
    results(p)
    _pen(p, "paper", 3.6)
    _line(p, (9, 17.4), (17, 9.4))
    _pen(p, ORANGE, 2.2)
    _line(p, (9.6, 16.8), (17, 9.4))


def analysis_table(p):
    _rect(p, "#b0523a", 5, 6, 13.4, 12.4)
    _pen(p, "bar", 1.0, Qt.FlatCap)
    for x in (9.4, 13.8):
        _line(p, (x, 6), (x, 18.4))
    for y in (10, 14.2):
        _line(p, (5, y), (18.4, y))
    _fill(p, BLUE, (1.4, 1.6), (9.4, 1.6), (9.4, 8.8), (5.8, 8.8), (5.8, 5.4), (1.4, 5.4))


def magic(p):
    _pen(p, "ink", 2.4)
    _line(p, (3, 17.4), (11.6, 8.8))
    for (x, y), r in (((14, 5.6), 3.6), ((17.6, 11), 1.8), ((8.4, 3.4), 1.8)):
        _fill(p, YELLOW, (x, y - r), (x + r * 0.28, y - r * 0.28), (x + r, y), (x + r * 0.28, y + r * 0.28),
              (x, y + r), (x - r * 0.28, y + r * 0.28), (x - r, y), (x - r * 0.28, y - r * 0.28))


# ------------------------------------------------------------------- change
def graph_type(p):
    _card(p, 1.6, 7, 12.4, 11.4)
    _bars(p, 3.6, 16.8, (5, 8, 3.6), (GREEN, RED, YELLOW), 2.2, 0.9)
    _pen(p, RED, 1.7)
    p.drawArc(QRectF(6.4, 2, 10.4, 10.4), 150 * 16, -150 * 16)
    _arrow_head(p, RED, (16.8, 12), (0, 4.4), 3)


def format_graph(p):
    _card(p, 2.4, 1.6, 15.2, 16.8)
    _bars(p, 4.6, 9, (3, 5, 2.4), (YELLOW, RED, YELLOW), 2.8, 1.1)
    _bars(p, 4.6, 16.8, (4.6, 2.6, 5.4), (RED, YELLOW, RED), 2.8, 1.1)


def format_axes(p):
    _card(p, 1.6, 4.4, 13, 14)
    _bars(p, 3.6, 16.6, (6, 9, 4), (RED, GREEN, YELLOW), 2.4, 0.9)
    _pen(p, "ink", 1.4)
    _line(p, (12, 8), (18, 2))
    _arrow_head(p, "ink", (19, 1), (2.6, -2.6), 2.2)


def colors(p):
    _pen(p, "ink", 1.3, Qt.FlatCap)
    _line(p, (2.4, 1.6), (2.4, 18), (11, 18))
    _bars(p, 4, 17, (9, 13, 6), (GREEN, RED, YELLOW), 2.4, 0.4)
    for (x, y), c in zip(((13.4, 4), (17, 4), (13.4, 8), (17, 8), (13.4, 12), (17, 12)),
                         (GREEN, YELLOW, ORANGE, RED, BLUE, PURPLE), strict=True):
        _rect(p, c, x - 1.5, y - 1.5, 3, 3)


def background(p):
    _rect(p, BLUE, 6, 6, 13, 13)
    _rect(p, "paper", 8, 8, 9, 9)
    p.save()
    p.translate(7.4, 8)
    p.rotate(-38)
    _rect(p, "#8d8aa8", -4.4, -3.8, 8.8, 8.4, 1)
    _rect(p, "#c9c7de", -4.4, -3.8, 8.8, 2.4, 1)
    p.restore()
    _dot(p, BLUE, 3, 14.4, 1.8)


# ------------------------------------------------------------------ arrange
def _stack(p, front, back):
    _rect(p, back, 7, 7, 11, 11)
    _rect(p, "bar", 4, 4, 11.6, 11.6)
    _rect(p, back, 4.6, 4.6, 10.4, 10.4)
    _rect(p, "bar", 1, 1, 11.6, 11.6)
    _rect(p, front, 1.4, 1.4, 10.6, 10.6)


def to_front(p):
    _stack(p, BLUE, "muted")


def to_back(p):
    _rect(p, BLUE, 7.4, 7.4, 11, 11)
    _rect(p, "bar", 4, 4, 11.6, 11.6)
    _rect(p, "muted", 4.6, 4.6, 10.4, 10.4)
    _rect(p, "bar", 1, 1, 11.6, 11.6)
    _rect(p, "muted", 1.4, 1.4, 10.6, 10.6)


def page_size(p):
    _card(p, 3, 1.5, 14, 17)
    _rect(p, BLUE, 6.4, 5.4, 7.2, 9)


def align(p):
    _pen(p, "ink", 1.4, Qt.FlatCap)
    _line(p, (2.4, 1.6), (2.4, 18.4))
    for y, w in ((2.6, 9), (8, 15), (13.4, 7)):
        _rect(p, BLUE, 3.6, y, w, 4)


def distribute(p):
    _pen(p, "ink", 1.5, Qt.FlatCap)
    for y in (2.4, 17.6):
        _line(p, (2, y), (18, y))
    _rect(p, BLUE, 4.4, 8, 11.2, 4)
    _pen(p, "ink", 1.2)
    _line(p, (10, 4), (10, 7))
    _line(p, (10, 13), (10, 16))


def arrange_grid(p):
    for x in (2, 11):
        for y in (2, 11):
            _rect(p, BLUE, x, y, 7, 7, 0.8)


def add_graph(p):
    graphs(p)
    _plus(p, 15, 15, 4.2)


def edit_layout(p):
    """The layout, with a pencil across its corner."""
    layouts(p)
    _pen(p, "card", 5.0)
    _line(p, (9.4, 17.4), (16.6, 10.2))
    _pen(p, "#f0a63c", 2.8, Qt.FlatCap)
    _line(p, (10.6, 16.2), (16.8, 10))
    _pen(p, "#4a4f57", 1.6)
    _line(p, (9.2, 17.6), (10, 16.8))


# --------------------------------------------------------------- draw, write
def significance(p):
    _pen(p, "ink", 1.4, Qt.FlatCap)
    _line(p, (2, 17), (2, 13), (18, 13), (18, 17))
    _pen(p, RED, 1.8)
    for dx, dy in ((0, 4), (3.5, 2), (3.5, -2)):
        _line(p, (10 - dx, 6.4 - dy), (10 + dx, 6.4 + dy))


def draw_line(p):
    _pen(p, "ink", 1.7)
    _line(p, (3, 17), (17, 3))


def draw_arrow(p):
    _pen(p, "ink", 1.7)
    _line(p, (3, 17), (14, 6))
    _arrow_head(p, "ink", (18, 2), (5, -5), 3.2)


def draw_rect(p):
    _pen(p, "ink", 1.6)
    p.drawRect(QRectF(2, 4.4, 16, 11.2))


def draw_ellipse(p):
    _pen(p, "ink", 1.6)
    p.drawEllipse(QRectF(2, 4, 16, 12))


def text_box(p):
    _glyph(p, "T", 20)


def boxed_text(p):
    _pen(p, "#9b98c0", 1.4)
    p.drawRect(QRectF(1.8, 1.8, 16.4, 16.4))
    _glyph(p, "T", 16)


def symbols(p):
    _glyph(p, "\u03b1", 21, box=(0, -2, 20, 20))


# --------------------------------------------------------------------- text
def bigger(p):
    _glyph(p, "A", 20, box=(-2, 0, 20, 20))
    _fill(p, RED, (15, 4.6), (19.4, 4.6), (17.2, 1))


def smaller(p):
    _glyph(p, "A", 15, box=(-2, 2, 20, 20))
    _fill(p, RED, (14, 5), (18.4, 5), (16.2, 8.6))


def _script(p, dy):
    _glyph(p, "x", 18, box=(-3, 0, 20, 18))
    _glyph(p, "2", 10, RED, box=(10, dy, 10, 10))


def text_color(p):
    _glyph(p, "A", 16, box=(0, -2.6, 20, 20))
    _rect(p, RED, 2, 15.6, 16, 3)


# -------------------------------------------------------------- export, help
def export(p):
    _card(p, 1, 7, 10.6, 11.6)
    _bars(p, 2.8, 17, (6, 3.4, 5), (GREEN, RED, YELLOW), 1.9, 0.6)
    _sheet(p, 9.6, 1, 9.4, 12, 2.6)
    _glyph(p, "pdf", 4.4, "#3b4148", serif=False, box=(9.6, 3.4, 9.4, 4.4))
    _glyph(p, "png", 4.4, "#3b4148", serif=False, box=(9.6, 7.2, 9.4, 4.4))
    _curve(p, (7.4, 16.4), (10.6, 18.6), (14, 17.8), (15.4, 14.8), color=RED, w=2)
    _arrow_head(p, RED, (16.8, 12), (1.8, -4), 2.6)


def print_(p):
    _rect(p, "paper", 5.4, 1.6, 9.2, 6)
    _rect(p, "#9aa1aa", 1.6, 6.6, 16.8, 8, 1.4)
    _dot(p, GREEN, 15.6, 9.2, 0.9)
    _card(p, 5.4, 11.4, 9.2, 7)


def scripts(p):
    _sheet(p)
    _glyph(p, "</>", 7.6, "#2f7fc2", serif=False, bold=True, box=(3, 5, 14, 12))


def guide(p):
    _dot(p, "ink", 10, 10, 8)
    _glyph(p, "?", 14, "bar", serif=False, bold=True)


def about(p):
    _pen(p, "ink", 1.5)
    p.drawEllipse(QPointF(10, 10), 7.6, 7.6)
    _glyph(p, "i", 13, bold=True)


# ---------------------------------------------------------------- bottom bar
def sidebar(p):
    _pen(p, "ink", 1.4)
    p.drawRoundedRect(QRectF(2, 3, 16, 14), 1.6, 1.6)
    _rect(p, "ink", 2.6, 3.6, 4.4, 12.8)
    _fill(p, "ink", (14.6, 6.4), (14.6, 13.6), (10, 10))


def theme(p):
    """A sun, half of it in the dark."""
    _pen(p, "ink", 1.5)
    for k in range(8):
        a = math.radians(45 * k)
        _line(p, (10 + 6.6 * math.cos(a), 10 + 6.6 * math.sin(a)), (10 + 8.6 * math.cos(a), 10 + 8.6 * math.sin(a)))
    _dot(p, YELLOW, 10, 10, 4.4)
    half = QPainterPath()
    half.moveTo(10, 5.6)
    half.arcTo(QRectF(5.6, 5.6, 8.8, 8.8), 90, 180)
    half.closeSubpath()
    p.fillPath(half, _c("ink"))


def theme_system(p):
    """A screen that is half light, half dark: the system's choice."""
    _rect(p, "paper", 2, 3, 16, 11, 1.4)
    _fill(p, "#3b4148", (18, 3.6), (18, 14), (4.4, 14))
    _pen(p, "ink", 1.3)
    p.drawRoundedRect(QRectF(2, 3, 16, 11), 1.4, 1.4)
    _line(p, (10, 14), (10, 17))
    _line(p, (6, 17.2), (14, 17.2))


def settings(p):
    """A cog."""
    path = QPainterPath()
    teeth, pts = 8, []
    for k in range(teeth):
        mid = 360 / teeth * k
        for off, r in ((-13, 6.2), (-9, 8.8), (9, 8.8), (13, 6.2)):
            a = math.radians(mid + off)
            pts.append(QPointF(10 + r * math.cos(a), 10 + r * math.sin(a)))
    path.addPolygon(QPolygonF(pts))
    path.closeSubpath()
    hole = QPainterPath()
    hole.addEllipse(QPointF(10, 10), 2.9, 2.9)
    p.fillPath(path.subtracted(hole), _c("ink"))


def _go(p, left):
    c = GREEN
    _fill(p, c, *(((15, 3), (15, 17), (5, 10)) if left else ((5, 3), (5, 17), (15, 10))))


def one_sheet(p):
    _pen(p, "ink", 1.3)
    _line(p, (4.6, 2.6), (12, 2.6), (15.4, 6), (15.4, 17.4), (4.6, 17.4), (4.6, 2.6))
    _line(p, (12, 2.6), (12, 6), (15.4, 6))


def gallery(p):
    _pen(p, "ink", 1.3)
    for x in (3, 11.4):
        for y in (3, 11.4):
            p.drawRect(QRectF(x, y, 5.6, 5.6))


def search(p):
    _pen(p, "muted", 1.6)
    p.drawEllipse(QPointF(8.4, 8.4), 5.2, 5.2)
    _line(p, (12.4, 12.4), (17, 17))


def _zoom(p, plus_):
    _pen(p, "ink", 1.5)
    p.drawEllipse(QPointF(8.4, 8.4), 5.8, 5.8)
    _line(p, (5.8, 8.4), (11, 8.4))
    if plus_:
        _line(p, (8.4, 5.8), (8.4, 11))
    _pen(p, ORANGE, 2.2)
    _line(p, (13, 13), (17.4, 17.4))


# ---------------------------------------------------- sheets, objects, texts
def highlight(p):
    _rect(p, YELLOW, 1.5, 13.6, 17, 4.6, 1)
    _fill(p, "ink", (11.6, 1.6), (17.6, 7.6), (10.4, 13.2), (6, 8.8))
    _fill(p, ORANGE, (5.4, 9.6), (9.6, 13.8), (4, 14.6))


def frozen(p):
    import math

    _pen(p, BLUE, 1.7)
    for k in range(3):
        a = math.radians(30 + 60 * k)
        dx, dy = math.cos(a), math.sin(a)
        _line(p, (10 - 8 * dx, 10 - 8 * dy), (10 + 8 * dx, 10 + 8 * dy))
        for s in (-1, 1):  # two short twigs near each end
            for t in (-1, 1):
                b = a + t * math.radians(50)
                x, y = 10 + s * 4.8 * dx, 10 + s * 4.8 * dy
                _line(p, (x, y), (x + s * 2.9 * math.cos(b), y + s * 2.9 * math.sin(b)))


def note(p):
    _fill(p, YELLOW, (2.4, 3), (17.6, 3), (17.6, 12.6), (12.6, 17.6), (2.4, 17.6))
    _fill(p, "#c9a02a", (17.6, 12.6), (12.6, 12.6), (12.6, 17.6))
    _pen(p, "#7d6a26", 1.1)
    for y, x in ((7, 14.6), (10, 14.6), (13, 10)):
        _line(p, (5, y), (x, y))


def paste_special(p):
    paste(p)
    _dot(p, "bar", 15, 15, 4.8)
    _pen(p, GREEN, 1.7)
    _line(p, (11.8, 13.4), (18, 13.4))
    _line(p, (12, 16.8), (18.2, 16.8))
    _arrow_head(p, GREEN, (19.4, 13.4), (2.8, 0), 1.9)
    _arrow_head(p, GREEN, (10.6, 16.8), (-2.8, 0), 1.9)


def resize(p):
    _bars(p, 3.4, 16.4, (5, 8, 6.4), (GREEN, RED, BLUE), 2.2, 0.8)
    _pen(p, "ink", 1.3)
    _line(p, (1.8, 6), (1.8, 18), (13.6, 18))
    _pen(p, ORANGE, 1.9)
    _line(p, (11.6, 8.4), (16.4, 3.6))
    _arrow_head(p, ORANGE, (18.4, 1.6), (3.2, -3.2), 2.5)
    _arrow_head(p, ORANGE, (9.8, 10.2), (-3, 3), 2.3)


def lock(p):
    _pen(p, "ink", 1.9)
    p.drawArc(QRectF(5.8, 1.8, 8.4, 11), 0, 180 * 16)
    _rect(p, YELLOW, 3.6, 8.4, 12.8, 9.6, 1.4)
    _dot(p, "#6b5410", 10, 12.2, 1.4)
    _rect(p, "#6b5410", 9.4, 12.4, 1.2, 3)


def _group(p, apart):
    a, b = ((2.6, 2.6), (10.6, 10.6)) if apart else ((3.4, 3.4), (8.6, 8.6))
    _rect(p, BLUE, *a, 7, 7, 0.8)
    _rect(p, RED, *b, 7, 7, 0.8)
    _pen(p, "ink", 1.1)
    if apart:
        _line(p, (12, 7.4), (17.4, 2))
        _line(p, (12.6, 2.6), (16.8, 6.8))
        return
    for x in (1.4, 16.4):
        for y in (1.4, 16.4):
            p.drawRect(QRectF(x, y, 2.2, 2.2))
    for x in (2.5, 17.5):
        _line(p, (x, 4.6), (x, 15.4))
        _line(p, (4.6, x), (15.4, x))


def letters(p):
    _bars(p, 2.4, 18, (6.6, 9.4, 6.6), (GREEN, RED, GREEN), 4.4, 0.9)
    for ch, x, y in (("b", 1.6, 2.6), ("a", 6.9, -0.4), ("b", 12.2, 2.6)):
        _glyph(p, ch, 9.6, bold=True, serif=False, box=(x, y, 6, 9))


def risk(p):
    _pen(p, "#3f7fd0", 1.7)
    _line(p, (2.4, 2.4), (6.4, 2.4), (6.4, 5), (11, 5), (11, 7.6), (17.6, 7.6))
    _pen(p, "ink", 1)
    _line(p, (2, 10.6), (18, 10.6))
    for x, ch in ((1, "9"), (7, "6"), (13, "2")):
        _glyph(p, ch, 8.6, bold=True, serif=False, box=(x, 11, 6, 8))


def insert_info(p):
    _dot(p, "#2f7fc2", 8.4, 8.6, 7)
    _glyph(p, "i", 12, "#ffffff", bold=True, box=(1.4, 1.4, 14, 14))
    _plus(p, 15.4, 15.4, 3.8, w=2.2)


def _rotate(p, left):
    if left:
        p.translate(20, 0)
        p.scale(-1, 1)
    _pen(p, GREEN, 1.8)
    p.drawArc(QRectF(3, 3.4, 13.4, 13.4), 150 * 16, -160 * 16)
    _arrow_head(p, GREEN, (16.4, 14.8), (0.6, 4), 2.8)
    if left:
        p.scale(-1, 1)
        p.translate(-20, 0)
    _glyph(p, "A", 9, bold=True, serif=False, box=(4.4, 6, 11, 11))


def text_align(p):
    _pen(p, "ink", 1.5)
    for y, x in ((3.4, 17), (7.8, 11.4), (12.2, 17), (16.6, 9)):
        _line(p, (3, y), (x, y))


def line_spacing(p):
    _pen(p, "ink", 1.5)
    for y in (3.6, 10, 16.4):
        _line(p, (8.6, y), (18, y))
    _pen(p, GREEN, 1.5)
    _line(p, (4, 5), (4, 15))
    _arrow_head(p, GREEN, (4, 1.8), (0, -3.6), 2.4)
    _arrow_head(p, GREEN, (4, 18.2), (0, 3.6), 2.4)


DRAW = {
    "highlight": highlight, "frozen": frozen, "note": note, "paste_special": paste_special, "resize": resize,
    "lock": lock, "group": lambda p: _group(p, False), "ungroup": lambda p: _group(p, True), "letters": letters,
    "risk": risk, "insert_info": insert_info, "rotate_left": lambda p: _rotate(p, True),
    "rotate_right": lambda p: _rotate(p, False), "text_align": text_align, "line_spacing": line_spacing,
    "tables": tables, "infos": infos, "results": results, "graphs": graphs, "layouts": layouts,
    "new_project": new_project, "open": open_, "save": save, "save_as": save_as, "new_table": new_table,
    "new_graph": new_graph, "new_layout": new_layout, "add": add, "plus": plus, "delete": delete, "undo": undo,
    "redo": lambda p: undo(p, True), "cut": cut, "copy": copy, "copy_graph": copy_graph, "paste": paste,
    "fit_line": fit_line, "fit_curve": fit_curve, "fit_sigmoid": fit_sigmoid, "interpolate": interpolate,
    "analyze": results, "params": params, "analysis_table": analysis_table, "magic": magic, "graph_type": graph_type,
    "format_graph": format_graph, "format_axes": format_axes, "colors": colors, "background": background,
    "to_front": to_front, "to_back": to_back, "page_size": page_size, "align": align, "distribute": distribute,
    "arrange_grid": arrange_grid, "add_graph": add_graph, "edit_layout": edit_layout, "significance": significance, "draw_line": draw_line,
    "draw_arrow": draw_arrow, "draw_rect": draw_rect, "draw_ellipse": draw_ellipse, "text_box": text_box,
    "boxed_text": boxed_text, "symbols": symbols, "bigger": bigger, "smaller": smaller,
    "bold": lambda p: _glyph(p, "B", 19, bold=True), "italic": lambda p: _glyph(p, "I", 19, italic=True),
    "underline": lambda p: _glyph(p, "U", 17, under=True), "superscript": lambda p: _script(p, 0),
    "subscript": lambda p: _script(p, 10), "text_color": text_color, "export": export, "print": print_,
    "scripts": scripts, "guide": guide, "about": about, "sidebar": sidebar, "prev": lambda p: _go(p, True),
    "next": lambda p: _go(p, False), "one_sheet": one_sheet, "gallery": gallery, "search": search,
    "theme": theme, "theme_system": theme_system, "settings": settings,
    "zoom_in": lambda p: _zoom(p, True), "zoom_out": lambda p: _zoom(p, False),
}
