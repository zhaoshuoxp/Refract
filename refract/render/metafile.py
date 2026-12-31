"""Windows metafiles (.wmf): the drawing Prism keeps of a results table or
another program's object placed on a graph (E-placed-tables in
docs/format/findings.md). Lines, shapes, texts and bitmaps are drawn; the
records that only set up a printer are skipped.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, replace
from typing import Any

PLACEABLE = b"\xd7\xcd\xc6\x9a"
SYMBOL_CHARSET = 2
CHARSETS = {128: "cp932", 129: "cp949", 134: "gbk", 136: "cp950", 161: "cp1253", 162: "cp1254", 177: "cp1255",
            178: "cp1256", 186: "cp1257", 204: "cp1251", 222: "cp874", 238: "cp1250"}
MAX_RECORDS = 200_000


@dataclass
class _State:
    pen: tuple[int, float, tuple[int, int, int]] = (0, 1.0, (0, 0, 0))  # style, width, colour
    brush: tuple[int, int, int] | None = (255, 255, 255)
    font: tuple[float, float, bool, bool, bool, str, int] = (-12.0, 0.0, False, False, False, "Arial", 0)
    text: tuple[int, int, int] = (0, 0, 0)
    back: tuple[int, int, int] = (255, 255, 255)
    opaque: bool = True
    align: int = 0
    at: tuple[int, int] = (0, 0)
    org: tuple[int, int] = (0, 0)
    ext: tuple[int, int] | None = None


def _color(b: bytes, i: int) -> tuple[int, int, int]:
    return b[i], b[i + 1], b[i + 2]


def _dib(b: bytes):
    """A packed device-independent bitmap as an image."""
    from PySide6.QtGui import QImage

    if len(b) < 40:
        return None
    size, _w, _h, _planes, bits, packing = struct.unpack_from("<IiiHHI", b, 0)
    used = struct.unpack_from("<I", b, 32)[0]
    table = 4 * (used or (1 << bits if bits <= 8 else 0)) + (12 if packing == 3 and size == 40 else 0)
    img = QImage.fromData(b"BM" + struct.pack("<IHHI", 14 + len(b), 0, 0, 14 + size + table) + b)
    return None if img.isNull() else img


def records(data: bytes):
    """(function, parameters) of each record; stops at the end or at a damaged one."""
    i = 22 if data[:4] == PLACEABLE else 0
    if len(data) < i + 18 or struct.unpack_from("<H", data, i)[0] not in (1, 2):
        return
    i += 18
    for _ in range(MAX_RECORDS):
        if i + 6 > len(data):
            return
        words, fn = struct.unpack_from("<IH", data, i)
        if words < 3 or i + 2 * words > len(data) or fn == 0:
            return
        yield fn, data[i + 6:i + 2 * words]
        i += 2 * words


def extent(data: bytes) -> tuple[int, int] | None:
    """The drawing's width and height in its own units."""
    if data[:4] == PLACEABLE and len(data) >= 14:
        x0, y0, x1, y1 = struct.unpack_from("<4h", data, 6)
        if x1 != x0 and y1 != y0:
            return abs(x1 - x0), abs(y1 - y0)
    for fn, d in records(data):
        if fn == 0x020C and len(d) >= 4:
            h, w = struct.unpack_from("<2h", d, 0)
            return (abs(w), abs(h)) if w and h else None
    return None


def draw(p, data: bytes, box: tuple[float, float, float, float]) -> bool:
    """Play the metafile into box (x0, y0, x1, y1). False: nothing in it that can be drawn."""
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QBrush, QColor, QPainterPath, QPen, QPolygonF

    size = extent(data)
    if size is None:
        return False
    st = _State(ext=size)
    stack: list[_State] = []
    objects: list[Any] = []
    x0, y0, x1, y1 = box
    p.save()
    p.setClipRect(QRectF(x0 - 1, y0 - 1, x1 - x0 + 2, y1 - y0 + 2), Qt.IntersectClip)

    def pt(x: float, y: float) -> QPointF:
        w, h = st.ext or size
        return QPointF(x0 + (x - st.org[0]) * (x1 - x0) / w, y0 + (y - st.org[1]) * (y1 - y0) / h)

    def unit() -> float:
        return abs((y1 - y0) / ((st.ext or size)[1] or 1))

    def ink(fill: bool) -> None:
        style, width, rgb = st.pen
        if style & 0xF == 5:
            p.setPen(Qt.NoPen)
        else:
            pen = QPen(QColor(*rgb), max(width * unit(), 0.72))
            pen.setCapStyle(Qt.FlatCap)
            pen.setStyle({1: Qt.DashLine, 2: Qt.DotLine, 3: Qt.DashDotLine, 4: Qt.DashDotDotLine}.get(style & 0xF, Qt.SolidLine))
            p.setPen(pen)
        p.setBrush(QBrush(QColor(*st.brush)) if fill and st.brush is not None else Qt.NoBrush)

    def add(obj) -> None:
        if None in objects:
            objects[objects.index(None)] = obj
        else:
            objects.append(obj)

    def write(x: float, y: float, raw: bytes, steps: list[int], panel: tuple[int, int, int, int] | None) -> None:
        nonlocal st
        from . import qt
        from .model import Graph, TextStyle

        height, slant, bold, italic, under, face, charset = st.font
        text = raw.decode(CHARSETS.get(charset, "cp1252"), "replace")
        if charset == SYMBOL_CHARSET or face.lower() == "symbol":
            from ..formats.pzfx_reader import SYMBOL_FONT

            text, face = "".join(SYMBOL_FONT.get(c, c) for c in text), "Arial"
        points = max(abs(height) * unit(), 1.0) * (1.0 if height < 0 else 0.87)  # (positive: with the line's leading)
        font = qt._sfont(Graph(font=face or "Arial"), TextStyle(size=points, bold=bold, italic=italic, underline=under), points, bold)
        m = qt._metrics(font)
        if panel is not None:
            a, b = pt(panel[0], panel[1]), pt(panel[2], panel[3])
            p.fillRect(QRectF(a, b), QColor(*st.back))
        if st.align & 1:  # from the current position, which moves on
            x, y = st.at
        at = pt(x, y)
        own = len(steps) == len(text)
        wide = sum(steps) * (x1 - x0) / (st.ext or size)[0] if own else qt.text_width(m, text)
        dx = {2: -wide, 6: -wide / 2}.get(st.align & 6, 0.0)
        dy = 0.0 if st.align & 24 == 24 else -m.descent() if st.align & 24 == 8 else m.ascent()
        p.save()
        qt.set_font(p, font)
        p.setPen(QColor(*st.text))
        p.translate(at)
        p.rotate(-slant / 10)
        if own:  # each character where the file puts it
            for c, s in zip(text, steps, strict=True):
                p.drawText(QPointF(dx, dy), c)
                dx += s * (x1 - x0) / (st.ext or size)[0]
        else:
            qt.draw_text(p, dx, dy, text)
        p.restore()
        if st.align & 1:
            st = replace(st, at=(x + (sum(steps) if own else 0), y))

    drawn = False
    try:
        for fn, d in records(data):
            n = len(d) // 2
            v = struct.unpack_from(f"<{n}h", d, 0)
            if fn == 0x001E:
                stack.append(st)
            elif fn == 0x0127 and stack:
                back = v[0] if v else -1
                keep = len(stack) + back if back < 0 else back - 1
                keep = min(max(keep, 0), len(stack) - 1)
                st = stack[keep]
                del stack[keep:]
            elif fn == 0x020B:
                st = replace(st, org=(v[1], v[0]))
            elif fn == 0x020C and v[0] and v[1]:
                st = replace(st, ext=(v[1], v[0]))
            elif fn == 0x02FA:
                add(("pen", (v[0], float(v[1]), _color(d, 6))))
            elif fn == 0x02FC:
                add(("brush", None if v[0] == 1 else _color(d, 2)))
            elif fn == 0x02FB:
                face = d[18:].split(b"\0")[0].decode("cp1252", "replace")
                add(("font", (float(v[0]) or -12.0, float(v[2]), v[4] >= 600, d[10] != 0, d[11] != 0, face, d[13])))
            elif fn in (0x00F7, 0x01F9, 0x06FF, 0x0142):  # palettes, patterns, regions: only their place in the table
                add(("other", None))
            elif fn == 0x012D and 0 <= v[0] < len(objects) and objects[v[0]] is not None:
                kind, value = objects[v[0]]
                if kind in ("pen", "brush", "font"):
                    st = replace(st, **{kind: value})
            elif fn == 0x01F0 and 0 <= v[0] < len(objects):
                objects[v[0]] = None
            elif fn == 0x0209:
                st = replace(st, text=_color(d, 0))
            elif fn == 0x0201:
                st = replace(st, back=_color(d, 0))
            elif fn == 0x0102:
                st = replace(st, opaque=v[0] == 2)
            elif fn == 0x012E:
                st = replace(st, align=v[0] & 0xFFFF)
            elif fn == 0x0214:
                st = replace(st, at=(v[1], v[0]))
            elif fn == 0x0213:
                ink(False)
                p.drawLine(pt(*st.at), pt(v[1], v[0]))
                st, drawn = replace(st, at=(v[1], v[0])), True
            elif fn in (0x041B, 0x0418, 0x061C):  # rectangle, ellipse, rounded rectangle
                ink(True)
                y_1, x_1, y_0, x_0 = v[-4:]
                r = QRectF(pt(x_0, y_0), pt(x_1, y_1)).normalized()
                (p.drawEllipse if fn == 0x0418 else p.drawRect)(r)
                drawn = True
            elif fn in (0x0324, 0x0325) and v and n >= 1 + 2 * v[0]:
                line = QPolygonF([pt(v[1 + 2 * k], v[2 + 2 * k]) for k in range(v[0])])
                ink(fn == 0x0324)
                (p.drawPolygon if fn == 0x0324 else p.drawPolyline)(line)
                drawn = True
            elif fn == 0x0538 and v:
                counts, k = v[1:1 + v[0]], 1 + v[0]
                path = QPainterPath()
                for c in counts:
                    if k + 2 * c > n:
                        break
                    path.addPolygon(QPolygonF([pt(v[k + 2 * q], v[k + 1 + 2 * q]) for q in range(c)]))
                    path.closeSubpath()
                    k += 2 * c
                ink(True)
                p.drawPath(path)
                drawn = True
            elif fn == 0x0521 and v:  # count, string, y, x
                pad = (v[0] + 1) // 2 * 2
                y, x = struct.unpack_from("<2h", d, 2 + pad)
                write(x, y, d[2:2 + v[0]], [], None)
                drawn = True
            elif fn == 0x0A32 and n >= 4:  # y, x, count, options, [rectangle], string, [steps]
                y, x, count, options = v[:4]
                i, panel = 8, None
                if options & 6:
                    panel, i = struct.unpack_from("<4h", d, 8), 16
                raw = d[i:i + count]
                i += (count + 1) // 2 * 2
                steps = list(struct.unpack_from(f"<{count}h", d, i)) if len(d) >= i + 2 * count else []
                write(x, y, raw, steps, panel if options & 2 else None)
                drawn = True
            elif fn in (0x0940, 0x061D) and n >= 6 and len(d) < 40:  # a plain fill with the brush
                h, w, y, x = v[-4:]
                if fn == 0x0940:  # (raster operation, source y, x, reserved, height, width, y, x)
                    h, w, y, x = v[5:9] if n >= 9 else v[-4:]
                if st.brush is not None:
                    p.fillRect(QRectF(pt(x, y), pt(x + w, y + h)).normalized(), QColor(*st.brush))
            elif fn in (0x0F43, 0x0B41, 0x0940):  # a bitmap
                head = {0x0F43: 22, 0x0B41: 20, 0x0940: 16}[fn]
                img = _dib(d[head:])
                if img is not None:
                    h, w, y, x = struct.unpack_from("<4h", d, head - 8)
                    p.drawImage(QRectF(pt(x, y), pt(x + w, y + h)).normalized(), img)
                    drawn = True
    except (struct.error, IndexError, ValueError):  # a damaged record: what came before it stays
        pass
    p.restore()
    return drawn
