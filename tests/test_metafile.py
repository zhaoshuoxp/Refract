"""Windows metafiles: the drawing Prism keeps of a results table on a graph (E-placed-tables)."""

import json
import struct

import pytest
from test_prism_marks import SCATTER, _Chunk, _column, _draw, _plot

from refract.render import from_prism, metafile, qt


def _record(fn, *words, tail=b""):
    body = struct.pack(f"<{len(words)}h", *words) + tail + b"\0" * (len(tail) % 2)
    return struct.pack("<IH", 3 + len(body) // 2, fn) + body


def _file(*recs):
    body = b"".join(recs) + _record(0)
    return struct.pack("<3HIHIH", 1, 9, 0x300, 9 + len(body) // 2, 4, 50, 0) + body


def _text(y, x, s):
    return _record(0x0A32, y, x, len(s), 0, tail=s + b"\0" * (len(s) % 2) + struct.pack(f"<{len(s)}h", *[46] * len(s)))


FONT = _record(0x02FB, -83, 0, 0, 0, 400, 0, 0, 0, tail=b"Arial\0")
TABLE = _file(_record(0x020B, 0, 0), _record(0x020C, 400, 800), FONT, _record(0x012D, 0),
              _record(0x02FA, 0, 1, 0, 0, 0), _record(0x012D, 1), _record(0x0214, 200, 0), _record(0x0213, 200, 800),
              _text(20, 60, b"12.5"))


def _paint(data, w=80, h=40):
    from PySide6.QtGui import QImage, QPainter

    qt.ensure_app()
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(0xFFFFFFFF)
    p = QPainter(img)
    ok = metafile.draw(p, data, (0, 0, w, h))
    p.end()
    return ok, [[img.pixelColor(x, y).lightness() for x in range(w)] for y in range(h)]


def test_lines_and_texts_are_drawn():
    assert metafile.extent(TABLE) == (800, 400)
    ok, px = _paint(TABLE)
    assert ok and all(v < 200 for v in px[20][5:75]) or all(v < 200 for v in px[19][5:75])
    assert min(min(r[6:26]) for r in px[2:14]) < 120  # the number, in the upper row


def test_filled_shapes_use_the_brush():
    red = struct.pack("<H4BH", 0, 255, 0, 0, 0, 0)
    ok, px = _paint(_file(_record(0x020C, 40, 80), _record(0x02FC, tail=red), _record(0x012D, 0), _record(0x041B, 30, 60, 10, 20)))
    assert ok and px[20][40] in (127, 128) and px[5][5] == 255


@pytest.mark.parametrize("data", [b"", b"\0", TABLE[:17], TABLE[:40], b"\x01\0\x09\0" + bytes(30), bytes(400)])
def test_damaged_files_do_no_harm(data):
    _paint(data)


def test_any_cut_or_changed_byte_is_survived():
    for k in range(18, len(TABLE), 3):
        _paint(TABLE[:k])
        _paint(TABLE[:k] + b"\xff" + TABLE[k + 1:])


class _Archive:
    def __init__(self, files):
        self.files = files

    def has(self, n):
        return n in self.files

    def read(self, n):
        return self.files[n]

    def names(self):
        return list(self.files)

    def derived(self, f):
        return f(self)


def _placed(kind, files):
    obj = struct.pack("<H", kind) + bytes(16) + struct.pack("<4h", 700, 900, 1300, 1200) + bytes(4)
    sheet = {"mediaCollection": [{"fenID": 7, "representations": [{"uid": "M"}]}]}
    arc = _Archive({"graphs/g/sheet.json": json.dumps(sheet).encode(), **files})
    return [_Chunk(0x8020, obj), _Chunk(0x20C7, struct.pack("<I", 7))], arc


def test_results_table_on_a_graph():
    ch, arc = _placed(13, {"media/M.emf": b"\0", "media/M.wmf": TABLE})
    (a,) = from_prism.pictures(ch, (600, 600, 3000, 2400), arc, "g")
    assert a["data"] == TABLE and a["box"] == pytest.approx((12, 36, 84, 72))
    (a,) = from_prism.pictures(ch, (600, 600, 3000, 2400), arc, "g", current=False)  # edited data: no old numbers
    assert a["data"] == b"" and a["note"]


def test_picture_without_a_known_form_is_left_out():
    ch, arc = _placed(4, {"media/M.pdf": b"%PDF"})
    assert from_prism.pictures(ch, (600, 600, 3000, 2400), arc, "g") == []


def test_graph_with_a_table_is_drawn(monkeypatch):
    qt.ensure_app()
    g = _draw(monkeypatch, _column(), SCATTER, [_plot(j, 3) for j in range(2)])
    for data in (TABLE, b""):
        g.annotations = [{"kind": "picture", "data": data, "border": (0.72, (0, 0, 0, 255)), "note": "old", "box": (10, 150, 110, 200)}]
        assert qt.to_image(g, 1.0).width() > 50
