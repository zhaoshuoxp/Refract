"""Stored texts in their own code pages and in UTF-8 (refract.formats.pcff.texts), Prism's star, the
places of points side by side, and a Prism layout's sheet of paper."""

import os
import struct

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from refract.formats.pcff import texts as TX
from refract.formats.pcff import walker as W
from refract.render import build, from_prism, qt
from refract.render.model import Graph

STAR = "\u2731"


@pytest.fixture(scope="module", autouse=True)
def app():
    return qt.ensure_app()


def _runs(*runs):
    """(start, code page) per run."""
    out = struct.pack("<H", len(runs))
    for at, page in runs:
        out += struct.pack("<HI", 2, at) + struct.pack("<HI", 1, 12) + struct.pack("<HI", 10, page)
    return out


def _text(raw, runs, utf8=None, tid=5):
    head = struct.pack("<5H", tid, 1, 1, len(raw), 0xC000) + bytes(8)
    ch = [W.Chunk(0, 0x802B, head, 1), W.Chunk(0, 0x002C, raw, 2), W.Chunk(0, 0x002D, runs, 2)]
    if utf8 is not None:
        body = utf8.encode()
        ch += [W.Chunk(0, 0x402B, None, 1), W.Chunk(0, 0x902B, head[:6] + struct.pack("<H", len(body)) + head[8:], 1),
               W.Chunk(0, 0x102C, body, 2), W.Chunk(0, 0x102D, _runs((0, 65001)), 2), W.Chunk(0, 0x502B, None, 1)]
    return ch


@pytest.mark.parametrize(("raw", "runs", "text"), [
    (b"98.6\xb0", [(0, 1252)], "98.6\u00b0"),
    (b"Total length(\xecm)", [(0, 1252), (13, 1253), (14, 1252)], "Total length(\u03bcm)"),
    (b"TGF\xe21", [(0, 1252), (3, 1253), (4, 1252)], "TGF\u03b21"),
    ("\u6837\u54c1 1".encode("cp936"), [(0, 936)], "\u6837\u54c1 1"),
    (b"Rate \x81i%\x81j", [(0, 932)], "Rate \uff08%\uff09"),
    (b"\xe9", [(0, 99999)], "\u00e9"),  # an unknown code page
])
def test_texts_in_their_runs_code_pages(raw, runs, text):
    assert TX.read(_text(raw, _runs(*runs)), 0) == text


def test_the_utf8_copy_counts_while_it_says_the_same():
    runs = _runs((0, 1252))
    assert TX.read(_text(b"??", runs, STAR * 2), 0) == STAR * 2
    assert TX.read(_text(b"P = ?", runs, "P = \u4e8c"), 0) == "P = \u4e8c"
    assert TX.read(_text(b"new?", runs, STAR * 2), 0) == "new?"  # edited by a program that left the copy
    assert from_prism.text_objects(_text(b"??", runs, STAR * 2))[5][0] == STAR * 2


@pytest.mark.parametrize("text", ["Plain", "95 \u00b5g", "\u03b1-actin", "\u6837\u54c1", "\u6e2c\u5b9a\u5024"])
@pytest.mark.parametrize("copy", [None, "old"])
def test_written_texts_read_back(text, copy):
    ch = _text(b"old", _runs((0, 1252)), copy)
    assert TX.encodable(text) and TX.set_text(ch, 5, text)
    assert TX.read(ch, 0) == text
    assert struct.unpack_from("<H", ch[0].payload, 6)[0] == len(ch[1].payload)
    assert not struct.unpack_from("<H", ch[0].payload, 8)[0] & TX.AUTO
    if copy is not None:
        assert ch[5].payload.decode() == text and struct.unpack_from("<H", ch[4].payload, 6)[0] == len(ch[5].payload)


def test_a_text_no_code_page_holds():
    assert not TX.encodable("\u03b1 \u6837 \u0436 \U0001f600")
    ch = _text(b"old", _runs((0, 1252)), "old")
    TX.set_text(ch, 5, "\U0001f600")  # "?" in the text, whole in its copy
    assert ch[1].payload == b"?" and TX.read(ch, 0) == "\U0001f600"


def test_stars_are_drawn_as_prisms():
    if qt._star_family() is None:
        assert qt.label_text("**") == "**"
        return
    assert qt.label_text("***") == STAR * 3 and qt.label_text("ns") == "ns" and qt.label_text("P*") == "P*"
    f = qt._font("Arial", 12)
    assert qt.label_font(f, STAR).family() == qt._star_family() and qt.label_font(f, "ns").family() == "Arial"


def test_bracket_bar_at_the_top_of_its_inner_box():
    box, inner = (1762, 1981, 2737, 2560), (1834, 2053, 2665, 2488)
    ch = [W.Chunk(0, 0x8020, struct.pack("<H12h", 3, *box, *inner, *inner) + bytes(4), 1)]
    ch += [W.Chunk(0, 0x00D9, struct.pack("<I2I", 0, x, y), 2) for x, y in ((1834, 2488), (2665, 2200), (2249, 2053))]
    a = from_prism.annotations(ch, (1650, 2700, 2850, 3900), set())[0]
    assert min(y for _, y in a["points"]) == pytest.approx((2053 - 2700) * 0.12)


def test_points_side_by_side_stay_in_their_column():
    g = Graph(family="column")
    g.categories = ["a", "b"]
    few = build.Series("a", "scatter", [0.0], [1.0], points=[[1.0, 1.0]], symbol_size=5.0, spread_step=9.0)
    many = build.Series("b", "scatter", [1.0], [1.0], points=[[1.0] * 9], symbol_size=5.0, spread_step=9.0)
    unit = 30.0
    assert qt.point_step(g, few, unit, lambda v: -v) == pytest.approx(1.82 * 5)
    step = qt.point_step(g, many, unit, lambda v: -v)
    assert 8 * step + 5 == pytest.approx(0.9825 * unit / 1.5 + 0.76)
    g.bar_gap = 0.0  # wider columns, more room
    assert qt.point_step(g, many, unit, lambda v: -v) > step
    g.family = "xy"
    assert qt.point_step(g, many, unit, lambda v: -v) == 9.0


def test_scientific_ticks_as_powers_of_ten():
    from refract.render.model import Axis

    ax = Axis()
    ax.notation, ax.decimals = "scientific", 1
    assert [qt._tick_text(ax, v, 50.0) for v in (100.0, 0.0025, -3000.0)] == \
        ["1.0\u00d710\u00b2", "2.5\u00d710\u207b\u00b3", "-3.0\u00d710\u00b3"]
