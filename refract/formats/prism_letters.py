"""Prism's own compact letter display in a graph (0x2017 the switch, 0x2016 the letters it has drawn; E-letters).

The switch is enough: Prism works the letters out from the analysis it names, draws them, and lets them follow the
data. The letters are ordinary texts, the last ones of the graph; a graph whose switch is taken off keeps them as
plain texts, so they go with it."""

from __future__ import annotations

import re
import struct

from .pcff.walker import Chunk

SWITCH, DRAWN = 0x2017, 0x2016
SHOWN, GRAPH, OUTSIDE, ANALYSIS, COLOR, SIZE, AUTO_FONT, DIRECTION, CASE, GAP = 8, 24, 28, 32, 36, 40, 48, 52, 56, 60
CASES = {"upper": 0, "lower": 1, "number": 2}
LETTERS = re.compile(r"(?:[A-Za-z]{1,2}|\d{1,3})(?:\s+(?:[A-Za-z]{1,2}|\d{1,3}))*")


def _switch(ch: list[Chunk]) -> Chunk | None:
    return next((c for c in ch if c.tag == SWITCH and c.payload and len(c.payload) >= 68), None)


def read(ch: list[Chunk]) -> dict | None:
    """{"case", "analysis": the analysis's number (its sheet's fenID)}; None: no letters are shown."""
    c = _switch(ch)
    if c is None or not c.payload[SHOWN]:
        return None
    case, analysis = (struct.unpack_from("<I", c.payload, at)[0] for at in (CASE, ANALYSIS))
    return {"case": next((k for k, v in CASES.items() if v == case), "upper"), "analysis": analysis}


def _texts(ch: list[Chunk]) -> list[tuple[int, int]]:
    """(place, end) of the objects that are Prism's letters, as many as it says it has drawn."""
    d = next((c.payload for c in ch if c.tag == DRAWN and c.payload and len(c.payload) >= 12), None)
    left = struct.unpack_from("<I", d, 8)[0] if d and read(ch) else 0
    out = []
    for k in reversed([i for i, c in enumerate(ch) if c.tag == 0x8020 and c.payload and c.payload[:2] == b"\2\0"]):
        if len(out) >= left:
            break
        end = next((i for i in range(k + 1, len(ch)) if ch[i].tag == 0x4020), None)
        text = next((c.payload for c in ch[k:end] if c.tag == 0x2C and c.payload), b"") if end else b""
        if LETTERS.fullmatch(text.decode("latin-1").strip("\0 ")):
            out.append((k, end))
    return out


def text_ids(ch: list[Chunk]) -> set[int]:
    """The text ids (0x802B +0) of Prism's letters."""
    return {struct.unpack_from("<H", c.payload, 0)[0] for k, end in _texts(ch) for c in ch[k:end]
            if c.tag == 0x802B and c.payload}


def write(ch: list[Chunk], case: str | None, analysis: int | None = None) -> bool:
    """Show the letters of that analysis (case None: take them off). Returns whether the graph changed. Letters
    that Prism drew with other settings go: it draws them again."""
    now = read(ch)
    if now == (None if case is None else {"case": case, "analysis": analysis}):
        return False
    for k, end in _texts(ch):  # from the last one
        del ch[k:end + 1]
    old = _switch(ch)
    ch[:] = [c for c in ch if c.tag not in (SWITCH, DRAWN)]
    if case is None:
        return now is not None
    at = next((i for i, c in enumerate(ch) if c.tag == 0x8012), None)
    if at is None or analysis is None:
        return now is not None
    if old is not None:  # its font, place and distance stay
        p = bytearray(old.payload)
    else:
        p = bytearray(76)
        p[COLOR + 3] = 255
        struct.pack_into("<f", p, SIZE, 12.0)
        struct.pack_into("<I", p, AUTO_FONT, 1)
        struct.pack_into("<d", p, GAP, 0.04)  # in
    number = struct.unpack_from("<H", ch[at].payload, 0)[0]
    for place, v in ((SHOWN, 1), (GRAPH, number), (CASE, CASES[case]), (ANALYSIS, analysis)):
        struct.pack_into("<I", p, place, v)
    ch.insert(at, Chunk(0, SWITCH, bytes(p), ch[at].depth))
    return True


def drop_brackets(ch: list[Chunk]) -> bool:
    """Take away the comparisons' brackets with their labels, which the letters stand in for (marked as hidden, Prism
    shows them again)."""
    at = [k for k, c in enumerate(ch) if c.tag == 0x8020 and c.payload and c.payload[:2] == b"\3\0"
          and any(x.tag == 0x80D8 for x in ch[k + 1:k + 14])]
    for k in reversed(at):
        end = next(i for i in range(k, len(ch)) if ch[i].tag == 0x4020)
        if end + 1 < len(ch) and ch[end + 1].tag == 0x8020 and (ch[end + 1].payload or b"")[:2] == b"\2\0":
            end = next(i for i in range(end + 1, len(ch)) if ch[i].tag == 0x4020)
        del ch[k:end + 1]
    return bool(at)
