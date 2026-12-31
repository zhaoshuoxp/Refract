"""Text objects of a PCFF graph, written (graph and axis titles; E-axes).

A text object is a 0x802B container (+0 its id, +6 the text length, +8 flags)
followed by 0x002C (the text, in its runs' code pages) and 0x002D (its
formatting runs: u16 run count; per run u16 attribute count, u32 start, then
(u16 id, u32 value) pairs; 1 = size, 9 = size x 1000, 10 = the Windows code
page: 1252, or 1253 for a run of Greek, 932, 936, ... for Japanese, Chinese).
A text with characters outside its code pages holds them as "?" there and is
stored a second time: 0x402B, 0x902B (as 0x802B), 0x102C (the text in UTF-8),
0x102D (its runs, code page 65001), 0x502B. Prism's own significance star
(U+2731) is such a character.

0x802B +8 bit 0x4000 marks a text Prism derives itself (the graph title from
the graph's name, an XY graph's X title from the X column's title, the
placeholders "XTitle"/"YTitle"): Prism ignores the stored text and draws its
own. Writing a text clears it, and Prism then draws the text as written,
laying it out itself (verified in Prism, E-axes).
"""

from __future__ import annotations

import struct

from .walker import Chunk

AUTO = 0x4000
FONT, SIZE, BOLD, SIZE_1000, CODE_PAGE = 0, 1, 2, 9, 10  # text-run attributes
TEXT, RUNS, UTF8_HEAD, UTF8_TEXT = 0x002C, 0x002D, 0x902B, 0x102C
UTF8 = 65001
# code pages a text can be written in, the first that holds all of it (Latin,
# Greek, Central European, Cyrillic, Turkish, Japanese, Chinese, Korean)
PAGES = (1252, 1253, 1250, 1251, 1254, 932, 936, 950, 949)


def _u16(p: bytes, o: int) -> int:
    return struct.unpack_from("<H", p, o)[0]


def graph_title_id(chunks: list[Chunk]) -> int | None:
    """The graph title's text id (0x0013 +32)."""
    c = next((c for c in chunks if c.tag == 0x0013 and c.payload and len(c.payload) >= 34), None)
    v = _u16(c.payload, 32) if c is not None else 0xFFFF
    return None if v == 0xFFFF else v


def axis_title_id(chunks: list[Chunk], which: int) -> int | None:
    """An axis title's text id (0x0017 +48; which: 0 X, 1 Y, 2 right Y)."""
    axes = [c for c in chunks if c.tag == 0x0017 and c.payload and len(c.payload) >= 50]
    v = _u16(axes[which].payload, 48) if which < len(axes) else 0xFFFF
    return None if v == 0xFFFF else v


def index(chunks: list[Chunk], tid: int) -> int | None:
    for i, c in enumerate(chunks[:-1]):
        if c.tag == 0x802B and c.payload and len(c.payload) >= 10 and _u16(c.payload, 0) == tid \
                and chunks[i + 1].tag == 0x002C:
            return i
    return None


def _page(text: str, pages: tuple[int, ...] = PAGES) -> int | None:
    """The first code page that holds the whole text."""
    for n in pages:
        try:
            text.encode(f"cp{n}")
        except UnicodeEncodeError:
            continue
        return n
    return None


def encodable(text: str, pages: tuple[int, ...] = PAGES) -> bool:
    return _page(text, pages) is not None


def _pages(runs: bytes) -> list[tuple[int, int, int]]:
    """(start, code page, where the code page is stored) of each run that names one."""
    out, o = [], 2
    for _ in range(_u16(runs, 0) if len(runs) >= 2 else 0):
        if o + 6 > len(runs):
            break
        n, start = struct.unpack_from("<HI", runs, o)
        for a in range(o + 6, min(o + 6 + 6 * n, len(runs) - 5), 6):
            if _u16(runs, a) == CODE_PAGE:
                out.append((start, struct.unpack_from("<I", runs, a + 2)[0], a + 2))
        o += 6 + 6 * n
    return out


def _decode(raw: bytes, runs: bytes) -> str:
    """The text, each run in its own code page (1252 where none is named)."""
    pages = [(at, n) for at, n, _ in _pages(runs)]
    if not pages or all(b < 0x80 for b in raw):
        return raw.decode("latin-1")
    pages[0] = (0, pages[0][1])
    out = []
    for k, (at, n) in enumerate(pages):
        part = raw[at:pages[k + 1][0] if k + 1 < len(pages) else len(raw)]
        try:
            out.append(part.decode(f"cp{n}" if n != 1252 else "latin-1"))
        except (LookupError, UnicodeDecodeError):
            out.append(part.decode("latin-1"))
    return "".join(out)


def _utf8_copy(chunks: list[Chunk], i: int) -> int | None:
    """Where the UTF-8 copy of the text whose 0x802B is chunks[i] starts (its 0x902B)."""
    for k in range(i + 1, min(i + 8, len(chunks) - 1)):
        if chunks[k].tag == 0x802B:
            return None
        if chunks[k].tag == UTF8_HEAD and chunks[k + 1].tag == UTF8_TEXT:
            return k
    return None


def read(chunks: list[Chunk], i: int) -> str:
    """The text of the 0x802B at chunks[i]. Its UTF-8 copy counts only while
    it says the same as the text: one edited by a program that does not know
    the copy keeps the old copy."""
    raw = chunks[i + 1].payload or b""
    runs = chunks[i + 2] if i + 2 < len(chunks) else None
    text = _decode(raw, (runs.payload or b"") if runs is not None and runs.tag == RUNS else b"")
    k = _utf8_copy(chunks, i)
    if k is None or b"?" not in raw:
        return text
    try:
        full = (chunks[k + 1].payload or b"").decode("utf-8")
    except UnicodeDecodeError:
        return text
    same = len(full) == len(text) and all(a == b or b == "?" for a, b in zip(full, text, strict=True))
    return full if same else text


def set_text(chunks: list[Chunk], tid: int, text: str) -> bool:
    """Write the text and make Prism draw it as written; False if there is no
    such text object."""
    i = index(chunks, tid)
    if i is None:
        return False
    runs = chunks[i + 2] if i + 2 < len(chunks) and chunks[i + 2].tag == RUNS else None
    named = _pages(runs.payload) if runs is not None and runs.payload else []
    page = _page(text) if named else 1252
    raw = text.encode(f"cp{page or 1252}", errors="replace")
    if named:
        p = bytearray(runs.payload)
        for _, _, at in named:
            struct.pack_into("<I", p, at, page or 1252)
        runs.payload = bytes(p)
    k = _utf8_copy(chunks, i)
    for at, body in ((i, raw),) if k is None else ((i, raw), (k, text.encode("utf-8"))):
        p = bytearray(chunks[at].payload)
        struct.pack_into("<H", p, 6, len(body))
        struct.pack_into("<H", p, 8, _u16(p, 8) & ~AUTO)
        chunks[at].payload = bytes(p)
        chunks[at + 1].payload = body
    return True


def set_size(chunks: list[Chunk], tid: int, size: float) -> bool:
    """Font size of every formatting run of the text."""
    i = index(chunks, tid)
    if i is None or i + 2 >= len(chunks) or chunks[i + 2].tag != 0x002D or not chunks[i + 2].payload:
        return False
    p = bytearray(chunks[i + 2].payload)
    n, o = _u16(p, 0), 2
    hit = False
    for _ in range(n):
        cnt = _u16(p, o)
        o += 6
        for _ in range(cnt):
            k = _u16(p, o)
            if k == SIZE:
                struct.pack_into("<I", p, o + 2, round(size))
                hit = True
            elif k == SIZE_1000:
                struct.pack_into("<I", p, o + 2, round(size * 1000))
                hit = True
            o += 6
    chunks[i + 2].payload = bytes(p)
    return hit


def set_fonts(chunks: list[Chunk], font_index) -> int:
    """Every text's font: font_index(bold) gives the font-table index
    (refract.formats.pcff.fonts) for a run that is bold or not. Returns the
    number of runs changed."""
    hit = 0
    for c in chunks:
        if c.tag != 0x002D or not c.payload or len(c.payload) < 2:
            continue
        p = bytearray(c.payload)
        o = 2
        for _ in range(_u16(p, 0)):
            if o + 6 > len(p):
                break
            cnt = _u16(p, o)
            attrs = {}
            for k in range(cnt):
                a = o + 6 + 6 * k
                attrs[_u16(p, a)] = (a, struct.unpack_from("<I", p, a + 2)[0])
            if FONT in attrs:
                bold = attrs.get(BOLD, (0, 0))[1] == 1
                struct.pack_into("<I", p, attrs[FONT][0] + 2, font_index(bold))
                hit += 1
            o += 6 + 6 * cnt
        c.payload = bytes(p)
    return hit

