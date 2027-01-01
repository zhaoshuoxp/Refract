"""A results table placed on a graph, after an edit of the data (E-placed-live in docs/format/findings.md).

Prism keeps such a table as a drawing only: nothing says which results it shows. Each of its values is looked up in
the results as they were when it was drawn, and replaced by what now stands there. A table whose values cannot all
be told for certain is left alone (None): its place says that it is out of date."""

from __future__ import annotations

import itertools
import re
import struct
from collections.abc import Callable
from dataclasses import dataclass

from ..stats.report import Page, Row, Table
from . import metafile as M

TEXT_OUT = 0x0A32  # ExtTextOut, the one record Prism writes its tables' texts with
MAX_COLUMNS_TRIED = 300


@dataclass
class Cell:
    at: int  # the record's number
    x: int
    y: int
    text: str


def _cells(data: bytes) -> list[Cell]:
    out = []
    for i, (fn, d) in enumerate(M.records(data)):
        if fn == TEXT_OUT and len(d) >= 8:
            y, x, count, options = struct.unpack_from("<4h", d, 0)
            k = 16 if options & 6 else 8
            text = d[k:k + count].decode("cp1252", "replace").strip()
            if text:
                out.append(Cell(i, x, y, text))
    return out


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2212", "-").replace("\u2013", "-")).strip()


def _key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text).lower()


def _words(text: str) -> set[str]:
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", text.lower())}


def _telling(text: str) -> bool:
    """A value that hardly stands in two places by chance: three figures or more."""
    return any(len(n.replace(".", "").lstrip("0")) >= 3 for n in re.findall(r"\d+\.?\d*", text))


@dataclass
class _Grid:
    heads: list[str]  # over the value columns
    rows: list[tuple[str, dict[int, Cell]]]  # label, the value in each column


def _grid(cells: list[Cell]) -> _Grid | None:
    """The drawn texts as a table: labels at the left edge, values in columns to the right, headers above."""
    if not cells:
        return None
    left = min(c.x for c in cells)
    labels = {c.y: c for c in cells if c.x == left}
    if not labels:
        return None
    top = min(labels)
    values = [c for c in cells if c.x != left and c.y in labels]
    if len({(c.y, c.x) for c in values}) != len(values) or not values:
        return None
    wide = max((sorted(c.x for c in values if c.y == y) for y in labels), key=len)
    if any(b - a < 1 for a, b in itertools.pairwise(wide)):
        return None

    def column(c: Cell) -> int:
        return min(range(len(wide)), key=lambda k: abs(wide[k] - c.x))

    rows = []
    for y in sorted(labels):
        row: dict[int, Cell] = {}
        for c in values:
            if c.y == y:
                if column(c) in row:
                    return None
                row[column(c)] = c
        if row:
            rows.append((labels[y].text, row))
    heads = [""] * len(wide)
    for c in sorted((c for c in cells if c.y < top), key=lambda c: (c.y, c.x)):
        heads[column(c)] += c.text
    return _Grid(heads, rows)


def _rows(t: Table) -> dict[tuple, Row]:
    """The rows by where they stand: the headings over them and their own label (numbered when one is repeated)."""
    out: dict[tuple, Row] = {}
    over: list[tuple[int, str]] = []
    for r in t.rows:
        while over and over[-1][0] >= r.level:
            over.pop()
        name = (*(x for _l, x in over), r.label)
        n = 0
        while (*name, n) in out:
            n += 1
        out[(*name, n)] = r
        over.append((r.level, r.label))
    return out


def _columns(g: _Grid, t: Table):
    """The ways the drawn columns can be the table's, in order: by their headers when all are known."""
    names = [_key(c) for c in t.columns]
    heads = [_key(h) for h in g.heads]
    if all(heads) and all(names.count(h) == 1 for h in heads):
        yield [names.index(h) for h in heads]
    elif len(heads) <= len(names):
        yield from (list(c) for c in itertools.islice(itertools.combinations(range(len(names)), len(heads)), MAX_COLUMNS_TRIED))


LETTER = re.compile(r"(?:(?:column|data ?set)[ -])?([A-Z])", re.IGNORECASE)  # a data set named by its place
Sets = list[tuple[str, int | None]]  # the data sets analysed when the table was drawn: title, place among those of now


def _by_letter(names: list[str]) -> bool:
    """Data sets without a title, called A, B, ... by their places (not SD, F or P)."""
    found = {m[1].upper() for m in map(LETTER.fullmatch, names) if m}
    return "A" in found and ("B" in found or len(names) == 1)


def _found(g: _Grid, old: Table, new: Table | None, sets: Sets | None = None) -> list[dict[int, str]]:
    """What each way to read the drawing as this table makes of it: {record: the text now}."""
    moved = sets is not None and [at for _t, at in sets] != list(range(len(sets)))
    before, after = _rows(old), _rows(new) if new is not None else {}
    unsure = moved and _by_letter([where[-2] for where in before])
    out = []
    for cols in _columns(g, old):
        ways: list[list[dict[int, str] | None]] = []
        for label, row in g.rows:
            here: list[dict[int, str] | None] = []
            for where, r in before.items():
                if not all(cols[k] < len(r.cells) and _plain(r.cells[cols[k]]) == _plain(c.text) for k, c in row.items()):
                    continue
                if not any(_telling(c.text) for c in row.values()) and not _words(label) & _words(" ".join(map(str, where))):
                    continue
                now = after.get(where) if not unsure else None
                new_cols = [_place(old, new, c, sets) for c in cols]
                if now is None or any(new_cols[k] is None for k in row):
                    here.append(None)  # no longer there
                else:
                    here.append({c.at: now.cells[new_cols[k]] for k, c in row.items()})
            here = [h for i, h in enumerate(here) if h not in here[:i]]
            if not here:
                break
            ways.append(here)
        else:
            if all(len(w) == 1 and w[0] is not None for w in ways):
                out.append({k: v for w in ways for k, v in (w[0] or {}).items()})
            else:
                out.append({})  # it fits, but not for certain
    return out


def _letter(j: int) -> str:
    return (chr(64 + j // 26) if j >= 26 else "") + chr(65 + j % 26)


def _place(old: Table, new: Table | None, c: int, sets: Sets | None = None) -> int | None:
    """Where a column stands now: a data set's where that is, by its title when it is not known, else by its place."""
    if new is None:
        return None
    if sets is not None:
        places = [at for _t, at in sets]
        if places == list(range(len(places))) and len(new.columns) == len(old.columns):
            return c  # the same data sets, whatever they are called now
        if len(old.columns) == len(sets) and all(h in (t, _letter(j), "") for j, (h, (t, _at)) in
                                                 enumerate(zip(old.columns, sets, strict=True))):
            at = places[c]
            return at if at is not None and at < len(new.columns) else None
        if old.columns == new.columns and not _by_letter(old.columns):
            return c
    elif old.columns == new.columns:
        return c
    name = old.columns[c]
    if sets is not None and _by_letter(old.columns):
        return None
    return new.columns.index(name) if old.columns.count(name) == 1 == new.columns.count(name) else None


def updated(data: bytes, results: list[tuple]) -> bytes | None:
    """The drawing with its values as they are now. results: each analysis's pages when the table was drawn (as its
    file has them, as Refract computes them), what gives the present ones, and the data sets it read (Sets; None or
    left out: not known). None: it is not known for certain which results it shows, or one of them is gone."""
    g = _grid(_cells(data))
    if g is None or not g.rows:
        return None
    found: list[dict[int, str]] = []
    for old, present, *sets in results:
        now, here = None, []
        for page, t in ((p, t) for pages in old for p in pages for t in p.tables):
            if not _found(g, t, t):
                continue
            if now is None:
                now = {(p.name, x.title): x for p in present() for x in p.tables}
            here += _found(g, t, now.get((page.name, t.title)), *sets)
        for f in [f for f in here if f] or here:  # one reading of an analysis's results is enough
            if f not in found:
                found.append(f)
    return _with(data, found[0]) if len(found) == 1 and found[0] else None


def unchanged(results) -> bool:
    """Every number of these results (as for updated) is what it was when the table was drawn."""
    def numbers(pages: list[Page]) -> list[list[str]]:
        return [[c for c in map(_plain, r.cells) if re.match(r"[<>=~\s]*-?\.?\d", c)] for p in pages for t in p.tables for r in t.rows]

    return all(numbers(now) in map(numbers, old) if (now := present()) or old else True for old, present, *_sets in results)


def without(data: bytes, cleared: Callable[[str], str]) -> bytes:
    """The drawing with its texts as `cleared` leaves them (refract.anonymize)."""
    texts = {c.at: cleared(c.text) for c in _cells(data) if cleared(c.text) != c.text}
    return (_with(data, texts) or data) if texts else data


def _with(data: bytes, texts: dict[int, str]) -> bytes | None:
    """The metafile with other texts in these records, each character as wide as the drawing has it elsewhere."""
    steps: dict[int, list[int]] = {}
    every = list(M.records(data))
    if all(_text_out(every[i][1])[0].decode("cp1252", "replace").strip() == new for i, new in texts.items()):
        return data  # nothing is new
    for fn, d in every:
        if fn == TEXT_OUT and len(d) >= 8:
            raw, wide, _k = _text_out(d)
            for c, w in zip(raw, wide, strict=False):
                steps.setdefault(c, []).append(w)
    if not steps:
        return None
    digit = sum(map(sum, steps.values())) // sum(map(len, steps.values()))
    start = (22 if data[:4] == M.PLACEABLE else 0) + 18
    out, largest = bytearray(data[:start]), 0
    for i, (fn, d) in enumerate(every):
        if i in texts:
            raw, _wide, k = _text_out(d)
            try:
                new = texts[i].encode("cp1252")
            except UnicodeEncodeError:
                return None
            if new != raw.strip():
                d = d[:4] + struct.pack("<h", len(new)) + d[6:k] + new + bytes(len(new) % 2) + \
                    struct.pack(f"<{len(new)}h", *(sorted(steps.get(c, [digit]))[len(steps.get(c, [0])) // 2] for c in new))
        words = 3 + (len(d) + 1) // 2
        largest = max(largest, words)
        out += struct.pack("<IH", words, fn) + d + bytes(len(d) % 2)
    out += struct.pack("<IH", 3, 0)
    struct.pack_into("<I", out, start - 12, (len(out) - start + 18) // 2)  # the whole size, in words
    struct.pack_into("<I", out, start - 6, max(largest, 3))
    return bytes(out)


def _text_out(d: bytes) -> tuple[bytes, list[int], int]:
    count, options = struct.unpack_from("<2h", d, 4)
    k = 16 if options & 6 else 8
    at = k + (count + 1) // 2 * 2
    wide = list(struct.unpack_from(f"<{count}h", d, at)) if len(d) >= at + 2 * count else []
    return d[k:k + count], wide, k
