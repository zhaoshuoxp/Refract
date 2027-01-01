"""Clear who made a document (`refract anonymize`): the account names, the info sheets' personal fields and notes,
the text of floating notes, and the places where a sheet's title or a text on a graph or a page shows one of those
fields. The data tables' own cells and data set titles stay as they are."""

from __future__ import annotations

import json
import re
import struct

from .formats import bundle as B
from .formats import native_graphs, own_formats, sheet_marks
from .formats.pcff import texts as TX
from .formats.pcff.walker import parse, serialize
from .formats.zipio import ZipArchive

PERSONAL = {"Experimenter", "Notebook ID", "Experiment ID", "Project"}
# Refract's own entries: keys whose values are its words, colours and names of things, never a text...
WORDS = {"@class", "$id", "kind", "style", "error", "plot", "stars", "whiskers", "font", "family", "symbol", "format",
         "data_format", "dataFormat", "wrote", "role", "status", "state"}
CELLS = {"subcolumns", "subs"}  # ... and those of a table's cells
_ID = re.compile(r"(prism:|refract:)?[0-9A-Fa-f]{8}(-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}|#[0-9A-Fa-f]{3,8}")


def _info(arc: ZipArchive, name: str) -> set[str]:
    """Clear an info sheet; returns what its personal fields held."""
    held: set[str] = set()

    def edit(j):
        for c in j.get("constants", []):
            title, value = c.get("name"), c.get("value")
            if isinstance(title, dict):  # rich text (Prism 11.1): {"string", "version", "formatting"}
                title = title.get("string")
            if title in PERSONAL:
                text = value.get("string") if isinstance(value, dict) else value
                if isinstance(text, str) and text.strip():
                    held.add(text.strip())
                c["value"] = ""
        j["notesText"] = ""

    B.edit_json(arc, name, edit)
    return held


def _cleared(text: str, held: list[str]) -> str:
    """The text without those values, where they stand as words of their own ("12", but not in "0.125")."""
    for v in held:
        text = re.sub(rf"(?<![\w.]){re.escape(v)}(?![\w]|\.\d)", "", text)
    return text


def _blob(data: bytes, held: list[str]) -> bytes:
    """A graph's or a page's data without those values in its texts."""
    if not held or data[:4] != b"PCFF":
        return data
    chunks = parse(data)
    changed = False
    for i, c in enumerate(chunks):
        if c.tag != 0x802B or not c.payload or len(c.payload) < 10 or i + 1 >= len(chunks) or \
                chunks[i + 1].tag != TX.TEXT:
            continue
        text = TX.read(chunks, i)
        if _cleared(text, held) != text:
            changed |= TX.set_text(chunks, struct.unpack_from("<H", c.payload)[0], _cleared(text, held))
    return serialize(chunks) if changed else data


def _tree(j, held: list[str], names: dict[str, str], key: str = ""):
    """Refract's own entries: such values out of every text, whatever its key. names: what each sheet's
    title becomes, and the data set titles, which stay (a graph names its variables by them)."""
    if isinstance(j, dict):
        link = j.get("link")
        if isinstance(link, dict) and link.get("kind") == "info" and link.get("name") in PERSONAL:
            j = {**j, "text": ""}
        return {names.get(k, k): v if k in CELLS else _signature(v, held, names) if k == "sig" and isinstance(v, str) else
                _tree(v, held, names, k) for k, v in j.items()}
    if isinstance(j, list):
        return [_tree(v, held, names, key) for v in j]
    if not isinstance(j, str) or key in WORDS or _ID.fullmatch(j):
        return j
    return names[j] if j in names else _cleared(j, held)


def _signature(sig: str, held: list[str], names: dict[str, str]) -> str:
    """What a graph looked like when its Prism copy was written: a JSON text with the same texts in it."""
    try:
        return json.dumps(_tree(json.loads(sig), held, names), sort_keys=True)
    except ValueError:
        return sig


def _sheet_titles(arc: ZipArchive, held: list[str]) -> dict[str, str]:
    """Clear those values from the sheets' titles; {title: what it became}, for the texts that name a sheet."""
    titles = [m.get("title") for m in (B.get_json(arc, "document.json").get("sheetAttributesMap") or {}).values()
              if isinstance(m, dict)]
    for n, k in ((native_graphs.ENTRY, "graphs"), (native_graphs.LAYOUTS, "layouts")):
        j = json.loads(arc.read(n)) if arc.has(n) else {}
        titles += [g.get("title") for g in (j.get(k) if isinstance(j, dict) else None) or [] if isinstance(g, dict)]
    known = [t for t in dict.fromkeys(titles) if isinstance(t, str)]
    names: dict[str, str] = {t: t for t in known if _cleared(t, held) == t}
    for t in known:
        if t not in names:
            base = title = " ".join(_cleared(t, held).split()) or "Untitled"
            n = 2
            while title in names.values():
                title, n = f"{base} ({n})", n + 1
            names[t] = title
    if all(a == b for a, b in names.items()):
        return names

    def edit(j):
        for m in [j, *(j.get("inputSheets") or []), *(j.get("sheetAttributesMap") or {}).values()]:
            if isinstance(m, dict) and names.get(m.get("title"), m.get("title")) != m.get("title"):
                m["title"] = names[m["title"]]

    for n in arc.names():
        if n == "document.json" or n.endswith("/sheet.json"):
            B.edit_json(arc, n, edit)
    return names


def _data_set_titles(arc: ZipArchive) -> list[str]:
    out = []
    for n in arc.names():
        if n.startswith("data/sets/") and n.endswith(".json"):
            t = B.get_json(arc, n).get("title")
            t = t.get("string") if isinstance(t, dict) else t
            if isinstance(t, str) and t:
                out.append(t)
    return out


def _notes(j: dict) -> dict:
    return {**j, "text": {"string": "", "version": 1, "formatting": []}}


def anonymize(arc: ZipArchive) -> None:
    def doc(d):
        for k in ("createdBy", "modifiedBy"):
            if isinstance(d.get(k), dict):
                d[k]["user"] = ""

    from .render import placed_tables  # (loads the statistics)

    B.edit_json(arc, "document.json", doc)
    values: set[str] = set()
    for n in arc.names():
        if n.startswith("info/") and n.endswith("sheet.json"):
            values |= _info(arc, n)
    held = sorted(values, key=len, reverse=True)
    names = {**{t: t for t in _data_set_titles(arc)}, **_sheet_titles(arc, held)} if held else {}
    formats, stale, axes = own_formats.read(arc), sheet_marks.read_stale(arc), sheet_marks.read_stale_axes(arc)
    for n in arc.names():
        if "/floating_notes/" in n and n.endswith(".json"):
            arc.put(n, json.dumps(_notes(json.loads(arc.read(n))), ensure_ascii=False).encode("utf-8"))
        elif n.endswith("data.bin"):
            old = arc.read(n)
            new = _blob(old, held)
            if new != old:
                arc.put(n, new)
        elif held and n.endswith(".wmf"):  # a results table placed on a graph
            old = arc.read(n)
            new = placed_tables.without(old, lambda text: _cleared(text, held))
            if new != old:
                arc.put(n, new)
        elif n.startswith("x-refract/") and n.endswith(".json") and n not in (own_formats.ENTRY, sheet_marks.STALE, sheet_marks.CLOCKS):
            j = _tree(json.loads(arc.read(n)), held, names)
            for m in (j.get("sheets") or {}).values() if isinstance(j, dict) and isinstance(j.get("sheets"), dict) else ():
                if isinstance(m, dict) and m.get("notes"):
                    m["notes"] = [_notes(x) for x in m["notes"]]
            arc.put(n, json.dumps(j, indent=1, ensure_ascii=False).encode("utf-8"))
    # both are tied to the graphs' data as they are now
    if stale:
        sheet_marks.write_stale(arc, stale, axes)
    if formats:
        own_formats.write(arc, {uid: (_tree(fmt, held, names), None if before is None else _blob(before, held))
                                for uid, (fmt, before) in formats.items()})
