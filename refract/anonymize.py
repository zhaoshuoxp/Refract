"""Clear who made a document (`refract anonymize`): the account names, the info sheets' personal fields and notes,
the text of floating notes, and the places where a text on a graph or a page shows one of those fields."""

from __future__ import annotations

import json
import re
import struct

from .formats import bundle as B
from .formats import own_formats, sheet_marks
from .formats.pcff import texts as TX
from .formats.pcff.walker import parse, serialize
from .formats.zipio import ZipArchive

PERSONAL = {"Experimenter", "Notebook ID", "Experiment ID", "Project"}
SHOWN = {"text", "title", "label"}  # what a graph or a page writes, in Refract's own entries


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


def _tree(j, held: list[str]):
    """Refract's own entries: such values out of every text; floating notes emptied."""
    if isinstance(j, dict):
        link = j.get("link")
        if isinstance(link, dict) and link.get("kind") == "info" and link.get("name") in PERSONAL:
            j = {**j, "text": ""}
        return {k: _cleared(v, held) if k in SHOWN and isinstance(v, str) else
                _signature(v, held) if k == "sig" and isinstance(v, str) else _tree(v, held) for k, v in j.items()}
    return [_tree(v, held) for v in j] if isinstance(j, list) else j


def _signature(sig: str, held: list[str]) -> str:
    """What a graph looked like when its Prism copy was written: a JSON text with the same texts in it."""
    try:
        return json.dumps(_tree(json.loads(sig), held), sort_keys=True)
    except ValueError:
        return sig


def _notes(j: dict) -> dict:
    return {**j, "text": {"string": "", "version": 1, "formatting": []}}


def anonymize(arc: ZipArchive) -> None:
    def doc(d):
        for k in ("createdBy", "modifiedBy"):
            if isinstance(d.get(k), dict):
                d[k]["user"] = ""

    B.edit_json(arc, "document.json", doc)
    values: set[str] = set()
    for n in arc.names():
        if n.startswith("info/") and n.endswith("sheet.json"):
            values |= _info(arc, n)
    held = sorted(values, key=len, reverse=True)
    formats, stale = own_formats.read(arc), sheet_marks.read_stale(arc)
    for n in arc.names():
        if "/floating_notes/" in n and n.endswith(".json"):
            arc.put(n, json.dumps(_notes(json.loads(arc.read(n))), ensure_ascii=False).encode("utf-8"))
        elif n.endswith("data.bin"):
            old = arc.read(n)
            new = _blob(old, held)
            if new != old:
                arc.put(n, new)
        elif n.startswith("x-refract/") and n.endswith(".json") and n not in (own_formats.ENTRY, sheet_marks.STALE, sheet_marks.CLOCKS):
            j = _tree(json.loads(arc.read(n)), held)
            for m in (j.get("sheets") or {}).values() if isinstance(j, dict) and isinstance(j.get("sheets"), dict) else ():
                if isinstance(m, dict) and m.get("notes"):
                    m["notes"] = [_notes(x) for x in m["notes"]]
            arc.put(n, json.dumps(j, indent=1, ensure_ascii=False).encode("utf-8"))
    # both are tied to the graphs' data as they are now
    if stale:
        sheet_marks.write_stale(arc, stale)
    if formats:
        own_formats.write(arc, {uid: (_tree(fmt, held), None if before is None else _blob(before, held))
                                for uid, (fmt, before) in formats.items()})
