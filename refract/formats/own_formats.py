"""The formatting of a file's graphs that Prism's graph cannot hold (x-refract/formats.json).

A save patches what it can into the graph's own data; letters, locks, links, moved texts and the like would be gone
when the file is opened again. For such graphs the whole formatting is kept, with the graph's data as they were before
any of it. It counts only while the graph is still the one that save wrote: once Prism has saved it again, Prism's
graph is what is shown."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import zlib

from .zipio import ZipArchive

ENTRY = "x-refract/formats.json"


def _digest(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def _data(arc: ZipArchive, uid: str) -> str | None:
    """The entry holding a graph (a Multiple-variables graph is JSON in its sheet)."""
    return next((n for n in (f"graphs/{uid}/data.bin", f"graphs/{uid}/sheet.json") if arc.has(n)), None)


def read(arc: ZipArchive) -> dict[str, tuple[dict, bytes | None]]:
    """uid of a graph -> (its formatting, its data before it; None: nothing of it is in the data), for the graphs nothing else has written since."""
    from .sheet_marks import _entry

    out = {}
    for uid, j in (_entry(arc, ENTRY).get("graphs") or {}).items():
        try:
            name = _data(arc, uid)
            if name and _digest(arc.read(name)) == j["wrote"] and isinstance(j["format"], dict):
                before = j.get("before")
                out[uid] = (j["format"], None if before is None else zlib.decompress(base64.b64decode(before)))
        except (KeyError, TypeError, ValueError, AttributeError, binascii.Error, zlib.error):
            continue  # the graph is shown as Prism has it
    return out


def write(arc: ZipArchive, held: dict[str, tuple[dict, bytes | None]]) -> bool:
    from .native_graphs import VERSION, _write_entry

    body = {uid: {"wrote": _digest(arc.read(name)), "format": fmt,
                  "before": None if blob is None else base64.b64encode(zlib.compress(blob, 9)).decode("ascii")}
            for uid, (fmt, blob) in sorted(held.items()) if (name := _data(arc, uid))}
    data = json.dumps({"version": VERSION, "graphs": body}, ensure_ascii=False, sort_keys=True) + "\n"
    return _write_entry(arc, ENTRY, data.encode("utf-8") if body else None)
