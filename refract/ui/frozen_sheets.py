"""Frozen graphs in the file Prism opens (refract.formats.frozen_graph): written when a graph is saved, and taken over
from a graph that was frozen in Prism.

Prism lays nothing out on a frozen sheet, so a graph is frozen in the file only when Prism itself drew it, with the data
and the formatting it was frozen with. Refract keeps every other one frozen for itself and says why."""

from __future__ import annotations

import struct

from ..formats import bundle as B
from ..formats import frozen_graph as FG
from ..formats import prism_writer as PW
from ..formats.pcff import walker
from ..model.document import NativeGraph

NOT_DRAWN = "Prism has not drawn it yet"
COLOURS = 0x0852  # the only chunk a graph may differ in from the one Prism laid out
UNREADABLE = (NotImplementedError, ValueError, ArithmeticError, LookupError, AssertionError, struct.error)


def prism_uid(sheet) -> str | None:
    """The uid of the graph sheet Prism shows for a graph."""
    return sheet.prism_uid if isinstance(sheet, NativeGraph) else sheet.uid


def _data(uid: str) -> str:
    return f"graphs/{uid}/data.bin"


def _drawn(doc, sheet):
    """The graph as Prism's own file has it, of the data it is (or was) frozen with, and their table."""
    from ..render import from_prism

    uid = prism_uid(sheet)
    i = next((i for i, g in enumerate(doc.project.graphs) if g.uid and g.uid == uid), None)
    if i is None:
        raise FG.CannotKeep(NOT_DRAWN)
    project, results, _source, _edited = doc._frozen_view(sheet)
    g = from_prism.graph(project, i, doc.archive, results=results)
    return g, next(iter(from_prism.source_tables(project, i, doc.archive)), None)


def _moved(arc, now, then) -> bool:
    """A table, as it was when a graph was frozen, is not the one in the file."""
    if then.sheet_uid:
        return PW.table_changed(arc, then)

    def content(t):  # it was frozen before its first save: by its cells
        out = []
        for d in (t.x, *t.datasets):
            for sub in d.subcolumns if d is not None else ():
                cells = [str(c).strip() for c in sub]
                while cells and not cells[-1]:
                    cells.pop()
                out.append(cells)
        return [c for c in out if c]

    return not now.sheet_uid or content(PW.read_table(arc, now.sheet_uid, [])) != content(then)


def _look(ch: list) -> list[tuple]:
    return [(c.tag, c.payload) for c in ch if c.tag != COLOURS]


def looks_other(before: bytes, now: bytes) -> bool:
    """Two states of a graph differ in more than colours."""
    return _look(walker.parse(before)) != _look(walker.parse(now))


def _records(doc, sheet, snapshot: dict, blob: bytes) -> list:
    uid = prism_uid(sheet)
    if doc.archive is None or not doc.archive.has(_data(uid)):
        raise FG.CannotKeep(NOT_DRAWN)
    ch = FG.release(walker.parse(blob))
    if not FG.laid_out(ch):
        raise FG.CannotKeep(NOT_DRAWN)
    if snapshot.get("edited") or uid in doc._stale or uid in doc._stale_copies or \
            any(_moved(doc.archive, now, t) for now, t in snapshot["tables"] if not t.is_result):
        raise FG.CannotKeep("Prism has not drawn it with these data yet")
    before = doc.original_blobs.get(uid) if uid in doc._held_formats else None
    if before is not None and _look(FG.release(walker.parse(before))) != _look(ch):
        raise FG.CannotKeep("Prism has not drawn it with this formatting yet")
    g, table = _drawn(doc, sheet)
    return FG.frozen(g, ch, table)


def write(doc, arc, sheet, snapshot: dict) -> tuple[list[str], str | None]:
    """Freeze a graph in the file as well. Returns the entries changed, and why it is not (None: it is)."""
    uid = prism_uid(sheet)
    name = _data(uid)
    if not uid or not arc.has(name):
        return [], NOT_DRAWN if not uid else "this kind of graph"
    blob = arc.read(name)
    written = doc._marks_written.get(id(sheet), (None, None))[1]
    if uid in doc._in_prism and written is not None and written.snapshot is snapshot and \
            doc.archive is not None and doc.archive.has(name) and doc.archive.read(name) == blob:
        return [], None  # as the last save left it
    try:
        chunks = _records(doc, sheet, snapshot, blob)
    except (FG.CannotKeep, *UNREADABLE) as e:
        return (release(doc, arc, uid) if uid in doc._in_prism else []), str(e) or "this kind of graph"
    doc._in_prism.add(uid)
    return FG.write(arc, uid, chunks), None


def release(doc, arc, uid: str) -> list[str]:
    """Let a graph follow its data again in the file."""
    doc._in_prism.discard(uid)
    if uid in doc.original_blobs:
        doc.original_blobs[uid] = walker.serialize(FG.release(walker.parse(doc.original_blobs[uid])))
    return FG.write(arc, uid, None) if arc.has(_data(uid)) else []


def flagged(arc, uid: str | None) -> bool:
    name = f"graphs/{uid}/sheet.json"
    try:
        return bool(uid) and arc.has(name) and B.get_json(arc, name).get("isFrozen") is True
    except (ValueError, AttributeError):
        return False


def shows_other(doc, sheet) -> bool:
    """A graph frozen in the file shows something else than what Refract froze it with (frozen again in Prism)."""
    try:
        theirs = walker.parse(doc.archive.read(_data(prism_uid(sheet))))
        g, table = _drawn(doc, sheet)
        return g.family != "pie" and not FG.alike(FG.frozen(g, FG.release(theirs), table), theirs)
    except (FG.CannotKeep, *UNREADABLE):
        return False  # it cannot be told


def adopt(doc, sheet) -> dict | None:
    """What a graph frozen in Prism shows, when that is the data the file has now; None: of other data, or not known."""
    uid = prism_uid(sheet)
    try:
        theirs = walker.parse(doc.archive.read(_data(uid)))
        g, table = _drawn(doc, sheet)
        if g.family == "pie":  # its record does not tell what its slices are
            return None
        ours = FG.frozen(g, FG.release(theirs), table)
        return doc._snapshot(sheet) if FG.alike(ours, theirs) else None
    except (FG.CannotKeep, *UNREADABLE):
        return None
