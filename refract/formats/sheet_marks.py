"""What is marked on a sheet as a whole: its colour in the navigator, floating notes, and whether it is frozen
(docs/format/findings.md, "Sheet marks").

Prism's own places for them are used for sheets Prism has: `sheetAttributesMap[<uid>]` of document.json holds
"highlightColor" ("#rrggbbaa", white: none) and "isFrozen"; a sheet's sheet.json lists its "floatingNotes", each a
file in the folder floating_notes beside it. Refract's graphs and layouts keep theirs in x-refract/sheets.json, and
what a frozen sheet shows (the data and results it was frozen with) is in x-refract/frozen.json.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import uuid
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any

from ..model.document import DataSet, DataTable
from . import bundle as B
from .zipio import ZipArchive

SHEETS = "x-refract/sheets.json"
FROZEN = "x-refract/frozen.json"
STALE = "x-refract/stale.json"
CLOCKS = "x-refract/clocks.json"
NOTE_COLORS = ("yellow", "blue", "green", "orange", "steel")  # Prism's names for a note's colours
NO_COLOR = "#ffffffff"


@dataclass(frozen=True)
class Note:
    text: str = ""
    color: str = "yellow"
    place: tuple[float, float] | None = None  # px from the sheet's top left; None: the top right corner
    size: tuple[float, float] = (200.0, 140.0)
    collapsed: bool = False
    read_only: bool = False
    uid: str = field(default_factory=lambda: str(uuid.uuid4()).upper())
    raw: dict | None = field(default=None, compare=False)  # as Prism stored it


@dataclass(frozen=True)
class Marks:
    color: str | None = None  # "#rrggbb"
    frozen: bool = False
    # {"results": {analysis uid (or title: kept, below): results}, "tables": [(the table, a copy)], "edited", "current"}; None: frozen
    # by Prism, which keeps the results it stored
    snapshot: dict | None = field(default=None, compare=False)
    notes: tuple[Note, ...] = ()


NONE = Marks()


def kept(results: dict, a) -> dict | None:
    """An analysis's results in a snapshot: by its uid, or by its title (frozen before its first save, or by 0.8.5)."""
    return results.get(a.uid or a.title, results.get(a.title))


# -------------------------------------------------------------------- reading
def _pair(v, sep=";") -> tuple[float, float] | None:
    try:
        a, b = str(v).split(sep)
        return float(a), float(b)
    except ValueError:
        return None


def _note_of(j: dict) -> Note:
    text = j.get("text")
    size = j.get("size") if isinstance(j.get("size"), dict) else {}
    place = _pair(j.get("position"))
    return Note((text.get("string") if isinstance(text, dict) else text) or "", j.get("color") or "yellow",
                None if place is None or place[0] < 0 or place[1] < 0 else place,
                (float(size.get("width") or 200), float(size.get("height") or 140)), j.get("isCollapsed") is True,
                j.get("isReadOnly") is True, str(j.get("uid") or ""), j)


def folder(arc: ZipArchive, uid: str) -> str | None:
    """The folder of a sheet in the bundle."""
    return next((f"{k}/{uid}" for k in ("graphs", "data/sheets", "analyses", "info", "layouts")
                 if arc.has(f"{k}/{uid}/sheet.json")), None)


def read_prism(arc: ZipArchive) -> dict[str, Marks]:
    """uid -> marks, of the sheets that have any."""
    out: dict[str, Marks] = {}
    try:
        attrs = B.get_json(arc, "document.json").get("sheetAttributesMap") or {}
    except (KeyError, ValueError, AttributeError):
        return out
    for uid, a in attrs.items() if isinstance(attrs, dict) else ():
        if not isinstance(a, dict):
            continue
        c = a.get("highlightColor")
        color = c[:7].lower() if isinstance(c, str) and len(c) == 9 and c.lower() != NO_COLOR and \
            c[7:] != "00" else None
        if color or a.get("isFrozen") is True:
            out[uid] = Marks(color, a.get("isFrozen") is True)
    found: dict[str, dict[str, Note]] = {}
    for name in arc.names():
        if "/floating_notes/" not in name or not name.endswith(".json"):
            continue
        try:
            note = _note_of(B.get_json(arc, name))
        except (ValueError, AttributeError, TypeError):
            continue
        found.setdefault(name.split("/floating_notes/")[0], {})[name.rpartition("/")[2][:-5]] = note
    for at, notes in found.items():  # the sheet lists its notes; a file it does not name is one Prism dropped
        try:
            listed = B.get_json(arc, f"{at}/sheet.json").get("floatingNotes") or []
        except (KeyError, ValueError, AttributeError):
            continue
        shown = tuple(notes[u] for u in listed if isinstance(u, str) and u in notes)
        if shown:
            uid = at.rpartition("/")[2]
            out[uid] = replace(out.get(uid, NONE), notes=shown)
    return out


# -------------------------------------------------------------------- writing
def _note_json(n: Note, fen: int) -> dict:
    out = dict(n.raw) if n.raw else {
        "@class": "FloatingNote", "$id": "floating_note/floating_note.schema.json", "color": n.color, "text": {},
        "position": "-1;-1", "positionCollapsed": "0;0", "size": {}, "screenWidth": {"width": 0.0, "height": 0.0},
        "screenDPI": 96, "isAuto": False, "isCollapsed": False, "isReadOnly": False, "isCompatibilityNote": False,
        "uid": n.uid, "fenID": fen}
    was = out.get("text") if isinstance(out.get("text"), dict) else {}
    if was.get("string") != n.text:
        out["text"] = {"string": n.text, "version": 1, "formatting": [
            {"range": f"0~{max(len(n.text) - 1, 0)}", "attributes": {"fontSize": 12.0, "tabSpacing": 1.5}}]
            if n.text else []}
    out["color"], out["isCollapsed"] = n.color, n.collapsed
    out["position"] = "-1;-1" if n.place is None else f"{round(n.place[0])};{round(n.place[1])}"
    out["size"] = {"width": float(n.size[0]), "height": float(n.size[1])}
    return out


def write_prism(arc: ZipArchive, uid: str, title: str, old: Marks, new: Marks) -> list[str]:
    """One sheet's marks written where Prism keeps them. Returns the entries changed."""
    at = folder(arc, uid)
    if at is None:
        return []
    touched = []
    stays = new.frozen and (new.snapshot is None or bool(new.snapshot.get("current")))  # Prism keeps its results
    was = old.frozen and (old.snapshot is None or bool(old.snapshot.get("current")))
    stays, was = (stays, was) if at.startswith("analyses/") else (False, False)
    if old.color != new.color or stays != was:
        def attributes(d):
            a = d.setdefault("sheetAttributesMap", {}).setdefault(uid, {"title": title})
            if old.color != new.color:
                a["highlightColor"] = f"{new.color}ff" if new.color else NO_COLOR
            if stays:
                a["isFrozen"] = True
            elif at.startswith("analyses/"):  # (a graph's: frozen_graph.write)
                a.pop("isFrozen", None)

        B.edit_json(arc, "document.json", attributes)
        touched.append("document.json")
    if old.notes != new.notes:
        notes = f"{at}/floating_notes/"
        gone = {n.uid for n in old.notes} - {n.uid for n in new.notes}
        for u in gone:
            if arc.has(f"{notes}{u}.json"):
                arc.remove(f"{notes}{u}.json")
        fen = max([0, *(int(n.raw.get("fenID") or 0) for n in (*old.notes, *new.notes) if n.raw)])
        if new.notes and not arc.has(notes):
            arc.add(notes)
        for n in new.notes:
            if n.raw is None:
                fen += 1
            data = _note_json(n, fen)
            if arc.has(f"{notes}{n.uid}.json"):
                B.put_json(arc, f"{notes}{n.uid}.json", data)
            else:
                arc.add(f"{notes}{n.uid}.json", b"{}")
                B.put_json(arc, f"{notes}{n.uid}.json", data)
        if not new.notes and arc.has(notes):
            arc.remove(notes)

        def listed(s):
            if new.notes:
                s["floatingNotes"] = [n.uid for n in new.notes]
            else:
                s.pop("floatingNotes", None)

        B.edit_json(arc, f"{at}/sheet.json", listed)
        touched += [notes, f"{at}/sheet.json"]
    return touched


# ----------------------------------------------- Refract's own graphs and layouts
def _entry(arc: ZipArchive, name: str) -> dict:
    if not arc.has(name):
        return {}
    try:
        j = json.loads(arc.read(name))
    except ValueError:
        return {}
    return j if isinstance(j, dict) else {}


def read_own(arc: ZipArchive) -> dict[str, Marks]:
    out = {}
    for uid, m in (_entry(arc, SHEETS).get("sheets") or {}).items():
        if isinstance(m, dict):
            notes = tuple(_note_of(n) for n in m.get("notes") or [] if isinstance(n, dict))
            out[uid] = Marks(m.get("color") if isinstance(m.get("color"), str) else None, m.get("frozen") is True,
                             None, notes)
    return out


def write_own(arc: ZipArchive, marks: dict[str, Marks]) -> bool:
    from .native_graphs import VERSION, _write_entry

    body = {uid: {**({"color": m.color} if m.color else {}), **({"frozen": True} if m.frozen else {}),
                  **({"notes": [_note_json(n, 0) for n in m.notes]} if m.notes else {})}
            for uid, m in marks.items() if m != NONE}
    data = json.dumps({"version": VERSION, "sheets": body}, indent=1, ensure_ascii=False) + "\n"
    return _write_entry(arc, SHEETS, data.encode("utf-8") if body else None)


# ------------------------------------------------------------- what is frozen
KINDS = {"DataTable": DataTable, "DataSet": DataSet}


def encode(v: Any) -> Any:
    """A value as JSON, with marks for what JSON has no form of (not a number, tuples, tables, ...)."""
    if v is None or isinstance(v, bool | int):
        return v
    if isinstance(v, str):
        return str(v)
    if isinstance(v, float):
        v = float(v)
        return v if math.isfinite(v) else {"~f": repr(v)}
    if isinstance(v, bytes):
        return {"~b": base64.b64encode(v).decode("ascii")}
    if isinstance(v, list):
        return [encode(x) for x in v]
    if isinstance(v, tuple):
        return {"~t": [encode(x) for x in v]}
    if isinstance(v, set | frozenset):
        return {"~s": [encode(x) for x in sorted(v, key=repr)]}
    if isinstance(v, dict):
        if all(isinstance(k, str) and not k.startswith("~") for k in v):
            return {k: encode(x) for k, x in v.items()}
        return {"~d": [[encode(k), encode(x)] for k, x in v.items()]}
    if is_dataclass(v) and type(v).__name__ in KINDS:
        return {"~o": type(v).__name__, "~v": {f.name: encode(getattr(v, f.name)) for f in fields(v)}}
    if hasattr(v, "tolist"):  # numpy's numbers and arrays
        return encode(v.tolist())
    raise TypeError(f"cannot keep a {type(v).__name__}")


def decode(v: Any) -> Any:
    if isinstance(v, list):
        return [decode(x) for x in v]
    if not isinstance(v, dict):
        return v
    if "~f" in v:
        return float(v["~f"])
    if "~b" in v:
        return base64.b64decode(v["~b"])
    if "~t" in v:
        return tuple(decode(x) for x in v["~t"])
    if "~s" in v:
        return {decode(x) for x in v["~s"]}
    if "~d" in v:
        return {decode(k): decode(x) for k, x in v["~d"]}
    if "~o" in v:
        cls = KINDS[v["~o"]]
        known = {f.name for f in fields(cls)}
        return cls(**{k: decode(x) for k, x in v["~v"].items() if k in known})
    return {k: decode(x) for k, x in v.items()}


def read_frozen(arc: ZipArchive, project) -> dict[str, dict]:
    """uid of a frozen sheet -> its snapshot."""
    by_uid = {t.sheet_uid: t for t in project.tables if t.sheet_uid}
    out = {}
    for uid, j in (_entry(arc, FROZEN).get("sheets") or {}).items():
        try:
            tables = [(by_uid[u], decode(t)) for u, t in j["tables"].items() if u in by_uid]
            out[uid] = {"results": decode(j["results"]), "tables": tables, "edited": j.get("edited") is True,
                        "current": j.get("current") is True,
                        "no_table": [x for x in j.get("no_table") or [] if isinstance(x, str)]}
        except (KeyError, TypeError, ValueError, AttributeError):
            project.warnings.append(f"{FROZEN}: a frozen sheet's data could not be read; it follows the data again")
    return out


def read_in_prism(arc: ZipArchive) -> set[str]:
    """The sheets among them that Refract froze in the file Prism opens as well."""
    sheets = _entry(arc, FROZEN).get("sheets") or {}
    return {uid for uid, j in sheets.items() if isinstance(j, dict) and j.get("in_prism") is True}


def _stale_data(arc: ZipArchive, uid: str) -> str | None:
    """The entry that Prism rewrites when it draws a graph, or computes an analysis, anew."""
    return next((n for n in (f"analyses/{uid}/results.json", f"graphs/{uid}/data.bin", f"graphs/{uid}/sheet.json")
                 if arc.has(n)), None)


def read_stale(arc: ZipArchive) -> set[str]:
    """The graphs and analyses whose data were edited here and which Prism has not drawn or computed since."""
    out = set()
    for uid, wrote in (_entry(arc, STALE).get("sheets") or {}).items():
        name = _stale_data(arc, uid)
        if name and hashlib.sha256(arc.read(name)).hexdigest() == wrote:
            out.add(uid)
    return out


def read_stale_axes(arc: ZipArchive) -> dict[str, list]:
    """For those graphs, the axis ranges Prism drew them with (refract.render.qt.cached_ranges), by uid."""
    out = {}
    for uid, axes in (_entry(arc, STALE).get("axes") or {}).items():
        try:
            found = [None if a is None else tuple((float(lo), float(hi), float(tick)) for lo, hi, tick in a) for a in axes]
        except (TypeError, ValueError):
            continue
        if len(found) == 3 and all(a is None or len(a) == 2 for a in found):
            out[uid] = found
    return out


def write_stale(arc: ZipArchive, uids: set[str], axes: dict[str, list]) -> bool:
    from .native_graphs import VERSION, _write_entry

    body = {u: hashlib.sha256(arc.read(n)).hexdigest() for u in sorted(uids) if (n := _stale_data(arc, u))}
    kept = {u: axes[u] for u in body if any(axes.get(u) or ())}
    data = json.dumps({"version": VERSION, "sheets": body, **({"axes": kept} if kept else {})}, indent=1) + "\n"
    return _write_entry(arc, STALE, data.encode("utf-8") if body else None)


def write_clocks(arc: ZipArchive, project) -> bool:
    """The units of the columns of dates and elapsed times: Prism 11.1 loses them when it saves a file with
    analyses, and then computes per millisecond (E-date-units-prism)."""
    from .native_graphs import VERSION, _write_entry

    body = {}
    for t in project.tables:
        s = (t.x.clock or (t.x.raw or {}).get("dateTimeConversion")) if t.x is not None and t.x.uid and not t.is_result else None
        if isinstance(s, dict) and s.get("units") not in (None, LOST_UNITS):
            body[t.x.uid] = s
    data = json.dumps({"version": VERSION, "sheets": body}, indent=1) + "\n"
    return _write_entry(arc, CLOCKS, data.encode("utf-8") if body else None)


LOST_UNITS = "Milliseconds"


def restore_clocks(arc: ZipArchive, project) -> list[DataSet]:
    """Gives the columns whose units Prism lost since Refract saved the file their own again; which ones."""
    had = _entry(arc, CLOCKS).get("sheets") or {}
    out = []
    for t in project.tables:
        s = had.get(t.x.uid) if t.x is not None and t.x.uid else None
        now = (t.x.raw or {}).get("dateTimeConversion") if s else None
        if isinstance(s, dict) and s.get("units") and (now or {}).get("units") in (None, LOST_UNITS):
            t.x.raw = {**(t.x.raw or {}), "dateTimeConversion": s}
            out.append(t.x)
    return out


def write_restored(arc: ZipArchive, columns: list[DataSet]) -> list[str]:
    """Those units in the columns' own files."""
    touched = []
    for d in columns:
        name = f"data/sets/{d.uid}.json"
        if arc.has(name):
            j = json.loads(arc.read(name))
            if j.get("dateTimeConversion") != d.raw["dateTimeConversion"]:
                j["dateTimeConversion"] = d.raw["dateTimeConversion"]
                B.put_json(arc, name, j)
                touched.append(name)
    return touched


def write_frozen(arc: ZipArchive, snapshots: dict[str, dict], in_prism: set[str] = frozenset()) -> bool:
    from .native_graphs import VERSION, _write_entry

    body = {uid: {"results": encode(s["results"]), "edited": bool(s.get("edited")), "current": bool(s.get("current")),
                  "tables": {t.sheet_uid: encode(copy) for t, copy in s["tables"] if t.sheet_uid},
                  **({"no_table": s["no_table"]} if s.get("no_table") else {}),
                  **({"in_prism": True} if uid in in_prism else {})}
            for uid, s in snapshots.items()}
    data = json.dumps({"version": VERSION, "sheets": body}, ensure_ascii=False) + "\n"
    return _write_entry(arc, FROZEN, data.encode("utf-8") if body else None)
