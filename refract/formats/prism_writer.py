"""Write edited data tables back into a .prism bundle with minimal change.

Only tables whose cells changed are rewritten. For each such table
(prismbinder docs/format §5 "Derived state"):
  data.csv      rebuilt from the model (cells are stored text)
  content.json  numberOfRows / numberOfColumns follow the shape
  data.dt       new revision token (Prism recomputes it on save; E4)
  data sets     replicates[].firstRow/lastRow recomputed (union span of the
                data set's subcolumns); per-range spans for `replicate ranges`.
                Caches Prism does not maintain (realsCount, ...) are preserved.
Everything else (graphs, analyses, other tables) is carried byte for byte.
"""

from __future__ import annotations

import copy
import csv
import io
import json
from dataclasses import replace
from itertools import islice, zip_longest

from ..model import dates
from ..model.document import (
    LIMITS,
    DataSet,
    DataTable,
    Project,
    distances_of,
    subcolumns_for,
    to_number,
)
from . import bundle as B
from . import bundle_builder as BB
from . import cellmeta
from .bundle_builder import new_token
from .prism_reader import _plain, _title, read_table
from .zipio import ZipArchive, write_atomic


def _columns(t: DataTable) -> list[list[str]]:
    """Inverse of the reader's column mapping."""
    cols: list[list[str]] = []
    if t.row_titles is not None:
        cols.append(t.row_titles.subcolumns[0])
    if t.x is not None and t.x.generated is None:
        cols.extend(t.x.subcolumns)
    for d in t.datasets:
        cols.extend(d.subcolumns)
    return cols


def stored(t: DataTable) -> DataTable:
    """The table with the values the file holds (limits as their distances from the value, dates and times in
    Prism's own form)."""
    t = _with_stored_dates(t)
    if t.data_format != LIMITS:
        return t
    return replace(t, datasets=[replace(d, subcolumns=distances_of(d.subcolumns)) for d in t.datasets])


def _with_stored_dates(t: DataTable) -> DataTable:
    kind = dates.kind_of(t.x.format, t.x.raw) if t.x is not None and t.x.generated is None else None
    if kind is None:
        return t
    return replace(t, x=replace(t.x, subcolumns=[[dates.stored_cell(kind, c) for c in col] for col in t.x.subcolumns]))


def settle_dates(t: DataTable) -> None:
    """A table of another origin whose X are dates or times, about to be written: its cells and how they become
    numbers in the form a .prism file has them, so the numbers stay the same."""
    clock = t.x_clock()
    if clock is not None:
        t.x.subcolumns = _with_stored_dates(t).x.subcolumns
        t.x.format = "timeSpan" if not clock.dates else "date" if len(t.x.subcolumns) < 2 else "date_se"
        t.x.clock = clock.settings(t.x.subcolumns[0])


def _rows(t: DataTable):
    columns = _columns(t)
    emitted = 0
    for row in islice(zip_longest(*columns, fillvalue=""), t.n_rows):
        emitted += 1
        yield list(row)
    for _ in range(emitted, t.n_rows):
        yield [""] * len(columns)


def table_grid(t: DataTable) -> list[list[str]]:
    return list(_rows(t))


def write_csv(grid) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    for row in grid:
        if row == [""]:  # a one-column table's empty cell is an empty line in Prism's CSV (the csv module writes "")
            buf.write("\n")
        else:
            w.writerow(row)
    return buf.getvalue().encode("utf-8")


def _span(subs: list[list[str]]) -> tuple[int, int]:
    rows = [r for s in subs for r, v in enumerate(s) if v.strip()]
    return (min(rows), max(rows)) if rows else (-1, -1)


def _set_span(rep: dict, first: int, last: int) -> None:
    """Prism 11 writes lastRow always and firstRow only when it is not 0
    (E2 and P1 re-saves); key order is kept for keys already present."""
    rep["lastRow"] = last
    if first == 0:
        rep.pop("firstRow", None)
    else:
        rep["firstRow"] = first


def _want(ds: DataSet, sub: int, rep: dict) -> dict[str, dict[int, object]]:
    """The model's cell metadata of one subcolumn, as cellmeta fields; each
    row's attributes keep their stored order, new names after it."""
    have = cellmeta.decode(rep)["cellAttributes"]
    order = [a for v in have.values() for a in v]
    attrs = {}
    for (s, r), names in ds.cell_attributes.items():
        if s != sub or not names:
            continue
        stored = have.get(r, [])
        if set(stored) == names:
            attrs[r] = stored
        else:
            attrs[r] = [a for a in dict.fromkeys(order) if a in names] + sorted(names - set(order))
    return {"cellAttributes": attrs,
            "cellAlignments": {r: v for (s, r), v in ds.cell_alignments.items() if s == sub},
            "cellTextFormats": {r: v for (s, r), v in ds.cell_text_formats.items() if s == sub}}


def _update_set_json(j: dict, subs: list[list[str]], ds: DataSet | None = None) -> None:
    if "replicate ranges" in j:
        if ds is not None:  # a range whose subcolumns now differ is split into one range each
            split = []
            for rr in j["replicate ranges"]:
                idx = list(cellmeta.rows_of(rr["range"]))
                wants = [_want(ds, i, rr["replicate"]) for i in idx]
                if len(idx) > 1 and any(w != wants[0] for w in wants):
                    split += [{**rr, "range": str(i), "replicate": copy.deepcopy(rr["replicate"])} for i in idx]
                else:
                    split.append(rr)
            j["replicate ranges"] = split
        for rr in j["replicate ranges"]:
            idx = list(cellmeta.rows_of(rr["range"]))
            first, last = _span([subs[i] for i in idx if i < len(subs)])
            _set_span(rr["replicate"], first, last)
            if ds is not None:
                cellmeta.encode(rr["replicate"], _want(ds, idx[0], rr["replicate"]))
    else:
        first, last = _span(subs)
        for k, rep in enumerate(j.get("replicates", [])):
            if rep.get("@class") == "SeriesReplicate":
                continue
            _set_span(rep, first, last)
            if ds is not None:
                cellmeta.encode(rep, _want(ds, k, rep))


def _meta(t: DataTable) -> list:
    sets = [*t.datasets, *([t.row_titles] if t.row_titles else []), *([t.x] if t.x and t.x.generated is None else [])]
    return [(d.uid, d.cell_attributes, d.cell_alignments, d.cell_text_formats) for d in sets]


def _shape(t: DataTable) -> tuple:
    """What a structural edit changes: the table title, the data sets and their titles."""
    return t.title, [d.uid for d in t.datasets], [d.title or "" for d in t.datasets]


def table_changed(arc: ZipArchive, t: DataTable) -> bool:
    current, t = read_table(arc, t.sheet_uid, []), _with_stored_dates(t)
    if current.n_rows != t.n_rows or _meta(current) != _meta(t) or _shape(current) != _shape(t):
        return True
    if _columns(current) == _columns(t):
        return False
    return any(a != b for a, b in zip(_rows(current), _rows(t), strict=True))


def _refit_formatting(rich: dict, old_len: int, new_len: int) -> None:
    """Formatting runs of a rich text ("range": "first~last" characters) after
    its string changed length: a run that reached the end reaches the new end,
    a run beyond it is dropped (runs never point outside the string)."""
    runs = []
    for f in rich["formatting"]:
        try:
            first, _, last = str(f["range"]).partition("~")
            a, b = int(first), int(last or first)
        except (KeyError, TypeError, ValueError):
            return  # a form not seen before: left as stored
        b = new_len - 1 if b >= old_len - 1 else min(b, new_len - 1)
        if a <= b:
            runs.append({**f, "range": f"{a}~{b}" if "~" in str(f["range"]) or a != b else str(a)})
    if runs:
        rich["formatting"] = runs
    else:
        del rich["formatting"]


def _set_title(j: dict, title: str | None) -> None:
    """Keep the stored form of the title (plain or {"string", "version"})."""
    if (_title(j) or "") == (title or ""):
        return
    if isinstance(j.get("title"), dict):
        old = j["title"].get("string") or ""
        j["title"]["string"] = title or ""
        if isinstance(j["title"].get("formatting"), list):
            _refit_formatting(j["title"], len(old), len(title or ""))
    elif title:
        j["title"] = title
    else:
        j.pop("title", None)


def _structure(arc: ZipArchive, t: DataTable) -> list[str]:
    """Data sets added (new data/sets entries), removed (entries deleted) or
    reordered, and a renamed table: sheet.json and document.json follow."""
    touched = []
    name = f"data/sheets/{t.sheet_uid}/sheet.json"
    sheet = B.get_json(arc, name)
    tab = sheet["table"]
    old = list(tab.get("dataSets", []))
    fen = BB.next_set_fen(arc)
    k = t.subcolumns_per_dataset
    for d in t.datasets:
        if d.uid is None or not arc.has(f"data/sets/{d.uid}.json"):  # new (or redone after a save removed it)
            d.uid = d.uid or BB.new_uid()
            cells = [[_cell(c) for c in (sc + [""] * t.n_rows)[: t.n_rows]] for sc in d.subcolumns]
            if d.raw and d.raw.get("uid") == d.uid and d.fen is not None and d.fen not in BB.set_fens(arc):
                j = d.raw  # removed by a save and brought back: the one it was (graphs name it by its fen id)
                fen = max(fen, d.fen + 1)
            else:
                j = BB.dataset_json(t.kind, t.data_format, k, BB.DataSet(d.title or "", cells), t.n_rows, d.uid, fen)
                d.fen, d.raw = fen, j
                fen += 1
            BB._put(arc, f"data/sets/{d.uid}.json", BB.prismjson.dumps(j))
            touched.append(f"data/sets/{d.uid}.json")
    new = [d.uid for d in t.datasets]
    for u in old:
        if u not in new and arc.has(f"data/sets/{u}.json"):
            arc.remove(f"data/sets/{u}.json")
            touched.append(f"data/sets/{u}.json")
    if new != old or sheet.get("title") != t.title:
        tab["dataSets"] = new
        sheet["title"] = t.title
        B.put_json(arc, name, sheet)
        touched.append(name)
        doc = B.get_json(arc, "document.json")
        if doc.get("sheetAttributesMap", {}).get(t.sheet_uid, {}).get("title") != t.title:
            B.edit_json(arc, "document.json", lambda d: d["sheetAttributesMap"].setdefault(t.sheet_uid, {})
                        .__setitem__("title", t.title))
            touched.append("document.json")
    return touched


def _default_subcolumn_titles(arc: ZipArchive, t: DataTable) -> list[str]:
    """A nested table's subcolumn titles that are default names ("<data set title> <n>", from the titles
    the bundle still holds) follow a renamed data set; titles of their own stay."""
    u = B.get_json(arc, f"data/sheets/{t.sheet_uid}/sheet.json")["table"].get("subcolumnTitlesDataSet")
    name = f"data/sets/{u}.json"
    if not u or not arc.has(name):
        return []
    j = B.get_json(arc, name)
    changed = False
    for e in j.get("titles") or []:
        c = e.get("column") if isinstance(e, dict) else None
        if not isinstance(c, int) or not 0 <= c < len(t.datasets):
            continue
        old = _title(B.get_json(arc, f"data/sets/{t.datasets[c].uid}.json")) or ""
        new = t.datasets[c].title or ""
        for r in e.get("replicates") or []:
            k = r.get("replicate") if isinstance(r, dict) else None
            if old != new and isinstance(k, int) and _plain(r.get("name")) == f"{old} {k + 1}":
                r["name"] = {**r["name"], "string": f"{new} {k + 1}"} if isinstance(r["name"], dict) else f"{new} {k + 1}"
                changed = True
    if changed:
        B.put_json(arc, name, j)
    return [name] if changed else []


def write_table(arc: ZipArchive, t: DataTable) -> list[str]:
    """Write one table into the archive. Returns the entries touched."""
    if t.table_uid is None or t.sheet_uid is None:
        raise ValueError("table has no bundle identity; new tables go through BundleBuilder")
    if t.x is not None and t.x.generated is None and t.raw_sheet:
        fmt = t.raw_sheet["table"].get("xDataSetFormat") or (t.x.raw or {}).get("format") or "y_single"
        if len(t.x.subcolumns) != subcolumns_for(fmt):
            raise ValueError(f"{t.title}: X column count does not match the saved table format")
    touched = _structure(arc, t) + _default_subcolumn_titles(arc, t)
    base = f"data/tables/{t.table_uid}"
    BB._put(arc, f"{base}/data.csv", write_csv(_rows(stored(t))))
    touched.append(f"{base}/data.csv")
    ncols = len(_columns(t)) if t.n_rows else t.column_count()
    if arc.has(f"{base}/content.json"):
        content = B.get_json(arc, f"{base}/content.json")
    else:  # an empty table Prism saved without its storage folder: made here, as for a new table
        content = {"$id": "sheets/data_sheet/data_table/data_table_storage.schema.json", "numberOfColumns": -1,
                   "numberOfRows": -1, "version": 1 if t.kind == "multivariable" else 6}
    if content.get("numberOfRows") != t.n_rows or content.get("numberOfColumns") != ncols:
        content["numberOfRows"], content["numberOfColumns"] = t.n_rows, ncols
        BB._put(arc, f"{base}/content.json", BB.prismjson.dumps_storage(content))
        touched.append(f"{base}/content.json")
    BB._put(arc, f"{base}/data.dt", new_token().encode())
    touched.append(f"{base}/data.dt")
    for d in [*t.datasets, *([t.row_titles] if t.row_titles else []), *([t.x] if t.x and t.x.generated is None else [])]:
        if d.uid is None:
            continue
        name = f"data/sets/{d.uid}.json"
        before = arc.read(name)
        j = json.loads(before)
        if d.role == "Y":
            _set_title(j, d.title)
        _update_set_json(j, d.subcolumns, d)
        B.put_json(arc, name, j)
        if arc.read(name) != before:
            touched.append(name)
    return touched


def save_project(src: str | bytes, project: Project, out_path: str | None = None) -> tuple[bytes, list[str]]:
    """Apply the project's table edits onto the source bundle. The stored
    results of the analyses of a changed table, and of those chained off
    theirs, are emptied (Prism recomputes them on open; nothing reads the old
    values as current), in the file and in `project`."""
    arc = ZipArchive.from_bytes(src) if isinstance(src, bytes) else ZipArchive.open(src)
    touched = update_project(arc, project)
    out = arc.to_bytes()
    if out_path:
        write_atomic(out_path, out)
    return out, touched


def update_project(arc: ZipArchive, project: Project, keep=()) -> list[str]:
    from . import analysis_writer as AW

    touched: list[str] = []
    changed: set[str] = set()
    for t in project.tables:
        if t.sheet_uid and not t.is_result and table_changed(arc, t):
            touched += write_table(arc, t)
            changed.add(t.sheet_uid)
    if changed:
        stale, more = AW.empty_stale(arc, AW.readers_of(arc, changed), keep)
        touched += more
        for a in project.analyses:
            if a.uid in stale and "content" in a.results:
                a.results = {}
    return touched


# ------------------------------------------------------------------ new tables
def _cell(text: str):
    if not text.strip():
        return None
    return BB.Num(text) if to_number(text) is not None else text


def spec_of(t: DataTable) -> BB.TableSpec:
    """A table made in Refract as a bundle_builder spec (cells as typed)."""
    n = t.n_rows

    def col(c: list[str]) -> list:
        return [_cell(c[r]) if r < len(c) else None for r in range(n)]

    sets = [BB.DataSet(d.title or "", [col(sc) for sc in d.subcolumns], d.decimals, d.variable) for d in t.datasets]
    rows = None
    if t.row_titles is not None:
        cells = t.row_titles.subcolumns[0] if t.row_titles.subcolumns else []
        rows = [(cells[r] if r < len(cells) and cells[r].strip() else None) for r in range(n)]
    x = col(t.x.subcolumns[0]) if t.x is not None and t.x.subcolumns else None
    spec = BB.TableSpec(t.title, t.kind, t.data_format, sets, rows, t.x.title if t.x is not None else None,
                        x, t.replicates, t.x.decimals if t.x is not None else None)
    clock = t.x_clock()
    if clock is not None:
        columns = [[c or None for c in (*x_col, *[""] * n)][:n] for x_col in _with_stored_dates(t).x.subcolumns]
        spec.x_values = columns[0]
        spec.x_format = "timeSpan" if not clock.dates else "date" if len(columns) < 2 else "date_se"
        spec.x_ends = columns[1] if spec.x_format == "date_se" else None
        spec.x_clock = clock.settings(t.x.subcolumns[0])
    return spec


def adopt(t: DataTable, arc: ZipArchive, sheet_uid: str) -> None:
    """Give a model table the bundle identity of the entries just written for
    it, so later edits go through write_table."""
    fresh = read_table(arc, sheet_uid, [])
    t.sheet_uid, t.table_uid, t.raw_sheet = fresh.sheet_uid, fresh.table_uid, fresh.raw_sheet
    pairs = [(t.row_titles, fresh.row_titles), (t.x, fresh.x), (t.subcolumn_titles, fresh.subcolumn_titles),
             *zip(t.datasets, fresh.datasets, strict=True)]
    for mine, theirs in pairs:
        if mine is not None and theirs is not None:
            mine.uid, mine.fen, mine.raw = theirs.uid, theirs.fen, theirs.raw


def forget(t: DataTable) -> None:
    """Drop the bundle identity (the table was removed from the bundle)."""
    t.sheet_uid = t.table_uid = t.raw_sheet = None
    for d in [t.row_titles, t.x, t.subcolumn_titles, *t.datasets]:
        if d is not None:
            d.uid = d.fen = d.raw = None


def x_error_dropped(t: DataTable) -> bool:
    """True for a table whose X holds error values next to the X values (a
    .pzfx XFormat="error" table): a bundle written here holds X values only."""
    return t.x is not None and t.x.generated is None and len(t.x.subcolumns) > 1 and t.x_clock() is None


def insert_new_table(arc: ZipArchive, t: DataTable, notes: list[str] | None = None) -> str:
    """Insert a table made in Refract (or converted from a .pzfx): its cells
    as typed, then what spec_of cannot carry (excluded values) as an edit.
    X error values are not written (the new bundle's X is one column): they
    leave the model too, so the cells written match the table's column
    layout, and `notes` is told."""
    if x_error_dropped(t):
        t.x.subcolumns = t.x.subcolumns[:1]
        for meta in (t.x.cell_attributes, t.x.cell_alignments, t.x.cell_text_formats):
            for key in [k for k in meta if k[0] != 0]:
                del meta[key]
        if notes is not None:
            notes.append(f"{t.title}: X error values are not written to .prism (X values only)")
    uid = BB.insert_table(arc, spec_of(t))
    adopt(t, arc, uid)
    if table_changed(arc, t):
        write_table(arc, t)
    return uid
