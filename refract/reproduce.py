"""Helpers for the scripts Refract exports with a data table (refract.export_scripts):
the scripts recreate the table from its CSV, compute its analyses and draw its
graphs with this package, the same code the app runs, so the results and the
images are the app's. They also compare what they made with the files the app
wrote at export (expected/).

  load_table(spec, csv_path)          the DataTable, cell for cell
  compute(table, analyses)            each analysis' results (inputs.run, as the app)
  report_text(table, analysis, res)   the results as the app's results sheet shows them
  draw(table, analyses, results, graph)   a graph as the app draws it
  canonical(obj)                      results as canonical JSON (for exact comparison)
"""

from __future__ import annotations

import csv
import json
import math
import os
from typing import Any

from .model.document import (
    Analysis,
    DataSet,
    DataTable,
    NativeGraph,
    Project,
    to_number,
)

ENCODING = "utf-8-sig"  # a BOM, so spreadsheet apps read non-ASCII titles right


# ---- the data table ----

def _attributes(items: list) -> dict[tuple[int, int], set[str]]:
    return {(int(s), int(r)): set(names) for s, r, names in items}


def _dataset(d: dict, subcolumns: list[list[str]], moved: dict[int, int] | None = None) -> DataSet:
    attrs = _attributes(d.get("attributes", []))
    if moved:
        attrs = {(s, moved.get(r, r)): v for (s, r), v in attrs.items()}
    return DataSet(d["title"], subcolumns, role=d.get("role", "Y"), format=d.get("format"), uid=d.get("uid"),
                   cell_attributes=attrs, generated=d.get("generated"),
                   formula=d.get("formula"), decimals=d.get("decimals"), variable=d.get("variable"),
                   clock=d.get("clock"))


def _same_cell(a: str, b: str) -> bool:
    """The same cell, also where a spreadsheet rewrote a number ("1.50" for "1.5")."""
    x, y = to_number(a), to_number(b)
    return x == y if x is not None and y is not None else a.strip() == b.strip()


def _anchored_rows(spec: dict, rows: list[list[str]]) -> dict[int, int]:
    """Where each row holding excluded values (spec["row_anchors"]: the row as
    exported, with how many exported rows had the same cells and which of
    them it was) is in the edited CSV: the same one of the rows that hold
    those cells, found again where rows were deleted, inserted or moved
    above it. Raises ValueError when no row holds them, or not as many rows
    as at export (the row repeated, or a twin of it gone or edited): the
    exclusions cannot be placed with certainty. An anchor of an older export
    (row and cells only): in place when the row still holds the same cells,
    else the one row that does."""
    width = len(spec["columns"])

    def same(r: int, cells: list[str]) -> bool:
        row = rows[r] if r < len(rows) else []
        return all(_same_cell(row[j] if j < len(row) else "", cells[j] if j < len(cells) else "")
                   for j in range(width))

    moved: dict[int, int] = {}
    for anchor in spec.get("row_anchors", []):
        r, cells = anchor[0], anchor[1]
        copies = anchor[2] if len(anchor) > 2 else None
        if copies is None and same(r, cells):
            continue
        found = [k for k in range(len(rows)) if same(k, cells)]
        if (len(found) != 1) if copies is None else (len(found) != copies):
            shown = ", ".join(c for c in cells if c.strip()) or "blank"
            raise ValueError(
                f"row {r + 1} of the exported table holds excluded values ({shown}) and the CSV "
                + ("no longer has that row" if not found else f"has it {len(found)} times")
                + (f" (exported: {copies})" if copies is not None and copies > 1 else "")
                + ": rows were deleted, inserted, repeated or edited, so the exclusions cannot be placed. "
                "Restore that row, or remove its entries from \"attributes\" in table.py (exclude again in the "
                "app and export anew)")
        k = found[anchor[3] if copies is not None and len(anchor) > 3 and 0 <= anchor[3] < len(found) else 0]
        if k != r:
            moved[r] = k
    placed = [moved.get(a[0], a[0]) for a in spec.get("row_anchors", [])]
    if len(set(placed)) != len(placed):  # two exported rows found in one: one of them is gone
        raise ValueError("rows holding excluded values were deleted or repeated in the CSV, so the exclusions "
                         "cannot be placed: restore them, or remove their entries from \"attributes\" in table.py")
    return moved


def _edited_series(cells: list[str], series: dict) -> bool:
    """Whether an X column written from a series (a start and a step) no longer holds it: X values were
    typed, or rows deleted, inserted or moved (an X left blank in an added row goes on with the series)."""
    for r, c in enumerate(cells):
        want = series["start"] + r * series["interval"]
        v = to_number(c)
        if c.strip() and (v is None or not math.isclose(v, want, rel_tol=1e-12, abs_tol=abs(series["interval"]) * 1e-9)):
            return True
    return False


def load_table(spec: dict, csv_path: str) -> DataTable:
    """The data table of `spec` (written by refract.export_scripts.table_spec)
    with the cells of its CSV: each CSV column is one subcolumn, in the order
    spec["columns"] gives ([part, data set, subcolumn, length]); cells are kept
    as the text the table stores, so nothing is rounded. The CSV may have been
    edited: values typed below a column's exported length and rows appended
    or deleted are taken as they are (a column keeps its exported length
    unless it has values further down; the table's row count follows the
    CSV's). Excluded values follow their rows: a row holding one is found
    again by its cells where rows above it were deleted, inserted or moved,
    and loading stops with a ValueError when that row is gone, edited or
    repeated (_anchored_rows). X values made from a series stay one unless
    they were edited (_edited_series)."""
    with open(csv_path, newline="", encoding=ENCODING) as f:
        rows = list(csv.reader(f))[1:]  # the first row: column titles
    cols: dict[tuple, list[str]] = {}
    exported = max([c[3] for c in spec["columns"]] + [0])  # the CSV's rows as written
    for j, (part, ds, sub, length) in enumerate(spec["columns"]):
        cells = [(row[j] if j < len(row) else "") for row in rows]
        filled = max((r + 1 for r, c in enumerate(cells) if c.strip()), default=0)
        cols[(part, ds, sub)] = cells[:max(length, filled)]
    n_rows = max([spec["n_rows"] + len(rows) - exported] + [len(c) for c in cols.values()] + [0])
    moved = _anchored_rows(spec, rows)

    def subcolumns(part: str, ds: int, n: int) -> list[list[str]]:
        return [cols.get((part, ds, s), []) for s in range(n)]

    def part(name: str):
        d = spec.get(name)
        if d is None:
            return None
        if name == "subcolumn_titles":
            return _dataset(d, d["cells"])
        return _dataset(d, subcolumns(name, 0, d["subcolumns"]), moved)

    x = part("x")
    if x is not None and x.generated is not None and _edited_series(cols.get(("x_series", 0, 0), []), x.generated):
        x.subcolumns, x.generated, x.format = [cols[("x_series", 0, 0)]], None, "y_single"
    sets = [_dataset(d, subcolumns("set", i, d["subcolumns"]), moved) for i, d in enumerate(spec["datasets"])]
    return DataTable(spec["title"], spec["kind"], spec["data_format"], sets, n_rows,
                     replicates=spec["replicates"], row_titles=part("row_titles"), x=x,
                     subcolumn_titles=part("subcolumn_titles"), sheet_uid=spec.get("sheet_uid"),
                     table_uid=spec.get("table_uid"))


# ---- analyses ----

def compute(table: DataTable, analyses: list[dict]) -> list[dict]:
    """Each analysis' results, as the app computes them (Document.results)."""
    from .stats import inputs
    from .stats.errors import message

    out = []
    for a in analyses:
        try:
            r = inputs.run(a["class"], a["content"], table, a["sets"])
        except Exception as e:  # noqa: BLE001 - written as the app shows it
            r = {"error": message(e)}
        out.append(r)
    return out


def report_text(table: DataTable, a: dict, results: dict) -> str:
    """The results as the app's results sheet shows them (tab-separated)."""
    from .stats import catalog, report

    if "error" in results:
        return f"{a['title']}\n{results['error']}\n"
    sets = a["sets"] if a["sets"] is not None else range(len(table.datasets))
    meta = [("Analysis", catalog.describe(a["class"], a["content"])), ("Table analyzed", table.title),
            ("Data sets analyzed", ", ".join(table.datasets[i].title or "" for i in sets))]
    text = report.text(report.build(results, params=a["content"], meta=meta))
    for name, tab in (results.get("_tables") or {}).items():  # result tables (transforms...)
        text += f"\n{name}\n" + "\t".join(str(c) for c in tab["columns"]) + "\n"
        for k, row in enumerate(tab["rows"]):
            head = [tab["row_titles"][k]] if tab.get("row_titles") else []
            text += "\t".join("" if c is None else str(c) for c in head + list(row)) + "\n"
    return text


def _plain(o: Any) -> Any:
    if isinstance(o, dict):
        return {k if isinstance(k, str) else repr(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if hasattr(o, "tolist"):  # NumPy arrays and scalars
        return _plain(o.tolist())
    if isinstance(o, bool) or o is None or isinstance(o, (int, str)):
        return o
    if isinstance(o, float):
        return o if math.isfinite(o) else repr(o)  # nan, inf as text: compared exactly
    return repr(o)


def compare_results(made: str, expected: str, digits: int = 12) -> tuple[str, str]:
    """Compare two canonical results (JSON text): "identical" (the same text,
    every value to the last bit), "equal" (the same but for numbers that agree
    to `digits` significant digits) or "different"; with where they differ."""
    if made == expected:
        return "identical", ""
    a, b = json.loads(made), json.loads(expected)
    worst: list = [0.0, "", None, None]
    tol = 10.0 ** -digits

    def walk(x, y, path: str) -> str | None:
        if isinstance(x, dict) and isinstance(y, dict):
            if x.keys() != y.keys():
                return f"{path or 'results'}: keys {sorted(set(x) ^ set(y))[:5]} in only one"
            for k in x:
                r = walk(x[k], y[k], f"{path}[{k!r}]")
                if r:
                    return r
            return None
        if isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                return f"{path}: {len(x)} values made, {len(y)} expected"
            for i, (u, v) in enumerate(zip(x, y, strict=True)):
                r = walk(u, v, f"{path}[{i}]")
                if r:
                    return r
            return None
        if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool) \
                and not isinstance(y, bool):
            if x == y:
                return None
            rel = abs(x - y) / max(abs(x), abs(y))
            if rel > tol:
                return f"{path}: {x!r} made, {y!r} expected"
            if rel > worst[0]:
                worst[:] = [rel, path, x, y]
            return None
        return None if x == y else f"{path}: {x!r} made, {y!r} expected"

    where = walk(a, b, "")
    if where:
        return "different", where
    return "equal", (f"equal to {digits} significant digits; the last digits differ, most at {worst[1]}: "
                     f"{worst[2]!r} made, {worst[3]!r} expected")


def canonical(results: Any) -> str:
    """Results as canonical JSON: floats written exactly (shortest repr), keys
    sorted; two results are identical when these strings are equal."""
    return json.dumps(_plain(results), sort_keys=True, indent=1, ensure_ascii=False)


# ---- graphs ----

def project_of(table: DataTable, analyses: list[dict], results: list[dict]):
    """A project of the table and its analyses (in the app's order: a graph's
    significance stars come from the first one with pairwise comparisons),
    with the results and source callbacks native.graph takes."""
    objs = [Analysis(a["title"], a["class"], {"content": a["content"]}, {}, [], []) for a in analyses]
    by_id = {id(o): (o, a, r) for o, a, r in zip(objs, analyses, results, strict=True)}
    project = Project("prism", tables=[table], analyses=objs)

    def results_of(o):
        return by_id[id(o)][2]

    def source_of(o):
        return (table, by_id[id(o)][1]["sets"]) if id(o) in by_id else None
    return project, results_of, source_of


def draw(table: DataTable, analyses: list[dict], results: list[dict], graph: dict):
    """The graph (a refract.render.model.Graph) as the app draws it."""
    from .render import native

    project, results_of, source_of = project_of(table, analyses, results)
    ng = NativeGraph(graph["title"], table, style=graph["style"], error=graph["error"], stars=graph["stars"],
                     show_ns=graph["show_ns"], format=graph["format"], options=graph["options"])
    return native.graph(project, ng, results_of, source_of)


def save(g, base: str) -> list[str]:
    """The graph as PDF, SVG and PNG (300 dpi), as File > Export Graph writes them."""
    from .render import qt

    qt.ensure_app()
    paths = [base + ext for ext in (".pdf", ".svg", ".png")]
    qt.to_pdf(g, paths[0])
    qt.to_svg(g, paths[1])
    qt.to_png(g, paths[2], dpi=300)
    return paths


def same_image(a: str, b: str) -> tuple[bool, int]:
    """Whether two PNG files have the same pixels, and how many differ."""
    ok, n, _ = compare_images(a, b)
    return ok, n


def compare_images(a: str, b: str) -> tuple[bool, int, str]:
    """Whether two PNG files have the same pixels, how many differ, and where
    (the box around them and the largest difference of a colour channel)."""
    from PySide6.QtGui import QImage

    from .render import qt

    qt.ensure_app()
    ia, ib = QImage(a), QImage(b)
    if ia.isNull() or ib.isNull() or ia.size() != ib.size():
        return False, -1, "the images differ in size"
    ia = ia.convertToFormat(QImage.Format_ARGB32)
    ib = ib.convertToFormat(QImage.Format_ARGB32)
    if ia == ib:
        return True, 0, ""
    w, h = ia.width(), ia.height()
    ba, bb = bytes(ia.constBits()), bytes(ib.constBits())
    stride = ia.bytesPerLine()
    n, box, most = 0, [w, h, -1, -1], 0
    for y in range(h):
        ra, rb = ba[y * stride:y * stride + 4 * w], bb[y * stride:y * stride + 4 * w]
        if ra == rb:
            continue
        for x in range(w):
            pa, pb = ra[4 * x:4 * x + 4], rb[4 * x:4 * x + 4]
            if pa != pb:
                n += 1
                box = [min(box[0], x), min(box[1], y), max(box[2], x), max(box[3], y)]
                most = max(most, *(abs(i - j) for i, j in zip(pa, pb, strict=True)))
    return False, n, f"pixels {box[0]}-{box[2]} x {box[1]}-{box[3]} of {w} x {h}, up to {most}/255 apart"


def first_difference(a: str, b: str) -> str:
    """Where two text files first differ (this script's line, then expected/'s)."""
    with open(a, encoding="utf-8") as fa, open(b, encoding="utf-8") as fb:
        la, lb = fa.read().splitlines(), fb.read().splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y:
            return f"  first difference, line {i + 1}:\n    made:     {x.strip()}\n    expected: {y.strip()}"
    return f"  {len(la)} lines made, {len(lb)} expected"


def same_text(a: str, b: str) -> bool:
    """Whether two text files (SVG drawings) are the same."""
    with open(a, encoding="utf-8") as fa, open(b, encoding="utf-8") as fb:
        return fa.read() == fb.read()


def check_versions(versions: dict, images: bool) -> None:
    """Warn where this refract (or Qt, for images) is not the exporting app's."""
    from . import __version__

    if versions.get("refract") and versions["refract"] != __version__:
        print(f"note: exported by refract {versions['refract']}, running {__version__}: results may differ")
    for name in ("numpy", "scipy"):
        if versions.get(name):
            mod = __import__(name)
            if mod.__version__ != versions[name]:
                print(f"note: exported with {name} {versions[name]}, running {mod.__version__}: "
                      "results may differ in the last digits")
    if images and versions.get("qt"):
        try:
            import PySide6

            if PySide6.__version__ != versions["qt"]:
                print(f"note: exported with Qt {versions['qt']}, drawing with {PySide6.__version__}: "
                      "text may be drawn slightly differently")
        except ImportError:
            print("note: drawing graphs needs PySide6 (pip install PySide6-Essentials)")


def slug(text: str, fallback: str = "item") -> str:
    """A file-name-safe version of a title."""
    s = "".join(c if c.isalnum() or c in "-_." else "_" for c in (text or "").strip())
    s = "_".join(p for p in s.split("_") if p)
    return s[:60] or fallback


def here(file: str) -> str:
    return os.path.dirname(os.path.abspath(file))
