"""Command line: python -m refract <command> ...

  inspect   FILE              summary of tables, analyses, graphs, warnings
  verify    FILE              lossless checks (ZIP, graph blobs, CSV rebuild, no-op save)
  export    FILE OUTDIR       every data table as CSV (+ info sheets as JSON)
  diff      A B               what differs between two documents (entries, cells)
  anonymize FILE OUT          clear account names, info-sheet personal fields (also where a
                              graph or a sheet's title shows them) and the text of notes;
                              cells and data set titles stay
  gui [FILE]                  open the desktop app
  selftest [--keep DIR]       check this installation (statistics, drawing, saving)
  export-scripts FILE OUTDIR [--table TITLE]
                              each data table as CSV with scripts that reproduce its
                              analyses and graphs (refract.export_scripts)
  run SCRIPT [ARGS]           run a Python script (an exported one) with this Refract
  install-desktop             Linux: add Refract to the application menu and Open With
  uninstall-desktop           Linux: remove that again

Values are printed by `diff` and `export`: do not paste their output anywhere
public when the file holds unpublished data.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

from .formats import open_document, sniff
from .model.document import DataTable


def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def cmd_inspect(a) -> int:
    data = _read(a.file)
    p = open_document(data)
    print(f"{os.path.basename(a.file)}: {p.source_format}, created by {p.created_by.get('name')} {p.created_by.get('version')}")
    for t in p.tables:
        extra = []
        if t.row_titles is not None:
            extra.append("row titles")
        if t.x is not None:
            extra.append("X series" if t.x.generated else "X")
        if any(d.formula for d in t.datasets):
            extra.append("formula columns")
        print(f"  table  {t.title!r}: {t.kind}/{t.data_format}, {len(t.datasets)} data sets x {t.subcolumns_per_dataset}, "
              f"{t.n_rows} rows{' (' + ', '.join(extra) + ')' if extra else ''}")
    for an in p.analyses:
        print(f"  analysis {an.title!r}: {an.analysis_class}")
    for g in p.graphs:
        print(f"  graph  {g.title!r}: {len(g.blob or b'')} bytes")
    for w in p.warnings:
        print(f"  warning: {w}")
    return 0


def cmd_verify(a) -> int:
    from .formats.pcff.walker import parse, serialize
    data = _read(a.file)
    kind = sniff(data)
    failures = []
    if kind == "prism":
        from .formats.prism_reader import read_csv, read_prism
        from .formats.prism_writer import save_project, table_grid, write_csv
        from .formats.prism_writer import stored as stored_form
        from .formats.zipio import ZipArchive
        arc = ZipArchive.from_bytes(data)
        if arc.to_bytes() != data:
            failures.append("ZIP container does not round-trip")
        for e in arc.entries:
            if e.name.endswith("data.bin"):
                b = e.read()
                if b[:8] == b"PCFFGRA4" and serialize(parse(b)) != b:
                    failures.append(f"graph blob {e.name} does not round-trip")
        p = read_prism(data, include_results=True)
        for t in p.tables:
            name = f"data/tables/{t.table_uid}/data.csv"
            stored = arc.read(name) if arc.has(name) else b""  # an empty table has no storage folder
            grid, width = table_grid(stored_form(t)), max((len(r) for r in read_csv(stored)), default=0)
            if not any(v for r in grid for v in r[width:]):  # Prism leaves out the last data set's empty subcolumns
                grid = [r[:width] for r in grid]
            if write_csv(grid) != stored:
                failures.append(f"table {t.title!r}: CSV does not rebuild identically")
        if save_project(data, read_prism(data))[0] != data:
            failures.append("saving without edits changes the file")
        failures += [f"reader: {w}" for w in p.warnings if not w.endswith("(empty table)")]
    elif kind == "pzfx":
        p = open_document(data)
        for g in p.graphs:
            if g.blob and g.blob[:8] == b"PCFFGRA4" and serialize(parse(g.blob)) != g.blob:
                failures.append("Template blob does not round-trip")
        failures += [f"reader: {w}" for w in p.warnings]
    else:
        failures.append(f"unsupported format: {kind}")
    print("OK" if not failures else "\n".join(f"FAIL {f}" for f in failures))
    return 1 if failures else 0


def _table_rows(t: DataTable) -> list[list[str]]:
    header, cols = [], []
    if t.row_titles is not None:
        header.append("")
        cols.append(t.row_titles.subcolumns[0])
    if t.x is not None:
        if t.x.generated is not None:
            header.append(t.x.title or "X")
            cols.append([repr(v) for v in t.x_values()])
        else:
            for s in t.x.subcolumns:
                header.append(t.x.title or "X")
                cols.append(s)
    for d in t.datasets:
        for s in d.subcolumns:
            header.append(d.title or "")
            cols.append(s)
    return [header] + [[c[r] if r < len(c) else "" for c in cols] for r in range(t.n_rows)]


def cmd_export(a) -> int:
    p = open_document(_read(a.file))
    os.makedirs(a.outdir, exist_ok=True)
    for k, t in enumerate(p.tables, 1):
        safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in t.title)[:60] or f"table{k}"
        path = os.path.join(a.outdir, f"{k:02d}_{safe}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(_table_rows(t))
        print(path)
    if p.infos:
        path = os.path.join(a.outdir, "info.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump([{"title": i.title, "constants": i.constants, "notes": i.notes} for i in p.infos], f, indent=1, ensure_ascii=False)
        print(path)
    return 0


def _excluded_cells(t: DataTable) -> set[tuple[int, int]]:
    """Cell positions in _table_rows, including its header and any row titles."""
    cells = set()
    column = 0
    for ds in (t.row_titles, t.x, *t.datasets):
        if ds is None:
            continue
        width = 1 if ds.generated is not None or ds is t.row_titles else len(ds.subcolumns)
        for (sub, row), attributes in ds.cell_attributes.items():
            if "EXCLUDED" in attributes and sub < width and row < t.n_rows:
                cells.add((row + 1, column + sub))
        column += width
    return cells


def _opened(path: str, data: bytes):
    try:
        return open_document(data)
    except Exception as e:
        e.document = path  # which of the two (main)
        raise


def cmd_diff(a) -> int:
    da, db = _read(a.a), _read(a.b)
    pa, pb = _opened(a.a, da), _opened(a.b, db)
    changed = False
    if sniff(da) == sniff(db) == "prism":
        from .formats.zipio import ZipArchive
        ea = {e.name: e for e in ZipArchive.from_bytes(da).entries}
        eb = {e.name: e for e in ZipArchive.from_bytes(db).entries}
        for n in sorted(set(ea) | set(eb)):
            if n not in eb:
                print(f"- {n}")
            elif n not in ea:
                print(f"+ {n}")
            elif ea[n].read() != eb[n].read():
                print(f"~ {n}")
            else:
                continue
            changed = True
    ia = [(i.title, list(i.constants), i.notes) for i in pa.infos]
    ib = [(i.title, list(i.constants), i.notes) for i in pb.infos]
    for k in range(max(len(ia), len(ib))):
        x, y = (ia[k] if k < len(ia) else None), (ib[k] if k < len(ib) else None)
        if x is None or y is None:
            print(f"info sheet {'added' if x is None else 'removed'}: {(y or x)[0]!r}")
            changed = True
            continue
        if x[0] != y[0]:
            print(f"info sheet {k + 1} title: {x[0]!r} -> {y[0]!r}")
            changed = True
        ca, cb = dict(x[1]), dict(y[1])
        for name in dict.fromkeys([n for n, _ in x[1]] + [n for n, _ in y[1]]):
            if ca.get(name) != cb.get(name) and (name or ca.get(name) or cb.get(name)):
                print(f"info {y[0]!r} constant {name!r}: {ca.get(name)!r} -> {cb.get(name)!r}")
                changed = True
        if x[2] != y[2]:
            print(f"info {y[0]!r}: notes changed")
            changed = True
    # tables are matched by title; tables sharing a title, in their order
    ta: dict[str, list[DataTable]] = {}
    for t in pa.tables:
        ta.setdefault(t.title, []).append(t)
    for t in pb.tables:
        o = ta[t.title].pop(0) if ta.get(t.title) else None
        if o is None:
            print(f"table added: {t.title!r}")
            changed = True
            continue
        before, after = _excluded_cells(o), _excluded_cells(t)
        for r, c in sorted(before ^ after):
            change = "excluded -> included" if (r, c) in before else "included -> excluded"
            print(f"cell {t.title!r} r{r} c{c}: {change}")
            changed = True
        ra, rb = _table_rows(o), _table_rows(t)
        for r in range(max(len(ra), len(rb))):
            x = ra[r] if r < len(ra) else []
            y = rb[r] if r < len(rb) else []
            for c in range(max(len(x), len(y))):
                u = x[c] if c < len(x) else ""
                v = y[c] if c < len(y) else ""
                if u != v:
                    print(f"cell {t.title!r} r{r} c{c}: {u!r} -> {v!r}")
                    changed = True
    for left in ta.values():
        for t in left:
            print(f"table removed: {t.title!r}")
            changed = True
    return 1 if changed else 0


def cmd_anonymize(a) -> int:
    data = _read(a.file)
    if sniff(data) != "prism":
        print("anonymize supports .prism bundles", file=sys.stderr)
        return 2
    from .anonymize import anonymize
    from .formats.zipio import ZipArchive

    arc = ZipArchive.from_bytes(data)
    anonymize(arc)
    arc.save(a.out)
    print(a.out)
    return 0


def cmd_gui(a) -> int:
    from .ui.app import main as gui

    return gui([a.file] if a.file else [])


def cmd_selftest(a) -> int:
    from .selftest import run

    return run(a.keep)


def cmd_export_scripts(a) -> int:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from .export_scripts import export_document_table
    from .render import qt
    from .ui.document import Document

    qt.ensure_app()
    doc = Document.open(a.file)
    tables = [t for t in doc.project.tables if not t.is_result and (a.table is None or t.title == a.table)]
    if not tables:
        print(f"no data table {a.table!r} in {a.file}" if a.table else f"no data tables in {a.file}")
        return 1
    from .reproduce import slug

    used: set[str] = set()
    for t in tables:
        name, k = slug(t.title, "table"), 2
        while name.lower() in used:  # tables of the same title: one folder each
            name, k = f"{slug(t.title, 'table')}_{k}", k + 1
        used.add(name.lower())
        r = export_document_table(doc, t, a.outdir, name)
        print(f"{t.title}: {len(r.analyses)} analyses, {len(r.graphs)} graphs -> {r.folder}")
        for s in r.skipped:
            print(f"  not reproduced: {s}")
    return 0


def run_script(path: str, args=()) -> int:
    """Run a script as `python SCRIPT` would, in this process: its folder first
    on the import path; returns its exit status. The modules it imports from
    its folder (table, analyses) are forgotten afterwards."""
    import runpy

    path = os.path.abspath(path)
    folder = os.path.dirname(path)
    saved_argv, saved_path = sys.argv, list(sys.path)
    sys.path.insert(0, folder)
    sys.argv = [path, *args]
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    finally:
        sys.argv, sys.path[:] = saved_argv, saved_path
        for k, m in list(sys.modules.items()):
            f = getattr(m, "__file__", None)
            if f and os.path.dirname(os.path.abspath(f)) == folder:
                del sys.modules[k]
    return 0


def cmd_run(a) -> int:
    """`refract run SCRIPT`: run an exported script with this Refract (the
    packaged app's Python, Qt and fonts)."""
    if not os.path.isfile(a.script):
        print(f"refract run: {a.script}: no such file", file=sys.stderr)
        return 2
    log = None
    if sys.stdout is None:  # the windowed Windows app has no console: write run.log beside the script
        log = open(os.path.join(os.path.dirname(os.path.abspath(a.script)), "run.log"), "w",  # noqa: SIM115
                   encoding="utf-8")
        sys.stdout = sys.stderr = log
    try:
        try:
            with open(a.script, "rb") as f:
                compile(f.read(), a.script, "exec")
        except (SyntaxError, ValueError) as e:  # a document, a picture... or a script with a typing error
            at = f", line {e.lineno}" if isinstance(e, SyntaxError) and e.lineno else ""
            print(f"refract run: {a.script}: not a Python script that can be run ({getattr(e, 'msg', e)}{at})", file=sys.stderr)
            return 2
        return run_script(a.script, a.args)
    finally:
        if log is not None:
            log.close()


def cmd_desktop(a) -> int:
    from .linux_desktop import main as desktop

    return desktop(a.cmd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="refract", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from . import about

    ap.add_argument("--version", action="version", version=f"{about.APP_NAME} {about.VERSION}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect"); s.add_argument("file"); s.set_defaults(fn=cmd_inspect)
    s = sub.add_parser("verify"); s.add_argument("file"); s.set_defaults(fn=cmd_verify)
    s = sub.add_parser("export"); s.add_argument("file"); s.add_argument("outdir"); s.set_defaults(fn=cmd_export)
    s = sub.add_parser("diff"); s.add_argument("a"); s.add_argument("b"); s.set_defaults(fn=cmd_diff)
    s = sub.add_parser("anonymize"); s.add_argument("file"); s.add_argument("out"); s.set_defaults(fn=cmd_anonymize)
    s = sub.add_parser("gui"); s.add_argument("file", nargs="?"); s.set_defaults(fn=cmd_gui)
    s = sub.add_parser("selftest"); s.add_argument("--keep"); s.set_defaults(fn=cmd_selftest)
    s = sub.add_parser("export-scripts"); s.add_argument("file"); s.add_argument("outdir")
    s.add_argument("--table"); s.set_defaults(fn=cmd_export_scripts)
    s = sub.add_parser("run"); s.add_argument("script"); s.add_argument("args", nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_run)
    for name in ("install-desktop", "uninstall-desktop"):
        sub.add_parser(name).set_defaults(fn=cmd_desktop)
    a = ap.parse_args(argv)
    if a.cmd in ("gui", "run", "selftest"):  # what they run says its own errors
        return a.fn(a)
    try:
        return a.fn(a)
    except BrokenPipeError:
        raise
    except OSError as e:
        what = f"{e.filename}: {e.strerror}" if e.filename and e.strerror else str(e)
    except Exception as e:  # noqa: BLE001 - a damaged or foreign file: said in one line
        what = f"{getattr(e, 'document', None) or getattr(a, 'file', None) or getattr(a, 'a', '')}: " \
            f"cannot be read ({type(e).__name__}: {e})"
    print(f"refract {a.cmd}: {what}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
