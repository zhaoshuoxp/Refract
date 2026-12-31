"""Export a data table with scripts that reproduce its analyses and graphs
outside the app (Table > Export Table with Scripts..., `refract export-scripts`).

The folder written for a table:

  <table>.csv         the cells, as the table stores them (one column per subcolumn)
  table.py            the table's structure (kind, format, data sets, excluded
                      values...) and load(), which rebuilds it from the CSV
  analyses.py         every analysis of the table with all its settings; computes
                      them, writes results/ and compares them with expected/
  graphs.py           every Refract graph of the table with all its formatting;
                      draws them (PDF, SVG, PNG) into graphs/ and compares them
  expected/           the results and graph images as the app made them at export
  README.txt          how to run them

The scripts compute and draw with the refract package itself (refract.reproduce),
the code the app runs, so the same version gives the same results, value for
value, and the same images where the same Qt and fonts draw them (the packaged
app runs the scripts with its own: `Refract run analyses.py`).
"""

from __future__ import annotations

import datetime
import os
import pprint
from dataclasses import dataclass, field

from . import about
from .model import dates
from .model.document import REPLICATE_FORMATS, DataSet, DataTable
from .reproduce import ENCODING, canonical, compute, report_text, slug

# subcolumn labels of the entered-statistics formats (as the grid shows them)
SUB_LABELS = {
    "y_sd": ["Mean", "SD"], "y_se": ["Mean", "SEM"], "y_cv": ["Mean", "%CV"],
    "y_sd_n": ["Mean", "SD", "N"], "y_se_n": ["Mean", "SEM", "N"], "y_cv_n": ["Mean", "%CV", "N"],
    "y_plus_minus": ["Mean", "+Error", "-Error"], "y_high_low": ["Mean", "Upper", "Lower"],
}
REPO = "https://github.com/zhaoshuoxp/Refract"


@dataclass
class Exported:
    folder: str
    analyses: list[str] = field(default_factory=list)
    graphs: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # what the scripts do not reproduce, and why


# ---- the table ----

def _attrs(d: DataSet) -> list:
    return sorted([s, r, sorted(v)] for (s, r), v in d.cell_attributes.items() if v)


def _ds(d: DataSet, n: int) -> dict:
    out = {"title": d.title, "subcolumns": n}
    for k in ("role", "format", "uid", "generated", "formula", "decimals", "variable", "clock"):
        v = getattr(d, k)
        if v is not None and not (k == "role" and v == "Y"):
            out[k] = v
    if "clock" not in out and d.raw and dates.kind_of(d.format, d.raw):  # a Prism file's dates or elapsed times
        out["clock"] = {"units": "Milliseconds", "zeroDate": "1601-01-01 00:00:00",
                        **(d.raw.get("dateTimeConversion") or {})}
    if d.cell_attributes:
        out["attributes"] = _attrs(d)
    return out


def _label(t: DataTable, d: DataSet, s: int, n: int) -> str:
    title = d.title or ""
    if n <= 1:
        return title
    if t.data_format in SUB_LABELS:
        return f"{title} [{SUB_LABELS[t.data_format][s]}]"
    if t.data_format in REPLICATE_FORMATS:
        return f"{title} [Y{s + 1}]"
    sub = ""
    if t.subcolumn_titles is not None:  # nested: the subcolumn titles
        titles = t.subcolumn_titles.subcolumns  # [data set][subcolumn]
        c = next(i for i, x in enumerate(t.datasets) if x is d)
        sub = titles[c][s] if c < len(titles) and s < len(titles[c]) else ""
    return f"{title} [{sub or s + 1}]"


def table_spec(t: DataTable) -> tuple[dict, list[str], list[list[str]]]:
    """The table's structure (everything but the cells), the CSV's column
    titles, and its columns (one per subcolumn, as stored)."""
    spec: dict = {"title": t.title, "kind": t.kind, "data_format": t.data_format, "replicates": t.replicates,
                  "n_rows": t.n_rows}
    if t.sheet_uid:
        spec["sheet_uid"] = t.sheet_uid
    if t.table_uid:
        spec["table_uid"] = t.table_uid
    columns, titles, cells = [], [], []

    def add(part: str, ds: int, sub: int, col: list[str], title: str) -> None:
        columns.append([part, ds, sub, len(col)])
        titles.append(title)
        cells.append(col)

    if t.row_titles is not None:
        spec["row_titles"] = _ds(t.row_titles, len(t.row_titles.subcolumns))
        for s, col in enumerate(t.row_titles.subcolumns):
            add("row_titles", 0, s, col, "Row title")
    if t.x is not None:
        n = len(t.x.subcolumns) if t.x.generated is None else 0
        spec["x"] = _ds(t.x, n)
        if (series := t.series_text()) is not None:  # to read; load_table makes them anew unless they were edited
            add("x_series", 0, 0, series, t.x.title or "X")
        for s, col in enumerate(t.x.subcolumns if t.x.generated is None else []):
            add("x", 0, s, col, (t.x.title or "X") + (f" [{s + 1}]" if n > 1 else ""))
    if t.subcolumn_titles is not None:
        st = _ds(t.subcolumn_titles, len(t.subcolumn_titles.subcolumns))
        st["cells"] = [list(c) for c in t.subcolumn_titles.subcolumns]
        spec["subcolumn_titles"] = st
    spec["datasets"] = []
    for i, d in enumerate(t.datasets):
        spec["datasets"].append(_ds(d, len(d.subcolumns)))
        for s, col in enumerate(d.subcolumns):
            add("set", i, s, col, _label(t, d, s, len(d.subcolumns)))
    spec["columns"] = columns
    # excluded values (and other cell attributes) are bound to rows: each such row as the CSV holds it,
    # so loading an edited CSV finds the row again where rows were deleted, inserted or moved
    marked = sorted({r for d in (t.row_titles, t.x, *t.datasets) if d is not None
                     for (_s, r), v in d.cell_attributes.items() if v})
    if marked:
        from .reproduce import _same_cell

        def row(r: int) -> list[str]:
            return [c[r] if r < len(c) else "" for c in cells]

        def same(a: list[str], b: list[str]) -> bool:
            return all(_same_cell(x, y) for x, y in zip(a, b, strict=True))

        n = max([len(c) for c in cells] + [0])
        anchors = []
        for r in marked:
            twins = [k for k in range(n) if same(row(k), row(r))]  # rows with the same cells (r among them)
            # [row, its cells, how many rows had them at export, which of those it is]: an edited CSV with
            # that row repeated (or a twin gone) is told from an unchanged one with genuine duplicates
            anchors.append([r, row(r), len(twins), twins.index(r) if r in twins else 0])
        spec["row_anchors"] = anchors
    return spec, titles, cells


def write_csv(path: str, titles: list[str], cells: list[list[str]]) -> None:
    import csv

    n = max([len(c) for c in cells] + [0])
    with open(path, "w", newline="", encoding=ENCODING) as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(titles)
        for r in range(n):
            w.writerow([c[r] if r < len(c) else "" for c in cells])


# ---- the scripts ----

def _literal(obj) -> str:
    return pprint.pformat(obj, indent=1, width=100, sort_dicts=False)


HEADER = '''"""{doc}

Written by {app} {version} on {date} with data table "{title}".
Run it with Python and the refract package of the same version (README.txt),
or with the app itself:  Refract run {script}
"""
'''

TABLE_PY = HEADER + '''
import os

from refract.reproduce import here, load_table

CSV = {csv!r}

# the table's structure; the cells are in the CSV (columns: [part, data set, subcolumn, rows])
SPEC = {spec}


def load():
    """The data table, rebuilt from the CSV."""
    return load_table(SPEC, os.path.join(here(__file__), CSV))


if __name__ == "__main__":
    t = load()
    print(f"{{t.title}}: {{t.kind}} table, {{len(t.datasets)}} data sets, {{t.n_rows}} rows")
'''

ANALYSES_PY = HEADER + '''
import os
import sys

import table
from refract.reproduce import canonical, check_versions, compare_results, compute, here, report_text

VERSIONS = {versions!r}  # of the app that exported this

# each analysis: its title, Refract's analysis class, the data sets it analyses
# (indices into the table's data sets; None: all) and all its settings
ANALYSES = {analyses}


def run(t=None):
    """The table and each analysis' results."""
    t = t or table.load()
    return t, compute(t, ANALYSES)


def main() -> int:
    check_versions(VERSIONS, images=False)
    d = here(__file__)
    t, results = run()
    os.makedirs(os.path.join(d, "results"), exist_ok=True)
    same = True
    for a, r in zip(ANALYSES, results):
        base = os.path.join(d, "results", a["file"])
        with open(base + ".txt", "w", encoding="utf-8") as f:
            f.write(report_text(t, a, r))
        with open(base + ".json", "w", encoding="utf-8") as f:
            f.write(canonical(r))
        exp = os.path.join(d, "expected", "results", a["file"] + ".json")
        if os.path.exists(exp):
            with open(exp, encoding="utf-8") as f:
                status, where = compare_results(canonical(r), f.read())
            same &= status != "different"
            label = status.upper() if status == "different" else status
            print(f"{{label:10s}} {{a['title']}}" + (f" ({{where}})" if where else ""))
        else:
            print(f"{{'computed':10s}} {{a['title']}}")
    print(f"results in {{os.path.join(d, 'results')}}")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
'''

GRAPHS_PY = HEADER + '''
import os
import sys

import analyses
from refract.reproduce import check_versions, compare_images, draw, first_difference, here, same_text, save

# each graph: its title, graph type, plot option, significance stars and all
# its formatting (refract.render.formatting); the stars come from the first
# analysis of analyses.ANALYSES with pairwise comparisons, as in the app
GRAPHS = {graphs}


def main() -> int:
    check_versions(analyses.VERSIONS, images=True)
    d = here(__file__)
    t, results = analyses.run()
    os.makedirs(os.path.join(d, "graphs"), exist_ok=True)
    same = True
    for g in GRAPHS:
        paths = save(draw(t, analyses.ANALYSES, results, g), os.path.join(d, "graphs", g["file"]))
        exp = os.path.join(d, "expected", "graphs", g["file"])
        if os.path.exists(exp + ".svg"):
            # the drawing: every shape, text and coordinate (SVG); then the pixels (PNG)
            drawing = same_text(paths[1], exp + ".svg")
            pixels, n, where = compare_images(paths[2], exp + ".png")
            same &= drawing
            png = "the PNG is the same" if pixels else (where if n < 0 else f"{{n}} pixels of the PNG differ: {{where}}")
            if drawing and pixels:
                print(f"{{'identical':10s}} {{g['title']}}")
            elif drawing and n >= 0:
                # the same shapes and text at the same coordinates: only the anti-aliasing of some
                # text differs (Qt caches glyph bitmaps, so it depends on what the process drew before)
                print(f"{{'identical':10s}} {{g['title']}} (the same drawing; text anti-aliasing differs in {{n}} PNG pixels)")
            elif drawing:
                print(f"{{'identical':10s}} {{g['title']}} (the same drawing, but {{png}})")
            else:
                print(f"{{'DIFFERENT':10s}} {{g['title']}} ({{png}})")
                print(first_difference(paths[1], exp + ".svg"))
        else:
            print(f"{{'drawn':10s}} {{g['title']}}")
    print(f"graphs in {{os.path.join(d, 'graphs')}} (PDF, SVG and PNG at 300 dpi)")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
'''

README = """Data table "{title}", exported by {app} {version} on {date}
{rule}

Files
  {csv:<20s}the table's cells, exactly as the table stores them (first row: column titles)
  table.py            the table's structure (kind, format, data sets, excluded values) and load()
  analyses.py         its {na} analyses with all their settings: computes them into results/
                      (each as .txt, as the results sheet shows it, and .json, every value)
  graphs.py           its {ng} graphs with all their formatting: draws them into graphs/
                      (PDF, SVG, PNG at 300 dpi)
  expected/           the results and graph images as the app made them at export

Each script compares what it makes with expected/ and prints "identical" or
"DIFFERENT" for each analysis and graph (exit status 1 if anything differs).
Results are identical when every value is, to the last bit. Where linear
algebra libraries round the last bit differently from run to run (some x86
processors), analyses.py prints "equal" and the largest such difference.
A graph is identical when its drawing is: every shape, text and coordinate
(the SVG files); the script also compares the PNG pixels and says if any differ.
{skipped}
Running the scripts
  With the app (the same code, Qt and fonts: identical results and images):
    macOS:    /Applications/Refract.app/Contents/MacOS/Refract run analyses.py
    Windows:  "%LOCALAPPDATA%\\Programs\\Refract\\Refract.exe" run graphs.py
              (the Windows app has no console: output goes to run.log here)
    Linux:    refract run analyses.py   (or ./Refract-*.AppImage run analyses.py)

  With Python 3.12 or later and the refract package of this version:
    pip install "refract[render] @ git+{repo}@v{version}" \\
                "PySide6-Essentials=={qt}" "numpy=={numpy}" "scipy=={scipy}"
    python analyses.py
    python graphs.py
  The statistics are identical with refract {version} and these NumPy and SciPy
  versions (others may differ in the last digits). The images are identical
  where Qt draws the text with the same fonts; elsewhere the scripts report how
  many pixels differ (the drawing itself, every coordinate, is the app's).

Changing the data
  Edit the CSV (keep its columns), run the scripts again: the analyses and
  graphs are made from the new values with the same settings. Rows can be
  appended, inserted, deleted or moved. Excluded values (table.py, "attributes")
  stay with their rows: table.py keeps each row that holds one ("row_anchors")
  and finds it again by its cells. If that row was deleted or edited, or its
  cells appear in more (or fewer) rows than at export, the scripts stop and say
  so rather than exclude a different value.
  Settings can be
  changed in ANALYSES and GRAPHS; their names are those of the analysis and
  format dictionaries of refract (refract/stats/catalog.py,
  refract/render/formatting.py).
"""


def versions() -> dict[str, str]:
    """The versions the results and images depend on (refract.reproduce.check_versions)."""
    import numpy
    import scipy

    try:
        import PySide6

        qt_version = PySide6.__version__
    except ImportError:
        qt_version = ""
    return {"refract": about.VERSION, "numpy": numpy.__version__, "scipy": scipy.__version__, "qt": qt_version}


def _unique(name: str, used: set[str]) -> str:
    out, k = name, 2
    while out in used:
        out, k = f"{name}_{k}", k + 1
    used.add(out)
    return out


def table_analyses(project, table, source) -> list:
    """The table's analyses, in the project's order, with the data sets each analyses."""
    out = []
    for a in project.analyses:
        src = source(a)
        if src is not None and src[0] is table:
            out.append((a, None if src[1] is None else list(src[1])))
    return out


def export_table(project, table: DataTable, out_dir: str, results, source, other_graphs=(),
                 name: str | None = None, frozen=()) -> Exported:
    """Write the table's folder into out_dir (named after the table) and return
    what it holds. results/source: the app's (Document.results, .source_of);
    other_graphs: titles of graphs of the table the scripts cannot redraw
    (graphs from a Prism file); name: the folder's name (default: the table's); frozen:
    the titles of its frozen sheets (results: computed from the present data for those)."""
    from .render import native, qt
    from .stats import inputs

    name = name or slug(table.title, "table")
    folder = os.path.join(out_dir, name)
    for sub in ("", "expected", os.path.join("expected", "results"), os.path.join("expected", "graphs")):
        os.makedirs(os.path.join(folder, sub), exist_ok=True)
    report = Exported(folder)
    date = datetime.date.today().isoformat()
    fill = {"app": about.APP_NAME, "version": about.VERSION, "date": date, "title": table.title}
    # the scripts name the table in their docstring: a backslash or a quote of the title is escaped there
    quoted = table.title.replace("\\", "\\\\").replace('"', '\\"')
    in_script = {**fill, "title": quoted}

    spec, titles, cells = table_spec(table)
    csv_name = name + ".csv"
    write_csv(os.path.join(folder, csv_name), titles, cells)
    with open(os.path.join(folder, "table.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(TABLE_PY.format(doc=f'Data table "{quoted}" for the scripts beside it: load() rebuilds it.',
                                script="table.py", csv=csv_name, spec=_literal(spec), **in_script))

    used: set[str] = set()
    specs = []
    for a, sets in table_analyses(project, table, source):
        content = (a.parameters or {}).get("content", {})
        name = _unique(f"{len(specs) + 1:02d}_{slug(a.title, 'analysis')}", used)
        specs.append({"title": a.title, "file": name, "class": a.analysis_class, "sets": sets, "content": content})
        r = results(a)
        with open(os.path.join(folder, "expected", "results", name + ".json"), "w", encoding="utf-8") as f:
            f.write(canonical(r))
        with open(os.path.join(folder, "expected", "results", name + ".txt"), "w", encoding="utf-8") as f:
            f.write(report_text(table, specs[-1], r))
        report.analyses.append(a.title)
        if a.analysis_class not in inputs.SUPPORTED:
            report.skipped.append(f'analysis "{a.title}": not computed by Refract yet ({a.analysis_class})')
        elif "error" in r:
            report.skipped.append(f'analysis "{a.title}": no results in the app either ({r["error"]})')
    with open(os.path.join(folder, "analyses.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(ANALYSES_PY.format(doc=f'Statistics of data table "{quoted}": computes its analyses.',
                                   script="analyses.py", analyses=_literal(specs),
                                   versions=versions(), **in_script))

    used = set()
    gspecs = []
    qt.ensure_app()
    for ng in project.native_graphs:
        if ng.table is not table or not ng.style:
            continue
        name = _unique(f"{len(gspecs) + 1:02d}_{slug(ng.title, 'graph')}", used)
        gspecs.append({"title": ng.title, "file": name, "style": ng.style, "error": ng.error, "stars": ng.stars,
                       "show_ns": ng.show_ns, "format": ng.format, "options": ng.options})
        g = native.graph(project, ng, results, source)  # as the app draws it (NativeGraphView)
        qt.to_png(g, os.path.join(folder, "expected", "graphs", name + ".png"), dpi=300)
        qt.to_svg(g, os.path.join(folder, "expected", "graphs", name + ".svg"))
        report.graphs.append(ng.title)
    for title in frozen:
        report.skipped.append(f'"{title}" is frozen in the app: the scripts make it from the table\'s present data')
    for title in other_graphs:
        report.skipped.append(f'graph "{title}": made in Prism (its drawing comes from the Prism file); '
                              "Refract graphs of the table are exported")
    with open(os.path.join(folder, "graphs.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(GRAPHS_PY.format(doc=f'Graphs of data table "{quoted}": draws them as the app does.',
                                 script="graphs.py", graphs=_literal(gspecs), **in_script))

    skipped = ("\nNot reproduced:\n" + "".join(f"  - {s}\n" for s in report.skipped)) if report.skipped else ""
    with open(os.path.join(folder, "README.txt"), "w", encoding="utf-8") as f:
        v = versions()
        f.write(README.format(rule="=" * 60, csv=csv_name, na=len(specs), ng=len(gspecs), repo=REPO,
                              qt=v["qt"] or "6.8", numpy=v["numpy"], scipy=v["scipy"], skipped=skipped, **fill))
    return report


def export_document_table(doc, table: DataTable, out_dir: str, name: str | None = None) -> Exported:
    """export_table for a table of an open document (refract.ui.document.Document)."""
    from .render import from_prism

    copies = doc.prism_copy_uids()
    others = []
    for i, g in enumerate(doc.project.graphs):
        if g.uid in copies:
            continue
        try:
            if any(t is table for t in from_prism.source_tables(doc.project, i, doc.archive)):
                others.append(g.title)
        except Exception:  # noqa: BLE001, S110 - an unreadable Prism graph is simply not listed
            pass
    held = [a for a, _sets in table_analyses(doc.project, table, doc.source_of) if doc.marks(a).frozen]

    def results(a):
        if not any(a is x for x in held):
            return doc.results(a)
        return compute(table, [{"class": a.analysis_class, "content": (a.parameters or {}).get("content", {}),
                                "sets": doc.source_of(a)[1]}])[0]

    frozen = [a.title for a in held] + [g.title for g in doc.project.native_graphs
                                        if g.table is table and doc.marks(g).frozen]
    return export_table(doc.project, table, out_dir, results, doc.source_of, others, name, frozen)
