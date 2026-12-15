"""Export Table with Scripts (refract.export_scripts, refract.reproduce): the
CSV and spec rebuild the table exactly, and the exported scripts reproduce
every analysis (value for value) and every graph (pixel for pixel)."""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import subprocess
import sys

import pytest

from refract import export_scripts as X
from refract import reproduce as R
from refract.cli import run_script
from refract.model import templates as T
from refract.render import formatting
from refract.render import graph_types as GT
from refract.stats import catalog

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from refract.render import qt

    return qt.ensure_app()


def _tables():
    """Sample tables of every kind and data format."""
    out = []
    for k in T.KINDS:
        for fmt in k.formats:
            out.append(T.make(k.key, f"{k.label} {fmt}", data_format=fmt, sample=True))
    return out


def _document():
    """A document with every sample table, every analysis the catalog offers
    for it (all data sets, and the first two), and a graph of every type."""
    from refract.ui.document import Document

    doc = Document.new()
    for t in _tables():
        doc.add_table(t, with_graph=False)
        for choice in catalog.choices_for(t.kind):
            for sets in ([None, [0, 1]] if len(t.datasets) > 2 else [None]):
                try:
                    doc.add_analysis(t, choice, catalog.initial(choice), sets)
                except Exception:  # noqa: BLE001, S112 - a choice that cannot be built for this table
                    continue
        for fam in GT.FAMILIES[t.kind]:
            for gt in GT.types_for(fam):
                ng = doc.add_native_graph(t, f"{t.title} {gt.key}", style=gt.key)
                if gt.plots:
                    ng.error = gt.plots[-1][0]
        if t.kind == "column":  # formatting overrides, a drawn shape, stars with ns
            ng = doc.add_native_graph(t, f"{t.title} formatted", style="col_scatter_bar")
            fmt = formatting.merged({}, ["sets", "0"], {"fill": "#2a9d8f", "color": "#264653"})
            fmt, _ = formatting.add_shape(fmt, "rect", 0.2, 0.2, 0.6, 0.5)
            ng.format, ng.show_ns = fmt, True
    return doc


@pytest.fixture(scope="module")
def exported(qapp, tmp_path_factory):
    doc = _document()
    out = str(tmp_path_factory.mktemp("export"))
    folders = []
    for t in doc.project.tables:
        if not t.is_result:
            folders.append((t, X.export_document_table(doc, t, out, R.slug(t.title)), doc))
    return folders


def _run(folder: str, script: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = run_script(os.path.join(folder, script))
    return code, buf.getvalue()


def test_every_table_rebuilds_from_its_csv(exported):
    for t, r, _ in exported:
        spec, _, _ = X.table_spec(t)
        csv_path = os.path.join(r.folder, R.slug(t.title) + ".csv")
        back = R.load_table(spec, csv_path)
        for f in ("title", "kind", "data_format", "replicates", "n_rows", "sheet_uid", "table_uid"):
            assert getattr(back, f) == getattr(t, f), (t.title, f)
        for a, b in [(t.row_titles, back.row_titles), (t.x, back.x), (t.subcolumn_titles, back.subcolumn_titles),
                     *zip(t.datasets, back.datasets, strict=True)]:
            assert (a is None) == (b is None), t.title
            if a is None:
                continue
            for f in ("title", "subcolumns", "role", "format", "uid", "cell_attributes", "generated", "formula",
                      "decimals", "variable"):
                assert getattr(b, f) == getattr(a, f), (t.title, a.title, f)


def test_scripts_reproduce_every_analysis_and_graph(exported):
    n_analyses = n_graphs = n_errors = 0
    for t, r, doc in exported:
        code, out = _run(r.folder, "analyses.py")
        assert code == 0 and "DIFFERENT" not in out, (t.title, out)
        assert out.count("identical") == len(r.analyses), (t.title, out)
        code, out = _run(r.folder, "graphs.py")
        assert code == 0 and "DIFFERENT" not in out, (t.title, out)
        assert out.count("identical") == len(r.graphs), (t.title, out)
        assert "pixels of the PNG" not in out and "anti-aliasing" not in out, (t.title, out)  # here, the pixels too
        n_analyses += len(r.analyses)
        n_graphs += len(r.graphs)
        for a, _ in X.table_analyses(doc.project, t, doc.source_of):
            n_errors += "error" in doc.results(a)
        # the written results are the app's, file for file
        for name in os.listdir(os.path.join(r.folder, "expected", "results")):
            with open(os.path.join(r.folder, "expected", "results", name), encoding="utf-8") as f:
                exp = f.read()
            with open(os.path.join(r.folder, "results", name), encoding="utf-8") as f:
                assert f.read() == exp, (t.title, name)
    assert n_analyses > 150 and n_graphs > 150
    assert n_analyses - n_errors > 200  # analyses with results (an error is reproduced too, but proves little)


def test_scripts_follow_an_edited_csv(exported, tmp_path):
    """A changed value in the CSV changes the results: the scripts read the CSV."""
    import shutil

    t, r, _ = next(x for x in exported if x[0].kind == "column" and x[0].data_format == "y_single")
    folder = str(tmp_path / "copy")
    shutil.copytree(r.folder, folder)
    path = os.path.join(folder, R.slug(t.title) + ".csv")
    with open(path, newline="", encoding=R.ENCODING) as f:
        rows = list(csv.reader(f))
    rows[1][-1] = str(float(rows[1][-1]) + 10)
    with open(path, "w", newline="", encoding=R.ENCODING) as f:
        csv.writer(f, lineterminator="\n").writerows(rows)
    code, out = _run(folder, "analyses.py")
    assert code == 1 and "DIFFERENT" in out


def test_excluded_values_and_result_errors_are_kept(qapp, tmp_path):
    from refract.ui.document import Document

    doc = Document.new()
    t = doc.add_table(T.make("column", "Excl", sample=True))
    doc.set_excluded(t, [(t.datasets[0], 0, 1), (t.datasets[2], 0, 4)], True)
    a = doc.add_analysis(t, catalog.by_key("one_way"), catalog.initial(catalog.by_key("one_way")))
    r = X.export_document_table(doc, t, str(tmp_path))
    with open(os.path.join(r.folder, "table.py"), encoding="utf-8") as f:
        assert "EXCLUDED" in f.read()
    code, out = _run(r.folder, "analyses.py")
    assert code == 0 and "identical" in out
    with open(os.path.join(r.folder, "results", "01_" + R.slug(a.title) + ".json"), encoding="utf-8") as f:
        res = json.load(f)
    assert res == json.loads(R.canonical(doc.results(a)))


def test_scripts_run_standalone_and_through_refract_run(exported, tmp_path):
    """`python analyses.py` in a fresh interpreter (the refract package on the
    path), and `python -m refract run graphs.py` (what the app's `run` does)."""
    _, r, _ = next(x for x in exported if x[0].kind == "column" and x[0].data_format == "y_single")
    env = dict(os.environ, PYTHONPATH=ROOT, QT_QPA_PLATFORM="offscreen")
    p = subprocess.run([sys.executable, "analyses.py"], cwd=r.folder, env=env, capture_output=True, text=True,
                       timeout=300, check=False)
    assert p.returncode == 0 and "identical" in p.stdout and "DIFFERENT" not in p.stdout, p.stdout + p.stderr
    p = subprocess.run([sys.executable, "-m", "refract", "run", os.path.join(r.folder, "graphs.py")],
                       cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=300, check=False)
    assert p.returncode == 0 and "identical" in p.stdout and "DIFFERENT" not in p.stdout, p.stdout + p.stderr
    # a fresh interpreter: the same drawing (SVG); Qt's glyph cache can still change the
    # anti-aliasing of a few text pixels, depending on what the process drew first
    assert "pixels of the PNG" not in p.stdout and "differ in size" not in p.stdout, p.stdout
    assert os.path.exists(os.path.join(r.folder, "graphs", "01_" + R.slug(r.graphs[0]) + ".pdf"))


def test_export_scripts_command(qapp, tmp_path):
    """`refract export-scripts FILE OUTDIR`: every data table of a file, one
    folder each, also for tables of the same title."""
    from refract.ui.document import Document

    doc = Document.new()
    doc.add_table(T.make("xy", "Same", sample=True))
    t2 = doc.add_table(T.make("column", "Other", sample=True))
    t2.title = "Same"
    path = str(tmp_path / "two.prism")
    doc.save(path)
    out = tmp_path / "out"
    env = dict(os.environ, PYTHONPATH=ROOT, QT_QPA_PLATFORM="offscreen")
    p = subprocess.run([sys.executable, "-m", "refract", "export-scripts", path, str(out)], env=env,
                       capture_output=True, text=True, timeout=300, check=False)
    assert p.returncode == 0, p.stdout + p.stderr
    assert sorted(os.listdir(out)) == ["Same", "Same_2"]
    for d in os.listdir(out):
        assert {"table.py", "analyses.py", "graphs.py", "README.txt", "expected", f"{d}.csv"} <= set(
            os.listdir(out / d))


def test_csv_holds_the_cells_as_stored(qapp, tmp_path):
    from refract.ui.document import Document

    doc = Document.new()
    t = doc.add_table(T.make("grouped", "Ünïcode, \"quoted\"", data_format="y_sd_n", sample=True))
    r = X.export_document_table(doc, t, str(tmp_path))
    with open(os.path.join(r.folder, R.slug(t.title) + ".csv"), newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["Row title", "Untreated [Mean]", "Untreated [SD]", "Untreated [N]",
                       "Treated [Mean]", "Treated [SD]", "Treated [N]"]
    assert [row[1] for row in rows[1:]] == t.datasets[0].subcolumns[0]


def test_menu_action_exports_the_shown_table(qapp, tmp_path):
    from refract.ui.main_window import MainWindow
    from refract.ui.views import TableSheet

    w = MainWindow()
    w.new_graph_style = "default"
    assert not w.a_export_scripts.isEnabled()  # the start page: no table
    w.new_project(T.make("column", "Shown", sample=True))
    assert isinstance(w.current_view(), TableSheet)
    assert w.a_export_scripts.isEnabled() and w.a_export_scripts in w.table_menu.actions()
    w.export_scripts_dialog(str(tmp_path))
    assert os.path.isdir(os.path.join(tmp_path, "Shown")) and w.last_export.graphs
    w.doc.set_modified(False) if hasattr(w.doc, "set_modified") else None


def test_compare_results():
    a = R.canonical({"p": 0.1 + 0.2, "rows": [1, 2.5, "x"], "nan": float("nan")})
    assert R.compare_results(a, a) == ("identical", "")
    b = R.canonical({"p": 0.3, "rows": [1, 2.5, "x"], "nan": float("nan")})  # 0.30000000000000004 vs 0.3
    status, where = R.compare_results(a, b)
    assert status == "equal" and "['p']" in where
    c = R.canonical({"p": 0.31, "rows": [1, 2.5, "x"], "nan": float("nan")})
    assert R.compare_results(a, c)[0] == "different"
    d = R.canonical({"p": 0.1 + 0.2, "rows": [1, 2.5, "y"], "nan": float("nan")})
    assert R.compare_results(a, d) == ("different", "['rows'][2]: 'x' made, 'y' expected")
    e = R.canonical({"p": 0.1 + 0.2, "rows": [1, 2.5], "nan": float("nan")})
    assert R.compare_results(a, e)[0] == "different"
