"""Regression tests for defects found in an audit of the readers, writers,
the document model and the command line (one test per defect). Every input
is built here from neutral data."""

import contextlib
import importlib.util
import io
import os
import subprocess
import sys

import pytest

from refract import cli
from refract.formats import analysis_writer as AW
from refract.formats import bundle as B
from refract.formats import bundle_builder as BB
from refract.formats import open_document
from refract.formats import prism_writer as PW
from refract.formats.pcff import idmap
from refract.formats.pcff.walker import Chunk
from refract.formats.prism_reader import read_prism
from refract.formats.pzfx_reader import read_pzfx
from refract.formats.pzfx_writer import save_pzfx
from refract.formats.zipio import ZipArchive, write_atomic
from refract.model import templates as T
from refract.model.document import to_number


def _pzfx_doc() -> bytes:
    """The neutral .pzfx document of the .pzfx save tests (two tables, one info sheet)."""
    spec = importlib.util.spec_from_file_location(
        "_pzfx_fixture", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_pzfx_save.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.DOC if isinstance(mod.DOC, bytes) else mod.DOC.encode("utf-8")


def _bundle(*specs: BB.TableSpec) -> ZipArchive:
    b = BB.BundleBuilder()
    b.add_info()
    for s in specs:
        b.add_table(s)
    return b.build()


def _sheet_name(arc: ZipArchive, k: int = 0) -> str:
    return [n for n in arc.names() if n.startswith("data/sheets/") and n.endswith("sheet.json")][k]


def _cli(*args: str) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        rc = cli.main(list(args))
    return rc, buf.getvalue()


def test_series_x_is_read_as_a_generated_series():
    """An X stored as start + interval (no CSV column) gives X values."""
    arc = _bundle(BB.TableSpec("Curve", "xy", "y_single", [BB.DataSet("Y", [[1.0, 2.0, 3.0]])], x_title="X",
                               x_values=[0, 1, 2]))
    name = _sheet_name(arc)
    sheet = B.get_json(arc, name)
    t = sheet["table"]
    xj = B.get_json(arc, f"data/sets/{t['xDataSet']}.json")
    xj["format"] = "series"
    xj["replicates"] = [{"@class": "SeriesReplicate", "startValue": 10.0, "interval": 0.5}]
    B.put_json(arc, f"data/sets/{t['xDataSet']}.json", xj)
    t["xDataSetFormat"] = "series"
    B.put_json(arc, name, sheet)
    arc.put(f"data/tables/{t['uid']}/data.csv", b"1\n2\n3\n")
    B.edit_json(arc, f"data/tables/{t['uid']}/content.json", lambda c: c.__setitem__("numberOfColumns", 1))
    p = open_document(arc.to_bytes())
    tab = p.tables[0]
    assert not p.warnings
    assert tab.x.generated == {"start": 10.0, "interval": 0.5} and tab.x.cell_alignments == {}
    assert tab.x_values() == [10.0, 10.5, 11.0]
    assert tab.values(0, 0) == [1.0, 2.0, 3.0]


def test_graph_name_outside_latin1_is_written():
    """The name inside a graph's blob takes any title ("?" where Windows-1252 has no such character)."""
    ch = [Chunk(0, 0x0009, b"old\x00", 0)]
    idmap.set_graph_name(ch, "IFN-γ ≥ 10 – 数据")
    assert ch[0].payload == "IFN-? ? 10 – ??".encode("cp1252") + b"\x00"
    idmap.set_graph_name(ch, "naïve µ")
    assert ch[0].payload == "naïve µ".encode("cp1252") + b"\x00"


def test_analysis_of_more_than_26_data_sets_is_written():
    """Data sets after Z are lettered AA, AB, ... (as Prism letters them)."""
    assert [AW._letters(i) for i in (0, 25, 26, 27, 51, 52, 701, 702)] == ["A", "Z", "AA", "AB", "AZ", "BA", "ZZ", "AAA"]
    arc = _bundle(BB.TableSpec("Wide", "column", "y_single",
                               [BB.DataSet(f"G{i}", [[1.0 + i, 2.0 + i, 3.0 + i]]) for i in range(30)]))
    sheet_uid = B.get_json(arc, _sheet_name(arc))["uid"]
    uid = AW.add_analysis(arc, "ONE_WAY_ANOVA", {}, sheet_uid)
    inputs = B.get_json(arc, f"analyses/{uid}/sheet.json")["inputDataSets"]
    assert [i["idx"] for i in inputs][24:30] == ["Y", "Z", "AA", "AB", "AC", "AD"]


def test_multivariable_table_with_a_decimal_comma_is_written():
    t = T.make("multivariable", "Variables", sample=True)
    t.datasets[0].subcolumns[0][0] = "1,5"
    arc = _bundle()
    PW.insert_new_table(arc, t)
    back = read_prism(arc.to_bytes()).tables[0]
    assert back.datasets[0].subcolumns[0][0] == "1,5" and back.values(0, 0)[0] == 1.5
    assert BB.decimals_of([BB.Num("1,25"), BB.Num("3")]) == 2


def test_x_error_values_do_not_shift_y_on_conversion_to_prism():
    """A .pzfx X with error values: the .prism copy holds the X values only, the Y columns stay in place."""
    doc = _pzfx_doc()
    old_x = (b'<XColumn Width="81" Subcolumns="1" Decimals="1">\r\n<Title>Dose</Title>\r\n<Subcolumn>\r\n<d>0.5</d>\r\n'
             b'<d>1.5</d>\r\n</Subcolumn>\r\n</XColumn>')
    if old_x not in doc:
        pytest.skip("the .pzfx fixture changed its X column")
    new_x = old_x.replace(b'Subcolumns="1"', b'Subcolumns="2"').replace(
        b"</Subcolumn>\r\n</XColumn>", b"</Subcolumn>\r\n<Subcolumn>\r\n<d>0.05</d>\r\n<d>0.15</d>\r\n</Subcolumn>\r\n</XColumn>")
    doc = doc.replace(old_x, new_x).replace(b'XFormat="numbers"', b'XFormat="error"')
    t = next(t for t in read_pzfx(doc).tables if t.x is not None)
    assert len(t.x.subcolumns) == 2 and PW.x_error_dropped(t)
    y = [[list(s) for s in d.subcolumns] for d in t.datasets]
    arc, notes = _bundle(), []
    PW.insert_new_table(arc, t, notes)
    p = read_prism(arc.to_bytes())
    back = p.tables[0]
    assert not p.warnings and len(notes) == 1 and "X error values" in notes[0]
    assert back.x.subcolumns == [["0.5", "1.5"]] and t.x.subcolumns == [["0.5", "1.5"]]
    assert [[list(s) for s in d.subcolumns] for d in back.datasets] == y


def test_labels_that_only_python_reads_as_numbers_are_text():
    assert to_number("1_2") is None and to_number("2023_01") is None
    assert to_number("١٢") is None  # digits outside ASCII
    assert to_number(" 12 ") == 12.0 and to_number("1,5") == 1.5 and to_number("-1e-3") == -0.001
    assert to_number("nan") is None and to_number("inf") is None and to_number("") is None


def _rich_info_bundle() -> ZipArchive:
    b = BB.BundleBuilder()
    b.add_info("Project info 1", [("Experimenter", "Someone"), ("Notebook ID", "N-1"), ("Assay", "ELISA")], "notes")
    arc = b.build()
    name = next(n for n in arc.names() if n.startswith("info/") and n.endswith("sheet.json"))

    def rich(j):
        for c in j["constants"]:
            c["name"] = {"string": c["name"], "version": 1, "formatting": []}
            c["value"] = {"string": c["value"], "version": 1}
    B.edit_json(arc, name, rich)
    return arc


def test_rich_text_info_constants_are_read_as_text(tmp_path):
    arc = _rich_info_bundle()
    data = arc.to_bytes()
    info = read_prism(data).infos[0]
    assert info.constants[:3] == [("Experimenter", "Someone"), ("Notebook ID", "N-1"), ("Assay", "ELISA")]
    assert PW.save_project(data, read_prism(data))[0] == data  # nothing rewritten
    src, out = str(tmp_path / "a.prism"), str(tmp_path / "anon.prism")
    arc.save(src)
    assert _cli("anonymize", src, out)[0] == 0
    consts = dict(read_prism(out).infos[0].constants)
    assert consts["Experimenter"] == "" and consts["Notebook ID"] == "" and consts["Assay"] == "ELISA"


def test_table_without_a_storage_folder_verifies_and_saves(tmp_path):
    """An empty table Prism saved without data/tables/<uid>/: verify reports OK, an edit saves."""
    arc = _bundle(BB.TableSpec("Empty", "column", "y_single", [BB.DataSet("A", [[]]), BB.DataSet("B", [[]])]))
    for n in [n for n in arc.names() if n.startswith("data/tables/")]:
        arc.remove(n)
    src = str(tmp_path / "empty.prism")
    arc.save(src)
    rc, out = _cli("verify", src)
    assert (rc, out.strip()) == (0, "OK")
    p = read_prism(src)
    t = p.tables[0]
    t.datasets[0].subcolumns[0][:] = ["1.5"]
    t.n_rows = 1
    saved, _ = PW.save_project(src, p)
    back = read_prism(saved)
    assert not back.warnings and back.tables[0].values(0, 0) == [1.5]


def test_one_column_table_with_empty_cells_rebuilds_its_csv():
    """Prism writes an empty line for the empty cell of a one-column table."""
    assert PW.write_csv([[""], ["a"], [""]]) == b"\na\n\n"
    assert PW.write_csv([["", ""], ["a", ""]]) == b",\na,\n"


def test_diff_reports_removed_tables_info_changes_and_same_titled_tables(tmp_path):
    a = _pzfx_doc()
    s = a.index(b'<Table ID="Table1"')
    e = a.index(b"</Table>", s) + len(b"</Table>")
    removed = (a[:s] + a[e:]).replace(b'<Ref ID="Table1"></Ref>\r\n', b"")
    info = a.replace(b"<Value>Someone</Value>", b"<Value>Someone else</Value>")
    title = read_pzfx(a).tables[1].title.encode()
    first = read_pzfx(a).tables[0].title.encode()
    same = a.replace(b"<Title>" + title + b"</Title>", b"<Title>" + first + b"</Title>")
    pa, pb = str(tmp_path / "a.pzfx"), str(tmp_path / "b.pzfx")

    def run(x: bytes, y: bytes) -> tuple[int, str]:
        with open(pa, "wb") as f:
            f.write(x)
        with open(pb, "wb") as f:
            f.write(y)
        return _cli("diff", pa, pb)

    assert run(a, a) == (0, "")
    rc, out = run(a, removed)
    assert rc == 1 and "table removed" in out
    rc, out = run(removed, a)
    assert rc == 1 and "table added" in out
    rc, out = run(a, info)
    assert rc == 1 and "'Someone' -> 'Someone else'" in out
    assert run(same, same) == (0, "")  # two tables of one title: each against its own


def test_stored_subcolumn_titles_of_a_nested_table_are_read():
    arc = _bundle(PW.spec_of(T.make("nested", "Nested", sample=True)))
    name = next(n for n in arc.names() if n.startswith("data/sets/") and b"SubColumnTitlesDataSet" in arc.read(n))
    default = read_prism(arc.to_bytes()).tables[0].subcolumn_titles.subcolumns
    assert default and all(v == "" for row in default for v in row)  # default names follow the data set's title
    j = B.get_json(arc, name)
    for r in j["titles"][0]["replicates"]:
        r["name"]["string"] = f"Mouse {'ABCDEFGH'[r['replicate']]}"
    j["titles"][1]["replicates"][0]["name"] = "Plain"
    B.put_json(arc, name, j)
    data = arc.to_bytes()
    p = read_prism(data)
    titles = p.tables[0].subcolumn_titles.subcolumns
    assert titles[0][:3] == ["Mouse A", "Mouse B", "Mouse C"] and titles[1][0] == "Plain" and titles[1][1] == ""
    assert PW.save_project(data, p)[0] == data  # the stored titles are written back unchanged


def test_pzfx_cell_with_a_control_character_reopens():
    doc = _pzfx_doc()
    p = read_pzfx(doc)
    t = p.tables[0]
    t.datasets[0].title = "a\x01b\x0bc"
    cell = next(i for i, v in enumerate(t.datasets[0].subcolumns[0]) if v.strip())
    t.datasets[0].subcolumns[0][cell] = "1\x00"
    out, _ = save_pzfx(doc, p)
    back = read_pzfx(out).tables[0]
    assert back.datasets[0].title == "abc" and back.datasets[0].subcolumns[0][cell] == "1"


@pytest.mark.parametrize("title", ["ratio A\\N", "5 \\units", 'say """hi"""', 'ends with "', "path\\", "C:\\xdata"])
def test_exported_scripts_compile_with_any_table_title(tmp_path, title):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from refract.export_scripts import export_table
    from refract.model.document import Project

    t = T.make("column", title, sample=True)
    p = Project("prism", tables=[t])
    report = export_table(p, t, str(tmp_path), results=lambda a: {}, source=lambda a: None)
    for script in ("table.py", "analyses.py", "graphs.py"):
        path = os.path.join(report.folder, script)
        with open(path, encoding="utf-8") as f:
            code = compile(f.read(), path, "exec")
        assert title in code.co_consts[0]  # the docstring names the table as typed
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    r = subprocess.run([sys.executable, os.path.join(report.folder, "table.py")], check=False, capture_output=True,
                       text=True, env={**os.environ, "PYTHONPATH": root, "PYTHONIOENCODING": "utf-8"})
    assert r.returncode == 0, r.stderr


def test_text_box_is_written_in_windows_1252():
    """A text box is written in Windows-1252, as other texts are: curly quotes, dashes and the euro
    sign are kept."""
    from refract.formats import graph_objects as GO

    cs, _ = GO._object("text", 0, 0, {"text": "\u201c\u03b2\u201d \u2013 \u20ac", "x": 10, "y": 10}, 5, 40.0, 12.0)
    assert [c.payload for c in cs if c.tag == 0x002C] == [b"\x93?\x94 \x96 \x80"]


def test_graph_with_non_latin_title_and_text_box_saves(tmp_path):
    """Saved through the app: a graph titled outside Latin-1 saves, and a text
    box with a character outside Windows-1252 is named in the save report."""
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from refract.render import qt
    from refract.ui.document import Document

    qt.ensure_app()
    path = str(tmp_path / "doc.prism")
    for kind in ("column", "nested", "survival", "contingency"):
        doc = Document.new()
        doc.add_table(T.make(kind, "IFN-\u03b3 \u2265 10 \u6570\u636e", sample=True))  # with its default graph
        doc.save(path)
        back = Document.open(path)
        assert back.project.tables[0].title == "IFN-\u03b3 \u2265 10 \u6570\u636e" and len(back.project.native_graphs) == 1
    for text, reported in (("\u03b2 = 2", True), ("na\u00efve \u2013 \u20ac", False)):
        doc = Document.new()
        doc.add_table(T.make("column", "Data 1", sample=True))
        doc.project.native_graphs[0].format = {"notes": [{"text": text, "x": 0.5, "y": 0.5}]}
        doc.save(path)
        assert any("text boxes: characters outside Windows-1252" in line for line in doc.last_report) is reported


def test_write_atomic_keeps_the_old_file_when_writing_fails(tmp_path, monkeypatch):
    path = str(tmp_path / "doc.prism")
    write_atomic(path, b"first")
    os.chmod(path, 0o640)
    write_atomic(path, b"second")
    with open(path, "rb") as f:
        assert f.read() == b"second"
    if os.name == "posix":
        assert os.stat(path).st_mode & 0o777 == 0o640  # the file's mode is kept

    def fail(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(os, "fsync", fail)
    with pytest.raises(OSError):
        write_atomic(path, b"third, half written")
    monkeypatch.undo()
    with open(path, "rb") as f:
        assert f.read() == b"second"
    assert os.listdir(tmp_path) == ["doc.prism"]  # no temporary file left behind
    with pytest.raises(FileNotFoundError):
        write_atomic(str(tmp_path / "missing" / "doc.prism"), b"x")


def test_renamed_rich_text_title_keeps_its_formatting_inside_the_text():
    j = {"title": {"string": "Control group", "version": 1,
                   "formatting": [{"range": "0~12", "attributes": {"horizontalAlignment": "left"}},
                                  {"range": "8~12", "attributes": {"bold": True}}]}}
    PW._set_title(j, "Ctrl")
    assert j["title"]["string"] == "Ctrl"
    assert j["title"]["formatting"] == [{"range": "0~3", "attributes": {"horizontalAlignment": "left"}}]
    PW._set_title(j, "")
    assert j["title"] == {"string": "", "version": 1}
