"""Layer 8. Synthetic resource budgets and semantic checks for the document and Qt paths."""

from __future__ import annotations

import itertools
import threading
import time
import zipfile

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QTimer
from PySide6.QtWidgets import QMessageBox

from refract.formats import bundle_builder as bb
from refract.formats.zipio import ZipArchive
from refract.model.document import DataSet, DataTable
from refract.render import build
from refract.ui import document as documents
from refract.ui.document import Document
from refract.ui.main_window import DRAWINGS, MAX_DRAWING_VIEWS, ROLE, MainWindow
from tools.audit import manifest


def xy(n):
    return DataTable("Signal", "xy", "y_single", [DataSet("Trace", [[str(i % 37) for i in range(n)]])],
                     n, x=DataSet("Time", [[str(i) for i in range(n)]], role="X"))


def select(w, key, index=0):
    item = next(i for i in w.sheet_items() if tuple(i.data(0, ROLE)) == (key, index))
    w.nav.setCurrentItem(item)
    return w.current_view()


@pytest.fixture
def window(audit_app, tmp_path, monkeypatch):
    monkeypatch.setenv("REFRACT_SETTINGS", str(tmp_path / "isolated.ini"))
    w = MainWindow()
    w.new_graph_style = "default"
    w.show()
    yield w
    w.set_document(None)
    w.close()
    w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_perf01_linear_xy(monkeypatch):
    t = xy(10_000)
    t.x.cell_attributes[0, 2] = {"EXCLUDED"}
    t.datasets[0].cell_attributes[0, 4] = {"EXCLUDED"}
    t.datasets[0].subcolumns[0].pop()
    original = DataTable.values
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        assert len(calls) <= 2
        return original(*args, **kwargs)

    monkeypatch.setattr(DataTable, "values", counted)
    trace = build.from_table(t).series[0]
    expected = [i for i in range(9999) if i not in (2, 4)]
    assert trace.xs == expected and trace.ys == [i % 37 for i in expected]


def test_perf02_hidden_sheets_refresh_on_demand(window, monkeypatch):
    doc = Document.new()
    t = doc.add_table(xy(500))
    doc.add_layout(refs=[doc.graph_refs()[0][0]])
    window.set_document(doc)
    graph = select(window, "ngraphs")
    layout = select(window, "nlayouts")
    select(window, "tables")
    calls = []

    def track(view):
        refresh = view.refresh

        def update():
            calls.append(view)
            refresh()

        monkeypatch.setattr(view, "refresh", update)

    track(graph)
    track(layout)
    doc.set_cell(t, t.datasets[0], 0, 0, "77")
    doc.undo.undo()
    doc.undo.redo()
    assert not calls
    assert select(window, "ngraphs").graph.series[0].ys[0] == 77
    assert select(window, "nlayouts").page.items[0].graph.series[0].ys[0] == 77
    assert calls == [graph, layout]


def test_perf03_sparse_undo(monkeypatch):
    doc = Document.new()
    t = doc.add_table(xy(100_000), with_graph=False)
    ds = t.datasets[0]
    ds.cell_attributes[0, 0] = {"EXCLUDED", "OTHER"}
    col = ds.subcolumns[0]
    monkeypatch.setattr(documents, "_state", lambda *_: pytest.fail("whole table copied"))
    for i in range(30):
        doc.set_cell(t, ds, 0, i, str(i + 100))
    assert doc.set_cells(t, [(ds, 0, 0, ""), (ds, 0, 0, "12"), (ds, 0, 100_002, "5")])
    assert t.n_rows == 100_003 and ds.cell_attributes[0, 0] == {"OTHER"}
    for _ in range(31):
        doc.undo.undo()
    assert ds.subcolumns[0] is col and len(col) == t.n_rows == 100_000
    assert col[:30] == [str(i) for i in range(30)]
    assert ds.cell_attributes[0, 0] == {"EXCLUDED", "OTHER"}
    for _ in range(31):
        doc.undo.redo()
    assert col[-1] == "5" and col[0] == "12" and t.n_rows == 100_003


def check_worker(window, monkeypatch, owner, attr):
    # A queued GUI timer must run while the worker is waiting, even on a slow CI machine.
    entered, replied = threading.Event(), threading.Event()
    main = threading.get_ident()
    original = getattr(owner, attr)
    timer = QTimer(window)

    def ping():
        if entered.is_set() and window._busy and not window.isEnabled():
            replied.set()
            timer.stop()

    def probe(*args, **kwargs):
        assert threading.get_ident() != main
        entered.set()
        assert replied.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, attr, probe)
    timer.timeout.connect(ping)
    timer.start(5)
    return replied


def test_perf04_background_save_and_rollback(window, tmp_path, monkeypatch):
    doc = Document.new()
    t = doc.add_table(xy(100))
    window.set_document(doc)
    dest = tmp_path / "saved.prism"
    replied = check_worker(window, monkeypatch, documents, "write_atomic")
    assert window._save_to(str(dest)) and replied.is_set()
    before = dest.read_bytes()
    assert before == doc.source and not doc.modified
    doc.set_cell(t, t.datasets[0], 0, 0, "99")

    def fail(*_args):
        raise OSError("simulated write failure")

    monkeypatch.setattr(documents, "write_atomic", fail)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: None)
    assert not window.save()
    assert dest.read_bytes() == before == doc.source and doc.modified
    assert not window._busy and window.isEnabled()


def test_perf05_bounded_views(window):
    doc = Document.new()
    t = doc.add_table(xy(20))
    for i in range(2 * MAX_DRAWING_VIEWS):
        doc.add_native_graph(t, f"Plot {i}")
    window.set_document(doc)
    for i in range(len(doc.project.native_graphs)):
        select(window, "ngraphs", i)
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        assert sum(k in DRAWINGS for k, _ in window.views) <= MAX_DRAWING_VIEWS <= 16
    assert ("ngraphs", 0) not in window.views
    select(window, "tables")
    doc.set_cell(t, t.datasets[0], 0, 0, "98")
    assert select(window, "ngraphs").graph.series[0].ys[0] == 98


def test_perf06_layout_cache(window, monkeypatch):
    doc = Document.new()
    t = doc.add_table(xy(50))
    layout = doc.add_layout(refs=[doc.graph_refs()[0][0]] * 16, cols=4)
    window.set_document(doc)
    called = []
    original = doc.graph_for

    def graph(ref):
        called.append(ref)
        return original(ref)

    monkeypatch.setattr(doc, "graph_for", graph)
    v = select(window, "nlayouts")
    doc.arrange_layout(layout, 3)
    assert len(v.page.items) == 16 and len(called) == 1
    doc.set_cell(t, t.datasets[0], 0, 1, "55")
    assert len(called) == 2 and v.page.items[-1].graph.series[0].ys[1] == 55


def test_perf07_shared_media_and_atomic_stream(tmp_path, monkeypatch):
    src = tmp_path / "source.prism"
    d = Document.new()
    d.add_table(xy(10))
    d.save(str(src))
    payload = bytes(range(256)) * 1024
    with zipfile.ZipFile(src, "a") as z:
        for i in range(12):
            z.writestr(f"media/{i}.bin", payload)
    doc = Document.open(str(src))
    media = doc.archive.entry("media/0.bin").compressed
    assert isinstance(media, memoryview) and media.readonly
    t = doc.project.tables[0]
    doc.set_cell(t, t.datasets[0], 0, 0, "101")
    monkeypatch.setattr(ZipArchive, "to_bytes", lambda *_: pytest.fail("assembled the entire bundle"))
    doc.save()
    assert doc.archive.entry("media/0.bin").compressed is media
    with zipfile.ZipFile(src) as z:
        assert all(z.read(f"media/{i}.bin") == payload for i in range(12))
    assert Document.open(str(src)).project.tables[0].datasets[0].subcolumns[0][0] == "101"


def test_perf08_background_open(window, tmp_path, monkeypatch):
    d = Document.new()
    d.add_table(xy(200))
    path = str(tmp_path / "source.prism")
    d.save(path)
    replied = check_worker(window, monkeypatch, documents, "open_document")
    window.open_path(path)
    assert replied.is_set() and window.isEnabled()
    assert window.doc.thread() == window.doc.undo.thread() == window.thread()
    before = window.doc
    with pytest.raises(FileNotFoundError):
        window.open_path(str(tmp_path / "missing.prism"))
    assert window.doc is before and not window._busy


@pytest.mark.full
def test_large_table_roundtrip(window, tmp_path):
    b = bb.BundleBuilder(full_ui=True)
    b.add_table(bb.TableSpec("Large", "column", "y_single",
                             [bb.DataSet(f"Signal {i}", [list(range(100_000))]) for i in range(10)]))
    dest = str(tmp_path / "large.prism")
    b.build().save(dest)
    window.open_path(dest)
    table = window.doc.project.tables[0]
    window.doc.set_cell(table, table.datasets[-1], 0, 99_999, "1234567")
    assert window.save()
    again = Document.open(dest).project.tables[0]
    assert again.n_rows == 100_000 and len(again.datasets) == 10
    assert again.datasets[-1].subcolumns[0][-2:] == ["99998", "1234567"]


@pytest.mark.full
def test_dense_layout_budget(window):
    d = Document.new()
    t = d.add_table(xy(1000))
    for i in range(63):
        d.add_native_graph(t, f"Plot {i}")
    d.add_layout(refs=[s for s, _ in d.graph_refs()], cols=8, width=1200, height=1000)
    window.set_document(d)
    start = time.monotonic()
    v = select(window, "nlayouts")
    assert len(v.page.items) == 64
    assert not v.grab().isNull()
    assert time.monotonic() - start < 15


def test_performance_manifest():
    rows = [r for r in manifest.load() if r["layer"] == "8"]
    ids = {r["finding"] for r in rows if r["scope"] == "quick"}
    assert {f"PERF-{i:02d}" for i in range(1, 9)} <= ids
    assert all(manifest.layer_of(r["permanent_id"]) == "8" for r in rows)


def test_scatter_slot_equivalence():
    from refract.render import qt

    # Equal heights, overlapping groups, a touching boundary and independent clusters.
    ys = [3, 1, 0, 0, 0, 9, 6, 6, 5]
    assert qt.spread(ys, 0) == [0.0] * len(ys)
    high = [round(-y / 0.12) for y in ys]
    for size in (1, 1.5, 2.5, 8):
        near = size * qt.SLOT_NEAR - 0.1  # overlapping: whole units of 1/600 inch
        slots = qt.spread(ys, size)
        order = sorted(range(len(ys)), key=high.__getitem__)
        for i in order:  # no two overlapping points in one slot
            assert all(slots[i] != slots[j] for j in order if j != i and abs(high[i] - high[j]) < near)
        while order:  # each cluster centred, its slots side by side
            group = [order.pop(0)]
            while order and high[order[0]] - high[group[-1]] < near:
                group.append(order.pop(0))
            used = sorted({slots[i] for i in group})
            assert used[0] == -used[-1] and all(b - a == 1 for a, b in itertools.pairwise(used))
    assert sorted(qt.spread([1.0] * 10_001, 1)) == list(range(-5000, 5001))


def test_ragged_csv_across_batches():
    from refract.formats.prism_reader import _columns

    data = b'1,2\n' * 2048 + b'3\n' * 2048 + b'4,5,"a\nb"\n'
    columns, count = _columns(data, None, 4098)
    assert count == 4097 and [len(c) for c in columns] == [4098] * 3
    assert columns[1] == ["2"] * 2048 + [""] * 2048 + ["5", ""]
    assert columns[2] == [""] * 4096 + ["a\nb", ""]


@pytest.mark.full
def test_batch_graph_ids(tmp_path, monkeypatch):
    from refract.formats import graph_transplant as gt
    from refract.formats.graph_copy import _graph_blobs, doc_maxima

    d = Document.new()
    t = d.add_table(xy(12))
    for k in range(24):
        d.add_native_graph(t, f"Series {k}")
    original = gt.transplant
    seen = []

    def compare(arc, seed, *args, ids, **kwargs):
        header = gt.B.get_json(arc, "document.json")
        expected = doc_maxima(_graph_blobs(arc, header) + [seed.blob])
        assert ids.including(seed.blob) == expected
        seen.append(ids)
        return original(arc, seed, *args, ids=ids, **kwargs)

    monkeypatch.setattr(gt, "transplant", compare)
    path = str(tmp_path / "batch.prism")
    d.save(path)
    assert len(seen) == 25 and all(i is seen[0] for i in seen)
    reopened = Document.open(path)
    assert len({g.fen for g in reopened.project.graphs}) == 25
    assert len(reopened.project.native_graphs) == 25
    assert reopened.save() == []


def test_sparse_edit_across_structure_and_save(tmp_path):
    d = Document.new()
    t = d.add_table(xy(20))
    ds = t.datasets[0]
    d.set_cell(t, ds, 0, 3, "456")
    d.set_excluded(t, [(ds, 0, 3)], True)
    d.insert_rows(t, 1, 2)
    assert ds.is_excluded(0, 5)
    path = str(tmp_path / "structure.prism")
    d.save(path)
    for _ in range(3):
        d.undo.undo()
    assert t.n_rows == 20 and ds.subcolumns[0][3] == "3" and not ds.is_excluded(0, 3)
    for _ in range(3):
        d.undo.redo()
    assert ds.is_excluded(0, 5) and ds.subcolumns[0][5] == "456"
    assert not d.modified and Document.open(path).project.tables[0].datasets[0].is_excluded(0, 5)
