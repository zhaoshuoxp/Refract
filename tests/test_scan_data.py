"""What the scan before 0.9 found in the statistics, in saving, and in the window."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from refract.formats import sheet_marks as SM
from refract.formats.zipio import ZipArchive
from refract.model import templates as T
from refract.model.document import to_number
from refract.render import graph_types as GT
from refract.render import links, qt
from refract.stats import catalog as C
from refract.ui.document import Document

CORPUS = Path(__file__).parent.parent / "corpus"
RED = (255, 0, 0)


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    return qt.ensure_app()


def near(color, want=RED):
    return color is not None and all(abs(a - b) <= 70 for a, b in zip(color[:3], want, strict=True))


def prism_part(fp):
    """The file without what only Refract reads."""
    arc = ZipArchive.open(fp)
    for name in [n for n in arc.names() if n.startswith("x-refract/")]:
        arc.remove(name)
    fp.write_bytes(arc.to_bytes())
    return Document.open(fp)


def made(kind, style="", fmt=None, table=None):
    d = Document.new()
    d.new_graph_style = "default"
    d.add_table(table or T.make(kind, "Data", sample=True))
    ng = d.project.native_graphs[0]
    if style:
        d.set_native_options(ng, style=style, format=fmt or {})
    return d, ng


# ------------------------------------------------------------------ statistics
def counts(values, **options):
    d, _ng = made("parts_of_whole")
    t = d.project.tables[0]
    d.set_cells(t, [(t.datasets[0], 0, r, v) for r, v in enumerate((*values, *[""] * 4)[:4])])
    return d, t, d.add_analysis(t, C.by_key("observed_expected"), options, [0])


def outcomes(d, a):
    return [(o["value"]["observedCount"], o["value"]["expectedCount"]) for o in d.results(a)["outcomes"].values()]


def test_binomial_test_with_a_blank_first_row():
    d, _t, a = counts(["", "30", "50"], expected="50,50", **{"as": "PERCENTAGES", "test": "BINOMIAL_TEST"})
    r = d.results(a)
    assert "outcomes" in r and all("ciOfObserved" in o["value"] for o in r["outcomes"].values()), r


@pytest.mark.parametrize("how", ["delete", "insert"])
def test_expected_values_go_with_their_rows(how):
    d, t, a = counts(["10", "20", "50", "20"], expected="10,20,50,20", **{"as": "COUNTS"})
    if how == "delete":
        d.delete_rows(t, {1})
        want = [(10, 10), (50, 50), (20, 20)]
    else:
        d.insert_rows(t, 0, 1)
        want = [(10, 10), (20, 20), (50, 50), (20, 20)]
    assert outcomes(d, a) == want
    d.undo.undo()
    assert outcomes(d, a) == [(10, 10), (20, 20), (50, 50), (20, 20)]


def test_a_linked_p_value_that_is_gone_is_not_shown_any_more():
    d, _ng = made("column")
    t = d.project.tables[0]
    a = d.add_analysis(t, C.by_key("t_test"), {"design": "WILCOXON_TEST"}, [0, 1])
    pages = links.pages(a, d.results)
    p, k, r = next((p, k, r) for p, x in enumerate(pages) for k, tb in enumerate(x.tables)
                   for r, row in enumerate(tb.rows) if row.label == "P value")
    link = links.to_cell(d.project, a, d.results, p, k, r, 0)
    fmt = {"notes": [{"text": links.value(link, d.project, t, d.results), "link": link}]}
    d.set_cells(t, [(t.datasets[1], 0, r, t.datasets[0].subcolumns[0][r]) for r in range(6)])
    assert links.resolved(fmt, d.project, t, d.results)["notes"][0]["text"].endswith(links.NONE)


def test_the_integral_of_an_empty_data_set():
    d, _ng = made("xy")
    t = d.project.tables[0]
    d.set_cells(t, [(t.datasets[1], s, r, "") for s in range(len(t.datasets[1].subcolumns)) for r in range(t.n_rows)])
    a = d.add_analysis(t, C.by_key("smooth"), {"what": "INTEGRAL", "smooth": False}, None)
    assert d.results(a).get("status") != "error"


# ------------------------------------------------------------------ dates
def dated(cells, units=None):
    t = T.make("xy", "Days", sample=True)
    t.x.format = "date"
    t.x.raw = None
    t.x.subcolumns = [[*cells, *[""] * t.n_rows][:t.n_rows]]
    if units:
        t.x.clock = {"units": units}
    return t


def test_fractions_of_a_second_are_saved(tmp_path):
    t = dated(["1-Jan-2026 09:00:00.25", "1-Jan-2026 09:00:00.75", "1-Jan-2026 09:00:01.5"], "Seconds")
    d, _ng = made("xy", table=t)
    before = t.x_values()[:3]
    assert before[2] - before[0] == pytest.approx(1.25)
    d.save(tmp_path / "f.prism")
    assert Document.open(tmp_path / "f.prism").project.tables[0].x_values()[:3] == pytest.approx(before)


def test_units_prism_loses_are_put_back(tmp_path):
    fp = tmp_path / "f.prism"
    d, _ng = made("xy", table=dated([f"2026-01-{k:02d}" for k in (1, 5, 9, 14, 20, 28)]))
    d.add_analysis(d.project.tables[0], C.by_key("linear"), {}, None)
    want = d.project.tables[0].x_values()[:6]
    d.save(fp)
    arc = ZipArchive.open(fp)
    assert arc.has(SM.CLOCKS)
    name = f"data/sets/{d.project.tables[0].x.uid}.json"
    j = json.loads(arc.read(name))
    j["dateTimeConversion"]["units"] = SM.LOST_UNITS  # what Prism 11.1 writes
    arc.put(name, json.dumps(j).encode())
    fp.write_bytes(arc.to_bytes())
    e = Document.open(fp)
    assert e.project.tables[0].x_values()[:6] == pytest.approx(want)
    e.save(fp)
    assert json.loads(ZipArchive.open(fp).read(name))["dateTimeConversion"]["units"] == "Days"


def test_an_unusable_date_range_does_not_stop_a_save(tmp_path):
    d, ng = made("xy", table=dated([f"2026-01-{k:02d}" for k in (1, 5, 9, 14, 20, 28)]))
    d.set_native_options(ng, format={"x": {"min": 0, "max": 1e12}})
    d.save(tmp_path / "f.prism")
    assert Document.open(tmp_path / "f.prism").project.native_graphs[0].format["x"]["max"] == 1e12


# ------------------------------------------------------------------ colours in Prism's own graph
@pytest.mark.parametrize("style", ["grp_stacked", "grp_rep_lines", "col_means_line", "grp_means_h", "xy_bars"])
def test_a_colour_goes_to_its_own_data_set(tmp_path, style):
    d, ng = made(GT.BY_KEY[style].family, style)
    own = d.native_graph(ng)
    k = next(i for i, s in enumerate(own.series) if s.title)
    d.set_native_options(ng, format={"sets": {str(k): {"fill": "#ff0000", "color": "#ff0000"}}})
    d.save(tmp_path / "f.prism")
    g = prism_part(tmp_path / "f.prism").prism_graph(0)
    red = {s.title for s in g.series if s.title and (near(s.fill) or near(s.color) or near(s.point_color))}
    assert red == {own.series[k].title}


def test_a_width_chosen_for_bars_makes_no_border_on_symbols(tmp_path):
    d, ng = made("column", "col_scatter", {"sets": {"0": {"border_width": 2.0}}})
    assert d.native_graph(ng).series[0].symbol_border is None
    d.save(tmp_path / "f.prism")
    assert prism_part(tmp_path / "f.prism").prism_graph(0).series[0].symbol_border is None


# ------------------------------------------------------------------ saving a Prism file again (local samples)
def sample(name):
    fp = CORPUS / "auto" / "compare_samples" / name / "resaved.prism"
    if not fp.exists():
        pytest.skip("local sample")
    d = Document.open(fp)
    d.path = None
    return d


@pytest.mark.parametrize("name, index", [("Insert_a_picture", 0), ("Dose-response_curves", 1)])
def test_an_undone_edit_is_not_out_of_date_after_the_next_save(tmp_path, name, index):
    d = sample(name)
    before = qt.resolve_axes(d.prism_graph(index))
    t = next(t for t in d.project.tables if not t.is_result)
    ds = t.datasets[0]
    r = next(r for r, v in enumerate(ds.subcolumns[0]) if to_number(v) is not None)
    d.set_cells(t, [(ds, 0, r, "0" if ds.subcolumns[0][r] == "1" else "1")])
    d.save(tmp_path / "f.prism")
    d.undo.undo()
    d.save(tmp_path / "f.prism")
    assert qt.resolve_axes(d.prism_graph(index)) == before
    assert qt.resolve_axes(Document.open(tmp_path / "f.prism").prism_graph(index)) == before


def test_a_graph_that_cannot_be_drawn_does_not_stop_a_save(tmp_path):
    d = sample("Bland-Altman_plot")
    t = next(t for t in d.project.tables if not t.is_result)
    d.set_prism_format(0, {"title": "Mine"})
    d.delete_datasets(t, [t.datasets[0]])
    d.save(tmp_path / "f.prism")
    assert any("kept for Refract only" in x for x in d.last_report)


def test_diff_names_the_file_it_cannot_read(tmp_path, capsys):
    from refract import cli

    d, _ng = made("xy")
    d.save(tmp_path / "good.prism")
    (tmp_path / "bad.prism").write_bytes(b"nothing")
    assert cli.main(["diff", str(tmp_path / "good.prism"), str(tmp_path / "bad.prism")])
    out = capsys.readouterr()
    assert "bad.prism: cannot be read" in out.out + out.err


# ------------------------------------------------------------------ the window
@pytest.fixture
def window():
    from refract.ui.main_window import MainWindow

    w = MainWindow()
    yield w
    if w.doc is not None:
        w.doc.undo.setClean()
        w.doc.edited = set()
    w.close()


def graph_view(w, style, kind="xy"):
    d, ng = made(kind, style)
    w.set_document(d)
    w.show()
    w.show_sheet(("ngraphs", 0))
    return ng, w.current_view()


def test_symbol_border_choices_always_show(window):
    ng, v = graph_view(window, "xy_points")
    v.change_object("set.0", {"border_width": 2.0})
    assert ng.format["sets"]["0"] == {"border_width": 2.0, "border": "#000000"}
    v = window.current_view()
    v.change_object("set.0", {"border_width": 0})
    window.current_view().change_object("set.0", {"border": "#ff0000"})
    s = window.current_view().graph.series[0]
    assert near(s.symbol_border) and s.symbol_border_width > 0


def test_one_border_row_for_an_area_graph(window):
    _ng, v = graph_view(window, "xy_area")
    v.canvas.select("set.0")
    names = [c.objectName() for c in v.panel.findChildren(object) if c.objectName() == "panel_border_width"]
    assert len(names) <= 1


def test_the_focus_comes_back_after_a_file_job(window):
    from refract.ui.file_job import run_file_job

    _ng, v = graph_view(window, "xy_points")
    v.canvas.setFocus()
    had = window.focusWidget()
    assert had is not None and run_file_job(window, "Saving", lambda: 5) == 5
    assert window.focusWidget() is had


def test_nothing_is_collected_on_the_thread_of_a_file_job(window):
    """A collection there took apart dialogs Qt had deleted: the app crashed while it saved."""
    import gc
    import threading

    from refract.ui import collecting
    from refract.ui.file_job import run_file_job

    seen, limits = [], gc.get_threshold()

    def note(phase, _info):
        seen.append(threading.current_thread() is threading.main_thread())

    def work():
        return len([[] for _ in range(5000)])

    gc.callbacks.append(note)
    gc.set_threshold(50, 2, 2)
    try:
        for _ in range(3):
            assert run_file_job(window, "Saving", work) == 5000
        assert gc.isenabled() and collecting._held == 0
        t = threading.Thread(target=work)
        collecting.hold()
        t.start()
        t.join()
        collecting.release_after(t)
        assert gc.isenabled() and collecting._held == 0
    finally:
        gc.set_threshold(*limits)
        gc.callbacks.remove(note)
    assert all(seen)
