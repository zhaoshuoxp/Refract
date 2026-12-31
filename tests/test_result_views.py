"""Graphs of analysis results after an edit: the result sheets they plot are computed anew
(refract.stats.result_views, refract.render.result_tables; E-views). Each view was compared with
the sheet Prism stored; here with values worked out by hand or by another route."""

import math
import os

import numpy as np
import pytest
from scipy import stats

from refract.formats import analysis_writer as AW
from refract.formats import bundle_builder as BB
from refract.formats.prism_reader import read_archive
from refract.model.document import DataSet, DataTable
from refract.render.result_tables import Fresh, behind, input_table, sheets
from refract.stats import catalog
from refract.stats import inputs as INP
from refract.stats import result_views as RV


def _table(kind, cols, x=None, names="ABCDEF", fmt="y_single", replicates=1):
    n = max(len(c) for subs in cols for c in subs)
    sets = [DataSet(names[i], [["" if v is None else str(v) for v in c] + [""] * (n - len(c)) for c in subs],
                    uid=f"u{i}", fen=i) for i, subs in enumerate(cols)]
    return DataTable("T", kind, fmt, sets, n, replicates=replicates,
                     x=None if x is None else DataSet("X", [[str(v) for v in x]], role="X"))


def _view(cls, view, content, t, k=1):
    r = INP.run(cls, content, t)
    return RV.compute(cls, view, content, t, None, r, t.x is not None, k)


def _params(key, t=None, **values):
    c = catalog.by_key(key)
    return c.analysis_class, catalog.build(c, values, t, None)


def test_regression_line_and_its_band():
    x, y = [1, 2, 3, 4, 5], [2.1, 3.9, 6.2, 7.8, 10.1]
    t = _table("xy", [[y]], x)
    cls, content = _params("linear", t)
    out = _view(cls, "Line", content, t)
    fit = stats.linregress(x, y)
    assert out["x"][0] == 1 and out["x"][-1] == 5 and len(out["x"]) == 101
    assert out["sets"][0][1][0][0] == pytest.approx(fit.intercept + fit.slope)
    content = {**content, "graph": {**content["graph"], "regressionLineBands": {"type": "CONFIDENCE", "level": 95.0}}}
    half = _view(cls, "Line", content, t, k=3)["sets"][0][1][1]
    res = np.array(y) - fit.intercept - fit.slope * np.array(x)
    want = stats.t.ppf(0.975, 3) * math.sqrt((res @ res) / 3 * (1 / 5 + 4 / 10))  # at X = 1
    assert half[0] == pytest.approx(want)
    assert min(half) == pytest.approx(half[50])  # narrowest at the mean of X


def test_roc_curve_runs_from_corner_to_corner():
    t = _table("column", [[[1, 2, 3, 4]], [[3.5, 5, 6, 7]]])
    cls, content = _params("roc", t)
    out = _view(cls, "ROC curve", content, t)
    s = out["sets"][0][1][0]
    assert (out["x"][0], s[0]) == (100, 100) and (out["x"][-1], s[-1]) == (0, 0)


def test_qq_plot_places_each_value_in_its_own_row():
    v = [3.0, 1.0, 2.0]
    t = _table("column", [[v], [[10, 30]]])
    cls, content = _params("normality", t)
    out = _view(cls, "Normal QQ plot", content, t)
    assert out["x"] == [3, 1, 2, 10, 30]
    a, b = (s[1][0] for s in out["sets"])
    assert a[:3] == pytest.approx([2 + stats.norm.ppf(5 / 6), 2 + stats.norm.ppf(1 / 6), 2])
    assert a[3:] == [None, None] and b[:3] == [None] * 3


def test_ranks_over_all_values_with_ties():
    t = _table("column", [[[1, 2]], [[2, 5]]])
    out = RV._ranks({"experimentalDesign": "KRUSKAL_WALLIS_TEST"}, t, None, {}, 1)
    assert [s[1][0] for s in out["sets"]] == [[1.0, 2.5], [2.5, 4.0]]
    out = RV._ranks({"experimentalDesign": "FRIEDMAN_TEST"}, t, None, {}, 1)
    assert [s[1][0] for s in out["sets"]] == [[1.0, 1.0], [2.0, 2.0]]


def test_no_view_says_so():
    with pytest.raises(NotImplementedError, match="does not compute"):
        RV.compute("SURVIVAL", "Something", {}, None, None, {"status": {"error": "VALID"}}, False)
    with pytest.raises(NotImplementedError, match="INVALID_DATA"):
        RV.compute("SURVIVAL", "Something", {}, None, None, {"status": {"error": "INVALID_DATA"}}, False)


# ------------------------------------------------------- in a document
def _bundle():
    """A table, its transform (Y * 2), and a line fitted to the transformed values."""
    arc = BB.BundleBuilder().build()
    spec = {"kind": "xy", "data_format": "y_single"}
    x = [float(i) for i in range(6)]

    def table(title, ys, xs=x):
        return BB.insert_table(arc, BB.TableSpec(title=title, x_values=list(xs),
                                                 datasets=[BB.DataSet("Dose", [list(ys)])], **spec))

    data = table("Data 1", [1, 3, 5, 7, 9, 11])
    out = {"data": data}
    c = catalog.by_key("transform")
    calc = catalog.build(c, {}, None, None)
    calc["calc"]["standardFunction"]["yTransform"] = {"enabled": True, "function": "Y*K", "kSameForAll": True, "k": 2.0}
    out["transform"] = AW.add_analysis(arc, "TRNSFORM", calc, data)
    out["doubled"] = table("Transform of Data 1", [2, 6, 10, 14, 18, 22])
    _result(arc, out["transform"], out["doubled"], "Transformed data")
    line = _params("linear")[1]
    out["fit"] = AW.add_analysis(arc, "SIMPLE_LINEAR_REGRESSION", line, out["doubled"])
    grid = np.linspace(0, 5, 101).tolist()
    out["line"] = table("Fit:Line", [4 * v + 2 for v in grid], grid)
    _result(arc, out["fit"], out["line"], "Line")
    return arc, out


def _result(arc, analysis, sheet, title):
    view = BB.new_uid()
    AW.B.put_json(arc, f"analyses/{analysis}/result_sheets/{view}.json", {"uid": view, "dataSheet": sheet})
    AW.B.edit_json(arc, f"analyses/{analysis}/sheet.json",
                   lambda s: s["resultSheets"].append({"uid": view, "title": title}))


def _project(arc, ids):
    p = read_archive(arc)
    p.tables = [t for t in p.tables if t.sheet_uid == ids["data"]]  # result sheets are no data tables
    return p


def test_chained_results_follow_the_data():
    arc, ids = _bundle()
    p = _project(arc, ids)
    assert {s.title for s in sheets(arc).values()} == {"Transformed data", "Line"}
    assert [a.uid for a in behind(p, arc, ids["line"])] == [ids["fit"], ids["transform"]]
    assert input_table(p, arc, ids["line"]) is p.tables[0]
    before = Fresh(p, arc).table(ids["line"])
    assert before.datasets[0].subcolumns[0][-1] == repr(22.0)
    p.tables[0].datasets[0].subcolumns[0][:] = ["10", "20", "30", "40", "50", "60"]
    after = Fresh(p, arc).table(ids["line"])
    assert [float(after.datasets[0].subcolumns[0][k]) for k in (0, -1)] == pytest.approx([20, 120])
    assert after.datasets[0].uid == before.datasets[0].uid  # what the graph's plots name


def test_a_changed_archive_is_read_again():
    arc, ids = _bundle()
    assert len(sheets(arc)) == 2
    _result(arc, ids["fit"], ids["doubled"], "Other")
    assert "Other" in {s.title for s in sheets(arc).values()}


def test_an_edit_makes_chained_results_stale_when_saved():
    arc, ids = _bundle()
    for uid in (ids["transform"], ids["fit"]):
        AW.B.put_json(arc, f"analyses/{uid}/results.json", {"@class": "AnalysisResults", "content": {"a": 1}})
    stale, _touched = AW.empty_stale(arc, [ids["transform"]])
    assert stale == {ids["transform"], ids["fit"]}  # the fit reads the transform's data sheet
    assert "content" not in AW.B.get_json(arc, f"analyses/{ids['fit']}/results.json")


# ------------------------------------------------- against Prism (local)
CORPUS = os.path.join(os.path.dirname(__file__), "..", "corpus", "manual")
SAME = {"ROC curve", "Proportion of variance", "Actual vs Predicted plot", "Residual plot", "Parameter covariance",
        "Predicted vs Observed", "Line", "Pearson r", "X Y coordinates", "Pruned data"}


@pytest.mark.parametrize("name", ["batch2_samples", "batch3_samples", "analysis_reference_tables"])
def test_views_equal_prisms(name):
    path = os.path.join(CORPUS, f"{name}.prism")
    if not os.path.exists(path):
        pytest.skip("local corpus file not present")
    from refract.formats.prism_reader import read_prism, read_table
    from refract.formats.zipio import ZipArchive

    with open(path, "rb") as f:
        data = f.read()
    p, arc = read_prism(data), ZipArchive.from_bytes(data)
    fresh, seen = Fresh(p, arc), 0
    for uid, s in sheets(arc).items():
        stored = read_table(arc, uid, [])
        if s.title not in SAME or stored.data_format == "text" or not any(c for d in stored.datasets for q in d.subcolumns
                                                                          for c in q):
            continue
        try:
            ours = fresh.table(uid)
        except NotImplementedError:
            continue
        if len(ours.datasets[0].subcolumns[0]) != len(stored.datasets[0].subcolumns[0]) and s.title == "Line":
            continue  # a Deming line is drawn through more points
        for a, b in zip(stored.datasets, ours.datasets, strict=True):
            pairs = [(float(u), float(v)) for u, v in zip(a.subcolumns[0], b.subcolumns[0], strict=False) if u and v]
            assert pairs and [v for _, v in pairs] == pytest.approx([u for u, _ in pairs], rel=1e-6, abs=1e-9)
        seen += 1
    assert seen


@pytest.mark.parametrize("name", ["Confidence_bands", "Dose-response_curves",
                                  "MV-_Simple_survival_(Kaplan-Meier)_analysis"])
def test_the_windows_graph_follows_the_data(name):
    """The graph of a result in the window: another curve after an edit, the first one after Undo."""
    pytest.importorskip("PySide6")
    path = os.path.join(CORPUS, "..", "auto", "compare_samples", name, "resaved.prism")
    if not os.path.exists(path):
        pytest.skip("Prism sample not present")
    from refract.render import from_prism, qt
    from refract.ui.document import Document
    from refract.ui.main_window import MainWindow

    qt.ensure_app()
    w = MainWindow(Document.open(path))
    p = w.doc.project
    i = next(i for i in range(len(p.graphs)) if from_prism.source_analyses(p, i, w.doc.archive))
    w.show_sheet(("graphs", i))

    def drawn():
        w.show_sheet(("tables", next(k for k, t in enumerate(p.tables) if not t.is_result)))
        w.show_sheet(("graphs", i))  # an out-of-date view is drawn again when shown
        g = w.current_view().graph
        assert g is not None
        return [[c for x, y in zip(s.xs, s.ys, strict=True) if y is not None for c in (x, y)] for s in g.series]

    before = drawn()
    t = p.tables[from_prism.source_tables(p, i, w.doc.archive)[0] if isinstance(
        from_prism.source_tables(p, i, w.doc.archive)[0], int) else 0]
    ds = next((d for d in t.datasets if d.title == "Time (days)"), t.datasets[0])  # (the first: a mouse's number)
    r = next(r for r, v in enumerate(ds.subcolumns[0]) if v not in ("", None))
    w.doc.set_cell(t, ds, 0, r, str(3 * float(ds.subcolumns[0][r]) + 7))
    after = drawn()
    assert len(after) == len(before) and after != before
    w.doc.undo.undo()
    again = drawn()  # (computed here now, not Prism's stored results: equal to rounding)
    assert len(again) == len(before)
    for a, b in zip(again, before, strict=True):
        assert a == pytest.approx(b, rel=1e-5, abs=1e-6)
    w.doc.undo.setClean()
    w.close()


def test_survival_graphs_as_prism_draws_them():
    """Drawn as staircases from the first opening on, also from a Multiple variables table, with
    the stored line width and shaded confidence limits; no legend where the curves are named beside them."""
    from refract.formats import open_document
    from refract.formats.zipio import ZipArchive
    from refract.render import from_prism

    base = os.path.join(CORPUS, "..", "auto", "compare_samples")
    paths = [os.path.join(base, n, "resaved.prism")
             for n in ("MV-_Simple_survival_(Kaplan-Meier)_analysis", "Insert_a_picture")]
    if not all(map(os.path.exists, paths)):
        pytest.skip("Prism sample not present")
    mv, named = (from_prism.graph(open_document(f), 0, ZipArchive.open(f)) for f in paths)
    assert [s.kind for s in mv.series] == ["steps"] * 3 and mv.legend
    for s in mv.series:
        assert s.step_width == pytest.approx(0.72) and s.band["fill"][3] == 38
        assert len(s.band["xs"]) == len(s.band["lo"]) == len(s.band["hi"]) and s.band["xs"][-1] == max(s.xs)
        assert all(0 <= a < b <= 100 for a, b in zip(s.band["lo"], s.band["hi"], strict=True))
    assert [s.kind for s in named.series] == ["steps"] * 2 and not named.legend
    assert all(s.step_width == pytest.approx(2.16) and s.band is None for s in named.series)
