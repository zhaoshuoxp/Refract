"""Follow-ups to the second external review: report headings, parameter errors in the window, and the
small-sample diagnostics that Prism marks as not computable."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, inputs, report


def _table(*cols, kind="multivariable"):
    return DataTable("T", kind, "y_single", [DataSet(chr(65 + i), [[str(v) for v in c]]) for i, c in enumerate(cols)],
                     len(cols[0]))


def _run(t, key, **opts):
    c = catalog.by_key(key)
    return inputs.run(c.analysis_class, catalog.build(c, opts, t, None), t, None)


def _headings(out):
    return [line.split("\t")[0].strip() for line in report.text(report.build(out)).splitlines()]


def test_regression_fits_are_not_called_clusters():
    heads = _headings(_run(_table([1, 4, 4, 9, 9, 11, 14, 13, 17, 20], list(range(10))), "mv_linear", y=0))
    assert "Models" in heads and "Number of clusters" not in heads


def test_kmeans_models_keep_their_heading():
    t = _table([1, 2, 8, 9, 1.5, 8.5, 2.2, 7.9], [1, 2, 8, 9, 1, 9, 1.4, 8.2])
    assert "Number of clusters" in _headings(_run(t, "kmeans"))


def test_residual_normality_needs_enough_points():
    out = _run(_table([2, 5, 1, 2], [0, 1, 2, 3]), "mv_linear", y=0)
    tests = out["models"]["Model 1"].get("normalityTests", {})
    for name in ("dAgostinoPearsonTest", "andersonDarlingTest", "kolmogorovSmirnovTest"):
        if name in tests:
            assert tests[name] == {"status": "TOO_FEW_POINTS"}


def test_hosmer_lemeshow_with_one_group_is_invalid():
    import numpy as np

    from refract.stats.multiple_regression import hosmer_lemeshow

    chi, _ = hosmer_lemeshow(np.array([1 / 3] * 3), np.array([0.0, 1.0, 0.0]))
    assert chi is None


def test_bad_expected_values_are_reported_not_raised(monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    from refract.render.qt import ensure_app
    from refract.ui import main_window as MW
    from refract.ui.document import Document

    ensure_app()
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: shown.append(a[2]))
    w = MW.MainWindow(Document.new())
    t = w.doc.add_table(_table([10, 90], kind="column"), with_graph=False)

    class Accept:
        def __init__(self, choice, table, sets, parent=None):
            self.choice = choice

        def exec(self):
            return True

        def values(self):
            return {"expected": "10,abc"}

    class Pick:
        def __init__(self, *a, **k):
            pass

        def exec(self):
            return True

        def choice(self):
            return catalog.by_key("observed_expected")

        def selected_sets(self):
            return [0]

    monkeypatch.setattr(MW, "AnalyzeDialog", Pick)
    monkeypatch.setattr(MW, "ParametersDialog", Accept)
    monkeypatch.setattr(w, "_analyzed_table", lambda: t)
    n = len(w.doc.project.analyses)
    w.analyze_dialog()
    assert shown and len(w.doc.project.analyses) == n
