"""Work put off until the events at hand are done must not reach a view or window deleted in the meantime
(with PySide 6.8.0 that crashed the app: a view resized and then closed)."""

import re
from pathlib import Path

import pytest

UI = Path(__file__).resolve().parents[1] / "refract" / "ui"


def test_later_runs_once_and_not_for_a_deleted_owner():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QWidget

    from refract.render import qt
    from refract.ui import look

    app = qt.ensure_app()
    calls = []
    kept, gone = QWidget(), QWidget()
    look.later(kept, lambda: calls.append("kept"))
    look.later(gone, lambda: calls.append("gone"))
    assert calls == []
    gone.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    for _ in range(3):
        app.processEvents()
    assert calls == ["kept"]


def test_a_view_deleted_right_after_a_resize():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QCoreApplication, QEvent

    from refract.model import templates as T
    from refract.render import qt
    from refract.ui.document import Document
    from refract.ui.views import NativeGraphView

    app = qt.ensure_app()
    d = Document.new()
    d.new_graph_style = "default"
    d.add_table(T.make("column", "Data 1", sample=True))
    v = NativeGraphView(d, d.project.native_graphs[0])
    seen = []
    v.zoomChanged.connect(lambda: seen.append(1))
    v.show()
    v.resize(500, 400)
    app.processEvents()
    assert seen
    seen.clear()
    v.resize(640, 480)
    v.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    assert not seen


def test_no_view_uses_single_shot():
    """look.later instead: a timer that is deleted with its view."""
    for f in UI.glob("*.py"):
        if f.name in ("app.py", "collecting.py"):  # functions of the program, not of a window
            continue
        code = "\n".join(line for line in f.read_text(encoding="utf-8").splitlines() if '"""' not in line and "a deleted widget" not in line)
        assert not re.search(r"QTimer\.singleShot\(\d", code), f.name
