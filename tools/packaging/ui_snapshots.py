"""Screenshots of the desktop app on the system it runs on, to compare the
look across platforms (CI uploads them from the Windows build):

  python tools/packaging/ui_snapshots.py OUT_DIR [--theme light|dark]

Uses the real platform plugin (not offscreen), so fonts, style and scaling are
the system's own. Writes start.png, then one PNG per sheet of a sample project
(generated tables only), the Format panel of a data set, three graphs at 300 dpi
and the New Data Table dialog.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--theme", choices=("light", "dark"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.theme:
        os.environ["REFRACT_THEME"] = args.theme
    os.environ["REFRACT_SETTINGS"] = os.path.join(tempfile.mkdtemp(), "refract.ini")

    from refract import about
    from refract.render import qt

    qt.prepare_qt()
    from refract.model import templates as T
    from refract.stats import catalog
    from refract.ui import look
    from refract.ui.app import _application_class
    from refract.ui.document import Document
    from refract.ui.main_window import MainWindow

    app = _application_class()([sys.argv[0]])
    app.setApplicationName(about.APP_NAME)
    look.setup_platform(app)
    app.setWindowIcon(look.app_icon())
    if args.theme == "dark" and not look.MAC:
        from PySide6.QtCore import Qt

        app.styleHints().setColorScheme(Qt.ColorScheme.Dark)

    def settle():
        for _ in range(5):
            app.processEvents()

    def shot(w, name):
        settle()
        w.grab().save(os.path.join(args.out, name))
        print("wrote", name, flush=True)

    w = MainWindow()
    w.new_graph_style = "default"  # no graph type wizard on first view
    w.show()
    shot(w, "start.png")

    doc = Document.new()
    for k in T.KINDS:
        doc.add_table(T.make(k.key, f"Sample {k.label}", sample=True))
    tables = {t.kind: t for t in doc.project.tables}
    for kind, key in (("column", "one_way"), ("grouped", "two_way"), ("xy", "linear")):
        choice = catalog.by_key(key)
        doc.add_analysis(tables[kind], choice, catalog.initial(choice))
    w.set_document(doc)
    for i, item in enumerate(w.sheet_items()):
        w.nav.setCurrentItem(item)
        name = "".join(c if c.isalnum() else "_" for c in item.text(0))[:40]
        shot(w, f"sheet_{i:02d}_{name}.png")

    grouped = next(i for i, ng in enumerate(doc.project.native_graphs) if ng.table.kind == "grouped")
    w.show_sheet(("ngraphs", grouped))
    w.current_view().canvas.select("set.0")  # the Format panel with the most fields
    shot(w, "format_panel.png")

    from refract.render import native

    for i, ng in enumerate(doc.project.native_graphs[:3]):  # the drawing itself, at print resolution
        g = native.graph(doc.project, ng, doc.results, doc.source_of)
        qt.to_png(g, os.path.join(args.out, f"graph_{i + 1}_300dpi.png"), dpi=300)
        print(f"wrote graph_{i + 1}_300dpi.png", flush=True)

    from refract.ui.new_table import NewTableDialog

    try:
        d = NewTableDialog(parent=w)
        d.show()
        shot(d, "new_table_dialog.png")
        d.close()
    except TypeError as e:  # constructor changed: skip this one
        print("skipped new table dialog:", e)
    return 0  # no close(): it would ask to save the sample project


if __name__ == "__main__":
    raise SystemExit(main())
