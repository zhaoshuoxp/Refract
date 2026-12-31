"""Formatting of a file's graphs beyond what Prism's graph holds is there again on opening (x-refract/formats.json),
and a changed axis length keeps the titles centred (refract.formats.graph_patch)."""

import os
import shutil

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from refract.formats import own_formats as OF
from refract.formats.zipio import ZipArchive
from refract.render import qt
from refract.ui.document import Document

FILE = os.path.join(os.path.dirname(__file__), "..", "corpus", "auto", "typeref", "type_reference", "input.prism")
pytestmark = pytest.mark.skipif(not os.path.exists(FILE), reason="local sample")
UPRIGHT, SIDEWAYS = 0, 8


@pytest.fixture
def doc(tmp_path):
    qt.ensure_app()
    path = str(tmp_path / "g.prism")
    shutil.copy(FILE, path)
    return Document.open(path)


def test_formatting_prism_cannot_hold_comes_back(doc, tmp_path):
    fmt = {"texts": {"title": {"dx": 12.0, "align": "right", "color": "#cc0000"}},
           "notes": [{"text": "a\nb", "x": 5.0, "y": 6.0, "angle": 90.0, "spacing": 2.0}], "locked": ["note.0"]}
    before = ZipArchive.open(FILE).read(f"graphs/{doc.project.graphs[UPRIGHT].uid}/data.bin")
    doc.set_prism_format(UPRIGHT, fmt)
    out = str(tmp_path / "out.prism")
    doc.save(out)
    again = Document.open(out)
    assert again.prism_format(UPRIGHT) == fmt and not again.modified
    assert again.save(str(tmp_path / "same.prism")) is not None
    assert ZipArchive.open(str(tmp_path / "same.prism")).read(OF.ENTRY) == ZipArchive.open(out).read(OF.ENTRY)
    again.set_prism_format(UPRIGHT, {})  # all of it taken back: Prism's own bytes, and nothing kept
    again.save(out)
    arc = ZipArchive.open(out)
    assert arc.read(f"graphs/{doc.project.graphs[UPRIGHT].uid}/data.bin") == before and not arc.has(OF.ENTRY)


def test_a_graph_saved_by_prism_is_shown_as_prism_has_it(doc, tmp_path):
    doc.set_prism_format(UPRIGHT, {"locked": ["title"], "texts": {"title": {"dx": 3.0}}})
    out = str(tmp_path / "out.prism")
    doc.save(out)
    arc = ZipArchive.open(out)
    name = f"graphs/{doc.project.graphs[UPRIGHT].uid}/data.bin"
    arc.put(name, ZipArchive.open(FILE).read(f"graphs/{doc.project.graphs[1].uid}/data.bin"))  # another program's save
    with open(out, "wb") as f:
        f.write(arc.to_bytes())
    assert Document.open(out).prism_format(UPRIGHT) == {}


@pytest.mark.parametrize("i", [UPRIGHT, SIDEWAYS])
def test_titles_stay_centred_when_the_size_changes(doc, tmp_path, i):
    def places(d):
        g = d.prism_graph(i)
        lay = qt.layout(g)
        left, top, right, bottom = lay.plot
        boxes = {t.id: t.rect for t in qt.text_items(g, lay) if t.id in ("title", "x.title", "y.title")}
        return (right - left, bottom - top), boxes["title"], left

    (w, h), _box, _left = places(doc)
    a, b = (h, w) if i == SIDEWAYS else (w, h)
    doc.set_prism_format(i, {"width": a * 1.5 / 72, "height": b * 2 / 72})
    for d in (doc, None):
        if d is None:
            doc.save(str(tmp_path / "s.prism"))
            d = Document.open(str(tmp_path / "s.prism"))
            assert set(d.prism_format(i)) == {"width", "height"}  # kept, though Prism's graph has it all
        size, box, left = places(d)
        assert size == pytest.approx((w * 2, h * 1.5) if i == SIDEWAYS else (w * 1.5, h * 2), rel=0.01)
        assert (box[0] + box[2]) / 2 == pytest.approx(left + size[0] / 2, abs=1.0)
