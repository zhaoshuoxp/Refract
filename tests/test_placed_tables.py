"""Results tables placed on a graph: their values follow the data where it is certain which results they show."""

import os
import struct

import pytest

from refract.render import metafile as M
from refract.render import placed_tables as PT
from refract.stats.report import Page, Row, Table

SAMPLE = "corpus/auto/compare_samples/Column_scatter/resaved.prism"  # GraphPad's sample, two tables on its graph


def _rec(fn, d=b""):
    return struct.pack("<IH", 3 + (len(d) + 1) // 2, fn) + d + bytes(len(d) % 2)


def _out(x, y, text):
    raw = text.encode("cp1252")
    return _rec(M_OUT, struct.pack("<4h", y, x, len(raw), 0) + raw + bytes(len(raw) % 2) + struct.pack(f"<{len(raw)}h", *[50] * len(raw)))


M_OUT = PT.TEXT_OUT


def _drawing(heads, rows):
    """A table as Prism draws one: labels at the left, a column every 400 units."""
    body = _rec(0x020C, struct.pack("<2h", 1000, 2000))
    body += b"".join(_out(400 * (k + 1), 0, h) for k, h in enumerate(heads))
    for i, (label, cells) in enumerate(rows):
        body += _out(60, 108 * (i + 1), label)
        body += b"".join(_out(400 * (k + 1), 108 * (i + 1), c) for k, c in enumerate(cells))
    body += _rec(0)
    return struct.pack("<HHHIHIH", 1, 9, 0x300, 9 + len(body) // 2, 0, 50, 0) + body


def _pages(rows, columns=("A", "B")):
    return [Page("Results", [Table("T", list(columns), [Row(label, list(cells)) for label, cells in rows])])]


def _texts(data):
    return [c.text for c in PT._cells(data)]


OLD = [("SD", ["11.79", "12.81"]), ("SEM", ["3.930", "4.465"]), ("Mean", ["48.44", "85.29"])]
NEW = [("SD", ["151.2", "9.5"]), ("SEM", ["50.40", "4.465"]), ("Mean", ["98.44", "85.29"])]


def test_values_are_replaced_and_labels_stay():
    d = _drawing(["A", "B"], [("Std. Deviation", ["11.79", "12.81"]), ("Std. Error", ["3.930", "4.465"])])
    now = PT.updated(d, [([_pages(OLD)], lambda: _pages(NEW))])
    assert _texts(now) == ["A", "B", "Std. Deviation", "151.2", "9.5", "Std. Error", "50.40", "4.465"]
    assert struct.unpack_from("<I", now, 6)[0] * 2 == len(now)
    assert PT.updated(d, [([_pages(OLD)], lambda: _pages(OLD))]) == d  # nothing new: the same drawing


def test_a_table_in_another_order_of_columns():
    d = _drawing(["B", "A"], [("SD", ["12.81", "11.79"])])
    assert _texts(PT.updated(d, [([_pages(OLD)], lambda: _pages(NEW))]))[-2:] == ["9.5", "151.2"]


@pytest.mark.parametrize("rows", [
    [("SD", ["11.79", "12.82"])],  # another value
    [("SD", ["11.79", "12.81"]), ("P value", ["0.0123", ""])],  # a row of something else
])
def test_what_does_not_fit_is_not_guessed(rows):
    assert PT.updated(_drawing(["A", "B"], [(a, [c for c in b if c]) for a, b in rows]),
                      [([_pages(OLD)], lambda: _pages(NEW))]) is None


def test_two_analyses_with_the_same_values():
    d = _drawing(["A", "B"], [("SD", ["11.79", "12.81"])])
    same, other = ([_pages(OLD)], lambda: _pages(NEW)), ([_pages(OLD)], lambda: _pages(OLD))
    assert PT.updated(d, [same, same]) is not None
    assert PT.updated(d, [same, other]) is None


def test_small_numbers_need_the_words_of_their_label():
    counts = [("Number of values", ["9", "7"]), ("Outlier count", ["0", "0"])]
    now = [("Number of values", ["8", "7"]), ("Outlier count", ["1", "0"])]
    ok = _drawing(["A", "B"], [("# Y values analyzed", ["9", "7"]), ("Outliers", ["0", "0"])])
    assert _texts(PT.updated(ok, [([_pages(counts)], lambda: _pages(now))]))[3:5] == ["8", "7"]
    assert PT.updated(_drawing(["A", "B"], [("Something", ["0", "0"])]), [([_pages(counts)], lambda: _pages(now))]) is None


def test_a_result_that_is_gone():
    d = _drawing(["A", "B"], [("SD", ["11.79", "12.81"])])
    assert PT.updated(d, [([_pages(OLD)], lambda: _pages(NEW[1:]))]) is None
    assert PT.updated(d, [([_pages(OLD)], lambda: _pages(NEW, ("A", "C")))]) is None


def test_damaged_drawings():
    d = _drawing(["A", "B"], [("SD", ["11.79", "12.81"])])
    for k in range(0, len(d), 5):
        PT.updated(d[:k], [([_pages(OLD)], lambda: _pages(NEW))])
    assert list(M.records(d))


@pytest.mark.skipif(not os.path.exists(SAMPLE), reason="local sample")
def test_on_a_graph_through_edit_undo_and_save(tmp_path):
    from refract.render import qt
    from refract.ui.document import Document

    qt.ensure_app()

    def shown(d):
        return [_texts(a["data"]) for a in d.prism_graph(0).annotations if a.get("table")]

    d = Document.open(SAMPLE)
    before = shown(d)
    assert "11.79" in before[0] and len(before) == 2
    t = next(t for t in d.project.tables if not t.is_result)
    d.set_cells(t, [(t.datasets[0], 0, 0, "500")])
    after = shown(d)
    assert "151.2" in after[0] and after[1][4] != before[1][4] or "1" in after[1]
    d.save(str(tmp_path / "a.prism"))
    assert shown(d) == after and not d.last_report
    again = Document.open(str(tmp_path / "a.prism"))
    assert shown(again) == after
    d.undo.undo()
    assert shown(d) == before
