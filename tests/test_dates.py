"""Dates and elapsed times as X values (E-dates in docs/format/findings.md): read, shown, typed, written,
and as a graph's axis."""

import datetime as dt
import struct

import pytest
from test_prism_marks import XY, _axis, _Chunk, _draw, _plot, _xy
from test_pzfx_save import DOC

from refract.formats import open_document
from refract.formats.pzfx_reader import read_pzfx
from refract.formats.zipio import ZipArchive
from refract.model import dates
from refract.model.document import DataSet
from refract.render import from_prism, qt

DATES = ["2013-04-02 00:00:00", "2013-04-12 00:00:00", "2013-05-02 00:00:00"]
ZERO = "2013-03-26 00:00:00"


@pytest.mark.parametrize("text", ["13-Jul-2013", "13 Jul 2013", "Jul 13, 2013", "July 13, 2013", "7/13/2013", "7/13/13",
                                  "13/7/2013", "2013-07-13", "2013-07-13 00:00:00", "2013年7月13日"])
def test_ways_to_write_a_date(text):
    assert dates.parse_date(text) == dt.datetime(2013, 7, 13)


@pytest.mark.parametrize("text", ["", "12", "1.5", "2013-02-30", "13-Foo-2013", "9:00"])
def test_what_is_no_date(text):
    assert dates.parse_date(text) is None


def test_elapsed_times():
    assert dates.parse_elapsed("0:30:00.000") == 1800 and dates.parse_elapsed("-1:30") == -5400
    assert dates.parse_elapsed("12") is None and dates.parse_elapsed("1-Jan-2013") is None
    assert [dates.elapsed_text(5400.25, k) for k in (1, 2, 3, 4)] == ["1", "1:30", "1:30:00", "1:30:00.250"]  # cut off, as Prism
    assert dates.elapsed_text(-60) == "-0:01" and dates.elapsed_text(-0.1, 3) == "0:00:00"


def test_every_date_format():
    d = dt.datetime(2014, 1, 11)
    assert [f(d) for f in dates.DATE_FORMATS] == [
        "11-Jan-2014", "11 Jan 2014", "Jan 11, 2014", "1/14", "1/2014", "1/11/2014", "1/11/14", "Jan", "January", "2014",
        "11-Jan", "Jan 11", "January 11", "11/1/2014", "11/1/14"]


def test_numbers_of_a_column():
    t = _xy(x=[list(DATES)])
    t.x.format = "date"
    assert t.x_values() == [0.0, 10.0, 30.0]  # days from the first
    t.x.raw = {"dateTimeConversion": {"units": "Weeks", "zeroDate": "2013-03-26 00:00:00"}}
    assert t.x_values() == pytest.approx([1.0, 17 / 7, 37 / 7])
    t.x = DataSet("x", [["9:00:00", "12:00:00", ""]], "X", format="timeSpan")
    t.x.raw = {"dateTimeConversion": {"units": "Hours"}}
    assert t.x_values() == [9.0, 12.0, None]


def test_start_and_end_dates_are_the_time_between():
    t = _xy(x=[list(DATES), ["2013-04-03 00:00:00", "2013-04-15 00:00:00", ""]])
    t.x.format = "date_se"
    assert t.x_values() == [1.0, 3.0, None]


# ---------------------------------------------------------------- .pzfx
def _dated(cells, numbers, kind="date"):
    """The .pzfx of test_pzfx_save with dates or times as the X values of its XY table."""
    def column(name, values):
        return (f'<{name} Width="81" Subcolumns="1" Decimals="1">\r\n<Title>Dose</Title>\r\n<Subcolumn>\r\n'
                + "".join(f"<d>{v}</d>\r\n" for v in values) + f"</Subcolumn>\r\n</{name}>\r\n")

    doc = DOC.decode()
    a, b = doc.index('<XColumn Width="81"'), doc.index("</XColumn>") + len("</XColumn>\r\n")
    doc = doc[:a] + column("XColumn", numbers) + column("XAdvancedColumn", cells) + doc[b:]
    return doc.replace('XFormat="numbers"', f'XFormat="{kind}"').encode()


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    import os

    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    return qt.ensure_app()


def _open(tmp_path, data):
    from refract.ui.document import Document

    path = tmp_path / "doc.pzfx"
    path.write_bytes(data)
    return Document.open(str(path)), path


def test_pzfx_dates_and_times():
    t = read_pzfx(_dated(["13-Jul-2013", "20-Jul-2013"], [0, 7])).tables[1]
    assert t.x.subcolumns == [["13-Jul-2013", "20-Jul-2013"]] and t.x_values() == [0.0, 7.0]
    assert t.x_clock().date(1.0) == dt.datetime(2013, 7, 14)
    t = read_pzfx(_dated(["0:30:00.000", "1:00:00.000"], [30, 60], "time")).tables[1]
    assert t.x.subcolumns == [["0:30:00", "1:00:00"]]  # as Prism shows them
    assert t.x_values() == [30.0, 60.0] and t.x_clock().seconds == 60.0  # the file's numbers are minutes


def test_typed_date_is_saved_with_its_number(app, tmp_path):
    doc, path = _open(tmp_path, _dated(["13-Jul-2013", "20-Jul-2013"], [0, 7]))
    t = doc.project.tables[1]
    doc.set_cells(t, [(t.x, 0, 1, "7/23/2013")], "Edit")
    doc.save()
    text = path.read_bytes().decode()
    x = text[text.index("<XColumn"):text.index("</XAdvancedColumn>")]
    assert "<d>10</d>" in x and "<d>23-Jul-2013</d>" in x and "<d>13-Jul-2013</d>" in x
    assert read_pzfx(path.read_bytes()).tables[1].x_values() == [0.0, 10.0]


def test_typed_time_is_saved_with_its_number(app, tmp_path):
    doc, path = _open(tmp_path, _dated(["0:30:00.000", "1:00:00.000"], [30, 60], "time"))
    t = doc.project.tables[1]
    doc.set_cells(t, [(t.x, 0, 1, "2:30")], "Edit")
    doc.save()
    assert "<d>150</d>" in path.read_bytes().decode()
    assert read_pzfx(path.read_bytes()).tables[1].x_values() == [30.0, 150.0]


def test_dates_stay_dates_in_a_new_prism_file(app, tmp_path):
    doc, _path = _open(tmp_path, _dated(["13-Jul-2013", "20-Jul-2013"], [0, 7]))
    out = str(tmp_path / "doc.prism")
    doc.save(out)
    t = open_document(out).tables[1]
    assert t.x.format == "date" and t.x_values() == [0.0, 7.0]
    assert [c[:10] for c in t.x.subcolumns[0]] == ["2013-07-13", "2013-07-20"]


@pytest.mark.parametrize("settings, want", [
    (None, "1601"), ({"units": "Days", "flags": ["ZERO_DATE", "AUTO_UNITS"], "zeroDate": ZERO}, "first"),
    ({"units": "Days", "flags": ["AUTO_UNITS"], "zeroDate": ZERO}, ZERO), ({"units": "Days", "zeroDate": ZERO}, ZERO),
    ({"units": "Days", "flags": []}, "1601")])
def test_where_prism_counts_dates_from(settings, want):
    """The conversion a Prism file stores, each case fitted by Prism itself (E-dates-prism)."""
    t = _xy(x=[list(DATES)])
    t.x.format, t.x.raw = "date", {"dateTimeConversion": settings} if settings else {"uid": "x"}
    zero = {"first": dt.datetime.fromisoformat(DATES[0]), "1601": dt.datetime(1601, 1, 1)}.get(want) or \
        dt.datetime.fromisoformat(want)
    unit = 1.0 if settings else 86400e3  # no units: milliseconds
    assert t.x_values() == pytest.approx([(dt.datetime.fromisoformat(c) - zero).days * unit for c in DATES])


def test_a_graph_of_dates_keeps_its_range_in_prisms_copy(app, tmp_path):
    from refract.model import templates as T
    from refract.ui.document import Document

    d = Document.new()
    d.new_graph_style = ""
    t = T.make("xy", "Visits", sample=True)
    t.x.format, t.x.subcolumns[0] = "date", [f"2026-01-{k:02d}" for k in (1, 5, 9, 14, 20, 28)]
    d.add_table(t)
    t = d.project.tables[-1]
    ng = d.add_native_graph(t)
    d.set_native_options(ng, style="xy_points", error="sd", format={"x": {"min": 0.0, "max": 28.0, "tick": 7.0}})
    d.save(str(tmp_path / "d.prism"))
    p = open_document(str(tmp_path / "d.prism"))
    g = from_prism.graph(p, len(p.graphs) - 1, ZipArchive.open(str(tmp_path / "d.prism")))
    ax = g.x_axis
    assert (ax.min, ax.max, ax.tick) == pytest.approx((0.0, 28.0, 7.0)) and ax.notation == "date"


def test_table_shows_dates_as_prism_does(app, tmp_path):
    from refract.ui.table_model import TableModel

    doc, _path = _open(tmp_path, _dated(["2013-07-13 00:00:00", "7/20/2013"], [0, 7]))
    m = TableModel(doc, doc.project.tables[1])
    assert [m.text(r, 0) for r in range(2)] == ["13-Jul-2013", "20-Jul-2013"]


# ---------------------------------------------------------------- graphs
DAY, HOUR = 86400e3, 3600e3


def _dated_axis(lo, hi, tick, code, scale=4):
    c = _axis(50, lo, hi, tick)
    p = bytearray(c.payload)
    p[28], p[84] = scale, code
    return _Chunk(c.tag, bytes(p))


def _graph(monkeypatch, axis, ends=None, fmt="date", cells=DATES):
    t = _xy(x=[list(cells)])
    t.x.format = fmt
    if fmt == "timeSpan":
        t.x.raw = {"dateTimeConversion": {"units": "Hours"}}
    mode = bytearray(64)
    if ends:
        struct.pack_into("<4q", mode, 32, *(int((d - dates.EPOCH).total_seconds() * dates.TICKS_PER_SECOND) for d in ends))
    return _draw(monkeypatch, t, XY, [_plot(0, 0)], extra=[axis, _axis(51, 0, 100, 10), _axis(52, 0, 100, 10),
                                                         _axis(50, 0, 10, 5), _Chunk(0x00A5, bytes(mode))])


def test_date_axis(monkeypatch):
    first, last = dt.datetime(2013, 4, 2), dt.datetime(2013, 5, 2)
    ends = (first, last, first, dt.datetime(2013, 5, 12))
    g = _graph(monkeypatch, _dated_axis(0, 40 * DAY, 10 * DAY, 40), ends)  # milliseconds (E-dates-prism)
    ax = g.x_axis
    assert g.series[0].xs == [0.0, 10.0, 30.0] and (ax.min, ax.max, ax.tick, ax.notation) == (0.0, 40.0, 10.0, "date")
    assert dates.DATE_FORMATS[ax.clock_format](ax.clock.date(10)) == "12-Apr-2013"
    # the ends alone, counted from another starting date
    old = (first - dt.datetime(1899, 12, 30)).days
    ax = _graph(monkeypatch, _dated_axis(old, old + 40, 10, 40)).x_axis
    assert (ax.min, ax.max) == (0.0, 40.0)
    # a range that shows none of the data is not taken over
    ax = _graph(monkeypatch, _dated_axis(5e13, 6e13, 1e12, 40)).x_axis
    assert ax.min is None and ax.max is None


def test_time_axis(monkeypatch):
    g = _graph(monkeypatch, _dated_axis(6 * HOUR, 36 * HOUR, 6 * HOUR, 22, scale=5), None, "timeSpan", ["9:00:00", "12:00:00", "33:00:00"])
    assert g.series[0].xs == [9.0, 12.0, 33.0] and (g.x_axis.min, g.x_axis.max, g.x_axis.notation) == (6.0, 36.0, "time")


def test_date_labels_are_drawn(monkeypatch, app):
    g = _graph(monkeypatch, _dated_axis(0, 40 * DAY, 10 * DAY, 40), (dt.datetime(2013, 4, 2), dt.datetime(2013, 5, 2),
                                                       dt.datetime(2013, 4, 2), dt.datetime(2013, 5, 12)))
    lay = qt.layout(g)
    assert (lay.x.lo, lay.x.hi) == (0.0, 40.0)
    assert qt.to_image(g, 1.0).width() > 100


def test_other_text_is_still_refused(monkeypatch):
    with pytest.raises(NotImplementedError, match="not numbers, dates or times"):
        _graph(monkeypatch, _dated_axis(0, 40, 10, 8), None, None, ["one", "two", "three"])
