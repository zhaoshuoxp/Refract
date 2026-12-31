"""What Prism stores beside a graph's data and draws from it: texts of several looks, turned and moved texts,
end bars, tables of numbers at risk, pictures, probability axes, nudged and lined up data sets, graphs whose
data sets were deleted, and graphs of analysis results."""

import json
import math
import os
import struct
from statistics import NormalDist

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from refract.formats.pcff import walker as W
from refract.model.document import DataSet, DataTable
from refract.render import (
    build,
    cluster_graphs,
    from_prism,
    mv_prism,
    qt,
    rich,
    risk_table,
)
from refract.render.model import Axis, Graph, Series
from refract.stats import cox

RECT = (1000, 2000, 2200, 3200)  # a plot of 144 x 144 pt


@pytest.fixture(scope="module", autouse=True)
def app():
    return qt.ensure_app()


class Files:
    """An archive of these files."""

    def __init__(self, files):
        self.files = files

    def has(self, name):
        return name in self.files

    def read(self, name):
        return self.files[name]


def _runs(*runs):
    """(start, [(attribute, value)]) per run."""
    return struct.pack("<H", len(runs)) + b"".join(
        struct.pack("<HI", len(attrs), start) + b"".join(struct.pack("<HI", *a) for a in attrs) for start, attrs in runs)


def _note(raw, runs, tid=5, box=(1100, 2100, 1700, 2300), para=()):
    """A free text placed on a graph."""
    head = struct.pack("<5H", tid, 1, 1, len(raw), 0) + bytes(8)
    return [W.Chunk(0, 0x8020, struct.pack("<H12h", 2, *box, *box, *box) + bytes(4), 1), W.Chunk(0, 0x802B, head, 2),
            W.Chunk(0, 0x002C, raw, 3), W.Chunk(0, 0x002D, runs, 3),
            W.Chunk(0, 0x002E, struct.pack("<2H", 0, len(para)) + b"".join(struct.pack("<2H", *x) for x in para), 3)]


# ------------------------------------------------------------- rich texts
def test_a_rich_text_is_its_words():
    t = rich.from_runs("Log2(x)", [(0, rich.PLAIN), (3, rich.Look(script=-1)), (4, rich.PLAIN)])
    assert t == "Log2(x)" and hash(t) == hash("Log2(x)") and json.dumps(t) == '"Log2(x)"'
    assert [(s, k.script) for s, k in t.segments()] == [("Log", 0), ("2", -1), ("(x)", 0)]
    assert [k.script for k in rich.looks_of(t[2:5])] == [0, -1, 0]
    assert type(t[:3]) is str  # nothing special left
    assert [k.script for k in rich.looks_of(rich.join(" ", ["a", t]))] == [0, 0, 0, 0, 0, -1, 0, 0, 0]
    assert rich.lines("a\r\nb\rc\nd") == ["a", "b", "c", "d"]


def test_stored_runs_give_scripts_and_styles():
    runs = [(0, {1: 12, 2: 1}), (1, {7: 0xFFFFFFFF}), (2, {7: 0, 2: 3})]
    looks = rich.looks_of(from_prism.rich_text("H2O", runs))
    assert looks[0] == rich.PLAIN and looks[1].script == -1 and looks[2].script == 0
    assert looks[2].italic is True and looks[2].bold is None


def test_json_titles_give_scripts_and_styles():
    sub = {"string": "Log2(x)", "formatting": [{"range": "0~2", "attributes": {"fontWeight": "bold", "fontSize": 12}},
                                               {"range": "3", "attributes": {"fontWeight": "bold", "baseline": "subscript"}},
                                               {"range": "4~6", "attributes": {"fontWeight": "bold"}}]}
    assert [k.script for k in rich.looks_of(rich.from_json(sub))] == [0, 0, 0, -1, 0, 0, 0]
    assert all(k.bold is None for k in rich.looks_of(rich.from_json(sub)))
    gene = {"string": "GeneOE", "formatting": [{"range": "0~3", "attributes": {"fontWeight": "bold", "italic": True}},
                                               {"range": "4~5", "attributes": {}}]}
    looks = rich.looks_of(rich.from_json(gene, own=False))  # in the axis labels' style, whatever that is
    assert [k.italic for k in looks] == [True] * 4 + [None] * 2
    assert mv_prism._rich({"text": sub}) == "Log2(x)" and rich.from_json(None) == "" and rich.from_json("a") == "a"


def test_data_set_titles_keep_their_italics():
    title = {"string": "shGene", "formatting": [{"range": "2~5", "attributes": {"italic": True}}]}
    ds = DataSet("shGene", [["1"]], uid="u1")
    t = DataTable("t", "column", "y_single", [ds], 1)
    ar = Files({"data/sets/u1.json": json.dumps({"title": title}).encode()})
    assert [k.italic for k in rich.looks_of(from_prism._styled_titles(t, ar).datasets[0].title)] == [None] * 2 + [True] * 4
    t.datasets[0].title = "renamed"  # an edited title is as typed
    assert type(from_prism._styled_titles(t, ar).datasets[0].title) is str
    ar.files["data/sets/u1.json"] = b'{"italic"'
    assert from_prism._styled_titles(t, ar).datasets[0].title == "renamed"


@pytest.mark.parametrize(("script", "size", "shift"), [(-1, 10, 3), (-1, 9, 2), (-1, 8, 2), (1, 12, -4), (0, 12, 0)])
def test_script_baselines(script, size, shift):
    assert rich.script_shift(script, size) == shift


def test_scripts_are_narrower_and_make_the_line_higher():
    m = qt._metrics(qt._font("Arial", 12))
    t = rich.from_runs("x2", [(1, rich.Look(script=1))])
    assert qt.text_width(m, "x") < qt.text_width(m, t) < qt.text_width(m, "x2")
    assert qt._line_box(m, t)[0] > qt._line_box(m, "x2")[0] and qt._line_box(m, t)[1] == qt._line_box(m, "x2")[1]


# ------------------------------------------------------------- free texts, lines
def test_a_turned_text():
    ch = _note(b"up", _runs((0, [(1, 12), (6, 900)])))
    a = from_prism.annotations(ch, RECT, set())[0]
    assert a["angle"] == 90 and a["cy"] == pytest.approx((2200 - 2000) * 0.12)
    m = qt._metrics(qt._font("Arial", 12))
    x0, y0, x1, y1 = qt._note_box(m, a)
    assert y1 - y0 == pytest.approx(qt.text_width(m, "up", qt.TRACK_TEXT)) and x1 - x0 < y1 - y0 + 5


def test_lines_of_a_text_start_left_unless_centred():
    runs = _runs((0, [(1, 12)]))
    assert "left" in from_prism.annotations(_note(b"a\rbcd", runs, para=[(0x6B, 0)]), RECT, set())[0]
    assert "left" not in from_prism.annotations(_note(b"a\rbcd", runs, para=[(0x64, 6)]), RECT, set())[0]


def test_empty_lines_before_a_label_move_it_down():
    runs = _runs((0, [(1, 12)]))
    assert from_prism.annotations(_note(b"  \r**", runs), RECT, set())[0]["text"] == "\n**"
    assert from_prism.annotations(_note(b"**\r \r", runs), RECT, set())[0]["text"] == "**"
    assert from_prism.annotations(_note(b" \r ", runs), RECT, set()) == []


@pytest.mark.parametrize(("ends", "arrow", "both", "bars"), [
    ((0, 1, 0), False, False, False), ((1, 1, 0), True, False, False), ((3, 1, 0), True, True, False),
    ((3, 0, 3), True, True, True)])
def test_line_ends(ends, arrow, both, bars):
    line = struct.pack("<2H4B3H", 8, 0, 0, 0, 0, 0, *ends) + bytes(8)
    ch = [W.Chunk(0, 0x8020, struct.pack("<H12h", 3, *RECT, *RECT, *RECT) + bytes(4), 1), W.Chunk(0, 0x0023, line, 2)]
    ch += [W.Chunk(0, 0x00D9, struct.pack("<I2I", 0, x, 2100), 2) for x in (1100, 1900)]
    a = from_prism.annotations(ch, RECT, set())[0]
    assert (a["arrow"], a["both"], a["bars"]) == (arrow, both, bars)


def test_pictures():
    box = struct.pack("<H12h", 4, *RECT, *RECT, 1100, 2100, 1300, 2400) + bytes(4)
    ch = [W.Chunk(0, 0x8020, box, 1), W.Chunk(0, 0x20C7, struct.pack("<I", 7), 2)]
    sheet = {"mediaCollection": [{"fenID": 7, "representations": [{"uid": "m"}]}]}
    ar = Files({"graphs/g/sheet.json": json.dumps(sheet).encode(), "media/m.png": b"PNG"})
    a = from_prism.pictures(ch, RECT, ar, "g")
    assert len(a) == 1 and a[0]["data"] == b"PNG" and a[0]["border"] is None
    del ar.files["media/m.png"]
    assert from_prism.pictures(ch, RECT, ar, "g") == []


def test_two_line_axis_titles_take_two_lines():
    def drawn(x, y):
        g = Graph(family="xy", series=[Series("a", "scatter", [1.0, 2.0], [1.0, 2.0])])
        g.x_axis, g.y_axis = Axis(title=x), Axis(title=y)
        lay = qt.layout(g)
        return {i.id: i.rect for i in qt.text_items(g, lay)}, lay

    one, a = drawn("dose", "protein")
    two, b = drawn("dose\nmg", "protein\nratio")
    assert b.width > a.width + 8 and b.height > a.height + 8
    assert two["x.title"][3] - two["x.title"][1] > 1.8 * (one["x.title"][3] - one["x.title"][1])
    assert two["y.title"][2] - two["y.title"][0] > 1.8 * (one["y.title"][2] - one["y.title"][0])


# ------------------------------------------------------------- axes, places
def test_probability_axis():
    s = qt.ProbabilityScale(0.01, 99.99, 0.01, 0.0, 200.0, 100.0)
    assert s(0.01) == pytest.approx(0) and s(50) == pytest.approx(100) and s(99.99) == pytest.approx(200)
    z = NormalDist().inv_cdf
    assert s(90) == pytest.approx(100 + 100 * z(0.9) / z(0.9999))
    assert s.ticks() == [0.01, 0.1, 1, 10, 30, 50, 70, 90, 99, 99.9, 99.99]
    g = Graph(family="xy", series=[Series("a", "scatter", [1.0, 2.0], [20.0, 80.0])])
    g.y_axis = Axis(probability=100.0)
    assert qt.resolve_axes(g)[1][:2] == (1, 99)  # the narrowest of Prism's three ranges with the data in it


def test_nudged_and_lined_up_data_sets():
    s = Series("a", "scatter", [1.0, 2.0], [3.0, None], points=[[3.0], [4.0]])
    from_prism._nudge(s, 0.25, 0.5)
    assert s.xs == [1.25, 2.25] and s.ys == [3.5, None] and s.points == [[3.5], [4.5]]
    g = Graph(family="column", categories=["a"])
    many = build.Series("a", "scatter", [0.0], [1.0], points=[[1.0] * 5], symbol_size=5.0, spread_step=9.0)
    assert qt.point_step(g, many, 30.0, lambda v: -v) > 0
    many.lined = True
    assert qt.point_step(g, many, 30.0, lambda v: -v) == 0


# ------------------------------------------------------------- numbers at risk
def test_numbers_at_risk():
    subjects = [(1.0, 1), (2.0, 0), (2.0, 1), (5.0, 0)]
    assert [risk_table.counts(subjects, t) for t in (0, 1, 2, 3, 5, 6)] == [(4, 0), (4, 0), (3, 0), (1, 1), (1, 1), (0, 2)]


def test_the_risk_table_is_drawn_while_shown():
    p = bytearray(164)
    struct.pack_into("<f", p, 44, 9.0)
    struct.pack_into("<f", p, 160, 12.0)
    assert risk_table.settings([W.Chunk(0, 0x2018, bytes(p), 1)]) == {"size": 9.0, "title_size": 12.0}
    struct.pack_into("<I", p, 12, risk_table.HIDDEN)
    assert risk_table.settings([W.Chunk(0, 0x2018, bytes(p), 1)]) is None and risk_table.settings([]) is None


# ------------------------------------------------------------- clusterings
def test_a_dendrogram_puts_the_tighter_cluster_first():
    def node(i):
        return {"id": i, "label": f"r{i}"}

    merges = [(0, 1, 3.0), (2, 3, 1.0), (5, 6, 4.0), (7, 4, 9.0)]  # nodes 5.. are the merges
    side = {"dendrogram": [{"node1": node(a), "node2": node(b), "distance": h} for a, b, h in merges],
            "clusters": [{"points": [{"id": i} for i in (0, 1, 2, 3)]}, {"points": [{"id": 4}]}]}
    t = cluster_graphs.tree(side, ["red", "blue"])
    assert t["labels"] == ["r3", "r2", "r1", "r0", "r4"] and t["high"] == 9
    top = [x for x in t["links"] if x[2] == 9]
    assert [x[4] for x in top] == ["red", "blue"] and top[0][:2] == (1.5, 4.0)


# ------------------------------------------------------------- Cox regression graphs
def _cox():
    rng = np.random.default_rng(3)
    time, dead, x = rng.permutation(np.arange(1.0, 31.0)), rng.integers(0, 2, 30).astype(float), rng.normal(size=30)
    return time, dead, x


def test_cox_baseline_without_an_effect_is_kaplan_meier(monkeypatch):
    time, dead, x = _cox()
    monkeypatch.setattr(cox, "_subjects", lambda *_: (time, dead, x[:, None], list(range(30)), ["x"], 30, None))
    out = cox.residuals({"model": {}}, [], ["x"], {"parameters": {"x": {"estimate": 0.0}}})
    km, want = 1.0, [1.0]
    for u in sorted(time[dead == 1]):
        km *= 1 - 1 / (time >= u).sum()
        want.append(km)
    assert dict(out["baseline"])["Baseline cumulative survival"] == pytest.approx(want)
    dev = dict(out["hazard"])["Deviance residuals"]
    assert len(dev) == 30 and all(v <= 0 for v, e in zip(dev, dead, strict=True) if not e)
    first = int(np.argmin(np.where(dead == 1, time, math.inf)))  # Schoenfeld: the event's value less the risk set's mean
    got = dict(out["schoenfeld"])
    assert got["Row number"][0] == first + 1
    centred = x[first] - x[time >= time[first]].mean()
    assert math.copysign(1, got["β1: x"][0]) == math.copysign(1, centred)


def test_cox_residuals_need_the_fit_of_these_data(monkeypatch):
    time, dead, x = _cox()
    monkeypatch.setattr(cox, "_subjects", lambda *_: (time, dead, x[:, None], list(range(30)), ["x"], 30, None))
    with pytest.raises(ValueError, match="no fit"):
        cox.residuals({"model": {}}, [], ["x"], {"parameters": {}})


# ------------------------------------------------------------- pies
def test_percentage_dot_plot_has_a_dot_per_percent():
    t = DataTable("p", "parts_of_whole", "y_single", [DataSet("a", [["30", "70"]])], 2)
    g = build.pie_graph(t)
    g.series[0].dots = True
    ink = [(200, 0, 0), (0, 0, 200)]
    g.series[0].slice_fills = [(*c, 255) for c in ink]
    im = qt.to_image(g, 2.0)
    n = dict.fromkeys(ink, 0)
    for y in range(im.height()):
        for x in range(im.width()):
            c = im.pixelColor(x, y)
            if (c.red(), c.green(), c.blue()) in n:
                n[c.red(), c.green(), c.blue()] += 1
    assert n[ink[0]] / n[ink[1]] == pytest.approx(3 / 7, abs=0.02)
