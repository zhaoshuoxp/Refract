"""The compact letter display: letters over the groups in place of brackets with stars. Groups that share a letter
do not differ significantly. It needs an analysis that compares every group with every other one (one-way ANOVA:
every column mean; two-way ANOVA: every cell mean); the letters themselves are
refract.stats.multiple_comparisons.compact_letters.

A graph's format holds "letters": {"case": "upper" | "lower" | "number", "order": "largest" | "smallest" (the mean that gets
the first letter), "apart": what stands between two letters, "stars": the edits of the brackets they replace};
false: the letters a file's graph brought with it are not shown.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..stats import report
from ..stats.multiple_comparisons import compact_letters
from . import build, formatting
from .model import Graph

DEFAULT = {"case": "upper", "order": "largest", "apart": " "}  # as Prism shows them
GAP = 2.6  # pt between what is plotted and a letter
ROOM = 0.06  # over the data, for a letter's height (of the data's span)


def _cell(ident: dict) -> tuple[int | None, int | None]:
    def idx(v):
        return v["idx"] if isinstance(v, dict) and isinstance(v.get("idx"), int) else None

    return idx(ident.get("row")), idx(ident.get("col"))


def groups(results: dict, params: dict) -> tuple[list[tuple], set[tuple[int, int]]] | None:
    """The groups an analysis compares, each with every other one, and the pairs that differ; None when some pair
    is not compared or has no valid P value."""
    from . import native

    style = report.Style.of(params)
    found = [(_cell(a), _cell(b), label) for a, b, label in native.marks(results, style)]
    known = {c for a, b, label in found if label for c in (a, b)}  # a group without values is compared with none
    found = [f for f in found if f[0] in known and f[1] in known]
    cells = sorted({c for a, b, _l in found for c in (a, b)}, key=lambda c: (c[0] is not None, c[0] or 0, c[1] or 0))
    if len(cells) < 2 or any(None in (c[1],) for c in cells):
        return None
    place = {c: i for i, c in enumerate(cells)}
    pairs = {tuple(sorted((place[a], place[b]))): label for a, b, label in found}
    if len(pairs) != len(cells) * (len(cells) - 1) // 2 or not all(pairs.values()):
        return None
    return cells, {p for p, label in pairs.items() if label != "ns"}


def fits(g: Graph, cells: list[tuple]) -> bool:
    """The graph has a place for each compared group: its cells side by side, or one for each column."""
    if g.family == "grouped":
        return all(r is not None for r, _c in cells) and not any(s.base for s in g.series)  # (not stacked)
    return g.family == "column" and all(r is None for r, _c in cells)


def source(project, table, results: Callable, source_of: Callable, g: Graph | None = None) -> \
        tuple[Any, list[int] | None, tuple] | None:
    """The first analysis of the table that compares every group with every other: (analysis, data sets, groups);
    g: the first one whose groups that graph shows."""
    for a in project.analyses:
        src = source_of(a)
        if src is None or src[0] is not table:
            continue
        got = groups(results(a), a.parameters)
        if got is not None and (g is None or fits(g, got[0])):
            return a, src[1], got
    return None


def _mean(t, col: int, row: int | None) -> float | None:
    if col >= len(t.datasets):
        return None
    vals = []
    for k in range(len(t.datasets[col].subcolumns)):
        v = t.values(col, k)
        vals += v if row is None else v[row:row + 1]
    nums = [x for x in map(build._num, vals) if x is not None]
    if t.data_format not in ("y_replicates", "y_single"):  # entered means: the first subcolumn
        nums = [x for x in map(build._num, t.values(col, 0) if row is None else t.values(col, 0)[row:row + 1])
                if x is not None]
    return sum(nums) / len(nums) if nums else None


def _number(letter: str) -> str:
    """A: 1, B: 2, ..., AA: 27."""
    n = 0
    for c in letter:
        n = 26 * n + ord(c) - 64
    return str(n)


def without_prisms(g: Graph) -> None:
    """Take away the letters Prism drew in a file's graph (the other texts keep their ids)."""
    g.annotations = [{**a, "text": ""} if a.get("letters") else a for a in g.annotations]


def add(g: Graph, t, sets: list[int] | None, found: tuple, options: dict | None) -> Graph:
    """The letters over the graph's groups, in place of its brackets."""
    opt = {**DEFAULT, **{k: v for k, v in (options or {}).items() if k in DEFAULT}}
    cells, different = found
    where = [((sets[c] if sets is not None and c < len(sets) else c), r) for r, c in cells]
    means = [_mean(t, c, r) for c, r in where]
    if not fits(g, cells):
        return g
    kept = [i for i, m in enumerate(means) if m is not None]  # (a cell without values has a predicted mean only)
    if len(kept) < 2:
        return g
    where, means = [where[i] for i in kept], [means[i] for i in kept]
    different = {(kept.index(a), kept.index(b)) for a, b in different if a in kept and b in kept}
    uids = {s.uid: s for s in g.series if s.uid}  # a graph from the file: in its own order, or of some data sets only

    def series(c):
        return uids.get(t.datasets[c].uid) if uids else g.series[c] if c < len(g.series) else None

    if opt["order"] == "smallest":
        means = [-m for m in means]
    names = compact_letters(means, different)
    if opt["case"] == "number":
        names = [" ".join(map(_number, x.split())) for x in names]
    names = [x.replace(" ", str(opt["apart"])) for x in names]
    if opt["case"] == "lower":
        names = [x.lower() for x in names]
    out = []
    ext = g.extent()
    log = g.y_axis.log
    for (c, r), name in zip(where, names, strict=True):
        s = series(c)
        if s is None:
            continue
        if g.family == "grouped":
            if g.row_index is not None:
                r = next((p for p, x in enumerate(g.row_index) if x == r), None)
            if r is None or r >= len(s.xs):
                continue
            x = s.xs[r]
        else:
            x = s.xs[0] if uids and s.xs and not g.dividers else build.group_centre(g, s, c)
        top = build._top_near(g, x, x)
        if top is None or ext is None or (log and top <= 0):
            continue
        room = (max(ext[3], 0.0) - min(ext[2], 0.0)) * ROOM or 1.0
        out.append({"x1": x, "x2": x, "y": top,
                    "gap": GAP + (s.symbol_size / 2 if any(s.points) else 0.0),
                    "top": top * 1.4 if log else top + room * 1.4, "label": name, "letters": True,
                    "comparison": (c, c, r)})
    g.significance = out
    return g


def without_brackets(g: Graph) -> None:
    """Take away the comparisons' brackets and stars a file's graph brought with it."""
    out, skip = [], False
    for a in g.annotations:
        if skip and a["kind"] == "text":
            skip = False
            out.append({**a, "text": ""})  # its place is kept: the other texts keep their ids
            continue
        skip = a["kind"] == "bracket" and bool(a.get("comparison"))
        out.append({**a, "points": []} if skip else a)
    g.annotations = out


def switched(fmt: dict | None, on: bool, options: dict | None = None) -> dict:
    """fmt with the letters shown (with these options), or the brackets again: each keeps its own edits."""
    import copy

    out = copy.deepcopy(fmt or {})
    old = out.pop("letters", None) or None
    texts = out.get("texts") or {}

    def take() -> dict:
        return {k: texts.pop(k) for k in list(texts) if k.startswith(("sig.", "bracket."))}

    if on and old is None:
        held = take()
        out["letters"] = {**DEFAULT, **(options or {}), **({"stars": held} if held else {})}
    elif on:
        out["letters"] = {**old, **(options or {})}
    elif old is not None:
        take()
        if old.get("stars"):
            out.setdefault("texts", {}).update(old["stars"])
    return formatting._prune(out)
