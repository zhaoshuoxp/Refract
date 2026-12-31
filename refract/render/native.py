"""Graphs made in Refract (refract.model.document.NativeGraph): built from
the table's current data in Prism's default style for its kind, with
significance stars from an analysis's pairwise comparisons."""

from __future__ import annotations

from collections.abc import Callable

from ..model.document import Analysis, DataTable, NativeGraph, Project
from ..stats import report
from . import build, formatting, letters, links, risk_table
from .model import Graph

STYLES = {"default": "Default for the table", "bars": "Bars: mean and error, with the points",
          "means": "Mean and error as symbols", "donut": "Donut"}
KIND_STYLES = {"column": ("default", "bars", "means"), "grouped": ("default", "means"),
               "parts_of_whole": ("default", "donut")}  # other tables: the default only
DONUT_HOLE = 0.5  # inner / outer radius of Prism's donut (measured on its export)


def styles_for(kind: str) -> list[str]:
    """The styles a table kind's graph can take."""
    return list(KIND_STYLES.get(kind, ("default",)))
ERRORS = {"sd": "SD", "sem": "SEM"}
KINDS = {"column", "grouped", "xy", "survival", "parts_of_whole", "contingency", "nested", "multivariable"}
# the graph types whose look Prism's own default (or a style Refract writes) reproduces,
# built the way that was verified against Prism (refract.render.build)
VERIFIED = {("col_scatter", "median"), ("col_scatter_bar", "mean_sd"), ("col_scatter_bar", "mean_sem"),
            ("col_means", "mean_sd"), ("col_means", "mean_sem"), ("grp_bars_points", "mean_sd"),
            ("grp_bars_points", "mean_sem"), ("grp_means", "mean_sd"), ("grp_means", "mean_sem"),
            ("xy_points", "mean_sd"), ("xy_points", "mean_sem"), ("surv_ticks", None), ("pie", None),
            ("donut", None)}


def pairwise(results: dict) -> list[tuple[dict, dict, dict | None, object]]:
    """Every pairwise comparison in a results tree, in stored order: (first id, second id, the P value
    block that decides it - adjusted P value; the q value of an FDR analysis; the individual P value
    when there is neither -, the comparison's status). The block is None when there is none."""
    out: list[tuple[dict, dict, dict | None, object]] = []

    def walk(d):
        if not isinstance(d, dict):
            return
        tests = d.get("tests") if isinstance(d.get("tests"), dict) else None
        if tests is not None and "method" in d:
            for e in tests.values():
                if not (isinstance(e, dict) and isinstance(e.get("id"), dict)):
                    continue
                for f in (e.get("value") or {}).values():
                    if not (isinstance(f, dict) and isinstance(f.get("id"), dict)):
                        continue
                    v = f.get("value") or {}
                    # an FDR analysis has no adjusted P value: its q value decides the stars, not the
                    # uncorrected P value (Prism's own choice for graphs is not verified)
                    pv = v.get("pValueAdjusted") or v.get("qValue") or v.get("pValueIndividual") or v.get("pValue")
                    if isinstance(pv, int | float) and not isinstance(pv, bool):
                        pv = {"value": pv}
                    out.append((e["id"], f["id"], pv if isinstance(pv, dict) else None, v.get("status")))
            return
        for x in d.values():
            walk(x)

    walk(results)
    return out


def comparisons(results: dict) -> list[tuple[dict, dict, float]]:
    """The pairwise comparisons with a numeric P value: (first id, second id, the deciding value)."""
    return [(a, b, float(pv["value"])) for a, b, pv, _st in pairwise(results)
            if pv is not None and isinstance(pv.get("value"), int | float) and not isinstance(pv["value"], bool)]


def marks(results: dict, s: report.Style) -> list[tuple[dict, dict, str]]:
    """Each pairwise comparison with its summary (ns, * ... ****) as the analysis decided it
    (report.summary: the same text as its results page); "" for one without a valid P value (an
    unavailable comparison), which no graph shows."""
    return [(a, b, report.summary(pv, s, st)) for a, b, pv, st in pairwise(results)]


def star_source(project: Project, ng: NativeGraph, results: Callable[[Analysis], dict],
                source: Callable[[Analysis], tuple | None]) -> tuple[Analysis, dict, list[int] | None] | None:
    """The analysis whose comparisons the graph shows: the first of its table
    with pairwise comparisons."""
    if ng.stars == "none":
        return None
    for a in project.analyses:
        src = source(a)
        if src is None or src[0] is not ng.table:
            continue
        r = results(a)
        if pairwise(r):
            return a, r, src[1]
    return None


def _positions(g: Graph, t: DataTable, sets: list[int] | None, first: dict, second: dict) -> tuple[float, float, tuple] | None:
    """Graph positions of two compared cells (same row) or columns."""
    def col(ident):
        c = ident.get("col")
        if not isinstance(c, dict) or not isinstance(c.get("idx"), int) or c["idx"] < 0:
            return None
        i = c["idx"]
        return (sets[i] if sets is not None and i < len(sets) else i)

    c1, c2 = col(first), col(second)
    if c1 is None or c2 is None or max(c1, c2) >= min(len(g.series), len(t.datasets)):
        return None
    r1, r2 = (first.get("row") or {}).get("idx"), (second.get("row") or {}).get("idx")
    comparison = (min(c1, c2), max(c1, c2), r1)
    if g.family == "grouped":
        if r1 is None or r1 != r2:
            return None  # across rows: not drawn
        if g.row_index is not None:  # the analysis' row -> where it is drawn (rows without values left out)
            r1 = next((p for p, r in enumerate(g.row_index) if r == r1), None)
            if r1 is None:
                return None  # a row not drawn
        s1, s2 = g.series[c1], g.series[c2]
        if r1 >= len(s1.xs) or r1 >= len(s2.xs) or abs(s1.xs[r1] - s2.xs[r1]) < 1e-9:
            return None  # the two at one place (stacked bars): no bracket to draw
        return s1.xs[r1], s2.xs[r1], comparison
    if g.family == "column" and r1 is None and r2 is None:
        return build.group_centre(g, g.series[c1], c1), build.group_centre(g, g.series[c2], c2), comparison
    return None


NO_BRACKETS = frozenset({"grp_rep_lines", "grp_rep_lines_h"})


class NoGraphType(NotImplementedError):
    """The graph sheet waits for its type to be chosen (Change Graph Type)."""


def graph(project: Project, ng: NativeGraph, results: Callable[[Analysis], dict] | None = None,
          source: Callable[[Analysis], tuple | None] | None = None) -> Graph:
    from . import graph_types as GT

    t = ng.table
    if t.kind not in KINDS:
        raise NotImplementedError(f"Refract cannot graph {t.kind} tables yet")
    fmt = links.resolved(ng.format, project, t, results, project.name)
    gt = GT.resolve(t.kind, ng.style)
    if gt is None:
        raise NoGraphType("choose how to graph this table")
    plot = GT.plot_option(gt, ng.error)
    entered_column = t.kind == "column" and t.data_format not in ("y_replicates", "y_single")
    if (gt.key, plot) in VERIFIED and t.kind == gt.family and ng.options.get("scale") != "fraction" \
            and not ng.options.get("error") and not entered_column:  # entered means and errors: graph_types
        if t.kind == "parts_of_whole":  # Prism's default pie (the Prism copy is drawn from the same seed)
            g = build.pie_defaults(build.pie_graph(t, ng.title), t)
            if gt.key == "donut" and g.series:
                g.series[0].hole = DONUT_HOLE
            formatting.apply(g, fmt)
            return g
        error = {"mean_sd": "sd", "mean_sem": "sem"}.get(plot or "", "sd")
        g = build.from_table(t, error, title=ng.title)
        if gt.key == "col_scatter_bar":
            build.column_bars(g, t, error)
        elif gt.key in ("col_means", "grp_means"):
            build.mean_symbols(g, error)
    else:
        g = GT.make(t, gt, plot, ng.title, ng.options)
    if g.family == "pie" or g.heatmap is not None:
        formatting.apply(g, fmt)
        return g
    formatting.apply(g, fmt)
    risk_table.switch(g, t, fmt.get("risk"))
    chosen = fmt.get("letters")
    if isinstance(chosen, dict) and results is not None and source is not None and gt.key not in NO_BRACKETS:
        found = letters.source(project, t, results, source, g)
        if found is not None:
            letters.add(g, t, found[1], found[2], chosen)
            _own_edits(g, fmt)
    elif results is not None and source is not None:
        found = star_source(project, ng, results, source)
        if found is not None:
            _a, r, sets = found
            s = report.Style.of(_a.parameters)
            pairs = []
            for first, second, label in marks(r, s):
                if not label:  # no valid P value: no star, no bracket
                    continue
                # one series per replicate, not per data set: no place for a data set's bracket
                pos = None if gt.key in NO_BRACKETS else _positions(g, t, sets, first, second)
                if pos is not None and (ng.show_ns or label != "ns"):
                    pairs.append((pos[0], pos[1], label, pos[2]))
            build.add_significance(g, pairs, build.BRACKET_LABEL_H if g.horizontal else build.BRACKET_LABEL)
            if g.horizontal:
                from . import qt

                g.sig_turned = qt.labels_run_over(g)
            # the brackets exist only now: their own edits (moved, stretched, legs, colour, hidden,
            # label text) could not be applied with the rest of the format above
            _own_edits(g, fmt)
    return g


def _own_edits(g: Graph, fmt: dict) -> None:
    own = {k: v for k, v in (fmt.get("texts") or {}).items() if k.startswith(("sig.", "bracket."))}
    if own and g.significance:
        formatting.apply(g, {"texts": own})


def default_for(t: DataTable) -> NativeGraph | None:
    """The graph Refract makes with a new table (as Prism makes one)."""
    if t.kind not in KINDS:
        return None
    return NativeGraph(t.title, t, "default")  # Prism's default for the kind (also what is written for Prism)
