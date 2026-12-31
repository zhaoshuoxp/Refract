"""Texts that show a value of the project and follow it: an info sheet's constant, a sheet's title, the project's
name, or a number from an analysis's results page. A text box of a graph's format holds
"link": {"kind": "info", "sheet", "name"} | {"kind": "table"} | {"kind": "project"} |
{"kind": "result", "analysis", "page", "table", "row", "column", "at"}, and the words last shown. A number is found by
the names around it (also when data sets come before it, or go), and by its place where a name changed: "at" holds for
the analysis, page, table, row and column [its name, which of those with that name, its place, how many there are]."""

from __future__ import annotations

import copy
from collections.abc import Callable

from ..stats import report


def pages(a, results: Callable) -> list:
    """The results pages of an analysis as Refract computes it; [] when it cannot."""
    r = results(a)
    if "error" in r and len(r) == 1:
        return []
    return report.build(r, a.parameters.get("content", {}), [])


def _rows(t) -> list[str]:
    """What names each row: its label under its section's heading."""
    out, head = [], ""
    for row in t.rows:
        if row.head:
            head = row.label
        out.append(f"{head}\n{row.label}")
    return out


def _named(names: list[str], i: int) -> list:
    return [names[i], names[:i].count(names[i]), i, len(names)]


def _find(names: list[str], at: list) -> int | None:
    """Where the thing remembered as `at` is among the names now."""
    name, nth, place, count = at
    same = [i for i, n in enumerate(names) if n == name]
    if same:
        return same[nth] if nth < len(same) else None
    return place if len(names) == count else None  # renamed


def to_cell(project, a, results: Callable, page: int, table: int, row: int, column: int) -> dict:
    """The link to a number of an analysis's results pages."""
    shown = pages(a, results)
    p = shown[page]
    t = p.tables[table]
    r = t.rows[row]
    return {"kind": "result", "analysis": a.title, "page": p.name, "table": t.title, "row": r.path or r.label,
            "column": column, "at": {
                "analysis": _named([x.title for x in project.analyses], next(i for i, x in enumerate(project.analyses) if x is a)),
                "page": _named([x.name for x in shown], page), "table": _named([x.title for x in p.tables], table),
                "row": _named(_rows(t), row), "column": _named(_columns(t, r), column)}}


def _columns(t, row) -> list[str]:
    return [t.columns[c] if c < len(t.columns) else "" for c in range(len(row.cells))]


def _cell(project, at: dict, results: Callable) -> str | None:
    i = _find([a.title for a in project.analyses], at["analysis"])
    if i is None:
        return None
    here: list = pages(project.analyses[i], results)
    j = _find([p.name for p in here], at["page"])
    k = None if j is None else _find([t.title for t in here[j].tables], at["table"])
    if k is None:
        return None
    t = here[j].tables[k]
    r = _find(_rows(t), at["row"])
    c = None if r is None else _find(_columns(t, t.rows[r]), at["column"])
    return None if c is None else f"{t.rows[r].label}: {t.rows[r].cells[c]}"


def value(link: dict, project, table, results: Callable | None, name: str | None = None) -> str | None:
    """What a link shows now; None when what it names is gone."""
    kind = link.get("kind")
    if kind == "table":
        return table.title if table is not None else None
    if kind == "project":
        return name
    if kind == "info":
        for sheet in project.infos:
            if sheet.title == link.get("sheet"):
                v = next((v for n, v in sheet.constants if n == link.get("name")), None)
                return v.get("string") if isinstance(v, dict) else v  # (rich text as Prism stores it)
        return None
    if kind == "result" and results is not None and isinstance(link.get("at"), dict):
        try:
            return _cell(project, link["at"], results)
        except (KeyError, TypeError, ValueError, IndexError):
            return None
    if kind == "result" and results is not None:  # as 0.8.5 and earlier kept it
        a = next((x for x in project.analyses if x.title == link.get("analysis")), None)
        if a is None:
            return None
        for p in pages(a, results):
            for t in p.tables:
                if p.name == link.get("page") and t.title == link.get("table"):
                    for row in t.rows:
                        if (row.path or row.label) == link.get("row") and link.get("column", 0) < len(row.cells):
                            return f"{row.label}: {row.cells[link.get('column', 0)]}"
    return None


NONE = "n/a"  # shown for a number its analysis no longer gives (a test of equal data has no P value)


def _without_value(link: dict, project) -> bool:
    """Whether a number's analysis is still there (for one that gives no such number now)."""
    if link.get("kind") != "result":
        return False
    names = [a.title for a in project.analyses]
    at = link.get("at")
    return _find(names, at["analysis"]) is not None if isinstance(at, dict) and "analysis" in at else link.get("analysis") in names


def resolved(fmt: dict | None, project, table, results: Callable | None, name: str | None = None) -> dict:
    """fmt with its linked texts as they are now (the same fmt when it has none)."""
    fmt = fmt or {}
    notes = fmt.get("notes") or []
    if not any(isinstance(n, dict) and isinstance(n.get("link"), dict) for n in notes):
        return fmt
    out = copy.deepcopy(fmt)
    for n in out["notes"]:
        if isinstance(n, dict) and isinstance(n.get("link"), dict):
            text = value(n["link"], project, table, results, name)
            if text:
                n["text"] = text
            elif results is not None and _without_value(n["link"], project):
                n["text"] = f"{str(n.get('text') or '').rpartition(':')[0] or n['link'].get('row')}: {NONE}"
    return out
