"""Transforms, tables, survival, frequencies, smoothing, multiple t tests, extraction: every answer
Prism 11.1 gave for synthetic tables (tests/prism_xform.json, E-xform in docs/experiments.md)."""

import copy
import json
import math
import os

import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import inputs as INP

HERE = os.path.dirname(__file__)
with open(os.path.join(HERE, "prism_xform.json"), encoding="utf-8") as f:
    PRISM = json.load(f)
with open(os.path.join(HERE, "..", "refract", "stats", "defaults.json"), encoding="utf-8") as f:
    DEFAULTS = json.load(f)


def _table(d: dict) -> DataTable:
    sets = [DataSet(t, copy.deepcopy(subs), uid=f"u{i}") for i, (t, subs) in enumerate(d["sets"])]
    n = max(len(s) for t in sets for s in t.subcolumns)
    return DataTable(d["title"], d["kind"], d["format"], sets, n, max(len(t.subcolumns) for t in sets) or 1,
                     row_titles=None if d["rows"] is None else DataSet("", [d["rows"]]),
                     x=None if d["x"] is None else DataSet("T", [d["x"]]), sheet_uid="s0")


def _with(base: dict, change: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in change.items():
        out[k] = _with(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def _same(a, b) -> bool:
    if a in (None, "") or b in (None, ""):
        return a in (None, "") and b in (None, "")
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-11)


def _trim(c: list) -> list:
    c = list(c)
    while c and c[-1] in (None, ""):
        c.pop()
    return c


@pytest.mark.parametrize("case", PRISM["cases"], ids=[c["name"] for c in PRISM["cases"]])
def test_equals_prism(case):
    content = _with(DEFAULTS.get(case["class"], {}), case["content"])
    out = INP.run(case["class"], content, _table(PRISM["tables"][case["table"]]), case["sets"], as_stored=True)
    assert out["status"] == case["status"]
    got = INP.leaves(out)
    bad = {p: (v, got.get(p)) for p, v in case["values"].items() if p not in got or not _same(v, got[p])}
    assert not bad
    tables = out.get("_tables") or {}
    for view, t in case["views"].items():
        ours = tables.get(view) or tables["Result"]
        cols = [_trim(r[k] for r in ours["rows"]) for k in range(len(ours["columns"]))]
        assert len(cols) == len(t["columns"]), view
        for title, a, b in zip(t["titles"], t["columns"], cols, strict=True):
            assert len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True)), (view, title, a, b)
        for title, mine in zip(t["titles"][1:], ours["columns"][1:], strict=True):
            assert mine.startswith(title or ""), view
        assert _trim(ours.get("row_titles") or []) == t["rows"], view
