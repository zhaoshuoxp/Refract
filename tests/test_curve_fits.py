"""Weighted, robust and Poisson fits, comparisons, diagnostics, flags and result tables of curve fits against
Prism 11.1 (tests/curve_fits.json: synthetic data, Prism's parameters and results; docs/format/findings.md)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from refract.model.document import LIMITS, DataSet, DataTable, limits_of
from refract.stats import inputs, result_views
from refract.stats.catalog import DEFAULTS

REF = json.loads(Path(__file__).with_name("curve_fits.json").read_text())
CASES = {c["name"]: c for c in REF["cases"]}
EXACT = ("p1 ", "p5 L|", "p5 I|lin", "p5 ilin")  # straight lines: closed forms, or their fixed point


def cell(v):
    return "" if v is None else repr(v)


def table(spec) -> DataTable:
    sets = [DataSet(t, [[cell(v) for v in c] for c in subs]) for t, subs in spec["sets"]]
    reps = max(len(d.subcolumns) for d in sets) if spec["format"] == "y_replicates" else 1
    return DataTable("T", "xy", spec["format"], sets, len(spec["x"]), reps,
                     x=DataSet("X", [[cell(v) for v in spec["x"]]], role="X"))


def merged(base, own):
    out = copy.deepcopy(base)
    for k, v in own.items():
        out[k] = merged(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def flat(o, path=()):
    """{path: value} of the results in one shape: no ids or texts, a model by its name and data set."""
    if isinstance(o, dict):
        if "id" in o and "value" in o:
            return flat(o["value"], path)
        out = {}
        for k, v in o.items():
            if k not in ("iterationCount", "id", "equation") and not str(k).startswith("_"):
                key = k[3:] if path and path[-1] in ("dataSummary", "outliers") and k.startswith("col") else k
                if path == ("models",):
                    key = (k if "|" in k else f"Model 1|{k}").replace("|col", "|")
                out.update(flat(v, (*path, key)))
        return out
    if isinstance(o, list) and not all(isinstance(v, str) for v in o):
        out = {}
        for i, v in enumerate(o):
            out.update(flat(v, (*path, i)))
        return out
    return {path: sorted(o) if isinstance(o, list) else o}


def close(a, b, tol) -> bool:
    if isinstance(a, (str, bool, list)) or isinstance(b, (str, bool, list)) or a is None or b is None:
        return a == b
    return math.isclose(a, b, rel_tol=tol, abs_tol=1e-8)


def run(case):
    t = table(REF["tables"][case["table"]])
    content = merged(DEFAULTS[case["class"]], case["parameters"])
    return t, content, inputs.run(case["class"], content, t, case["sets"])


@pytest.mark.parametrize("name", CASES)
def test_results_and_tables_are_prisms(name):
    case = CASES[name]
    t, content, ours = run(case)
    tol = 1e-8 if name.startswith(EXACT) else 3e-6
    want, got = flat(case["results"]), flat(ours)
    wrong = {k: (want.get(k), got.get(k)) for k in {**want, **got} if not close(want.get(k), got.get(k), tol)}
    assert not wrong, dict(list(wrong.items())[:6])
    for title, v in case["views"].items():
        k = max((len(subs) for _t, subs in v["sets"]), default=1)
        out = result_views.compute(case["class"], title, content, t, case["sets"], ours, v["x"] is not None, k)
        columns = [(out["x"], v["x"])] if v["x"] is not None else []
        for (_n, own), (_m, prism) in zip(out["sets"], v["sets"], strict=True):
            columns += list(zip(limits_of(own) if v["format"] == LIMITS else own, prism, strict=True))
        for own, prism in columns:
            own = list(own) if v["rows"] is None else [own[i] for i in v["rows"]]
            own += [None] * (len(prism) - len(own))
            prism = prism + [None] * (len(own) - len(prism))
            assert all(close(a, b, max(tol, 1e-6)) for a, b in zip(own, prism, strict=True)), (title, own[:5], prism[:5])
