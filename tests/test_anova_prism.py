"""The ANOVA families and contingency tests against results Prism 11 computed for synthetic tables (tests/data/
anova_prism.json, E-anova-posttests): comparisons with every correction, tests for trend, Yates' correction, nested and
three-way comparisons, every matched three-way design, tests of the residuals, AICc and goodness of fit.

The file holds the tables, one set of parameters for each analysis class, and for each case the parameters that differ
from it, the results without the descriptive statistics (test_audit4_anova compares those) and at most eight
comparisons."""

import copy
import json
import math
import os

import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import inputs

with open(os.path.join(os.path.dirname(__file__), "data", "anova_prism.json"), encoding="utf-8") as _f:
    PRISM = json.load(_f)
KEPT = 8
DUNNETT = 2e-3  # Prism integrates Dunnett's critical value coarsely: its limits, not its P values


def table(name):
    kind, fmt, rows, reps, sets, titles = PRISM["tables"][name]
    t = DataTable("T", kind, fmt, [DataSet(a, copy.deepcopy(b)) for a, b in sets], rows, reps)
    if titles:
        t.row_titles = DataSet(None, [titles], role="RT", format="text")
    return t


def parameters(cls, patch):
    out = copy.deepcopy(PRISM["base"][cls])
    for path, *value in patch:
        at = out
        for k in path[:-1]:
            at = at[k]
        if value:
            at[path[-1]] = copy.deepcopy(value[0])
        else:
            del at[path[-1]]
    return out


def shape(d):
    """Results as they are stored in the file: entries named by the row and column they belong to, without the
    descriptive statistics, the first comparisons only."""
    if isinstance(d, list):
        return [shape(x) for x in d]
    if not isinstance(d, dict):
        return d
    out = {}
    for k, v in d.items():
        if k.startswith("_") or k in ("id", "$id", "@class", "uid", "descriptiveStatistics"):
            continue
        ident = v.get("id") if isinstance(v, dict) else None
        if isinstance(ident, dict) and "value" in v and not k.startswith("sample"):
            k = "|".join(f"{a}{ident[a].get('idx')}" for a in sorted(ident)
                         if isinstance(ident[a], dict) and "idx" in ident[a]) or k
        out[k] = shape(v)
    if isinstance(out.get("tests"), dict):
        left, tests = KEPT, {}
        for a in out["tests"]:
            pairs = out["tests"][a].get("value") or {}
            some = dict(list(pairs.items())[:left])
            left -= len(some)
            if some:
                tests[a] = {"value": some}
        out["tests"] = tests
    return out


def differences(prism, ours, path=""):
    if isinstance(prism, dict) and isinstance(ours, dict):
        for k in prism.keys() | ours.keys():
            if k not in prism or k not in ours:
                yield f"{path}/{k}", prism.get(k, "(absent)"), ours.get(k, "(absent)")
            else:
                yield from differences(prism[k], ours[k], f"{path}/{k}")
    elif isinstance(prism, list) and isinstance(ours, list) and len(prism) == len(ours):
        for i, (a, b) in enumerate(zip(prism, ours, strict=True)):
            yield from differences(a, b, f"{path}[{i}]")
    elif isinstance(prism, int | float) and isinstance(ours, int | float) and not isinstance(prism, bool):
        if not math.isclose(prism, ours, rel_tol=1e-9, abs_tol=1e-12):
            yield path, prism, ours
    elif prism != ours:
        yield path, prism, ours


@pytest.mark.parametrize("case", PRISM["cases"], ids=[c[0] for c in PRISM["cases"]])
def test_as_prism(case):
    name, cls, tbl, sets, patch, expected = case
    ours = shape(inputs.run(cls, parameters(cls, patch), table(tbl), sets, as_stored=True))
    found = [d for d in differences(expected, ours)
             if not ("DUNNET" in name and "CI/" in d[0] and abs(d[1] - d[2]) < DUNNETT * max(1, abs(d[1])))]
    assert not found, found[:5]
