"""Regressions, principal components and robust fits against what Prism 11.1 returned for the same synthetic
tables and parameters (tests/data/prism_models.json): every field of the results and the result sheets."""

import json
from pathlib import Path

import pytest

from refract.stats import engine

DATA = json.loads((Path(__file__).parent / "data" / "prism_models.json").read_text(encoding="utf-8"))
TITLES = ["Y", "A", "B", "C", "G", "H", "E", "W", "CNT"]
CASES = DATA["cases"]
CURVES = [k for k, c in CASES.items() if "xy" in c]
TABLES = [k for k in CASES if k not in CURVES]


def leaves(o, path=""):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from leaves(v, f"{path}/{i}")
    else:
        yield path, o


def compute(case):
    if "xy" in case:
        x, y = case["xy"]
        return engine.compute(case["analysis"], case["parameters"], [[y]], ["Y"], None, x)
    table = DATA["tables"][case["table"]]
    return engine.compute(case["analysis"], case["parameters"], [table[t] for t in TITLES], titles=TITLES)


def number(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def differences(ours, theirs, tol):
    a, b = dict(leaves(ours)), dict(leaves(theirs))
    out = []
    for k in dict.fromkeys([*b, *a]):
        if k.rsplit("/", 1)[-1] in ("equation", "uid"):
            continue
        x, y = a.get(k, "missing"), b.get(k, "missing")
        if number(x) and number(y):
            if abs(x - y) > max(tol * max(abs(x), abs(y)), 1e-12):
                out.append((k, x, y))
        elif x != y:
            out.append((k, x, y))
    return out


@pytest.mark.parametrize("name", TABLES)
def test_every_field_is_prisms(name):
    case = CASES[name]
    ours = {k: v for k, v in compute(case).items() if not k.startswith("_")}
    assert differences(ours, case["result"], 1e-9) == []


def fit(result):
    """The estimates and the goodness of fit of a curve, without the identifiers of its data set."""
    value = next(iter(result["models"].values()))["value"]
    value = value.get("model", value)
    out = {}
    for part in ("parameters", "goodnessOfFit"):
        for k, v in value[part].items():
            if isinstance(v, dict) and "estimate" not in v:
                v = next(iter(v.values()))["value"]
            out[k] = v["estimate"] if isinstance(v, dict) else v
    return out


@pytest.mark.parametrize("name", CURVES)
def test_robust_fit_stops_where_prisms_does(name):
    ours, theirs = fit(compute(CASES[name])), fit(CASES[name]["result"])
    assert ours.keys() == theirs.keys()
    assert differences(ours, theirs, 1e-8) == []


@pytest.mark.parametrize("name", [k for k in TABLES if "sheets" in CASES[k]])
def test_result_sheets_are_prisms(name):
    case = CASES[name]
    seen = 0
    for title, table in (compute(case).get("_tables") or {}).items():
        if title not in case["sheets"]:
            continue
        seen += 1
        names, rows = case["sheets"][title]
        heads = [c.replace(" (", "\r(").replace(" Lower", "\rLower").replace(" Upper", "\rUpper") for c in table["columns"]]
        assert heads == names
        k = len(heads)
        ours = [[None if v == "" else v for v in r] for r in table["rows"]]
        rows = [r[-k:] for r in rows]
        if case["analysis"] == "PCA":  # the direction of a component is arbitrary
            for c in range(k):
                pair = next(((a[c], b[c]) for a, b in zip(ours, rows, strict=True) if number(a[c]) and abs(a[c]) > 1e-6), None)
                if pair and names[c].startswith("PC") and pair[0] * pair[1] < 0:
                    ours = [[-v if i == c and number(v) else v for i, v in enumerate(r)] for r in ours]
        assert differences(ours, rows, 1e-9) == [], title
    assert seen


def curve(kind, x, y, change=None):
    case = next(c for k, c in CASES.items() if k.startswith(kind) and "xy" in c)
    p = json.loads(json.dumps(case["parameters"]))
    if change:
        change(p)
    return engine.compute("NONLINEAR_REGRESSION", p, [[y]], ["Y"], None, x)


def test_a_robust_fit_of_points_mostly_on_the_line_is_the_line():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    y = [2 * v + 1 for v in x]
    y[4] = 40.0
    got = fit(curve("line 0", x, y))
    assert got["Slope"] == pytest.approx(2, abs=1e-4) and got["YIntercept"] == pytest.approx(1, abs=1e-3)


def test_a_robust_fit_with_hardly_any_points():
    # Prism 11.1: two points PERFECT_FIT, without an RSDR; three points these numbers
    two = curve("line 0", [1.0, 2.0], [1.0, 2.5])
    value = next(iter(two["models"].values()))["value"]
    assert value["status"] == "PERFECT_FIT" and value["goodnessOfFit"] == {"ss": 0.0, "aicc": "undefined"}
    assert fit(two)["Slope"] == pytest.approx(1.5) and fit(two)["YIntercept"] == pytest.approx(-0.5)
    three = fit(curve("line 0", [1.0, 2.0, 4.0], [1.0, 2.5, 3.0]))
    assert three["Slope"] == pytest.approx(0.6084182173184333, rel=1e-12)
    assert three["YIntercept"] == pytest.approx(0.7239529765322417, rel=1e-12)
    assert three["rsdr"] == pytest.approx(1.2457606247457425, rel=1e-12)
