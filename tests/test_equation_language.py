"""The equation language, the library of equations and what is said of an equation that cannot be used.
Function values and estimates: Prism 11.1 on synthetic data (tests/equation_language.json)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from refract.stats import engine, report
from refract.stats import equations as EQ
from refract.stats.catalog import build, by_key
from refract.stats.equation import EquationError, Model, parts, problem

REF = json.loads(Path(__file__).with_name("equation_language.json").read_text())


@pytest.mark.parametrize("name", REF["functions"])
def test_functions_are_prisms(name):
    text, x, want = REF["functions"][name]
    for a, b in zip(Model(f"Y=B0+{text}\r\n", ["B0"])(x, [0.0]), want, strict=True):
        assert (not math.isfinite(a)) if b is None else a == pytest.approx(b, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize(("text", "at_2"), [
    ("2^3^X", 64.0), ("-X^2", -4.0), ("2^-X", 0.25), ("1/X/2", 0.25), ("[X+1]*{X+2}", 12.0), ("1.5e1*X", 30.0),
    ("X MOD 3 + 1", 3.0), ("IF(NOT X<3,1,2)", 1.0), ("IF(NOT(X<3),1,2)", 2.0), ("IF(X<3 OR X>5 AND X>9,1,2)", 1.0), ("exp(ln(X))", 2.0), ("ROUND(-X-0.5,0)", -3.0)])
def test_operators(text, at_2):
    assert float(Model(f"Y={text}", [])(np.array([2.0]), [])[0]) == pytest.approx(at_2)


def test_lines_for_chosen_data_sets():
    text = "<A>k=2\r\n<~A>k=3 ; the others\r\nY=k*X + \\\r\n  B0\r\n"
    assert parts(text) == (["B0"], ["k"])
    assert [float(Model(text, ["B0"], d)(1.0, [10.0])) for d in range(3)] == [12.0, 13.0, 13.0]
    stepped = "<A:C,2>Y=B0\r\n<B>Y=B1\r\n<D>Y=B0+B1\r\n"
    assert [float(Model(stepped, ["B0", "B1"], d)(1.0, [1.0, 5.0])) for d in range(4)] == [1.0, 5.0, 1.0, 6.0]
    with pytest.raises(EquationError, match="no line gives Y"):
        Model(stepped, ["B0", "B1"], 4)


@pytest.mark.parametrize(("text", "why"), [
    ("", "there is no equation"), ("A+B*X", "not of the form name = expression"), ("Z=A*X", "no line gives Y a value"),
    ("Y=A*(X+1", "is missing"), ("Y=A*X)", "not opened"), ("Y=2X+A", "an operator is missing"), ("Y=FOO(X)*A", "is not a function"),
    ("Y=LN*A", "needs its values in brackets"), ("Y=A+Y", "cannot be used in it"), ("Y=k*A\r\nk=X", "before the line that gives it a value"),
    ("Y=A*X\r\nY=B", "given a value twice"), ("X=A\r\nY=X", "cannot be given a value"), ("Y=A+ABCDEFGHIJKLMN*X", "longer than 13"),
    ("Y=ARCTAN2(X)*A", "takes 2 values"), ("Y=A*X $ 2", "cannot read"), ('Y=A*ZDIST(X,"up")', "the tail is"), ("Y=A*", "missing at the end")])
def test_what_is_wrong_is_said_in_one_line(text, why):
    with pytest.raises(EquationError, match=why) as e:
        parts(text)
    assert "\n" not in str(e.value) and len(str(e.value)) < 120


def fit(equation, x, y, **options):
    choice = by_key("nonlinear")
    content = build(choice, {"equation": equation, **options})
    content["model"].update(EQ.model(equation, list(range(len(y)))))
    return content, engine.compute("NONLINEAR_REGRESSION", content, y, list("ABCD")[:len(y)], None, x)


def test_an_equation_that_cannot_be_read_is_reported_and_explained():
    bad = {**EQ.EQUATIONS["line"], "definition": "Y=YIntercept + Slope*FOO(X)\r\n"}
    content, r = fit(bad, [1.0, 2.0, 3.0], [[[1.0, 2.0, 4.0]]])
    assert r == {"status": {"error": "INVALID_EQUATION", "warning": []}}
    assert "FOO is not a function" in report.text(report.build(r, content))
    wrong = {**EQ.EQUATIONS["line"], "transforms": [{"name": "Half", "definition": "Slope/Other", "ciMethod": "SYMMETRICAL"}]}
    assert problem(wrong).startswith("Half: ")


def test_a_parameter_the_lines_of_a_data_set_do_not_use():
    eq = {**EQ.EQUATIONS["line"], "definition": "<A>Y=B0+B1*X\r\n<B>Y=B0+B2*X\r\n", "parameters": ["B0", "B1", "B2"],
          "initialValueRules": {p: {"value": 1.0, "rule": "VALUE"} for p in ("B0", "B1", "B2")}}
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    _, r = fit(eq, x, [[[1.0, 3.1, 4.9, 7.2, 8.9]], [[2.0, 1.4, 1.1, 0.4, 0.1]]])
    a, b = (r["models"][k]["value"]["parameters"] for k in ("col0", "col1"))
    assert a["B2"] == {"status": "UNDEFINED_ON_DS", "dsList": [0]} and b["B1"] == {"status": "UNDEFINED_ON_DS", "dsList": [1]}
    assert a["B1"]["estimate"] == pytest.approx(np.polyfit(x, [1.0, 3.1, 4.9, 7.2, 8.9], 1)[0], rel=1e-8)
    assert r["models"]["col0"]["value"]["goodnessOfFit"]["df"] == 3.0  # not counted


@pytest.mark.parametrize("key", REF["library"])
def test_library_equations(key):
    e, ref = EQ.EQUATIONS[key], REF["library"][key]
    assert problem(e, range(len(ref["y"]))) is None
    assert parts(e["definition"]) == (e["parameters"], e["intermediateVariables"])  # Prism needs this order
    assert set(e["initialValueRules"]) == set(e["parameters"])
    assert {r["rule"] for r in e["initialValueRules"].values()} <= set(EQ.RULES)
    assert EQ.known(e) == key
    _, r = fit(key, ref["x"], [[y] for y in ref["y"]])
    assert r["status"]["error"] == "VALID"
    if "estimates" not in ref:  # fits two data sets together; not compared with Prism
        assert next(iter(r["models"].values()))["value"]["status"] == "COMPLETED"
        return
    m = next(iter(r["models"].values()))["value"]
    assert m["status"] == ref["status"]
    for n, want in ref["estimates"].items():
        got = m["parameters"][n].get("estimate")
        assert got == pytest.approx(want, rel=2e-5, abs=1e-7) if want is not None else not isinstance(got, float), n
