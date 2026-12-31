"""Regression, PCA and generated curves at their edges: nearly equal predictors, exact fits, constants,
infinite slopes; and choices of the dialogs that must be kept."""

from __future__ import annotations

import math

import numpy as np
import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, simulate, stepwise
from refract.stats import inputs as INP
from refract.stats import terms as TM


def table(**cols) -> DataTable:
    n = max(map(len, cols.values()))
    return DataTable("T", "multivariable", "y_single", [
        DataSet(t, [[repr(float(v)) if isinstance(v, int | float) else str(v) for v in c]]) for t, c in cols.items()], n)


def run(key, t, **options):
    ch, sets = catalog.by_key(key), list(range(len(t.datasets)))
    content = catalog.build(ch, {**catalog.initial(ch, t), **options}, t, sets)
    return content, INP.run(ch.analysis_class, content, t, sets)


def fitted(result, field="estimate"):
    pars = result["models"]["Model 1"]["model"]["parameters"].values()
    return {p["variableName"]: p.get(field) for p in pars}


def heights(digits=4, n=24):
    r = np.random.default_rng(0)
    cm = r.normal(170, 10, n).round(1)
    return r, cm.tolist(), (cm / 2.54).round(digits).tolist()


TWO = [["INTERCEPT", []], ["ADDITIVE", [1]], ["ADDITIVE", [2]]]


@pytest.mark.parametrize("digits", [3, 5])
@pytest.mark.parametrize("key", ["poisson", "mv_logistic", "cox"])
def test_nearly_equal_predictors_end_in_a_result(key, digits):
    r, cm, inch = heights(digits)
    n = len(cm)
    if key == "cox":
        event = [1.0, 0.0, *(float(v) for v in r.uniform(size=n - 2) < 0.7)]
        t = table(T=np.ceil(r.exponential(9, n)).tolist(), E=event, X=cm, Z=inch)
        args = ("cox", t, {"time": 0, "event": 1, "terms": [["ADDITIVE", [2]], ["ADDITIVE", [3]]]})
    elif key == "poisson":
        args = ("mv_linear", table(Y=r.poisson(3, n).tolist(), X=cm, Z=inch), {"y": 0, "family": "POISSON", "terms": TWO})
    else:
        args = (key, table(Y=[float(v) for v in r.uniform(size=n) < 0.5], X=cm, Z=inch), {"y": 0, "terms": TWO})
    profile = run(*args[:2], ci="PROFILE_LIKELIHOOD", **args[2])[1]
    wald = run(*args[:2], ci="WALD", **args[2])[1]
    for name, est in fitted(profile).items():
        assert est == pytest.approx(fitted(wald)[name], rel=1e-6)
        ci = fitted(profile, "ci")[name]
        assert ci["lower"] < est < ci["upper"]


def test_a_year_and_its_square_are_fitted():
    r = np.random.default_rng(3)
    year = [2000.0 + i for i in range(24)]
    t = table(T=np.ceil(r.exponential(9, 24)).tolist(), E=[1.0, 0.0] + [1.0] * 22, X=year)
    _, out = run("cox", t, ci="WALD", time=0, event=1, terms=[["ADDITIVE", [2]], ["TRANSFORM_X2", [2]]])
    centred = table(T=t.datasets[0].subcolumns[0], E=[1.0, 0.0] + [1.0] * 22, X=[v - 2011.5 for v in year])
    _, same = run("cox", centred, ci="WALD", time=0, event=1, terms=[["ADDITIVE", [2]], ["TRANSFORM_X2", [2]]])
    assert fitted(out)["X^2"] == pytest.approx(fitted(same)["X^2"], rel=1e-6)


@pytest.mark.parametrize("key", ["mv_linear", "mv_logistic", "cox"])
def test_equal_predictors_are_named_as_the_reason(key):
    r, cm, _ = heights()
    if key == "cox":
        t = table(T=np.ceil(r.exponential(9, 24)).tolist(), E=[1.0, 0.0] * 12, X=cm, Z=[v / 2.54 for v in cm])
        o = {"time": 0, "event": 1, "terms": [["ADDITIVE", [2]], ["ADDITIVE", [3]]]}
    else:
        t, o = table(Y=[1.0, 0.0] * 12, X=cm, Z=[v / 2.54 for v in cm]), {"y": 0, "terms": TWO}
    with pytest.raises(ValueError, match=r"constant|duplicates"):
        run(key, t, **o)


@pytest.mark.parametrize("k", [0.5, 1.5])
def test_the_typed_power_of_the_weights_is_used(k):
    r = np.random.default_rng(1)
    x = r.uniform(1, 9, 30)
    t = table(Y=(3 + 2 * x + r.normal(0, 0.1 * x)).tolist(), X=x.tolist())
    terms = [["INTERCEPT", []], ["ADDITIVE", [1]]]
    content, out = run("mv_linear", t, y=0, terms=terms, weight="YK", weight_k=k)
    assert content["model"]["weighting"] == {**content["model"]["weighting"], "type": "YK", "k": k}
    assert fitted(out) != fitted(run("mv_linear", t, y=0, terms=terms, weight="Y2")[1])


def test_candidates_that_cannot_be_fitted_are_named():
    r = np.random.default_rng(2)
    a, b = r.normal(size=20), r.normal(size=20)
    t = table(Y=(a + b).tolist(), A=a.tolist(), B=b.tolist())
    content, _ = run("mv_linear", table(Y=(a + b + 0.1 * r.normal(size=20)).tolist(), A=a.tolist(), B=b.tolist()), y=0, terms=TWO)
    cols = [d.subcolumns[0] for d in t.datasets]
    found, steps = stepwise.choose("MULTIPLE_LINEAR_REGRESSION", content, cols, ["Y", "A", "B"],
                                   [["ADDITIVE", [1]], ["ADDITIVE", [2]]], direction="FORWARD")
    assert len(found) == 1 and steps[-1].action.startswith("Not tried: the fit is exact")
    assert steps[-1].term in ("A", "B") and [steps[-1].term] != [steps[1].term]


def test_a_variable_of_one_level_adds_nothing():
    r = np.random.default_rng(4)
    a = r.normal(size=12)
    t = table(Y=(a + r.normal(size=12)).tolist(), A=a.tolist(), G=["one"] * 12)
    _, out = run("mv_linear", t, y=0, terms=TWO)
    assert list(fitted(out)) == ["Intercept", "A"]


def test_the_correction_of_survival_comparisons_is_read_back():
    t = table(T=[1.0, 2, 3, 4, 5, 6], E=[1.0] * 6, G=["a", "b", "c"] * 2)
    ch = catalog.by_key("mv_survival")
    v = {**catalog.initial(ch, t), "x": 0, "y": 1, "factor": 2, "post": "ALL_VS_ALL", "test": "BONFERRONI_DUNN"}
    assert catalog.options_of(ch, catalog.build(ch, v, t, [0, 1, 2]))["test"] == "BONFERRONI_DUNN"


def test_pca_refuses_a_constant_that_is_not_exact():
    r = np.random.default_rng(5)
    with pytest.raises(ValueError, match="C does not vary"):
        run("pca", table(A=r.normal(size=10).tolist(), B=r.normal(size=10).tolist(), C=[0.1] * 10))


@pytest.mark.parametrize("kept", [2, 2.0, "2", "2.0"])
def test_a_reference_level_that_is_a_number(kept):
    info = [{"variable": {"col": {"idx": 0}}, "variableType": "CATEGORICAL", "referenceLevelType": "MANUAL",
             "referenceLevelValue": kept}]
    assert [lv for _, lv in TM.coding(0, [["1", "2", "3"]], info)] == ["1", "3"]


@pytest.mark.parametrize(("text", "first", "second"), [
    ("Y=sqrt(X)", None, None), ("Y=X^2.5", 0.0, None), ("Y=X^2", 0.0, 2.0),
    ("Y=round(X + 0.5)", None, None), ("Y=IF(X<0, 1, 3)", None, None), ("Y=abs(X)", 0.0, None), ("Y=1/0", None, None)])
def test_slopes_that_do_not_exist_are_blank(text, first, second):
    c = simulate.Curve({"definition": text, "parameters": []}, {}, 10.0)
    x = np.array([0.0, 2.25])
    with np.errstate(all="ignore"):
        got = [float(c.slope(x)[0]), float(c.curvature(x)[0])]
    for v, want in zip(got, (first, second), strict=True):
        assert math.isnan(v) if want is None else v == pytest.approx(want, abs=1e-4)


def test_parallel_analysis_of_centred_variables_keeps_their_spread():
    """Prism 11.1 simulates centred variables with each one's own SD (E-pca-centred: 396.81, 16.76, 3.27, 0.85)."""
    r = np.random.default_rng(3)
    cols = {n: r.normal(0, s, 30).tolist() for n, s in zip("ABCD", (1.0, 2.0, 5.0, 20.0), strict=True)}
    t = table(**cols)

    def mean(**changed):
        content, _ = run("pca", t)
        content["calc"].update(method="PARALLEL_ANALYSIS", **changed)
        found = []

        def look(o):
            if isinstance(o, dict):
                if "parallelAnalysisValue" in o:
                    found.append(o["parallelAnalysisValue"]["value"])
                for v in o.values():
                    look(v)
            elif isinstance(o, list):
                for v in o:
                    look(v)

        look(INP.run("PCA", content, t, list(range(len(t.datasets)))))
        return found

    own = sorted((np.var(c, ddof=1) for c in cols.values()), reverse=True)
    assert mean(transform="CENTER_DATA") == pytest.approx(own, rel=0.25)
    assert sum(mean(transform="STANDARDIZE_DATA")) == pytest.approx(4.0, rel=0.02)
