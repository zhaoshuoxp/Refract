"""Layer 2 - the decision rules behind every significance flag, star and discovery.

Written after the CI demonstration of the fourth review's integration: an injected "P <= alpha" in the
uncorrected branch of the shared decision rule passed every other check, because no case put a P value
exactly on its threshold. These tests pin the rules at the threshold itself and check, for every
catalog entry and every option of its dialog, that each stored flag agrees with its own number.

Rules (Prism 11.1, docs/experiments.md E-audit6, H24):
* significant: P < alpha, strictly (an adjusted P equal to alpha is not significant);
* discovery (FDR): q <= Q (the Benjamini-Hochberg rule p(i) <= i Q / m);
* in a family of P values (multiple t tests, a stack of P values) the raw P's flag carries the
  family's decision (adjusted P or q value), not its own comparison with a level;
* summaries and graph stars: "ns" exactly when not significant, otherwise stars by the P value's size
  (GP style: < 0.0001 ****, < 0.001 ***, < 0.01 **, else *).
"""

from __future__ import annotations

import math

import pytest

from refract.stats import catalog, engine, report
from refract.stats.multiple_t import correct, decisions
from tools.audit.golden import variants

from .support import case, catalog_keys, is_domain_refusal, run

ALPHA = 0.05
BELOW = math.nextafter(ALPHA, 0.0)
ABOVE = math.nextafter(ALPHA, 1.0)


def _num(v) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)


def flag_problems(tree) -> list[str]:
    """Every stored decision that disagrees with its number and level."""
    out: list[str] = []

    def family(d: dict):
        """The decision of a family member: its adjusted P value's or q value's flag."""
        adj, q = d.get("pValueAdjusted"), d.get("qValue")
        if isinstance(adj, dict) and "isSignificant" in adj:
            return bool(adj["isSignificant"])
        if isinstance(q, dict) and "isDiscovery" in q:
            return bool(q["isDiscovery"])
        return None

    def walk(d, path: str, fam):
        if isinstance(d, list):
            for i, v in enumerate(d):
                walk(v, f"{path}[{i}]", fam)
            return
        if not isinstance(d, dict):
            return
        here = family(d)
        if here is not None:
            fam = here
        value, level = d.get("value"), d.get("level")
        if "isDiscovery" in d and _num(value) and _num(level) and bool(d["isDiscovery"]) != (value <= level):
            out.append(f"{path}: q {value} vs Q {level} -> isDiscovery {d['isDiscovery']}")
        if "isSignificant" in d and _num(value):
            last = path.rsplit("/", 1)[-1]
            if fam is not None and last == "pValue":
                # the raw P of a family member (multiple t tests, P value stacks) carries the family's
                # decision; a post test's pValueIndividual is its own comparison
                want = fam
            elif _num(level):
                want = value < level
            else:
                want = None
            if want is not None and bool(d["isSignificant"]) != want:
                out.append(f"{path}: P {value} vs level {level} -> isSignificant {d['isSignificant']}")
        for k, v in d.items():
            walk(v, f"{path}/{k}", fam if k not in ("pValueAdjusted", "qValue") else None)

    walk(tree, "", None)
    return out


def _all_variants():
    for key in catalog_keys():
        for name, opts in variants(key):
            yield key, name, opts


VARIANTS = list(_all_variants())


@pytest.mark.parametrize("key,name,opts", VARIANTS, ids=[f"{k}[{n}]" for k, n, _ in VARIANTS])
def test_every_stored_decision_follows_its_threshold(key, name, opts):
    _, t, sets, _ = case(key)
    try:
        res = run(t, key, sets, **opts)
    except Exception as exc:  # noqa: BLE001 - only a domain refusal is acceptable
        assert is_domain_refusal(exc), f"{type(exc).__name__}: {exc}"
        return  # no decision (layer 5 and the golden snapshot record refusals)
    assert flag_problems(res) == []


@pytest.mark.parametrize("ps,expected", [([ALPHA, BELOW, ABOVE, 0.0, 1.0], [False, True, False, True, False])])
def test_uncorrected_decision_is_strict(ps, expected):
    cor = correct(ps, {"type": "NO_CORRECTION", "noCorrection": {"options": {"significanceLevel": ALPHA}}})
    assert decisions(cor, ps) == expected


def test_adjusted_decision_is_strict_at_alpha():
    # Bonferroni-Dunn of 0.025 and 0.4: the adjusted 0.025 is exactly 0.05 -> not significant (Prism)
    ps = [0.025, 0.4]
    cor = correct(ps, {"type": "STATISTICAL", "statistical": {"test": "BONFERRONI_DUNN",
                                                               "options": {"significanceLevel": ALPHA}}})
    assert cor["adjusted"][0] == ALPHA
    assert decisions(cor, ps) == [False, False]
    ps2 = [BELOW / 2, 0.4]
    cor2 = correct(ps2, {"type": "STATISTICAL", "statistical": {"test": "BONFERRONI_DUNN",
                                                                 "options": {"significanceLevel": ALPHA}}})
    assert decisions(cor2, ps2) == [True, False]


def test_fdr_discovery_includes_q_equal_to_Q():
    cor = {"fdr": True, "q": [0.01, math.nextafter(0.01, 1.0), 0.005], "alpha": 0.01}
    assert decisions(cor, [0.0, 0.0, 0.0]) == [True, False, True]


@pytest.mark.parametrize("method", ["NO_CORRECTION", "BONFERRONI_DUNN"])
def test_p_value_stack_flags_at_the_threshold(method):
    """Through the engine: a stack of P values that sit on and beside the threshold."""
    c = catalog.by_key("p_values")
    params = catalog.build(c, {"method": "BONFERRONI_SIDAK"})
    if method == "NO_CORRECTION":
        params["multipleComparisons"] = {"type": "NO_CORRECTION",
                                         "noCorrection": {"options": {"significanceLevel": ALPHA}}}
        ps, want = [ALPHA, BELOW, ABOVE], [False, True, False]
    else:
        params["multipleComparisons"] = {"type": "STATISTICAL", "statistical": {
            "test": "BONFERRONI_DUNN", "options": {"significanceLevel": ALPHA}}}
        ps, want = [0.025, 0.4], [False, False]
    out = engine.compute("MULTIPLE_COMPARISONS", params, [ps], ["P"])
    rows = [out["rows"][f"row{i}"]["value"] for i in range(len(ps))]
    assert [r["pValue"]["isSignificant"] for r in rows] == want
    assert flag_problems(out) == []


GP = report.Style(p_style="P_VALUE_STYLE_GP")
APA = report.Style(p_style="P_VALUE_STYLE_APA")


@pytest.mark.parametrize("p,gp,apa", [
    (0.0, "****", "***"), (math.nextafter(0.0001, 0.0), "****", "***"), (0.0001, "***", "***"),
    (math.nextafter(0.001, 0.0), "***", "***"), (0.001, "**", "**"), (math.nextafter(0.01, 0.0), "**", "**"),
    (0.01, "*", "*"), (BELOW, "*", "*"), (ALPHA, "ns", "ns"), (0.5, "ns", "ns"),
])
def test_stars_at_every_cut_point(p, gp, apa):
    assert report.stars(p, GP) == gp
    assert report.stars(p, APA) == apa


@pytest.mark.parametrize("p,sig,expected", [
    (0.03, True, "*"), (0.03, False, "ns"), (0.0005, True, "***"), (0.0005, False, "ns"),
    (ALPHA, True, "*"),  # a P the analysis counted as significant keeps at least one star
    (0.2, False, "ns"),
])
def test_summary_follows_the_decision(p, sig, expected):
    assert report.summary({"value": p, "level": ALPHA, "isSignificant": sig}, GP) == expected
