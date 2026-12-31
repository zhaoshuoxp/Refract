"""Compare an observed distribution with the expected one (Prism: CHI2),
verified against Prism 11.1 (E-stats8e).

One column of counts (data.datasetID), one outcome per row. The expected
values are calc.outcomes' expectedCount (data.expectedValuesType COUNTS) or
expectedPercentage of the observed total (PERCENTAGES); when they do not add
up to the total (or 100 %), Prism still computes, with the status
INVALID_PARAMETER_EXPECTED_COUNTS / _PERCENTAGES.

  * CHI_SQUARE_TEST: sum (O - E)^2 / E, df = outcomes - 1.
  * an expected value of zero: no result, status INVALID_PARAMETER_EXPECTED_ZERO
    (verified, E-audit3); a negative or fractional observed count:
    INVALID_INPUT_DATA_DS_INVALID_VALUES, all zero: INVALID_INPUT_DATA_DS_VALUES_SUM_TO_ZERO
    (verified, E-audit4).
  * BINOMIAL_TEST (two outcomes): the exact binomial test of the first
    outcome's count, one-tailed in the direction observed, two-tailed by
    adding the outcomes no more likely than the one observed; each observed
    percentage with its interval (calc.ciMethod Wilson/Brown or
    Clopper-Pearson, 95 %).
"""

from __future__ import annotations

import math

from ._scipy import stats
from .roc import _prop_ci


def _p(v: float, alpha: float = 0.05) -> dict:
    return {"value": float(v), "level": alpha, "isSignificant": bool(v < alpha), "state": "P_VALUE_EQUAL"}


def _outcomes(outs: list[dict], rows: list[int]) -> list[dict]:
    """The outcome of each row with a count: the one that names the row (rowIdx, from 1), so that a row left out
    takes its expected value along; in order where rows were inserted or the outcomes name none."""
    named = {o["rowIdx"] - 1: o for o in outs if isinstance(o.get("rowIdx"), int)}
    if len(named) == len(outs) and all(r in named for r in rows):
        return [named[r] for r in rows]
    if len(outs) == len(rows):
        return outs
    return [named.get(r, {}) for r in rows] if named else outs


def observed_expected(params: dict, columns: list, row_titles: list[str] | None = None) -> dict:
    data, calc = params.get("data", {}), params.get("calc", {})
    i = (data.get("datasetID") or {}).get("col", {}).get("idx", 0)
    col = columns[i] if 0 <= i < len(columns) else (columns[0] if columns else [])
    at = [r for r, v in enumerate(col) if v is not None and math.isfinite(v)]
    obs = [float(col[r]) for r in at]
    # counts: whole numbers of zero or more, not all zero (verified, Prism 11.1, E-audit4: -1 and 1.5 are
    # INVALID_INPUT_DATA_DS_INVALID_VALUES, 0 and 0 INVALID_INPUT_DATA_DS_VALUES_SUM_TO_ZERO)
    if any(o < 0 or o != math.floor(o) for o in obs):
        return {"status": {"error": "INVALID_INPUT_DATA_DS_INVALID_VALUES", "warning": []}}
    if len(obs) < 2:  # one category: nothing to compare (Prism 11.1, E-audit5)
        return {"status": {"error": "INVALID_INPUT_DATA_DS_ONE_VALUE", "warning": []}}
    if not any(obs):
        return {"status": {"error": "INVALID_INPUT_DATA_DS_VALUES_SUM_TO_ZERO", "warning": []}}
    outs = _outcomes(calc.get("outcomes") or [], at)
    n = sum(obs)
    pct = data.get("expectedValuesType", "COUNTS") == "PERCENTAGES"
    exp = []
    for k in range(len(obs)):
        o = outs[k] if k < len(outs) else {}
        if pct:
            exp.append(n * float(o.get("expectedPercentage") or 0.0) / 100)
        else:
            exp.append(float(o.get("expectedCount") or 0.0))
    if any(e <= 0 for e in exp):
        # verified: an expected count of zero is refused whatever was observed there (1 or 0);
        # a negative one (not tried in Prism) is refused the same way
        return {"status": {"error": "INVALID_PARAMETER_EXPECTED_ZERO", "warning": []}}
    status = "VALID"
    if pct and not math.isclose(sum(float((outs[k] if k < len(outs) else {}).get("expectedPercentage") or 0)
                                    for k in range(len(obs))), 100.0, abs_tol=1e-6):
        status = "INVALID_PARAMETER_EXPECTED_PERCENTAGES"
    if not pct and not math.isclose(sum(exp), n, abs_tol=1e-6):
        status = "INVALID_PARAMETER_EXPECTED_COUNTS"
    test = calc.get("test", "CHI_SQUARE_TEST")
    out: dict = {"status": {"error": status, "warning": []}}
    rows = {}
    for k, (o, e) in enumerate(zip(obs, exp, strict=True)):
        title = (row_titles[at[k]] if row_titles and at[k] < len(row_titles) else "") or \
            (outs[k].get("rowTitle") if k < len(outs) else "")
        rows[f"row{at[k]}"] = {"id": {"row": {"idx": at[k], **({"title": title} if title else {})}},
                           "value": {"observedCount": o, "expectedCount": e, "observedPercentage": 100 * o / n,
                                     "expectedPercentage": 100 * e / n}}
    if test == "CHI_SQUARE_TEST":
        chi = sum((o - e) ** 2 / e for o, e in zip(obs, exp, strict=True))
        df = len(obs) - 1
        out["chiSquareTest"] = {"status": "VALID", "chiSquared": chi, "df": float(df),
                                "pValueTwoTailed": _p(stats.chi2.sf(chi, df))}
    elif test == "BINOMIAL_TEST":
        if len(obs) != 2:
            raise ValueError("the binomial test compares two outcomes: use the chi-square test for more")
        x, m = round(obs[0]), round(obs[0] + obs[1])
        p0 = exp[0] / (exp[0] + exp[1])
        side = "less" if x < m * p0 else "greater"
        out["binomialTest"] = {"status": "VALID",
                               "pValueOneTailed": _p(stats.binomtest(x, m, p0, alternative=side).pvalue),
                               "pValueTwoTailed": _p(stats.binomtest(x, m, p0).pvalue)}
        method = "CLOPPER_PEARSON" if "CLOPPER" in calc.get("ciMethod", "") else "WILSON_BROWN"
        z = stats.norm.ppf(0.975)
        for k, o in enumerate(obs):
            lo, hi = _prop_ci(method, round(o), m, z, 0.05)
            rows[f"row{at[k]}"]["value"]["ciOfObserved"] = {"lower": 100 * lo, "upper": 100 * hi, "level": 0.05}
    else:
        raise NotImplementedError(f"test {test}")
    out["outcomes"] = rows
    out["total"] = {"observedCount": n, "expectedCount": sum(exp), "observedPercentage": 100.0,
                    "expectedPercentage": 100.0}
    return out
