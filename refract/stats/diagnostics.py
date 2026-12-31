"""The optional parts of an ANOVA report: tests of the residuals, the two models of the null hypothesis
compared by AICc, and the goodness of fit of a mixed model, with Prism's result keys (Prism 11.1,
E-anova-posttests)."""

from __future__ import annotations

import math

import numpy as np

from . import normality as NT
from ._scipy import special, stats
from .numeric import no_spread, stored
from .transforms import variable_letter

NULL_MODEL, FULL_MODEL = "Null H: Population means identical", "Alternative H: Distinct population means"


def _p(value: float, alpha: float) -> dict:
    ok = math.isfinite(value)
    return {"value": float(value) if ok else "undefined", "level": alpha, "isSignificant": bool(ok and value < alpha),
            "state": "P_VALUE_EQUAL"}


def residual_normality(residuals, alpha: float = 0.05) -> dict:
    """The four normality tests of an ordinary ANOVA's residuals."""
    r = np.asarray(residuals, float)
    out = {}
    for _, name, fn, nmin in NT.TESTS:
        if len(r) < nmin:
            out[name] = {"status": "TOO_FEW_POINTS"}
        elif no_spread(r):
            out[name] = {"status": "EQUAL_VALUES"}
        else:
            out[name] = fn(r, alpha)
    return out


def _ranks(v: np.ndarray) -> np.ndarray:
    """Mean ranks; values that differ in their last bits only (equal in exact arithmetic) share a rank."""
    top = float(np.abs(v).max(initial=0.0))
    return stats.rankdata(np.round(v / top, 11) if top > 0 else v)


def heteroscedasticity(predicted, residuals, alpha: float = 0.05) -> dict:
    """Spearman's rank correlation of the predicted values with the residuals' absolute values, with a
    one-tailed P value in the direction found (t approximation)."""
    rx, ry = _ranks(np.asarray(predicted, float)), _ranks(np.abs(np.asarray(residuals, float)))
    n = len(rx)
    if n < 3 or np.ptp(rx) == 0 or np.ptp(ry) == 0:
        return {"status": "INVALID"}
    r = float(np.corrcoef(rx, ry)[0, 1])
    p = 0.0 if abs(r) >= 1 else float(stats.t.sf(abs(r) * math.sqrt((n - 2) / (1 - r * r)), n - 2))
    return {"status": "VALID", "r": r, "pValue": _p(p, alpha), "pValueExactOneTailed": _p(math.nan, alpha),
            "pValueApproximateOneTailed": _p(p, alpha)}


def _aicc(ss: float, df: float, n: int) -> float:
    k = n - df + 1  # the parameters and the error variance
    if not (ss > 0 and n - k - 1 > 0):
        return math.nan
    return n * math.log(ss / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1)


def model_comparison(n: int, simple: tuple[float, float], full: tuple[float, float]) -> dict | None:
    """One mean for all groups against one mean per group, by AICc. simple, full: (sum of squares, df).
    None when an AICc is not defined (too few values, or no residual variation)."""
    a0, a1 = _aicc(*simple, n), _aicc(*full, n)
    if not (math.isfinite(a0) and math.isfinite(a1)):
        return None
    delta = a0 - a1
    p0 = float(special.expit(-delta / 2))

    def side(name, ss_df, aic, p):
        return {"status": "REGULAR", "name": name, "key": "", "ss": float(ss_df[0]), "df": float(ss_df[1]), "aic": aic,
                "probability": p}

    return {"status": "CALCULATED", "isRun": True, "preferredModelName": NULL_MODEL if p0 >= 0.5 else FULL_MODEL,
            "preferredModelKey": "", "simpleModel": side(NULL_MODEL, simple, a0, p0),
            "complexModel": side(FULL_MODEL, full, a1, 1 - p0),
            "summary": {"aicDifference": delta,
                        "probabilitiesRatio": math.exp(abs(delta) / 2) if abs(delta) < 1400 else "undefined"}}


def reml_fit(nll: float, n: int, p: int, variances: int, criteria: bool = False) -> dict:
    """Goodness of fit of a mixed model: nll its minimised criterion without the constant, p fixed parameters,
    variances estimated (the residual one too). criteria: AIC, AICc and BIC as well (one-way ANOVA)."""
    crit = nll + (n - p) / 2 * math.log(2 * math.pi)
    out = {"df": float(n - p - variances), "remlCriterion": stored(crit)}
    if criteria:
        k = p + variances
        out["AIC"] = 2 * crit + 2 * k
        out["AICc"] = out["AIC"] + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else "undefined"
        out["BIC"] = 2 * crit + k * math.log(n)
    return out


def requested(params: dict, predicted, residuals) -> dict:
    """The tests of an ordinary ANOVA's residuals that are asked for."""
    diag = (params.get("residuals") or {}).get("diagnostics") or {}
    out = {}
    if diag.get("normalityTests"):
        out["normalityTests"] = residual_normality(residuals)
    if diag.get("heteroscedasticityTests"):
        out["spearmanTestForHetroscedasticity"] = heteroscedasticity(predicted, residuals)  # sic, as Prism
    return out


def cell_labels(params: dict, at) -> list[str]:
    """The names of the values at (row, column) in the table itself ("B3"), of which the analysis may have
    only some data sets (_sets) and rows (_rows)."""
    sets, rows = params.get("_sets"), params.get("_rows")
    return [f"{variable_letter(sets[c] if sets else c)}{(rows[r] if rows else r) + 1}" for r, c in at]


def residual_sheets(params: dict, predicted, residuals, labels: list[str], grid: tuple | None = None) -> dict:
    """The tables behind the graphs of the residuals that are asked for (residuals.graphs), as Prism's result
    sheets of an ordinary one-way ANOVA. grid: (column titles, each value's (row, column)) for the heat map."""
    want = (params.get("residuals") or {}).get("graphs") or {}
    p, r = np.asarray(predicted, float), np.asarray(residuals, float)
    out: dict = {}
    if not len(r):
        return out

    def table(columns, *values):
        return {"columns": columns, "rows": [[float(v) for v in row] for row in zip(*values, strict=True)],
                "row_titles": list(labels)}

    if want.get("residualsPlot"):
        out["Residual plot"] = table(["Predicted Y", "Residual"], p, r)
    if want.get("homoscedasticityPlot"):
        out["Homoscedasticity plot"] = table(["Predicted Y", "Abs(Residual)"], p, np.abs(r))
    if want.get("qqPlot") and len(r) > 1:  # equal residuals share their mean rank
        q = r.mean() + r.std(ddof=1) * stats.norm.ppf((_ranks(r) - 0.5) / len(r))
        out["QQ plot"] = table(["Actual residual", "Predicted residual"], r, q)
    if want.get("heatMapPlot") and grid is not None:
        rows: list[list] = [[None] * len(grid[0]) for _ in range(max(i for i, _ in grid[1]) + 1)]
        for (i, j), v in zip(grid[1], r, strict=True):
            rows[i][j] = float(v)
        out["Heat map plot"] = {"columns": list(grid[0]), "rows": rows, "row_titles": None}
    return out


def _name(ident: dict) -> str:
    """A compared mean's name: its row and column, or its factors' levels."""
    levels = [str(e.get("value", "")) for e in (ident.get("var") or {}).get("factorList") or []]
    return ":".join(levels or [str(ident[k].get("title") or "") for k in ("row", "col") if k in ident])


def interval_sheet(params: dict, results: dict) -> dict:
    """The table behind the graph of the comparisons' confidence intervals, when it is asked for: each
    difference with its upper and lower limit. A multifactor ANOVA names the column otherwise (as Prism)."""
    pw = (params.get("postTests") or {}).get("pairwiseTests") or {}
    if not ((pw.get("graph") or {}).get("confidenceIntervals") or (params.get("graph") or {}).get("confidenceIntervals")):
        return {}
    rows, names = [], []

    def walk(o) -> None:
        if not isinstance(o, dict):
            return
        ci = o.get("meansDifferenceCI")
        if isinstance(ci, dict):
            d = o.get("meansDifference")
            if all(isinstance(v, (int, float)) for v in (d, ci.get("lower"), ci.get("upper"))):
                rows.append([float(d), float(ci["upper"]), float(ci["lower"])])
                names.append(" - ".join(_name((o.get(s) or {}).get("id") or {}) for s in ("sample1", "sample2")))
            return
        for v in o.values():
            walk(v)

    title = "Mean difference" if "multipleComparisons" in results else "Column means diff."
    walk({k: v for k, v in results.items() if k == "multipleComparisons" or k.endswith("Model")})
    return {"Mul. comp. CI plot": {"columns": [title, "Upper limit", "Lower limit"], "rows": rows,
                                   "row_titles": names}} if rows else {}
