"""Three-way ANOVA (Prism: THREE_WAY_ANOVA) of a grouped table, with Prism's
result keys (verified against Prism 11.1, E-three-way).

The four data sets A, B, C, D cross two two-level factors - "AB vs CD" (A and
B against C and D) and "AC vs BD" - and the rows are the third factor. The
model holds the three main effects and every interaction; each term's sum of
squares is Type III (the full model against the model without it, with
effect coding), which for a balanced design equals the classic partition.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import diagnostics as DG
from . import three_way_rm as RM
from ._scipy import stats
from .numeric import no_spread, reference
from .three_way_compare import compare

TERMS = [  # (key, factors) in Prism's order
    ("rowFactor", ("r",)), ("colABCDFactor", ("a",)), ("colACBDFactor", ("b",)),
    ("rowFactorVsColABCDFactor", ("r", "a")), ("rowFactorVsColACBDFactor", ("r", "b")),
    ("colABCDFactorVsColACBDFactor", ("a", "b")), ("rowFactorVsColABCDFactorVsColACBDFactor", ("r", "a", "b")),
]


def _p(v: float, alpha: float) -> dict:
    return {"value": float(v), "level": alpha, "isSignificant": bool(v < alpha), "state": "P_VALUE_EQUAL"}


def _effect(levels: np.ndarray, k: int) -> np.ndarray:
    """Sum-to-zero coding of a factor with k levels: k - 1 columns."""
    out = np.zeros((len(levels), k - 1))
    for j in range(k - 1):
        out[:, j] = (levels == j).astype(float)
    out[levels == k - 1, :] = -1.0
    return out


def _sse(x: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ beta
    return float(r @ r)


def three_way(params: dict, columns: list, titles: list[str], row_titles: list[str] | None = None) -> dict:
    """columns: per data set (A, B, C, D) its replicate subcolumns, each a list over the rows."""
    design = params.get("experimentalDesign", "ORDINARY_ANOVA")
    if design != "ORDINARY_ANOVA" and design not in RM.WITHIN:
        raise NotImplementedError(f"three-way ANOVA design {design}")
    if len(columns) != 4:
        raise ValueError("three-way ANOVA needs four data sets (two levels of each column factor)")
    alpha = float(((((params.get("postTests") or {}).get("pairwiseTests") or {}).get("multipleComparisons") or {})
                   .get("statistical") or {}).get("options", {}).get("significanceLevel", 0.05))
    if all(len(ds) <= 1 for ds in columns):  # Prism: one value per cell is not analysed
        return {"status": {"error": "INVALID_DATA_TABLE_FORMAT_NO_REPLICATES", "warning": []}}
    n_rows = max((len(sub) for ds in columns for sub in ds), default=0)
    obs = []  # (row, a, b, y)
    for j, ds in enumerate(columns):
        for sub in ds:
            for r, v in enumerate(sub):
                if v is not None and isinstance(v, (int, float)) and math.isfinite(v):
                    obs.append((r, 0 if j < 2 else 1, j % 2, float(v)))
    per_cell: dict = {}
    for o in obs:
        per_cell[o[:3]] = per_cell.get(o[:3], 0) + 1
    if per_cell and max(per_cell.values()) <= 1:  # blank replicate columns: still one value per cell
        return {"status": {"error": "INVALID_DATA_TABLE_FORMAT_NO_REPLICATES", "warning": []}}
    rows_used = sorted({o[0] for o in obs})
    remap = {r: i for i, r in enumerate(rows_used)}
    kr = len(rows_used)
    if kr < 2 or not obs:
        return {"status": {"error": "NOT_ENOUGH_DATA", "warning": []}}
    if design != "ORDINARY_ANOVA":
        return _repeated(params, columns, rows_used, titles, row_titles, RM.WITHIN[design])
    lv = {"r": np.array([remap[o[0]] for o in obs]), "a": np.array([o[1] for o in obs]),
          "b": np.array([o[2] for o in obs])}
    ks = {"r": kr, "a": 2, "b": 2}
    y_raw = np.array([o[3] for o in obs])
    y = y_raw - reference(y_raw)  # sums of squares about a data value: translation invariant (E-audit6)
    coded = {f: _effect(lv[f], ks[f]) for f in lv}
    blocks = {}
    for key, fs in TERMS:
        cols = [np.prod(np.column_stack(c), axis=1) for c in itertools.product(*[coded[f].T for f in fs])]
        blocks[key] = np.column_stack(cols)
    full = np.column_stack([np.ones(len(y)), *blocks.values()])
    sse = _sse(full, y)
    n = len(y)
    rank_full = np.linalg.matrix_rank(full)
    df_res = n - rank_full
    cells: dict = {}
    for o, v in zip(obs, y_raw):
        cells.setdefault(o[:3], []).append(v)
    # the model holds every cell mean, so its residual is the variation within the cells: none when
    # every cell is constant (decided on the values as entered, not on a rounded residual)
    no_residual = all(no_spread(v) for v in cells.values())
    if no_residual:
        sse = 0.0
    label = _labels(params)
    fnames = {"colABCDFactor": label["a"], "colACBDFactor": label["b"], "rowFactor": label["r"]}
    ms_res = sse / df_res if df_res > 0 else math.nan
    table, ss_all = {}, []
    for key, fs in TERMS:
        reduced = np.column_stack([np.ones(len(y)), *(b for k, b in blocks.items() if k != key)])
        ss = max(_sse(reduced, y) - sse, 0.0) if not no_spread(y_raw) else 0.0
        # the columns the term adds beyond the others: fewer than its block when a cell is empty
        df = float(rank_full - np.linalg.matrix_rank(reduced))
        if df <= 0:  # a combination of row and data set has no values (Prism reports this status)
            return {"status": {"error": "INVALID_DATA_MISSING_TREATMENT_COMBINATION", "warning": []}}
        entry = {"name": " x ".join(label[f] for f in fs), "ss": ss, "df": df, "ms": ss / df}
        if df_res > 0 and ms_res > 0:
            f = (ss / df) / ms_res
            entry["fTest"] = {"status": "VALID", "f": f, "dfNumerator": df, "dfDenominator": float(df_res),
                              "pValue": _p(float(stats.f.sf(f, df, df_res)), alpha)}
        table[key] = entry
        ss_all.append(ss)
    if no_residual and df_res > 0:  # no error to test against: the model's status and names only (E-audit6)
        return {"status": {"error": "VALID", "warning": []}, "ordinaryAnovaModel": {"status": "VALID", "factorNames": fnames}}
    total = float(((y - y.mean()) ** 2).sum())  # % of the total variation (unbalanced too: verified)
    for key, _ in TERMS:
        table[key] = {k: v for k, v in table[key].items() if k != "fTest"} | \
            {"variation": 100 * table[key]["ss"] / total if total else 0.0} | \
            ({"fTest": table[key]["fTest"]} if "fTest" in table[key] else {})
    table["residual"] = {"ss": sse, "df": float(df_res), "ms": ms_res}
    balanced = _balanced(obs, remap, kr)
    model = {"status": "VALID", "factorNames": fnames, "anovaTable": table}
    # the residuals' tests, as after a two-way ANOVA (Prism's output for this analysis was not available)
    pred = np.array([float(np.mean(cells[o[:3]])) for o in obs])
    model.update(DG.requested(params, pred, y_raw - pred))
    if (params.get("report") or {}).get("means"):
        model["means"] = _means(obs, remap, rows_used, titles, row_titles)
    if (params.get("postTests") or {}).get("type") == "PAIRWISE_TESTS" and df_res > 0:
        mc = compare(params["postTests"].get("pairwiseTests") or {}, _array(columns, rows_used), titles, rows_used, row_titles,
                     error=(ms_res, float(df_res)))
        if mc is not None:
            model["multipleComparisons"] = mc
    model["dataSummary"] = {"rowCount": n_rows, "isBalancedDesign": balanced}
    sheets = DG.residual_sheets(params, pred, y_raw - pred, DG.cell_labels(params, [(o[0], 2 * o[1] + o[2]) for o in obs]))
    return {"status": {"error": "VALID", "warning": []}, "ordinaryAnovaModel": model, **({"_tables": sheets} if sheets else {})}


def _labels(params: dict) -> dict:
    names = params.get("factorNames") or {}
    return {"r": names.get("rowFactor", "Row factor"), "a": names.get("colABCDFactor", "(AB vs CD)"),
            "b": names.get("colACBDFactor", "(AC vs BD)")}


def _array(columns: list, rows_used: list) -> np.ndarray:
    """x[row, "AB vs CD" level, "AC vs BD" level, replicate], NaN where there is no value."""
    x = np.full((len(rows_used), 2, 2, max(len(ds) for ds in columns)), np.nan)
    for j, ds in enumerate(columns):
        for s, sub in enumerate(ds):
            for i, r in enumerate(rows_used):
                v = sub[r] if r < len(sub) else None
                if isinstance(v, (int, float)) and math.isfinite(v):
                    x[i, j // 2, j % 2, s] = float(v)
    return x


def _repeated(params: dict, columns: list, rows_used: list, titles: list[str], row_titles, w: str) -> dict:
    """The repeated-measures designs (three_way_rm): w, the factors within subjects."""
    x = _array(columns, rows_used)
    if not np.isfinite(x).any(axis=3).all():
        return {"status": {"error": "INVALID_DATA_MISSING_TREATMENT_COMBINATION", "warning": []}}
    rm, report = params.get("repeatedMeasures") or {}, params.get("report") or {}
    # one matched factor with two levels has no sphericity to assume: Prism turns the option on (verified)
    sph = bool(rm.get("assumeSphericity", False)) or w in ("a", "b") or (w == "r" and len(rows_used) == 2)
    label = _labels(params)
    fit = strata = None
    fnames = {"colABCDFactor": label["a"], "colACBDFactor": label["b"], "rowFactor": label["r"],
              "matchedFactor": (params.get("factorNames") or {}).get("matchedFactor", "Subject")}
    lines, groups = RM.arrange(x, w)
    if len(lines) <= len(set(groups)):  # one subject in each group: nothing to test against
        return {"status": {"error": "INVALID_DATA_TABLE_FORMAT_NO_REPLICATES", "warning": []}}
    if np.isnan(lines).any():
        body, fit, warn = RM.mixed(x, w, sph, rm.get("removeNonPositiveRandomEffects", True))
        key, missing, n_sub = "repeatedMeasuresRemlAnovaModel", fit["missing"], fit["n_sub"]
        if report.get("goodnessOfFit"):
            body["goodnessOfFit"] = fit["goodness"]
        cell = {(i, a, b): float(fit["row"]((i, a, b)) @ fit["beta"])
                for i in range(len(rows_used)) for a in (0, 1) for b in (0, 1)}
    else:
        table, strata, n_sub = RM.complete(x, w, sph)
        body, warn, key, missing = {"anovaTable": table}, [], "repeatedMeasuresGlmAnovaModel", 0
        cell = {(i, a, b): float(np.nanmean(x[i, a, b])) for i in range(len(rows_used)) for a in (0, 1) for b in (0, 1)}
    model = {"status": "VALID", "factorNames": fnames, **body}
    if report.get("means"):
        obs = [(rows_used[i], a, b, v) for (i, a, b), v in cell.items()]
        model["means"] = _means(obs, {r: i for i, r in enumerate(rows_used)}, rows_used, titles, row_titles)
    if (params.get("postTests") or {}).get("type") == "PAIRWISE_TESTS":
        mc = compare(params["postTests"].get("pairwiseTests") or {}, x, titles, rows_used, row_titles, w=w, sphericity=sph,
                     strata=strata, fit=fit)
        if mc is not None:
            model["multipleComparisons"] = mc
    model["dataSummary"] = {"rowCount": len(rows_used), "matchedCount": n_sub, "missingCount": missing}
    return {"status": {"error": "VALID", "warning": warn}, key: model}


def _balanced(obs, remap, kr) -> bool:
    counts: dict = {}
    for o in obs:
        counts[(remap[o[0]], o[1], o[2])] = counts.get((remap[o[0]], o[1], o[2]), 0) + 1
    return len(counts) == kr * 4 and len(set(counts.values())) == 1


def _means(obs, remap, rows_used, titles, row_titles) -> dict:
    """Prism's means: unweighted means of the cell means (verified with missing values). A level of
    "AB vs CD" is named by data set A or C, of "AC vs BD" by A or B."""
    cells: dict = {}
    for r, a, b, v in obs:
        cells.setdefault((remap[r], a, b), []).append(v)
    cm = {k: float(np.mean(v)) for k, v in cells.items()}

    def mean(pred):
        vals = [v for k, v in cm.items() if pred(k)]
        return float(np.mean(vals)) if vals else math.nan

    def col(j):
        return {"col": {"title": titles[j] if j < len(titles) else "", "idx": j}}

    def row(i):
        r = rows_used[i]
        return {"row": {"idx": r, "title": (row_titles[r] if row_titles and r < len(row_titles) else "")}}

    a_ids, b_ids = (col(0), col(2)), (col(0), col(1))
    rows = range(len(rows_used))
    return {
        "total": mean(lambda k: True),
        "rows": {f"row{i}": {"id": row(i), "value": mean(lambda k, i=i: k[0] == i)} for i in rows},
        "colsABCD": {f"a{a}": {"id": a_ids[a], "value": mean(lambda k, a=a: k[1] == a)} for a in (0, 1)},
        "colsACBD": {f"b{b}": {"id": b_ids[b], "value": mean(lambda k, b=b: k[2] == b)} for b in (0, 1)},
        "colsABCDRows": {f"a{a}": {"id": a_ids[a], "value": {
            f"row{i}": {"id": row(i), "value": mean(lambda k, a=a, i=i: k[1] == a and k[0] == i)} for i in rows}}
            for a in (0, 1)},
        "colsACBDRows": {f"b{b}": {"id": b_ids[b], "value": {
            f"row{i}": {"id": row(i), "value": mean(lambda k, b=b, i=i: k[2] == b and k[0] == i)} for i in rows}}
            for b in (0, 1)},
        "colsABCDColsACBD": {f"a{a}": {"id": a_ids[a], "value": {
            f"b{b}": {"id": b_ids[b], "value": mean(lambda k, a=a, b=b: k[1] == a and k[2] == b)} for b in (0, 1)}}
            for a in (0, 1)},
        "cells": {f"a{a}": {"id": a_ids[a], "value": {f"b{b}": {"id": b_ids[b], "value": {
            f"row{i}": {"id": row(i), "value": cm.get((i, a, b), math.nan)} for i in rows}} for b in (0, 1)}}
            for a in (0, 1)},
    }
