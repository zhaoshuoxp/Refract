"""Interpolate a standard curve (Prism: INTERPOLATION): fit the model to the
rows that have an X (refract.stats.nonlinear, the same fit as a nonlinear
regression), then read off X for each row that has a Y but no X - the
unknowns (verified against Prism 11.1, E-stats8b).

Results as Prism gives them: the fit per data set, its tests when asked
(diagnostics), each data set's counts in a top-level dataSummary, and the
table of interpolated X values (unknown Y as entered, X read off, with its
confidence interval when asked: refract.stats.fit_tables).
"""

from __future__ import annotations

import numpy as np

from . import fit_diagnostics as FD
from . import fit_tables as FT
from . import nonlinear as NL
from . import nonlinear_global as NLG
from .fit_tables import limits  # noqa: F401 - used by callers of this module


def replicates_test(xs: np.ndarray, ys: np.ndarray, fitted: np.ndarray, k: int, alpha: float = 0.05) -> dict:
    """The replicates (lack-of-fit) test of an unweighted fit (fit_diagnostics.replicates_test)."""
    out = FD.replicates_test(xs, ys, fitted, k, alpha)
    return {"status": "NOT_ENOUGH_DATA"} if out["status"] == "INVALID" else out


def interpolate(params: dict, x: list, columns: list, titles: list[str], data_format: str) -> dict:
    """columns: per data set its subcolumns [sub][row]; x: X per row (None: an unknown)."""
    eq = params["model"]["equation"]
    names = list(eq["parameters"])
    if "confidence" not in params:  # Prism's interpolation reports asymptotic (symmetrical) intervals
        level = (params.get("graph", {}).get("curveBands") or {}).get("level", 95.0)
        params = {**params, "confidence": {"ciMethod": "ASYMPTOTIC", "confidenceLevel": level}}
    # the unknowns are always read off, one below the other (the side-by-side table is ignored, verified)
    params = {**params, "interpolation": {**(params.get("interpolation") or {}), "enabled": True, "xOutputFormat": FT.STACKED}}
    xv = list(x or [])
    kept = [i for i, subs in enumerate(columns) if NL.has_points(params, xv, subs, data_format)]
    if FT.wrong_equation(params, kept or [0]):
        return {"status": {"error": "INVALID_EQUATION", "warning": []}}
    if FT.not_counts(params, xv, [columns[i] for i in kept], data_format):
        return {"status": {"error": "INVALID_DATA_POISSON", "warning": []}}
    if len(kept) == len(columns) and NLG._shared(params["model"].get("constraints")):
        return FT.finish(NLG.analysis(params, xv, columns, titles, data_format), params, xv, columns, titles, data_format)
    models, summary, outliers, warn = {}, {}, {}, []
    for i, subs in enumerate(columns):
        ident = {"col": {"title": titles[i], "idx": i}}
        if i in kept:
            fit = NL.fit_dataset(params, xv, subs, i, data_format=data_format)
        else:
            # no standard-curve point: Prism keeps the analysis VALID, reports the model as
            # NOT_ENOUGH_DATA with its data summary and reads no unknown off (verified, Prism 11.1,
            # E-audit6 probe interp_no_points). Prism lists the parameters at their initial
            # values; with nothing fitted they are reported as undefined here (KNOWN_FIELDS).
            fit = {"status": "NOT_ENOUGH_DATA", "modelDescription": eq.get("name", ""),
                   "parameters": {n: {"status": "REGULAR", "estimate": "undefined"} for n in names},
                   "iterationCount": 0.0, "dataSummary": NL.Data(params, xv, subs, data_format).summary()}
        summary[f"col{i}"] = {"id": dict(ident), "value": fit.pop("dataSummary")}
        warn += [w for w in fit.pop("_warnings", []) if w not in warn]
        if "_outliers" in fit:
            outliers[f"col{i}"] = {"id": dict(ident), "value": fit.pop("_outliers")}
        for par in fit["parameters"].values():  # the data set each parameter belongs to (Prism)
            par["dsList"] = [i]
        models[f"col{i}"] = {"id": {**ident, "model": {"name": "Model 1", "title": eq.get("name", "")}}, "value": fit}
    if NLG._has_unstable(models):
        warn.insert(0, "UNSTABLE_PARAMETERS")
    out = {"status": {"error": "VALID", "warning": warn}, "models": models, "dataSummary": summary}
    if outliers:
        out["outliers"] = outliers
    return FT.finish(out, params, xv, columns, titles, data_format)
