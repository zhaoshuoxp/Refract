"""Principal component analysis (Prism: PCA) on a multiple-variables table,
with Prism's result keys (verified against a Prism-made sample and
tools/multreg_parity.py).

Standardised data: eigen-decomposition of the correlation matrix (centred
data: of the covariance matrix), via the SVD of the transformed data;
loadings = eigenvector * sqrt(eigenvalue);
scores = transformed data x eigenvectors. Parallel analysis uses Prism's own
random simulations, which are not reproduced (our simulation, same method).
Principal component regression (calc.regression): least squares of a variable on
the scores of the components kept, given as coefficients of the original variables.
"""

from __future__ import annotations

import math

import numpy as np

from ._scipy import linalg as sl
from ._scipy import stats

# calc.method -> label in dataSummary.method (Prism 11.1)
METHODS = {"PARALLEL_ANALYSIS": "Parallel analysis", "KAISER_RULE": "Eigenvalue > 1 (Kaiser)",
           "EIGENVALUE_ABOVE_THRESHOLD": "Eigenvalue > {thr} (Manual)", "SPECIFIC_NUMBER": "Largest {n} eigenvalues",
           "TOTAL_EXPLAINED_VARIANCE": "{var} total explained variance", "ALL_COMPONENTS": "Select all",
           "UNKNOWN": ""}


def _g(v: float) -> str:
    """Prism's label carries only the first character of the number
    (threshold 0.9 -> "0", 75 % -> "7", 80 % -> "8"; verified)."""
    return f"{v:g}"[:1]


def _regression(y, rows, scores, back, means, names) -> dict | None:
    """Prism's results "pcr" (E-reg): y on the scores of the components kept, in the rows with a Y; back:
    the change from the scores' coefficients to those of the variables as entered. None: nothing to fit."""
    at = [j for j, r in enumerate(rows) if r < len(y) and y[r] not in (None, "")]
    try:
        v = np.array([float(y[rows[j]]) for j in at])
    except (TypeError, ValueError):
        raise ValueError("principal component regression needs a dependent variable of numbers") from None
    k = scores.shape[1]
    if not len(v) or not np.ptp(v) > 0 or len(v) <= k + 1:
        return None
    x = np.hstack([np.ones((len(v), 1)), scores[at]])
    df = len(v) - k - 1
    gamma, *_ = np.linalg.lstsq(x, v, rcond=None)
    change = np.zeros((len(means) + 1, k + 1))  # intercept and slopes of the variables from gamma
    change[0, 0], change[1:, 1:], change[0, 1:] = 1.0, back, -means @ back
    b = change @ gamma
    res = v - x @ gamma
    ss, total = float(res @ res), float(((v - v.mean()) ** 2).sum())
    keys = [f"β{j}" for j in range(len(b))]
    names = ["Intercept", *names]
    if ss <= (np.finfo(float).eps * len(v)) ** 2 * float(v @ v):  # the dependent variable is among the variables
        return {"equation": "", "model": {"status": "PERFECT_FIT", "fitStatus": "CONVERGED", "isFitStable": True,
                                          "parameters": {q: {"variableName": nm, "estimate": float(e)}
                                                         for q, nm, e in zip(keys, names, b, strict=True)}},
                "goodnessOfFit": {"df": float(df), "r2": 1.0, "ss": 0.0, "syx": 0.0}}

    def p(value):
        return {"value": float(value), "level": 0.05, "isSignificant": bool(value < 0.05), "state": "P_VALUE_EQUAL"}

    ms = ss / df
    root = change @ np.linalg.inv(np.linalg.qr(x, mode="r"))
    se = np.sqrt(ms * (root * root).sum(axis=1))
    half = stats.t.ppf(0.975, df) * se
    f = (total - ss) / k / ms
    pars = {q: {"variableName": names[j], "estimate": float(b[j]), "se": float(se[j]),
                "ci": {"lower": float(b[j] - half[j]), "upper": float(b[j] + half[j]), "level": 95.0},
                "significanceTest": {"status": "VALID", "statistic": float(abs(b[j] / se[j])),
                                     "pValue": p(2 * stats.t.sf(abs(b[j] / se[j]), df))}} for j, q in enumerate(keys)}
    return {"equation": "", "anovaTable": {
        "regression": {"ss": total - ss, "ms": (total - ss) / k,
                       "fStatistic": {"f": f, "dfNumerator": float(k), "dfDenominator": float(df),
                                      "pValue": p(stats.f.sf(f, k, df))}},
        "residual": {"ss": ss, "df": float(df), "ms": ms}, "total": {"ss": total, "df": float(len(v) - 1)}},
        "model": {"status": "COMPLETED", "fitStatus": "CONVERGED", "isFitStable": True, "parameters": pars},
        "goodnessOfFit": {"df": float(df), "r2": 1 - ss / total, "ss": ss, "syx": math.sqrt(ms)}}


def _report(report: dict, names, rows, n_total, z, v, w, scores, standardized: bool) -> dict:
    """The result sheets, named as Prism names them; by the switches of `report`."""
    pcs = [f"PC{j + 1}" for j in range(scores.shape[1])]
    k = len(pcs)
    loadings = (v * np.sqrt(np.maximum(w, 0)))[:, :k]

    def by_variable(m, heads=pcs):
        return {"columns": ["Var", *heads], "rows": [[t, *map(float, r)] for t, r in zip(names, m, strict=True)], "row_titles": None}

    def by_row(m, heads=pcs):
        out: list = [[None] * len(heads) for _ in range(n_total)]
        for r, q in zip(rows, m, strict=True):
            out[r] = [float(x) for x in q]
        return {"columns": list(heads), "rows": out, "row_titles": None}

    cov = z.T @ z / (len(rows) - 1)
    sd = np.sqrt(np.diag(cov))
    out = {"Loadings": by_variable(loadings), "PC scores": by_row(scores)}
    with np.errstate(divide="ignore", invalid="ignore"):
        for switch, title, table in (
                ("eigenvectors", "Eigenvectors", by_variable(v[:, :k])),
                ("variablesContributionMatrix", "Contribution of variables", by_variable(v[:, :k] ** 2)),
                ("variablesComponentsCorrelationMatrix", "Var vs PC correlation", by_variable(loadings / sd[:, None])),
                ("casesContributionMatrix", "Contribution of cases", by_row(scores**2 / (scores**2).sum(axis=0))),
                ("variablesCorrelationMatrix", "Correlation matrix" if standardized else "Covariance matrix", by_variable(cov, names)),
                ("transformedData", "Standardized data" if standardized else "Centered data", by_row(z, names))):
            if report.get(switch):
                out[title] = table
    return out


def pca(params: dict, columns, titles) -> dict:
    calc = params.get("calc", {})
    idx = [v["col"]["idx"] for v in params["data"]["variables"]]
    n_total = max((len(columns[i]) for i in idx), default=0)
    rows = [r for r in range(n_total)
            if all(r < len(columns[i]) and columns[i][r] not in (None, "") for i in idx)]
    if not idx or len(rows) < 2:
        raise ValueError("PCA needs at least one variable and two rows with a value in every variable")
    try:
        x = np.array([[float(columns[i][r]) for i in idx] for r in rows])
    except (TypeError, ValueError):
        raise ValueError("PCA: every value of the chosen variables must be a number") from None
    n, k = x.shape
    centred = x - x.mean(axis=0)
    sd = np.ones(k)
    standardized = calc.get("transform", "STANDARDIZE_DATA") == "STANDARDIZE_DATA"
    if standardized:
        sd = x.std(axis=0, ddof=1)
        same = np.ptp(x, axis=0) == 0  # (ten times 0.1 has an SD of 1e-17)
        if np.any(same):
            const = ", ".join(titles[idx[j]] for j in np.flatnonzero(same))
            raise ValueError(f"PCA: {const} does not vary, so it cannot be standardized")
        z = centred / sd
    else:
        z = centred
    # SVD of the transformed data (LAPACK gesvd): its orientation is Prism's for PC1
    # in every case checked; later components' signs follow no rule found (findings.md)
    _, s, vt = sl.svd(z, full_matrices=False, lapack_driver="gesvd")
    w, v = s ** 2 / (n - 1), vt.T
    if len(w) < k:  # fewer rows than variables: the remaining components have eigenvalue 0
        w = np.concatenate([w, np.zeros(k - len(w))])
        v = np.hstack([v, np.zeros((k, k - v.shape[1]))])
    total = float(w.sum())
    if not total > 0:
        raise ValueError("PCA: the data do not vary")
    method = calc.get("method", "PARALLEL_ANALYSIS")
    pa = None
    if method == "PARALLEL_ANALYSIS":
        pa_cfg = calc.get("parallelAnalysis", {})
        rng = np.random.default_rng(int(pa_cfg.get("randomSeed", 1)))
        sims = []
        for _ in range(max(1, int(pa_cfg.get("simulationCount", 1000)))):
            r = rng.standard_normal((n, k))
            # variables only centred: data with each one's own SD (Prism 11.1, E-pca-centred)
            own = np.corrcoef(r, rowvar=False) if standardized else np.cov(r * x.std(axis=0, ddof=1), rowvar=False)
            sims.append(np.sort(np.linalg.eigvalsh(np.atleast_2d(own)))[::-1])
        sims = np.array(sims)
        lvl = pa_cfg.get("percentileLevel", 95.0)
        pa = (sims.mean(axis=0), np.percentile(sims, 100 - lvl, axis=0), np.percentile(sims, lvl, axis=0))
        # components while the eigenvalue exceeds the simulated upper percentile (Prism 11.1, E-audit2;
        # not the mean of the simulated eigenvalues)
        selected = int(next((j for j in range(k) if w[j] <= pa[2][j]), k))
    elif method == "KAISER_RULE":
        selected = int((w > 1.0).sum())
    elif method == "EIGENVALUE_ABOVE_THRESHOLD":
        selected = int((w > calc.get("eigenvalueThreshold", 1.0)).sum())
    elif method == "SPECIFIC_NUMBER":
        selected = max(1, min(int(calc.get("componentCount", 2)), k))
    elif method == "TOTAL_EXPLAINED_VARIANCE":
        cum = np.cumsum(w) / total * 100
        selected = min(int(np.searchsorted(cum, calc.get("explainedVariance", 75.0)) + 1), k)
    else:  # ALL_COMPONENTS, and an unknown value (Prism stores UNKNOWN and keeps all)
        selected = k
    eig = {}
    cum = 0.0
    for j in range(k):
        cum += 100 * w[j] / total
        e = {"value": float(w[j]), "explainedVariance": float(100 * w[j] / total),
             "cumulativeExplainedVariance": float(cum)}
        if pa is not None:
            e["parallelAnalysisValue"] = {"value": float(pa[0][j]),
                                          "percentile": {"lower": float(pa[1][j]), "upper": float(pa[2][j])}}
        eig[f"PC{j + 1}"] = e
    label = METHODS.get(method, "").format(thr=_g(calc.get("eigenvalueThreshold", 1.0)), n=selected,
                                          var=_g(calc.get("explainedVariance", 75.0)))
    summary = {"dataStatus": "VALID", "variablesCount": k, "componentsCount": k, "method": label,
               "selectedComponentsCount": selected, "rowsTotal": n_total, "rowsSkipped": n_total - n, "rowsAnalyzed": n}
    loadings = v * np.sqrt(np.maximum(w, 0))
    scores = z @ v
    tables = {"Loadings": {"rows": [titles[i] for i in idx], "sets": [{"title": f"PC{j + 1}", "subs": [loadings[:, j].tolist()]}
                                                                    for j in range(selected)]},
              "PC scores": {"sets": [{"title": f"PC{j + 1}", "subs": [scores[:, j].tolist()]} for j in range(selected)]}}
    results = {"status": {"error": "VALID", "warning": []}, "eigenvalues": eig, "dataSummary": summary}
    regression = calc.get("regression") or {}
    yi = ((regression.get("dependentVariable") or {}).get("col") or {}).get("idx")
    names = [titles[i] for i in idx]
    if regression.get("run") and selected and isinstance(yi, int) and 0 <= yi < len(columns):
        found = _regression(columns[yi], rows, scores[:, :selected], v[:, :selected] / sd[:, None], x.mean(axis=0), names)
        if found:
            results["pcr"] = found
    results["_tables"] = _report(params.get("report") or {}, names, rows, n_total, z, v, w, scores[:, :selected], standardized)
    return {"results": results, "tables": tables}
