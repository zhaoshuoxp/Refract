"""Multifactor (n-way) ANOVA (Prism: MULTI_FACTOR_ANOVA) on a multiple-variables
table: categorical factors, the model terms of `model.predictor.definition`,
Type III sums of squares from effect-coded regressors (as
refract.stats.two_way), comparisons of least-squares means, and random
factors by REML. Prism does not compute this analysis under script
automation: the fixed-effects table and the comparisons with a control are
checked against documents Prism computed, the rest against the two-way ANOVA,
expected mean squares and statsmodels (E-anova-posttests).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import diagnostics as DG
from . import multiple_comparisons as MC
from ._scipy import stats
from .mixed import Reml
from .numeric import reference
from .three_way_rm import _reml as reml


def _p(value: float, alpha: float = 0.05) -> dict:
    return {"value": float(value), "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


def _effect(idx: np.ndarray, k: int) -> np.ndarray:
    x = np.zeros((len(idx), k - 1))
    for j in range(k - 1):
        x[idx == j, j] = 1.0
    x[idx == k - 1, :] = -1.0
    return x


def _term_matrix(term, codes, levels):
    """Effect-coded regressors of a term (product over its factors)."""
    if not term:
        return np.ones((len(codes[0]) if codes else 0, 1))
    mats = [_effect(codes[f], levels[f]) for f in term]
    out = mats[0]
    for m in mats[1:]:
        out = np.einsum("ni,nj->nij", out, m).reshape(out.shape[0], -1)
    return out


def _sse(x, y):
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ beta
    return float(r @ r), beta


def _clean(y, factors: list[list], names: list[str], level_orders=None) -> tuple:
    """(rows kept, their response, each factor's level codes, numbers of levels, levels in order)."""
    keep = [i for i, v in enumerate(y) if v is not None and math.isfinite(v)
            and all(i < len(f) and f[i] not in (None, "") for f in factors)]
    if not factors:
        raise ValueError("multifactor ANOVA needs at least one factor")
    if len(keep) < 2:
        raise ValueError("multifactor ANOVA: fewer than two rows have a response and every factor")
    yv = np.array([float(y[i]) for i in keep])
    codes, levels, orders = [], [], []
    for fi, f in enumerate(factors):
        order = level_orders[fi] if level_orders else list(dict.fromkeys(f[i] for i in keep))
        if len({f[i] for i in keep}) < 2:
            raise ValueError(f"multifactor ANOVA: the factor {names[fi]} has only one level in the analysed rows")
        codes.append(np.array([order.index(f[i]) for i in keep]))
        levels.append(len(order))
        orders.append(order)
    return keep, yv, codes, levels, orders


def multifactor(y, factors: list[list], names: list[str], terms: list[list[int]], level_orders=None) -> dict:
    """y: response values; factors[f]: level labels per row; terms: lists of
    factor indices (the empty list = intercept). Rows with a missing value
    are dropped."""
    keep, yv, codes, levels, orders = _clean(y, factors, names, level_orders)
    blocks = [_term_matrix(t, codes, levels) for t in terms]
    full = np.hstack(blocks)
    ref = reference(yv)
    yc = yv - ref  # sums of squares about a data value: translation invariant (E-audit6)
    sse_full, beta = _sse(full, yc)
    beta_c = beta  # the coefficients of the centred data: differences of LS means without the baseline
    if [] in terms:  # the intercept absorbs the centring value: the coefficients of the data as entered
        beta = beta.copy()
        beta[sum(b.shape[1] for b in blocks[:terms.index([])])] += ref
    else:  # no intercept: refit the data as entered (the centring needs an intercept)
        sse_full, beta = _sse(full, yv)
        yc, beta_c = yv, beta
    n = len(yv)
    rank_full = np.linalg.matrix_rank(full)
    df_res = n - rank_full
    if df_res <= 0:
        raise ValueError("no residual degrees of freedom: every cell has one value (or the model fits exactly)")
    ms_res = sse_full / df_res
    sst = float(((yc - yc.mean()) ** 2).sum())
    if not sst > 0:
        raise ValueError("multifactor ANOVA: the response does not vary")
    if not sse_full > 1e-24 * sst:
        raise ValueError("multifactor ANOVA: the model fits every value exactly, so there is no error to test against")
    fixed = []
    for ti, t in enumerate(terms):
        if not t:
            continue
        reduced = np.hstack([b for j, b in enumerate(blocks) if j != ti])
        ss = _sse(reduced, yc)[0] - sse_full
        # the columns the term adds beyond the others (fewer than its block when a cell is empty)
        df = rank_full - np.linalg.matrix_rank(reduced)
        if df <= 0:
            raise ValueError(f"the term {' : '.join(names[i] for i in t)} cannot be estimated: "
                             "a combination of factor levels has no values")
        ms = ss / df
        f = ms / ms_res
        pe2 = ss / (ss + sse_full)
        fixed.append({"name": " : ".join(names[i] for i in t), "ss": ss, "df": float(df), "ms": ms, "variation": ss / sst,
                      "partialEta2": pe2, "CohenF": math.sqrt(pe2 / (1 - pe2)),
                      "fTest": {"status": "VALID", "f": f, "dfNumerator": float(df), "dfDenominator": float(df_res),
                                "pValue": _p(stats.f.sf(f, df, df_res))}})
    out = {"status": {"error": "VALID", "warning": []}, "parameters": [float(b) for b in beta],
           "ordinaryModel": {"status": "VALID", "anovaTable": {
               "fixedEffects": fixed, "residuals": {"ss": sse_full, "df": float(df_res), "ms": ms_res},
               "total": {"ss": sst, "df": float(n - 1)}}},
           "dataSummary": {"pointCount": n}}
    inv = np.linalg.pinv(full)
    out["_fit"] = {"beta": beta_c, "cov": inv @ inv.T * ms_res, "contrast_df": lambda _lv: float(df_res),
                   "space": inv @ full, "terms": terms, "levels": levels, "orders": orders, "y": yv, "codes": codes,
                   "pred": yv - (yc - full @ beta_c), "rows": keep}
    return out


def _lsmean_row(fit, fixed: dict[int, int]):
    """Design row of the least-squares mean at the given levels {factor: level} (the average of the cell
    predictions over the other factors' levels)."""
    levels = fit["levels"]
    cells = np.array(list(itertools.product(*[[fixed[i]] if i in fixed else range(k) for i, k in enumerate(levels)])))
    codes = [cells[:, i] for i in range(len(levels))]
    rows = np.hstack([_term_matrix(t, codes, levels) if t else np.ones((len(cells), 1)) for t in fit["terms"]])
    return rows.mean(axis=0)


BLOCKS = {"ALL_VS_ALL": ("allVsAll", "TUKEY"), "CONTROL_VS_ALL": ("ctrlVsAll", "DUNNET"),
          "SELECTED_VS_SELECTED": ("selVsSel", "HOLM_SIDAK")}


def _settings(pw: dict) -> dict:
    """The comparisons asked for: each design has its own block of them; Q in %."""
    block, method = BLOCKS[pw["design"]]
    mcp = (pw.get(block) or {}).get("multipleComparisons") or {}
    s = MC.settings({"multipleComparisons": mcp, "pairwiseDesign": {"type": pw["design"]}, "options": pw.get("options")})
    if not (mcp.get("statistical") or {}).get("test"):
        s["method"] = method
    return {**s, "discovery_level": s["discovery_level"] / 100 if "fdr" in mcp else 0.05}


def post_tests(params: dict, fit: dict, resp_ref: dict, factor_refs: list[dict], names: list[str]) -> dict | None:
    """Comparisons of least-squares means (postTests.pairwiseTests.design): the combinations of the levels of the
    factors `betweenFactorList`, one family per combination of the levels of `withinFactorList` (or a single family
    of all). SE from the residual MS and (X'X)^-1, residual df; a mixed model: its own covariance, df by
    Satterthwaite's method. Dunnett against one factor's control level is verified on a Prism-made sample; the other
    designs follow the same rules as Prism's two-way ANOVA (E-anova-posttests)."""
    pt = params.get("postTests") or {}
    pw = pt.get("pairwiseTests") or {}
    if pt.get("type") != "PAIRWISE_TESTS" or pw.get("design", "NO_TESTS") == "NO_TESTS":
        return None
    if pw["design"] not in BLOCKS:
        raise NotImplementedError(f"multifactor ANOVA comparisons {pw['design']}")
    s = _settings(pw)
    cols = [r["col"]["idx"] for r in factor_refs]
    orders = fit["orders"]

    def place(ref) -> dict[int, int] | None:
        """{factor: level} of one side of a comparison; None: a level without values."""
        out = {}
        for e in ((ref or {}).get("var") or {}).get("factorList") or []:
            if e["var"]["idx"] not in cols:
                raise ValueError("multifactor ANOVA: the comparisons name a variable that is not one of the factors")
            f = cols.index(e["var"]["idx"])
            if e["value"] not in orders[f]:
                return None
            out[f] = orders[f].index(e["value"])
        return out

    between = [int(q["varIdx"]) for q in pt.get("betweenFactorList") or []]
    within = [int(q["varIdx"]) for q in pt.get("withinFactorList") or [] if int(q["varIdx"]) not in between]
    control = place((pw.get("ctrlVsAll") or {}).get("controlID")) if s["design"] == "CONTROL_VS_ALL" else None
    if s["design"] == "CONTROL_VS_ALL":
        if not control:
            raise ValueError("multifactor ANOVA: the control level has no values")
        between = between or [f for f in control if f not in within]
        if not set(between) <= set(control):
            raise ValueError("multifactor ANOVA: the control needs a level of every factor compared")
    fams: list[list[tuple[dict, dict]]] = []
    if s["design"] == "SELECTED_VS_SELECTED":
        ends = [(place(a), place(b)) for a, b in (p for p in (pw.get("selVsSel") or {}).get("selectedPairIDList") or []
                                                 if isinstance(p, list) and len(p) == 2)]
        fams = [[(a, b) for a, b in ends if a and b and a != b]]
        size = len({tuple(sorted(q.items())) for p in fams[0] for q in p})
    else:
        if not between:
            raise ValueError("multifactor ANOVA: no factor was chosen for the comparisons")
        size = math.prod(len(orders[f]) for f in between)
        for w in itertools.product(*[range(len(orders[f])) for f in within]):
            items = [{**dict(zip(between, b, strict=True)), **dict(zip(within, w, strict=True))}
                     for b in itertools.product(*[range(len(orders[f])) for f in between])]
            c = next((i for i, q in enumerate(items) if control and all(q[f] == control[f] for f in between)), 0)
            fams.append([(items[i], items[j]) for i, j in MC.pairs(len(items), s["design"], c)])
    if not any(fams):
        raise ValueError("multifactor ANOVA: none of the selected pairs can be compared")
    used = {f for fam in fams for p in fam for q in p for f in q}
    if used & set(fit.get("random", ())):
        raise ValueError("multifactor ANOVA: the levels of a random factor are a sample of levels; "
                         "only fixed factors can be compared")
    if within and pt.get("withinAsSingleFamily") and len(fams) > 1:
        fams = [[p for fam in fams for p in fam]]
        if s["method"] in ("TUKEY", "NEWMAN_KEULS", "DUNNET"):  # a range or many-to-one test needs one set of means (as two-way)
            s["method"] = "BONFERRONI_SIDAK"

    def ident(q):
        return {"var": {"response": dict(resp_ref), "factorList": [
            {"var": dict(factor_refs[f]["col"]), "value": orders[f][lv]} for f, lv in sorted(q.items())]}}

    def sample(q):
        y = fit["y"][np.all([fit["codes"][f] == lv for f, lv in q.items()], axis=0)]
        return {"id": ident(q), "value": {"mean": float(y.mean()) if len(y) else MC.UNDEFINED_P, "n": len(y)}}

    tests: dict = {}
    name = ""
    for fi, fam in enumerate(fams):
        means = list({tuple(sorted(q.items())): q for p in fam for q in p}.values())
        rows = np.array([_lsmean_row(fit, q) for q in means])
        est = rows @ fit["beta"]
        cov = rows @ fit["cov"] @ rows.T
        prs = [(means.index(a), means.index(b)) for a, b in fam]
        raw = []
        for i, j in prs:
            d, lv = float(est[i] - est[j]), rows[i] - rows[j]
            se = math.sqrt(max(float(cov[i, i] + cov[j, j] - 2 * cov[i, j]), 0.0))
            # a combination without values in a model with its interaction: no estimate
            known = float(np.abs(lv - lv @ fit["space"]).max()) < 1e-8 and se > 0
            df = fit["contrast_df"](lv) if known else math.nan
            t = abs(d) / se if known else math.nan
            raw.append((i, j, d if known else math.nan, se, t, df, float(2 * stats.t.sf(t, df))))
        # Dunnett: the comparisons share the control; with uncorrelated LS means their correlation is
        # lam_i * lam_j, lam_i = sqrt(var_c / (var_i + var_c)) (sqrt(n_i / (n_i + n_c)) for one factor)
        lam = [math.sqrt(cov[i, i] / (cov[j, j] + cov[i, i])) if cov[i, i] > 0 else 0.0 for i, j in prs] \
            if s["method"] == "DUNNET" else None
        fam_tests, name, _ = MC.adjust_family(raw, s["method"], s["mc_type"], s["alpha"], size, est, prs, lam,
                                              s["discovery_level"], q_level_quirk=False, fdr_test=s["fdr_test"])
        for (i, j), tv in fam_tests.items():
            pa = tv.get("pValueAdjusted")
            if pa and isinstance(pa["value"], float) and pa["value"] < 1e-15:  # Prism's floor (verified)
                tv["pValueAdjusted"] = {**pa, "value": 1e-15, "state": "P_VALUE_LESS"}
            a, b = means[i], means[j]
            tv["sample1"], tv["sample2"] = sample(a), sample(b)
            if s["swap"]:
                tv, a, b = MC.swapped(tv), b, a
            key = f"{i}-{j}" if len(fams) == 1 else f"{fi}:{i}-{j}"
            tests[key] = {"id": [ident(a), ident(b)], "value": tv}
    return {"status": "VALID", "method": name, "familyCount": len(fams), "comparisonPerFamilyCount": len(fams[0]),
            "tests": tests}


def mixed(y, factors: list[list], names: list[str], terms: list[list[int]], random: set[int]) -> dict:
    """The ANOVA with random factors: every term with one of them is a random effect (independent, its own
    variance), fitted by REML; the fixed terms by F tests with Satterthwaite's df (the multivariate form of Fai and
    Cornelius). An estimate of 0 leaves the model. Prism could not be asked for this one: checked against the
    expected mean squares of balanced designs and an independent mixed model (E-anova-posttests)."""
    _keep, yv, codes, levels, orders = _clean(y, factors, names)
    fixed = [t for t in terms if not set(t) & random]
    if [] not in fixed:
        raise ValueError("multifactor ANOVA: a model with random factors needs its intercept")
    x = np.hstack([_term_matrix(t, codes, levels) for t in fixed])
    if np.linalg.matrix_rank(x) < x.shape[1]:
        raise ValueError("multifactor ANOVA: a combination of the fixed factors' levels has no values")
    ran, zs = [], []
    for t in terms:
        if not set(t) & random:
            continue
        key = list(zip(*[codes[f].tolist() for f in t], strict=True))
        found = {k: i for i, k in enumerate(dict.fromkeys(key))}
        z = np.zeros((len(yv), len(found)))
        z[np.arange(len(yv)), [found[k] for k in key]] = 1.0
        if len(found) < len(yv):  # (one value per combination: the term is the residual)
            ran.append(t)
            zs.append(z)
    if not zs or len(yv) <= x.shape[1] + 1:
        raise ValueError("multifactor ANOVA: too few values for this model")
    sst = float(((yv - yv.mean()) ** 2).sum())
    if not sst > 0:
        raise ValueError("multifactor ANOVA: the response does not vary")
    try:
        fit = reml(yv, x, zs)
        kept = [i for i, g in enumerate(fit["g"]) if g > 0]
        if len(kept) < len(zs):
            fit = reml(yv, x, [zs[i] for i in kept]) if kept else Reml(yv, x, []).fit()
    except np.linalg.LinAlgError:
        raise ValueError("multifactor ANOVA: the mixed model could not be fitted") from None
    s2 = float(fit["s2"])
    if not s2 > 1e-24 * sst / len(yv):
        raise ValueError("multifactor ANOVA: the model fits every value exactly, so there is no error to test against")
    var = [float(g) * s2 for g in fit["g"]] + [s2]
    gs = [zs[i] @ zs[i].T for i in kept] + [np.eye(len(yv))]
    cov, dfs = _satterthwaite(yv - reference(yv), x, gs, var)
    beta = fit["beta"].copy()
    at, table = 0, []
    for t in fixed:
        q = _term_matrix(t, codes, levels).shape[1]
        ix = list(range(at, at + q))
        at += q
        if not t:
            continue
        f, df = _wald(beta[ix], cov[np.ix_(ix, ix)], [np.eye(x.shape[1])[k] for k in ix], dfs)
        table.append({"name": " : ".join(names[i] for i in t), "fTest": {
            "status": "VALID", "f": f, "dfNumerator": float(q), "dfDenominator": df, "pValue": _p(stats.f.sf(f, q, df))}})
    estimates = {i: v for i, v in zip(kept, var, strict=False)}
    effects = [{"name": " : ".join(names[i] for i in t), "variance": estimates.get(k, 0.0),
                "sd": math.sqrt(estimates.get(k, 0.0))} for k, t in enumerate(ran)]
    warn = [] if len(kept) == len(ran) else ["RANDOM_EFFECT_REMOVED" if len(ran) - len(kept) == 1 else
                                             "RANDOM_EFFECTS_REMOVED"]
    out = {"status": {"error": "VALID", "warning": warn}, "parameters": [float(b) for b in beta],
           "remlModel": {"status": "VALID", "anovaTable": {"fixedEffects": table}, "randomEffects": [
               *effects, {"name": "Residual", "variance": s2, "sd": math.sqrt(s2)}],
               "goodnessOfFit": DG.reml_fit(float(fit["nll"]), len(yv), x.shape[1], len(kept) + 1)},
           "dataSummary": {"pointCount": len(yv)}}
    centred = beta.copy()
    centred[0] -= reference(yv)
    out["_fit"] = {"beta": centred, "cov": cov, "contrast_df": dfs, "space": np.eye(x.shape[1]), "terms": fixed,
                   "levels": levels, "orders": orders, "y": yv, "codes": codes, "random": random}
    return out


def _satterthwaite(y, x, gs: list[np.ndarray], var: list[float]):
    """(covariance of the fixed effects, df of a contrast of them): 2 (l C l')^2 / (g' A g), g the derivatives of
    l C l' by the variances and A their covariance, from the observed information of the REML likelihood."""
    vi = np.linalg.inv(sum(v * g for v, g in zip(var, gs, strict=True)))
    c = np.linalg.inv(x.T @ vi @ x)
    p = vi - vi @ x @ c @ x.T @ vi
    pg = [p @ g for g in gs]
    py = p @ y
    info = np.array([[-0.5 * float(np.sum(a * b.T)) + float(py @ g @ (b @ py)) for b in pg]
                     for a, g in zip(pg, gs, strict=True)])
    info = (info + info.T) / 2
    if np.linalg.eigvalsh(info).min() <= 0:  # not a maximum in every direction: the expected information
        info = np.array([[0.5 * float(np.sum(a * b.T)) for b in pg] for a in pg])
    a = np.linalg.inv(info)
    m = c @ x.T @ vi
    dc = [m @ g @ m.T for g in gs]

    def df(lv) -> float:
        g = np.array([float(lv @ d @ lv) for d in dc])
        return float(2 * (lv @ c @ lv) ** 2 / (g @ a @ g))
    return c, df


def _wald(beta, cov, rows: list, df_of) -> tuple[float, float]:
    """F of several contrasts and its denominator df: each independent one's own df, combined by the expectation
    of their F ratios."""
    w, u = np.linalg.eigh(cov)
    t2 = (u.T @ beta) ** 2 / w
    q = len(beta)
    if q == 1:
        return float(t2[0]), df_of(np.asarray(rows[0]))
    nu = [df_of(u[:, k] @ np.array(rows)) for k in range(q)]
    if max(nu) - min(nu) < 1e-8 * max(nu):
        return float(t2.sum() / q), float(np.mean(nu))
    e = sum(v / (v - 2) for v in nu if v > 2)
    return float(t2.sum() / q), float(2 * e / (e - q)) if e > q else 2.0


def from_params(params: dict, columns: list[list], titles: list[str]) -> dict:
    """columns: the multiple-variables table, one list per variable."""
    m = params["model"]
    yi = m["response"]["variable"]["id"]["col"]["idx"]
    var = m["predictor"]["variables"]
    fidx = [v["id"]["col"]["idx"] for v in var]
    kinds = {v.get("effectType", "FIXED") for v in var}
    if not kinds <= {"FIXED", "RANDOM"}:
        raise NotImplementedError(f"multifactor ANOVA effect type {', '.join(sorted(kinds - {'FIXED', 'RANDOM'}))}")
    random = {i for i, v in enumerate(var) if v.get("effectType") == "RANDOM"}
    terms = [[t["varIdx"] for t in term] for term in m["predictor"]["definition"]]
    y = [float(v) if v not in (None, "") else None for v in columns[yi]]
    args = y, [columns[i] for i in fidx], [titles[i] for i in fidx], terms
    out = mixed(*args, random) if random else multifactor(*args)
    fit, sheets = out.pop("_fit"), {}
    if not random:
        res = fit["y"] - fit["pred"]
        out["ordinaryModel"].update(DG.requested(params, fit["pred"], res))
        sheets = DG.residual_sheets(params, fit["pred"], res, [str(i + 1) for i in fit["rows"]])
    named = [{"col": {**r["col"], "title": titles[r["col"]["idx"]]}}  # as the variables are called now
             for r in (m["response"]["variable"]["id"], *(v["id"] for v in var))]
    mc = post_tests(params, fit, named[0]["col"], named[1:], args[2])
    if mc is not None:
        out = {k: v for k, v in out.items() if k != "dataSummary"} | {"multipleComparisons": mc,
                                                                       "dataSummary": out["dataSummary"]}
    return {**out, "_tables": sheets} if sheets else out


def full_factorial(k: int) -> list[list[int]]:
    return [[]] + [list(c) for r in range(1, k + 1) for c in itertools.combinations(range(k), r)]
