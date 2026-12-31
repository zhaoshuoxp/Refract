"""Three-way ANOVA with repeated measures (Prism: THREE_WAY_ANOVA, experimentalDesign REPEATED_MEASURES_...),
with Prism's result keys (verified against Prism 11.1, E-anova-posttests).

A subject is one replicate subcolumn, followed over the factors within subjects and standing in one
combination of the others. Complete data: each effect's sum of squares comes from the subjects'
orthonormal contrasts over the within factors, tested against the variation of those contrasts among the
subjects of a group (the classic strata; Type III when the groups differ in size). Missing values: a mixed
model (REML) with a random subject and its interactions with each within factor when there are two or more.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from . import diagnostics as DG
from ._scipy import optimize, stats
from .mixed import Reml, _effect, _pooled_pairwise, _wald, f_entry
from .numeric import DERIVED_ULPS, reference
from .one_way import helmert

# Prism's stored name -> the factors within subjects (r: rows, a: "AB vs CD", b: "AC vs BD"). The names do not
# say what Prism computes: these are the matched factors its own report prints for each of them
WITHIN = {
    "REPEATED_MEASURES_BY_ROWS": "rb",
    "REPEATED_MEASURES_BY_COLS_AB_CD": "ab",
    "REPEATED_MEASURES_BY_COLS_AC_BD": "ra",
    "REPEATED_MEASURES_BY_ROWS_AND_COLS_AB_CD": "b",
    "REPEATED_MEASURES_BY_ROWS_AND_COLS_AC_BD": "r",
    "REPEATED_MEASURES_BY_ALL_FACTORS": "rab",
}
EFFECTS = ("r", "a", "b", "ra", "rb", "ab", "rab")
NAMES = {"r": "RowFactor", "a": "ColABCDFactor", "b": "ColACBDFactor"}


def effect_key(e: str) -> str:
    """Prism's key of an effect: "ra" -> rowFactorVsColABCDFactor."""
    k = "Vs".join(NAMES[f] for f in e)
    return k[0].lower() + k[1:]


def matched_key(v: str) -> str:
    return "Vs".join(["matchedFactor", *(NAMES[f] for f in v)])


def _p(v: float, alpha: float) -> dict:
    return {"value": float(v), "level": alpha, "isSignificant": bool(v < alpha), "state": "P_VALUE_EQUAL"}


def subsets(w: str) -> list[str]:
    """The non-empty sets of factors of w, in Prism's order."""
    return [e for e in EFFECTS if set(e) <= set(w)]


def _contrast(v: str, w: str, ks: dict) -> np.ndarray:
    """Orthonormal contrasts over the within cells (the factors of w, the first slowest) of effect v."""
    m = np.ones((1, 1))
    for f in w:
        m = np.kron(m, helmert(ks[f]) if f in v else np.ones((1, ks[f])) / math.sqrt(ks[f]))
    return m


def arrange(x: np.ndarray, w: str) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """x[row, a, b, replicate] as one line per subject over the within cells, with each subject's levels of the
    other factors; subjects without a value are left out."""
    u = [f for f in "rab" if f not in w]
    y = np.transpose(x, ["rab".index(f) for f in u] + [3] + ["rab".index(f) for f in w])
    lines, groups = [], []
    for g in itertools.product(*[range(x.shape["rab".index(f)]) for f in u]):
        for s in range(x.shape[3]):
            line = y[(*g, s)].ravel()
            if np.isfinite(line).any():
                lines.append(line)
                groups.append(g)
    return np.array(lines), groups


def _between(groups: list, u: str, ks: dict) -> dict[str, np.ndarray]:
    """The effect-coded columns of every effect of the between factors u ("" the intercept)."""
    lv = np.array(groups, int).reshape(len(groups), len(u))
    coded = {f: _effect(lv[:, i], ks[f]) for i, f in enumerate(u)}
    out = {"": np.ones((len(groups), 1))}
    for n in range(1, len(u) + 1):
        for e in itertools.combinations(u, n):
            cols = [np.prod(np.column_stack(c), axis=1) for c in itertools.product(*[coded[f].T for f in e])]
            out["".join(e)] = np.column_stack(cols)
    return out


def _sse(x: np.ndarray, y: np.ndarray) -> float:
    beta, *_ = np.linalg.lstsq(x, y, rcond=None)
    r = y - x @ beta
    return float((r * r).sum())


def _pooled(lines: np.ndarray, groups: list) -> np.ndarray:
    """The within-group covariance of the within cells; with missing values each pair of cells from the
    subjects that have both."""
    sets = [lines[[i for i, g in enumerate(groups) if g == h]] for h in sorted(set(groups))]
    if np.isnan(lines).any():
        return _pooled_pairwise(sets)
    s = sum(((m - m.mean(axis=0)).T @ (m - m.mean(axis=0)) for m in sets), np.zeros((lines.shape[1],) * 2))
    return s / max(len(lines) - len(sets), 1)


# the contrasts Prism 11.1 takes each epsilon of a fully matched design from (not the effect's own)
_ALL_MATCHED = {"r": ("a", "b"), "a": ("r", "b"), "b": ("r", "a"), "ra": ("b",), "rb": ("a",), "ab": ("r",),
                "rab": ("ra", "rb", "ab", "rab")}


def epsilon(cov: np.ndarray, e: str, w: str, ks: dict) -> float:
    """Geisser-Greenhouse epsilon of the within part of an effect, as Prism 11.1 computes it. With one factor
    within subjects, or both column factors, it is the usual one. With two or three including the rows Prism
    takes the contrasts of other effects or reads the cells in another order (E-anova-posttests), so that even
    a factor of two levels, whose epsilon is 1, gets less; its rules are followed so that the results agree.
    Not found: the two column factors of a fully matched design with three or more rows, given their true 1."""
    v = "".join(f for f in e if f in w)
    if w == "rab":
        if v in ("a", "b") and ks["r"] > 2:
            return 1.0
        m = np.vstack([_contrast(q, w, ks) for q in _ALL_MATCHED[v]])
    elif w == "ra":  # the two factors' epsilons change places
        m = _contrast({"r": "a", "a": "r"}.get(v, v), w, ks)
    elif w == "rb":  # contrasts over (b, r) on cells in the order (r, b)
        m = _contrast(v, "br", ks)
    else:
        m = _contrast(v, w, ks)
    a = m @ cov @ m.T
    den = len(m) * float((a * a).sum())
    return float(np.trace(a)) ** 2 / den if den > 0 else math.nan


def _f(ms_effect: float, ms: float, d1: float, d2: float, alpha: float) -> dict:
    if not ms > 0:  # nothing varies among the subjects: F is infinite, or 0 without an effect (verified)
        return {"status": "VALID", "f": "+inf" if ms_effect > 0 else 0.0, "dfNumerator": float(d1), "dfDenominator": float(d2),
                "pValue": _p(0.0 if ms_effect > 0 else 1.0, alpha)}
    f = ms_effect / ms
    return {"status": "VALID", "f": f, "dfNumerator": float(d1), "dfDenominator": float(d2),
            "pValue": _p(stats.f.sf(f, d1, d2), alpha)}


def complete(x: np.ndarray, w: str, assume_sphericity: bool, alpha: float = 0.05) -> tuple[dict, dict, int]:
    """(anovaTable, each stratum's (SS, df), number of subjects) of a table without missing values. The strata:
    the subjects' variation ("") and that of their contrasts over each within effect."""
    ks = dict(zip("rab", x.shape[:3], strict=True))
    lines, groups = arrange(x, w)
    lines = lines - reference(lines.ravel())
    # a sum of squares of rounding only (values equal in exact arithmetic) is 0
    floor = lines.size * lines.shape[1] * (DERIVED_ULPS * float(np.abs(lines).max(initial=0.0))) ** 2
    u = "".join(f for f in "rab" if f not in w)
    design = _between(groups, u, ks)
    full = np.hstack(list(design.values()))
    n, g = len(lines), full.shape[1]
    total = float(((lines - lines.mean()) ** 2).sum())
    cov = _pooled(lines, groups)
    ss, df, err = {}, {}, {}
    for v in ["", *subsets(w)]:
        y = lines @ _contrast(v, w, ks).T
        k = y.shape[1]
        sse = _sse(full, y)
        sse = sse if sse > floor else 0.0
        err[v] = (sse, float((n - g) * k))
        for e in design:
            key = "".join(f for f in "rab" if f in e or f in v)
            if key:
                rest = [c for q, c in design.items() if q != e] or [np.zeros((n, 1))]
                part = _sse(np.hstack(rest), y) - sse
                ss[key] = part if part > floor else 0.0
                df[key] = float(design[e].shape[1] * k)
    table = {}
    for e in EFFECTS:
        v = "".join(f for f in e if f in w)
        sse, dfe = err[v]
        ms = sse / dfe if dfe > 0 else math.nan
        entry = {"ss": ss[e], "df": df[e], "ms": ss[e] / df[e], "variation": 100 * ss[e] / total if total else "undefined"}
        d1, d2 = df[e], dfe
        if v and not assume_sphericity and w not in ("a", "b"):
            if ms > 0:
                entry["ggEpsilon"] = eps = epsilon(cov, e, w, ks)
                entry["fTest"] = _f(entry["ms"], ms, d1 * eps, d2 * eps, alpha)
        else:  # (no epsilon, and then no test, when the subjects do not vary: verified)
            entry["fTest"] = _f(entry["ms"], ms, d1, d2, alpha)
        table[effect_key(e)] = entry
    for v in ["", *subsets(w)]:
        sse, dfe = err[v]
        table["residual" if v == w else matched_key(v)] = {"ss": sse, "df": dfe, "ms": sse / dfe if dfe > 0 else math.nan}
    return table, err, n


def _reml(y: np.ndarray, x: np.ndarray, zs: list) -> dict:
    """The REML fit with several random effects: the variance ratios by a bounded search with the analytic
    gradient (mixed.Reml.fit's derivative-free search takes minutes with the seven of a fully matched design)."""
    model = Reml(y, x, zs)
    if len(zs) < 2:
        return model.fit()
    best = None
    for start in (0.3, 3.0, 0.03):
        o = optimize.minimize(model.nll, np.full(len(zs), start), jac=model.grad, method="L-BFGS-B",
                              bounds=[(0.0, None)] * len(zs), options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 500})
        if best is None or o.fun < best.fun:
            best = o
    g = best.x.copy()
    g[g < 1e-8] = 0.0
    g = model._polish(g)
    _, _, a, b, s2 = model._parts(g)
    if model.icol is not None:
        b = b.copy()
        b[model.icol] += model.ref
    return {"g": g, "s2": s2, "beta": b, "cov": np.linalg.inv(a) * s2, "nll": model.nll(g)}


def mixed(x: np.ndarray, w: str, assume_sphericity: bool, remove_nonpositive: bool = True, alpha: float = 0.05
          ) -> tuple[dict, dict, list[str]]:
    """The mixed model of a table with missing values: (the model's results, its fit for the post tests, warnings)."""
    ks = dict(zip("rab", x.shape[:3], strict=True))
    lines, groups = arrange(x, w)
    u = "".join(f for f in "rab" if f not in w)
    cells = list(itertools.product(*[range(ks[f]) for f in w]))
    y, lv, sub = [], [], []
    for i, (line, g) in enumerate(zip(lines, groups, strict=True)):
        for c, v in zip(cells, line, strict=True):
            if np.isfinite(v):
                at = dict(zip(u + w, (*g, *c), strict=True))
                y.append(float(v))
                lv.append([at[f] for f in "rab"])
                sub.append(i)
    y, lv, sub = np.array(y), np.array(lv), np.array(sub)
    n_obs, n_sub, n_cells = len(y), len(lines), int(np.prod(x.shape[:3]))
    missing = n_sub * len(cells) - n_obs

    def row(levels) -> np.ndarray:
        """The fixed effects of one cell; a factor at None: averaged over its levels."""
        co = {f: np.zeros((1, ks[f] - 1)) if q is None else _effect(np.array([q]), ks[f])
              for f, q in zip("rab", levels, strict=True)}
        out = [np.ones(1)]
        for e in EFFECTS:
            m = np.ones(1)
            for f in e:
                m = np.kron(m, co[f][0])
            out.append(m)
        return np.concatenate(out)

    xf = np.array([row(q) for q in lv])
    idx, at_ = {}, 1
    for e in EFFECTS:
        d = int(np.prod([ks[f] - 1 for f in e]))
        idx[e] = list(range(at_, at_ + d))
        at_ += d
    rnd = [v for v in ["", *subsets(w)] if v != w]
    zs = []
    for v in rnd:
        keys = [(s, *(q["rab".index(f)] for f in v)) for s, q in zip(sub.tolist(), lv.tolist(), strict=True)]
        levels = {k: i for i, k in enumerate(sorted(set(keys)))}
        z = np.zeros((n_obs, len(levels)))
        z[np.arange(n_obs), [levels[k] for k in keys]] = 1.0
        zs.append(z)
    fit = _reml(y, xf, zs)
    kept = [i for i, g in enumerate(fit["g"]) if g > 0] if remove_nonpositive else list(range(len(zs)))
    if len(kept) < len(zs):
        part = _reml(y, xf, [zs[i] for i in kept])
        g = np.zeros(len(zs))
        g[kept] = part["g"]
        fit = {**part, "g": g}
    beta, cov, s2 = fit["beta"], fit["cov"], fit["s2"]
    n_groups = int(np.prod([ks[f] for f in u])) if u else 1
    pooled = _pooled(lines, groups)
    fixed, dfs = {}, {}
    for e in EFFECTS:
        v = "".join(f for f in e if f in w)
        df = (n_sub - n_groups) * int(np.prod([ks[f] - 1 for f in v]))
        if v == w:  # the residual stratum loses the missing values
            df -= missing
        elif w == "rb" and "a" in e:  # Prism tests these on the residual's df (verified)
            df = (n_sub - n_groups) * (ks["r"] - 1) - missing
        if not kept:
            df = n_obs - n_cells
        dfs[e] = float(df)
        d1, d2, entry = float(len(idx[e])), float(df), {}
        if v and not assume_sphericity and w not in ("a", "b"):
            eps = epsilon(pooled, e, w, ks)
            entry["ggEpsilon"] = eps if math.isfinite(eps) else "undefined"
            d1, d2 = d1 * eps, d2 * eps
        f = _wald(beta, cov, idx[e])
        entry["fTest"] = f_entry(f, d1, d2, alpha)
        fixed[effect_key(e)] = entry
    random_ = {matched_key(v): {"sd": math.sqrt(g * s2), "variance": float(g * s2)}
               for v, g in zip(rnd, fit["g"], strict=True)}
    random_["residual"] = {"sd": math.sqrt(s2), "variance": s2}
    if kept:
        chi = 2 * (Reml(y, xf, []).fit()["nll"] - fit["nll"])
        matching = {"status": "VALID", "chiSquared": float(chi), "df": float(len(kept)),
                    "pValue": _p(stats.chi2.sf(chi, len(kept)), alpha)}
    else:
        matching = {"status": "INVALID"}
    gone = len(zs) - len(kept)
    out = {"fixedEffects": fixed, "randomEffects": random_, "matchingTest": matching}
    strata = {v: float((n_sub - n_groups) * int(np.prod([ks[f] - 1 for f in v])) - (missing if v == w else 0))
              for v in ["", *subsets(w)]}
    info = {"beta": beta, "cov": cov, "df": dfs, "strata": strata, "row": row, "n_sub": n_sub, "missing": missing,
            "goodness": DG.reml_fit(fit["nll"], n_obs, xf.shape[1], len(kept) + 1)}
    return out, info, [] if not gone else ["RANDOM_EFFECT_REMOVED"] if gone == 1 else ["RANDOM_EFFECTS_REMOVED"]
