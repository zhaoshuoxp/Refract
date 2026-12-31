"""Nonlinear regression across data sets: global fits with shared parameters
(constraint type SHARE) and model comparison (`modelComparison.type`
TWO_MODLES [sic], CONSTRAINED_PARAMETER, SHARED_PARAMETERS; method
STAT_TEST = extra sum-of-squares F test, AIC_TEST = AICc), with Prism's
result keys (verified against a Prism-made sample and
tools/nl_compare_parity.py).

Output (`analysis`): {"status", "modelComparison"?, "models"}, where a model
fitted per data set is keyed "<model>|col<i>" and holds refract.stats.nonlinear
.fit_dataset's flat result, and a global model is keyed "<model>|global" with
one layer per parameter: {"shared": entry} or {"0": entry, "1": entry, ...}
(entries carry dsList); its goodnessOfFit r2/ss are {"global", "0", ...} and
its covariance cells {"0": corr, ...} (each data set's parameters).
"""

from __future__ import annotations

import copy
import math
from itertools import pairwise

import numpy as np

from . import fit_diagnostics as FD
from . import nonlinear as NL
from ._scipy import special, stats
from .equation import Model, expression, slope
from .numeric import stored


def _shared(constraints: dict) -> list[str]:
    return [n for n, c in (constraints or {}).items() if isinstance(c, dict) and c.get("type") == "SHARE"]


class _GlobalModel:
    """Callable for refract.stats.nonlinear.Fit: one expanded parameter vector
    (shared parameters once, the others per data set) over the stacked data."""

    def __init__(self, models: list[Model], names, layout, xs_list):
        self.models, self.names, self.layout, self.xs_list = models, names, layout, xs_list
        self.pos = {key: i for i, key in enumerate(layout)}
        self.ends = np.cumsum([0, *(len(xs) for xs in xs_list)])
        # one equation for all the data sets (no lines of their own): evaluated once for all the points,
        # each with its own data set's parameters
        self.xs = np.concatenate(xs_list) if len({m.source for m in models}) == 1 else None
        self.of = np.array([[self.at(n, d) for d in range(len(models))] for n in names])
        self.set = np.repeat(np.arange(len(xs_list)), np.diff(self.ends))

    def ds_params(self, p, d) -> np.ndarray:
        return np.array([p[self.at(n, d)] for n in self.names])

    def at(self, n: str, d: int) -> int:
        """The place of data set d's parameter n in the expanded vector."""
        return self.pos[(n, None)] if (n, None) in self.pos else self.pos[(n, d)]

    def __call__(self, _xs, p):
        if self.xs is not None:
            return self.models[0](self.xs, np.asarray(p, float)[self.of[:, self.set]])
        return np.concatenate([self.models[d](xs, self.ds_params(p, d)) for d, xs in enumerate(self.xs_list)])

    def jacobian(self, p, free: list[int]) -> np.ndarray | None:
        """d model / d p for the parameters `free`, or None (see Model.gradient). The data sets' own values of one
        parameter move different points: they are taken together."""
        p = np.asarray(p, float)
        out, column = np.zeros((int(self.ends[-1]), len(free))), {i: c for c, i in enumerate(free)}
        for n, places in enumerate(self.of):
            if not column.keys() & set(places.tolist()):
                continue
            if self.xs is not None:
                g = self.models[0].gradient(self.xs, p[self.of[:, self.set]], n)
                each = None if g is None else [g[a:b] for a, b in pairwise(self.ends)]
            else:
                each = [m.gradient(xs, p[self.of[:, d]], n) for d, (m, xs) in enumerate(zip(self.models, self.xs_list, strict=True))]
            if each is None or any(g is None for g in each):
                return None
            for d, i in enumerate(places):
                if i in column:
                    out[self.ends[d]:self.ends[d + 1], column[i]] = each[d]
        return out

    def gradient(self, _xs, p, i: int):
        n, only = self.layout[i]
        out = np.zeros(int(self.ends[-1]))
        for d, xs in enumerate(self.xs_list):
            if only in (None, d):
                g = self.models[d].gradient(xs, self.ds_params(p, d), self.names.index(n))
                if g is None:
                    return None
                out[self.ends[d]:self.ends[d + 1]] = g
        return out


def _slices(datas: list) -> list[slice]:
    ends = np.cumsum([0, *(len(d.xs) for d in datas)])
    return [slice(int(a), int(b)) for a, b in pairwise(ends)]


def _summary(datas: list, outliers: list | None = None) -> dict:
    return {str(d): {**v.summary(), **({} if outliers is None else {"outliersCount": outliers[d]["outliersCount"]})}
            for d, v in enumerate(datas)}


def fit_global(params: dict, x, datasets, titles=None, data_format: str = "y_replicates") -> dict:
    """Fit of all data sets at once, the SHARE parameters common: least squares (weighted or not, after
    ROUT or not), robust or Poisson, as each data set's own fit (refract.stats.nonlinear) and as Prism.
    Returns the global model value (see module docstring)."""
    meth = params.get("method", {})
    fitting = meth.get("fittingMethod", "LS")
    eq = params["model"]["equation"]
    names = list(eq["parameters"])
    cons = params["model"].get("constraints") or {}
    shared = set(_shared(cons))
    k_ds = len(datasets)
    models = [Model(eq["definition"], names, NL.place(params, d)) for d in range(k_ds)]
    datas = [NL.Data(params, x, subs, data_format) for subs in datasets]
    for d, data in enumerate(datas):
        if not len(data.xs):
            raise ValueError(f"data set {(titles or [])[d] if titles and d < len(titles) else d + 1} has no points to fit")
    layout = [(n, None) for n in names if n in shared] + [(n, d) for d in range(k_ds) for n in names if n not in shared]
    init = [NL._initial(params, eq, names, d, v.xs, v.ys) for d, v in enumerate(datas)]
    own0 = [names.index(n) for n, _ in layout]
    if fitting == "DO_NOT_FIT":  # nothing brings the data sets' values together: their mean (verified)
        p0 = [float(np.mean([v[i] for v in init])) if d is None else init[d][i]
              for i, (_, d) in zip(own0, layout, strict=True)]
    else:
        p0 = [init[0][i] if d is None else init[d][i] for i, (_, d) in zip(own0, layout, strict=True)]
    keys = [n if d is None else f"{n}#{d}" for n, d in layout]
    # parameters that a data set's own lines of the equation do not use: not fitted there, and not counted
    unused = {(names[i], d) for d, v in enumerate(datas) for i in NL.idle(models[d], v.xs, init[d])}
    unused |= {(n, None) for n in shared if all((n, d) in unused for d in range(k_ds))}
    econs = {}
    for (n, _d), key in zip(layout, keys, strict=True):
        c = cons.get(n)
        if isinstance(c, dict) and c.get("type") in ("CONST", "GREATER", "LESS", "GREATER_OR_EQUAL", "LESS_OR_EQUAL"):
            econs[key] = c
    for (n, d), key, v in zip(layout, keys, p0, strict=True):
        if (n, d) in unused:
            econs[key] = {"type": "CONST", "value": v}
    gm = _GlobalModel(models, names, layout, [v.xs for v in datas])
    xs_all, ys_all = np.concatenate([v.xs for v in datas]), np.concatenate([v.ys for v in datas])
    weights = NL.Weights.stack([(v.weights, len(v.xs)) for v in datas])
    fit = NL.Fit(gm, keys, xs_all, ys_all, p0, econs, weights, fitting == "POISSON")
    n, k = sum(v.n for v in datas), len(fit.free)

    def bare(status: str) -> dict:
        full = fit.p0.copy()
        for i, v in fit.fixed.items():
            full[i] = v

        def e(n_, d):
            i = gm.at(n_, 0 if d is None else d)
            return {"status": "CONSTANT" if i in fit.fixed else "REGULAR", "estimate": float(full[i]),
                    "dsList": list(range(k_ds)) if d is None else [d]}

        pars = {n_: {"shared": e(n_, None)} if n_ in shared else {str(d): e(n_, d) for d in range(k_ds)} for n_ in names}
        return {"status": status, "modelDescription": eq.get("name", ""), "parameters": pars, "iterationCount": 0.0,
                "_n": n, "_k": k, "_summary": _summary(datas),
                "_fit": [{**NL.fitted_points(d, eq, gm.ds_params(full, d), v.xs, v.ys, np.zeros(len(v.xs))),
                          "drawn": status == "NOT_PROCESSED"}
                         for d, v in enumerate(datas)]}

    if not fit.starts():
        out = bare("INVALID_IV")
    elif fitting == "DO_NOT_FIT":
        out = bare("NOT_PROCESSED")
    elif any(v.impossible for v in datas):
        out = bare("WEIGHTING_IMPOSSIBLE")
    elif n < k:  # (as one data set's fit)
        out = bare("NOT_ENOUGH_DATA")
    else:
        try:
            out = _fit_all(params, x, datasets, data_format, eq, names, cons, shared, datas, gm, fit, n, k)
        except NL.WeightingImpossible:
            out = bare("WEIGHTING_IMPOSSIBLE")
        except NL.FitFailed:
            out = bare("WEIGHTING_IMPOSSIBLE" if NL.weighting_of(params) != "NO_WEIGHTING" else "INTERRUPTED")
    for (nm, d) in unused:
        layer = out["parameters"][nm]
        for key in ([str(d)] if nm not in shared and d is not None else ["shared"] if d is None else []):
            layer[key] = {"status": "UNDEFINED_ON_DS", "dsList": layer[key]["dsList"]}
        for tr in eq.get("transforms", []):
            if NL.uses(tr["definition"], nm):
                for key, e in out["parameters"].get(tr["name"], {}).items():
                    if d in e["dsList"] or d is None:
                        out["parameters"][tr["name"]][key] = {"status": "UNDEFINED_ON_DS", "dsList": e["dsList"]}
    return out


def _fit_all(params, x, datasets, data_format, eq, names, cons, shared, datas, gm, fit, n, k) -> dict:
    k_ds, layout, xs_all, ys_all = len(datas), gm.layout, fit.xs, fit.ys
    meth = params.get("method", {})
    q, ss = fit.solve()
    q, ss = fit.solve(q)
    # more starts: each data set's own fit, the shared parameters at each data
    # set's value and at their mean; keep the lowest SS (a single start can
    # stop in a worse local minimum where Prism does not)
    sep = []
    plain = {**params, "diagnostics": {}, "confidence": {"ciMethod": "WALD"},
             "method": {**meth, "fittingMethod": "POISSON" if fit.poisson else "LS", "outliers": {"method": "DO_NOT_HANDLE"}},
             "model": {**params["model"], "constraints": {n_: c for n_, c in cons.items() if n_ not in shared}}}
    for d, subs in enumerate(datasets):
        try:
            f_d = NL.fit_dataset(plain, x, subs, d, data_format=data_format)
            sep.append(None if f_d["status"] == "WEIGHTING_IMPOSSIBLE" else
                       {n_: v.get("estimate") for n_, v in f_d["parameters"].items()})
        except (ValueError, np.linalg.LinAlgError):
            sep.append(None)
    if all(sep):
        def begin(n_, d, src, i):  # (None: a parameter the data set's own lines of the equation do not use)
            own = [sep[e][n_] for e in range(k_ds) if sep[e][n_] is not None]
            v = sep[d][n_] if d is not None else None if src == "mean" else sep[src][n_]
            return v if v is not None else fit.p0[i] if d is not None or not own else np.mean(own)

        for src in [*range(k_ds), "mean"]:
            start = np.array([begin(n_, d, src, i) for i, (n_, d) in enumerate(layout)])
            q1, ss1 = fit.solve(np.array([start[i] for i in fit.free]))
            if ss1 < ss * (1 - 1e-12):
                q, ss = fit.solve(q1)
    fit.reweight(q)
    parts = _slices(datas)
    if meth.get("fittingMethod", "LS") == "ROBUST":
        return _robust(params, eq, names, shared, datas, gm, fit, q, n, k)
    out_cfg = meth.get("outliers", {})
    if out_cfg.get("method", "DO_NOT_HANDLE") == "ELIMINATE" and not fit.poisson:
        # one robust fit and one scatter for all the data; the outliers are listed per data set (verified)
        q_pct, flags = out_cfg.get("q", 1.0), NL.rout_flags(fit, q, out_cfg.get("q", 1.0), NL._criterion(params))
        own = [[f - sl.start for f in flags if sl.start <= f < sl.stop] for sl in parts]
        entries = [NL.outlier_entry(v.xs, v.ys, v.ids, own[d], q_pct, d) for d, v in enumerate(datas)]
        p2 = {**params, "method": {**meth, "outliers": {"method": "DO_NOT_HANDLE"}}}
        out = fit_global(p2, x, without(params, datas, entries), None, data_format)
        out["_outliers"], out["_summary"] = entries, _summary(datas, entries)
        return out
    df = n - k
    j = fit.jacobian(q)
    # a parameter whose sensitivity has vanished (e.g. a Hill slope run off to a
    # step) is UNSTABLE: no SE / CI, and left out of the covariance (Prism)
    # (also small relative to the parameter's size, so a change of units does not make it "unstable")
    norms = np.linalg.norm(j, axis=0)
    sens = norms * np.abs(q)
    unstable = {kk for kk in range(k) if norms[kk] <= 1e-9 * max(norms.max(), 1e-300)
                and sens[kk] <= 1e-9 * max(sens.max(), 1e-300)}
    keep = [kk for kk in range(k) if kk not in unstable]
    s2 = 1.0 if fit.poisson else ss / df if df > 0 else math.nan
    cov_u = np.full((k, k), np.nan)
    info = NL.poisson_information(fit, q) if fit.poisson else None
    cov_u[np.ix_(keep, keep)] = NL.inv_jtj(j[:, keep]) if info is None else NL._inverse(info[np.ix_(keep, keep)])
    cov = cov_u * s2
    se = np.sqrt(np.abs(np.diag(cov)))
    conf = params.get("confidence", {})
    level = conf.get("confidenceLevel", 95.0)
    profile = conf.get("ciMethod", "PROFILE_LIKELIHOOD") == "PROFILE_LIKELIHOOD"
    diag = params.get("diagnostics") or {}
    dep = FD.dependency(j, cov_u) if info is None else 1 - 1 / (np.diag(cov_u) * np.diag(info))
    vague = NL.ambiguous(conf, dep)
    skew = FD.skewness(fit, q, j, cov_u, s2) if diag.get("parSkewness") and not fit.poisson and df > 0 else None
    tc = stats.t.ppf(1 - (1 - level / 100) / 2, df) if df > 0 else math.nan
    se_p = np.where(np.isfinite(se), se, 1.0)
    warn: list[str] = []
    if not conf.get("calcCI", True) or (fit.poisson and not profile) or df <= 0:
        cis = [(None, None)] * k
    elif profile and not (fit.weights is not None and fit.weights.power and not fit.poisson and fit.linear(q)):
        cis = NL._profile_ci(fit, q, ss, df, se_p, level)
        fit.reweight(q)
        if any(None in c for kk, c in enumerate(cis) if kk not in unstable | vague):
            warn.append("INCOMPLETE_CI")
    else:
        cis = [(q[i] - tc * se[i], q[i] + tc * se[i]) for i in range(k)]
    cis = [(None, None) if kk in unstable | vague else c for kk, c in enumerate(cis)]
    full = fit.full(q)
    free_pos = {fit.free[kk]: kk for kk in range(k)}
    hit = fit.at_bound(q, j)
    undef = {"lower": "undefined", "upper": "undefined", "level": level}

    def extras(kk):
        out = {"dependency": stored(dep[kk])} if diag.get("parDependency") else {}
        if skew is not None:
            out["skewness"] = stored(skew[kk])
        return out

    def entry(i, ds_list):
        if i not in free_pos:
            return {"status": "CONSTANT", "estimate": float(full[i]), **({} if fit.poisson else {"se": "undefined"}), "ci": dict(undef), **NL.fixed_extras(diag, fit),
                    "dsList": ds_list}
        kk = free_pos[i]
        if kk in hit:  # (as one data set's fit)
            return {"status": "HIT_CONSTRAINT", "estimate": float(full[i]), **({} if fit.poisson else {"se": "undefined"}), "ci": dict(undef),
                    **extras(kk), **({"skewness": "undefined"} if skew is not None else {}), "dsList": ds_list}
        if kk in unstable:
            return {"status": "UNSTABLE", "estimate": float(full[i]), "se": "undefined", "ci": dict(undef), **extras(kk),
                    "dsList": ds_list}
        lo, hi = cis[kk]
        return {"status": "UNSTABLE" if kk in vague else "REGULAR", "estimate": float(full[i]), **({} if fit.poisson else {"se": stored(se[kk])}),
                "ci": {"lower": "undefined" if lo is None else float(lo), "upper": "undefined" if hi is None else float(hi),
                       "level": level}, **extras(kk), "dsList": ds_list}

    units = fit.units(q)
    pars: dict = {}
    for n_ in names:
        if n_ in shared:
            pars[n_] = {"shared": entry(gm.pos[(n_, None)], list(range(k_ds)))}
        else:
            pars[n_] = {str(d): entry(gm.pos[(n_, d)], [d]) for d in range(k_ds)}
    # transforms: per data set, or shared when every parameter they use is shared
    for tr in eq.get("transforms", []):
        g = expression(tr["definition"], names)
        used = [nm for nm in names if NL.uses(tr["definition"], nm)]
        groups = [None] if used and all(u in shared for u in used) else list(range(k_ds))
        layer = {}
        for d in groups:
            dd = 0 if d is None else d
            pd = gm.ds_params(full, dd)
            est = float(g(pd))
            grad = np.zeros(k)
            for u, nm in enumerate(names):
                kk = free_pos.get(gm.at(nm, dd))
                if kk is not None:
                    grad[kk] = slope(g, pd, u, units[kk])
            e = {"status": "REGULAR", "estimate": est}
            if any(grad[kk] != 0 for kk in hit):
                layer["shared" if d is None else str(d)] = {"status": "HIT_CONSTRAINT", "estimate": est, "se": "undefined",
                                                            "ci": dict(undef), "dsList": list(range(k_ds)) if d is None else [d]}
                continue
            free_used = [gm.pos[(u, None)] if (u, None) in gm.pos else gm.pos[(u, dd)] for u in used]
            free_used = [i for i in free_used if i in free_pos]
            if tr.get("ciMethod") == "ASYMMETRICAL" and len(free_used) > 1:  # the value alone (as nonlinear)
                layer["shared" if d is None else str(d)] = {**e, "dsList": list(range(k_ds)) if d is None else [d]}
                continue
            if tr.get("ciMethod") == "ASYMMETRICAL" and len(free_used) == 1:
                lo, hi = cis[free_pos[free_used[0]]]
                ends = []
                for v in (lo, hi):
                    if v is None:
                        ends.append(None)
                        continue
                    pp = full.copy()
                    pp[free_used[0]] = v
                    ends.append(float(g(gm.ds_params(pp, dd))))
                ci = {"lower": "undefined", "upper": "undefined"} if None in ends else {"lower": min(ends), "upper": max(ends)}
            else:
                se_t = float(np.sqrt(max(grad @ cov @ grad, 0.0)))
                if not fit.poisson:
                    e["se"] = stored(se_t)
                ci = ({"lower": "undefined", "upper": "undefined"} if profile or fit.poisson or not conf.get("calcCI", True)
                      else {"lower": est - tc * se_t, "upper": est + tc * se_t})
            if any(grad[kk] != 0 for kk in vague):
                e["status"], ci = "UNSTABLE", {"lower": "undefined", "upper": "undefined"}
            e["ci"] = {**ci, "level": level}
            e["dsList"] = list(range(k_ds)) if d is None else [d]
            layer["shared" if d is None else str(d)] = e
        pars[tr["name"]] = layer
    # covariance: the correlation matrix of each data set's parameters (shared ones included)
    sd = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):  # SD 0 (exact fit): the cell is "undefined" below
        corr = cov / np.outer(sd, sd)
    covariance: dict = {}
    for a in names:
        covariance[a] = {}
        for b in names:
            cell = {}
            for d in range(k_ds):
                ia = gm.pos[(a, None)] if (a, None) in gm.pos else gm.pos[(a, d)]
                ib = gm.pos[(b, None)] if (b, None) in gm.pos else gm.pos[(b, d)]
                ok = ia in free_pos and ib in free_pos and np.isfinite(corr[free_pos[ia], free_pos[ib]])
                cell[str(d)] = float(corr[free_pos[ia], free_pos[ib]]) if ok else "undefined"
            covariance[a][b] = cell
    out = {"status": "HIT_CONSTRAINT" if hit else "AMBIGUOUS" if vague else "COMPLETED", "modelDescription": eq.get("name", ""), "parameters": pars,
           "covariance": covariance}
    alpha, r, sfx = FD.alpha_of(params), -fit.resid(q), NL._suffix(params)
    fitted = np.asarray(gm(None, full), float)
    each = np.concatenate([v.residuals(r[sl]) for v, sl in zip(datas, parts, strict=True)])

    def layers(f, whole=True):  # a value for all the data, and one per data set
        return {**({"global": f(slice(None))} if whole else {}), **{str(d): f(sl) for d, sl in enumerate(parts)}}

    if fit.poisson:
        lfv = layers(lambda sl: NL.poisson_lfv(ys_all[sl], fitted[sl]))
        dev = NL.deviance(ys_all, fitted)
        null = NL.deviance(ys_all, np.full(len(ys_all), ys_all.mean()))
        out["goodnessOfFit"] = {"pseudoR2": 1 - dev / null if null > 0 else "undefined", "lfv": lfv,
                                "dispersion": float(((ys_all - fitted) ** 2 / fitted).sum()) / df if df > 0 else "undefined",
                                "deviance": dev,
                                "aicc": 2 * lfv["global"] + 2 * k + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else "undefined"}
    else:
        w = np.ones(len(ys_all)) if fit.sw is None else fit.sw ** 2
        within = np.zeros(len(ys_all)) if fit.weights is None else fit.weights.at(None if not fit.weights.power else fitted)[1]

        def about_mean(sl):
            m = ys_all[sl].mean() if fit.sw is None else float((w[sl] * ys_all[sl]).sum() / w[sl].sum())
            return float((w[sl] * (ys_all[sl] - m) ** 2).sum()) + float(within[sl].sum())

        ssd = {**layers(lambda sl: float(r[sl] @ r[sl]) + float(within[sl].sum())), "global": ss}
        sst = layers(about_mean)
        g = NL.goodness(ss, sst["global"], n, k, sfx)
        g["r2" + sfx] = {d: 1 - ssd[d] / sst[d] if sst[d] > 0 else "undefined" for d in ssd}
        g["ss" + sfx] = ssd
        out["goodnessOfFit"] = g
        tests = layers(lambda sl: FD.normality_tests(diag, each[sl], alpha))
        if tests["global"]:
            out["normalityTests"] = tests
    on = FD.on_curve(r, float(np.abs(ys_all if fit.sw is None else fit.sw * ys_all).max()))
    if diag.get("runsTest"):
        out["runsTest"] = layers(lambda sl: FD.runs(diag, xs_all[sl], on[sl], alpha, warn), whole=False)
    if diag.get("replicatesTest"):
        out["replicatesTest"] = {"status": "INVALID"} if fit.poisson else _replicates(datas, parts, fitted, w, within, k, alpha)
    if diag.get("homoscedasticityTest") and not fit.poisson:
        out["homoscedasticityTest"] = layers(lambda sl: FD.homoscedasticity(each[sl], fitted[sl], alpha))
    fits = []
    for d, sl in enumerate(parts):
        at = [gm.at(n_, d) for n_ in names]
        free = [i for i, a in enumerate(at) if a in free_pos]
        ix = [free_pos[at[i]] for i in free]
        fits.append(NL.fitted_points(d, eq, gm.ds_params(full, d), xs_all[sl], ys_all[sl], r[sl], free, cov[np.ix_(ix, ix)], df, s2))
    return {**out, "_n": n, "_k": k, "_warnings": warn, "_summary": _summary(datas), "_fit": fits}


def _replicates(datas, parts, fitted, w, within, k: int, alpha: float) -> dict:
    """One replicates test over all the data sets: a group of replicates is one X of one data set."""
    xs = np.concatenate([np.unique(v.xs, return_inverse=True)[1] + d * 1e6 for d, v in enumerate(datas)])
    return FD.replicates_test(xs, np.concatenate([v.ys for v in datas]), fitted, k, alpha, w,
                              np.concatenate([v.count for v in datas]), within)


def _robust(params, eq, names, shared, datas, gm, fit, q, n, k) -> dict:
    """The robust fit of all data sets with one RSDR: estimates only (as each data set's own)."""
    fit = fit.unweighted()
    q, s = NL.robust_fit_scaled(fit, q, NL._criterion(params))
    full, r, k_ds = fit.full(q), -fit.resid(q), len(datas)
    dep = {"dependency": "undefined"} if (params.get("diagnostics") or {}).get("parDependency") else {}

    def e(n_, d):
        i = gm.at(n_, 0 if d is None else d)
        return {"status": "CONSTANT" if i in fit.fixed else "REGULAR", "estimate": float(full[i]),
                **({} if i in fit.fixed else dep), "dsList": list(range(k_ds)) if d is None else [d]}

    pars = {n_: {"shared": e(n_, None)} if n_ in shared else {str(d): e(n_, d) for d in range(k_ds)} for n_ in names}
    for tr in eq.get("transforms", []):
        g = expression(tr["definition"], names)
        used = [nm for nm in names if NL.uses(tr["definition"], nm)]
        one = bool(used) and all(u in shared for u in used)
        pars[tr["name"]] = {"shared" if one else str(d): {
            "status": "REGULAR", "estimate": stored(g(gm.ds_params(full, d))), "dsList": list(range(k_ds)) if one else [d]}
            for d in (range(1) if one else range(k_ds))}
    parts, merit = _slices(datas), np.log1p((r / s) ** 2) if s else np.zeros(len(r))
    out = {"status": "COMPLETED", "modelDescription": eq.get("name", ""), "parameters": pars,
           "goodnessOfFit": {"ss" + NL._suffix(params): {"global": float(merit.sum()),
                                                        **{str(d): float(merit[sl].sum()) for d, sl in enumerate(parts)}},
                             "rsdr": s, "aicc": "undefined"}}
    diag, warn = params.get("diagnostics") or {}, []
    if diag.get("runsTest"):
        on = FD.on_curve(r, float(np.abs(fit.ys).max()))
        out["runsTest"] = {str(d): FD.runs(diag, fit.xs[sl], on[sl], FD.alpha_of(params), warn) for d, sl in enumerate(parts)}
    if diag.get("replicatesTest"):
        out["replicatesTest"] = {"status": "INVALID"}
    return {**out, "_n": n, "_k": k, "_warnings": warn, "_summary": _summary(datas),
            "_fit": [NL.fitted_points(d, eq, gm.ds_params(full, d), v.xs, v.ys, r[sl])
                     for d, (v, sl) in enumerate(zip(datas, parts, strict=True))]}


def without(params: dict, datas: list, entries: list) -> list:
    """The data sets without the outliers of `entries` (nonlinear.outlier_entry, one per data set)."""
    average = params.get("data", {}).get("handleReplicatesAs", "INDIVIDUAL") != "INDIVIDUAL"
    return [NL._without(v.subs, [(o["id"][1], o["id"][2]) for o in e["outliersList"]], average)
            for v, e in zip(datas, entries, strict=True)]


# --------------------------------------------------------------- comparison
def _p(value, alpha):
    if not isinstance(value, float):
        return {"value": "undefined", "level": alpha, "isSignificant": False, "state": "P_VALUE_EQUAL"}
    return {"value": value, "level": alpha, "isSignificant": bool(value < alpha), "state": "P_VALUE_EQUAL"}


def _aicc(ss, n, k):
    """AICc, or None when it is not defined (a perfect fit, or n <= K + 1)."""
    kp = k + 1
    if not (ss > 0 and n - kp - 1 > 0):
        return None
    return n * math.log(ss / n) + 2 * kp + 2 * kp * (kp + 1) / (n - kp - 1)


def _no_test(name: str, status: str, s: tuple, c: tuple, sides: list[tuple]) -> dict:
    """Two models that cannot be compared: no decision, no statistic."""
    simple, complex_ = ({"status": "UNKNOWN", "name": m[1], "key": m[0], "ss": ss, "df": float(df)}
                        for m, (ss, df) in zip((s, c), sides, strict=True))
    return {name: {"status": status, "isRun": False, "preferredModelName": "", "preferredModelKey": "",
                   "simpleModel": simple, "complexModel": complex_}}


def _likelihood_ratio(alpha: float, m1: tuple, s: tuple, c: tuple) -> dict:
    """Two Poisson fits: twice the difference of the log-likelihoods against chi-square (ss: minus the
    log-likelihood)."""
    simple, complex_ = ({"status": "REGULAR", "name": m[1], "key": m[0], "logLikelihood": m[2], "df": float(m[3])}
                        for m in (s, c))
    if s[3] == c[3]:
        status, pref, ratio, p = "MODELS_EQUAL_DF", m1, "undefined", "undefined"
    else:
        status, ratio = "CALCULATED", 2 * (s[2] - c[2])
        p = float(stats.chi2.sf(max(ratio, 0.0), s[3] - c[3]))
        pref = c if p < alpha else s
    return {"lrTest": {"status": status, "isRun": True, "preferredModelName": pref[1], "preferredModelKey": pref[0],
                       "simpleModel": simple, "complexModel": complex_,
                       "summary": {"likelihoodRatio": ratio, "pValue": _p(p, alpha)}}}


def _compare(method: str, alpha: float, m1: tuple, m2: tuple, fitting: str = "LS") -> dict:
    """m = (key, name, ss, df, n, k). Simple model: the one with more df.
    ss None: the model has no fit. fitting POISSON: ss is minus the log-likelihood.
    A robust fit has no sum of squares to compare: UNKNOWN and not run, as Prism's F test of two robust
    fits (its AICc comparison of them reports a difference of 0 or "undefined" as if calculated; here it
    is UNKNOWN too)."""
    s, c = (m2, m1) if m2[3] > m1[3] else (m1, m2)
    name = "aicTest" if method == "AIC_TEST" else "fTest"
    if fitting == "ROBUST":
        return _no_test(name, "UNKNOWN", m2, m2, [("undefined", -1.0)] * 2)
    if s[2] is None or c[2] is None:
        both = s[2] is None and c[2] is None
        return _no_test(name, "NOT_CONVERGED_VS_NOT_CONVERGED" if both else "UNKNOWN", s, c,
                        [("undefined" if m[2] is None else m[2], m[3]) for m in (s, c)])
    if fitting == "POISSON" and method != "AIC_TEST":
        return _likelihood_ratio(alpha, m1, s, c)
    if method == "AIC_TEST":
        def aicc(m):
            if fitting != "POISSON":
                return _aicc(m[2], m[4], m[5])
            n, k = m[4], m[5]
            return 2 * m[2] + 2 * k + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else None

        a_s, a_c = aicc(s), aicc(c)
        if a_s is None or a_c is None:
            raise ValueError("AICc is not defined for these fits (a perfect fit, or too few points for the "
                             "number of parameters), so the models cannot be compared by AICc")
        delta = a_s - a_c
        p_s = float(special.expit(-delta / 2))  # 1 / (1 + exp(delta / 2)), without overflow
        pref = s if p_s >= 0.5 else c
        ratio = math.exp(abs(delta) / 2) if abs(delta) < 1400 else "undefined"
        return {"aicTest": {"status": "CALCULATED", "isRun": True, "preferredModelName": pref[1], "preferredModelKey": pref[0],
                            "simpleModel": {"status": "REGULAR", "name": s[1], "key": s[0], "probability": p_s},
                            "complexModel": {"status": "REGULAR", "name": c[1], "key": c[0], "probability": 1 - p_s},
                            "summary": {"aicDifference": delta,
                                        "probabilitiesRatio": ratio}}}
    simple = {"status": "REGULAR", "name": s[1], "key": s[0], "ss": s[2], "df": float(s[3])}
    complex_ = {"status": "REGULAR", "name": c[1], "key": c[0], "ss": c[2], "df": float(c[3])}
    if s[3] == c[3]:  # equal df: no test (verified)
        return {"fTest": {"status": "MODELS_EQUAL_DF", "isRun": True, "preferredModelName": m1[1], "preferredModelKey": m1[0],
                          "simpleModel": simple, "complexModel": complex_,
                          "summary": {"f": "undefined", "dfNumerator": 0.0, "dfDenominator": float(c[3]),
                                      "pValue": _p("undefined", alpha)}}}
    dfn = s[3] - c[3]
    if not (c[3] > 0 and c[2] > 0):
        raise ValueError("the more complex model fits every point exactly (or has no degrees of freedom left), "
                         "so the extra-sum-of-squares F test is not defined")
    f = ((s[2] - c[2]) / dfn) / (c[2] / c[3])
    p = float(stats.f.sf(f, dfn, c[3]))
    pref = c if p < alpha else s
    return {"fTest": {"status": "CALCULATED", "isRun": True, "preferredModelName": pref[1], "preferredModelKey": pref[0],
                      "simpleModel": simple, "complexModel": complex_,
                      "summary": {"f": f, "dfNumerator": float(dfn), "dfDenominator": float(c[3]), "pValue": _p(p, alpha)}}}


def _titles(mc: dict, params: dict, other: dict) -> tuple[str, str]:
    """Model titles from `modelComparison.options` (Prism builds them from it;
    the fits come from modelToCompare's constraints)."""
    t = mc.get("type")
    opt = mc.get("options") or {}
    e1, e2 = params["model"]["equation"].get("name", ""), other["model"]["equation"].get("name", "")
    if t == "CONSTRAINED_PARAMETER":
        nm, v = opt.get("parameterName", ""), opt.get("hypoteticalValue", 0.0)  # sic
        return f"{nm} unconstrained", f"{nm} = {v:g}"
    if t == "SHARED_PARAMETERS":
        sp = opt.get("sharedParameters") or []
        what = sp[0] if len(sp) == 1 else f"{len(sp)} parameters"
        return f"{what} different for at least one data set", f"{what} same for all data sets"
    if e1 == e2:
        return "Equation 1", "Equation 2"
    return e1, e2


def _free(params: dict) -> list[str]:
    cons = params["model"].get("constraints") or {}
    return [n for n in params["model"]["equation"]["parameters"] if (cons.get(n) or {}).get("type") != "CONST"]


def _fits(params, x, datasets, fmt):
    """[(col idx or None, flat value)] for one model specification."""
    if _shared(params["model"].get("constraints")):
        return [(None, fit_global(params, x, datasets, data_format=fmt))]
    fits = [(i, NL.fit_dataset(params, x, subs, i, data_format=fmt)) for i, subs in enumerate(datasets)]
    for _i, f in fits:
        left_out = (f.get("_outliers") or {}).get("outliersCount", 0)
        f["_n"], f["_k"] = f["dataSummary"]["yValuesAnalyzed"] - left_out, sum(
            f["parameters"].get(n, {}).get("status") != "UNDEFINED_ON_DS" for n in _free(params))
    few = [i for i, f in fits if f.get("status") == "NOT_ENOUGH_DATA"]
    if few:  # a comparison needs both models fitted to every data set
        raise ValueError("data set " + ", ".join(str(i + 1) for i in few) + " has fewer points than the model "
                         "has parameters to fit (a model comparison needs every data set fitted)")
    return fits


def _outliers(fits: list) -> list | None:
    """The outliers entries of one model's fits, one per data set (None: outliers were not looked for)."""
    out = [e for i, v in fits if "_outliers" in v for e in (v["_outliers"] if i is None else [v["_outliers"]])]
    return out or None


def analysis(params: dict, x, datasets, titles, fmt: str) -> dict:
    mc = params.get("modelComparison", {}) or {}
    specs = [("Model 1", params)]
    if mc.get("type", "NO_COMPARISON") != "NO_COMPARISON":
        other = copy.deepcopy(params)
        mtc = mc.get("modelToCompare", {})
        other["model"] = {**other["model"], **{k: v for k, v in mtc.items() if k in ("equation", "constraints", "initialValues")}}
        specs.append(("Model 2", other))
        names = _titles(mc, params, other)
    else:
        names = (params["model"]["equation"].get("name", ""),)
    meth = params.get("method") or {}
    fitting = meth.get("fittingMethod", "LS")
    models, per, data, warn = {}, {}, {}, []
    outliers, cleaned = None, datasets
    if len(specs) == 2 and (meth.get("outliers") or {}).get("method") == "ELIMINATE" and fitting in ("LS", "WLS"):
        # a comparison: the points that either model calls outliers are left out of both (verified)
        found = [_outliers(_fits(spec, x, datasets, fmt)) for _, spec in specs]
        if all(found):
            data_of = [NL.Data(params, x, subs, fmt) for subs in datasets]
            outliers = []
            for d, both in enumerate(zip(*found, strict=True)):
                cells = {tuple(o["id"][1:]) for e in both for o in e["outliersList"]}
                v = data_of[d]
                outliers.append(NL.outlier_entry(v.xs, v.ys, v.ids, [i for i, c in enumerate(v.ids) if tuple(c) in cells],
                                                 both[0]["q"], d))
            cleaned = without(params, data_of, outliers)
            specs = [(m, {**spec, "method": {**meth, "outliers": {"method": "DO_NOT_HANDLE"}}}) for m, spec in specs]
    for (mname, spec), title in zip(specs, names, strict=True):
        fits = _fits(spec, x, cleaned, fmt)
        if outliers is None:
            outliers = _outliers(fits)
        per[mname] = (title, fits)
        for i, v in fits:
            v.pop("_outliers", None)
            if i is None:
                data = {**v.pop("_summary"), **data}
            else:
                data.setdefault(str(i), v.pop("dataSummary"))
                v.pop("dataSummary", None)
                for par in v["parameters"].values():
                    par["dsList"] = [i]
            warn += [w for w in v.pop("_warnings", []) if w not in warn]
            v["modelDescription"] = title  # the model's title (verified)
            mid = {"model": {"name": mname, "title": title}}
            if i is not None:
                mid = {"col": {"title": titles[i], "idx": i}, **mid}
            models[f"{mname}|{'global' if i is None else f'col{i}'}"] = {"id": mid, "value": v}
    out = {"status": {"error": "VALID", "warning": warn}}
    if len(specs) == 2:
        alpha = mc.get("alpha", 0.05)
        method = mc.get("method", "STAT_TEST")
        (t1, f1), (t2, f2) = per["Model 1"], per["Model 2"]

        def stat(fits, key, title):
            def ss(i, v):
                g = v.get("goodnessOfFit") or {}
                s_ = g.get("lfv") if fitting == "POISSON" else g.get("ss", g.get("ssWeighted"))
                return s_["global"] if isinstance(s_, dict) else s_

            each = [ss(i, v) for i, v in fits]
            n, k = sum(v["_n"] for _, v in fits), sum(v["_k"] for _, v in fits)
            return (key, title, None if None in each else sum(each), n - k, n, k)

        comp = {}
        if all(i is not None for i, _ in f1 + f2):  # per data set
            for (i, v1), (_, v2) in zip(f1, f2, strict=True):
                ids = [{"col": {"title": titles[i], "idx": i}, "model": {"name": "Model 1", "title": t1}},
                       {"col": {"title": titles[i], "idx": i}, "model": {"name": "Model 2", "title": t2}}]
                comp[f"col{i}"] = {"id": ids, "value": _compare(method, alpha, stat([(i, v1)], "Model 1", t1),
                                                                stat([(i, v2)], "Model 2", t2), fitting)}
        else:
            ids = [{"model": {"name": "Model 1", "title": t1}}, {"model": {"name": "Model 2", "title": t2}}]
            comp["global"] = {"id": ids, "value": _compare(method, alpha, stat(f1, "Model 1", t1), stat(f2, "Model 2", t2),
                                                           fitting)}
        out["modelComparison"] = comp
    out["models"] = models
    cols = {str(i): {"col": {"title": titles[i], "idx": i}} for i in range(len(datasets))}
    out["dataSummary"] = {f"col{i}": {"id": cols[i], "value": v} for i, v in sorted(data.items(), key=lambda e: int(e[0]))}
    if outliers is not None:
        out["outliers"] = {f"col{i}": {"id": cols[str(i)], "value": v} for i, v in enumerate(outliers)}
        for i, v in enumerate(outliers):
            out["dataSummary"][f"col{i}"]["value"] = {
                **NL.Data(params, x, datasets[i], fmt).summary(), "outliersCount": v["outliersCount"]}
    if _has_unstable(models):  # Prism: the results carry the warning whenever a parameter is UNSTABLE (verified)
        out["status"]["warning"].insert(0, "UNSTABLE_PARAMETERS")
    return out


def _has_unstable(o) -> bool:
    """A parameter entry (at any nesting: per data set or shared) marked UNSTABLE."""
    if isinstance(o, dict):
        if o.get("status") == "AMBIGUOUS":  # the dependency rule: no warning (verified)
            return False
        return o.get("status") == "UNSTABLE" or any(_has_unstable(v) for v in o.values())
    if isinstance(o, list):
        return any(_has_unstable(v) for v in o)
    return False
