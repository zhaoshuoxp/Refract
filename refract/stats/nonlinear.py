"""Nonlinear regression (Prism: NONLINEAR_REGRESSION), least squares, one fit
per data set, with Prism's result keys.

The model comes from parameters.json (`model.equation.definition`, Prism's
equation language, refract.stats.equation); initial values from
`model.initialValues` (the values Prism stored) or the equation's rules;
constraints CONST / GREATER / LESS; confidence intervals WALD (asymptotic)
or PROFILE_LIKELIHOOD; transforms from `equation.transforms`.

Weighting (`method.weighting.type`) follows Prism 11.1 (E-fit): 1/Y, 1/Y^2
and 1/Y^K weight each point by the *curve's* Y, brought up to date at every
step of the fit (iteratively reweighted least squares, not a minimum of the
weighted sum of squares over the parameters); 1/X and 1/X^2 by |X|; 1/SD^2 by
an entered SD. A table of means with N counts every mean N times, and its SDs
give the scatter within the rows.
"""

from __future__ import annotations

import copy
import math
import re

import numpy as np

from . import fit_diagnostics as FD
from ._scipy import optimize, special, stats
from .equation import Model, expression, slope
from .numeric import Entered, stored


# ------------------------------------------------------------------ helpers
def inv_jtj(j: np.ndarray) -> np.ndarray:
    """(J'J)^-1 with the columns of J scaled to unit length first: parameters of very different
    size (Kd in mol/L next to Bmax in counts) would otherwise make pinv's relative cutoff drop
    the small singular values and report SEs of ~0."""
    j = np.where(np.isfinite(j), j, 0.0)  # a derivative that overflows says nothing
    d = np.linalg.norm(j, axis=0)
    d = np.where(d > 0, d, 1.0)
    js = j / d
    # from the singular values of J itself, not of J'J: forming J'J squares the condition number, and
    # nearly collinear columns (a line's intercept and slope with X on an offset of 1e8) then lose every
    # digit (slope variance 3e-18 for the exact 1/Sxx = 0.0238, fourth external review)
    _, s, vt = np.linalg.svd(js, full_matrices=False)
    keep = s > np.finfo(float).eps * max(js.shape) * (s[0] if len(s) else 0.0)
    inv = (vt[keep].T / s[keep] ** 2) @ vt[keep]
    return inv / np.outer(d, d)


def column_sizes(j: np.ndarray) -> np.ndarray:
    """The length of each column of J (1 for a column of zeros)."""
    d = np.linalg.norm(np.where(np.isfinite(j), j, 0.0), axis=0)
    return np.where(d > 0, d, 1.0)


def null_directions(j: np.ndarray) -> np.ndarray:
    """The directions in parameter space along which the fit does not change at all (J v = 0), as
    columns (k x m; m = 0 for a fit whose parameters are all determined), each parameter measured by what
    it does to the curve (column_sizes), so that units do not matter. They exist when the data
    cannot separate the parameters: a line through points that share one X, a 4PL through three
    distinct X values (rows of J at the same X are equal, so its rank is at most the number of
    distinct X). Same scaling and cutoff as inv_jtj."""
    js = np.where(np.isfinite(j), j, 0.0) / column_sizes(j)
    _, s, vt = np.linalg.svd(js, full_matrices=True)
    s = np.concatenate([s, np.zeros(vt.shape[0] - len(s))])
    return vt[s <= np.finfo(float).eps * max(js.shape) * (s[0] if len(s) else 0.0)].T


def undetermined(null: np.ndarray, grad: np.ndarray, sizes: np.ndarray) -> bool:
    """Whether a quantity with this gradient (in the free parameters) changes along a null direction:
    it then has no unique value from the data (not estimable). sizes: column_sizes of the fit's J."""
    if not null.shape[1]:
        return False
    g = np.asarray(grad, float) / sizes
    scale = float(np.linalg.norm(g))
    return scale > 0 and float(np.abs(g @ null).max()) > 1e-6 * scale


def x_limits(params: dict) -> tuple:
    """The fitted X range of the analysis (data.range minX / maxX when enabled)."""
    rng = params.get("data", {}).get("range", {})
    ends = [rng.get(k) or {} for k in ("minX", "maxX")]
    values = [e.get("value") if e.get("enabled") else None for e in ends]  # "undefined": no limit there
    return tuple(v if isinstance(v, int | float) and math.isfinite(v) else None for v in values)


def _points(x, subs, rng=None, individual=True, ids=None):
    """ids: a list that receives (row, subcolumn) of every point (subcolumn 0 of a row's mean)."""
    xs, ys, skipped = [], [], 0
    # a subcolumn's length is up to its last value: blank cells below it are not skipped values
    # (Prism, E-audit6 probe nl_too_few: [2, blank, blank] counts 1 X and 0 skipped)
    ends = [max((r + 1 for r, v in enumerate(s) if v is not None), default=0) for s in subs]
    for r, xv in enumerate(x):
        if xv is None or not math.isfinite(xv):
            continue
        if rng and ((rng[0] is not None and xv < rng[0]) or (rng[1] is not None and xv > rng[1])):
            continue
        vals = [s[r] for s in subs if r < len(s)]
        good = [v for v in vals if v is not None and math.isfinite(v)]
        skipped += sum(1 for s, e in zip(subs, ends, strict=True) if r < e and s[r] is None) if individual else 0
        if not good:
            continue
        if individual:
            xs.extend([float(xv)] * len(good))
            ys.extend(good)
            if ids is not None:
                ids.extend((r, si) for si, s in enumerate(subs)
                           if r < len(s) and s[r] is not None and math.isfinite(s[r]))
        else:
            xs.append(float(xv))
            ys.append(float(np.mean(good)))
            if ids is not None:
                ids.append((r, 0))
    return np.array(xs), np.array(ys), skipped


class WeightingImpossible(ValueError):
    """A point has no weight (X = 0 with 1/X, no SD or an SD of 0 with 1/SD^2, a curve without values)."""


CURVE_FLOOR = 1e-10  # the smallest |curve| a weight is computed from, relative to the largest
CURVE_WEIGHTS = {"1/Y": 1.0, "1/Y^2": 2.0, "1/Y^K": None}
WEIGHTINGS = ("NO_WEIGHTING", *CURVE_WEIGHTS, "1/X", "1/X^2", "1/SD^2")


def weighting_of(params: dict) -> str:
    return ((params.get("method") or {}).get("weighting") or {}).get("type", "NO_WEIGHTING")


class Weights:
    """The points' weights: base (from X or the SD) x count (the N of an entered mean) x |curve|^-power;
    within: each entered mean's sum of squares about it, (N - 1) SD^2, which the curve cannot reduce."""

    def __init__(self, base, count, within, power: float = 0.0):
        self.base, self.count, self.within, self.power = base, count, within, float(power)

    def at(self, f) -> tuple[np.ndarray, np.ndarray]:
        """(weight of each point, weighted sum of squares within it) for the curve's values f."""
        b = self.base
        if self.power:
            size = np.abs(np.asarray(f, float))
            top = float(size.max(initial=0.0))
            if not (math.isfinite(top) and top > 0):
                raise WeightingImpossible("the curve has no value, or is 0 everywhere")
            # a curve through Y = 0 at a point: the point keeps a very large weight, which holds the curve
            # there (Prism 11.1's fits drift to the same place, E-fit)
            b = b * np.maximum(size, CURVE_FLOOR * top) ** -self.power
        return b * self.count, b * self.within

    @staticmethod
    def stack(parts: list):
        """The weights of several data sets fitted together (None: all of them unweighted)."""
        if all(w is None for w, _ in parts):
            return None
        parts = [w or Weights(np.ones(n), np.ones(n), np.zeros(n)) for w, n in parts]
        return Weights(*(np.concatenate([getattr(w, a) for w in parts]) for a in ("base", "count", "within")),
                       max(w.power for w in parts))


class Data:
    """The points of one data set to fit, with their weights (None: plain least squares)."""

    def __init__(self, params: dict, x, subs, data_format: str = "y_replicates"):
        if data_format not in ("y_single", "y_replicates"):
            subs = Entered(subs[0]) if not isinstance(subs, Entered) else subs
        self.subs = subs
        individual = params.get("data", {}).get("handleReplicatesAs", "INDIVIDUAL") == "INDIVIDUAL"
        self.ids: list = []
        self.xs, self.ys, self.skipped = _points(x, subs, x_limits(params), individual, self.ids)
        n = len(self.xs)
        entered = isinstance(subs, Entered)
        rows = [r for r, _ in self.ids]
        count, within = np.ones(n), np.zeros(n)
        if entered and individual and subs.n is not None:  # every mean stands for its N values
            count = np.array([max(1, math.floor(v + 0.5)) if v is not None and math.isfinite(v) else 1
                              for v in (subs.n[r] for r in rows)], float)
            if subs.sd is not None:
                sd = np.array([subs.sd[r] or 0.0 for r in rows], float)
                within = (count - 1) * sd ** 2
        self.count = count
        self.n = float(count.sum())
        method = params.get("method") or {}
        kind = weighting_of(params)
        if kind not in WEIGHTINGS:
            raise NotImplementedError(f"weighting {kind}")
        base, power = np.ones(n), 0.0
        self.impossible = False
        if method.get("fittingMethod", "LS") in ("ROBUST", "POISSON", "DO_NOT_FIT"):
            kind = "NO_WEIGHTING"  # these fits do not use the weights (verified)
        if kind in CURVE_WEIGHTS:
            power = CURVE_WEIGHTS[kind]
            power = float((method.get("weighting") or {}).get("k", 1.0)) if power is None else power
        elif kind in ("1/X", "1/X^2"):
            self.impossible = bool(np.any(self.xs == 0))
            if not self.impossible:
                base = np.abs(self.xs) ** (-1.0 if kind == "1/X" else -2.0)
        elif kind == "1/SD^2":
            sds = [subs.sd[r] if entered and subs.sd is not None else None for r in rows]
            self.impossible = any(v is None or not math.isfinite(v) or v == 0 for v in sds)
            if not self.impossible:
                base = np.array(sds, float) ** -2.0
        self.by_x = kind == "1/X^2" and not self.impossible
        plain = kind == "NO_WEIGHTING" and n == self.n
        self.weights = None if plain else Weights(base, count, within, power)

    def residuals(self, r: np.ndarray) -> np.ndarray:
        """The weighted residuals as the normality tests take them: an entered mean's whatever its N, and
        divided by X itself (with its sign) with 1/X^2 weights (both verified)."""
        r = r if self.n == len(r) else r / np.sqrt(self.count)
        return r * np.sign(self.xs) if self.by_x else r

    def summary(self) -> dict:
        """The counts Prism reports."""
        return {"xValuesAnalyzed": self.n + self.skipped,  # Prism: point slots with an X
                "yValuesAnalyzed": self.n, "yValuesSkipped": float(self.skipped)}


def has_points(params: dict, x, subs, data_format: str = "y_replicates") -> bool:
    """Whether a data set has a point to fit (a finite X inside the fitted range with a finite Y).
    Prism leaves a data set without one out of the models (verified, Prism 11.1, third external review
    probe: an empty data set beside a straight line and a 4PL fit); a table with none at all reports
    INVALID_DATA (verified: 17 Prism-saved corpus analyses whose cells hold no numbers)."""
    if data_format not in ("y_single", "y_replicates"):
        subs = subs[:1]
    return len(_points(x, subs, x_limits(params), False)[0]) > 0


def _rule_value(rule: str, value: float, xs: np.ndarray, ys: np.ndarray) -> float:
    """Prism initial-value rules: "*YMAX" = value * YMAX, "/X_AT_YMID" =
    value / X_AT_YMID, "VALUE", or an expression in YMIN, YMAX, XMIN, XMAX,
    XMID, YMID, X_AT_YMID, YatXMin, YatXMax (and SIGN())."""
    at, ix = np.unique(xs, return_inverse=True)
    ys = np.bincount(ix, ys) / np.bincount(ix)  # replicates: each X's mean (verified)
    env = {"ymin": ys.min(), "ymax": ys.max(), "xmin": at[0], "xmax": at[-1], "xmid": (at[0] + at[-1]) / 2,
           "ymid": (ys.min() + ys.max()) / 2, "yatxmin": ys[0], "yatxmax": ys[-1]}
    env["x_at_ymid"] = _x_at(at, ys, env["ymid"])
    r = rule.strip()
    if r.upper() == "VALUE":
        return value
    op = None
    if r[:1] in "*/":
        op, r = r[0], r[1:]
    names = list(env)
    f = expression(r, names)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v = float(f(np.array([env[k] for k in names])))
    out = value * v if op == "*" else (value / v if v else math.nan) if op == "/" else v
    # a rule that has no value for these data (a slope rule over X values that are all equal: a
    # division by XMAX - XMIN = 0) falls back to the rule's plain value
    return out if math.isfinite(out) else (value if math.isfinite(value) else 1.0)


def _x_at(xs: np.ndarray, ys: np.ndarray, y: float) -> float:
    """The X where straight lines between the points (X ascending) first reach y (verified: a one-phase
    decay's initial K)."""
    for i in range(len(xs) - 1):
        a, b = ys[i], ys[i + 1]
        if a != b and min(a, b) <= y <= max(a, b):
            return float(xs[i] + (y - a) / (b - a) * (xs[i + 1] - xs[i]))
    return float(xs[np.argmin(np.abs(ys - y))])


def place(params: dict, ds_idx: int) -> int:
    """Where the analysis's data set ds_idx stands in its table: what an equation's <A> prefixes and the
    stored initial values go by when only some data sets are analysed (verified). inputs.compute passes
    `_sets`; without it the analysis reads every data set."""
    sets = params.get("_sets")
    return sets[ds_idx] if sets is not None else ds_idx


def _initial(params: dict, eq: dict, names: list[str], ds_idx: int, xs, ys) -> list[float]:
    stored = params.get("model", {}).get("initialValues", {})
    rules = eq.get("initialValueRules", {})
    at = place(params, ds_idx)
    out, own = [], set()
    for p in names:
        entries = stored.get(p) or []
        e = next((e for e in entries if e.get("dataSet", {}).get("col", {}).get("idx") == at), None)
        # an automatic initial value (isAuto) comes from the equation's rule, not the stored value
        if e is not None and isinstance(e.get("value"), (int, float)) and not (e.get("isAuto") and p in rules):
            out.append(float(e["value"]))
        elif p in rules:
            own.add(len(out))
            out.append(_rule_value(rules[p]["rule"], rules[p].get("value", 1.0), xs, ys))
        else:
            out.append(1.0)
    return _allowed(params, eq, names, at, xs, ys, out, own)


def _allowed(params: dict, eq: dict, names: list[str], at: int, xs, ys, p0: list[float], own: set[int]) -> list[float]:
    """Initial values p0 from which the curve has values: an automatic one (own) that breaks its parameter's
    constraint (the smallest Y below 0, for a Y0 above 0) is put as far on the right side of it."""
    limits = params.get("model", {}).get("constraints") or {}
    moved = list(p0)
    for i in own:
        c = limits.get(names[i]) or {}
        t, b = str(c.get("type")), c.get("value")
        sign = 1 if t.startswith("GREATER") else -1 if t.startswith("LESS") else 0
        if sign and isinstance(b, (int, float)) and sign * (p0[i] - b) <= 0:
            moved[i] = b + sign * (abs(p0[i] - b) or 1e-3 * float(np.ptp(ys)) or 1.0)
    if moved == p0 or not len(xs):
        return p0
    model = Model(eq["definition"], names, at)
    return p0 if np.all(np.isfinite(np.asarray(model(xs, p0), float))) else moved


PROFILE_TOL = 1e-12  # profile refits: only the SS level matters
PROFILE_CALLS = (50000, 2000)  # evaluations of the curve the search for a crossing may take, and then its refinement:
# a + b k; a limit not bracketed by then (a curve the data hardly determine) is "undefined"
PROFILE_NOISE = 1e-9  # what a refit far from its start leaves of the SS, as a share: not refined below it
PROFILE_JUMP = 1e-6  # a search that comes no closer to the SS of the limit, as a share, met a jump
PROFILE_MAX_SE = 1e4  # Prism gives limits hundreds of SE away: 1 df at 95% is 12.7 SE, at 99.9% 637 (E-scan4)
PROFILE_MIRROR_SE = 6.0  # Prism gives such a mirrored limit at 1.9 SE and none at 9.2 and 9.6 (verified)


class FitFailed(ValueError):
    """The curve has no value where the search for the best fit starts."""


class OutOfCalls(Exception):
    """A search took more evaluations than it may (Fit.limit)."""


# ---------------------------------------------------------------------- fit
class Fit:
    """The least-squares problem of one curve. With weights that follow the curve, `sw` holds the square
    roots of the weights at the parameters last solved for (or passed to `reweight`); residuals and
    Jacobian are multiplied by them. poisson: Poisson regression, whose estimates are the same fixed
    point with 1/Y weights and whose objective is the deviance."""

    def __init__(self, model: Model, names: list[str], xs, ys, p0, constraints: dict, weights: Weights | None = None,
                 poisson: bool = False):
        self.model, self.names, self.xs, self.ys = model, names, xs, ys
        if poisson:
            weights = Weights(np.ones(len(ys)), np.ones(len(ys)), np.zeros(len(ys)), 1.0)
        self.weights, self.poisson = weights, poisson
        self.sw, self.extra = None, 0.0
        self.calls, self.limit = 0, math.inf
        if weights is not None and not weights.power:
            w, within = weights.at(None)
            self.sw, self.extra = np.sqrt(w), float(within.sum())
        self.fixed = {i: float(constraints[n]["value"]) for i, n in enumerate(names)
                      if constraints.get(n, {}).get("type") == "CONST"}
        self.free = [i for i in range(len(names)) if i not in self.fixed]
        lo, hi = [], []
        for i in self.free:
            c = constraints.get(names[i], {})
            t, v = c.get("type"), c.get("value")
            lo.append(v if t in ("GREATER", "GREATER_OR_EQUAL") else -np.inf)
            hi.append(v if t in ("LESS", "LESS_OR_EQUAL") else np.inf)
        self.bounds = (np.array(lo, float), np.array(hi, float))
        self.p0 = np.array(p0, float)

    def size(self) -> float:
        """How large the (weighted) data are: what a residual is measured by."""
        with np.errstate(all="ignore"):
            v = float(np.linalg.norm(self.ys if self.sw is None else self.sw * self.ys))
        return v if math.isfinite(v) and v > 0 else 1.0

    def units(self, q) -> np.ndarray:
        """How far each parameter goes to change the curve by its own size (0: it does not change it)."""
        with np.errstate(all="ignore"):
            d = np.linalg.norm(self.jacobian(q), axis=0)
            return np.where(np.isfinite(d) & (d > 0), self.size() / d, 0.0)

    def steps(self, q, share: float) -> np.ndarray:
        """Steps for numerical derivatives: this share of each parameter, or of a thousandth of its unit
        where the parameter itself is about 0."""
        h = share * np.maximum(np.abs(q), 1e-3 * self.units(q))
        return np.where(h > 0, h, share)

    def at_bound(self, q, j) -> set[int]:
        """The free parameters that stopped at a bound: what is left up to it does not show in the curve."""
        out, size = set(), self.size()
        for kk, i in enumerate(self.free):
            for b in (self.bounds[0][kk], self.bounds[1][kk]):
                if not math.isfinite(b):
                    continue
                left = abs(q[kk] - b)
                own = max(abs(b), abs(self.p0[i] - b)) or float(self.units(q)[kk])
                if left == 0 or (left <= 1e-6 * own and left * float(np.linalg.norm(j[:, kk])) <= 1e-9 * size):
                    out.add(kk)
        return out

    def unweighted(self) -> Fit:
        """The same problem without weights (every entered mean counting once, whatever its N): how the
        robust fit takes it (verified)."""
        if self.weights is None or self.poisson:
            return self
        out = copy.copy(self)
        out.weights, out.sw, out.extra = None, None, 0.0
        return out

    def full(self, q) -> np.ndarray:
        p = self.p0.copy()
        for k, i in enumerate(self.free):
            p[i] = q[k]
        for i, v in self.fixed.items():
            p[i] = v
        return p

    def resid(self, q):
        r = self.model(self.xs, self.full(q)) - self.ys
        return r if self.sw is None else self.sw * r

    def starts(self) -> bool:
        """Whether the curve has a value at every point for the initial values."""
        p = self.p0.copy()
        for i, v in self.fixed.items():
            p[i] = v
        return bool(np.all(np.isfinite(np.asarray(self.model(self.xs, p), float))))

    def linear(self, q) -> bool:
        """Whether the curve is linear in its fitted parameters (a polynomial). Prism then gives the
        asymptotic intervals, which the profile's are when the weights do not follow the curve (verified)."""
        at = lambda v: np.asarray(self.model(self.xs, self.full(v)), float)
        steps = np.random.default_rng(0).uniform(0.2, 0.6, (3, len(q))) * (np.abs(q) + 0.1 * self.units(q))
        with np.errstate(all="ignore"):
            f = at(q)
            for d in steps:
                a, b = at(q + d), at(q - d)
                scale = np.abs(a) + np.abs(b) + np.abs(f)
                if not (np.isfinite(scale).all() and np.all(np.abs(a + b - 2 * f) <= 1e-9 * scale)):
                    return False
        return True

    def reweight(self, q) -> None:
        """Bring weights that follow the curve up to date with it."""
        if self.weights is not None and self.weights.power:
            w, within = self.weights.at(self.model(self.xs, self.full(q)))
            self.sw, self.extra = np.sqrt(w), float(within.sum())

    def objective(self, q) -> float:
        """The (weighted) sum of squares at the current weights, or the deviance."""
        if self.poisson:
            return deviance(self.ys, self.model(self.xs, self.full(q)))
        r = self.resid(q)
        return float(r @ r) + self.extra

    def solve(self, q0=None, hold: dict | None = None, tol: float = 1e-15):
        """Least squares; `hold` fixes free-parameter positions (profiles)."""
        if self.weights is None or not self.weights.power:
            q, ss = self._first(tol) if q0 is None and not hold else self._solve(q0, hold, tol)
            return q, ss + self.extra
        q = np.array([self.p0[i] for i in self.free] if q0 is None else q0, float)
        if hold:
            for k, v in hold.items():
                q[k] = v
        if q0 is None:  # from the unweighted fit: its curve gives the first weights
            self.sw, self.extra = None, 0.0
            q, _ = self._first(1e-10) if not hold else self._solve(q, hold, 1e-10)
        return self._reweighted(q, hold, tol)

    def _first(self, tol: float):
        """The fit from the initial values: the optimum of the trust-region search or, where it is lower, the
        one that Prism's own steps lead to (E-twophase-start)."""
        q, ss = self._solve(None, None, tol)
        try:
            other = self._marquardt()
            if other[1] < ss * (1 - 1e-9):
                other = self._solve(other[0], None, tol)
        except (FitFailed, np.linalg.LinAlgError):
            return q, ss
        return other if other[1] < ss * (1 - 1e-9) else (q, ss)

    def inside(self, q, new) -> np.ndarray:
        """A step of a search: a parameter that would reach or pass its bound goes half way to it (verified)."""
        lo, hi = self.bounds
        with np.errstate(invalid="ignore"):
            return np.where(new <= lo, (q + lo) / 2, np.where(new >= hi, (q + hi) / 2, new))

    @np.errstate(all="ignore")
    def _marquardt(self) -> tuple[np.ndarray, float]:
        """Prism's search from the initial values: Marquardt's method, lambda 0.001, a tenth of it after each
        step and ten times it for one that does not help (its iterates are Prism's to rounding)."""
        q = np.array([self.p0[i] for i in self.free], float)
        lam, steady = 1e-3, 0
        wanted, small = CONVERGENCE["MEDIUM"]
        if np.any(q <= self.bounds[0]) or np.any(q >= self.bounds[1]):  # (the initial values themselves)
            q = np.clip(q, np.nextafter(self.bounds[0], np.inf), np.nextafter(self.bounds[1], -np.inf))
        r = self.resid(q)
        ss = float(r @ r)
        for _ in range(1000):
            j = self.jacobian(q)
            if not (math.isfinite(ss) and np.all(np.isfinite(j))):
                break
            while lam < 1e30:
                q2 = self.inside(q, q - damped(j, r, lam))
                r2 = self.resid(q2)
                now = float(r2 @ r2)
                if now <= ss:
                    break
                lam *= 10
            else:  # no step is better
                break
            lam /= 10
            steady = steady + 1 if ss - now < small * ss else 0
            q, r, ss = q2, r2, now
            if steady >= wanted:
                break
        return q, ss

    def near(self, q0, hold: dict):
        """The optimum with `hold` fixed, from a start close to it: Gauss-Newton steps as long as they shrink,
        lengthened by the rate at which they do; None where they do not (solve then finds it)."""
        if self.weights is not None and self.weights.power:
            return None
        q = np.array(q0, float)
        for k, v in hold.items():
            q[k] = v
        idx = [k for k in range(len(q)) if k not in hold]
        lo, hi = self.bounds[0][idx], self.bounds[1][idx]
        before, last, done = math.inf, None, not idx
        with np.errstate(all="ignore"):
            for _ in range(20):
                self.calls += 1 + len(idx)
                r = self.resid(q)
                ss = float(r @ r)
                if not ss <= before * (1 + 1e-12):
                    return None
                if done:
                    return q, ss + self.extra
                j = self.jacobian(q)[:, idx]
                d = np.linalg.norm(j, axis=0)
                if not np.all(np.isfinite(d)) or np.any(d == 0):
                    return None
                j = j / d
                try:
                    step = np.linalg.solve(j.T @ j, -(j.T @ r))
                except np.linalg.LinAlgError:
                    return None
                move = j @ step
                size = float(np.linalg.norm(move))
                if last is not None:
                    rate = float(move @ last) / float(last @ last)
                    if not size < 0.9 * float(np.linalg.norm(last)):
                        return None
                    step, last = step / (1 - rate), None
                elif size > 0.5 * math.sqrt(ss):  # not close to it
                    return None
                else:
                    last = move
                q[idx] += step / d
                if np.any(q[idx] <= lo) or np.any(q[idx] >= hi):
                    return None
                # the sum of squares still to be gained is less than the square of this step
                done, before = size * size <= 1e-13 * ss, ss
        return None

    def _reweighted(self, q: np.ndarray, hold, tol: float):
        """Gauss-Newton steps with the weights renewed at each one, to a fixed point; where they do not
        contract, whole least-squares fits with renewed weights. A parameter that a step would take past its
        constraint stays at it as long as the data pull it outwards."""
        idx = [k for k in range(len(q)) if not hold or k not in hold]
        lo, hi = self.bounds
        q = np.array(q, float)
        q[idx] = np.clip(q[idx], lo[idx], hi[idx])
        start, prev, growing, done, last = q.copy(), math.inf, 0, not idx, None
        for _ in range(500):
            if done:
                break
            self.reweight(q)
            with np.errstate(all="ignore"):
                j, r = self.jacobian(q)[:, idx], self.resid(q)
            if not (np.all(np.isfinite(j)) and np.all(np.isfinite(r))):
                break
            d = np.linalg.norm(j, axis=0)
            d = np.where(d > 0, d, 1.0)
            pull = -(j.T @ r)
            held = ((q[idx] <= lo[idx]) & (pull <= 0)) | ((q[idx] >= hi[idx]) & (pull >= 0))
            step = np.zeros(len(idx))
            if not held.all():
                step[~held] = np.linalg.lstsq((j / d)[:, ~held], -r, rcond=None)[0]
            new = q.copy()
            new[idx] = np.clip(q[idx] + step / d, lo[idx], hi[idx])
            step = (new[idx] - q[idx]) * d
            # the step's size: how much it moves the weighted curve, against the weighted data
            size = float(np.linalg.norm(step)) / (float(np.linalg.norm(self.sw * self.ys)) or 1.0)
            growing = growing + 1 if size > prev * 0.999 else 0
            # steps that shrink at a steady rate: every other one goes where they lead to
            rate = float(step @ last) / float(last @ last) if last is not None and last.any() else 0.0
            if rate and abs(rate) < 0.95 and size < prev and not held.any():
                new[idx] = np.clip(q[idx] + step / d / (1 - rate), lo[idx], hi[idx])
                step = None
            q, prev, last = new, size, step
            done = size <= max(tol, 1e-14) or (growing > 0 and size <= 1e-11)
            if growing >= 4:
                break
        if not done:
            q = start
            before = self.calls
            for _ in range(200):
                if self.calls - before > 40000:  # going round in circles
                    break
                self.reweight(q)
                new, _ = self._solve(q, hold, tol)
                done = np.allclose(new, q, rtol=max(1e-12, tol), atol=0)
                q = new
                if done:
                    break
        self.reweight(q)
        return q, self.objective(q)

    def _solve(self, q0=None, hold: dict | None = None, tol: float = 1e-15):
        q0 = np.array([self.p0[i] for i in self.free] if q0 is None else q0, float)
        idx = [k for k in range(len(self.free)) if not hold or k not in hold]
        best: list = [math.inf, None]

        def res(sub):
            self.calls += 1
            if self.calls > self.limit:
                raise OutOfCalls
            q = q0.copy()
            q[idx] = sub
            if hold:
                for k, v in hold.items():
                    q[k] = v
            r = self.resid(q)
            with np.errstate(all="ignore"):
                ss = float(r @ r)
            if ss < best[0]:
                best[:] = ss, np.array(sub, float)
            return r

        lo, hi = self.bounds[0][idx], self.bounds[1][idx]
        start = np.clip(q0[idx], np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf))
        bounded = np.isfinite(lo).any() or np.isfinite(hi).any()
        if len(idx) == 0:
            q = q0.copy()
            if hold:
                for k, v in hold.items():
                    q[k] = v
            r = self.resid(q)
            return q, float(r @ r)
        trf = bounded or len(self.xs) < len(idx)  # (fewer points than parameters: a robust fit's start)

        def jac(sub, count=True):
            self.calls += len(idx) if count else 0
            q = q0.copy()
            q[idx] = sub
            if hold:
                for k, v in hold.items():
                    q[k] = v
            return self.jacobian(q)[:, idx]

        try:
            if trf:
                sub = scaled_trf(res, jac, start, lo, hi, self.size(), tol, 3000)
            else:
                sub = optimize.least_squares(res, start, jac=jac, method="lm", x_scale="jac", ftol=tol, xtol=tol, gtol=tol,
                                             max_nfev=6000 // (len(idx) + 1)).x  # (as many as with derivatives by differences)
        except (ValueError, np.linalg.LinAlgError) as e:  # the curve overflows on the way
            if best[1] is None:
                raise FitFailed(str(e)) from None
            sub = best[1]
        if not bounded:
            sub = self._polish(res, lambda v: jac(v, False), sub)
        q = q0.copy()
        q[idx] = sub
        if hold:
            for k, v in hold.items():
                q[k] = v
        r = self.resid(q)
        return q, float(r @ r)

    @staticmethod
    def _polish(res, jac, sub: np.ndarray) -> np.ndarray:
        """Gauss-Newton steps from the optimiser's answer, each solved by least squares on J itself
        (SVD). When parameters are nearly collinear (a line's intercept and slope with X on an offset
        of 1e8) the optimiser's relative-reduction tests stop short of the minimum, and the fit then
        drifts with the offset (fourth external review). There the SS no longer resolves the remaining
        error (its rounding is eps times the equation's terms), so steps are taken while they contract
        (each scaled step at most half the previous one); the result is kept only when its SS is not
        worse than the optimiser's beyond that rounding."""
        r0 = res(sub)
        ss0 = float(r0 @ r0)
        if not math.isfinite(ss0) or ss0 == 0:
            return sub
        cur, r, prev = sub.copy(), r0, math.inf
        for _ in range(20):
            j = jac(cur)
            if not np.all(np.isfinite(j)):
                break
            d = np.linalg.norm(j, axis=0)
            d = np.where(d > 0, d, 1.0)
            scaled = np.linalg.lstsq(j / d, -r, rcond=None)[0]
            size = float(np.linalg.norm(scaled))
            if not math.isfinite(size) or size > prev / 2:
                break
            cur = cur + scaled / d
            r = res(cur)
            prev = size
            if size == 0:
                break
        ss = float(r @ r)
        # the SS of either point is only known to its rounding: each residual is a sum of terms of size
        # about sum_k |J_ik q_k| (a line's intercept and Slope*X, each ~1e8 on an offset of 1e8), so it
        # carries eps times that, and the SS 2 |r| times the norm of those roundings. Comparing SS
        # values more finely than that decides on noise (the polished point, at the minimum to that same
        # rounding, was rejected on some platforms: Windows, Linux arm64)
        terms = np.abs(jac(cur) * cur).sum(axis=1)
        noise = float(np.finfo(float).eps * np.linalg.norm(terms))
        slack = 4 * (2 * math.sqrt(ss0) * noise + noise * noise) if math.isfinite(noise) else 0.0
        if math.isfinite(ss) and ss <= ss0 * (1 + 1e-9) + slack:
            return cur
        return sub

    def jacobian(self, q) -> np.ndarray:
        """d residuals / d free parameters: exact complex-step derivatives of an analytic equation,
        central differences otherwise (or where the complex step fails)."""
        p = self.full(q)
        if hasattr(self.model, "jacobian"):
            j = self.model.jacobian(p, self.free)
            if j is not None:
                return j if self.sw is None else j * self.sw[:, None]
        j = np.empty((len(self.xs), len(q)))
        for k in range(len(q)):
            g = self.model.gradient(self.xs, p, self.free[k]) if hasattr(self.model, "gradient") else None
            if g is not None:
                j[:, k] = g if self.sw is None else self.sw * g
                continue
            h = 1e-7 * (max(abs(q[k]), 1e-3 * abs(self.p0[self.free[k]])) or 1e-8)
            a, b = q.copy(), q.copy()
            a[k] += h
            b[k] -= h
            j[:, k] = (self.resid(a) - self.resid(b)) / (2 * h)
        return j


def damped(j: np.ndarray, r: np.ndarray, lam: float, w=None) -> np.ndarray:
    """A step of Marquardt's method, (H + lam diag(H))^-1 g with H = J'WJ and g = J'Wr. A parameter that does not
    change the curve at all stays where it is."""
    wj = j if w is None else w[:, None] * j
    h, g = j.T @ wj, wj.T @ r
    d = np.sqrt(np.diag(h))
    use = d > 0
    step = np.zeros(len(g))
    a = h[np.ix_(use, use)] / np.outer(d[use], d[use])
    step[use] = np.linalg.solve(a + lam * np.eye(len(a)), g[use] / d[use]) / d[use]
    return step


def scaled_trf(res, jac, start, lo, hi, size: float, tol: float, most: int, **how) -> np.ndarray:
    """scipy's bounded least squares in units of the problem's own: its tolerances for the gradient and for the
    step are absolute, so data of 1e-7 or a rate of 1e-9 would end it far from the optimum."""
    with np.errstate(all="ignore"):
        d = size / np.linalg.norm(jac(start), axis=0)
    d = np.where(np.isfinite(d) & (d > 0), d, np.where(start != 0, np.abs(start), 1.0))
    out = optimize.least_squares(lambda u: res(u * d) / size, start / d, jac=lambda u: jac(u * d) * (d / size), method="trf",
                                 bounds=(lo / d, hi / d), x_scale="jac", ftol=tol, xtol=tol, gtol=tol, max_nfev=most, **how).x
    return np.clip(out * d, lo, hi)


def deviance(y: np.ndarray, f: np.ndarray) -> float:
    """Poisson deviance of counts y about the curve f (infinite where the curve is not positive)."""
    if np.any(f < 0) or np.any((f == 0) & (y > 0)) or not np.all(np.isfinite(f)):
        return math.inf
    return 2 * float((special.xlogy(y, y) - special.xlogy(y, f) - (y - f)).sum())


# method.convergence.criteriaType: a robust fit has converged when this many steps in a row each change the
# merit, taken at the scale after the step, by less than this share of it (E-reg)
CONVERGENCE = {"QUICK": (2, 1e-4), "MEDIUM": (5, 1e-6), "STRICT": (5, 1e-10)}


def _criterion(params: dict) -> str:
    return params.get("method", {}).get("convergence", {}).get("criteriaType", "MEDIUM")


def robust_fit_scaled(fit: Fit, q: np.ndarray, criterion: str = "MEDIUM") -> tuple[np.ndarray, float]:
    """Prism's robust fit (fittingMethod ROBUST, and ROUT's first step), step by step (E-reg): Marquardt's
    method on the merit sum log(1 + (r / s)^2) from the least-squares fit, lambda 0.001 and a tenth of it
    after each step, the scale s renewed before every step as the RSDR of the residuals. It stops by
    Prism's convergence criterion, a little before the optimum, and those are the estimates Prism reports."""
    k = len(fit.free)
    if len(fit.ys) <= k:  # no residual is left to judge a point by
        return q, 0.0
    best = _robust_steps(fit, q, criterion)
    # a least-squares fit that one wild point drags away can lead to an optimum far worse than the initial values do
    first = np.array([fit.p0[i] for i in fit.free], float)
    if best[1] > 0 and np.all(np.isfinite(fit.resid(first))):
        other = _robust_steps(fit, first, criterion)
        if 0 < other[1] < best[1] / 2:
            return other
    return best


def _robust_steps(fit: Fit, start: np.ndarray, criterion: str) -> tuple[np.ndarray, float]:
    q, k = start, len(fit.free)
    wanted, small = CONVERGENCE.get(criterion, CONVERGENCE["MEDIUM"])
    lam, steady = 1e-3, 0
    r = fit.resid(q)
    for _ in range(1000):
        s = _rsdr(r, k)
        if s == 0:
            return q, s
        w = 1 / (1 + (r / s) ** 2)
        j, merit = fit.jacobian(q), float(np.log1p((r / s) ** 2).sum())
        while True:
            try:
                q2 = fit.inside(q, q - damped(j, r, lam, w))
                r2 = fit.resid(q2)
                now = float(np.log1p((r2 / s) ** 2).sum())
            except np.linalg.LinAlgError:
                now = math.inf
            if now <= merit * (1 + 1e-14):
                break
            lam *= 10
            if not lam < 1e30:  # no step is better
                return q, s
        lam /= 10
        s = _rsdr(r2, k)
        if s == 0:
            return q2, s
        merit, now = (float(np.log1p((e / s) ** 2).sum()) for e in (r, r2))  # both at the renewed scale
        q, r = q2, r2
        steady = steady + 1 if abs(merit - now) < small * merit else 0
        if steady >= wanted:
            break
    return q, _rsdr(r, k)


def moved_limits(ci: tuple, moved, est: float) -> dict:
    """The limits of a value of one parameter from that parameter's (moved: its value there; est: at the estimate).
    One that is not defined leaves the other (verified: EC50, half-lives). An interval of K that holds
    0 takes ln(2)/K through infinity: that side has no end (Prism 11.1 stores "+inf", E-scan4)."""
    with np.errstate(all="ignore"):
        ends = [moved(v) for v in ci if v is not None]
    if len(ends) == 2 and math.isfinite(est) and (max(ends) < est or min(ends) > est):
        # both on one side of the estimate: the one that went there through infinity is the one of other sign
        over = [e for e in ends if e * est < 0]
        if len(over) == 1:
            end = ends[0] if ends[1] == over[0] else ends[1]
            return {"lower": end, "upper": "+inf"} if end < est else {"lower": "-inf", "upper": end}
    if len(ends) == 1:
        ends = [ends[0], None] if ends[0] < est else [None, ends[0]]
    lo, hi = sorted(ends) if ends and None not in ends else ends or (None, None)
    return {"lower": "undefined" if lo is None else lo, "upper": "undefined" if hi is None else hi}


def _transforms(eq: dict, names: list[str], full: np.ndarray) -> dict:
    """The derived parameters' estimates alone."""
    out = {}
    for tr in eq.get("transforms", []):
        with np.errstate(all="ignore"):
            out[tr["name"]] = {"status": "REGULAR", "estimate": stored(expression(tr["definition"], names)(full))}
    return out


def _robust_result(fit: Fit, q, eq, names, params: dict, data: Data, ds_idx: int) -> dict:
    """ROBUST: estimates only (transforms too); goodnessOfFit reports the
    Lorentzian merit as ss, the RSDR, and aicc undefined (verified)."""
    fit = fit.unweighted()
    q, s = robust_fit_scaled(fit, q, _criterion(params))
    full = fit.full(q)
    diag = params.get("diagnostics") or {}
    dep = {"dependency": "undefined"} if diag.get("parDependency") else {}
    pars = {names[i]: {"status": "REGULAR", "estimate": float(q[kk]), **dep} for kk, i in enumerate(fit.free)}
    for i, v in fit.fixed.items():
        pars[names[i]] = {"status": "CONSTANT", "estimate": v}
    pars.update(_transforms(eq, names, full))
    r = fit.resid(q)
    merit = float(np.log1p((r / s) ** 2).sum()) if s else 0.0
    # as many points as parameters: Prism reports PERFECT_FIT and no RSDR (E-reg)
    few = len(fit.ys) <= len(fit.free)
    out = {"status": "PERFECT_FIT" if few else "COMPLETED", "modelDescription": eq.get("name", ""), "parameters": pars,
           "goodnessOfFit": {"ss" + _suffix(params): merit, **({} if few else {"rsdr": s}), "aicc": "undefined"}}
    _curve_tests(out, params, fit.xs, -r, fit.ys)
    out["_fit"] = [fitted_points(ds_idx, eq, full, fit.xs, fit.ys, -r)]
    return {**out, "dataSummary": data.summary()}


def fitted_points(ds_idx: int, eq: dict, full, xs, ys, r, free=None, cov=None, df=None, s2=None) -> dict:
    """What the result tables need of a data set's fit (private, never stored): the equation and its
    parameters' values, the points with their (weighted) residuals, and the covariance of the free ones."""
    if cov is not None and not (np.all(np.isfinite(cov)) and df is not None and df > 0):
        cov = None
    return {"ds": ds_idx, "eq": eq, "p": np.array(full, float), "xs": xs, "ys": ys, "r": np.asarray(r, float),
            "free": free, "cov": cov, "df": df, "s2": s2}


def fixed_extras(diag: dict, fit: Fit) -> dict:
    """The diagnostics of a parameter held constant: asked for, and not defined."""
    return {**({"dependency": "undefined"} if diag.get("parDependency") else {}),
            **({"skewness": "undefined"} if diag.get("parSkewness") and not fit.poisson else {})}


def _suffix(params: dict) -> str:
    """Prism names R squared and the sum of squares of a weighted fit differently."""
    return "" if weighting_of(params) == "NO_WEIGHTING" else "Weighted"


def _curve_tests(out: dict, params: dict, xs, r, ys) -> None:
    """The tests a robust or Poisson fit reports: runs; the replicates test is not defined there."""
    diag = params.get("diagnostics") or {}
    t = FD.runs(diag, xs, FD.on_curve(r, float(np.abs(ys).max(initial=0))), FD.alpha_of(params),
                out.setdefault("_warnings", []))
    if t is not None:
        out["runsTest"] = t
    if diag.get("replicatesTest"):
        out["replicatesTest"] = {"status": "INVALID"}


def _unfitted(status: str, fit: Fit, eq: dict, names: list[str], data: Data, ds_idx: int, derived: bool = False) -> dict:
    """A model that is not fitted: its parameters at their initial values."""
    full = fit.p0.copy()
    for i, v in fit.fixed.items():
        full[i] = v
    pars = {nm: {"status": "CONSTANT" if i in fit.fixed else "REGULAR", "estimate": float(full[i])}
            for i, nm in enumerate(names)}
    if derived:
        pars.update(_transforms(eq, names, full))
    return {"status": status, "modelDescription": eq.get("name", ""), "parameters": pars, "iterationCount": 0.0,
            "_fit": [{**fitted_points(ds_idx, eq, full, data.xs, data.ys, np.zeros(len(data.xs))),
                      "drawn": status not in ("WEIGHTING_IMPOSSIBLE", "INVALID_IV", "INTERRUPTED")}],  # Prism leaves that curve blank (verified)
            "dataSummary": data.summary()}


def _without(subs, cells: list[tuple[int, int]], average: bool):
    """The data set without the given (row, subcolumn) cells (average: without those rows)."""
    clean = [list(s) for s in subs]
    for r, si in cells:
        for k in range(len(clean)) if average else (si,):
            if r < len(clean[k]):
                clean[k][r] = None
    return Entered(clean[0], subs.sd, subs.n) if isinstance(subs, Entered) else clean


def outlier_entry(fit_xs, fit_ys, ids, flags: list[int], q_pct: float, ds_idx: int) -> dict:
    """Prism's outliers entry of a data set (verified)."""
    return {"status": "VALID", "q": q_pct, "outliersCount": len(flags), "trueOutliersCount": 0,
            "outliersList": [{"x": float(fit_xs[f]), "y": float(fit_ys[f]), "id": [ds_idx, ids[f][0], ids[f][1]]}
                             for f in flags]}


def _eliminate(params, x, subs, ds_idx, level, data_format, fit, q, data: Data, q_pct) -> dict:
    """ROUT outlier elimination: flag with rout_flags, then the ordinary fit
    of the remaining points. dataSummary still counts every point and adds
    outliersCount; `_outliers` holds Prism's outliers entry (verified)."""
    flags = rout_flags(fit, q, q_pct, _criterion(params))
    p2 = {**params, "method": {**params.get("method", {}), "outliers": {"method": "DO_NOT_HANDLE"}}}
    average = params.get("data", {}).get("handleReplicatesAs", "INDIVIDUAL") != "INDIVIDUAL"
    out = fit_dataset(p2, x, _without(data.subs, [data.ids[f] for f in flags], average), ds_idx, level, data_format)
    out["dataSummary"] = {**data.summary(), "outliersCount": len(flags)}
    out["_outliers"] = outlier_entry(fit.xs, fit.ys, data.ids, flags, q_pct, ds_idx)
    return out


_P68 = 68.26894921370858  # 100 (cdf(1) - cdf(-1)): exact, not 68.27 (verified)


def _rsdr(r: np.ndarray, k: int) -> float:
    """Robust SD of the residuals: the 68.27th percentile of |r| (linear
    interpolation) * n / (n - K) (Motulsky & Brown 2006)."""
    n = len(r)
    return float(np.percentile(np.abs(r), _P68, method="linear") * n / (n - k))


def rout_flags(fit: Fit, q: np.ndarray, q_pct: float, criterion: str = "MEDIUM") -> list[int]:
    """ROUT: Prism's robust fit (robust_fit_scaled), which knows no weights, then each weighted residual's
    two-sided t P value (t = |r| / RSDR of the weighted residuals, df n - K) and Benjamini-Hochberg at
    Q %: the k largest residuals (verified with every weighting). An entered mean's residual counts N
    times, with the df of all the N values (verified without weighting; with one Prism may flag others)."""
    w, plain = fit.weights, fit.unweighted()
    n, k = len(fit.ys), len(fit.free)
    if n - k < 1:
        return []
    count = np.ones(n) if w is None else w.count
    if not np.any(plain.resid(q)):
        return []
    qr, _ = robust_fit_scaled(plain, q, criterion)
    r = np.abs(plain.resid(qr))
    r[r <= 1e-12 * np.abs(fit.ys).max()] = 0.0  # on the curve but for rounding
    if w is not None:
        r = r * np.sqrt(Weights(w.base, np.ones(n), np.zeros(n), w.power).at(plain.model(plain.xs, plain.full(qr)))[0])
    s = _rsdr(r, k)
    if s == 0:  # the others are all on the curve: every point off it is an outlier
        return [int(i) for i in np.flatnonzero(r)]
    r = r * count
    ps = 2 * stats.t.sf(r / s, count.sum() - k)
    order = np.argsort(-r)
    asc = np.sort(ps)
    cut = 0
    for i, p in enumerate(asc, 1):
        if p <= i * (q_pct / 100) / n:
            cut = i
    return sorted(int(i) for i in order[:cut])


def _profile_ci(fit: Fit, q: np.ndarray, ss: float, df: int, se: np.ndarray, level: float):
    """Profile-likelihood interval: parameter values where the re-minimised SS
    reaches SS * (1 + F(level; 1, df) / df) (Poisson regression: the deviance
    rises by chi-square(level; 1)). Weights that follow the curve are those of
    each profile point's own curve (verified)."""
    target = ss + stats.chi2.ppf(level / 100, 1) if fit.poisson else ss * (1 + stats.f.ppf(level / 100, 1, df) / df if df > 0 else math.nan)
    if not math.isfinite(target):
        return [(None, None)] * len(q)
    out = []
    for k in range(len(q)):
        unit = float(max(se[k], 1e-12 * abs(q[k]))) or 1e-12
        warm = {"q": q, "way": None}

        def refit(v, start, way, k=k):
            """The other parameters' best values with this one at v, from the profile's point `start`; way: how
            they went along with it so far."""
            if way is not None:
                ahead = start + way * (v - start[k])
                found = fit.near(ahead, {k: v})
                if found is not None:
                    return found
                if fit.calls > fit.limit:
                    raise OutOfCalls
                if fit.weights is not None and fit.weights.power and np.all(np.isfinite(fit.model(fit.xs, fit.full(ahead)))):
                    start = ahead
            return fit.solve(start, hold={k: v}, tol=PROFILE_TOL)

        def excess(v, k=k, warm=warm):
            q1, s1 = refit(v, warm["q"], warm["way"])
            if v != warm["q"][k]:
                warm["way"] = (q1 - warm["q"]) / (v - warm["q"][k])
            warm["q"] = q1
            return s1 - target

        def root(inner, outer, start, way, k=k, unit=unit):
            # every evaluation from the same start (the last point inside), so the
            # function brentq sees is deterministic
            near = [inner, outer]  # the closest points known inside and outside
            best = [math.inf]  # and how close to the target the SS came
            fit.calls = 0  # the crossing is there: what finding it took does not count

            def f(v):
                before = fit.calls
                over = refit(v, start, way)[1] - target
                if fit.calls - before > PROFILE_CALLS[1] and abs(over) <= PROFILE_NOISE * target:  # (a slow one: rounding decides)
                    over = 0.0
                best[0] = min(best[0], abs(over))
                side = int(over > 0)
                if abs(v - near[1 - side]) < abs(near[side] - near[1 - side]):
                    near[side] = v
                return over

            try:
                v = optimize.brentq(f, min(inner, outer), max(inner, outer), xtol=1e-10 * unit, rtol=1e-12)
            except ValueError:  # no sign change from this start: the outer point
                return outer
            except OutOfCalls:
                v = sum(near) / 2 if abs(near[1] - near[0]) <= 1e-3 * unit else None
            # where the SS jumps over the target (a rate constant at 0: another curve) there is no limit (Prism)
            return v if best[0] <= PROFILE_JUMP * target else None

        ends = []
        for sgn in (-1, 1):
            warm.update(q=q, way=np.zeros(len(q)))
            fit.calls, fit.limit = 0, PROFILE_CALLS[0] + PROFILE_CALLS[1] * len(q)
            # march outwards in growing steps (the profile need not be monotone,
            # so the first crossing is wanted); no crossing within PROFILE_MAX_SE
            # standard errors, or none the search can reach -> "undefined"
            step, a = 0.1 * unit, q[k]
            lo_b, hi_b = fit.bounds[0][k], fit.bounds[1][k]
            found = None
            while abs(a - q[k]) < PROFILE_MAX_SE * unit:
                b = a + sgn * step
                start, way = warm["q"], warm["way"]
                if not (lo_b < b < hi_b):
                    # the interval is cut at the constraint (Prism reports the bound)
                    edge = lo_b if sgn < 0 else hi_b
                    try:
                        over = excess(edge)
                    except ValueError:  # no value at the bound itself (Kd = 0 where X = 0): just inside it
                        edge -= sgn * 1e-9 * unit
                        warm.update(q=start, way=way)
                        try:
                            over = excess(edge)
                        except (ValueError, OutOfCalls):
                            break
                    except OutOfCalls:
                        break
                    found = (lo_b if sgn < 0 else hi_b) if over <= 0 else root(a, edge, start, way)
                    break
                try:
                    over = excess(b)
                except (ValueError, OutOfCalls):  # the curve has no value there, or no end in sight: no limit
                    break
                if over > 0:
                    found = root(a, b, start, way)
                    break
                a, step = b, step * 1.3
            ends.append(found)
        far = 0 if q[k] > 0 else 1
        if None not in ends and abs(sum(ends)) < 1e-3 * abs(q[k]) and abs(ends[far] - q[k]) > PROFILE_MIRROR_SE * unit:
            # one limit is the other with its sign turned, though the estimate is not 0: the same curve
            # once more (a Hill slope with Top and Bottom exchanged), reached through 0
            ends[far] = None
        out.append(tuple(ends))
    fit.limit = math.inf
    return out


def _perfect(fit: Fit, q, eq: dict, names: list[str], cov_u, params: dict, data: Data, df: float, null=None,
             ds_idx: int = 0) -> dict:
    """A fit with no scatter at all: Prism's PERFECT_FIT - estimates without SE or interval, the
    parameters' correlation from the fit's shape alone, no AICc (verified, E-stats8b). null: the
    undetermined directions (null_directions); a parameter that moves along one is UNSTABLE."""
    k = len(fit.free)
    null, sizes = np.zeros((k, 0)) if null is None else null, column_sizes(fit.jacobian(q))
    unstable = {kk for kk in range(k) if undetermined(null, np.eye(k)[kk], sizes)}
    sd = np.sqrt(np.abs(np.diag(cov_u)))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov_u / np.outer(sd, sd)
    free = [names[i] for i in fit.free]
    diag = params.get("diagnostics") or {}
    dep = FD.dependency(fit.jacobian(q), cov_u)
    pars = {names[i]: {"status": "UNSTABLE" if kk in unstable else "REGULAR", "estimate": float(q[kk]),
                       **({"dependency": stored(dep[kk])} if diag.get("parDependency") else {})}
            for kk, i in enumerate(fit.free)}
    full = fit.full(q)
    for tr in eq.get("transforms", []):  # derived parameters (EC50, Span): their estimates too (E-audit6)
        g = expression(tr["definition"], names)
        with np.errstate(all="ignore"):
            est = stored(g(full))
            grad = np.array([slope(g, full, i, unit) for i, unit in zip(fit.free, fit.units(q), strict=True)])
        pars[tr["name"]] = {"status": "UNSTABLE" if np.all(np.isfinite(grad)) and undetermined(null, grad, sizes) else "REGULAR",
                            "estimate": est}
    sfx = _suffix(params)
    return {"_fit": [fitted_points(ds_idx, eq, full, fit.xs, fit.ys, np.zeros(len(fit.xs)))], "status": "PERFECT_FIT", "modelDescription": eq.get("name", ""),
            "parameters": pars,
            "covariance": {a: {b: 1.0 if ia == ib else "undefined" if ia in unstable or ib in unstable
                               else stored(corr[ia, ib]) for ib, b in enumerate(free)} for ia, a in enumerate(free)},
            "goodnessOfFit": {"df": float(df), "r2" + sfx: 1.0, "adjR2" + sfx: 1.0, "ss" + sfx: 0.0, "aicc": "undefined"}, **FD.no_scatter(diag),
            "dataSummary": data.summary()}


def idle(model, xs: np.ndarray, p0) -> set[int]:
    """The parameters the curve does not depend on at any X, whatever the others are: those that the data
    set's own lines of the equation do not use. Prism marks them UNDEFINED_ON_DS (but a slope of points
    that are all at X = 0 is UNSTABLE)."""
    p0 = np.asarray(p0, float)
    span = float(np.ptp(xs)) or 1.0
    xs = np.concatenate([xs, [np.min(xs) - span, np.max(xs) + span, np.mean(xs) + 0.37 * span, -1.3, 0.7, 2.9]])
    out = set(range(len(p0)))
    seen = False
    for shift in np.random.default_rng(1).uniform(-1.0, 1.5, (8, len(p0))):
        p = p0 * (1 + shift) + 0.1 * shift
        base = np.asarray(model(xs, p), float)
        if not np.isfinite(base).any():
            continue
        seen = True
        for i in list(out):
            for step in (0.3, -0.7, 5.0):
                q = p.copy()
                q[i] += step * (abs(p[i]) + 1)
                if not np.array_equal(np.asarray(model(xs, q), float), base, equal_nan=True):
                    out.discard(i)
                    break
        if not out:
            break
    return out if seen else set()


def uses(definition: str, name: str) -> bool:
    return re.search(rf"\b{re.escape(name)}\b", definition, re.IGNORECASE) is not None


def undefined_here(value: dict, eq: dict, unused: list[str], ds_idx: int) -> dict:
    """The value of a fit with the parameters that its data set does not use marked as Prism marks them."""
    if unused:
        for tr in eq.get("transforms", []):
            if any(uses(tr["definition"], n) for n in unused):
                unused = [*unused, tr["name"]]
        for n in unused:
            if n in value["parameters"]:
                value["parameters"][n] = {"status": "UNDEFINED_ON_DS", "dsList": [ds_idx]}
    return value


def fit_dataset(params: dict, x, subs, ds_idx: int, level: float | None = None, data_format: str = "y_replicates") -> dict:
    """subs: the data set's subcolumns [sub][row]. For mean/SD/SEM/N formats
    the means are fitted (numeric.Entered: weighted by their N, see Data)."""
    eq = params["model"]["equation"]
    names = list(eq["parameters"])
    model = Model(eq["definition"], names, place(params, ds_idx))
    data = Data(params, x, subs, data_format)
    p0 = _initial(params, eq, names, ds_idx, data.xs, data.ys)
    unused = [names[i] for i in sorted(idle(model, data.xs, p0))] if len(data.xs) else []
    if unused:  # not fitted here, and not counted
        cons = {**(params["model"].get("constraints") or {}),
                **{n: {"type": "CONST", "value": p0[names.index(n)]} for n in unused}}
        params = {**params, "model": {**params["model"], "constraints": cons}}
    return undefined_here(_fit_dataset(params, x, subs, ds_idx, level, data_format, eq, names, model, data, p0), eq, unused, ds_idx)


def _fit_dataset(params: dict, x, subs, ds_idx: int, level: float | None, data_format: str, eq: dict, names: list[str],
                 model: Model, data: Data, p0: list[float]) -> dict:
    xs, ys = data.xs, data.ys
    meth = params.get("method", {})
    fitting = meth.get("fittingMethod", "LS")
    conf = params.get("confidence", {})
    level = level or conf.get("confidenceLevel", 95.0)
    cons = params.get("model", {}).get("constraints") or {}
    fit = Fit(model, names, xs, ys, p0, cons, data.weights,
              fitting == "POISSON")
    if len(ys) and not fit.starts():  # verified: with any point the curve has no value at, DO_NOT_FIT too
        return _unfitted("INVALID_IV", fit, eq, names, data, ds_idx)
    if fitting == "DO_NOT_FIT":
        return _unfitted("NOT_PROCESSED", fit, eq, names, data, ds_idx, True)
    if len(ys) < len(fit.free):
        # fewer points than parameters to fit: Prism's NOT_ENOUGH_DATA, listing the parameters at their
        # initial values (nothing is fitted) and the derived ones undefined (verified, Prism 11.1,
        # E-audit6 probe nl_too_few: a line through one point, a 4PL through three)
        pars = {nm: {"status": "REGULAR", "estimate": float(fit.p0[i])} for i, nm in enumerate(names)}
        for tr in eq.get("transforms", []):
            pars[tr["name"]] = {"status": "REGULAR", "estimate": "undefined"}
        return {"status": "NOT_ENOUGH_DATA", "modelDescription": eq.get("name", ""), "parameters": pars,
                "iterationCount": 0.0,
                "dataSummary": data.summary()}
    if data.impossible:
        return _unfitted("WEIGHTING_IMPOSSIBLE", fit, eq, names, data, ds_idx)
    try:
        return _fitted(params, x, subs, ds_idx, level, data_format, fit, data, eq, names)
    except WeightingImpossible:
        return _unfitted("WEIGHTING_IMPOSSIBLE", fit, eq, names, data, ds_idx)
    except FitFailed:
        return _unfitted("WEIGHTING_IMPOSSIBLE" if weighting_of(params) != "NO_WEIGHTING" else "INTERRUPTED",
                         fit, eq, names, data, ds_idx)


def _fitted(params: dict, x, subs, ds_idx: int, level: float, data_format: str, fit: Fit, data: Data, eq: dict,
            names: list[str]) -> dict:
    """The fit itself and everything reported about it."""
    xs, ys, conf, meth = fit.xs, fit.ys, params.get("confidence", {}), params.get("method", {})
    q, ss = fit.solve()
    # refine from the optimum (LM restarts converge more tightly), then polish
    # with Gauss-Newton steps while they lower SS and stay inside the bounds
    q, ss = fit.solve(q)
    for _ in range(3 if fit.weights is None or not fit.weights.power else 0):
        jq = fit.jacobian(q)
        if not np.all(np.isfinite(jq)):
            break
        d = column_sizes(jq)
        q2 = q - np.linalg.lstsq(jq / d, fit.resid(q), rcond=None)[0] / d
        if np.any(q2 <= fit.bounds[0]) or np.any(q2 >= fit.bounds[1]):
            break
        r2 = fit.resid(q2)
        ss2 = float(r2 @ r2) + fit.extra
        if not ss2 <= ss * (1 + 1e-14):  # SS is flat near the optimum
            break
        q, ss = q2, ss2
    if meth.get("fittingMethod", "LS") == "ROBUST":
        return _robust_result(fit, q, eq, names, params, data, ds_idx)
    out_cfg = meth.get("outliers", {})
    if out_cfg.get("method", "DO_NOT_HANDLE") == "ELIMINATE" and data.ids and not fit.poisson:
        return _eliminate(params, x, subs, ds_idx, level, data_format, fit, q, data, out_cfg.get("q", 1.0))
    n, k = data.n, len(fit.free)
    df = n - k
    j = fit.jacobian(q)
    info = poisson_information(fit, q) if fit.poisson else None
    cov_u = inv_jtj(j) if info is None else _inverse(info)
    null, sizes = null_directions(j), column_sizes(j)
    # parameters the data cannot determine (they move along a direction that leaves the curve as it
    # is): UNSTABLE, without SE or interval, as Prism marks them; the others keep the SE of the
    # generalised inverse, which is exact for a quantity the data determine (E-audit6, nl_equal_x)
    unstable = {kk for kk in range(k) if undetermined(null, np.eye(k)[kk], sizes)}
    sst, scatter0 = total_ss(fit)
    if not fit.poisson and not fit.fixed and ss <= 1e-24 * max(scatter0, 1e-300):  # the curve goes through every point
        return _perfect(fit, q, eq, names, cov_u, params, data, df, null, ds_idx)
    s2 = 1.0 if fit.poisson else ss / df if df > 0 else math.nan
    cov = cov_u * s2 if df > 0 else np.full((k, k), np.nan)
    se = np.sqrt(np.abs(np.diag(cov)))
    tc = stats.t.ppf(1 - (1 - level / 100) / 2, df) if df > 0 else math.nan
    diag = params.get("diagnostics") or {}
    dep = FD.dependency(j, cov_u) if info is None else 1 - 1 / (np.diag(cov_u) * np.diag(info))
    vague = ambiguous(conf, dep)
    skew = FD.skewness(fit, q, j, cov_u, s2) if diag.get("parSkewness") and not fit.poisson and df > 0 else None
    warn: list[str] = []
    profile = conf.get("ciMethod", "PROFILE_LIKELIHOOD") == "PROFILE_LIKELIHOOD"
    if not conf.get("calcCI", True) or (fit.poisson and not profile):
        cis = [(None, None)] * k
    elif not unstable and profile and not (fit.weights is not None and fit.weights.power and not fit.poisson
                                           and fit.linear(q)):
        cis = _profile_ci(fit, q, ss, df, se, level)
    elif unstable:  # a profile along an undetermined parameter is flat: asymptotic intervals for the rest
        cis = [(None, None) if kk in unstable or not math.isfinite(tc) else (q[kk] - tc * se[kk], q[kk] + tc * se[kk])
               for kk in range(k)]
    else:
        cis = [(q[i] - tc * se[i], q[i] + tc * se[i]) for i in range(k)]
    cis = [(None, None) if kk in vague else c for kk, c in enumerate(cis)]
    fit.reweight(q)  # the profile's refits left the weights of their last curve
    if profile and conf.get("calcCI", True) and any(None in c for kk, c in enumerate(cis) if kk not in unstable | vague):
        warn.append("INCOMPLETE_CI")
    full = fit.full(q)
    pars = {}

    def extras(kk):  # what the diagnostics add to a fitted parameter
        out = {"dependency": stored(dep[kk])} if diag.get("parDependency") else {}
        if skew is not None:
            out["skewness"] = stored(skew[kk])
        return out

    # Prism: a bound that is active -> HIT_CONSTRAINT, no SE / CI; the
    # parameter still counts in df and in the covariance (verified, LESS)
    hit = fit.at_bound(q, j)
    undef = {"lower": "undefined", "upper": "undefined", "level": level}
    for kk, i in enumerate(fit.free):
        lo, hi = cis[kk]
        if kk in hit:
            pars[names[i]] = {"status": "HIT_CONSTRAINT", "estimate": float(q[kk]), "se": "undefined", "ci": dict(undef), **extras(kk)}
            if skew is not None:
                pars[names[i]]["skewness"] = "undefined"
            continue
        if kk in unstable:
            pars[names[i]] = {"status": "UNSTABLE", "estimate": float(q[kk]), "se": "undefined", "ci": dict(undef), **extras(kk)}
            continue
        pars[names[i]] = {"status": "UNSTABLE" if kk in vague else "REGULAR", "estimate": float(q[kk]), "se": stored(se[kk]),
                          "ci": {"lower": "undefined" if lo is None else float(lo), "upper": "undefined" if hi is None else float(hi),
                                 "level": level}, **extras(kk)}
        if fit.poisson:
            pars[names[i]].pop("se")
    for i, v in fit.fixed.items():
        pars[names[i]] = {"status": "CONSTANT", "estimate": v, "se": "undefined", "ci": dict(undef), **fixed_extras(diag, fit)}
        if fit.poisson:
            pars[names[i]].pop("se")
    units = fit.units(q)
    # transforms
    for tr in eq.get("transforms", []):
        g = expression(tr["definition"], names)
        est = float(g(full))
        used = [i for i, nm in enumerate(names) if uses(tr["definition"], nm) and i in fit.free]
        grad = np.array([slope(g, full, i, unit) for i, unit in zip(fit.free, units, strict=True)])
        entry = {"status": "REGULAR", "estimate": est}
        if undetermined(null, grad, sizes):  # e.g. EC50 from an undetermined LogEC50
            pars[tr["name"]] = {"status": "UNSTABLE", "estimate": est, "se": "undefined", "ci": dict(undef)}
            continue
        if any(grad[kk] != 0 for kk in hit):  # Span, with Bottom at its constraint
            pars[tr["name"]] = {"status": "HIT_CONSTRAINT", "estimate": est, "se": "undefined", "ci": dict(undef)}
            continue
        if tr.get("ciMethod") == "ASYMMETRICAL" and len(used) > 1:  # no limits to transform: Prism gives the
            pars[tr["name"]] = entry  # value alone (verified)
            continue
        if tr.get("ciMethod") == "ASYMMETRICAL" and len(used) == 1:
            kk = fit.free.index(used[0])

            def moved(v, i=used[0], g=g):
                pp = full.copy()
                pp[i] = v
                return float(g(pp))

            ci = moved_limits(cis[kk], moved, est)
        else:
            se_t = float(np.sqrt(max(grad @ cov @ grad, 0.0)))
            if not fit.poisson:
                entry["se"] = se_t
            if profile or fit.poisson or not conf.get("calcCI", True):
                ci = {"lower": "undefined", "upper": "undefined"}
            else:
                ci = {"lower": est - tc * se_t, "upper": est + tc * se_t}
        if any(grad[kk] != 0 for kk in vague):
            entry["status"], ci = "UNSTABLE", {"lower": "undefined", "upper": "undefined"}
        entry["ci"] = {**ci, "level": level}
        pars[tr["name"]] = entry
    sd = np.sqrt(np.abs(np.diag(cov_u)))
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov_u / np.outer(sd, sd)
    free_names = [names[i] for i in fit.free]
    covariance = {a: {b: 1.0 if ia == ib else "undefined" if ia in unstable or ib in unstable else stored(corr[ia, ib])
                      for ib, b in enumerate(free_names)} for ia, a in enumerate(free_names)}
    for i in fit.fixed:  # constants: "undefined" rows and columns (Prism)
        covariance[names[i]] = {b: "undefined" for b in names}
        for a in free_names:
            covariance[a][names[i]] = "undefined"
    out = {"status": "HIT_CONSTRAINT" if hit else "AMBIGUOUS" if vague else "COMPLETED", "modelDescription": eq.get("name", ""), "parameters": pars,
           "covariance": covariance, "goodnessOfFit": poisson_fit_quality(fit, q, k) if fit.poisson else
           goodness(ss, sst, n, k, _suffix(params))}
    if fit.poisson:
        _curve_tests(out, params, xs, -fit.resid(q), ys)
    else:
        alpha, r = FD.alpha_of(params), -fit.resid(q)
        fitted = np.asarray(fit.model(xs, full), float)
        on = FD.on_curve(r, float(np.abs(ys if fit.sw is None else fit.sw * ys).max()))
        each = data.residuals(r)
        tests = FD.normality_tests(diag, each, alpha)
        if tests:
            out["normalityTests"] = tests
        t = FD.runs(diag, xs, on, alpha, warn)
        if t is not None:
            out["runsTest"] = t
        if diag.get("replicatesTest"):
            out["replicatesTest"] = FD.replicates_test(xs, ys, fitted, k, alpha, None if fit.sw is None else fit.sw ** 2,
                                                       data.count, *([] if fit.weights is None else [fit.extra]))
        if diag.get("homoscedasticityTest"):
            out["homoscedasticityTest"] = FD.homoscedasticity(each, fitted, alpha)
    out["_warnings"] = [*out.get("_warnings", []), *warn]
    out["_fit"] = [fitted_points(ds_idx, eq, full, xs, ys, -fit.resid(q), fit.free, cov, df, s2)]
    better = second_look(fit, q, ss)
    if better:
        out["_better"] = better
    return {**out, "dataSummary": data.summary()}


MUCH_BETTER = 0.02  # a sum of squares lower by this share is worth a note


def second_look(fit: Fit, q: np.ndarray, ss: float) -> dict | None:
    """Two-phase equations have more than one optimum, and the automatic initial values can lead to the worse one
    (in Prism too, whose answer is kept). {"ss": the share the sum of squares is lower by, parameter: value} of a much
    better fit that slower rates to start from lead to."""
    rates = ("KFast", "KSlow")
    if not all(n in fit.names and fit.names.index(n) in fit.free for n in rates) or fit.poisson or (fit.weights and fit.weights.power):
        return None
    other = copy.copy(fit)
    other.p0 = fit.p0.copy()
    for n in rates:
        other.p0[fit.names.index(n)] /= 3
    try:
        q2, ss2 = other._marquardt()
    except np.linalg.LinAlgError:
        return None
    gain = 1 - (ss2 + fit.extra) / ss
    if not gain > MUCH_BETTER:
        return None
    return {"ss": gain, **{n: float(other.full(q2)[fit.names.index(n)]) for n in rates}}


DEPENDENCY_LIMIT = 0.9999  # a parameter more dependent than this is called ambiguous (Prism's own limit)


def ambiguous(conf: dict, dep) -> set[int]:
    """The fitted parameters that the PAR_DEPENDENCY rule calls ambiguous: status UNSTABLE and no interval,
    though SE and covariance are kept, and the model's status AMBIGUOUS, without a warning (verified)."""
    if conf.get("ambiguityTestMethod") != "PAR_DEPENDENCY":
        return set()
    return {kk for kk in range(len(dep)) if dep[kk] > DEPENDENCY_LIMIT}


def total_ss(fit: Fit) -> tuple[float, float]:
    """The sum of squares about the (weighted) mean of Y."""
    ys = fit.ys
    if fit.sw is None:
        t = float(((ys - ys.mean()) ** 2).sum())
        return t, t
    w = fit.sw ** 2
    t = float((w * (ys - float((w * ys).sum() / w.sum())) ** 2).sum()) + fit.extra
    return t, t


def goodness(ss: float, sst: float, n: float, k: int, sfx: str = "") -> dict:
    df, kp = n - k, k + 1
    return {"df": float(df), "r2" + sfx: 1 - ss / sst if sst > 0 else "undefined",  # Y does not vary: no R squared
            "adjR2" + sfx: 1 - ss / sst * (n - 1) / df if sst > 0 and df > 0 else "undefined", "ss" + sfx: ss,
            "syx": math.sqrt(ss / df) if df > 0 else "undefined",
            "rmse": math.sqrt(ss / (n - 1)) if n > 1 else "undefined",  # Prism: SS / (n - 1)
            # too few points for AICc's correction (n <= K + 1): "undefined", as Prism's other undefined values
            "aicc": n * math.log(ss / n) + 2 * kp + 2 * kp * (kp + 1) / (n - kp - 1) if n - kp - 1 > 0 and ss > 0
            else "undefined"}


def poisson_information(fit: Fit, q: np.ndarray) -> np.ndarray:
    """The observed information of a Poisson fit: minus the second derivatives of its log-likelihood."""
    y = fit.ys
    sw, fit.sw = fit.sw, None  # derivatives of the curve itself
    try:
        f = np.asarray(fit.model(fit.xs, fit.full(q)), float)
        j = fit.jacobian(q)
        out = (j * (y / f ** 2)[:, None]).T @ j
        for b, h in enumerate(fit.steps(q, 1e-5)):
            up, dn = q.copy(), q.copy()
            up[b] += h
            dn[b] -= h
            out[:, b] += (1 - y / f) @ ((fit.jacobian(up) - fit.jacobian(dn)) / (2 * h))
    finally:
        fit.sw = sw
    return (out + out.T) / 2


def _inverse(m: np.ndarray) -> np.ndarray:
    if not np.all(np.isfinite(m)):
        return np.full(m.shape, np.nan)
    d = np.sqrt(np.abs(np.diag(m)))
    d = np.where(d > 0, d, 1.0)
    return np.linalg.pinv(m / np.outer(d, d)) / np.outer(d, d)


def poisson_lfv(y: np.ndarray, f: np.ndarray) -> float:
    """Minus the log-likelihood of counts y about the curve f."""
    return float((f - special.xlogy(y, f) + special.gammaln(y + 1)).sum())


def poisson_fit_quality(fit: Fit, q, k: int) -> dict:
    y, n = fit.ys, len(fit.ys)
    f = np.asarray(fit.model(fit.xs, fit.full(q)), float)
    dev, null = deviance(y, f), deviance(y, np.full(n, y.mean()))
    lfv = poisson_lfv(y, f)
    return {"pseudoR2": 1 - dev / null if null > 0 else "undefined", "lfv": lfv,
            "dispersion": float(((y - f) ** 2 / f).sum()) / (n - k) if n > k else "undefined", "deviance": dev,
            "aicc": 2 * lfv + 2 * k + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else "undefined"}


# ---------------------------------------------------------------- the curve
def curve_range(params: dict, eq: dict, x) -> tuple[float, float, int]:
    """Prism's fitted curve: graph.curve.pointCount points (1000) from the
    smallest X (the equation's defaultMinCurveX "X=0": from zero) to the
    largest, unless the range is set (minX / maxX not isAuto)."""
    known = [float(v) for v in x if v is not None and math.isfinite(v)]
    cv = (params.get("graph") or {}).get("curve") or {}
    lo, hi = (min(known), max(known)) if known else (0.0, 1.0)
    if eq.get("defaultMinCurveX") == "X=0" and hi > 0:  # also when the data start below zero (E-views)
        lo = 0.0
    mn, mx = cv.get("minX") or {}, cv.get("maxX") or {}
    if mn and not mn.get("isAuto", True) and isinstance(mn.get("value"), (int, float)):
        lo = float(mn["value"])
    if mx and not mx.get("isAuto", True) and isinstance(mx.get("value"), (int, float)):
        hi = float(mx["value"])
    return lo, hi, int(cv.get("pointCount", 1000) or 1000)


def curve_end(params: dict, x, columns) -> float:
    """Where a data set's own curve ends: at its largest X with a value, on the grid all
    curves share (2 of 2 samples; E-views); a range set by hand holds for all of them."""
    if not ((params.get("graph") or {}).get("curve") or {}).get("maxX", {}).get("isAuto", True):
        return math.inf
    own = [float(v) for r, v in enumerate(x) if v is not None and math.isfinite(v)
           and any(r < len(c) and c[r] is not None for c in columns)]
    return max(own) + 1e-9 * max(abs(max(own)), 1e-300) if own else math.inf


def band_level(params: dict) -> float | None:
    """The level of the curve's band (confidence or prediction) when the analysis draws one."""
    b = (params.get("graph") or {}).get("curveBands") or {}
    return b.get("level", 95.0) if b.get("type") in ("CONFIDENCE", "PREDICTION") else None


def spread(params: dict, at: np.ndarray, y: np.ndarray) -> np.ndarray:
    """How the variance of a new point goes with the curve's height or with X: the inverse of the fit's
    weight there (verified for the weights that follow the curve). 1/SD^2 says nothing about other X values."""
    if (params.get("method") or {}).get("fittingMethod", "LS") != "LS":
        return np.ones(len(at))
    kind = weighting_of(params)
    if kind in CURVE_WEIGHTS:
        k = CURVE_WEIGHTS[kind]
        return np.abs(y) ** float((params["method"]["weighting"].get("k", 1.0)) if k is None else k)
    return np.abs(at) ** {"1/X": 1.0, "1/X^2": 2.0}.get(kind, 0.0)


def band_width(fit: dict, model: Model, at, level: float, new: np.ndarray | None = None) -> np.ndarray | None:
    """The half-width of the curve's confidence band at X values `at` (new: of the band new points fall
    in, whose variance is s^2 x new, see spread), from the fit's covariance; None where the fit has none."""
    if fit.get("cov") is None:
        return None
    at, p = np.asarray(at, float), fit["p"]
    j = np.empty((len(at), len(fit["free"])))
    for c, k in enumerate(fit["free"]):
        g = model.gradient(at, p, k)
        if g is None:
            h = 1e-7 * (max(abs(p[k]), 1e-3 * float(np.sqrt(np.abs(fit["cov"][c, c])))) or 1e-8)
            a, b = p.copy(), p.copy()
            a[k] += h
            b[k] -= h
            g = (np.asarray(model(at, a), float) - np.asarray(model(at, b), float)) / (2 * h)
        j[:, c] = g
    v = np.einsum("ij,jk,ik->i", j, fit["cov"], j)
    if new is not None:
        v = v + fit["s2"] * new
    return stats.t.ppf(1 - (1 - level / 100) / 2, fit["df"]) * np.sqrt(np.maximum(v, 0.0))


def curve_table(params: dict, x, columns: list, titles: list[str], fits: list[dict]) -> dict:
    """The "Curve" result table: X (a series) and each data set's fitted Y (fits: fitted_points);
    with a band, each Y with the half-width of it (Prism: Y +/- error), from the fit's covariance."""
    lo, hi, n = curve_range(params, params["model"]["equation"], x)
    grid = np.linspace(lo, hi, n)
    level = band_level(params)
    prediction = ((params.get("graph") or {}).get("curveBands") or {}).get("type") == "PREDICTION"
    out = []
    for i, fit in enumerate(fits):
        model = Model(fit["eq"]["definition"], list(fit["eq"]["parameters"]), fit["set"])
        f = np.asarray(model(grid, fit["p"]), float)
        y = np.where(grid <= curve_end(params, x, columns[i]), f, np.nan) if fit.get("drawn", True) else np.full(n, np.nan)
        out.append((y, None if level is None else band_width(fit, model, grid, level, spread(params, grid, f) if prediction else None)))
    rows = []
    for k, xv in enumerate(grid):
        row = [float(xv)]
        for y, band in out:
            there = math.isfinite(y[k])
            row.append(float(y[k]) if there else None)
            if band is not None:
                row += [stored(band[k]), stored(band[k])] if there else [None, None]
        rows.append(row)
    head = ["X"]
    for t, (_, band) in zip(titles, out, strict=False):
        head += [t] if band is None else [t, f"{t} (+)", f"{t} (-)"]
    return {"columns": head, "rows": rows, "row_titles": None}
