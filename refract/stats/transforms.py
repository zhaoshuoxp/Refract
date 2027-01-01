"""Analyses whose output is a data table: Normalize (NORMALIZE), Transform
(TRNSFORM), Remove baseline (REMOVE_BASELINE), Row statistics
(ROW_STATISTICS) and Transpose (TRANSPOSE), with Prism's parameter names
(verified against Prism 11.1: tools/table_parity.py).

Tables in and out are dicts {"x": [values] | None, "rows": [titles] | None,
"title": table title, "sets": [{"title", "subs": [[value per row] per
subcolumn]}]}; the output adds "format" (Prism's data format of the result
table). Values are floats, None for a blank cell.
"""

from __future__ import annotations

import math
import re

import numpy as np

from ._scipy import special, stats
from .numeric import number_title


def _ok(v) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)


def _n_rows(table) -> int:
    return max([len(s) for d in table["sets"] for s in d["subs"]] + [len(table.get("x") or [])] + [0])


def _cell(table, d, r) -> list[float]:
    return [s[r] for s in table["sets"][d]["subs"] if r < len(s) and _ok(s[r])]


def _out(table, fmt, sets, rows=None, x=None) -> dict:
    return {"format": fmt, "x": table.get("x") if x is None else x, "rows": table.get("rows") if rows is None else rows,
            "sets": sets}


# ---------------------------------------------------------------- normalize
def normalize(params: dict, table: dict) -> dict:
    """Per data set: 0 % / 100 % from the row means (data.handleReplicatesAs
    AVERAGE): SMALLEST | FIRST | CUSTOM, and LARGEST | LAST | SUM_OF_VALUES |
    CUSTOM; every value becomes 100 (y - v0) / (v100 - v0) (FRACTIONS: no
    factor 100). A data set whose 0 % and 100 % coincide is left unchanged.
    removeFromResults (of value_0 / value_100) blanks the row that defined
    it; it only acts on FIRST and LAST (verified). A mean entered with its SD or SEM (and N) keeps
    them, stretched along (Prism 11.1, E-scan4)."""
    calc = params.get("calc", {})
    entry, fmt = table.get("entry"), None
    frac = params.get("options", {}).get("reportResultsAs", "PERCENTAGES") == "FRACTIONS"
    nr = _n_rows(table)
    out = []
    for d, ds in enumerate(table["sets"]):
        means = [float(np.mean(c)) if (c := _cell(table, d, r)) else None for r in range(nr)]
        avail = [m for m in means if m is not None]
        z, h = calc.get("value_0", {}), calc.get("value_100", {})

        ends = sorted(avail[::max(len(avail) - 1, 1)]) if avail else []  # the first and last mean, the lower one
        # first: Prism's FIRST is the lower of the two and its LAST the higher (verified on falling data)

        def pick(spec, kind, avail=avail, ends=ends):
            how = spec.get("defineAs")
            if how == "CUSTOM":
                v = spec.get("customValue")
                return float(v) if isinstance(v, (int, float)) else None
            if not avail:
                return None
            if how == "SMALLEST":
                return min(avail)
            if how == "LARGEST":
                return max(avail)
            if how == "FIRST":
                return ends[0]
            if how == "LAST":
                return ends[-1]
            if how == "SUM_OF_VALUES":
                return float(sum(avail))  # sum of the row means (verified)
            raise NotImplementedError(f"normalize {kind} {how}")

        v0, v1 = pick(z, "0%"), pick(h, "100%")
        by, start = (1.0, 0.0) if v0 == v1 else ((1.0 if frac else 100.0), v0)

        def f(v, r=0, by=by, start=start, span=None if v0 is None or v1 is None else v1 - v0 or 1.0):
            return by * (v - start) / span if span is not None and _ok(v) else None
        subs = [[f(v) for v in s] for s in ds["subs"]]
        if entry and ds.get("errors"):
            wide = math.nan if v0 is None or v1 is None else by / (v1 - v0 or 1.0)
            kind_, errors = _as_sd(entry, ds)
            fmt, more = _with_errors(kind_, errors, ds["subs"][0], f, lambda r, wide=wide: wide, False)
            subs += more
        at = [r for r, m in enumerate(means) if m is not None]
        drop = {at[0 if (spec["defineAs"] == "FIRST") == (means[at[0]] <= means[at[-1]]) else -1] for spec in (z, h)
                if at and spec.get("removeFromResults") and spec.get("defineAs") in ("FIRST", "LAST")}
        if drop:
            subs = [[None if r in drop else v for r, v in enumerate(s)] for s in subs]
        out.append({"title": ds["title"], "subs": subs})
    return _out(table, fmt or ("y_replicates" if len(table["sets"][0]["subs"]) > 1 else "y_single"), out)


def _as_sd(entry: str, ds: dict) -> tuple[str, list]:
    """A data set's entered errors, a %CV as the SD it stands for (moving a mean changes its %CV)."""
    if entry != "y_cv_n":
        return entry, ds["errors"]
    cv = ds["errors"][0]
    sd = [abs(m) * e / 100 if _ok(m) and _ok(e) else None for m, e in zip(ds["subs"][0], cv, strict=False)]
    return "y_sd_n", [sd, *ds["errors"][1:]]


def _entered_se(table: dict) -> list[list] | None:
    """Each data set's SE per row of means entered with their SD and N, %CV and N, or SEM; None: the
    table has none (an SD without N gives no SE)."""
    entry = table.get("entry")
    if entry in ("y_se", "y_se_n"):
        return [d["errors"][0] for d in table["sets"]]
    if entry not in ("y_sd_n", "y_cv_n") or any(len(d.get("errors") or []) < 2 for d in table["sets"]):
        return None
    out = []
    for d in table["sets"]:
        sd, n = _as_sd(entry, d)[1][:2]
        out.append([s / math.sqrt(k) if _ok(s) and _ok(k) and k > 0 else None for s, k in zip(sd, n, strict=False)])
    return out


# ---------------------------------------------------------------- transform
_PLAIN = {  # Prism's standard functions, written for Y; v the value, k the constant K, w the other coordinate
    "Y*K": lambda v, k, w: v * k, "Y+K": lambda v, k, w: v + k, "Y-K": lambda v, k, w: v - k,
    "Y/K": lambda v, k, w: v / k, "Y^2": lambda v, k, w: v * v, "Y^K": lambda v, k, w: v ** k,
    "K-Y": lambda v, k, w: k - v, "K/Y": lambda v, k, w: k / v, "1/Y": lambda v, k, w: 1.0 / v,
    "10^Y": lambda v, k, w: 10.0 ** v, "2^Y": lambda v, k, w: 2.0 ** v,
    "Y*X": lambda v, k, w: v * w, "Y/X": lambda v, k, w: v / w, "Y-X": lambda v, k, w: v - w,
    "Y+X": lambda v, k, w: v + w, "X/Y": lambda v, k, w: w / v, "X-Y": lambda v, k, w: w - v,
    "LOG10(Y)": lambda v, k, w: math.log10(v), "LN(Y)": lambda v, k, w: math.log(v),
    "LOG2(Y)": lambda v, k, w: math.log2(v), "EXP(Y)": lambda v, k, w: math.exp(v),
    "SQRT(Y)": lambda v, k, w: math.sqrt(v), "ABS(Y)": lambda v, k, w: abs(v),
    "LOGIT(Y)": lambda v, k, w: float(special.logit(v)),
    "PROBIT(Y)": lambda v, k, w: float(stats.norm.ppf(v)) + 5.0,  # classic probit (verified)
    "SIN(Y)": lambda v, k, w: math.sin(v), "COS(Y)": lambda v, k, w: math.cos(v), "TAN(Y)": lambda v, k, w: math.tan(v),
    "ARCSIN(Y)": lambda v, k, w: math.asin(v), "-LOG10(Y)": lambda v, k, w: -math.log10(v),
    "ROUND(Y)": lambda v, k, w: _round(v, k),
}
_ALIASES = {"K*Y": "Y*K", "K+Y": "Y+K", "X*Y": "Y*X", "X+Y": "Y+X"}
# the standard functions that only move or stretch a data set: an entered SD or SEM is stretched along
_LINEAR = {"Y*K", "Y+K", "Y-K", "Y/K", "K-Y", "Y*X", "Y/X", "Y-X", "Y+X", "X-Y", "ABS(Y)"}


_WITH_OTHER = {"Y*X", "Y/X", "Y-X", "Y+X", "X/Y", "X-Y"}


def _round(v: float, k: float) -> float:
    """v to k decimals (K blank: to a whole number), halves away from zero."""
    f = 10.0 ** (int(k) if _ok(k) else 0)
    r = math.floor(abs(v) * f + 0.5) / f
    return math.copysign(r, v) if r else 0.0


def _name(name: str, var: str) -> str:
    """A standard function's name as _PLAIN spells it: for Y (an X function's X and Y exchanged)."""
    s = str(name).replace(" ", "")
    if var == "X":
        s = re.sub(r"(?<![A-Z])[XY](?![A-Z])", lambda m: "Y" if m.group() == "X" else "X", s)
    return _ALIASES.get(s, s)


def standard_name(name: str, var: str) -> str:
    """The function named as Prism's own list names it ("K*Y" is "Y*K")."""
    return _name(_name(name, var), "X") if var == "X" else _name(name, "Y")


def _fn(name: str, pool=None, var: str = "Y"):
    """Prism's standard transform functions: f(value, K, the other coordinate). pool: the data set's
    values, one list per row, which RANK (ties: their mean rank) and ZSCORE (mean and SD of the row
    means) refer to."""
    s = _name(name, var)
    if s in _PLAIN:
        return _PLAIN[s]
    if s == "RANK(Y)":
        flat = [v for c in pool or [] for v in c]
        ranks = dict(zip(flat, stats.rankdata(flat).tolist(), strict=True)) if flat else {}
        return lambda v, k, w: ranks.get(v)
    if s == "ZSCORE(Y)":
        means = [float(np.mean(c)) for c in pool or [] if c]
        m = float(np.mean(means)) if means else math.nan
        sd = float(np.std(means, ddof=1)) if len(means) > 1 else math.nan
        return lambda v, k, w: (v - m) / sd
    raise NotImplementedError(f"transform function {name}")


def _apply(fn, v, k, x):
    if not _ok(v):
        return None
    try:
        r = fn(v, k, x)
    except (ValueError, ZeroDivisionError, OverflowError, TypeError):
        return None
    if r is None or isinstance(r, complex):
        return None
    return float(r) if math.isfinite(r) else None


def _num(v) -> float:
    return float(v) if _ok(v) and not isinstance(v, bool) else math.nan


_WORD = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
_SET_LINE = re.compile(r"^\s*<\s*(~?)\s*([A-Za-z]+)\s*>")


def user_function(spec: dict, var: str):
    """A user-defined transform -> f(value, other coordinate, data set's index). The definition is a
    user equation (refract.stats.equation) assigning `var`: intermediate lines, "; comment" and lines
    that start with <A> or <~A> (for data set A alone, for all but A) as in Prism. parameters:
    {name: number}."""
    from .equation import EquationError, Model

    other = "X" if var == "Y" else "Y"
    params = {str(k): _num(v) for k, v in (spec.get("parameters") or {}).items()}
    lines = [ln.split(";", 1)[0] for ln in str(spec.get("definition") or "").replace("\r", "\n").split("\n")]
    if not any(ln.strip() for ln in lines):
        raise ValueError(f"the user-defined {var} function has no definition")
    if any(re.match(rf"\s*(<[^>]*>)?\s*{other}\s*=", ln, re.IGNORECASE) for ln in lines):
        raise EquationError(f"a user-defined {var} function cannot assign {other}")
    if var == "X":  # the parser computes Y from X
        lines = [_WORD.sub(lambda m: {"X": "Y", "Y": "X"}.get(m.group().upper(), m.group()), ln) for ln in lines]
    models: dict[int, tuple] = {}

    def model(d: int):
        if d not in models:
            keep = []
            for ln in lines:
                m = _SET_LINE.match(ln)
                if m is None or (m.group(2).upper() == variable_letter(d)) != bool(m.group(1)):
                    keep.append(ln[m.end():] if m else ln)
            uses = {w.upper() for ln in keep for w in _WORD.findall(ln.split("=", 1)[-1])}
            # what the equation computes has the name of what it is computed from: that one gets another
            body = [ln.split("=", 1) for ln in keep]
            text = "\n".join("=".join([a, *(_WORD.sub(lambda m: "Y_given" if m.group().upper() == "Y" else m.group(), b)
                                            for b in rest)]) for a, *rest in body)
            models[d] = Model(text, ["Y_given", *params]), "X" in uses, "Y" in uses
        return models[d]

    def f(value, w, d: int):
        m, by_other, by_value = model(d)
        if (by_other and not _ok(w)) or (by_value and not _ok(value)):
            return None
        r = m(w if _ok(w) else 0.0, [value if _ok(value) else 0.0, *params.values()])
        return float(r) if np.ndim(r) == 0 and np.isrealobj(r) and math.isfinite(r) else None

    f.uses_other = any(w.upper() == "X" for ln in lines for w in _WORD.findall(ln.split("=", 1)[-1])) or \
        any(_SET_LINE.match(ln) for ln in lines)
    model(0)  # an equation that cannot be read is reported at once
    return f


def _constant(spec: dict, d: int) -> float:
    k = spec.get("k")
    if not spec.get("kSameForAll", True) and d < len(spec.get("kList") or []):
        k = spec["kList"][d]
    return _num(k)


def _with_errors(entry: str, errors: list, means: list, f, slope, convert: bool):
    """The transformed error columns of a data set entered as a mean (or value) with its error.
    f(v, r): the function at value v of row r. A function that only moves or stretches (slope(r): by
    how much) stretches an SD or SEM and keeps N; any other (slope None) leaves none (DELETE), or the
    distances from the transformed mean to its transformed 95% confidence limits (CONVERT_TO_CI),
    which entered limits always become. -> (result format, further subcolumns)."""
    nr = len(means)
    cols = [(list(e) + [None] * nr)[:nr] for e in errors]
    has_n = entry in ("y_sd_n", "y_se_n")
    if entry in ("y_high_low", "y_plus_minus"):
        if entry == "y_high_low":
            up, lo = cols[0], cols[1]
        else:
            up = [m + e if _ok(m) and _ok(e) else None for m, e in zip(means, cols[0], strict=True)]
            lo = [m - e if _ok(m) and _ok(e) else None for m, e in zip(means, cols[1], strict=True)]
    elif slope is not None:
        by = [slope(r) for r in range(nr)]
        return entry, [[e * abs(k) if _ok(e) and _ok(k) else None for e, k in zip(cols[0], by, strict=True)], *cols[1:]]
    elif convert and has_n:
        up, lo = [None] * nr, [None] * nr
        for r, (m, e, n) in enumerate(zip(means, cols[0], cols[1], strict=True)):
            if _ok(m) and _ok(e) and _ok(n) and n > 1:
                h = float(stats.t.ppf(0.975, n - 1)) * (e / math.sqrt(n) if entry == "y_sd_n" else e)
                up[r], lo[r] = m + h, m - h
    else:
        return "y_single", []
    plus, minus = [], []
    for r, m in enumerate(means):
        at = f(m, r) if _ok(m) else None
        ends = [f(v, r) if _ok(v) and at is not None else None for v in (up[r], lo[r])]
        if (ends[0] is not None and ends[0] < at) or (ends[1] is not None and ends[1] > at):
            ends.reverse()  # a falling function: the limits change places
        plus.append(None if ends[0] is None else abs(ends[0] - at))
        minus.append(None if ends[1] is None else abs(at - ends[1]))
    return "y_plus_minus", [plus, minus]


def _special_functions(calc: dict):
    """calc.specialFunction -> (new X of (X, Y), new Y of (Y, X, the new X), Y needs the row means, Y is kept)."""
    spec = calc.get("specialFunction") or {}
    name, vmax = spec.get("function", "EADIE_HOFSTEE"), _num(spec.get("vMax"))
    log10 = _PLAIN["LOG10(Y)"]
    if name == "SCATCHARD":  # bound / free against bound
        return (lambda x, y: y), (lambda y, x: y / x), True, False
    if name == "EADIE_HOFSTEE":  # V against V / [S]
        return (lambda x, y: y / x), (lambda y, x: y), False, True
    if name == "HANES_WOOLF":  # [S] / V against [S]
        return (lambda x, y: x), (lambda y, x: x / y), False, False
    if name == "HILL":  # log(Y / (Ymax - Y)) against log[S]
        logged = spec.get("xValuesAs", "LOG_CONCENTRATION") != "CONCENTRATION"
        return (lambda x, y: x if logged else log10(x, 0, 0)), (lambda y, x: log10(y / (vmax - y), 0, 0)), False, False
    if name == "LOG_LOG":
        return (lambda x, y: log10(x, 0, 0)), (lambda y, x: log10(y, 0, 0)), False, False
    raise NotImplementedError(f"special transform {name}")


def transform(params: dict, table: dict) -> dict:
    """calc.transformType STANDARD: xTransform / yTransform (each value; K
    from k or, when kSameForAll is false, kList per data set), first
    interchanging X and Y when asked; SPECIAL: a pharmacology or enzyme
    kinetics plot; USER_DEFINED_X / _Y: a user's equation. When the new X
    depends on Y the data sets no longer share their X values: they come
    below one another, each in its own column (Prism's layout), Y being the
    mean of the row's replicates."""
    calc = params.get("calc", {})
    kind = calc.get("transformType", "STANDARD")
    nr = _n_rows(table)
    x0 = table.get("x")
    xs = [v if _ok(v) else None for v in (list(x0) if x0 is not None else [])] + [None] * nr
    xs = xs[:nr]
    sf = calc.get("standardFunction") or {}
    xt, yt = sf.get("xTransform") or {}, sf.get("yTransform") or {}
    # replicates are only averaged where Y is transformed (verified)
    average = params.get("data", {}).get("handleReplicatesAs") == "AVERAGE" and (
        kind == "USER_DEFINED_Y" or kind == "STANDARD" and bool(yt.get("enabled")))
    entry = table.get("entry")
    sets = []  # (title, format, subcolumns, its own X)
    fx = fy = None
    stacked = swap = by_mean = y_kept = False
    if kind == "SPECIAL":
        fx, fy, by_mean, y_kept = _special_functions(calc)
        stacked = (calc.get("specialFunction") or {}).get("function", "EADIE_HOFSTEE") in ("SCATCHARD", "EADIE_HOFSTEE")
    elif kind in ("USER_DEFINED_X", "USER_DEFINED_Y"):
        var = kind[-1]
        user = user_function(calc.get(f"userDefined{var}Function") or {}, var)
        stacked = var == "X" and user.uses_other
    elif kind == "STANDARD":
        swap = bool(sf.get("interchangeXY"))
        stacked = swap or bool(xt.get("enabled") and _name(xt.get("function", "X"), "X") in _WITH_OTHER)
    else:
        raise NotImplementedError(f"transform type {kind}")
    stacked = stacked and x0 is not None  # a table without X values keeps its layout
    if x0 is None and (swap or kind == "SPECIAL"):
        raise ValueError("this transform needs a table with X values")
    for d, ds in enumerate(table["sets"]):
        cells = [_cell(table, d, r) for r in range(nr)]
        means = [float(np.mean(c)) if c else None for c in cells]
        subs = [[v if _ok(v) else None for v in (list(s) + [None] * nr)[:nr]] for s in ds["subs"]]
        if average or by_mean or swap:
            subs = [list(means)]
        errors, x, ys = ds.get("errors") if entry else None, list(xs), list(means)
        if swap:
            x, ys, subs, errors = list(means), list(xs), [list(xs)], None
        new_x, f, slope, name = x, None, None, None
        if kind == "SPECIAL":
            new_x = list(means) if by_mean else [_apply(lambda v, k, w: fx(v, w), x[r], 0, _num(ys[r])) for r in range(nr)]

            def f(v, r, x=x):
                return _apply(lambda a, k, w: fy(a, w), v, 0, _num(x[r]))
            slope = (lambda r: 1.0) if y_kept else None
        elif kind == "STANDARD":
            if xt.get("enabled"):
                g, kx = _fn(xt.get("function", "X"), [[v] for v in x if _ok(v)], "X"), _constant(xt, d)
                new_x = [_apply(g, x[r], kx, _num(ys[r])) for r in range(nr)]
            name = _name(yt.get("function", "Y"), "Y") if yt.get("enabled") else None
            if name is not None:
                h, k = _fn(name, [[v for v in (s[r] for s in subs) if _ok(v)] for r in range(nr)]), _constant(yt, d)

                def f(v, r, x=x, h=h, k=k):
                    return _apply(h, v, k, _num(x[r]))
                if name in _LINEAR:
                    def slope(r, x=x, k=k, name=name):
                        return {"Y*K": k, "Y/K": 1 / k if k else math.nan, "Y*X": _num(x[r]),
                                "Y/X": 1 / x[r] if x[r] else math.nan}.get(name, 1.0)
        elif kind == "USER_DEFINED_X":
            new_x = [user(x[r], ys[r], d) for r in range(nr)]
        else:
            def f(v, r, x=x, d=d):
                return user(v, x[r], d) if _ok(v) else None
        fmt = "y_replicates" if len(subs) > 1 else "y_single"
        if f is None:
            if errors:
                fmt, subs = entry, [*subs, *[(list(e) + [None] * nr)[:nr] for e in errors]]
        else:
            more = []
            if errors and name != "RANK(Y)":  # a rank has no error
                fmt, more = _with_errors(entry, errors, subs[0], f, slope, sf.get("handleSDAs") == "CONVERT_TO_CI")
            subs = [[f(v, r) for r, v in enumerate(s)] for s in subs] + more
        sets.append((ds["title"], fmt, subs, new_x))
    fmt = sets[0][1] if sets else "y_single"
    if not stacked:
        x = None if x0 is None else sets[0][3] if sets else x0
        if x is not None and kind == "STANDARD" and not xt.get("enabled"):
            x = x0
        return _out(table, fmt, [{"title": t, "subs": subs} for t, _f, subs, _x in sets], x=x)
    n = len(sets)
    return {"format": fmt, "x": [v for s in sets for v in s[3]], "rows": None,
            "sets": [{"title": t, "subs": [[None] * (nr * d) + sub + [None] * (nr * (n - d - 1)) for sub in subs]}
                     for d, (t, _f, subs, _x) in enumerate(sets)]}


# ---------------------------------------------------------- remove baseline
_EXPR = {  # calc.expression -> (title template, value(a, b), SE(ma, sa, mb, sb))
    "DIFFERENCE": ("{a} - {b}", lambda a, b: a - b, lambda ma, sa, mb, sb: math.sqrt(sa * sa + sb * sb)),
    "RATIO": ("{a} / {b}", lambda a, b: a / b,
              lambda ma, sa, mb, sb: abs(ma / mb) * math.sqrt((sa / ma) ** 2 + (sb / mb) ** 2)),
    "PERCENT": ("100 * ({a} / {b})", lambda a, b: 100 * a / b,
                lambda ma, sa, mb, sb: 100 * abs(ma / mb) * math.sqrt((sa / ma) ** 2 + (sb / mb) ** 2)),
    "PERCENTAGE_DIFFERENCE": ("100 * (({a} - {b}) / {b})", lambda a, b: 100 * (a - b) / b,
                              lambda ma, sa, mb, sb: 100 * abs(ma / mb) * math.sqrt((sa / ma) ** 2 + (sb / mb) ** 2)),
    "FRACTIONAL_DIFFERENCE": ("({a} - {b}) / {b}", lambda a, b: (a - b) / b,
                              lambda ma, sa, mb, sb: abs(ma / mb) * math.sqrt((sa / ma) ** 2 + (sb / mb) ** 2)),
    "SUM": ("{a} + {b}", lambda a, b: a + b, lambda ma, sa, mb, sb: math.sqrt(sa * sa + sb * sb)),
    "PRODUCT": ("{a} * {b}", lambda a, b: a * b,
                lambda ma, sa, mb, sb: abs(ma * mb) * math.sqrt((sa / ma) ** 2 + (sb / mb) ** 2)),
}


class _Entered(list):
    """One entered mean as the list of its value, with the SE that came with it."""

    se: float | None = None


def _mean_se(vals):
    if isinstance(vals, _Entered):
        return (vals[0], vals.se) if vals else (None, None)
    if not vals:
        return None, None
    m = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / math.sqrt(len(vals))) if len(vals) > 1 else 0.0  # one value: SE 0 (verified)
    return m, se


def remove_baseline(params: dict, table: dict) -> dict:
    """Baseline column (data.columnBaseline.type EVERY_OTHER_COLUMN_2_4_6:
    A vs B, C vs D, ...; _1_3_5: B vs A, ...) or baseline row (FIRST_ROW,
    LAST_ROW, or MEAN_OF_FIRST_AND_LAST_ROWS: the mean of the first
    firstRowsMeanCount and last lastRowsMeanCount rows); calc.expression:
    _EXPR. treatSubcolumnsAs MEANS: mean with SE (delta method; a baseline
    of several rows: the mean and SE of their means), REPLICATES: each
    replicate against the baseline's mean, REPEATED_MEASURES: against the
    same replicate of the baseline. Means entered with their SD and N, or SEM:
    always with SE. The first and last rows are those of the table that hold a
    Y value, in any data set (Prism 11.1, E-scan4)."""
    data = params.get("data", {})
    ses = _entered_se(table)
    expr = params.get("calc", {}).get("expression", "RATIO")
    if expr not in _EXPR:
        raise NotImplementedError(f"baseline expression {expr}")
    tmpl, fval, fse = _EXPR[expr]
    single = all(len(d["subs"]) == 1 for d in table["sets"])
    means_mode = ses is not None or data.get("treatSubcolumnsAs", "MEANS") == "MEANS" and not single
    matched = data.get("treatSubcolumnsAs") == "REPEATED_MEASURES" and not single
    letters = {id(d): variable_letter(i) for i, d in enumerate(table["sets"])}
    labels = params.get("options", {}).get("labelingColumnResults", "EXPRESSION_COLUMN_SHORTCUTS")
    nr = _n_rows(table)

    def cell(d, r):
        vals = _cell(table, d, r)
        if ses is not None:
            vals = _Entered(vals)
            vals.se = ses[d][r] if r < len(ses[d]) and _ok(ses[d][r]) else None
        return vals

    def safe(f, *a):
        try:
            v = f(*a)
        except (ZeroDivisionError, TypeError, ValueError):
            return None
        return float(v) if v is not None and math.isfinite(v) else None

    def combine(a_vals, b_vals, a_subs, b_subs, r, rb):
        """-> list of subcolumn values for one result cell; rb: the baseline's rows in b_subs."""
        if means_mode:
            ma, sa = _mean_se(a_vals)
            mb, sb = _mean_se(b_vals)
            if ma is None or mb is None:
                return [None, None]
            v = safe(fval, ma, mb)
            se = safe(fse, ma, sa, mb, sb) if sa is not None and sb is not None else None
            return [v, se]
        if matched:
            out = []
            for sa_, sb_ in zip(a_subs, [*b_subs, *[[]] * len(a_subs)], strict=False):
                base = [sb_[q] for q in rb if q < len(sb_) and _ok(sb_[q])]
                out.append(safe(fval, sa_[r], float(np.mean(base))) if base and r < len(sa_) and _ok(sa_[r]) else None)
            return out
        # replicates: each replicate of the data set against the baseline's mean (verified)
        mb = float(np.mean(b_vals)) if b_vals else None
        return [safe(fval, sa_[r], mb) if mb is not None and r < len(sa_) and _ok(sa_[r]) else None for sa_ in a_subs]

    def title(a, b):
        if labels == "COLUMN_TITLES":
            return a["title"]
        if labels == "EXPRESSION_COLUMN_TITLES":
            return tmpl.format(a=a["title"], b=b["title"])
        return tmpl.format(a=letters[id(a)], b=letters[id(b)])

    sets = []
    if data.get("baselineType", "BASELINE_COLUMN") == "BASELINE_COLUMN":
        cb = data.get("columnBaseline", {}).get("type", "EVERY_OTHER_COLUMN_2_4_6")
        if cb not in ("EVERY_OTHER_COLUMN_2_4_6", "EVERY_OTHER_COLUMN_1_3_5"):
            raise NotImplementedError(f"column baseline {cb}")
        n = len(table["sets"])
        for i in range(0, n - 1, 2):
            ai, bi = (i, i + 1) if cb == "EVERY_OTHER_COLUMN_2_4_6" else (i + 1, i)
            a, b = table["sets"][ai], table["sets"][bi]
            cells = [combine(cell(ai, r), cell(bi, r), a["subs"], b["subs"], r, [r]) for r in range(nr)]
            subs = [[c[s] for c in cells] for s in range(len(cells[0]))] if cells else []
            sets.append({"title": title(a, b), "subs": subs})
        rows, x = table.get("rows"), table.get("x")
        if rows:  # a row with no result loses its title (verified)
            rows = ["" if all(sub[r] is None for st in sets for sub in st["subs"][:1]) else t for r, t in enumerate(rows)]
    else:
        which = data.get("rowBaseline", {}).get("type", "FIRST_ROW")
        if which not in ("FIRST_ROW", "LAST_ROW", "MEAN_OF_FIRST_AND_LAST_ROWS"):
            raise NotImplementedError(f"row baseline {which}")
        head, tail = int(which == "FIRST_ROW"), int(which == "LAST_ROW")
        if which == "MEAN_OF_FIRST_AND_LAST_ROWS":
            rb_ = data["rowBaseline"]
            head, tail = (max(0, int(rb_.get(k, 3))) for k in ("firstRowsMeanCount", "lastRowsMeanCount"))
            if not head + tail:
                raise ValueError("the baseline needs at least one row")
        filled = [r for r in range(nr) if any(_cell(table, d, r) for d in range(len(table["sets"])))]
        start, end = (filled[0], filled[-1] + 1) if filled else (0, 0)
        head += start
        rb = [r for r in range(start, end) if r < head or r >= end - tail]
        remove = params.get("options", {}).get("removeBaselineFromResults", True)
        for d, ds in enumerate(table["sets"]):
            base = [cell(d, r) for r in rb]
            base = base[0] if len(rb) == 1 else [float(np.mean(c)) for c in base if c]
            cells = []
            for r in range(nr):
                if remove and r in rb:
                    cells.append([None, None] if means_mode else [None] * len(ds["subs"]))
                else:
                    cells.append(combine(cell(d, r), base, ds["subs"], ds["subs"], r, rb))
            subs = [[c[s] for c in cells] for s in range(len(cells[0]))] if cells else [[] for _ in ds["subs"]]
            sets.append({"title": ds["title"], "subs": subs})
        rows, x = table.get("rows"), table.get("x")
        if remove:  # the last rows are dropped; the first ones stay, blank (verified)
            keep = max(end - tail, 0)
            sets = [{"title": s["title"], "subs": [sub[:keep] for sub in s["subs"]]} for s in sets]
            if rows:
                rows = ["" if r < head else t for r, t in enumerate(rows[:keep])]
            if x:
                x = [None if r < head else v for r, v in enumerate(x[:keep])]
    return _out(table, "y_se" if means_mode else "y_single" if single else "y_replicates", sets, rows=rows, x=x)


# ------------------------------------------------------------ row statistics
_ROW_FORMAT = {"MEAN_WITH_SD": "y_sd_n", "MEAN_WITH_SEM": "y_se_n", "MEAN_WITH_CV": "y_cv_n",
               "MEAN_WITH_CI": "y_high_low", "SUM": "y_single", "MEDIAN": "y_single",
               "MEDIAN_WITH_RANGE": "y_high_low", "MEDIAN_WITH_QUARTILES": "y_high_low",
               "MEDIAN_WITH_PERCENTILES": "y_high_low", "MEAN": "y_single", "GEOMETRIC_MEAN": "y_single",
               "GEOMETRIC_MEAN_WITH_CI": "y_high_low"}


def _row_stat(vals, what, level, pct):
    if not vals:
        return None
    a = np.asarray(vals, float)
    n = len(a)
    m = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else 0.0  # one value: SD 0 (verified)
    if what == "MEAN_WITH_SD":
        return [m, sd, float(n)]
    if what == "MEAN_WITH_CV":  # Prism stores the SD in its result sheet, but shows this (E-row-cv)
        return [m, 100 * sd / abs(m) if m else None, float(n)]
    if what == "MEAN_WITH_SEM":
        return [m, sd / math.sqrt(n) if sd is not None else None, float(n)]
    if what == "MEAN_WITH_CI":
        if n < 2:
            return [m, None, None]
        h = float(stats.t.ppf(1 - (1 - level / 100) / 2, n - 1) * sd / math.sqrt(n))
        return [m, h, h]
    if what == "SUM":
        return [float(a.sum())]
    if what == "MEAN":
        return [m]
    if what in ("GEOMETRIC_MEAN", "GEOMETRIC_MEAN_WITH_CI"):
        if a.min() <= 0:
            return None
        logs = np.log(a)
        g = math.exp(float(logs.mean()))
        if what == "GEOMETRIC_MEAN":
            return [g]
        if n < 2:
            return [g, None, None]
        f = math.exp(float(stats.t.ppf(1 - (1 - level / 100) / 2, n - 1) * logs.std(ddof=1) / math.sqrt(n)))
        return [g, g * f - g, g - g / f]
    med = float(np.median(a))
    if what == "MEDIAN":
        return [med]
    if what == "MEDIAN_WITH_RANGE":
        return [med, float(a.max()) - med, med - float(a.min())]
    from .descriptive import percentile  # Prism's percentile rule

    srt = np.sort(a)
    if what == "MEDIAN_WITH_QUARTILES":
        return [med, percentile(srt, 0.75) - med, med - percentile(srt, 0.25)]
    if what == "MEDIAN_WITH_PERCENTILES":
        lo = (1 - pct / 100) / 2
        return [med, percentile(srt, 1 - lo) - med, med - percentile(srt, lo)]
    raise NotImplementedError(f"row statistic {what}")


def row_statistics(params: dict, table: dict) -> dict:
    """data.scope TABLE: per row, each data set's mean of its replicates,
    then the statistic across data sets; COLUMN: per data set, across its
    replicates."""
    what = params.get("calc", {}).get("statistics", "MEAN_WITH_SD")
    if what not in _ROW_FORMAT:
        raise NotImplementedError(f"row statistic {what}")
    opt = params.get("options", {})
    level, pct = opt.get("confidenceLevel", 95.0), opt.get("percentileLevel", 90.0)
    nr = _n_rows(table)
    width = {"y_sd_n": 3, "y_se_n": 3, "y_cv_n": 3, "y_high_low": 3, "y_single": 1}[_ROW_FORMAT[what]]
    groups = []
    single = all(len(d["subs"]) == 1 for d in table["sets"])
    if params.get("data", {}).get("scope", "TABLE") == "TABLE" or single:  # no replicates: whole table (verified)
        vals = [[float(np.mean(c)) for d in range(len(table["sets"])) if (c := _cell(table, d, r))] for r in range(nr)]
        groups.append((table.get("title", ""), vals))
    else:
        for d, ds in enumerate(table["sets"]):
            groups.append((ds["title"], [_cell(table, d, r) for r in range(nr)]))
    sets = []
    for title, vals in groups:
        cells = [_row_stat(v, what, level, pct) or [None] * width for v in vals]
        sets.append({"title": title, "subs": [[c[s] for c in cells] for s in range(width)]})
    return _out(table, _ROW_FORMAT[what], sets)


# ------------------------------------------------------------------ transpose
def transpose(params: dict, table: dict) -> dict:
    """Each original row becomes a data set (titled with its X value or row
    title), each original data set a row; replicates (or the entered SD,
    SEM, N or limits) stay subcolumns.
    GROUPED_TABLE: the data sets' titles are the row titles. XY_TABLE: they
    are the X values, as numbers (0 when not numeric)."""
    tt = params.get("calc", {}).get("transposedTable", {})
    grouped = tt.get("type", "XY_TABLE") == "GROUPED_TABLE"
    if not grouped and tt.get("type", "XY_TABLE") != "XY_TABLE":
        raise NotImplementedError(f"transposed table {tt.get('type')}")
    nr = _n_rows(table)
    columns = [[*d["subs"], *(d.get("errors") or [])] for d in table["sets"]]
    reps = max(len(c) for c in columns)
    fmt = table.get("entry") or ("y_replicates" if reps > 1 else "y_single")
    xs = table.get("x")
    rts = table.get("rows")
    sets = []
    for r in range(nr):
        if tt.get("columnTitles", "X_VALUES_OF_ORIGINAL_TABLE") == "X_VALUES_OF_ORIGINAL_TABLE" and xs:
            v = xs[r]
            title = ("" if v is None else (str(int(v)) if float(v).is_integer() else repr(float(v))))
        else:
            title = rts[r] if rts and r < len(rts) else ""
        subs = [[c[s][r] if s < len(c) and r < len(c[s]) else None for c in columns] for s in range(reps)]
        sets.append({"title": title, "subs": subs})

    def as_num(t):
        try:
            return float(t)
        except (TypeError, ValueError):
            return 0.0

    if grouped:
        named = tt.get("rowTitles", "COLUMN_TITLES_OF_ORIGINAL_TABLE") != "NONE"
        return {"kind": "grouped", "format": fmt, "replicates": 1 if table.get("entry") else reps, "x": None,
                "rows": [d["title"] or "" for d in table["sets"]] if named else None, "sets": sets}
    x = [as_num(d["title"]) for d in table["sets"]]
    return {"format": fmt, "x": x, "rows": None, "sets": sets}


ANALYSES = {"NORMALIZE": normalize, "TRNSFORM": transform, "REMOVE_BASELINE": remove_baseline,
            "ROW_STATISTICS": row_statistics, "TRANSPOSE": transpose}


# ---------------------------------------------------------- fraction of total
def _g4(v) -> str:
    """Prism's text summary: four significant digits, trailing zeros kept, halves rounded up."""
    from decimal import ROUND_HALF_UP, Decimal

    if v is None:
        return ""
    if v == 0:
        return "0.000"
    d = Decimal(repr(float(v)))
    q = Decimal(1).scaleb(d.adjusted() - 3)
    return f"{d.quantize(q, rounding=ROUND_HALF_UP):f}"


def _pct2(v) -> str:
    from decimal import ROUND_HALF_UP, Decimal

    return "" if v is None else f"{Decimal(repr(float(v))).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):f}%"


def fraction_of_total(params: dict, table: dict) -> dict:
    """calc.type COLUMN | ROW | GRAND: each value over its column's, row's or
    the table's total (blanks left out); ALL: a text summary of the data,
    the totals and all three. calc.ci.calculate: Wilson/Brown or
    Clopper-Pearson interval of each fraction (counts; y_high_low: the
    fraction, then its distances to the upper and lower limits).
    options.reportResultsAs FRACTIONS | PERCENTAGES. A negative value is no part of a total: its
    column, row or (GRAND) the whole table has no fractions (Prism 11.1, E-scan4)."""
    from .roc import _prop_ci

    calc = params.get("calc", {})
    if any(len(d["subs"]) != 1 for d in table["sets"]):  # replicates: Prism's error, an empty table
        width = 3 if calc.get("ci", {}).get("calculate") else 1
        return {**_out(table, "y_high_low" if width == 3 else "y_single",
                       [{"title": d["title"], "subs": [[None] * _n_rows(table)] * width} for d in table["sets"]]),
                "error": "INVALID_DATA_FORMAT_SUBCOLUMNS"}
    kind = calc.get("type", "COLUMN")
    scale = 100.0 if params.get("options", {}).get("reportResultsAs", "FRACTIONS") == "PERCENTAGES" else 1.0
    nr = _n_rows(table)
    vals = [[(d["subs"][0][r] if r < len(d["subs"][0]) and _ok(d["subs"][0][r]) else None) for r in range(nr)]
            for d in table["sets"]]
    col_tot = [sum(v for v in c if v is not None) for c in vals]
    row_tot = [sum(c[r] for c in vals if c[r] is not None) for r in range(nr)]
    grand = sum(col_tot)
    below = {(j, r) for j, c in enumerate(vals) for r, v in enumerate(c) if v is not None and v < 0}
    no_col, no_row = {j for j, _r in below}, {r for _j, r in below}

    def no_parts(how, j, r):
        return j in no_col if how == "COLUMN" else r in no_row if how == "ROW" else bool(below)

    def frac(how):
        out = []
        for j, c in enumerate(vals):
            tot = col_tot[j] if how == "COLUMN" else None
            out.append([None if v is None or no_parts(how, j, r) else (v / (tot if how == "COLUMN" else row_tot[r] if how == "ROW" else grand)
                                                if (tot if how == "COLUMN" else row_tot[r] if how == "ROW" else grand)
                                                else None)
                        for r, v in enumerate(c)])
        return out

    if kind == "ALL":
        rows = table.get("rows") or [f"Row {r + 1}" for r in range(nr)]
        names = [d["title"] for d in table["sets"]]
        label = "Percentage of" if scale == 100 else "Fraction of"
        heads = ["Data analyzed", *(f"  {t}" for t in rows), "  Total", ""]
        for w in ("column", "row", "grand"):
            heads += [f"{label} {w} total", *(f"  {t}" for t in rows), ""]
        heads = heads[:-1]
        cols = []
        parts = {w: frac(k) for w, k in (("column", "COLUMN"), ("row", "ROW"), ("grand", "GRAND"))}
        for j, nm in enumerate(names):
            cells = [nm, *("" if v is None else _num_text(v) for v in vals[j]), _g4(col_tot[j]), ""]
            for w in ("column", "row", "grand"):
                cells += [nm, *((_pct2 if scale == 100 else _g4)(None if f is None else f * scale)
                                for f in parts[w][j]), ""]
            cols.append(cells[:-1])
        total = ["Total", *(_g4(v) for v in row_tot), _g4(grand)]
        cols.append(total + [""] * (len(heads) - len(total)))
        return {"format": "text", "x": None, "rows": heads, "sets": [{"title": None, "subs": [c]} for c in cols]}
    if kind not in ("COLUMN", "ROW", "GRAND"):
        raise NotImplementedError(f"fraction of total type {kind}")
    fr = frac(kind)
    ci = calc.get("ci", {})
    sets = []
    for j, d in enumerate(table["sets"]):
        f = [None if v is None else v * scale for v in fr[j]]
        if not ci.get("calculate"):
            sets.append({"title": d["title"], "subs": [f]})
            continue
        level = float(ci.get("level", 95.0))
        alpha = 1 - level / 100
        z = stats.norm.ppf(1 - alpha / 2)
        method = "CLOPPER_PEARSON" if ci.get("method") == "CLOPPER_PEARSON" else "WILSON_BROWN"
        up, lo = [], []
        for r, v in enumerate(vals[j]):
            n = col_tot[j] if kind == "COLUMN" else row_tot[r] if kind == "ROW" else grand
            if v is None or not n or no_parts(kind, j, r) or not float(v).is_integer() or not float(n).is_integer():
                up.append(None)
                lo.append(None)
                continue
            a, b = _prop_ci(method, int(v), int(n), z, alpha)
            p = v / n
            up.append((b - p) * scale)
            lo.append((p - a) * scale)
        sets.append({"title": d["title"], "subs": [f, up, lo]})
    return _out(table, "y_high_low" if ci.get("calculate") else "y_single", sets)


def _num_text(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else repr(float(v))


# ----------------------------------------------------------------- prune rows
def prune_rows(params: dict, table: dict) -> dict:
    """calc.pruneByRange: keep the rows whose X lies in xRangeToKeep (ends
    included). Otherwise average groups of rows - EVERY_OTHER_ROW: pairs,
    EVERY_NTH_ROW (and any other): n rows - each value the mean of the
    group's values (blanks left out), X the group's mean X; rows left over
    at the end are dropped. averageOnly.greaterThan: rows with X up to
    xThreshold stay as they are, only the rest are averaged."""
    calc = params.get("calc", {})
    x = table.get("x") or []
    nr = _n_rows(table)
    if calc.get("pruneByRange", True):
        rng = calc.get("xRangeToKeep", {})
        lo, hi = float(rng.get("from", -math.inf)), float(rng.get("to", math.inf))
        keep = [r for r in range(nr) if r < len(x) and _ok(x[r]) and lo <= x[r] <= hi]
        sets = [{"title": d["title"], "subs": [[s[r] if r < len(s) else None for r in keep] for s in d["subs"]]}
                for d in table["sets"]]
        return {"format": _fmt_of(table), "x": [x[r] for r in keep], "rows": None, "sets": sets}
    n = 2 if calc.get("averageType", "EVERY_NTH_ROW") == "EVERY_OTHER_ROW" else max(1, int(calc.get("n", 2)))
    only = calc.get("averageOnly", {})
    first = 0
    if only.get("greaterThan"):
        thr = float(only.get("xThreshold", 0.0))
        first = next((r for r in range(nr) if r < len(x) and _ok(x[r]) and x[r] > thr), nr)
    groups = [[r] for r in range(first)] + [list(range(s, s + n)) for s in range(first, nr - n + 1, n)]

    replicated = any(len(d["subs"]) > 1 for d in table["sets"])

    def mean(vs, last_needed=False):
        if last_needed and len(vs) > 1 and not _ok(vs[-1]):  # replicates: the group's last row blank (verified)
            return None
        vs = [v for v in vs if _ok(v)]
        return float(np.mean(vs)) if vs else None

    xo = [mean([x[r] for r in g if r < len(x)]) for g in groups]
    sets = [{"title": d["title"], "subs": [[mean([s[r] if r < len(s) else None for r in g], replicated) for g in groups]
                                           for s in d["subs"]]}
            for d in table["sets"]]
    return {"format": _fmt_of(table), "x": xo, "rows": None, "sets": sets}


def _fmt_of(table: dict) -> str:
    return table.get("format") or ("y_replicates" if any(len(d["subs"]) > 1 for d in table["sets"]) else "y_single")


# ---------------------------------------------------------- select and transform
def variable_letter(i: int) -> str:
    """The name a definition gives the table's i-th variable: A ... Z, AA, AB ..."""
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


# a variable a definition used whose data set was deleted (refract.ui.document): its title kept, so
# that the analysis asks for a new definition instead of reading the variable now at that letter.
# Prism drops a transform it cannot parse (E-audit6), so the file still opens there
DELETED_VARIABLE = re.compile(r'#REF\("([^"]*)"\)')
# the parts of a definition: a deleted variable, quoted text, a name, anything else (one character)
_PIECE = re.compile(r'(#REF\("[^"]*"\))|("[^"]*")|([A-Za-z_][A-Za-z_0-9]*)|(.)', re.DOTALL)


def deleted_variables(definition: str) -> list[str]:
    """The titles of deleted variables a definition still uses."""
    return DELETED_VARIABLE.findall(str(definition))


def _filtered_entry(entries: list[dict], i) -> dict | None:
    """The transforms entry a row filter's variableIdx names (by its own variableIdx, else its place)."""
    if not isinstance(i, int) or isinstance(i, bool):
        return None
    tr = next((e for e in entries if e.get("variableIdx") == i), None)
    return tr if tr is not None or not 0 <= i < len(entries) else entries[i]


def deleted_in_use(params: dict) -> list[str]:
    """The deleted variables Select and Transform still needs: those of an enabled entry's definition
    or of one a row filter tests. A disabled entry nothing tests (Prism keeps one for every analysed
    variable) does not matter."""
    entries = [tr for tr in params.get("transforms") or [] if isinstance(tr, dict)]
    tested = [_filtered_entry(entries, f.get("variableIdx"))
              for f in (params.get("rowFilters") or {}).get("variableValue") or [] if isinstance(f, dict)]
    used = [tr for tr in entries if tr.get("enabled", True) or any(tr is x for x in tested)]
    return list(dict.fromkeys(t for tr in used for t in deleted_variables(tr.get("definition", ""))))


def rename_variables(definition: str, m: dict[int, int | None], titles: list[str]) -> str:
    """A definition with each variable it names (A, B, C...: the table's variables in order, in either
    case) renamed after the table's data sets moved (m: old index -> new index, None: deleted; titles:
    the old data sets' titles). A deleted variable becomes #REF("title"): never the variable that took
    its letter. Function names, quoted text and names that are no variable stay as they are."""
    names = {variable_letter(i): i for i in range(len(titles))}
    out = []
    pieces = list(_PIECE.finditer(str(definition)))
    for k, p in enumerate(pieces):
        name = p.group(3)
        after = next((q.group(0) for q in pieces[k + 1:] if not q.group(0).isspace()), "")
        if name is None or after == "(" or name.upper() not in names:
            out.append(p.group(0))
            continue
        i = names[name.upper()]
        j = m.get(i, i)
        title = (titles[i] or variable_letter(i)).replace('"', "'").replace(",", ";")  # one definition
        out.append(f'#REF("{title}")' if j is None else variable_letter(j))
    return "".join(out)


# A condition on the rows, written with the only two comparisons known to be Prism's own names (">" and ">=";
# an unknown one crashes it): L < R as (R)-(L) > 0. A row with a blank on either side meets none of them.
_CONDITIONS = {"<": ("({r})-({l})", ">"), "<=": ("({r})-({l})", ">="), "<>": ("abs(({l})-({r}))", ">"),
               "=": ("-abs(({l})-({r}))", ">="), ">": ("({l})-({r})", ">"), ">=": ("({l})-({r})", ">=")}
_WRITTEN = [(re.compile(r"abs\(\((.+)\)-\((.+)\)\)"), ">", "{0} <> {1}"), (re.compile(r"-abs\(\((.+)\)-\((.+)\)\)"), ">=", "{0} = {1}"),
            (re.compile(r"\(((?:[^()]|\([^()]*\))+)\)-\(((?:[^()]|\([^()]*\))+)\)"), ">", "{0} > {1}"),
            (re.compile(r"\(((?:[^()]|\([^()]*\))+)\)-\(((?:[^()]|\([^()]*\))+)\)"), ">=", "{0} >= {1}")]


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def split_definitions(text) -> list[str]:
    """Definitions separated by commas; a comma within brackets or quotes belongs to its definition."""
    out, depth, quoted = [""], 0, False
    for c in str(text or ""):
        quoted ^= c == '"'
        depth += 0 if quoted else (c == "(") - (c == ")")
        if c == "," and depth <= 0 and not quoted:
            out.append("")
        else:
            out[-1] += c
    return out


def row_conditions(text: str, entries: list[dict], letters: list[str]) -> list[dict]:
    """The rowFilters.variableValue of conditions such as "A > 5; B <= C": all must hold. A filter tests an entry
    of the transforms, so one that is not there yet is added to `entries`, not enabled (Prism's own way)."""
    from .equation import expression

    out = []
    shown = sum(1 for e in entries if e.get("enabled", True))
    for part in str(text or "").replace("\n", ";").split(";"):
        if not part.strip():
            continue
        m = re.fullmatch(r"([^<>=!]+)(<=|>=|<>|!=|==|=|<|>)([^<>=!]+)", part.strip())
        if m is None:
            raise ValueError(f"rows to keep: {part.strip()!r} is not a comparison such as A > 5 or B <= C")
        left, right = m.group(1).strip(), m.group(3).strip()
        op = {"!=": "<>", "==": "="}.get(m.group(2), m.group(2))
        for side in (left, right):
            try:
                expression(side, letters)
            except (ValueError, IndexError):
                raise ValueError(f"rows to keep: {side!r} is not a variable (A, B, C...), a number or a formula") from None
        value = _number(right)
        if op in (">", ">=") and value is not None:
            definition, logic = left.upper() if left.upper() in letters else left, op
        else:
            definition, logic = _CONDITIONS[op]
            definition, value = definition.format(l=left, r=right), 0.0
        i = next((i for i, e in enumerate(entries) if e.get("definition") == definition), None)
        if i is None:
            i = len(entries)
            entries.append({"title": definition, "definition": definition, "enabled": False, "variableIdx": i,
                            "parameter": "undefined", "variableViewIdx": shown})
        out.append({"variableIdx": i, "logic": logic, "value": value})
    return out


def conditions_text(entries: list[dict], filters: list[dict]) -> str:
    """The row filters as row_conditions reads them."""
    out = []
    for f in filters:
        entry = _filtered_entry(entries, f.get("variableIdx")) or {}
        dfn, logic, value = str(entry.get("definition", "")), str(f.get("logic", "")), f.get("value")
        if not dfn or logic not in (">", ">=", "<", "<=", "=", "==", "<>", "!=") or not isinstance(value, int | float):
            continue  # not one the dialog can write: it stays as stored
        if value == 0 and not entry.get("enabled", True):
            plain = dfn.replace(" ", "")
            hit = next(((m, form) for rx, op, form in _WRITTEN if op == logic and (m := rx.fullmatch(plain))), None)
            if hit is not None:
                left, right = hit[0].groups()
                flip = _number(left) is not None and hit[1][4:6] in ("> ", ">=")  # 5 > A reads A < 5
                out.append(f"{right} {hit[1][4:-4].replace('>', '<')} {left}" if flip else hit[1].format(left, right))
                continue
        out.append(f"{dfn} {logic} {value:.15g}")
    return "; ".join(out)


def select_transform(params: dict, table: dict) -> dict:
    """A Multiple-variables table rebuilt: one variable per enabled entry of
    params.transforms, titled with its title, its values the definition
    evaluated per row (Prism's syntax; A, B, C... the table's variables in
    order; a text variable passes through as text); rowFilters.range keeps
    rows from..to (1-based, inclusive; -1: all). rowFilters.variableValue:
    each filter tests the values of the transforms entry its variableIdx
    names (that entry's definition evaluated, enabled or not), not a table
    variable (Prism 11.1, E-audit6)."""
    from .equation import expression

    filt = params.get("rowFilters", {})
    if filt.get("variableVariable"):
        # how Prism stores these is not known (none was ever seen in a file); Refract's own dialog writes them
        # as a filter of the variables' difference (row_conditions)
        raise NotImplementedError("row filters comparing two variables, as this file stores them")
    nr = _n_rows(table)
    rng = filt.get("range", {})
    a, b = int(rng.get("from", -1)), int(rng.get("to", -1))
    rows = list(range(nr)) if a < 0 or b < 0 else list(range(max(a, 1) - 1, min(b, nr)))
    letters = [variable_letter(i) for i in range(len(table["sets"]))]
    cols = [d["subs"][0] if d["subs"] else [] for d in table["sets"]]
    entries = [tr for tr in params.get("transforms", []) if isinstance(tr, dict)]
    gone = deleted_in_use(params)
    if gone:
        raise ValueError(f"the variable(s) {', '.join(gone)} used by a definition have been deleted")

    def values(tr) -> list:  # the entry's definition, for every row of the table
        dfn = str(tr.get("definition", "")).strip()
        if dfn.upper() in letters and any(isinstance(v, str) for v in cols[letters.index(dfn.upper())]):
            src = cols[letters.index(dfn.upper())]
            return [src[r] if r < len(src) else None for r in range(nr)]
        g = expression(dfn, letters, texts=True)  # a text value makes a categorical variable
        out = []
        for r in range(nr):
            vals = [c[r] if r < len(c) and isinstance(c[r], (int, float)) else math.nan for c in cols]
            try:
                with np.errstate(all="ignore"):
                    res = g(np.array(vals, float))
                if isinstance(res, (str, np.str_)) or (isinstance(res, np.ndarray) and res.dtype.kind == "U"):
                    out.append(str(res))  # a text value: a categorical variable
                    continue
                v = float(res)
            except (ValueError, ZeroDivisionError, OverflowError):
                v = math.nan
            out.append(v if math.isfinite(v) else None)
        return out

    tests = {">": lambda x, v: x > v, ">=": lambda x, v: x >= v, "<": lambda x, v: x < v,
             "<=": lambda x, v: x <= v, "=": lambda x, v: x == v, "==": lambda x, v: x == v,
             "!=": lambda x, v: x != v, "<>": lambda x, v: x != v}
    for f in filt.get("variableValue") or []:  # every filter must hold (verified on Prism's own sample)
        tr, op = _filtered_entry(entries, f.get("variableIdx")), str(f.get("logic", ""))
        if tr is None or op not in tests:
            raise NotImplementedError(f"row filter {f}")
        col = values(tr)
        rows = [r for r in rows if isinstance(col[r], (int, float)) and tests[op](col[r], f.get("value"))]
    sets = []
    for tr in entries:
        if not tr.get("enabled", True):
            continue
        col = values(tr)
        sets.append({"title": tr.get("title", ""), "subs": [[col[r] for r in rows]]})
    return {"format": "y_single", "x": None, "rows": None, "sets": sets}


ANALYSES.update({"FRACTION_OF_TOTAL": fraction_of_total, "PRUNE_ROWS": prune_rows,
                 "SELECT_TRANSFORM": select_transform})


def _levels(values: list) -> list:
    """A factor's levels in the order they first appear (Prism's "entry" order)."""
    out: list = []
    for v in values:
        if v not in (None, "") and v not in out:
            out.append(v)
    return out


def _sorted_levels(values: list) -> list:
    """A factor's levels: numbers in ascending order, text as it first appears (verified)."""
    out = _levels(values)
    return sorted(out) if out and all(isinstance(v, int | float) for v in out) else out


def extract_rearrange(params: dict, table: dict) -> dict:
    """Extract and rearrange (Prism: EXTRACT_REARRANGE): a Multiple-variables
    table rearranged as a grouped table (dataArrangement.rowFactorVariable's
    levels as rows, columnFactorVariable's as data sets, the response values
    of each cell as its replicates, in table order) or a column table
    (groupingVariable's levels as data sets; without one, the response as a
    single column), an XY table (xVariable, yVariable, groupingVariable's
    levels as data sets: see _to_xy) or a contingency table (how many rows
    have each level of rowVariable and of columnVariable). Rows whose
    response or factor is blank are left out; text levels keep their
    first-appearance order, numbers ascend. includeVarNamePrefix titles a
    level `Name = "level"`; rowTitles.VARIABLE titles the rows of a column
    table without groups. Verified against Prism 11.1 (E-extract)."""
    arr = params.get("dataArrangement") or {}
    fmt = params.get("resultTableFormat", "GROUPED")
    cols = [d["subs"][0] if d["subs"] else [] for d in table["sets"]]
    names = [d.get("title") or "" for d in table["sets"]]
    nr = max((len(c) for c in cols), default=0)

    def ref(key):
        v = arr.get(key)
        i = v.get("col", {}).get("idx") if isinstance(v, dict) else None
        return i if isinstance(i, int) and 0 <= i < len(cols) else None

    def cell(i, r):
        c = cols[i]
        return c[r] if r < len(c) else None

    def label(i, lv):
        text = lv if isinstance(lv, str) else number_title(lv) if isinstance(lv, float) else str(lv)
        return f'{names[i]} = "{text}"' if params.get("includeVarNamePrefix") else text

    def text(v):
        return None if v in (None, "") else v if isinstance(v, str) else number_title(v)

    if fmt == "CONTINGENCY":
        a, b = ref("rowVariable"), ref("columnVariable")
        if a is None or b is None:
            raise ValueError("a contingency table needs a variable for its rows and one for its columns")
        pairs = [(cell(a, r), cell(b, r)) for r in range(nr)]
        rows_lv, cols_lv = _sorted_levels([p[0] for p in pairs]), _sorted_levels([p[1] for p in pairs])
        return {"kind": "contingency", "format": "y_single", "x": None, "rows": [label(a, lv) for lv in rows_lv],
                "sets": [{"title": label(b, c), "subs": [[float(pairs.count((lv, c))) for lv in rows_lv]]} for c in cols_lv]}
    if fmt == "XY":
        i, j, g = ref("xVariable"), ref("yVariable"), ref("groupingVariable")
        if i is None or j is None:
            raise ValueError("an XY table needs an X and a Y variable")
        if any(isinstance(v, str) and v for k in (i, j) for v in cols[k]):
            raise ValueError("the X and Y variables of an XY table must be numbers")
        rt = params.get("rowTitles") or {}
        ti = (rt.get("variable") or {}).get("col", {}).get("idx") if rt.get("type") == "VARIABLE" else None
        named = [text(cell(ti, r)) or "" for r in range(nr)] if isinstance(ti, int) and 0 <= ti < len(cols) else None
        return _to_xy([cell(i, r) for r in range(nr)], [cell(j, r) for r in range(nr)],
                      None if g is None else [cell(g, r) for r in range(nr)],
                      names[j] if g is None else lambda lv: label(g, lv), named)
    resp = ref("responseVariable")
    if resp is None:
        raise ValueError("no response variable")
    blank = (None, "")
    if fmt == "GROUPED":
        rf, cf = ref("rowFactorVariable"), ref("columnFactorVariable")
        if rf is None or cf is None:
            raise ValueError("a grouped table needs a row and a column factor")
        keep = [r for r in range(nr) if cell(resp, r) not in blank and cell(rf, r) not in blank
                and cell(cf, r) not in blank]
        rows_lv = _sorted_levels([cell(rf, r) for r in range(nr)])
        cols_lv = _sorted_levels([cell(cf, r) for r in range(nr)])
        cells = {(a, b): [cell(resp, r) for r in keep if cell(rf, r) == a and cell(cf, r) == b]
                 for a in rows_lv for b in cols_lv}
        reps = max((len(v) for v in cells.values()), default=1) or 1
        sets = [{"title": label(cf, b),
                 "subs": [[cells[(a, b)][k] if k < len(cells[(a, b)]) else None for a in rows_lv] for k in range(reps)]}
                for b in cols_lv]
        return {"kind": "grouped", "format": "y_replicates", "replicates": reps, "x": None,
                "rows": [label(rf, a) for a in rows_lv], "sets": sets}
    if fmt == "COLUMN":
        g = ref("groupingVariable")
        if g is None:
            keep = [r for r in range(nr) if cell(resp, r) not in blank]
            rt = params.get("rowTitles") or {}
            ti = (rt.get("variable") or {}).get("col", {}).get("idx") if rt.get("type") == "VARIABLE" else None
            rows = [str(cell(ti, r) if cell(ti, r) is not None else "") for r in keep] \
                if isinstance(ti, int) and 0 <= ti < len(cols) else None
            return {"kind": "column", "format": "y_single", "x": None, "rows": rows,
                    "sets": [{"title": names[resp], "subs": [[cell(resp, r) for r in keep]]}]}
        keep = [r for r in range(nr) if cell(resp, r) not in blank and cell(g, r) not in blank]
        groups = {lv: [cell(resp, r) for r in keep if cell(g, r) == lv] for lv in _sorted_levels([cell(g, r) for r in range(nr)])}
        n = max((len(v) for v in groups.values()), default=0)
        return {"kind": "column", "format": "y_single", "x": None, "rows": None,
                "sets": [{"title": label(g, lv), "subs": [v + [None] * (n - len(v))]} for lv, v in groups.items()]}
    raise NotImplementedError(f"Extract and rearrange to a {fmt} table")


def _to_xy(xs: list, ys: list, groups: list | None, title, named: list | None) -> dict:
    """Prism's XY table of a Multiple-variables table's rows: a row per distinct X, in ascending order; every
    data set has a subcolumn per distinct Y of the whole variable, in ascending order, and a Y stands in its
    own one (verified). A Y that repeats at one X of one data set has no other place there: Prism drops it
    (warning OVERLAPPING_VALUES); here it goes to further subcolumns, so that no value is lost. A row is titled
    by the last of its values."""
    rows = [r for r in range(len(xs)) if xs[r] is not None and ys[r] is not None
            and (groups is None or groups[r] not in (None, ""))]
    x = sorted({xs[r] for r in rows})
    slots = sorted({y for y in ys if y is not None})
    levels = [None] if groups is None else _sorted_levels(groups)
    cells: dict = {}
    for r in rows:
        cells.setdefault((None if groups is None else groups[r], xs[r]), []).append(ys[r])
    more = max((c.count(y) - 1 for c in cells.values() for y in c), default=0)
    sets = []
    for lv in levels:
        subs = [[None] * len(x) for _ in range(len(slots) * (more + 1))]
        for n, v in enumerate(x):
            seen: dict = {}
            for y in cells.get((lv, v), []):
                k = seen[y] = seen.get(y, -1) + 1
                subs[k * len(slots) + slots.index(y)][n] = y
        while len(subs) > len(slots) and all(v is None for v in subs[-1]):
            subs.pop()
        sets.append({"title": title if groups is None else title(lv), "subs": subs})
    reps = max([len(s["subs"]) for s in sets] or [1])
    for s in sets:
        s["subs"] += [[None] * len(x) for _ in range(reps - len(s["subs"]))]
    at = {xs[r]: r for r in range(len(xs)) if r in set(rows)} if named else {}
    return {"kind": "xy", "format": "y_replicates" if reps > 1 else "y_single", "replicates": reps, "x": x,
            "rows": [named[at[v]] for v in x] if named else None, "sets": sets,
            "warning": ["OVERLAPPING_VALUES"] if more else []}


ANALYSES["EXTRACT_REARRANGE"] = extract_rearrange
