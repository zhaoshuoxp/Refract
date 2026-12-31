"""A curve fit's results rearranged for reading (refract.stats.report): a column per data set also when the
data sets were fitted together, the parameters by their own names, and what each status means. Prism's
stored results and Refract's have the same content in two shapes; both are read."""

from __future__ import annotations

from .equation import problem


class Name(str):
    """A key that is a name (a parameter's, the user's factor), shown as it is."""


STATUS = {  # of a model
    "NOT_ENOUGH_DATA": "Not fitted: fewer points than parameters",
    "NOT_PROCESSED": "Not fitted: the curve is drawn from the initial values",
    "INVALID_IV": "Not fitted: with these initial values the curve has no Y at some of the points",
    "WEIGHTING_IMPOSSIBLE": "Not fitted: a point has no weight (its X, Y or SD is zero or missing)",
    "INTERRUPTED": "Not fitted: the fit did not converge",
    "AMBIGUOUS": "Ambiguous: other values of the parameters fit the data as well",
    "UNCERTAIN": "Flagged: the fit is beyond a limit set on the Flag tab",
    "HIT_CONSTRAINT": "A parameter stopped at the limit of its constraint",
    "PERFECT_FIT": "Perfect fit: the curve goes through every point",
}
PARAMETER = {
    "CONSTANT": "Held constant",
    "UNSTABLE": "Unstable: the data do not determine it",
    "HIT_CONSTRAINT": "At the limit of its constraint",
    "UNDEFINED_ON_DS": "Not used for this data set",
}
ERRORS = {"INVALID_DATA_POISSON": "Poisson regression needs counts: every Y must be a whole number, zero or more"}
WARNINGS = {
    "INCOMPLETE_CI": "some confidence limits could not be found",
    "UNSTABLE_PARAMETERS": "the data do not determine every parameter",
    "RUNS_TEST_EQUAL_X": "the runs test needs a single point at each X",
    "UNKNOWNS_SKIPED": "some unknowns could not be read off the curve",
}
ASKED = {"r2": "r2", "r2Weighted": "r2", "adjR2": "adjR2", "adjR2Weighted": "adjR2", "ss": "lfv", "ssWeighted": "lfv",
         "syx": "syx", "rmse": "rmse", "aicc": "aicc"}  # shown unless the analysis says not to


def arrange(content: dict, params: dict | None) -> dict:
    """The results as the report shows them (the stored ones stay as they are)."""
    eq = ((params or {}).get("model") or {}).get("equation") if isinstance(params, dict) else None
    status = content.get("status")
    if not isinstance(eq, dict) or not isinstance(status, dict):
        return content
    out = dict(content)
    out["status"] = {**status, "warning": [WARNINGS.get(w, w) for w in status.get("warning") or []]}
    if status.get("error") == "INVALID_EQUATION":
        out["status"]["error"] = _wrong(params) or "Invalid equation"
    elif status.get("error") in ERRORS:
        out["status"]["error"] = ERRORS[status["error"]]
    models = content.get("models")
    if not isinstance(models, dict):
        return out
    diag = params.get("diagnostics") or {}
    separate = (params.get("confidence") or {}).get("ciOutputFormat") == "SEPARATE"
    titles = _titles(content)
    better = content.get("_better") or {}
    shown: dict = {}
    for key, m in models.items():
        v, ident = m.get("value"), m.get("id") or {}
        if not isinstance(v, dict):
            return content
        if "col" in ident:
            shown[key] = {"id": ident, "value": {**_better(better.get(key)), **_model(v, None, diag, separate)}}
            continue
        sets = {i for p in (v.get("parameters") or {}).values() for i in _layers(p) or {} if i is not None} | set(titles)
        for d in sorted(sets):
            shown[f"{key} {d}"] = {"id": {"col": {"title": titles.get(d, f"Data set {d + 1}")}, **ident},
                                   "value": _model(v, d, diag, separate)}
        shown[key] = {"id": {"col": {"title": "All together"}, **ident}, "value": _together(v, diag)}
    out["models"] = shown
    return out


def _wrong(params: dict) -> str | None:
    model, other = params.get("model") or {}, params.get("modelComparison") or {}
    at = sorted({((e.get("dataSet") or {}).get("col") or {}).get("idx") or 0
                 for own in (model.get("initialValues") or {}).values() for e in own or []}) or [0]
    second = other.get("modelToCompare") if other.get("type", "NO_COMPARISON") != "NO_COMPARISON" else None
    for m in (model, second):
        found = problem(m["equation"], at) if m and m.get("equation") else None
        if found:
            return f"Invalid equation: {found}"
    return None


def _titles(content: dict) -> dict[int, str]:
    out = {}
    for e in (content.get("dataSummary") or {}).values():
        col = (e.get("id") or {}).get("col") if isinstance(e, dict) and isinstance(e.get("id"), dict) else None
        if isinstance(col, dict) and isinstance(col.get("idx"), int):
            out[col["idx"]] = col.get("title") or f"Data set {col['idx'] + 1}"
    return out


def _layers(x) -> dict | None:
    """{data set (None: all of them): value} of a value given per data set; None: it is not."""
    if not isinstance(x, dict) or not x:
        return None
    if all(isinstance(e, dict) and "id" in e and "value" in e for e in x.values()):
        return {((e["id"] if isinstance(e["id"], dict) else {}).get("col") or {}).get("idx"): e["value"] for e in x.values()}
    if all(k in ("shared", "global") or str(k).isdigit() for k in x):
        return {int(k) if str(k).isdigit() else None: v for k, v in x.items()}
    return None


def _of(x, d: int | None):
    """What a value is for data set d (None: the only one)."""
    own = _layers(x)
    if own is None:
        return x
    return own.get(d, own.get(None)) if d is not None or None in own else next(iter(own.values()))


def _note(status, texts: dict) -> dict:
    return {} if status in (None, "COMPLETED", "REGULAR", "VALID") else {Name("Note"): texts.get(status, status)}


def _better(found: dict | None) -> dict:
    """The note on a two-phase fit when a much better one exists (nonlinear.second_look)."""
    if not found:
        return {}
    at = ", ".join(f"{n} = {v:.3g}" for n, v in found.items() if n != "ss")
    return {Name("Better fit"): f"Other values fit these data better (sum of squares {found['ss']:.0%} lower): "
                                f"give {at} as initial values and fit again"}


def _model(v: dict, d: int | None, diag: dict, separate: bool) -> dict:
    out = {**_note(v.get("status"), STATUS)}
    for k, x in v.items():
        if k in ("status", "equationTex") or k.startswith("_"):
            continue
        if k == "parameters":
            out[k] = {Name(n): _parameter(_of(p, d), separate) for n, p in x.items() if isinstance(_of(p, d), dict)}
        elif k == "covariance":
            if diag.get("parCovariance", True):
                out[k] = {Name(a): {Name(b): _of(y, d) for b, y in row.items() if _of(y, d) is not None}
                          for a, row in x.items()}
        elif k == "goodnessOfFit":
            out[k] = _quality(x, d, diag)
        elif d is None or k in ("equation", "modelDescription"):
            out[k] = _of(x, d) if k == "equation" else x
    return out


def _quality(x: dict, d: int | None, diag: dict) -> dict:
    """The goodness of fit of one data set; of several fitted together, only what each has of its own."""
    asked = {k: y for k, y in x.items() if diag.get(ASKED.get(k, ""), True)}
    if d is None:
        return {k: _of(y, None) for k, y in asked.items()}
    return {k: _layers(y)[d] for k, y in asked.items() if d in (_layers(y) or {})}


def _together(v: dict, diag: dict) -> dict:
    """What the data sets fitted together have in common: the goodness of the whole fit and its tests."""
    own = ("status", "equationTex", "equation", "modelDescription", "parameters", "covariance")
    out = {k: x for k, x in v.items() if k not in own and not k.startswith("_")}
    if "goodnessOfFit" in out:
        out["goodnessOfFit"] = _quality(v["goodnessOfFit"], None, diag)
    return out


def _parameter(p: dict, separate: bool) -> dict:
    out = {**_note(p.get("status"), PARAMETER)}
    for k, x in p.items():
        if k in ("status", "dsList"):
            continue
        if k == "ci" and isinstance(x, dict):
            level = f"{x['level']:g}% " if isinstance(x.get("level"), (int, float)) else ""
            if x.get("lower") == x.get("upper") == "undefined":
                out[Name(f"{level}CI")] = "undefined"
            elif separate:
                out[Name(f"{level}CI, lower limit")] = x.get("lower")
                out[Name(f"{level}CI, upper limit")] = x.get("upper")
            else:
                out[k] = x
        else:
            out[k] = x
    return out
