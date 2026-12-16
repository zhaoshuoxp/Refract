"""Shared synthetic builders and assertion helpers for the audit suite.

Everything here is synthetic: no corpus file, no bundled sample, no absolute
path. The tools in tools/audit import this module as ``tests.audit.support``;
the tests import it relatively.
"""

from __future__ import annotations

import copy
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from refract import reproduce as rp
from refract.formats import bundle
from refract.formats.zipio import ZipArchive
from refract.model import templates
from refract.model.document import DataSet, DataTable
from refract.render.qt import ensure_app
from refract.stats import catalog, inputs

ROOT = Path(__file__).resolve().parents[2]
AUDIT_DIR = Path(__file__).resolve().parent
DEFAULT_SEED = 20261215  # the audit's fixed seed; scheduled runs rotate REFRACT_AUDIT_SEED


def audit_seed() -> int:
    """The rotating seed of the randomized layer (REFRACT_AUDIT_SEED, default fixed)."""
    return int(os.environ.get("REFRACT_AUDIT_SEED", DEFAULT_SEED))


def results_dir() -> Path:
    """Where the runner and failing randomized tests write their files
    (REFRACT_AUDIT_RESULTS, default build/audit/ under the repository, git-ignored)."""
    path = Path(os.environ.get("REFRACT_AUDIT_RESULTS") or ROOT / "build" / "audit")
    path.mkdir(parents=True, exist_ok=True)
    return path


__all__ = ["DataSet", "DataTable", "ZipArchive", "bundle", "catalog", "ensure_app", "inputs"]


# ----------------------------------------------------------------- tables and runs
def table(*columns, x=None, kind="column"):
    """A one-subcolumn table: one data set per column (A, B, ...); None is a blank cell."""

    def dataset(i, values):
        return DataSet(chr(65 + i), [["" if v is None else str(v) for v in values]])

    datasets = [dataset(i, values) for i, values in enumerate(columns)]
    return DataTable(
        "Audit",
        kind if x is None else "xy",
        "y_single",
        datasets,
        len(columns[0]),
        x=DataSet("X", [list(map(str, x))], role="X") if x is not None else None,
    )


def run(t, key, sets=None, **opts):
    """Build the catalog entry's parameters from dialog options and run it on table t."""
    choice = catalog.by_key(key)
    return inputs.run(choice.analysis_class, catalog.build(choice, opts, t, sets), t, sets)


def configured(t, key, fn, sets=None):
    """Run an entry after fn edits its built parameters (options outside the dialog)."""
    c = catalog.by_key(key)
    p = catalog.build(c, {}, t, sets)
    fn(p)
    return inputs.run(c.analysis_class, p, t, sets)


def multivar():
    """The four-variable table of the H01/H02 column-identity cases."""
    return table([0, 0, 0, 0], [5, 8, 7, 6], [1, 1, 2, 2], [100, 200, 300, 400], kind="multivariable")


def stored_file(path: Path, document_cls):
    """Save a one-column project whose results are stored in the file; return the analysis uid."""
    d = document_cls.new()
    t = d.add_table(table([1, 2, 3]), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("column_stats"), {})
    d.save(str(path))
    arc = ZipArchive.from_bytes(path.read_bytes())
    bundle.put_json(arc, f"analyses/{a.uid}/results.json", {"@class": "AnalysisResults", "content": d.results(a)})
    path.write_bytes(arc.to_bytes())
    return a.uid


# ----------------------------------------------------------------- the entry matrix
@dataclass(frozen=True)
class MatrixRow:
    """One explicit matrix row per catalog entry: the table kind and dialog options of its
    representative synthetic case. A catalog entry without a row fails layer 1."""

    kind: str
    opts: dict = field(default_factory=dict)
    sets: tuple[int, ...] | None = None


MATRIX: dict[str, MatrixRow] = {
    "column_stats": MatrixRow("column"),
    "t_test": MatrixRow("column"),
    "one_way": MatrixRow("column"),
    "one_sample": MatrixRow("column"),
    "normality": MatrixRow("column"),
    "frequency": MatrixRow("column"),
    "outliers": MatrixRow("column"),
    "bland_altman": MatrixRow("column"),
    "roc": MatrixRow("column"),
    "corr_matrix": MatrixRow("column"),
    "observed_expected": MatrixRow("column", {"expected": "25,25,25,25"}),
    "p_values": MatrixRow("column"),
    "three_way": MatrixRow("grouped"),
    "two_way": MatrixRow("grouped"),
    "multiple_t": MatrixRow("grouped"),
    "linear": MatrixRow("xy"),
    "correlation": MatrixRow("xy"),
    "nonlinear": MatrixRow("xy", {"equation": "line"}),
    "interpolate": MatrixRow("xy"),
    "spline": MatrixRow("xy"),
    "deming": MatrixRow("xy"),
    "smooth": MatrixRow("xy"),
    "auc": MatrixRow("xy"),
    "logistic": MatrixRow("xy"),
    "nested_t": MatrixRow("nested"),
    "nested_one_way": MatrixRow("nested"),
    "select": MatrixRow("multivariable", {"defs": "A, log(C)"}),
    "extract": MatrixRow("multivariable", {"fmt": "COLUMN", "y": 3, "rows": 4}),
    "mv_corr": MatrixRow("multivariable"),
    "mv_linear": MatrixRow("multivariable", {"y": 3}, (0, 2, 3)),
    "mv_logistic": MatrixRow("multivariable", {"y": 1}, (1, 2, 3)),
    "cox": MatrixRow("multivariable", {"time": 0, "event": 1}, (0, 1, 2)),
    "pca": MatrixRow("multivariable", {"method": "SPECIFIC_NUMBER", "components": 2}),
    "mv_desc": MatrixRow("multivariable"),
    "mv_t": MatrixRow("multivariable", {"design": "PAIRED_T_TEST", "y": 3, "factor": 4, "subject": 5}),
    "mv_nonlinear": MatrixRow("multivariable", {"x": 2, "y": 3, "factor": 4, "equation": "line"}),
    "mv_survival": MatrixRow("multivariable", {"x": 0, "y": 1, "factor": 4}),
    "hclust": MatrixRow("multivariable", {"clusters": 2}),
    "kmeans": MatrixRow("multivariable", {"min": 2, "max": 3}),
    "nway": MatrixRow("multivariable", {"y": 3}, (3, 4, 6)),
    "transform": MatrixRow("column"),
    "normalize": MatrixRow("column"),
    "baseline": MatrixRow("xy"),
    "row_stats": MatrixRow("column"),
    "transpose": MatrixRow("xy"),
    "fraction": MatrixRow("column"),
    "prune": MatrixRow("xy"),
    "survival": MatrixRow("survival"),
    "contingency": MatrixRow("contingency"),
}


def catalog_keys() -> list[str]:
    """The live catalog, in catalog order (duplicates kept so layer 1 can see them)."""
    return [c.key for _, choices in catalog.CATALOG for c in choices]


def matrix_keys() -> list[str]:
    """Every key the matrix must cover: the live catalog plus any stale matrix row."""
    keys = catalog_keys()
    return list(dict.fromkeys(keys + [k for k in MATRIX if k not in keys]))


class MissingMatrixRow(AssertionError):
    pass


def _multivariable_table():
    return table(
        [3, 5, 8, 2, 9, 4, 7, 6, 11, 10, 12, 13],
        [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1],
        [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 2, 3],
        [2.1, 4, 3.6, 1.8, 4.4, 3.1, 2.2, 3.9, 4.2, 4.6, 4.7, 4.3],
        list("FM" * 6),
        [f"s{i // 2}" for i in range(12)],
        list("XXYY" * 3),
        kind="multivariable",
    )


def case(key: str):
    """The matrix case of one catalog entry: (choice, table, sets, opts). Fresh objects per call."""
    if key not in MATRIX:
        raise MissingMatrixRow(f"catalog entry {key!r} has no row in tests/audit/support.py MATRIX")
    keys = catalog_keys()
    if key not in keys:
        raise MissingMatrixRow(f"MATRIX row {key!r} is not in the live catalog (stale row)")
    row = MATRIX[key]
    c = catalog.by_key(key)
    if row.kind not in c.kinds:
        raise MissingMatrixRow(f"MATRIX row {key!r}: kind {row.kind!r} not accepted ({sorted(c.kinds)})")
    t = templates.make(row.kind, "Test", sample=True)
    if key == "p_values":
        t = table([0.1, 0.02, 0.04, 0.5])
    if key == "observed_expected":
        t = table([12, 14, 11, 17])
    if key == "logistic":
        t = table([0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0], x=range(12))
    if key == "three_way":
        for d in copy.deepcopy(t.datasets):
            d.title += " II"
            d.subcolumns = [[str(float(v) * 1.1 + idx) for v in col] for idx, col in enumerate(d.subcolumns)]
            t.datasets.append(d)
    if key == "nested_one_way" and len(t.datasets) < c.min_sets:
        # the nested sample has two groups; a one-way nested ANOVA needs three (dialog minimum)
        third = copy.deepcopy(t.datasets[-1])
        third.title += " II"
        third.subcolumns = [[str(round(float(v) * 0.9 + 0.4 * idx, 6)) for v in col] for idx, col in enumerate(third.subcolumns)]
        t.datasets.append(third)
    sets = list(row.sets) if row.sets is not None else None
    if row.kind == "multivariable":
        t = _multivariable_table()
    if c.max_sets and len(t.datasets) > c.max_sets and sets is None:
        sets = list(range(c.max_sets))
    return c, t, sets, dict(row.opts)


def cases():
    """Every matrix case, in catalog order."""
    for key in catalog_keys():
        yield case(key)


# ----------------------------------------------------------------- comparisons
def normalize(x):
    """Drop uids (they differ between a document and its reopened copy)."""
    if isinstance(x, dict):
        return {k: normalize(v) for k, v in x.items() if k != "uid"}
    if isinstance(x, list):
        return list(map(normalize, x))
    return x


def same(v, w):
    """Two results trees agree to 10 significant digits (refract.reproduce's comparison)."""
    status, desc = rp.compare_results(rp.canonical(v), rp.canonical(w), digits=10)
    assert status != "different", desc


def assert_p_close(actual, expected, rel=1e-9, abs_floor=0.0):
    """A P value against its reference without accepting zero for a tiny P: the relative
    tolerance applies down to the smallest positive double, and a positive reference must not be
    reported as 0 (or as anything outside [0, 1])."""
    assert isinstance(actual, (int, float)) and not isinstance(actual, bool), actual
    assert math.isfinite(actual) and 0.0 <= actual <= 1.0, actual
    if expected > 0:
        assert actual > 0, f"P reported as 0, reference {expected!r}"
    assert actual == _approx(expected, rel, abs_floor), (actual, expected)


def _approx(expected, rel, abs_floor):
    import pytest

    return pytest.approx(expected, rel=rel, abs=abs_floor)


# ----------------------------------------------------------------- outcome classes
VALID_STATUSES = {"VALID", "COMPLETED"}
# A ValueError with one of these messages is an arithmetic accident, not a domain refusal.
GENERIC_MESSAGES = re.compile(
    r"math domain error|singular matrix|division by zero|divide by zero|float division|"
    r"invalid value encountered|overflow|underflow|not positive definite|"
    r"could not convert string to float|operands could not be broadcast|zero-size array|"
    r"array must not contain infs or nans|cannot convert float nan|out of bounds|"
    r"empty sequence|empty slice|SVD did not converge|too many values to unpack|"
    r"not enough values to unpack|setting an array element with a sequence",
    re.IGNORECASE,
)


def is_domain_refusal(exc: BaseException) -> bool:
    """An explicit, user-facing rejection: a ValueError/NotImplementedError raised by Refract with a
    meaningful message. LinAlgError (a ValueError subclass), arithmetic messages such as 'math
    domain error' and empty messages are crashes."""
    if isinstance(exc, np.linalg.LinAlgError):
        return False
    if not isinstance(exc, (ValueError, NotImplementedError)):
        return False
    msg = str(exc).strip()
    return bool(msg) and not GENERIC_MESSAGES.search(msg)


def _status_of(d: dict, inherited: str | None) -> str | None:
    s = d.get("status")
    if isinstance(s, str):
        return s
    if isinstance(s, dict) and isinstance(s.get("error"), str):
        return s["error"]
    return inherited


def nonfinite_in_valid(results, path: str = "", status: str | None = "VALID") -> list[str]:
    """Paths of NaN/inf numbers that sit under a VALID (or COMPLETED) status: a silent invalid value.
    Numbers under an explicit non-valid status, and the strings Prism uses for undefined values
    ("undefined", "+inf"), are not reported."""
    out: list[str] = []
    if isinstance(results, dict):
        status = _status_of(results, status)
        for k, v in results.items():
            if str(k).startswith("_") and k not in ("_tables",):
                continue
            out += nonfinite_in_valid(v, f"{path}/{k}", status)
    elif isinstance(results, (list, tuple)):
        for i, v in enumerate(results):
            out += nonfinite_in_valid(v, f"{path}[{i}]", status)
    elif isinstance(results, (float, np.floating)) and not math.isfinite(results) and status in VALID_STATUSES:
        out.append(path)
    return out


def p_out_of_range(results, path: str = "", status: str | None = "VALID") -> list[str]:
    """Paths of P values outside [0, 1] under a valid status."""
    out: list[str] = []
    if isinstance(results, dict):
        status = _status_of(results, status)
        for k, w in results.items():
            p = f"{path}/{k}"
            if "pvalue" in str(k).lower() and isinstance(w, dict):
                v = w.get("value")
                if isinstance(v, (int, float)) and not isinstance(v, bool) and not 0 <= v <= 1 \
                        and _status_of(w, status) in VALID_STATUSES:
                    out.append(p)
            out += p_out_of_range(w, p, status)
    elif isinstance(results, list):
        for i, w in enumerate(results):
            out += p_out_of_range(w, f"{path}[{i}]", status)
    return out


def top_status(results) -> str:
    if not isinstance(results, dict):
        return "-"
    if isinstance(results.get("error"), str):
        return "ERROR"
    return _status_of(results, None) or "-"


def is_empty(results) -> bool:
    """No output at all: nothing but a status (or not a dict)."""
    if not isinstance(results, dict):
        return True
    return not [k for k in results if k not in ("status", "_notes")]


def has_unavailable(results, status: str | None = "VALID") -> bool:
    """A defined unavailable field: a non-valid nested status, or an 'undefined' value."""
    if isinstance(results, dict):
        s = _status_of(results, None)
        if s is not None and s not in VALID_STATUSES:
            return True
        return any(has_unavailable(v) for k, v in results.items() if k not in ("status",))
    if isinstance(results, list):
        return any(has_unavailable(v) for v in results)
    return results == "undefined"


def assert_handled(fn, *args, **kwargs):
    """Call fn and accept only a handled outcome: (a) a result whose VALID parts hold no NaN/inf,
    no P outside [0, 1] and which is not empty, or (b) a domain refusal (see is_domain_refusal).
    Returns the result, or None for a refusal. Any other exception, a LinAlgError or a generic
    arithmetic ValueError fails the test (they are crashes, not diagnostics)."""
    try:
        out = fn(*args, **kwargs)
    except Exception as exc:
        if is_domain_refusal(exc):
            return None
        raise AssertionError(f"crash, not a domain diagnostic: {type(exc).__name__}: {exc}") from exc
    assert_clean(out)
    return out


def assert_clean(out):
    # an analysis-level status that is not VALID (Prism's INVALID_DATA, NOT_ENOUGH_DATA, ...) is an
    # explicit outcome even with no other field: that is how Prism stores an analysis it cannot compute
    explicit = isinstance(out, dict) and top_status(out) not in VALID_STATUSES | {"-", "ERROR"}
    assert explicit or not is_empty(out), f"empty result: {out!r}"
    bad = nonfinite_in_valid(out)
    assert not bad, f"NaN/inf inside VALID output at {bad[:5]}"
    bad = p_out_of_range(out)
    assert not bad, f"P outside [0, 1] inside VALID output at {bad[:5]}"


def classify(fn, *args, **kwargs) -> dict:
    """Outcome class of one run, for the boundary layer: valid / unavailable / rejected, or one of
    the defects crash / nonfinite / p_range / empty. Python warnings raised during the run are
    recorded (sorted, de-duplicated, category and message with numbers masked)."""
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            out = fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - classified
            cls = "rejected" if is_domain_refusal(exc) else "crash"
            detail = f"{type(exc).__name__}: {exc}"[:200]
            return {"outcome": cls, "status": "-", "detail": detail, "warnings": _warnings(caught)}
    if top_status(out) not in VALID_STATUSES | {"-"}:
        cls, detail = "unavailable", ""  # an explicit non-valid status: a defined rejection
    elif is_empty(out):
        cls, detail = "empty", ""
    elif bad := nonfinite_in_valid(out):
        cls, detail = "nonfinite", ";".join(bad[:3])
    elif bad := p_out_of_range(out):
        cls, detail = "p_range", ";".join(bad[:3])
    elif has_unavailable(out):
        cls, detail = "unavailable", ""
    else:
        cls, detail = "valid", ""
    return {"outcome": cls, "status": top_status(out), "detail": detail, "warnings": _warnings(caught)}


DEFECTS = {"crash", "nonfinite", "p_range", "empty"}


def _warnings(caught) -> list[str]:
    return sorted({f"{w.category.__name__}: {re.sub(r"-?\d+(\.\d+)?([eE][+-]?\d+)?", "#", str(w.message))[:80]}" for w in caught})


# ----------------------------------------------------------------- independent references
def logrank_two(t1, e1, t2, e2):
    """Two-group log-rank chi-square computed by hand: sum over event times of O - E for group 1
    and its hypergeometric variance."""
    t = np.r_[t1, t2].astype(float)
    e = np.r_[e1, e2].astype(int)
    g = np.r_[np.zeros(len(t1)), np.ones(len(t2))]
    oe = var = 0.0
    for u in np.unique(t[e == 1]):
        at = t >= u
        n, n1 = at.sum(), (at & (g == 0)).sum()
        d = ((t == u) & (e == 1)).sum()
        d1 = ((t == u) & (e == 1) & (g == 0)).sum()
        oe += d1 - n1 * d / n
        if n > 1:
            var += d * (n - d) / (n - 1) * (n1 / n) * (1 - n1 / n)
    return oe * oe / var if var > 0 else math.nan


def holm_sidak(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj, running = [0.0] * m, 0.0
    for k, i in enumerate(order):
        running = max(running, 1 - (1 - ps[i]) ** (m - k))
        adj[i] = min(running, 1.0)
    return adj


def rm_by_columns_simple_effects(t) -> list[tuple[float, float, float, float]]:
    """Independent reference for the within-row comparisons of a two-way ANOVA with repeated measures
    by columns and two repeated levels: (difference, SE, df, P) per row from the pooled residual MS of
    the within-subject stratum, y[r, c, s] - mean[r, s] - mean[r, c] + mean[r], df = (C - 1)(R S - R).
    Prism 11.1 uses this pooled MS for every row, degenerate or not (probe set h, tw_rm_ident_row and
    tw_rm_two_levels, docs/experiments.md E-audit6); a per-row paired t test is not its convention."""
    y = np.array([[[float(col[r]) for col in d.subcolumns] for d in t.datasets] for r in range(t.n_rows)])
    n_rows, n_cols, n_subj = y.shape
    e = y - y.mean(axis=1, keepdims=True) - y.mean(axis=2, keepdims=True) + y.mean(axis=(1, 2), keepdims=True)
    df = (n_cols - 1) * (n_rows * n_subj - n_rows)
    ms = float((e ** 2).sum() / df)
    se = math.sqrt(2 * ms / n_subj)
    out = []
    for r in range(n_rows):
        d = float(y[r, 0].mean() - y[r, 1].mean())
        out.append((d, se, float(df), float(2 * stats.t.sf(abs(d) / se, df)) if se > 0 else math.nan))
    return out


def level(ident):
    """The group a comparison id names: a column title, or a multiple-variables factor level."""
    if "col" in ident:
        return ident["col"]["title"]
    return ident["var"]["factorList"][0]["value"]


# ----------------------------------------------------------------- shift stress (layer 4, H12/H13)
def evaluate(y, shift):
    """P values of the eight shift-sensitive methods on a 3x10 matrix (H12); null shifted too."""
    from refract.stats import (
        multiple_t,
        normality,
        one_sample,
        one_way,
        two_way,
        xy_basic,
    )

    a, b, _ = y
    yield (
        "one_sample",
        one_sample.t_test(a, shift)["tTestModel"]["tTest"].get("pValue", {}).get("value", float("nan")),
    )
    p = multiple_t.unpaired_equal_sd(a, b, 1)["p"]
    yield "multiple_t", p if p is not None else float("nan")
    yield "pearson", xy_basic.pearson(a, b)["pValue"]["value"]
    tests = one_way.brown_forsythe_welch(y)["brownForsytheAnovaModel"]
    yield "bf", tests["anovaBrownForsytheTest"]["pValue"]["value"]
    yield "welch", tests["anovaWelchTest"]["pValue"]["value"]
    fit = two_way.ordinary(y.reshape(3, 2, -1).tolist())["ordinaryAnovaModel"]["anovaTable"]
    yield "two_way", fit["rowFactor"]["fTest"]["pValue"]["value"]
    yield "ad", normality.anderson_darling(a, 0.05)["pValue"]["value"]
    yield "ks", normality.kolmogorov_smirnov(a, 0.05)["pValue"]["value"]


STRESS_METHODS = ("one_sample", "multiple_t", "pearson", "bf", "welch", "two_way", "ad", "ks")


def rem(y, shift):
    """Mixed-model (REML) P of an incomplete repeated design: y/64 + shift, one cell blank (H13)."""
    from refract.stats import mixed

    g = (np.asarray(y) / 64 + shift).tolist()
    g[1][2] = None
    return mixed.one_way_mixed(g)["repeatedMeasuresRemlAnovaModel"]["fixedEffects"]["colFactor"]["fTest"][
        "pValue"
    ]["value"]


# ----------------------------------------------------------------- counterexamples (layer 3)
_RECORDED: dict[str, Any] = {}


def record(nodeid: str, **data):
    """Remember the synthetic input of the current example; written out if the test fails."""
    _RECORDED[nodeid] = {"seed": audit_seed(), **{k: _jsonable(v) for k, v in data.items()}}


def recorded(nodeid: str):
    return _RECORDED.pop(nodeid, None)


def _jsonable(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


def write_counterexample(nodeid: str, data: dict) -> Path:
    folder = results_dir() / "counterexamples"
    folder.mkdir(parents=True, exist_ok=True)
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", nodeid)[:150] + ".json"
    path = folder / name
    path.write_text(json.dumps({"test": nodeid, **data}, indent=1, default=str))
    return path


# ----------------------------------------------------------------- flattened results (layers 4, 7)
DECISION_KEYS = {"isSignificant", "isDiscovery", "isGaussian", "passedNormalityTest"}


def leaves(results, path: str = "") -> dict[str, Any]:
    """Scalar leaves of a results tree keyed by path: numbers, strings (statuses, 'undefined'),
    booleans (decisions) and warning lists (as sorted tuples). Identity wrappers ({id, value}) are
    keyed by their dict key; lists other than warnings are indexed; '_'-prefixed keys other than
    '_tables' and uids are skipped."""
    out: dict[str, Any] = {}
    if isinstance(results, dict):
        for k, v in results.items():
            k = str(k)
            if k in ("uid", "id") or (k.startswith("_") and k != "_tables"):
                continue
            p = f"{path}/{k}"
            if k == "warning" and isinstance(v, list):
                out[p] = tuple(sorted(map(str, v)))
            else:
                out.update(leaves(v, p))
    elif isinstance(results, (list, tuple)):
        for i, v in enumerate(results):
            out.update(leaves(v, f"{path}[{i}]"))
    elif isinstance(results, (bool, np.bool_)):
        out[path] = bool(results)
    elif isinstance(results, (int, float, np.integer, np.floating)):
        out[path] = float(results)
    elif isinstance(results, str) or results is None:
        out[path] = results
    return out


def compare_leaves(a: dict, b: dict, rel=1e-9, abs_=1e-12, scale: dict | None = None) -> list[str]:
    """Differences between two leaf maps: missing/added paths, changed strings or decisions, and
    numbers outside rel/abs tolerance (NaN equals NaN). scale maps a path suffix to a factor that b
    must equal a times."""
    diffs = []
    for p in sorted(set(a) | set(b)):
        if p not in a or p not in b:
            diffs.append(f"{p}: {'added' if p not in a else 'removed'}")
            continue
        x, y = a[p], b[p]
        if isinstance(x, float) and isinstance(y, float):
            f = next((s for suffix, s in (scale or {}).items() if p.endswith(suffix)), 1.0)
            x = x * f
            if math.isnan(x) and math.isnan(y):
                continue
            if not (x == y or abs(x - y) <= max(abs_, rel * max(abs(x), abs(y)))):
                diffs.append(f"{p}: {x!r} -> {y!r}")
        elif x != y:
            diffs.append(f"{p}: {x!r} -> {y!r}")
    return diffs


# ----------------------------------------------------------------- boundary inputs (layer 5)
BOUNDARY_CASES = (
    "missing",
    "blank_first",
    "blank_last",
    "one",
    "two",
    "zero",
    "constant",
    "decimal",
    "ties",
    "negative",
    "sparse",
    "exclude",
    "reverse",
    "blank_x",
    "equal_x",
    "reverse_x",
)


def boundary_table(t0, name: str):
    """One of the 16 alternate inputs of the boundary layer (was boundary.py), applied to a copy of
    a matrix table; None for an X-only variation of a table without X."""
    t = copy.deepcopy(t0)
    if name.endswith("_x") and not t.x:
        return None
    for i, d in enumerate(t.datasets):
        for j, col in enumerate(d.subcolumns):
            if name == "reverse":
                col.reverse()
            if name == "exclude":
                for r in range(0, len(col), 2):
                    d.cell_attributes.setdefault((j, r), set()).add("EXCLUDED")
            for r in range(len(col)):
                if (
                    name == "missing"
                    or (name == "blank_first" and i == 0)
                    or (name == "blank_last" and i == len(t.datasets) - 1)
                    or (name == "one" and r > 0)
                    or (name == "two" and r > 1)
                    or (name == "sparse" and (r + i) % 3 != 0)
                ):
                    col[r] = ""
                if name == "constant":
                    col[r] = str(i + 1)
                if name == "zero":
                    col[r] = "0"
                if name == "decimal":
                    col[r] = "0.1"
                if name == "ties":
                    col[r] = str(r % 2)
                if name == "negative":
                    col[r] = str(-r)
    if t.x:
        for x in t.x.subcolumns:
            if name in ("reverse", "reverse_x"):
                x.reverse()
            if name == "blank_x":
                x[:] = [""] * len(x)
            if name == "equal_x":
                x[:] = ["1"] * len(x)
    return t


def boundary_combinations():
    """(key, case name) for every catalog entry and applicable boundary case, in catalog order."""
    for key in catalog_keys():
        _, t0, _, _ = case(key)
        for name in BOUNDARY_CASES:
            if name.endswith("_x") and not t0.x:
                continue
            yield key, name


def boundary_outcome(key: str, name: str) -> dict:
    _, t0, sets, opts = case(key)
    t = boundary_table(t0, name)
    return classify(run, t, key, sets, **opts)
