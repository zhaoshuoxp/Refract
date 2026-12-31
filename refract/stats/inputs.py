"""Turn a data table into the inputs `engine.compute` takes, and recompute a
stored analysis from its own parameters and input data sets.

The shapes follow `engine.compute`: column analyses take one list of values
per data set; grouped and XY analyses one list of replicate subcolumns per
data set (with the X column or row titles alongside). Excluded values are
left out (None), as Prism does.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Any

from ..model.document import (
    LIMITS,
    REPLICATE_FORMATS,
    Analysis,
    DataSet,
    DataTable,
    Project,
    limits_of,
)
from . import engine
from .numeric import Entered, Summary, number_title

# analysis class -> how its data sets are passed
COLUMNS = {"COLUMN_STATISTICS", "T_TESTS_AND_NONPARAMETRIC", "ONE_WAY_ANOVA", "NORMALITY_TESTS",
           "ONE_SAMPLE_TESTS", "CONTINGENCY_TABLE", "SURVIVAL", "FREQUENCY_DISTRIBUTION", "IDENTIFY_OUTLIERS",
           "MULTIPLE_COMPARISONS"}
REPLICATES = {"TWO_WAY_ANOVA", "THREE_WAY_ANOVA", "MULTIPLE_TWO_SAMPLE_TESTS", "CORRELATION", "SIMPLE_LINEAR_REGRESSION",
              "NONLINEAR_REGRESSION", "INTERPOLATION", "DEMING_REGRESSION", "FIT_SPLINE_LOWESS"}
# their parameters name data sets by their index in the table (two of them): every data set is passed
WHOLE_TABLE = {"ROC_CURVE", "BLAND_ALTMAN", "CHI2"}
XY_MEANS = {"AREA_UNDER_CURVE", "SIMPLE_LOGISTIC_REGRESSION", "SMOOTH_CURVE"}  # X, and each Y data set (replicates averaged)
NESTED = {"NESTED_T_TEST", "ONE_WAY_NESTED_ANOVA"}  # per group (data set), its subcolumns
# Multiple-variables tables: one list per variable (numbers, or the text of a categorical one), every variable
VARIABLES = {"MULTIPLE_LINEAR_REGRESSION", "MULTIPLE_LOGISTIC_REGRESSION", "MULTIPLE_COX_REGRESSION", "PCA",
             "MULTI_FACTOR_ANOVA", "HIERARCHICAL_CLUSTERING", "K_MEANS_CLUSTERING",
             "DESCRIPTIVE_STATISTICS"}
# analyses whose output is a data table (refract.stats.transforms): the whole table, as a table dict
TABLE_OUT = {"NORMALIZE", "TRNSFORM", "REMOVE_BASELINE", "ROW_STATISTICS", "TRANSPOSE", "FRACTION_OF_TOTAL",
             "PRUNE_ROWS", "SELECT_TRANSFORM", "EXTRACT_REARRANGE"}
# ... of which these name the table's own variables whatever the selection: Select and Transform's
# letters (A, B, C... the table's variables in order) and Extract and Rearrange's variable references
TABLE_REFS = {"SELECT_TRANSFORM", "EXTRACT_REARRANGE"}
# whatever the analysis, what these parameters keep per data set goes by its place in the table
# (nonlinear.place: a fit's initial values, of its model and of the one it is compared with)
TABLE_KEYS = {"initialValues"}
NO_INPUT = {"PLOT_FUNCTION", "SIMULATE_COLUMN_DATA", "SIMULATE_CONTINGENCY_TABLE"}  # tables made from settings (simulate)
SUPPORTED = COLUMNS | REPLICATES | WHOLE_TABLE | XY_MEANS | NESTED | VARIABLES | TABLE_OUT
# column tables of entered mean, SD or SEM, and N: the parametric tests depend on these alone
SUMMARY_FORMATS = {"y_sd_n", "y_se_n"}
SUMMARY_OK = {"T_TESTS_AND_NONPARAMETRIC", "ONE_WAY_ANOVA"}
# grouped ones: each row's mean, SD and N is a cell of its own
SUMMARY_CELLS = {"TWO_WAY_ANOVA", "MULTIPLE_TWO_SAMPLE_TESTS"}
# ... and only these designs: paired, repeated-measures and rank tests need the values themselves
SUMMARY_DESIGNS = {"T_TESTS_AND_NONPARAMETRIC": ("UNPAIRED_T_TEST", "WELCH_T_TEST"),
                   "ONE_WAY_ANOVA": ("ORDINARY_ANOVA", "BROWN_FORSYTHE_ANOVA"),
                   "TWO_WAY_ANOVA": ("ORDINARY_ANOVA",),
                   "MULTIPLE_TWO_SAMPLE_TESTS": ("MULTIPLE_UNPAIRED_TWO_SAMPLE_EQUAL_SD_TESTS",
                                                 "MULTIPLE_UNPAIRED_TWO_SAMPLE_UNEQUAL_SD_TESTS")}


@dataclass
class Inputs:
    columns: list
    titles: list[str]
    row_titles: list[str] | None = None
    x_values: list | None = None
    summary: bool = False  # the columns rebuilt from entered mean, SD and N
    row_means: bool = False  # several rows of entered means: each row's mean is one value (MEAN_VALUES_ANALYZED)


def _letters(i: int) -> str:
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _title(t: DataTable, i: int) -> str:
    return t.datasets[i].title or _letters(i)


def gather(analysis_class: str, t: DataTable, sets: list[int] | None = None) -> Inputs:
    """The inputs of `analysis_class` from data sets `sets` (indices into
    t.datasets; None = all) of table t."""
    if analysis_class not in SUPPORTED:
        raise NotImplementedError(f"{analysis_class} is not run from the user interface yet")
    sets = list(range(len(t.datasets))) if sets is None else list(sets)
    titles = [_title(t, i) for i in sets]
    n = t.subcolumns_per_dataset
    rows = t.n_rows

    def col(i: int, k: int) -> list:
        v = t.values(i, k)
        return (v + [None] * rows)[:rows]

    chosen = set(sets)
    if analysis_class in WHOLE_TABLE | VARIABLES:  # the parameters index the table's own data sets
        sets = list(range(len(t.datasets)))
        titles = [_title(t, i) for i in sets]
    if analysis_class in VARIABLES:
        if analysis_class == "DESCRIPTIVE_STATISTICS":
            # Prism describes the analysis' input variables only: the others are passed without values
            # (and left out), each keeping its colN index in the table
            columns = [_variable(t, i, rows) if i in chosen else [] for i in sets]
        else:
            columns = [_variable(t, i, rows) for i in sets]
        return Inputs(columns, titles)
    if analysis_class == "CORRELATION" and t.x is None:
        # a correlation matrix names data sets by their index in the table: every data set is passed,
        # those not analysed (and categorical variables) without values, and left out. Replicates are
        # averaged per row; of an entered mean with SD/SEM/N only the mean counts (Prism 11.1, E-audit5)
        ks = range(n) if t.data_format in REPLICATE_FORMATS else range(min(n, 1))
        columns = [[col(i, k) if i in chosen else [] for k in ks] for i in range(len(t.datasets))]
        return Inputs(columns, [_title(t, i) for i in range(len(t.datasets))])
    if analysis_class in NESTED:
        columns = [[_trim(col(i, k)) for k in range(len(t.datasets[i].subcolumns))] for i in sets]
        return Inputs(columns, titles)
    summary = analysis_class in SUMMARY_OK and t.data_format in SUMMARY_FORMATS
    filled = _summary_rows(t, sets) if summary else []
    row_means = False
    if analysis_class in XY_MEANS:
        # replicates: each row's mean; entered mean with SD/SEM/N (or error bars): the mean subcolumn only
        # (Prism 11.1, E-audit4: the AUC of means 1, 3, 1 with SD 1 and N 10 is 4)
        columns = [_row_means([col(i, k) for k in range(n)]) if t.data_format in REPLICATE_FORMATS else col(i, 0)
                   for i in sets]
    elif summary and len(filled) > 1:
        # several rows of entered means: each row's mean is one value, SD and N unused (Prism 11.1 probe,
        # 2026-12-15: a three-row grouped Mean/SD/N table gave a t test of the three means, df = 4)
        columns = [_trim(col(i, 0)) for i in sets]
        summary, row_means = False, True
    elif summary:  # one filled row (any row: Prism 11.1, E-audit4): entered mean, SD (or SEM) and N
        row = filled[0] if filled else 0
        # every group's stand-in values about the same value (the first entered mean): post tests that
        # take values compare the groups in one frame, without the baseline (numeric.Summary, H09)
        means = [v[row] for i in sets for v in [t.values(i, 0)] if len(v) > row and v[row] is not None]
        columns = [_from_summary(t, i, row, means[0] if means else 0.0) for i in sets]
    elif analysis_class in COLUMNS or analysis_class in WHOLE_TABLE:
        if n != 1 and t.data_format not in REPLICATE_FORMATS:
            raise NotImplementedError(f"{analysis_class} on a table with {n} subcolumns per data set")
        # an XY or grouped table's replicates: each row's mean, as Prism analyses them (E-kinds)
        columns = [col(i, 0) if n == 1 else _row_means([col(i, k) for k in range(n)]) for i in sets]
        if analysis_class != "SURVIVAL":  # rows past the last value do not exist for these
            columns = [_trim(c) for c in columns]
    elif t.data_format in REPLICATE_FORMATS:
        columns = [[col(i, k) for k in range(n)] for i in sets]
    elif analysis_class in SUMMARY_CELLS and t.data_format in SUMMARY_FORMATS and \
            any(v is not None for i in sets for v in col(i, 2)):
        columns, summary = _summary_cells(t, sets, rows), True
    elif analysis_class in ("NONLINEAR_REGRESSION", "INTERPOLATION"):
        columns = [_entered(t, i, rows) for i in sets]
    else:  # entered mean with SD/SEM/N...: the means, one value per row
        columns = [[col(i, 0)] for i in sets]
    row_titles = None
    if t.row_titles is not None:
        cells = t.row_titles.subcolumns[0] if t.row_titles.subcolumns else []
        row_titles = [(cells[r] if r < len(cells) else "") or f"Row {r + 1}" for r in range(rows)]
    x = t.x_values() if t.x is not None else None  # an excluded X: None (its row is left out)
    if x is not None:
        x = (x + [None] * rows)[:rows]
    return Inputs(columns, titles, row_titles, x, summary, row_means)


def _summary_rows(t: DataTable, sets: list[int]) -> list[int]:
    """The rows holding any entered mean, SD/SEM or N in data sets `sets`."""
    return sorted({r for i in sets for k in range(min(3, len(t.datasets[i].subcolumns)))
                   for r, v in enumerate(t.values(i, k)) if v is not None})


def _from_summary(t: DataTable, i: int, row: int = 0, frame: float = 0.0) -> list:
    """The entered mean, SD and N of `row` (SD from SEM x sqrt(N)) as a numeric.Summary: the t tests
    and the one-way ANOVA compute from these sufficient statistics exactly (E-stats8: Prism's t tests
    and one-way ANOVA of such tables; H09, E-audit6: SD 0.001 at a mean of 1e14 is kept), and its
    stand-in values are centred on `frame`.
    A blank mean, N, or (N > 1) SD/SEM: no data for this set. An explicit SD of 0 stays 0. A fractional N
    is rounded half up (2.4 -> 2, 2.5 -> 3, 0.4 -> no data); a negative SD counts as its magnitude, as
    the variance it squares to (Prism 11.1, E-audit5; summary_variance_unknown flags the F test)."""
    mean, err, n = (t.values(i, k) for k in range(3))
    m, e, k = (v[row] if len(v) > row else None for v in (mean, err, n))
    if m is None or k is None:
        return []
    k = math.floor(k + 0.5)
    if k < 1:
        return []
    if e is None and k > 1:
        return []
    sd = (e or 0.0) * (math.sqrt(k) if t.data_format == "y_se_n" else 1.0)
    return Summary(m, sd, k, frame)


def _summary_cells(t: DataTable, sets: list[int], rows: int) -> list[list[list]]:
    """Each data set's rows of entered mean, SD (or SEM) and N as replicates with those moments."""
    out = []
    for i in sets:
        cells = [_from_summary(t, i, r) for r in range(rows)]
        width = max((len(c) for c in cells), default=0) or 1
        out.append([[c[k] if k < len(c) else None for c in cells] for k in range(width)])
    return out


def summary_variance_unknown(t: DataTable, sets: list[int]) -> bool:
    """An entered SD or SEM below 0 in data sets `sets` of a Mean/SD(SEM)/N table."""
    return t.data_format in SUMMARY_FORMATS and any(
        v is not None and v < 0 for i in sets if len(t.datasets[i].subcolumns) > 1 for v in t.values(i, 1))


def _row_sds(t: DataTable, sets: list[int]) -> list[list]:
    """Each data set's SD per row: of its replicates (None below two values), or the entered SD, or
    SEM x sqrt(N); None where the table gives none."""
    rows = t.n_rows
    out = []
    for i in sets:
        subs = [(t.values(i, k) + [None] * rows)[:rows] for k in range(t.subcolumns_per_dataset)]
        if t.data_format in REPLICATE_FORMATS:
            sd = []
            for r in range(rows):
                v = [s[r] for s in subs if s[r] is not None and math.isfinite(s[r])]
                sd.append(statistics.stdev(v) if len(v) > 1 else None)
        elif t.data_format in ("y_sd_n", "y_sd"):
            sd = subs[1]
        elif t.data_format == "y_se_n":
            sd = [e * math.sqrt(n) if e is not None and n is not None and n > 0 else None
                  for e, n in zip(subs[1], subs[2], strict=True)]
        else:
            sd = [None] * rows
        out.append(sd)
    return out


def _entered(t: DataTable, i: int, rows: int) -> Entered:
    """Data set i's entered means with their SD and N for a curve fit (Prism 11.1, E-fit): the SD as
    entered, from SEM and N or from %CV and the mean; a table of means with SEM alone gives none."""
    subs = [(t.values(i, k) + [None] * rows)[:rows] for k in range(t.subcolumns_per_dataset)]
    n = subs[2] if t.data_format in ("y_sd_n", "y_se_n", "y_cv_n") and len(subs) > 2 else None
    sd = None
    if t.data_format in ("y_sd_n", "y_sd"):
        sd = subs[1]
    elif t.data_format == "y_se_n":
        sd = [e * math.sqrt(k if k is not None and k > 0 else 1) if e is not None else None
              for e, k in zip(subs[1], subs[2], strict=True)]
    elif t.data_format == "y_cv_n":
        sd = [abs(m) * e / 100 if e is not None and m is not None else None
              for m, e in zip(subs[0], subs[1], strict=True)]
    return Entered(subs[0], sd, n)


def _row_means(subs: list[list]) -> list:
    out = []
    for r in range(max((len(s) for s in subs), default=0)):
        v = [s[r] for s in subs if r < len(s) and s[r] is not None and math.isfinite(s[r])]
        out.append(sum(v) / len(v) if v else None)
    return out


def _variable(t: DataTable, i: int, rows: int) -> list:
    """A variable's values: numbers, or (a text variable) its trimmed texts; blanks None."""
    vals = (t.values(i, 0) + [None] * rows)[:rows]
    ds = t.datasets[i]
    texts = ((ds.subcolumns[0] if ds.subcolumns else []) + [""] * rows)[:rows]
    # an excluded cell is blank: it neither makes the variable categorical nor comes back as a level
    texts = ["" if ds.is_excluded(0, r) else c for r, c in enumerate(texts)]
    if any(v is None and str(c).strip() for v, c in zip(vals, texts, strict=True)):  # a categorical variable
        return [str(c).strip() or None for c in texts]
    return vals


def _trim(c: list) -> list:
    while c and c[-1] is None:
        c = c[:-1]
    return c


SUB_NAMES = {"y_sd_n": ["Mean", "SD", "N"], "y_sd": ["Mean", "SD"], "y_se": ["Mean", "SEM"],
             "y_se_n": ["Mean", "SEM", "N"], "y_cv_n": ["Mean", "%CV", "N"],
             "y_high_low": ["", "Upper", "Lower"], "y_plus_minus": ["", "+", "-"]}


def table_dict(t: DataTable, sets: list[int] | None = None) -> dict:
    """Table t (data sets `sets`, None: all) in refract.stats.transforms' form."""
    rows = t.n_rows
    sets = list(range(len(t.datasets))) if sets is None else list(sets)
    x = t.x_values() if t.x is not None else None
    titles = None
    if t.row_titles is not None:
        cells = t.row_titles.subcolumns[0] if t.row_titles.subcolumns else []
        titles = [(cells[r] if r < len(cells) else "") or "" for r in range(rows)]
    # entered mean with SD, SEM, %CV, N or limits: the means alone are values (the other subcolumns
    # are not replicates; Transform reads them: "entry", the table's format, and each set's "errors")
    means_only = t.data_format not in REPLICATE_FORMATS and t.subcolumns_per_dataset > 1
    out = {"title": t.title, "x": None if x is None else (list(x) + [None] * rows)[:rows], "rows": titles,
           "sets": [{"title": _title(t, i),
                     "subs": ([_variable(t, i, rows)] if t.kind == "multivariable" else  # numbers, or a text variable
                              [(t.values(i, k) + [None] * rows)[:rows]
                               for k in range(1 if means_only else len(t.datasets[i].subcolumns))])}
                    for i in sets]}
    if means_only and t.kind != "multivariable":
        out["entry"] = t.data_format
        for st, i in zip(out["sets"], sets, strict=True):
            st["errors"] = [(t.values(i, k) + [None] * rows)[:rows] for k in range(1, len(t.datasets[i].subcolumns))]
    return out


def table_results(out: dict) -> dict[str, Any]:
    """A table-making analysis's output as results: its table, shown as a result table."""
    names = SUB_NAMES.get(out.get("format", ""))
    cols, colvals = [], []
    if out.get("x") is not None:
        cols.append("X")
        colvals.append(list(out["x"]))
    for st in out["sets"]:
        for k, sub in enumerate(limits_of(st["subs"]) if out.get("format") == LIMITS else st["subs"]):
            label = st["title"] or "" if st["title"] is not None else ""
            if len(st["subs"]) > 1:
                extra = names[k] if names and k < len(names) else f"{k + 1}"
                label = f"{label} {extra}".strip() if extra else label
            cols.append(label)
            colvals.append(list(sub))
    n = max((len(c) for c in colvals), default=0)
    rows = [[(c[r] if r < len(c) else None) for c in colvals] for r in range(n)]
    rt = out.get("rows")
    return {"status": {"error": out.get("error", "VALID"), "warning": list(out.get("warning") or [])},
            "_tables": {"Result": {"columns": cols, "rows": rows,
                                   "row_titles": None if rt is None else [str(v or "") for v in rt][:n] +
                                   [""] * max(0, n - len(rt))}}}


def _fmt(v) -> str:
    return "" if v is None else (repr(float(v)) if isinstance(v, (int, float)) else str(v))


def mv_design(analysis_class: str, content: dict, t: DataTable) -> DataTable | None:
    """A t test, nonlinear fit or survival analysis of a Multiple-variables table
    (content.variableDesign: responseList, factorList, x, subject), as the table Prism
    analyses: a column table with a data set per level of the factor (a paired test: rows
    matched by subject), or an XY / survival table with X from the x variable and a data set
    per level holding its rows' responses. Levels in first-appearance order. None for any
    other analysis."""
    vd = content.get("variableDesign") if isinstance(content, dict) else None
    if t.kind != "multivariable" or not isinstance(vd, dict) or not vd.get("responseList"):
        return None

    def ix(ref):
        i = ((ref or {}).get("col") or {}).get("idx")
        return i if isinstance(i, int) and 0 <= i < len(t.datasets) else None

    rows = t.n_rows
    resp = ix(vd["responseList"][0])
    fac = ix((vd.get("factorList") or [None])[0])
    xv, subj = ix(vd.get("x")), ix(vd.get("subject"))
    if resp is None:
        return None
    paired = subj is not None and analysis_class == "T_TESTS_AND_NONPARAMETRIC" and \
        str(content.get("experimentalDesign", "")).startswith(("PAIRED", "RATIO_PAIRED", "WILCOXON"))
    roles = [("response", resp), ("factor", fac), ("X", xv)] + ([("subject", subj)] if paired else [])
    used = [(name, i) for name, i in roles if i is not None]
    for k, (name, i) in enumerate(used):  # one variable in two roles: no meaningful design
        twin = next((n for n, j in used[:k] if j == i), None)
        if twin is not None:
            raise ValueError(f"the {twin} and the {name} are the same variable ({t.datasets[i].title or i}): "
                             "choose a different variable for each")
    rv, fv = _variable(t, resp, rows), _variable(t, fac, rows) if fac is not None else ["" for _ in range(rows)]
    xs = _variable(t, xv, rows) if xv is not None else None
    keep = [r for r in range(rows) if rv[r] is not None and fv[r] is not None and (xs is None or xs[r] is not None)]
    levels = list(dict.fromkeys(fv[r] for r in keep))

    title = level_text
    meta = {"response": _var_ref(t, resp), "factor": _var_ref(t, fac) if fac is not None else None, "levels": levels}
    if analysis_class == "T_TESTS_AND_NONPARAMETRIC" or xv is None:
        if subj is not None and str(content.get("experimentalDesign", "")).startswith(("PAIRED", "RATIO_PAIRED",
                                                                                         "WILCOXON")):
            sv = _variable(t, subj, rows)
            subjects = list(dict.fromkeys(sv[r] for r in keep if sv[r] is not None))
            cells = {}
            for r in keep:  # one value per subject and level: a second would silently replace the first
                if sv[r] is None:
                    continue
                if (sv[r], fv[r]) in cells:
                    raise ValueError(f"Paired test: subject {title(sv[r])} has more than one value for "
                                     f"{title(fv[r])}; keep one row per subject and level")
                cells[(sv[r], fv[r])] = rv[r]
            sets = [DataSet(title(lv), [[_fmt(cells.get((s_, lv))) for s_ in subjects]]) for lv in levels]
            n = len(subjects)
        else:
            vals = {lv: [rv[r] for r in keep if fv[r] == lv] for lv in levels}
            n = max((len(v) for v in vals.values()), default=0)
            sets = [DataSet(title(lv), [[_fmt(v) for v in vals[lv]] + [""] * (n - len(vals[lv]))]) for lv in levels]
        out = DataTable(t.title, "column", "y_single", sets, n)
        out.mv_design = meta
        return out
    kind = "survival" if analysis_class == "SURVIVAL" else "xy"
    sets = [DataSet(title(lv), [[_fmt(rv[r]) if fv[r] == lv else "" for r in keep]]) for lv in levels]
    x = DataSet(t.datasets[xv].title, [[_fmt(xs[r]) for r in keep]], role="X")
    out = DataTable(t.title, kind, "y_single", sets, len(keep), x=x)
    out.mv_design = meta
    return out


def _var_ref(t: DataTable, i: int) -> dict:
    d = t.datasets[i]
    return {k: v for k, v in (("uid", d.uid), ("title", d.title or ""), ("idx", i)) if v is not None}


def level_text(level) -> str:
    """A level of a grouping variable as parameters and titles name it (Prism: always text)."""
    return level if isinstance(level, str) else number_title(level)


def _mv_refs(content, meta: dict):
    """Parameters naming a group by its level ({"var": ..., "value": level}, e.g. a post-test
    control) name the reshaped table's data set instead ({"col": {"idx": level index}})."""
    if isinstance(content, dict):
        v = content.get("var")
        if isinstance(v, dict) and v.get("factorList") and set(content) == {"var"}:
            level = v["factorList"][0].get("value")
            names = meta["levels"] if level in meta["levels"] else [level_text(x) for x in meta["levels"]]
            if level in names:
                return {"col": {"idx": names.index(level)}}
        return {k: _mv_refs(x, meta) for k, x in content.items()}
    if isinstance(content, list):
        return [_mv_refs(x, meta) for x in content]
    return content


def _mv_ids(out, meta: dict):
    """Prism names a group of a Multiple-variables analysis by the response and the factor's level
    ({"var": {"response", "factorList": [{"var", "value"}]}}) where a table's data set has {"col"}."""
    def var(j):
        v = {"response": meta["response"]}
        if meta["factor"] is not None and 0 <= j < len(meta["levels"]):
            v["factorList"] = [{"var": meta["factor"], "value": meta["levels"][j]}]
        return {"var": v}

    def fix(o):
        if isinstance(o, dict):
            o = {k: fix(v) for k, v in o.items()}
            ident = o.get("id")
            if isinstance(ident, dict) and isinstance(ident.get("col"), dict) and isinstance(ident["col"].get("idx"), int):
                o["id"] = {**var(ident["col"]["idx"]), **{k: v for k, v in ident.items() if k != "col"}}
            elif isinstance(ident, list):
                o["id"] = [var(x["col"]["idx"]) if isinstance(x, dict) and isinstance(x.get("col"), dict) else x
                           for x in ident]
            return o
        if isinstance(o, list):
            return [fix(v) for v in o]
        return o
    return fix(out)


def _real_discoveries(out, content: dict) -> None:
    """A one-way ANOVA's FDR comparisons: Prism stores each q value's level divided by 100 and its
    isDiscovery against that (the engine reproduces the stored results), yet counts the discoveries
    at the real level Q. What is shown follows the count: level Q, and a discovery when q <= Q."""
    mcp = (((content.get("postTests") or {}).get("pairwiseTests") or {}).get("multipleComparisons") or {})
    if mcp.get("type") != "FDR":
        return
    q_level = ((mcp.get("fdr") or {}).get("options") or {}).get("discoveryLevel", 0.05)

    def walk(o):
        if isinstance(o, dict):
            qv = o.get("qValue")
            if isinstance(qv, dict) and isinstance(qv.get("value"), (int, float)) and "isDiscovery" in qv:
                qv["level"], qv["isDiscovery"] = q_level, bool(qv["value"] <= q_level)
            for v in o.values():
                walk(v)

    walk(out)


NO_SETS = ("the data sets this analysis was set up for have been deleted: analyze the table again and choose "
           "the data sets to analyze")


def refs_by_table(analysis_class: str, content: dict, t: DataTable, sets: list[int] | None) -> bool:
    """Whether the data-set references in the parameters count the table's data sets, not the analysed
    ones `sets` (None: all, where both are the same). Those under TABLE_KEYS always count the table's."""
    return (sets is None or analysis_class in WHOLE_TABLE | VARIABLES | TABLE_REFS or "variableDesign" in content
            or (analysis_class == "CORRELATION" and t.x is None))


def ref_in_use(key: str | None, design: str | None, axis: str = "col", means: str | None = None) -> bool:
    """Whether a reference to a data set or row under `key` matters to the analysis: a pairwise design's
    control only when comparing with a control, its chosen pairs only when comparing chosen pairs
    (design: the enclosing pairwiseDesign's type; None: not inside one), and of a two-way ANOVA's cell
    only its data set (axis "col") or its row ("row") when it compares columns or rows (means: its
    meansDesignType). Every other reference names data the analysis reads."""
    if str(means).startswith(("COMPARE_COLUMNS", "COMPARE_CELLS_BY_COLUMNS")) and axis == "row" or \
            str(means).startswith(("COMPARE_ROWS", "COMPARE_CELLS_BY_ROWS")) and axis == "col":
        return False
    if not isinstance(design, str):
        return True
    if key == "controlID":
        return "CONTROL" in design
    if key in ("selectedPairIDList", "selectedPairID"):
        return design.startswith("SELECTED")
    return True


def pair_design(key: str | None, o: dict, design: tuple = (None, None)) -> tuple:
    """(design, means) of ref_in_use for what is under `o`: from a pairwiseDesign, or the pairwiseTests
    around it (which name the design themselves in a multifactor ANOVA)."""
    if key == "pairwiseDesign":
        return o.get("type"), design[1]
    return (o.get("design"), o.get("meansDesignType")) if key == "pairwiseTests" else design


def unresolved(o) -> list[tuple[str, dict]]:
    """[(kind, the part naming it)] of what the reference `o` in analysis parameters names but which was
    deleted (its idx is None): a data set ({"col": ...}), a row ({"row": ...}), a cell (both), or a variable
    of a group named by its level ({"var": {"response": ..., "factorList": [{"var": ..., "value": ...}]}})."""
    if not isinstance(o, dict):
        return []
    found = [(k, o[k]) for k in ("col", "row") if isinstance(o.get(k), dict)]
    v = o.get("var")
    if isinstance(v, dict) and isinstance(v.get("factorList"), list):
        found += [("col", q) for q in (v.get("response"), *((e or {}).get("var") for e in v["factorList"])) if isinstance(q, dict)]
    return [(k, q) for k, q in found if "idx" in q and q["idx"] is None]


def deleted_refs(content) -> list[str]:
    """The titles of data sets and rows the parameters still use but which were deleted: references
    left unresolved ({"col": {"idx": None, "title": ...}}) by refract.ui.document when what they name
    went, so that the analysis asks for a new choice instead of reading another data set or row."""
    return [title for _, title in _deleted(content)]


def _deleted(content) -> list[tuple[str, str]]:
    """[("col" or "row", title)] of deleted_refs."""
    out: list[tuple[str, str]] = []

    def walk(o, key=None, design=(None, None)):
        if key == "transforms" and isinstance(o, list):  # Select and Transform: deleted variables' letters
            from .transforms import deleted_in_use

            out.extend(("col", title) for title in deleted_in_use(content))
            return
        if isinstance(o, dict):
            gone = unresolved(o)
            if gone:
                out.extend((kind, str(q.get("title") or "?")) for kind, q in gone if ref_in_use(key, design[0], kind, design[1]))
                return
            if key == "postTests" and o.get("type") == "NO_TESTS":
                return
            inner = pair_design(key, o, design)
            for k, v in o.items():
                walk(v, k, inner)
        elif isinstance(o, list):
            for v in o:
                walk(v, key, design)

    walk(content)
    return list(dict.fromkeys(out))


def run(analysis_class: str, content: dict, t: DataTable | None, sets: list[int] | None = None,
        as_stored: bool = False) -> dict[str, Any]:
    """Compute an analysis of table t: the `content` of a results.json. as_stored: exactly as Prism
    stores it, for comparing with a file's own results (see _real_discoveries)."""
    if analysis_class in NO_INPUT:  # it reads no table
        from . import simulate

        return simulate.compute(analysis_class, content)
    if sets is not None and not sets:
        raise ValueError(NO_SETS)
    gone = _deleted(content)
    if gone:
        names = [(what, [title for kind, title in gone if kind == k]) for k, what in (("col", "data set"), ("row", "row"))]
        text = " and ".join(f"{what if len(ts) == 1 else what + 's'} {', '.join(ts)}" for what, ts in names if ts)
        raise ValueError(f"{text}, used by this analysis, {'has' if len(gone) == 1 else 'have'} been deleted: change the parameters to choose again, or "
                         "analyze the table again")
    from .catalog import for_class

    choice = for_class(analysis_class, content, t.kind)
    # Ordinary t tests already return Prism's status for too few samples.
    if choice and choice.max_sets is not None and choice.key != "t_test":
        selected = list(range(len(t.datasets))) if sets is None else sets
        if len(selected) != choice.max_sets or len(set(selected)) != len(selected) or any(
                i < 0 or i >= len(t.datasets) for i in selected):
            raise ValueError(f"{choice.label} needs exactly {choice.max_sets} distinct data set(s)")
        if analysis_class in ("ROC_CURVE", "BLAND_ALTMAN"):
            keys = ("controlID", "patientID") if analysis_class == "ROC_CURVE" else ("methodAID", "methodBID")
            data = content.get("data", {})
            used = {data.get(key, {}).get("col", {}).get("idx", i) for i, key in enumerate(keys)}
            if used != set(selected):
                raise ValueError("the two variables must match the selected data sets")
    shaped = mv_design(analysis_class, content, t)
    if shaped is not None:
        inner = _mv_refs({k: v for k, v in content.items() if k != "variableDesign"}, shaped.mv_design)
        out = run(analysis_class, {**inner, "_mv": True}, shaped)
        if analysis_class == "T_TESTS_AND_NONPARAMETRIC" and len(shaped.datasets) == 2:
            out = engine.two_group_descriptives(out, gather(analysis_class, shaped).columns,
                                                [d.title or "" for d in shaped.datasets], content)
            desc = out["descriptiveStatistics"]  # Prism: sample1 the second level, sample2 the first
            out["descriptiveStatistics"] = {"sample1": desc.pop("col1"), "sample2": desc.pop("col0"), **desc}
        if analysis_class == "NONLINEAR_REGRESSION":  # Prism: each group's data summary beside the models
            summ = dict(out.get("dataSummary") or {})  # the plain fits' (engine), or each fit's own
            for key, m in (out.get("models") or {}).items():
                v = m.get("value") if isinstance(m, dict) else None
                if isinstance(v, dict) and "dataSummary" in v:
                    ident = m.get("id") or {}
                    summ[key] = {"id": {k: x for k, x in ident.items() if k != "model"},
                                 "value": dict(v.pop("dataSummary"))}
            for e in summ.values():
                ds = e["value"]
                j = ((e.get("id") or {}).get("col") or {}).get("idx")
                if isinstance(j, int) and 0 <= j < len(shaped.datasets):  # not the other groups' rows
                    other = sum(1 for c in shaped.datasets[j].subcolumns[0] if c == "")
                    for f in ("xValuesAnalyzed", "yValuesSkipped"):
                        if isinstance(ds.get(f), (int, float)):
                            ds[f] = max(0, ds[f] - other)
            if summ:
                out["dataSummary"] = summ
        return _mv_ids(out, shaped.mv_design)
    if analysis_class in TABLE_OUT:
        from . import transforms as TR

        # Select and Transform's letters and Extract and Rearrange's variable references name the table's
        # own variables (catalog.build resolves them in the whole table), so those two read every data
        # set whatever the selection; a subset would shift every letter and index
        whole = analysis_class in TABLE_REFS
        return table_results(TR.ANALYSES[analysis_class](content, table_dict(t, None if whole else sets)))
    i = gather(analysis_class, t, sets)
    if i.summary:
        allowed = SUMMARY_DESIGNS[analysis_class]
        key = "test" if analysis_class == "MULTIPLE_TWO_SAMPLE_TESTS" else "experimentalDesign"
        if content.get(key, allowed[0]) not in allowed:
            raise ValueError("this test needs the individual values, and the table holds each group's mean, "
                             "SD or SEM, and N only (an unpaired t test or an ordinary one-way ANOVA can be "
                             "computed from those)")
    if analysis_class == "FREQUENCY_DISTRIBUTION" and t.kind == "xy" and t.subcolumns_per_dataset > 1 and \
            t.data_format in REPLICATE_FORMATS:  # XY: Prism's automatic bin width from every replicate (E-kinds)
        idx = list(range(len(t.datasets))) if sets is None else list(sets)
        content = {**content, "_replicates": [[v for k in range(t.subcolumns_per_dataset) for v in t.values(j, k)]
                                              for j in idx]}
    if analysis_class in ("NONLINEAR_REGRESSION", "INTERPOLATION") and sets is not None:
        content = {**content, "_sets": list(sets)}
    if analysis_class in ("ONE_WAY_ANOVA", "TWO_WAY_ANOVA", "THREE_WAY_ANOVA") and sets is not None:
        content = {**content, "_sets": list(sets)}  # the residuals are labelled with the table's own letters
    if analysis_class == "AREA_UNDER_CURVE" and t.subcolumns_per_dataset > 1:
        content = {**content, "_sds": _row_sds(t, list(range(len(t.datasets))) if sets is None else list(sets))}
    out = engine.compute(analysis_class, content, i.columns, i.titles, i.row_titles, i.x_values)
    if analysis_class == "AREA_UNDER_CURVE" and t.subcolumns_per_dataset > 1 and isinstance(out.get("status"), dict) \
            and "AVERAGE_Y_VALUES_OF_SHARED_X" not in out["status"].setdefault("warning", []):
        out["status"]["warning"].append("AVERAGE_Y_VALUES_OF_SHARED_X")  # verified (E-audit4)
    if analysis_class == "ONE_WAY_ANOVA" and not as_stored:
        _real_discoveries(out, content)
    if analysis_class == "CORRELATION" and t.x is None and t.data_format == "y_sd_n" and \
            isinstance(out.get("status"), dict):  # the means of a Mean/SD/N table (Prism 11.1, E-audit5)
        out["status"].setdefault("warning", []).append("SDN_ANALYZED")
    if i.row_means and isinstance(out.get("status"), dict) and \
            "MEAN_VALUES_ANALYZED" not in out["status"].setdefault("warning", []):
        out["status"]["warning"].append("MEAN_VALUES_ANALYZED")  # Prism 11.1 probe (E-audit3)
    if i.summary:
        out = engine.from_summary(analysis_class, out, i.columns, i.titles, content)
        if summary_variance_unknown(t, list(range(len(t.datasets))) if sets is None else list(sets)):
            for body in out.values():  # Prism 11.1: the t test uses |SD|, the F test is UNKNOWN (E-audit5)
                if isinstance(body, dict) and isinstance(body.get("varianceTest"), dict):
                    body["varianceTest"] = {"status": "UNKNOWN"}
        return out
    if analysis_class == "T_TESTS_AND_NONPARAMETRIC" and (t.kind in ("xy", "grouped") or (
            (content.get("report") or {}).get("descriptiveStatistics") and not content.get("_mv"))):
        out = engine.two_group_descriptives(out, i.columns, i.titles, content)
    return out


SINGLE_SERIES = {"MULTIPLE_COMPARISONS", "SIMPLE_LOGISTIC_REGRESSION"}


def fixed_single_input(a: Analysis) -> bool:
    """Older documents marked a single chosen series as all data."""
    return a.analysis_class in SINGLE_SERIES and len(a.input_datasets) == 1


def source(project: Project, a: Analysis) -> tuple[DataTable, list[int] | None] | None:
    """The table and data-set indices a stored analysis reads."""
    t = next((t for t in project.tables if t.sheet_uid and t.sheet_uid in a.input_sheets), None)
    if t is None:
        return None
    if a.all_data and not fixed_single_input(a):
        return t, None  # isAllDataAnalyzed: data sets added later too
    uids = [d.uid for d in t.datasets]
    sets = [uids.index(u) for u in a.input_datasets if u in uids]
    # data sets chosen and all deleted since: an empty selection (an error asking to choose again), never
    # every data set. That holds too for a data table's analysis saved with an empty list (its data sets
    # deleted before the first save): not isAllDataAnalyzed, so not the whole table. No list at all for
    # an analysis of a result sheet: the whole table
    return t, (sets if a.input_datasets or not t.is_result else None)


def recompute(project: Project, a: Analysis) -> dict[str, Any]:
    src = source(project, a)
    content = a.parameters.get("content", a.parameters)
    if a.analysis_class in NO_INPUT:
        return run(a.analysis_class, content, None)
    if src is None:
        raise ValueError("the analysed data table was not found")
    return run(a.analysis_class, content, *src, as_stored=True)


# ------------------------------------------------------------- comparison
def _sig(ident: dict) -> str:
    """A stable name for an {"id": ...} entry: its column / row / model indices."""
    parts = []
    for k, v in sorted(ident.items()):
        if k == "var" and isinstance(v, dict):  # a Multiple-variables group: the response and its levels
            levels = [str(f.get("value")) for f in v.get("factorList") or []]
            parts.append(f"var{(v.get('response') or {}).get('idx', '')}" + "".join(f"={x}" for x in levels))
        elif isinstance(v, dict):
            parts.append(f"{k}{v.get('idx', v.get('name', ''))}")
        else:
            parts.append(f"{k}{v}")
    return "+".join(parts)


def leaves(d, path: str = "") -> dict[str, float]:
    """Numeric leaves of a results tree, keyed by their path."""
    out: dict[str, float] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if k == "id" and path:  # an entry's identity (indices), not a result
                continue
            if str(k).startswith("_"):  # Refract's own extras ("_tables": result tables), not Prism's results
                continue
            if isinstance(v, dict) and "value" in v and isinstance(v.get("id"), dict):
                k, v = _sig(v["id"]), v["value"]  # entries keyed by uids in Prism, by index here
                if not k:  # an entry with an empty identity (a fit's parameter per data set): no level
                    out.update(leaves(v, path))
                    continue
            out.update(leaves(v, f"{path}/{k}" if path else str(k)))
    elif isinstance(d, list):
        for k, v in enumerate(d):
            out.update(leaves(v, f"{path}[{k}]"))
    elif isinstance(d, bool):
        pass
    elif isinstance(d, (int, float)) and math.isfinite(d):
        out[path] = float(d)
    return out


@dataclass
class Diff:
    path: str
    stored: float | None
    ours: float | None

    @property
    def agrees(self) -> bool:
        if self.stored is None or self.ours is None:
            return False
        return math.isclose(self.stored, self.ours, rel_tol=1e-6, abs_tol=1e-9)


def compare(stored: dict, ours: dict) -> list[Diff]:
    """Every numeric value of either tree, paired by path (stored order first)."""
    a, b = leaves(stored), leaves(ours)
    out = [Diff(p, v, b.get(p)) for p, v in a.items()]
    out += [Diff(p, None, v) for p, v in b.items() if p not in a]
    return out
