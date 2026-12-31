"""Add an analysis sheet to a .prism bundle.

Prism recomputes analyses on open from parameters.json (phase-0 E3 and the
recalculation batch), so a new analysis needs only its sheet, parameters,
constants and an empty results object. Prism writes the results and result
views itself when it saves.
"""

from __future__ import annotations

import csv
import io
import json

from . import bundle as B
from .bundle_builder import new_token, new_uid
from .prism_reader import BY_ANALYSED, compared_columns, compared_of
from .zipio import ZipArchive

SCHEMA = {
    "T_TESTS_AND_NONPARAMETRIC": "analyses/two_sample_tests/parameters.schema.json",
    "ONE_SAMPLE_TESTS": "analyses/one_sample_tests/parameters.schema.json",
    "COLUMN_STATISTICS": "analyses/column_statistics/parameters.schema.json",
    "FREQUENCY_DISTRIBUTION": "analyses/frequency_distribution/parameters.schema.json",
    "TWO_WAY_ANOVA": "analyses/two_way_anova/parameters.schema.json",
    "MULTI_FACTOR_ANOVA": "analyses/n_way_anova/parameters.schema.json",
    "ONE_WAY_ANOVA": "analyses/one_way_anova/parameters.schema.json",
    "MULTIPLE_TWO_SAMPLE_TESTS": "analyses/multiple_two_sample_tests/parameters.schema.json",
    "NORMALITY_TESTS": "analyses/normality_tests/parameters.schema.json",
    "DESCRIPTIVE_STATISTICS": "analyses/descriptive_statistics/parameters.schema.json",
    "SURVIVAL": "analyses/survival/parameters.schema.json",
    "CORRELATION": "analyses/correlation/parameters.schema.json",
    "SIMPLE_LINEAR_REGRESSION": "analyses/simple_linear_regression/parameters.schema.json",
    "NONLINEAR_REGRESSION": "analyses/nonlinear_regression/parameters.schema.json",
    "CONTINGENCY_TABLE": "analyses/contingency/parameters.schema.json",
    "NORMALIZE": "analyses/normalize/parameters.schema.json",
    "TRNSFORM": "analyses/transform/parameters.schema.json",
    "REMOVE_BASELINE": "analyses/remove_baseline/parameters.schema.json",
    "ROW_STATISTICS": "analyses/row_statistics/parameters.schema.json",
    "TRANSPOSE": "analyses/transpose/parameters.schema.json",
    "FRACTION_OF_TOTAL": "analyses/fraction_of_total/parameters.schema.json",
    "CHI2": "analyses/compare_observed_distribution_with_expected/parameters.schema.json",
    "PRUNE_ROWS": "analyses/prune_rows/parameters.schema.json",
    "SELECT_TRANSFORM": "analyses/select_transform/parameters.schema.json",
    "BLAND_ALTMAN": "analyses/bland_altman/parameters.schema.json",
    "IDENTIFY_OUTLIERS": "analyses/identify_outliers/parameters.schema.json",
    "MULTIPLE_COX_REGRESSION": "analyses/cox_regression/parameters.schema.json",
    "SIMPLE_LOGISTIC_REGRESSION": "analyses/simple_logistic_regression/parameters.schema.json",
    "FIT_SPLINE_LOWESS": "analyses/fit_spline/parameters.schema.json",
    "ROC_CURVE": "analyses/roc_curve/parameters.schema.json",
    "AREA_UNDER_CURVE": "analyses/area_under_curve/parameters.schema.json",
    "PCA": "analyses/pca/parameters.schema.json",
    "MULTIPLE_LINEAR_REGRESSION": "analyses/multiple_linear_regression/parameters.schema.json",
    "MULTIPLE_LOGISTIC_REGRESSION": "analyses/multiple_logistic_regression/parameters.schema.json",
    "ONE_WAY_NESTED_ANOVA": "analyses/nested_one_way_anova/parameters.schema.json",
    "NESTED_T_TEST": "analyses/nested_t_test/parameters.schema.json",
    "MULTIPLE_COMPARISONS": "analyses/analyze_stack_of_p_values/parameters.schema.json",
    "DEMING_REGRESSION": "analyses/deming_regression/parameters.schema.json",
    "INTERPOLATION": "analyses/interpolation/parameters.schema.json",
    "SMOOTH_CURVE": "analyses/smooth/parameters.schema.json",
    "HIERARCHICAL_CLUSTERING": "analyses/hclustering/parameters.schema.json",
    "K_MEANS_CLUSTERING": "analyses/k_means/parameters.schema.json",
    "EXTRACT_REARRANGE": "analyses/extract_rearrange/parameters.schema.json",
    "THREE_WAY_ANOVA": "analyses/three_way_anova/parameters.schema.json",
    "PLOT_FUNCTION": "analyses/generate_curve/parameters.schema.json",
    "SIMULATE_COLUMN_DATA": "analyses/simulate_column_data/parameters.schema.json",
    "SIMULATE_CONTINGENCY_TABLE": "analyses/simulate_contingency_table/parameters.schema.json",
}

# analyses that read no table: they make one (Prism writes them without input sheets and data sets)
NO_INPUT = {"PLOT_FUNCTION", "SIMULATE_COLUMN_DATA", "SIMULATE_CONTINGENCY_TABLE"}


# parameters.json "version" Prism 11.1 writes per class (local corpus). Older
# versions are migrated on open, and a migration can change meaning:
# MULTIPLE_TWO_SAMPLE_TESTS 0.0.0 swaps EQUAL_SD and UNEQUAL_SD (verified).
VERSION = {
    "T_TESTS_AND_NONPARAMETRIC": "0.0.1",
    "ONE_WAY_ANOVA": "0.0.1",
    "TWO_WAY_ANOVA": "0.0.1",
    "MULTIPLE_TWO_SAMPLE_TESTS": "0.0.1",
    "REMOVE_BASELINE": "0.0.1",
    "SURVIVAL": "0.0.2",
    "MULTIPLE_COX_REGRESSION": "0.1.0",
    "MULTIPLE_LINEAR_REGRESSION": "0.1.0",
    "MULTIPLE_LOGISTIC_REGRESSION": "0.1.0",
    "ONE_WAY_NESTED_ANOVA": "0.0.1",
    "NESTED_T_TEST": "0.0.1",
    "EXTRACT_REARRANGE": "0.0.1",
    "THREE_WAY_ANOVA": "0.0.1",
}


# sheet.json minRequiredVersion Prism writes for analyses added in later versions (local corpus)
MIN_VERSION = {"HIERARCHICAL_CLUSTERING": (10, 3, 0, 0), "K_MEANS_CLUSTERING": (10, 3, 0, 0)}


def _fill_compared(content: dict, inputs: list[dict], uids: list[str], row_titles: list[str]) -> None:
    """Point the control and the chosen pairs of postTests at the input data sets with their idx
    (uid and title must name a real data set, or Prism resets the post tests), and give a row
    named there its title. The indices count among the analysed data sets; those written count the
    table's (uids; []: the analysed ones too, for BY_ANALYSED), as Prism does: it drops a pair counted otherwise."""
    design = compared_of(content)
    pairs = [q for p in design.get("selectedPairIDList") or [] if isinstance(p, list) for q in p]
    for ref in [design.get("controlID"), *pairs]:
        col, row = (ref.get("col"), ref.get("row")) if isinstance(ref, dict) else (None, None)
        if isinstance(col, dict):
            i = col.get("idx", 0)
            if isinstance(i, int) and 0 <= i < len(inputs):  # None: a deleted control, left unresolved
                u = inputs[i]["uid"]
                col.update(idx=uids.index(u) if u in uids else i, title=inputs[i]["title"], uid=u)
        if isinstance(row, dict) and isinstance(row.get("idx"), int) and 0 <= row["idx"] < len(row_titles):
            if row_titles[row["idx"]]:
                row["title"] = row_titles[row["idx"]]
            else:
                row.pop("title", None)


def _row_titles(arc: ZipArchive, table: dict) -> list[str]:
    """The row titles of a data sheet's table ("" where there is none)."""
    if not table.get("rowTitlesDataSet") or not arc.has(f"data/tables/{table.get('uid')}/data.csv"):
        return []
    text = arc.read(f"data/tables/{table['uid']}/data.csv").decode("utf-8", "replace")
    return [r[0] if r else "" for r in csv.reader(io.StringIO(text, newline=""))]


def _fill_x_control(content: dict, table: dict, set_title) -> None:
    """CORRELATION: a pairwise control with col idx -1 is the X data set, and
    the selected pair must name real data sets (as Prism writes them)."""
    pd_ = content.get("pairwiseDesign")
    if not isinstance(pd_, dict) or "xDataSet" not in table:
        return
    xu = table["xDataSet"]
    x_ref = {"idx": -1, "title": set_title(xu), "uid": xu}
    col = pd_.get("controlID", {}).get("col")
    if isinstance(col, dict) and col.get("idx") == -1:
        pd_["controlID"]["col"] = dict(x_ref)
    if "selectedPairID" in pd_ and table.get("dataSets"):
        y0 = table["dataSets"][0]
        pd_["selectedPairID"] = [{"col": dict(x_ref)}, {"col": {"idx": 0, "title": set_title(y0), "uid": y0}}]


def _fill_col_refs(content, uids: list[str], set_title) -> None:
    """Complete every data-set reference {"col": {"idx": i, ...}} (i >= 0) in
    the parameters with that data set's title and uid (Prism resets
    references that do not name a real data set), and the variables of a group
    named by its level ({"var": {"response": ..., "factorList": [{"var": ...}]}})."""
    if isinstance(content, dict):
        group = content.get("var")
        if isinstance(group, dict) and isinstance(group.get("factorList"), list):
            for v in [group.get("response"), *((e or {}).get("var") for e in group["factorList"])]:
                if isinstance(v, dict) and isinstance(v.get("idx"), int) and 0 <= v["idx"] < len(uids):
                    v.update(title=set_title(uids[v["idx"]]), uid=uids[v["idx"]])
        col = content.get("col")
        if isinstance(col, dict) and isinstance(col.get("idx"), int) and 0 <= col["idx"] < len(uids) \
                and "uid" not in col:  # (what is compared is already resolved: _fill_compared)
            u = uids[col["idx"]]
            col.update(title=set_title(u), uid=u)
        elif isinstance(col, dict) and col.get("uid") in uids and "title" in col:  # renamed since
            col["title"] = set_title(col["uid"])
        for v in content.values():
            _fill_col_refs(v, uids, set_title)
    elif isinstance(content, list):
        for v in content:
            _fill_col_refs(v, uids, set_title)


def _letters(i: int) -> str:
    """A data set's letter as Prism writes it: A ... Z, AA, AB ... (seen in a
    Prism-saved analysis of 50 data sets)."""
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _set_title(arc: ZipArchive, u: str) -> str:
    j = B.get_json(arc, f"data/sets/{u}.json")
    ti = j.get("title")
    return ti.get("string") if isinstance(ti, dict) else (ti or "")


def _inputs(arc: ZipArchive, table_sets: list[str], sets: list[str]) -> list[dict]:
    """sheet.json inputDataSets as Prism writes them: uid, title and the
    data set's letter by its place in the table."""
    return [{"uid": u, "title": _set_title(arc, u), "idx": _letters(table_sets.index(u))} for u in sets]


def all_data_inputs(arc: ZipArchive, uid: str) -> list[str] | None:
    """For an analysis of all data sets (isAllDataAnalyzed): the data set
    uids its sheet should list, when they differ from what it lists (data
    sets added, removed, moved or renamed since). None: nothing to rewrite."""
    s = B.get_json(arc, f"analyses/{uid}/sheet.json")
    ins = s.get("inputSheets") or []
    if not s.get("isAllDataAnalyzed") or not ins or not arc.has(f"data/sheets/{ins[0]['uid']}/sheet.json"):
        return None
    sets = list(B.get_json(arc, f"data/sheets/{ins[0]['uid']}/sheet.json")["table"].get("dataSets", []))
    want = _inputs(arc, sets, sets)
    return None if s.get("inputDataSets") == want else sets


def inputs_changed(arc: ZipArchive, uid: str, sets: list[str]) -> bool:
    """Whether an analysis's sheet lists other data sets than `sets`, or lists them by former titles or letters."""
    s = B.get_json(arc, f"analyses/{uid}/sheet.json")
    ins = s.get("inputSheets") or []
    name = f"data/sheets/{ins[0]['uid']}/sheet.json" if ins else ""
    if not arc.has(name):
        return False
    return s.get("inputDataSets") != _inputs(arc, list(B.get_json(arc, name)["table"].get("dataSets", [])), sets)


def set_inputs(arc: ZipArchive, uid: str, sets: list[str], *, fixed: bool = False) -> None:
    """Refresh the input data sets, optionally pinning a legacy single-series selection."""
    def upd(s):
        t = B.get_json(arc, f"data/sheets/{s['inputSheets'][0]['uid']}/sheet.json")["table"]
        s["inputDataSets"] = _inputs(arc, list(t.get("dataSets", [])), sets)
        if fixed:
            s["isAllDataAnalyzed"] = False
    B.edit_json(arc, f"analyses/{uid}/sheet.json", upd)


def _read_as(arc: ZipArchive, uid: str, sheet: dict) -> list[str]:
    """What a chained analysis can name as its input: the analysis's views and the data sheets they
    show (Prism names the data sheet: 193 of 193 chained analyses of the corpus)."""
    out = []
    for r in sheet.get("resultSheets") or []:
        if isinstance(r, dict) and "uid" in r:
            out.append(r["uid"])
            n = f"analyses/{uid}/result_sheets/{r['uid']}.json"
            data = B.get_json(arc, n).get("dataSheet") if arc.has(n) else None
            if data:
                out.append(data)
    return out


def result_sheets(arc: ZipArchive, uid: str) -> list[str]:
    """The uids of an analysis's result sheets (what chained analyses read)."""
    n = f"analyses/{uid}/sheet.json"
    return _read_as(arc, uid, B.get_json(arc, n)) if arc.has(n) else []


def empty_results(arc: ZipArchive, uid: str) -> None:
    """Empty an analysis's stored results (Prism recomputes them on open)."""
    B.put_json(arc, f"analyses/{uid}/results.json", {"@class": "AnalysisResults"})


def _sheets(arc: ZipArchive) -> dict[str, dict]:
    """Every analysis sheet of the bundle: uid -> sheet.json."""
    out = {}
    for n in arc.names():
        parts = n.split("/")
        if len(parts) == 3 and parts[0] == "analyses" and parts[2] == "sheet.json":
            out[parts[1]] = B.get_json(arc, n)
    return out


def readers_of(arc: ZipArchive, sheet_uids: set[str]) -> list[str]:
    """The analyses reading any of these sheets (data tables or result sheets)."""
    return [uid for uid, s in _sheets(arc).items()
            if any(isinstance(i, dict) and i.get("uid") in sheet_uids for i in s.get("inputSheets") or [])]


def empty_stale(arc: ZipArchive, seeds: list[str], keep=()) -> tuple[set[str], list[str]]:
    """Empty the stored results of analyses `seeds` (their data or parameters
    changed) and of every analysis chained off their result sheets, at any
    depth: Prism recomputes them on open, and no reader of the file shows the
    old values as current. keep: frozen analyses, whose results stay (and with
    them those read from them). Returns the uids of all those analyses and the
    entries rewritten (results that held values)."""
    sheets = _sheets(arc)
    readers: dict[str, list[str]] = {}
    for uid, s in sheets.items():
        for i in s.get("inputSheets") or []:
            if isinstance(i, dict) and "uid" in i:
                readers.setdefault(i["uid"], []).append(uid)
    seen: set[str] = set()
    touched: list[str] = []
    todo = list(seeds)
    while todo:
        uid = todo.pop()
        if uid in seen or uid in keep:
            continue
        seen.add(uid)
        name = f"analyses/{uid}/results.json"
        if arc.has(name) and "content" in B.get_json(arc, name):
            empty_results(arc, uid)
            touched.append(name)
        for r in _read_as(arc, uid, sheets.get(uid, {})):
            todo += readers.get(r, [])
    return seen, touched


def add_analysis(arc: ZipArchive, analysis_class: str, content: dict, data_sheet_uid: str | None,
                 dataset_uids: list[str] | None = None, title: str | None = None,
                 schema_id: str | None = None) -> str:
    doc = B.get_json(arc, "document.json")
    inputs, sheets_in = [], []
    if analysis_class not in NO_INPUT:
        sheet = B.get_json(arc, f"data/sheets/{data_sheet_uid}/sheet.json")
        t = sheet["table"]
        sets = dataset_uids if dataset_uids is not None else list(t["dataSets"])

        def set_title(u):
            return _set_title(arc, u)

        inputs = _inputs(arc, list(t["dataSets"]), sets)
        _fill_compared(content, inputs, [] if analysis_class in BY_ANALYSED else list(t["dataSets"]), _row_titles(arc, t))
        _fill_x_control(content, t, set_title)
        _fill_col_refs(content, list(t["dataSets"]), set_title)
        sheets_in = [{"uid": data_sheet_uid, "title": sheet.get("title", "")}]
    fens = [B.get_json(arc, f"analyses/{a}/sheet.json")["fenID"] for a in doc["sheets"].get("analyses", [])
            if arc.has(f"analyses/{a}/sheet.json")]
    uid = new_uid()
    title = title or analysis_class.replace("_", " ").title()
    base = f"analyses/{uid}"
    B.put_json(arc, f"{base}/sheet.json", {
        "@class": "AnalysisSheet", "uid": uid, "fenID": (max(fens) + 1) if fens else 0, "title": title,
        "$id": "analyses/sheet.schema.json", "analysisClass": analysis_class,
        "isAllDataAnalyzed": dataset_uids is None and analysis_class not in NO_INPUT,
        "minRequiredVersion": dict(zip(("major", "minor", "subminor", "build"), MIN_VERSION.get(analysis_class, (0, 0, 0, 0)))),
        "resultSheets": [], "inputDataSets": inputs,
        "inputSheets": sheets_in,
    })
    B.put_json(arc, f"{base}/parameters.json", {
        "@class": "AnalysisParameters", "$id": schema_id or SCHEMA[analysis_class], "version": VERSION.get(analysis_class, "0.0.0"), "content": content})
    arc.put(f"{base}/parameters.dt", new_token().encode())
    B.put_json(arc, f"{base}/results.json", {"@class": "AnalysisResults"})
    B.put_json(arc, f"{base}/constants.json", {"@class": "AnalysisConstants", "version": "0.0.0"})

    def upd(d):
        sheets = d["sheets"]
        if "analyses" not in sheets:
            d["sheets"] = {k: v for k, v in [("graphs", sheets.get("graphs"))] if v is not None} | {"analyses": []} | {
                k: v for k, v in sheets.items() if k != "graphs"}
        d["sheets"]["analyses"].append(uid)
        d["sheetAttributesMap"][uid] = {"title": title}
    B.edit_json(arc, "document.json", upd)
    return uid


def set_parameters(arc: ZipArchive, uid: str, content: dict) -> None:
    """Replace an analysis's parameter content (Prism recomputes on open) and
    empty its stored results so stale values are never shown."""
    base = f"analyses/{uid}"
    sheet = B.get_json(arc, f"{base}/sheet.json")
    inputs = [i for i in sheet.get("inputDataSets") or [] if isinstance(i, dict) and "uid" in i]
    src = next((f"data/sheets/{i['uid']}/sheet.json" for i in sheet.get("inputSheets") or []
                if isinstance(i, dict) and i.get("uid")), None)
    if src and arc.has(src):
        table = B.get_json(arc, src).get("table") or {}
        if inputs:
            count = [] if sheet.get("analysisClass") in BY_ANALYSED else list(table.get("dataSets") or [])
            _fill_compared(content, inputs, count, _row_titles(arc, table))
        _fill_x_control(content, table, lambda u: _set_title(arc, u))
        _fill_col_refs(content, list(table.get("dataSets") or []), lambda u: _set_title(arc, u))
    B.edit_json(arc, f"{base}/parameters.json", lambda p: p.__setitem__("content", content))
    arc.put(f"{base}/parameters.dt", new_token().encode())
    empty_results(arc, uid)


def refresh_titles(arc: ZipArchive, uid: str) -> bool:
    """Name the data sets and rows in an analysis's stored parameters by their present titles, and the
    compared data sets by their present places in the table; whether any changed."""
    name = f"analyses/{uid}/parameters.json"
    if not arc.has(name):
        return False
    sheet = B.get_json(arc, f"analyses/{uid}/sheet.json")
    src = next((f"data/sheets/{i['uid']}/sheet.json" for i in sheet.get("inputSheets") or []
                if isinstance(i, dict) and i.get("uid")), None)
    if not src or not arc.has(src):
        return False
    table = B.get_json(arc, src).get("table") or {}
    titles = {u: _set_title(arc, u) for u in [*table.get("dataSets", []), table.get("xDataSet")] if u}
    params = B.get_json(arc, name)
    changed = False

    def walk(o, rows):
        nonlocal changed
        if isinstance(o, dict):
            row = o.get("row")
            title = titles.get(o.get("uid")) if isinstance(o.get("uid"), str) else None
            if title is not None and "idx" in o and o.get("title", title) != title:
                o["title"], changed = title, True
            if rows and isinstance(row, dict) and isinstance(row.get("idx"), int) and 0 <= row["idx"] < len(rows) \
                    and rows[row["idx"]] and row.get("title", "") != rows[row["idx"]]:
                row["title"], changed = rows[row["idx"]], True
            for v in o.values():
                walk(v, rows)
        elif isinstance(o, list):
            for v in o:
                walk(v, rows)

    content = params.get("content")
    if isinstance(content, dict):
        by_analysed = sheet.get("analysisClass") in BY_ANALYSED
        count = [i["uid"] for i in sheet.get("inputDataSets") or [] if isinstance(i, dict) and "uid" in i] \
            if by_analysed else table.get("dataSets", [])
        for col in compared_columns(compared_of(content)):
            i = col.get("idx")
            if by_analysed and isinstance(i, int) and 0 <= i < len(count):  # the place says which (prism_reader)
                if col.get("uid") not in (None, count[i]):
                    col.update(uid=count[i], title=titles.get(count[i], ""))
                    changed = True
            elif isinstance(i, int) and col.get("uid") in count and i != count.index(col["uid"]):
                col["idx"], changed = count.index(col["uid"]), True
        walk({k: v for k, v in content.items() if k != "postTests"}, [])
        if content.get("postTests"):
            walk(content["postTests"], _row_titles(arc, table) if '"row"' in json.dumps(content["postTests"]) else [])
    if changed:
        B.put_json(arc, name, params)
        arc.put(f"analyses/{uid}/parameters.dt", new_token().encode())
    return changed


def compared_otherwise(arc: ZipArchive, uid: str) -> str:
    """How the comparisons Prism 11.1 makes in a two- or three-way ANOVA differ from the chosen ones, which a
    .prism file cannot express ("": they do not; E-compared-count)."""
    names = [f"analyses/{uid}/{n}.json" for n in ("sheet", "parameters")]
    if not all(map(arc.has, names)):
        return ""
    sheet, content = B.get_json(arc, names[0]), B.get_json(arc, names[1]).get("content")
    kind = sheet.get("analysisClass")
    tests = (content.get("postTests") if isinstance(content, dict) else None) or {}
    pw, design = tests.get("pairwiseTests") or {}, compared_of(content if isinstance(content, dict) else {})
    if kind not in BY_ANALYSED or tests.get("type") != "PAIRWISE_TESTS":
        return ""
    means, how = str(pw.get("meansDesignType")), str(design.get("type"))
    control = design.get("controlID") or {}
    if kind == "THREE_WAY_ANOVA":
        if how.startswith("SELECTED"):
            return "Prism compares all pairs of means, not the chosen ones (its files do not hold these for a three-way ANOVA)"
        if "CONTROL" in how and means == "COMPARE_CELLS" and any((control.get(k) or {}).get("idx") for k in ("col", "row")):
            return "Prism compares with the first mean, not with the chosen control (its files do not hold it for a three-way ANOVA)"
        return ""
    src = next((f"data/sheets/{i['uid']}/sheet.json" for i in sheet.get("inputSheets") or []
                if isinstance(i, dict) and i.get("uid")), "")
    if means == "COMPARE_ROWS" or not arc.has(src):
        return ""
    uids = (B.get_json(arc, src).get("table") or {}).get("dataSets") or []
    read = [i.get("uid") for i in sheet.get("inputDataSets") or [] if isinstance(i, dict)]

    def lost(ref) -> bool:
        i = (ref.get("col") or {}).get("idx") if isinstance(ref, dict) else None
        return isinstance(i, int) and i < len(uids) and uids[i] not in read

    if means == "COMPARE_COLUMNS" and len(read) < 3:  # their difference is the ANOVA's own: not compared
        return ""
    why = "when only some of the table's data sets are analysed"
    if how.startswith("SELECTED"):
        n = sum(any(map(lost, p)) for p in design.get("selectedPairIDList") or [] if isinstance(p, list))
        return f"Prism leaves out {n} of the chosen comparisons {why}" if n else ""
    if "CONTROL" in how and lost(control) and control["col"]["idx"]:
        return f"Prism compares with the first data set, not with the chosen control, {why}"
    return ""


def remove_analysis(arc: ZipArchive, uid: str) -> None:
    """Remove an analysis sheet added earlier (one with no result sheets)."""
    for n in [n for n in arc.names() if n.startswith(f"analyses/{uid}/")]:
        arc.remove(n)

    def upd(d):
        lst = d["sheets"].get("analyses", [])
        if uid in lst:
            lst.remove(uid)
        d.get("sheetAttributesMap", {}).pop(uid, None)
    B.edit_json(arc, "document.json", upd)
