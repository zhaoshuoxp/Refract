"""Data identity through structural edits (fourth external audit, H01, H02
and the same class of defect elsewhere): an analysis keeps reading the data
sets and variables it was set up for when data sets are inserted, deleted,
undone, redone, saved and reopened, and asks for a new choice when one it
uses is deleted, never reading the data set that took its place.
Expected values are computed here from the raw columns. Synthetic data only."""

from __future__ import annotations

import copy
import math
import os

import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import catalog, inputs


@pytest.fixture(scope="module", autouse=True)
def app(tmp_path_factory):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    from refract.render import qt

    return qt.ensure_app()


# the audit's table: A a constant, B the values, C a factor, D a second factor
RAW = {"A": [0, 0, 0, 0], "B": [5, 8, 7, 6], "C": [1, 1, 2, 2], "D": [10, 20, 10, 20]}


def _mv(raw=RAW):
    sets = [DataSet(k, [[str(v) for v in col]]) for k, col in raw.items()]
    return DataTable("MV", "multivariable", "y_single", sets, max(len(c) for c in raw.values()))


def _doc():
    from refract.ui.document import Document

    return Document


def _rows(res):
    assert "error" not in res, res
    return res["_tables"]["Result"]["rows"]


def _columns(res):
    return res["_tables"]["Result"]["columns"]


def _deleted(res, title):
    """The analysis refuses, naming the deleted data set, and shows no values."""
    assert "_tables" not in res, res
    assert "error" in res, res
    assert f"data set {title}, used by this analysis, has been deleted" in res["error"], res["error"]


def _ds(t, title):
    return next(d for d in t.datasets if d.title == title)


def _definitions(a):
    return [tr["definition"] for tr in a.parameters["content"]["transforms"]]


# ------------------------------------------------------------------ H01 select and transform
def _select_expected(defs, rows=None):
    """Independent values of the definitions on RAW (by variable title), per output row."""
    env = {k: [float(v) for v in col] for k, col in RAW.items()}
    cols = [[f(env, r) for r in range(4)] for f in defs]
    keep = range(4) if rows is None else rows
    return [[c[r] for c in cols] for r in keep]


SELECT_CASES = {
    # definitions as typed (letters of the original table) -> independent evaluation on RAW
    "B": [lambda e, r: e["B"][r]],
    "log(B)*C, D-B": [lambda e, r: math.log10(e["B"][r]) * e["C"][r], lambda e, r: e["D"][r] - e["B"][r]],
}


def _select(defs, sets=(1, 2, 3)):
    Document = _doc()
    d = Document.new()
    t = d.add_table(_mv(), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("select"), {"defs": defs}, list(sets))
    return d, t, a


def _approx_rows(got, want):
    assert len(got) == len(want), (got, want)
    for g, w in zip(got, want, strict=True):
        assert g == pytest.approx(w, rel=1e-12), (got, want)


@pytest.mark.parametrize("defs", list(SELECT_CASES))
def test_h01_select_insert_keeps_variables(defs):
    d, t, a = _select(defs)
    want = _select_expected(SELECT_CASES[defs])
    _approx_rows(_rows(d.results(a)), want)
    heads = _columns(d.results(a))
    assert heads == {"B": ["B"], "log(B)*C, D-B": ["log(B)*C", "D-B"]}[defs]
    d.add_dataset(t, 0, "New")
    _approx_rows(_rows(d.results(a)), want)
    # a variable keeps its title; an expression is titled with its definition, which follows the letters
    assert _columns(d.results(a)) == {"B": ["B"], "log(B)*C, D-B": ["log(C)*D", "E-C"]}[defs]
    # the definitions follow their variables: B is now the third letter
    assert _definitions(a)[0] == {"B": "C", "log(B)*C, D-B": "log(C)*D"}[defs]
    d.undo.undo()
    _approx_rows(_rows(d.results(a)), want)
    assert _definitions(a)[0] == defs.split(",")[0].strip()
    assert _columns(d.results(a)) == heads
    d.undo.redo()
    _approx_rows(_rows(d.results(a)), want)


@pytest.mark.parametrize("defs", list(SELECT_CASES))
def test_h01_select_delete_unrelated_save_reopen(defs, tmp_path):
    d, t, a = _select(defs)
    want = _select_expected(SELECT_CASES[defs])
    d.delete_datasets(t, [_ds(t, "A")])
    _approx_rows(_rows(d.results(a)), want)
    # a variable keeps its own title; an expression's title is its definition, which follows the letters
    assert _columns(d.results(a))[0] == ("B" if defs == "B" else "log(A)*B")
    path = str(tmp_path / "h01.prism")
    d.save(path)
    d2 = _doc().open(path)
    a2 = d2.project.analyses[0]
    _approx_rows(_rows(d2.results(a2)), want)
    assert _definitions(a2)[0] == {"B": "A", "log(B)*C, D-B": "log(A)*B"}[defs]
    # undo in the first document: the original letters, the same values
    d.undo.undo()
    assert _definitions(a)[0] == defs.split(",")[0].strip()
    _approx_rows(_rows(d.results(a)), want)
    d.undo.redo()
    _approx_rows(_rows(d.results(a)), want)


@pytest.mark.parametrize("defs", list(SELECT_CASES))
def test_h01_select_delete_used_requires_reselection(defs, tmp_path):
    d, t, a = _select(defs)
    want = _select_expected(SELECT_CASES[defs])
    d.delete_datasets(t, [_ds(t, "B")])
    _deleted(d.results(a), "B")
    assert '#REF("B")' in _definitions(a)[0]
    # still asks after saving and reopening
    path = str(tmp_path / "h01_used.prism")
    d.save(path)
    d2 = _doc().open(path)
    _deleted(d2.results(d2.project.analyses[0]), "B")
    d.undo.undo()
    _approx_rows(_rows(d.results(a)), want)
    d.undo.redo()
    _deleted(d.results(a), "B")


def test_h01_select_reselection_through_change_parameters():
    d, t, a = _select("B")
    d.delete_datasets(t, [_ds(t, "B")])
    choice = catalog.by_key("select")
    shown = catalog.options_of(choice, a.parameters["content"])
    assert '#REF("B")' in shown["defs"]  # the dialog shows which variable to choose again
    d.set_parameters(a, choice, dict(shown))  # accepted unchanged: still unresolved
    _deleted(d.results(a), "B")
    d.set_parameters(a, choice, {**shown, "defs": "B"})  # B is now the table's C variable (1,1,2,2)
    assert _rows(d.results(a)) == [[1.0], [1.0], [2.0], [2.0]]


def _with_filter(a, entry, logic, value):
    content = copy.deepcopy(a.parameters["content"])
    content["rowFilters"]["variableValue"] = [{"variableIdx": entry, "logic": logic, "value": value}]
    a.parameters["content"] = content


def test_h01_select_row_filter_names_a_transform_entry(tmp_path):
    """Prism 11.1 (E-audit6): a row filter tests the values of the transforms entry its variableIdx
    names (the definition evaluated), not the table variable at that index."""
    d, t, a = _select("log(D), B")
    _with_filter(a, 0, ">", 1.15)  # log10(D) > 1.15: the rows where D is 20
    d._parameters_changed(a)
    want = [[math.log10(20), 8.0], [math.log10(20), 6.0]]
    _approx_rows(_rows(d.results(a)), want)
    assert _columns(d.results(a)) == ["log(D)", "B"]
    d.add_dataset(t, 0, "New")
    _approx_rows(_rows(d.results(a)), want)
    d.delete_datasets(t, [_ds(t, "New"), _ds(t, "A")])
    _approx_rows(_rows(d.results(a)), want)
    assert a.parameters["content"]["rowFilters"]["variableValue"][0]["variableIdx"] == 0
    path = str(tmp_path / "filter.prism")
    d.save(path)
    d2 = _doc().open(path)
    _approx_rows(_rows(d2.results(d2.project.analyses[0])), want)
    d.delete_datasets(t, [_ds(t, "D")])  # the filtered entry's variable
    _deleted(d.results(a), "D")


def test_h01_select_disabled_entry_of_a_deleted_variable_does_not_block():
    """Prism keeps a disabled entry for every analysed variable: deleting one nothing uses is no reason
    to refuse."""
    d, t, a = _select("B")
    content = copy.deepcopy(a.parameters["content"])
    content["transforms"].append({"title": "D", "definition": "D", "enabled": False, "variableIdx": 1,
                                  "parameter": "undefined", "variableViewIdx": 1})
    a.parameters["content"] = content
    d._parameters_changed(a)
    d.delete_datasets(t, [_ds(t, "D")])
    assert _rows(d.results(a)) == [[5.0], [8.0], [7.0], [6.0]]


def test_h01_rename_variables_leaves_text_functions_and_other_names():
    from refract.stats.transforms import rename_variables

    m = {0: None, 1: 0, 2: 1, 3: 2}
    titles = ["A", "B", "C", "D"]
    assert rename_variables('if(b>6, "B big", log(C))+pi', m, titles) == 'if(A>6, "B big", log(B))+pi'
    assert rename_variables("A + B2 + D", m, titles) == '#REF("A") + B2 + C'
    # a deleted variable keeps its title, never another variable's letter
    assert rename_variables("a*2", m, ["Dose, mg", "B", "C", "D"]) == '#REF("Dose; mg")*2'


# ------------------------------------------------------------------ H02 extract and rearrange
def _extract(fmt, sets=(1, 2, 3), prefix=False):
    Document = _doc()
    d = Document.new()
    t = d.add_table(_mv(), with_graph=False)
    opts = {"fmt": fmt, "y": 1, "rows": 2, "cols": 3, "prefix": prefix}
    a = d.add_analysis(t, catalog.by_key("extract"), opts, list(sets))
    return d, t, a


def _extract_expected(fmt, prefix=False):
    """Independent: B grouped by C (column table) or by C (rows) and D (columns)."""
    b, c, dd = RAW["B"], RAW["C"], RAW["D"]

    def name(var, lv):
        return f'{var} = "{lv}"' if prefix else str(lv)

    if fmt == "COLUMN":
        levels = list(dict.fromkeys(c))
        cols = [[float(b[r]) for r in range(4) if c[r] == lv] for lv in levels]
        return [name("C", lv) for lv in levels], [list(x) for x in zip(*cols, strict=True)]
    rows, cols = list(dict.fromkeys(c)), list(dict.fromkeys(dd))
    cell = {(x, y): [float(b[r]) for r in range(4) if c[r] == x and dd[r] == y] for x in rows for y in cols}
    return [name("D", y) for y in cols], [[cell[(x, y)][0] for y in cols] for x in rows], [name("C", x) for x in rows]


def _extract_view(res, fmt):
    """Column titles and values; a grouped table's row titles (the row factor's levels) too."""
    view = (_columns(res), _rows(res))
    if fmt == "GROUPED":
        return (*view, res["_tables"]["Result"]["row_titles"])
    return view


@pytest.mark.parametrize("fmt", ["COLUMN", "GROUPED"])
@pytest.mark.parametrize("prefix", [False, True])
def test_h02_extract_insert_delete_undo_redo_reopen(fmt, prefix, tmp_path):
    d, t, a = _extract(fmt, prefix=prefix)
    want = _extract_expected(fmt, prefix)
    assert _extract_view(d.results(a), fmt) == want
    d.add_dataset(t, 0, "New")
    assert _extract_view(d.results(a), fmt) == want
    d.delete_datasets(t, [_ds(t, "A")])
    assert _extract_view(d.results(a), fmt) == want
    d.undo.undo()
    assert _extract_view(d.results(a), fmt) == want
    d.undo.undo()
    assert _extract_view(d.results(a), fmt) == want
    d.undo.redo()
    d.undo.redo()
    assert _extract_view(d.results(a), fmt) == want
    arr = a.parameters["content"]["dataArrangement"]
    assert arr["responseVariable"]["col"]["title"] == "B"
    path = str(tmp_path / "h02.prism")
    d.save(path)
    d2 = _doc().open(path)
    assert _extract_view(d2.results(d2.project.analyses[0]), fmt) == want


@pytest.mark.parametrize("fmt", ["COLUMN", "GROUPED"])
@pytest.mark.parametrize("gone", ["B", "C", "D"])
def test_h02_extract_delete_used_requires_reselection(fmt, gone, tmp_path):
    d, t, a = _extract(fmt)
    want = _extract_expected(fmt)
    d.delete_datasets(t, [_ds(t, gone)])
    if fmt == "COLUMN" and gone == "D":  # not used by a column table: nothing changes
        assert _extract_view(d.results(a), fmt) == want
        return
    _deleted(d.results(a), gone)
    path = str(tmp_path / "h02_used.prism")
    d.save(path)
    d2 = _doc().open(path)
    _deleted(d2.results(d2.project.analyses[0]), gone)
    d.undo.undo()
    assert _extract_view(d.results(a), fmt) == want


def test_h02_extract_references_name_the_whole_table():
    """The subset's positions are not the references: response B (table index 1) and groups C, with
    only B-D analysed, read B and C, as an analysis of the whole table does."""
    t = _mv()
    whole = inputs.run("EXTRACT_REARRANGE", catalog.build(catalog.by_key("extract"),
                       {"fmt": "COLUMN", "y": 1, "rows": 2}, t, None), t, None)
    part = inputs.run("EXTRACT_REARRANGE", catalog.build(catalog.by_key("extract"),
                      {"fmt": "COLUMN", "y": 1, "rows": 2}, t, [1, 2, 3]), t, [1, 2, 3])
    assert whole["_tables"] == part["_tables"]
    assert _rows(part) == [[5.0, 7.0], [8.0, 6.0]]


# ------------------------------------------------------------------ every analysis: the same workflow
# A data set "Spare" (a copy of the first one) stands at the front when the analysis is made and is not
# analysed. The workflow then inserts an empty data set at the front, deletes Spare (an unrelated data
# set), undoes and redoes both, saves and reopens. After every step the analysis must give exactly what a
# new analysis of the same data sets and variables (found by title) gives on the table as it is then.
# Finally a data set the analysis uses is deleted: a variable or data set its parameters name must be
# chosen again (never replaced by a neighbour); one of several analysed data sets just leaves the input.

MV_COLUMNS = {
    "Y": [3, 5, 8, 2, 9, 4, 7, 6, 11, 10, 12, 13],
    "Event": [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1],
    "Dose": [1, 2, 3, 1, 2, 3, 1, 2, 3, 4, 2, 3],
    "Weight": [2.1, 4, 3.6, 1.8, 4.4, 3.1, 2.2, 3.9, 4.2, 4.6, 4.7, 4.3],
    "Sex": list("FM" * 6),
    "Subject": [f"s{i // 2}" for i in range(12)],
    "Site": list("XXYY" * 3),
}
# options naming variables (by title) and the analysed variables of the multivariable entries
MV_SETUP = {
    "select": ({"defs": "{Y}, log({Dose})"}, None),
    "extract": ({"fmt": "COLUMN", "y": "Y", "rows": "Sex"}, None),
    "mv_linear": ({"y": "Weight"}, ["Y", "Dose", "Weight"]),
    "mv_logistic": ({"y": "Event"}, ["Event", "Dose", "Weight"]),
    "cox": ({"time": "Y", "event": "Event"}, ["Y", "Event", "Dose"]),
    "mv_t": ({"design": "PAIRED_T_TEST", "y": "Weight", "factor": "Sex", "subject": "Subject"}, None),
    "mv_survival": ({"x": "Y", "y": "Event", "factor": "Sex"}, None),
    "mv_nonlinear": ({"x": "Dose", "y": "Weight", "factor": "Sex", "equation": "line"}, None),
    "nway": ({"y": "Weight"}, ["Weight", "Sex", "Site"]),
    "pca": ({"method": "SPECIFIC_NUMBER", "components": 2}, ["Y", "Dose", "Weight"]),
    "kmeans": ({"min": 2, "max": 3}, ["Y", "Dose", "Weight"]),
    "hclust": ({"clusters": 2}, ["Y", "Dose", "Weight"]),
    "mv_corr": ({}, ["Y", "Dose", "Weight"]),
    "mv_desc": ({}, ["Y", "Dose", "Weight"]),
}
OTHER_OPTS = {"observed_expected": {"expected": "25,25,25,25"}, "nonlinear": {"equation": "line"}}


def _plain_table(*columns, kind="column"):
    sets = [DataSet(chr(65 + i), [["" if v is None else str(v) for v in col]]) for i, col in enumerate(columns)]
    return DataTable("T", kind, "y_single", sets, max(len(c) for c in columns))


def _entries():
    for _, choices in catalog.CATALOG:
        yield from choices


def _source(c):
    """The entry's table (Spare first), the analysed titles, and the options with variables by title."""
    from refract.model import templates

    kind = next(q for q in ("column", "xy", "grouped", "multivariable", "survival", "nested", "contingency",
                            "parts_of_whole") if q in c.kinds)
    opts, titles = dict(OTHER_OPTS.get(c.key, {})), None
    if kind == "multivariable":
        t = DataTable("MV", "multivariable", "y_single",
                      [DataSet(k, [[str(v) for v in col]]) for k, col in MV_COLUMNS.items()], 12)
        opts, titles = copy.deepcopy(MV_SETUP.get(c.key, ({}, None)))
    elif c.key == "p_values":
        t = _plain_table([0.1, 0.02, 0.04, 0.5])
    elif c.key == "observed_expected":
        t = _plain_table([12, 14, 11, 17])
    elif c.key == "logistic":
        t = _plain_table([0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 0], kind="xy")
        t.x = DataSet("X", [[str(v) for v in range(12)]], role="X")
    else:
        t = templates.make(kind, "T", sample=True)
        if c.key == "three_way":
            for d in copy.deepcopy(t.datasets):
                d.title += " II"
                d.subcolumns = [[str(float(v) * 1.1 + k) if v else v for v in col] for k, col in enumerate(d.subcolumns)]
                t.datasets.append(d)
    names = [d.title for d in t.datasets]
    assert len(set(names)) == len(names), names
    if titles is None:
        titles = names[:c.max_sets] if c.max_sets else names
    spare = copy.deepcopy(t.datasets[0])
    spare.title, spare.uid = "Spare", None
    t.datasets.insert(0, spare)
    return t, titles, opts


def _resolve(c, t, titles, opts):
    """Indices of the analysed data sets and options naming variables, in table t as it is now."""
    at = {d.title: i for i, d in enumerate(t.datasets)}
    sets = [at[x] for x in titles if x in at]  # a deleted data set leaves the input
    from refract.stats.transforms import variable_letter

    out = {}
    for k, v in opts.items():
        f = next((f for f in c.fields if f.key == k), None)
        if f is not None and f.kind == "variable":
            out[k] = at[v]
        elif k == "defs":
            out[k] = v.format(**{x: variable_letter(i) for x, i in at.items()})
        else:
            out[k] = v
    return sets, out


def _fresh(c, t, titles, opts):
    """A new analysis of data sets `titles` (None: all data sets) with these options, on t as it is."""
    sets, o = _resolve(c, t, titles or [], opts)
    sets = None if titles is None else sets
    try:
        return inputs.run(c.analysis_class, catalog.build(c, o, t, sets), t, sets)
    except Exception as e:  # noqa: BLE001 - compared with the document's message
        return {"error": f"{type(e).__name__}: {e}"}


def _norm(x):
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in x.items() if k != "uid"}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    return x


def _same(got, want, step):
    from refract import reproduce as rp

    assert ("error" in got) == ("error" in want), (step, got.get("error"), want.get("error"))
    if "error" in got:
        assert got["error"] == want["error"], step
        return
    status, where = rp.compare_results(rp.canonical(_norm(got)), rp.canonical(_norm(want)), digits=10)
    assert status != "different", f"{step}: {where}"


def _used_variable(c, opts):
    """A variable the parameters name (not only the input selection), by title; None: none."""
    for f in c.fields:
        if f.kind == "variable" and f.key in opts:
            return opts[f.key]
    if c.key == "select":
        return "Dose"
    return None


ENTRIES = list(_entries())


# all-data analyses of an entry that takes at most a few data sets do not exist (the table has more)
WORKFLOWS = [(c, mode) for c in ENTRIES for mode in ("chosen", "all")
             if mode == "chosen" or c.max_sets is None or len(_source(c)[0].datasets) <= c.max_sets]
# a model of variables is fixed when made: a variable added later does not join it
MODELS = {"MULTIPLE_LINEAR_REGRESSION", "MULTIPLE_LOGISTIC_REGRESSION", "MULTIPLE_COX_REGRESSION",
          "MULTI_FACTOR_ANOVA"}


def _named(content, title) -> bool:
    """Whether the parameters name the data set `title` as a variable the analysis uses (a setting kept
    per data set, {"dataSet": ref, ...}, is not a use: it goes with its data set)."""
    if isinstance(content, dict):
        col = content.get("col")
        if isinstance(col, dict) and col.get("title") == title:
            return True
        return any(_named(v, title) for k, v in content.items() if k != "dataSet")
    if isinstance(content, list):
        return any(_named(v, title) for v in content)
    return False


@pytest.mark.parametrize("c,mode", WORKFLOWS, ids=[f"{c.key}-{m}" for c, m in WORKFLOWS])
def test_identity_workflow_every_entry(c, mode, tmp_path):
    """mode chosen: the analysis of chosen data sets (Spare not among them); all: of every data set
    (data sets added later too, Spare analysed as well)."""
    t0, titles, opts = _source(c)
    _workflow(c, mode, tmp_path, t0, titles, opts, _used_variable(c, opts))


def _workflow(c, mode, tmp_path, t0, titles, opts, used):
    """The workflow on table t0 (Spare first); used: a data set the parameters name (its deletion asks
    for a new choice), None: none beyond the input."""
    Document = _doc()
    d = Document.new()
    t = d.add_table(t0, with_graph=False)
    sets, o = _resolve(c, t, titles, opts)
    if mode == "all":
        titles = [x.title for x in t.datasets] if c.analysis_class in MODELS else None
        sets = None
    a = d.add_analysis(t, c, o, sets)
    base = d.results(a)
    _same(base, _fresh(c, t, titles, opts), "new")
    if t.kind == "nested":  # data sets are not inserted or deleted in a nested table (not offered)
        assert d.add_dataset(t, 0, "New") is None and not d.delete_datasets(t, [t.datasets[0]])
        return

    def check(step, doc=d, table=t, analysis=a):
        _same(doc.results(analysis), _fresh(c, table, titles, opts), step)

    d.add_dataset(t, 0, "New")
    check("insert at the front")
    d.delete_datasets(t, [_ds(t, "Spare")])
    if mode == "all" and _named(a.parameters["content"], "Spare"):  # a variable of its model: chosen again
        _deleted(d.results(a), "Spare")
        d.undo.undo()
        check("undo deleting a model variable")
        return
    check("delete an unrelated data set" if mode == "chosen" else "delete an analysed data set")
    d.undo.undo()
    check("undo the delete")
    d.undo.undo()
    check("undo the insert")
    _same(d.results(a), base, "back to the start")
    d.undo.redo()
    d.undo.redo()
    check("redo both")
    path = str(tmp_path / f"{c.key}.prism")
    d.save(path)
    d2 = Document.open(path)
    t2 = next(x for x in d2.project.tables if x.title == t.title)
    check("save and reopen", d2, t2, d2.project.analyses[0])

    if used is not None:
        d.delete_datasets(t, [_ds(t, used)])
        _deleted(d.results(a), used)
        d.undo.undo()
        check("undo deleting a used variable")
        return
    if titles is None:  # all data sets: as a new analysis of the others
        d.delete_datasets(t, [t.datasets[-1]])
        check("delete an analysed data set")
        d.undo.undo()
        check("undo deleting an analysed data set")
        return
    gone = titles[0]
    d.delete_datasets(t, [_ds(t, gone)])
    res = d.results(a)
    if len(titles) == 1:  # its only data set: chosen again
        assert res.get("error") == f"ValueError: {inputs.NO_SETS}" or "has been deleted" in res.get("error", ""), res
    elif c.analysis_class in inputs.WHOLE_TABLE:  # its parameters name the two data sets
        _deleted(res, gone)
    else:  # the input loses that data set: as a new analysis of the others
        rest = [x for x in titles if x != gone]
        if rest:
            _same(res, _fresh(c, t, rest, opts), "delete an analysed data set")
    d.undo.undo()
    check("undo deleting an analysed data set")


# options naming data sets beyond the defaults: a control, chosen pairs, data sets in another order,
# variables in other roles. (key, options with data sets by title, analysed titles, the data set whose
# deletion must ask for a new choice)
VARIANTS = [
    ("one_way", {"compare": "CONTROL_VS_ALL", "test": "DUNNET", "control": 1},
     ["Vehicle", "Low dose", "High dose"], "Low dose"),
    ("one_way", {"compare": "SELECTED_VS_SELECTED", "test": "BONFERRONI_SIDAK", "pairs": [[1, 2]]},
     ["Vehicle", "Low dose", "High dose"], "High dose"),
    ("one_way", {"compare": "CONTROL_VS_ALL", "test": "DUNNET", "control": 0},
     ["High dose", "Vehicle", "Low dose"], "High dose"),
    ("t_test", {}, ["High dose", "Vehicle"], None),
    ("bland_altman", {}, ["Low dose", "Vehicle"], "Low dose"),
    ("roc", {}, ["High dose", "Vehicle"], "Vehicle"),
    ("mv_linear", {"y": "Dose"}, ["Weight", "Dose", "Y"], "Dose"),
    ("cox", {"time": "Weight", "event": "Event"}, ["Event", "Dose", "Weight"], "Event"),
    ("mv_survival", {"x": "Y", "y": "Event", "factor": "Site", "post": "ALL_VS_ALL"}, None, "Site"),
    ("mv_t", {"design": "UNPAIRED_T_TEST", "y": "Weight", "factor": "Site"}, None, "Site"),
    ("extract", {"fmt": "GROUPED", "y": "Weight", "rows": "Sex", "cols": "Site", "prefix": True}, None, "Site"),
    ("select", {"defs": "{Weight}/{Dose}, if({Y}>6, \"high\", \"low\")"}, None, "Y"),
]


# an all-data analysis too where the variant does not choose its data sets
VARIANT_RUNS = [(i, mode) for i, v in enumerate(VARIANTS) for mode in ("chosen", "all")
                if mode == "chosen" or (v[2] is None and catalog.by_key(v[0]).max_sets is None)]


@pytest.mark.parametrize("i,mode", VARIANT_RUNS, ids=[f"{VARIANTS[i][0]}-{i}-{m}" for i, m in VARIANT_RUNS])
def test_identity_workflow_variants(i, mode, tmp_path):
    key, opts, titles, used = VARIANTS[i]
    c = catalog.by_key(key)
    t0, default_titles, _ = _source(c)
    _workflow(c, mode, tmp_path, t0, titles or default_titles, copy.deepcopy(opts), used)


# ------------------------------------------------------------------ significance: one source
# A comparison's significance comes from the analysis's own decision (the P value block's isSignificant,
# a q value's isDiscovery) and its status; the results page, the result tables, graph stars and brackets
# and the Prism-graph bracket labels all read it through refract.stats.report.significance/summary.

def _p(value, sig):
    return {"value": value, "level": 0.05, "isSignificant": sig, "state": "P_VALUE_EQUAL"}


def _family(entries):
    """A Tukey-style family over data sets A, B, C: entries {(i, j): comparison value}."""
    tests = {}
    for (i, j), v in entries.items():
        tests.setdefault(f"col{i}", {"id": {"col": {"idx": i, "title": "ABC"[i]}}, "value": {}})
        tests[f"col{i}"]["value"][f"col{j}"] = {"id": {"col": {"idx": j, "title": "ABC"[j]}}, "value": v}
    return {"status": {"error": "VALID", "warning": []},
            "multipleComparisons": {"status": "VALID", "method": "Bonferroni", "comparisonCount": len(entries),
                                    "tests": tests}}


# H24-like: an adjusted P exactly at alpha that the analysis counts as significant (and one it does not);
# H26-like: a comparison without a valid statistic that still carries a P value and a decision;
# H29-like: one comparison of the family unavailable (no P), the others valid.
FAMILIES = {
    "h24_boundary_significant": ({(0, 1): {"status": "VALID", "pValueAdjusted": _p(0.05, True)},
                                  (0, 2): {"status": "VALID", "pValueAdjusted": _p(0.8, False)}},
                                 ["*", "ns"]),
    "h24_boundary_not_significant": ({(0, 1): {"status": "VALID", "pValueAdjusted": _p(0.05, False)},
                                      (0, 2): {"status": "VALID", "pValueAdjusted": _p(0.004, True)}},
                                     ["ns", "**"]),
    "h26_unavailable_with_p": ({(0, 1): {"status": "INVALID", "statistic": "undefined",
                                         "pValueAdjusted": _p(0.02004605764, True)},
                                (0, 2): {"status": "VALID", "pValueAdjusted": _p(0.0004, True)},
                                (1, 2): {"status": "VALID", "pValueAdjusted": _p(0.0004, True)}},
                               ["", "***", "***"]),
    # Prism (E-audit4): a pair of constant non-zero differences is SD_ZERO with P = 0, significant
    "sd_zero_constant_difference": ({(0, 1): {"status": "SD_ZERO", "pValueAdjusted": _p(0.0, True)},
                                     (0, 2): {"status": "TOO_FEW_POINTS", "pValueAdjusted": _p(0.01, True)}},
                                    ["****", ""]),
    "h29_one_unavailable": ({(0, 1): {"status": "SD_ZERO", "meansDifference": 0.0},
                             (0, 2): {"status": "VALID", "pValueAdjusted": _p(0.03, True)},
                             (1, 2): {"status": "VALID", "pValueAdjusted": {"value": "undefined", "level": 0.05,
                                                                            "isSignificant": False,
                                                                            "state": "P_VALUE_EQUAL"}}},
                            ["", "*", ""]),
}


@pytest.mark.parametrize("name", list(FAMILIES))
def test_h24_h26_h29_significance_single_source(name):
    from refract.render import native
    from refract.stats import report

    res, want = _family(FAMILIES[name][0]), FAMILIES[name][1]
    s = report.Style()
    labels = [lab for _a, _b, lab in native.marks(res, s)]
    assert labels == want
    # the results page's comparison table: the same summary and decision per row
    pages = report.build(res, params={})
    tables = [t for p in pages for t in p.tables if "Summary" in t.columns]
    assert tables, [t.title for p in pages for t in p.tables]
    rows = [dict(zip(tables[0].columns, r.cells, strict=True)) for r in tables[0].rows]
    assert [r.get("Summary", "") for r in rows] == want
    entries = list(FAMILIES[name][0].values())
    # never "Yes" without a valid P value: "Not available" (a P value block without one) or no claim at all
    assert [r.get("Significant?", "") for r in rows] == [
        ("No" if w == "ns" else "Yes") if w else (report.NOT_TESTED if "pValueAdjusted" in v else "")
        for w, v in zip(want, entries, strict=True)]
    # counted as significant only with a valid P value the analysis decided significant
    counted = [bool(report.significance(v.get("pValueAdjusted"), v.get("status"))) for v in entries]
    assert counted == [w not in ("", "ns") for w in want]


@pytest.mark.parametrize("name", list(FAMILIES))
@pytest.mark.parametrize("show_ns", [False, True])
def test_h24_h26_h29_graph_stars_follow_the_decision(name, show_ns):
    from refract.model.document import NativeGraph
    from refract.render import native

    res, want = _family(FAMILIES[name][0]), FAMILIES[name][1]
    Document = _doc()
    d = Document.new()
    t = d.add_table(DataTable("T", "column", "y_single",
                              [DataSet(k, [["1", "2", "3"]]) for k in "ABC"], 3), with_graph=False)
    d.add_analysis(t, catalog.by_key("one_way"), {}, None)
    g = native.graph(d.project, NativeGraph("g", t, "default", "sd", show_ns=show_ns),
                     lambda a: res, d.source_of)
    drawn = sorted((b["x1"], b["x2"], b["label"]) for b in g.significance)
    pairs = [(0.0, 1.0), (0.0, 2.0), (1.0, 2.0)][:len(want)] if len(want) == 3 else [(0.0, 1.0), (0.0, 2.0)]
    expected = sorted((x1, x2, w) for (x1, x2), w in zip(pairs, want, strict=True) if w and (show_ns or w != "ns"))
    assert drawn == expected


def test_h26_prism_graph_bracket_labels_skip_unavailable():
    """A Prism graph's bracket texts (stored order): an unavailable comparison gets no star."""
    from refract.model.document import Analysis, Project
    from refract.render import from_prism

    res, want = _family(FAMILIES["h26_unavailable_with_p"][0]), FAMILIES["h26_unavailable_with_p"][1]
    t = DataTable("T", "column", "y_single", [DataSet(k, [["1"]]) for k in "ABC"], 1)
    t.sheet_uid = "S1"
    a = Analysis("one-way", "ONE_WAY_ANOVA", {"content": {}}, res, ["S1"], [])
    assert from_prism.comparison_summaries(Project("prism", tables=[t], analyses=[a]), t) == want


def test_h26_compact_letters_ignore_an_unavailable_comparison():
    from refract.stats import engine

    assert engine._significant({"status": "INVALID", "pValueAdjusted": _p(0.01, True)}) is False
    assert engine._significant({"status": "VALID", "pValueAdjusted": _p(0.01, True)}) is True


# ------------------------------------------------------------------ graphs: per-data-set formatting
def test_identity_graph_formatting_follows_its_data_set(tmp_path):
    """A colour and legend text set on one data set of a Refract graph stay with that data set through
    insert, delete of another, undo, redo and save/reopen; a deleted data set's formatting goes."""
    from refract.model import templates
    from refract.render import native

    Document = _doc()
    d = Document.new()
    t = d.add_table(templates.make("column", "T", sample=True))
    ng = next(g for g in d.project.native_graphs if g.table is t)
    d.set_native_options(ng, format={"sets": {"1": {"fill": "#ff0000", "color": "#ff0000"}},
                                     "texts": {"legend.1": {"text": "Low (mg)"}}})

    def red(doc=d, g=ng):
        out = native.graph(doc.project, g)  # a series per data set, in table order
        assert len(out.series) == len(g.table.datasets)
        return [g.table.datasets[i].title for i, s in enumerate(out.series) if tuple(s.fill[:3]) == (255, 0, 0)]

    def legend(g=ng):
        texts = (g.format or {}).get("texts") or {}
        sets = g.table.datasets
        return {sets[int(k.split(".")[1])].title: v["text"] for k, v in texts.items() if k.startswith("legend.")}

    assert red() == ["Low dose"] and legend() == {"Low dose": "Low (mg)"}
    d.add_dataset(t, 0, "New")
    assert red() == ["Low dose"] and legend() == {"Low dose": "Low (mg)"}
    d.delete_datasets(t, [_ds(t, "Vehicle")])
    assert red() == ["Low dose"] and legend() == {"Low dose": "Low (mg)"}
    d.undo.undo()
    d.undo.undo()
    assert red() == ["Low dose"] and legend() == {"Low dose": "Low (mg)"}
    d.undo.redo()
    d.undo.redo()
    path = str(tmp_path / "graph.prism")
    d.save(path)
    d2 = Document.open(path)
    ng2 = next(g for g in d2.project.native_graphs if g.table.title == t.title)
    assert red(d2, ng2) == ["Low dose"] and legend(ng2) == {"Low dose": "Low (mg)"}
    d.delete_datasets(t, [_ds(t, "Low dose")])
    assert red() == [] and legend() == {}


def test_identity_graph_brackets_follow_the_compared_data_sets(tmp_path):
    """Stars and brackets sit over the data sets the analysis compared (found by title), with the
    summaries its results page shows, through insert, delete of another data set, undo, redo and
    save/reopen."""
    from refract.model.document import NativeGraph
    from refract.render import native
    from refract.stats import report

    cols = {"Spare": [9, 9, 9, 9], "A": [1, 2, 3, 2], "B": [8, 9, 10, 9], "C": [1.5, 2.5, 3, 2]}
    Document = _doc()
    d = Document.new()
    t = d.add_table(DataTable("T", "column", "y_single",
                              [DataSet(k, [[str(v) for v in c]]) for k, c in cols.items()], 4), with_graph=False)
    ch = catalog.by_key("one_way")
    a = d.add_analysis(t, ch, {**catalog.initial(ch), "compare": "ALL_VS_ALL", "test": "TUKEY"}, [1, 2, 3])
    ng = NativeGraph("g", t, "default", "sd", show_ns=True)
    d.project.native_graphs.append(ng)

    def drawn(doc=d, g=ng, analysis=a):
        out = native.graph(doc.project, g, doc.results, doc.source_of)
        names = [x.title for x in g.table.datasets]
        return sorted((names[round(b["x1"])], names[round(b["x2"])], b["label"]) for b in out.significance)

    def expected(doc=d, analysis=a):
        s = report.Style.of(analysis.parameters)
        return sorted((f["col"]["title"], g["col"]["title"], lab)
                      for f, g, lab in native.marks(doc.results(analysis), s) if lab)

    base = drawn()
    assert base == expected() and {(x, y) for x, y, _ in base} == {("A", "B"), ("A", "C"), ("B", "C")}
    d.add_dataset(t, 0, "New")
    assert drawn() == base == expected()
    d.delete_datasets(t, [_ds(t, "Spare")])
    assert drawn() == base == expected()
    d.undo.undo()
    d.undo.undo()
    assert drawn() == base
    d.undo.redo()
    d.undo.redo()
    assert drawn() == base
    path = str(tmp_path / "brackets.prism")
    d.save(path)
    d2 = Document.open(path)
    t2 = next(x for x in d2.project.tables if x.title == "T")
    a2 = d2.project.analyses[0]
    ng2 = NativeGraph("g", t2, "default", "sd", show_ns=True)
    d2.project.native_graphs.append(ng2)
    assert drawn(d2, ng2, a2) == base == expected(d2, a2)
