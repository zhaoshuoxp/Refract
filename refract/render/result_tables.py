"""The result sheets of a file's analyses, computed from the current data: what
a graph of results plots once the data were edited (Prism recomputes the same
sheets when it opens the file). refract.stats.result_views does the arithmetic;
here the sheets are found and chained: an analysis can read another one's sheet."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import NamedTuple

from ..formats.prism_reader import read_table
from ..model.document import LIMITS, Analysis, DataSet, DataTable, Project, limits_of
from ..stats import inputs as INP
from ..stats import result_views as RV


class Sheet(NamedTuple):
    analysis: str  # uid
    view: str  # uid of the view
    title: str  # "Curve", "ROC curve"...


def sheets(archive) -> dict[str, Sheet]:
    """The data sheet of each analysis result: its uid -> the analysis and the view it shows."""
    return archive.derived(_sheets)


def _sheets(archive) -> dict[str, Sheet]:
    out = {}
    for n in archive.names():  # in the file's order: of two views of one sheet, always the same one
        parts = n.split("/")
        if len(parts) != 4 or parts[0] != "analyses" or parts[2] != "result_sheets" or not n.endswith(".json"):
            continue
        try:
            v = json.loads(archive.read(n))
            top = json.loads(archive.read(f"analyses/{parts[1]}/sheet.json"))
        except (ValueError, KeyError):
            continue
        if v.get("dataSheet"):
            title = next((r.get("title", "") for r in top.get("resultSheets") or [] if r.get("uid") == v.get("uid")), "")
            out[v["dataSheet"]] = Sheet(parts[1], v.get("uid", ""), title)
    return out


def behind(project: Project, archive, sheet_uid: str) -> list[Analysis]:
    """The analyses behind a result sheet: the one that wrote it, the one whose results that reads..."""
    out: list[Analysis] = []
    known = sheets(archive) if archive is not None else {}
    by_view = {s.view: d for d, s in known.items()}
    while sheet_uid in known:
        a = next((a for a in project.analyses if a.uid == known[sheet_uid].analysis), None)
        if a is None or any(a is x for x in out):
            break
        out.append(a)
        sheet_uid = a.input_sheets[0] if a.input_sheets else ""
        sheet_uid = by_view.get(sheet_uid, sheet_uid)
    return out


def input_table(project: Project, archive, sheet_uid: str) -> DataTable | None:
    """The data table that the analyses behind a result sheet start from."""
    chain = behind(project, archive, sheet_uid)
    if not chain or not chain[-1].input_sheets:
        return None
    return next((t for t in project.tables if t.sheet_uid == chain[-1].input_sheets[0]), None)


class Fresh:
    def __init__(self, project: Project, archive, results=None):
        self.project, self.archive, self.results = project, archive, results
        self.sheets = sheets(archive)
        self.by_view = {s.view: d for d, s in self.sheets.items()}
        self.done: dict[str, DataTable] = {}

    def source(self, a: Analysis) -> tuple[DataTable, list[int] | None]:
        """The table an analysis reads (another's result sheet computed first) and its data sets."""
        src = INP.source(self.project, a)
        if src is not None:
            return src
        data = next((u if u in self.sheets else self.by_view[u] for u in a.input_sheets
                     if u in self.sheets or u in self.by_view), None)
        if data is None:
            raise RV.NoView("the analysed data table was not found")
        t = self.table(data)
        uids = [d.uid for d in t.datasets]
        kept = [uids.index(u) for u in a.input_datasets if u in uids]
        return t, kept if kept and not a.all_data else None

    def survival(self, uid: str, t: DataTable) -> DataTable:
        """The survival table that an analysis of a Multiple variables table reads (another analysis: t)."""
        s = self.sheets.get(uid)
        a = next((a for a in self.project.analyses if s is not None and a.uid == s.analysis), None)
        if a is None or a.analysis_class != "SURVIVAL":
            return t
        return INP.mv_design("SURVIVAL", a.parameters.get("content") or {}, t) or t

    def table(self, uid: str) -> DataTable:
        """The result sheet with its data sets' ids, holding the current data's results."""
        if uid in self.done:
            t = self.done[uid]
            if t is None:
                raise RV.NoView("analyses that read each other")
            return t
        self.done[uid] = None  # being computed
        stored, s = read_table(self.archive, uid, []), self.sheets.get(uid)
        a = next((a for a in self.project.analyses if s is not None and a.uid == s.analysis), None)
        if a is None:
            raise RV.NoView("the analysis of these results was not found")
        if a.input_sheets or a.analysis_class in INP.NO_INPUT:
            stored = self._computed(a, s.title, stored)
        self.done[uid] = stored
        return stored

    def _oriented(self, a: Analysis, content: dict, t: DataTable, sets, r: dict, out: dict) -> None:
        """The components pointing as in the stored loadings: their sign is arbitrary, and a graph
        that an edit turned over would look like another result."""
        d = next((u for u, s in self.sheets.items() if s.analysis == a.uid and s.title == "Loadings"), None)
        if d is None:
            return
        old = {x.title: x.subcolumns[0] for x in read_table(self.archive, d, []).datasets if x.subcolumns}
        new = dict(RV.compute("PCA", "Loadings", content, t, sets, r, False, 1)["sets"])
        for title, subs in out["sets"]:
            pairs = [(_number(x), y) for x, y in zip(old.get(title) or [], (new.get(title) or [[]])[0], strict=False)
                     if isinstance(y, float)]
            if sum(x * y for x, y in pairs if x is not None) < 0:
                subs[0][:] = [-v if isinstance(v, float) else v for v in subs[0]]

    def _computed(self, a: Analysis, view: str, stored: DataTable) -> DataTable:
        made = a.analysis_class in INP.NO_INPUT  # a curve or a simulation: from its settings alone
        t, sets = (None, None) if made else self.source(a)
        content = a.parameters.get("content", {})
        k = max((len(d.subcolumns) for d in stored.datasets), default=1)
        try:
            direct = made or INP.source(self.project, a) is not None
            r = self.results(a) if self.results is not None and direct else INP.run(a.analysis_class, content, t, sets)
            if (a.analysis_class, view) == ("MULTIPLE_LOGISTIC_REGRESSION", "Logistic plot") and stored.n_rows != RV.CURVE_POINTS:
                view = "Logistic plot, data"
            out = RV.compute(a.analysis_class, view, content, t, sets, r, stored.x is not None, k)
            if a.analysis_class == "PCA" and view in ("PC scores", "Loadings", "Biplot", "Eigenvectors",
                                                                "Var vs PC correlation"):
                self._oriented(a, content, t, sets, r, out)
        except NotImplementedError:
            raise
        except (ValueError, ArithmeticError, LookupError) as e:
            raise RV.NoView(f"{a.title}: {e}") from e
        return _filled(stored, out, t)


def _number(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _text(v) -> str:
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return ""
    return v if isinstance(v, str) else repr(float(v))


def _filled(stored: DataTable, out: dict, source: DataTable | None = None) -> DataTable:
    """The stored sheet with new values: its data sets by name, or in order when one was renamed. A variable of
    the analysed table that Prism lists beside the results (it colours the points) is taken from the table."""
    names, new = [d.title or "" for d in stored.datasets], out["sets"]
    titles = [t or "" for t, _ in new]
    if len(set(titles)) == len(titles) and set(names) <= set(titles):
        pick = [titles.index(n) for n in names]
    elif len(names) == len(new):
        pick = list(range(len(names)))
    else:  # data sets added or removed: the ones that are left (an untitled one, where some were added, by its place)
        pick = [titles.index(n) if titles.count(n) == 1 else i if not n and len(new) > len(names) else None
                for i, n in enumerate(names)]
    n = max([len(c) for _, subs in new for c in subs] + [len(out["x"] or [])], default=0)

    def cells(c):
        return [_text(v) for v in c] + [""] * (n - len(c))

    def filled(d: DataSet, subs) -> DataSet:
        subs = limits_of(subs) if d.role == "Y" and stored.data_format == LIMITS else subs
        return replace(d, subcolumns=[cells(c) for c in subs], cell_attributes={}, generated=None)

    beside = {d.title: d.subcolumns[0] for d in source.datasets if d.title and d.subcolumns} \
        if source is not None and source.kind == "multivariable" else {}
    sets = []
    for d, i in zip(stored.datasets, pick, strict=True):
        if i is not None:
            sets.append(filled(d, new[i][1]))
        elif d.title in beside and not any(beside[d.title][n:]):
            sets.append(filled(d, [beside[d.title][:n]]))
    if not sets:
        raise RV.NoView("none of the plotted data sets is in the results any more")
    x = stored.x if out["x"] is None or stored.x is None else filled(stored.x, [out["x"]])
    width = max(len(d.subcolumns) for d in sets)
    return replace(stored, datasets=sets, x=x, n_rows=n, replicates=width if stored.data_format == "y_replicates"
                   else stored.replicates, row_titles=stored.row_titles if n == stored.n_rows else None)
