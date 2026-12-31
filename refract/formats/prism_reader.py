"""Read a .prism / .prismt bundle into the document model.

Column mapping (prismbinder §5, verified on every local table): row titles,
then X (unless it is a generated series), then each data set's subcolumns in
`dataSets` order. The table's `dataFormat` decides the subcolumn count; the
data sets' own formats can disagree with it.
"""

from __future__ import annotations

import csv
import io
import json
import zlib
from itertools import islice, zip_longest
from typing import Any

from ..model.document import (
    LIMITS,
    Analysis,
    DataSet,
    DataTable,
    Graph,
    InfoSheet,
    Project,
    limits_of,
    subcolumns_for,
)
from . import cellmeta
from .zipio import ZipArchive


def _rows(spec: str) -> range:
    """'34' -> 34..34, '0~1' -> 0..1"""
    if "~" in spec:
        a, b = spec.split("~")
        return range(int(a), int(b) + 1)
    return range(int(spec), int(spec) + 1)


def _title(j: dict) -> str | None:
    t = j.get("title")
    if isinstance(t, dict):
        return t.get("string")
    return t


def _plain(v) -> str:
    """A stored text: plain, or rich text {"string", "version", "formatting"} (Prism 11.1)."""
    if isinstance(v, dict):
        v = v.get("string")
    return v if isinstance(v, str) else ("" if v is None else str(v))


def _subcolumn_titles(j: dict) -> list[list[str]]:
    """A nested table's subcolumn titles, [data set][subcolumn] ("" where none is stored)."""
    out: list[list[str]] = []
    for e in j.get("titles") or []:
        c = e.get("column") if isinstance(e, dict) else None
        if not isinstance(c, int) or c < 0:
            continue
        while len(out) <= c:
            out.append([])
        for r in e.get("replicates") or []:
            k = r.get("replicate") if isinstance(r, dict) else None
            if isinstance(k, int) and k >= 0:
                out[c].extend([""] * (k + 1 - len(out[c])))
                out[c][k] = _plain(r.get("name"))
    return out


def _replicate_specs(j: dict) -> list[tuple[list[int], dict]]:
    """[(subcolumn indexes, replicate dict)] for both `replicates` and
    `replicate ranges` encodings."""
    if "replicate ranges" in j:
        out = []
        for rr in j["replicate ranges"]:
            subs = list(_rows(rr["range"]))
            out.append((subs, rr["replicate"]))
        return out
    return [([k], r) for k, r in enumerate(j.get("replicates", []))]


def _cell_meta(j: dict) -> dict:
    """DataSet keyword arguments: per-cell attributes, alignments and text
    formats ((subcolumn, row) keys) from every replicate (refract.formats.cellmeta)."""
    attrs: dict[tuple[int, int], set[str]] = {}
    align: dict[tuple[int, int], object] = {}
    text: dict[tuple[int, int], object] = {}
    for subs, rep in _replicate_specs(j):
        d = cellmeta.decode(rep)
        for s in subs:
            for r, v in d["cellAttributes"].items():
                attrs.setdefault((s, r), set()).update(v)
            for r, v in d["cellAlignments"].items():
                align[(s, r)] = v
            for r, v in d["cellTextFormats"].items():
                text[(s, r)] = v
    return {"cell_attributes": attrs, "cell_alignments": align, "cell_text_formats": text}


def _series(j: dict) -> dict[str, float] | None:
    for _, rep in _replicate_specs(j):
        if rep.get("@class") == "SeriesReplicate":
            return {"start": float(rep["startValue"]), "interval": float(rep["interval"])}
    return None


def read_csv(data: bytes) -> list[list[str]]:
    if not data:
        return []
    return list(csv.reader(io.StringIO(data.decode("utf-8"), newline="")))


def _columns(data: bytes, width: int | None, height: int | None):
    rows = csv.reader(io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", newline=""))
    columns = []
    count = 0
    while batch := list(islice(rows, 2048)):
        if height is not None:
            batch = batch[:max(0, height - count)]
        for i, cells in enumerate(zip_longest(*batch, fillvalue="")):
            if width is not None and i >= width:
                break
            if i == len(columns):
                columns.append([""] * count)
            columns[i].extend(cells)
        count += len(batch)
        for column in columns:
            if len(column) < count:
                column.extend([""] * (count - len(column)))
    if height is not None and height > count:
        for column in columns:
            column.extend([""] * (height - count))
    return columns, count


def _cv_of_sd(subs: list[list[str]]) -> list[list[str]]:
    """A result sheet of means and %CV: Prism stores the SD there and shows the %CV (E-row-cv).
    In a data table the typed %CV itself is stored."""
    def cv(mean: str, sd: str) -> str:
        try:
            return repr(100 * float(sd) / abs(float(mean)))
        except (ValueError, ZeroDivisionError):
            return ""

    return [subs[0], [cv(m, s) for m, s in zip(subs[0], subs[1], strict=True)], *subs[2:]]


def read_table(arc: ZipArchive, sheet_uid: str, warnings: list[str]) -> DataTable:
    sheet = json.loads(arc.read(f"data/sheets/{sheet_uid}/sheet.json"))
    t = sheet["table"]
    tuid = t["uid"]
    path = f"data/tables/{tuid}/content.json"
    if arc.has(path):
        content = json.loads(arc.read(path))
    else:  # an empty table has no storage folder (seen in Prism-saved documents)
        content = {"numberOfRows": 0, "numberOfColumns": 0}
        warnings.append(f"table {tuid}: no content.json (empty table)")
    data_path = f"data/tables/{tuid}/data.csv"
    data = arc.read(data_path) if arc.has(data_path) else b""
    # Store columns directly. Only a small batch of CSV rows is live at a time.
    columns, count = _columns(data, content.get("numberOfColumns"), content.get("numberOfRows"))
    n_rows = content.get("numberOfRows", count)
    n_cols = content.get("numberOfColumns", len(columns))
    col = 0

    def take(k: int) -> list[list[str]]:
        nonlocal col
        subs = [columns[i] if i < len(columns) else [""] * n_rows for i in range(col, col + k)]
        col += k
        return subs

    def load(uid: str) -> dict:
        return json.loads(arc.read(f"data/sets/{uid}.json"))

    replicates = int(t.get("replicatesCount", 1) or 1)
    k = subcolumns_for(t["dataFormat"], replicates)
    rt = x = st = None
    if t.get("rowTitlesDataSet"):
        j = load(t["rowTitlesDataSet"])
        rt = DataSet(_title(j), take(1), "RT", j.get("format"), j["uid"], j.get("fenID"), raw=j, **_cell_meta(j))
    if t.get("xDataSet"):
        j = load(t["xDataSet"])
        series = _series(j) if (j.get("format") == "series" or t.get("xDataSetFormat") == "series") else None
        if series is not None:
            x = DataSet(_title(j), [], "X", "series", j["uid"], j.get("fenID"), generated=series, raw=j)
        else:
            xk = subcolumns_for(t.get("xDataSetFormat") or j.get("format") or "y_single")
            x = DataSet(_title(j), take(xk), "X", j.get("format"), j["uid"], j.get("fenID"), raw=j, **_cell_meta(j))
    if t.get("subcolumnTitlesDataSet"):
        j = load(t["subcolumnTitlesDataSet"])
        st = DataSet(_title(j), _subcolumn_titles(j), "SUBTITLES", j.get("format"), j["uid"], j.get("fenID"), raw=j)
    datasets = []
    for uid in t["dataSets"]:
        j = load(uid)
        subs = take(k)
        if t["dataFormat"] == LIMITS:
            subs = limits_of(subs)
        elif t["dataFormat"].startswith("y_cv") and t.get("format") == "view":
            subs = _cv_of_sd(subs)
        ds = DataSet(_title(j), subs, "Y", j.get("format"), uid, j.get("fenID"), raw=j, **_cell_meta(j))
        vs = j.get("valuesStorageData")
        if isinstance(vs, dict):
            expr = vs.get("expression") or vs.get("formula") or json.dumps(vs)[:200]
            ds.formula = str(expr)
        datasets.append(ds)
    if st is not None:  # a default name ("<data set title> <n>") is no title of its own: it follows the data set's
        for c, names in enumerate(st.subcolumns[:len(datasets)]):
            for r, name in enumerate(names):
                if name == f"{datasets[c].title or ''} {r + 1}":
                    names[r] = ""
    # Prism leaves out the last data set's empty subcolumns; a table without storage holds no columns
    if not (n_cols <= col < n_cols + k) and arc.has(path):
        warnings.append(f"{sheet.get('title')}: column mapping used {col} of {n_cols} columns")
    return DataTable(
        title=sheet.get("title", ""), kind=t["format"], data_format=t["dataFormat"], datasets=datasets,
        n_rows=n_rows, replicates=replicates, row_titles=rt, x=x, subcolumn_titles=st,
        sheet_uid=sheet_uid, table_uid=tuid, is_result="ANALYSIS_VIEW" in sheet.get("flags", []), raw_sheet=sheet,
    )


def read_prism(path_or_bytes: str | bytes, include_results: bool = False) -> Project:
    arc = ZipArchive.from_bytes(path_or_bytes) if isinstance(path_or_bytes, bytes) else ZipArchive.open(path_or_bytes)
    check_parts(arc)
    return read_archive(arc, include_results)


def check_parts(arc: ZipArchive) -> None:
    """Refuse a bundle with a damaged JSON part: some are read only when a sheet is shown. (Refract's own
    parts are left to their readers, which do without them.)"""
    if not arc.has("document.json"):
        raise ValueError("it has no document.json: the file is damaged, or not a Prism document")
    for n in arc.names():
        if not n.endswith(".json") or n.startswith("x-refract/"):
            continue
        try:
            good = isinstance(json.loads(arc.read(n)), dict)
        except (ValueError, zlib.error):
            good = False
        if not good:
            raise ValueError(f"the file is damaged: its part {n} is not readable")


def _count_analysed(a: Analysis, tables: list[DataTable]) -> None:
    """Prism counts the data sets of its table; where Refract counts those an analysis reads (the compared
    ones and the results, stats.inputs.refs_by_table), an analysis of some data sets is turned to that count.
    analysis_writer._fill_compared turns it back."""
    from ..stats import inputs as INP

    content = a.parameters.get("content")
    t = next((t for t in tables if t.sheet_uid and t.sheet_uid in a.input_sheets), None)
    if a.all_data or t is None or not isinstance(content, dict):
        return
    uids = [d.uid for d in t.datasets]
    read = [u for u in a.input_datasets if u in uids]
    if read == uids[:len(read)] or INP.refs_by_table(a.analysis_class, content, t, [uids.index(u) for u in read]):
        return

    def turn(o) -> None:
        if isinstance(o, dict):
            c = o.get("col")
            if isinstance(c, dict) and c.get("uid") in read and isinstance(c.get("idx"), int):
                c["idx"] = read.index(c["uid"])
            elif isinstance(c, dict) and c.get("uid") in uids and isinstance(c.get("idx"), int):
                c["idx"] = None  # not analysed any more: to be chosen again
            for v in o.values():
                turn(v)
        elif isinstance(o, list):
            for v in o:
                turn(v)

    design = compared_of(content)
    if a.analysis_class in BY_ANALYSED:
        # Prism names these by their place in the table, but compares those at the same place among the analysed
        # ones: what it shows is what is read (E-compared-count)
        sets = {d.uid: d for d in t.datasets}
        for col in compared_columns(design):
            if isinstance(col.get("idx"), int) and 0 <= col["idx"] < len(read):
                d = sets[read[col["idx"]]]
                col.update(uid=d.uid, title=d.title)
    turn(design)
    pairs = design.get("selectedPairIDList")
    if isinstance(pairs, list):
        alive = [p for p in pairs if not any(isinstance(q, dict) and (q.get("col") or {"idx": 0}).get("idx", 0) is None
                                             for q in (p if isinstance(p, list) else []))]
        design["selectedPairIDList"] = alive or pairs
    turn(a.results.get("content"))


# whose chosen data sets Prism 11.1 checks by the place in the table and computes by the place among the analysed ones;
# past the last of these it crashes. So these are written counting the analysed ones: computed right, or left out
# (analysis_writer.compared_otherwise says which)
BY_ANALYSED = {"TWO_WAY_ANOVA", "THREE_WAY_ANOVA"}


def compared_columns(design: dict) -> list[dict]:
    """The data-set references of a pairwiseDesign: its control's, then its chosen pairs'."""
    pairs = design.get("selectedPairIDList")
    refs = [design.get("controlID"), *(q for p in (pairs if isinstance(pairs, list) else []) if isinstance(p, list) for q in p)]
    return [r["col"] for r in refs if isinstance(r, dict) and isinstance(r.get("col"), dict)]


def compared_of(content: dict) -> dict:
    """The pairwiseDesign of an ANOVA's comparisons: its control and chosen pairs ({}: none)."""
    o = content
    for k in ("postTests", "pairwiseTests", "pairwiseDesign"):
        o = o.get(k) if isinstance(o, dict) else None
    return o if isinstance(o, dict) else {}


def read_archive(arc: ZipArchive, include_results: bool = False) -> Project:
    doc: dict[str, Any] = json.loads(arc.read("document.json"))
    sheets = doc.get("sheets", {})
    p = Project("prism", created_by=doc.get("createdBy", {}))
    uids = list(sheets.get("data", []))
    if include_results:
        listed = set(uids)
        uids += [n.split("/")[2] for n in arc.names()
                 if n.startswith("data/sheets/") and n.endswith("/sheet.json") and n.split("/")[2] not in listed]
    for u in uids:
        if arc.has(f"data/sheets/{u}/sheet.json"):
            p.tables.append(read_table(arc, u, p.warnings))
        else:
            p.warnings.append(f"data sheet {u} listed but missing")
    for u in sheets.get("info", []):
        n = f"info/{u}/sheet.json"
        if arc.has(n):
            j = json.loads(arc.read(n))
            p.infos.append(InfoSheet(_plain(j.get("title", "")),
                                     [(_plain(c.get("name", "")), _plain(c.get("value", ""))) for c in j.get("constants", [])],
                                     _plain(j.get("notesText", "")), u))
    for u in sheets.get("analyses", []):
        base = f"analyses/{u}"
        if not arc.has(f"{base}/sheet.json"):
            continue
        s = json.loads(arc.read(f"{base}/sheet.json"))
        params = json.loads(arc.read(f"{base}/parameters.json")) if arc.has(f"{base}/parameters.json") else {}
        results = json.loads(arc.read(f"{base}/results.json")) if arc.has(f"{base}/results.json") else {}
        p.analyses.append(Analysis(s.get("title", ""), s.get("analysisClass", ""), params, results,
                                   [x["uid"] for x in s.get("inputSheets", [])],
                                   [x["uid"] for x in s.get("inputDataSets", [])], u,
                                   bool(s.get("isAllDataAnalyzed"))))
        _count_analysed(p.analyses[-1], p.tables)
    for kind, target in (("graphs", p.graphs), ("layouts", p.layouts)):
        for u in sheets.get(kind, []):
            sj = f"{kind}/{u}/sheet.json"
            s = json.loads(arc.read(sj)) if arc.has(sj) else {}
            blob = arc.read(f"{kind}/{u}/data.bin") if arc.has(f"{kind}/{u}/data.bin") else None
            target.append(Graph(s.get("title", ""), s.get("inputDataSets", []), blob, u, s.get("fenID")))
    from . import native_graphs

    p.native_graphs = native_graphs.read(arc, p)
    p.native_layouts = native_graphs.read_layouts(arc, p)
    return p
