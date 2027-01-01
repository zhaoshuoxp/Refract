"""An open document: the project, its source bytes, the undo stack and what
has changed since it was opened or saved (docs/ui-spec.md §2, §4, §5)."""

from __future__ import annotations

import copy
import itertools
import json
import os
from dataclasses import dataclass, replace

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QUndoCommand, QUndoStack

from ..formats import analysis_writer as AW
from ..formats import bundle as B
from ..formats import bundle_builder as BB
from ..formats import native_graphs as NG
from ..formats import open_document
from ..formats import own_formats as OF
from ..formats import prism_writer as PW
from ..formats import pzfx_writer as XW
from ..formats import sheet_marks as SM
from ..formats.prism_reader import read_archive
from ..formats.zipio import ZipArchive, write_atomic
from ..model import dates
from ..model.document import (
    Analysis,
    DataSet,
    DataTable,
    Graph,
    LayoutItem,
    NativeGraph,
    NativeLayout,
    Project,
    to_number,
)
from ..render import formatting, graph_types, links, native
from ..render.formatting import rebased
from ..stats import catalog
from ..stats import inputs as INP
from ..stats import transforms as TR
from . import frozen_sheets as FS


def _for_plots(fmt: dict, g) -> dict:
    """A format for a Prism graph's own plots: the line joining a column graph's means, a data set of its own in
    Refract, is there the first plot's connecting line; a data set's lines of replicates are one plot, its first's."""
    sets = {}
    for k, f in (fmt.get("sets") or {}).items():
        s = g.series[int(k)] if str(k).isdigit() and int(k) < len(g.series) else None
        if s is not None and s.part_of is not None:
            continue
        if f and s is not None and s.kind == "line":
            c = f.get("line_color") or f.get("color")
            f = {**({"line_color": c} if c else {}), **({"line_width": f["line_width"]} if f.get("line_width") else {})}
        sets[k] = f
    return {**fmt, "sets": sets} if fmt.get("sets") else fmt


def _as_date(table: DataTable, ds: DataSet, text: str) -> str:
    """A date typed into an X column of dates, as the file keeps it (other text as typed)."""
    if ds is not table.x or not text.strip() or dates.kind_of(ds.format, ds.raw) != "date":
        return text
    d = dates.parse_date(text)
    return text if d is None else dates.stored(d) if ds.raw is not None else dates.shown(d)


def scale_of(g):
    """The clock of a graph's X axis when it is a scale of dates or elapsed times (graph_patch), else None."""
    return g.x_axis.clock if g.x_axis.notation in ("date", "time") else None


class UndoStack(QUndoStack):
    """An undo stack that first takes in what is still being typed (`settle`, set by the window): a command never
    starts, and nothing is undone, over a half typed text. What a view tries to change while a command runs is
    left out: a command inside another one would break the stack."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settler = None
        self.running = self._settling = False

    def settle(self) -> None:
        if self.settler is None or self._settling or self.running:
            return
        self._settling = True
        try:
            self.settler()
        finally:
            self._settling = False

    def _run(self, fn, *args) -> None:
        if self.running:
            return
        self.settle()
        self.running = True
        try:
            fn(*args)
        finally:
            self.running = False

    def push(self, command) -> None:
        self._run(super().push, command)

    def undo(self) -> None:
        self._run(super().undo)

    def redo(self) -> None:
        self._run(super().redo)

    def beginMacro(self, text: str) -> None:
        self.settle()
        super().beginMacro(text)


class Document(QObject):
    """Holds one project. `tableEdited(table)` fires after every change to a
    data table (edits, undo and redo alike); `sheetsChanged` when sheets are
    added or removed; `analysisChanged(analysis)` when an analysis's results
    computed here changed (its data or its parameters were edited)."""

    tableEdited = Signal(object)
    modifiedChanged = Signal(bool)
    sheetsChanged = Signal()
    analysisChanged = Signal(object)
    nativeGraphChanged = Signal(object)  # a Refract graph's options changed
    layoutChanged = Signal(object)  # a Refract layout's page or items changed
    marksChanged = Signal(object)  # a sheet's colour, notes or freezing changed (the sheet's object)
    prismGraphChanged = Signal(int)  # the formatting of a graph from the file changed (its index)

    def __init__(self, project: Project, path: str | None = None, source: bytes | None = None):
        super().__init__()
        self.project = project
        self.path = path
        self._source = source
        self.archive = ZipArchive.from_bytes(source) if source and project.source_format == "prism" else None
        self.undo = UndoStack(self)
        self.undo.cleanChanged.connect(self._clean_changed)
        self.edited: set[int] = set()  # id() of the tables edited since opening (graphs then autoscale)
        self._edit_count: dict[int, int] = {}  # id(table) -> changes made to it (edits, undo, redo)
        self._changed_cache: dict[int, tuple] = {}  # id(table) -> (archive, edit count, differs from the file)
        self._then_cache: dict = {}  # _same_in
        self._project_then: tuple[ZipArchive, Project] | None = None  # _keep_ranges
        self._ranges_then: dict[str, tuple[ZipArchive, list]] = {}
        self.created: dict[int, tuple[DataTable, list[DataSet] | None]] = {}  # id(analysis) -> its data, for new ones
        self.new_tables: dict[int, DataTable] = {}  # id -> tables created here
        self.tables_written: dict[int, str] = {}  # id(new table) -> its sheet uid in self.source
        # Keep the object alive until its saved sheet is removed, even if undo history is discarded.
        self.written: dict[int, Analysis] = {}
        self.written_content: dict[str, dict] = {}  # uid -> parameter content saved under it
        self._results: dict[int, dict] = {}  # id(analysis) -> results computed here
        # Refract graph uid -> its Prism copy in the bundle (removed when the graph goes)
        self.prism_copies = {g.uid: g.prism_uid for g in project.native_graphs if g.prism_uid}
        # Refract graph uid -> the survival analysis written for its Prism copy (removed with it)
        self.prism_companions = {g.uid: g.prism_analysis for g in project.native_graphs if g.prism_analysis}
        self._gone: set[str] = set()  # copies and companions a save took out of the file (still in project's lists)
        # Prism graphs and analyses whose stored ranges, curves and results are of older data (sheet_marks.read_stale)
        self._stale: set[str] = SM.read_stale(self.archive) if self.archive is not None else set()
        # the same of the Prism copies of Refract's graphs, which Prism may have drawn of older data
        self._stale_copies: set[str] = self._stale & set(self.prism_copies.values())
        self._stale -= self._stale_copies
        self._axes_read = SM.read_stale_axes(self.archive) if self.archive is not None else {}  # of those, Prism's ranges
        self._opened = self.archive  # the file as opened: what the results tables placed on its graphs show is of its data
        self._pages_then: list[tuple[str, list | None, list]] | None = None
        self._restored = SM.restore_clocks(self.archive, project) if self.archive is not None else []  # their units
        # Prism graphs gone stale here: the file as it last was current for them, with its analyses' parameters
        self._current_in: dict[str, tuple[ZipArchive, dict]] = {}
        self._title_looks: dict[str, dict[str, dict]] = {}  # data/sets entry -> title -> as the file had it
        self.last_report: list[str] = []  # what the last save could not write for Prism
        # formatting of graphs from the file (level A): overrides by graph uid, what the
        # source holds of them, and each blob as opened (every save patches from it)
        self.prism_formats: dict[str, dict] = {}
        self.prism_formats_written: dict[str, dict] = {}
        self.original_blobs = {g.uid: g.blob for g in project.graphs if g.uid and (g.blob or b"")[:8] == b"PCFFGRA4"}
        self._held_formats: set[str] = set()  # graphs whose formatting Prism's graph holds in part only (own_formats)
        self._texts_written: dict[str, dict] = {}  # their formatting with the linked texts as the file has them
        self._read_held_formats()
        # parameter content of the stored analyses as last saved (edits are written back)
        self.saved_params = {a.uid: copy.deepcopy(a.parameters.get("content")) for a in project.analyses if a.uid}
        project.name = project.name or (os.path.splitext(os.path.basename(path))[0] if path else "")
        self._marks: dict[int, tuple[object, SM.Marks]] = {}  # id(sheet's object) -> it, and what is marked on it
        self._marks_written: dict[int, tuple[object, SM.Marks]] = {}
        self._held_then: dict[int, dict] = {}  # id(sheet) -> what it was frozen with when the file was opened
        self._in_prism: set[str] = set()  # the graph sheets frozen in the file Prism opens as well
        self._read_marks()
        self.tableEdited.connect(self._recompute_for)
        # ng -> its starting format (the default colour scheme, set by the window); None: none
        self.new_graph_format = None
        # a table -> (type, plot option, options) for a graph that would wait for its type; None: it waits
        self.new_graph_type = None
        # what was taken from Prism on opening (graphs changed or deleted there; refract.render.prism_sync)
        self.sync_report: list[str] = self._sync_from_prism()

    def _clean_changed(self, clean: bool) -> None:
        self.modifiedChanged.emit(not clean)

    @classmethod
    def new(cls) -> Document:
        """An empty project (an info sheet, no tables), not yet saved."""
        b = BB.BundleBuilder()
        b.add_info()
        data = b.build().to_bytes()
        return cls(open_document(data), None, data)

    @classmethod
    def open(cls, path: str) -> Document:
        with open(path, "rb") as f:
            data = f.read()
        return cls(open_document(data), path, data)

    @property
    def source(self) -> bytes | None:
        """Materialize saved bytes only for consumers that explicitly need a flat buffer."""
        if self._source is None and self.archive is not None:
            return self.archive.to_bytes()
        return self._source

    @property
    def name(self) -> str:
        return os.path.basename(self.path) if self.path else "Untitled"

    @property
    def modified(self) -> bool:
        return not self.undo.isClean()

    def can_save(self) -> bool:
        """.prism sources take every edit; .pzfx sources their table edits in
        place (save_pzfx), anything else after Save As .prism (convert)."""
        return self.project.source_format in ("prism", "pzfx") and (self.archive is not None or self._source is not None)

    @property
    def is_pzfx(self) -> bool:
        return self.project.source_format == "pzfx"

    def pzfx_blockers(self) -> list[str]:
        """What a .pzfx file cannot hold of this document (it keeps graphs,
        analyses and layouts in a binary part Refract does not write)."""
        out = []
        live = {id(t) for t in self.project.tables}
        if any(k in live for k in self.new_tables):
            out.append("data tables made in Refract")
        if any(id(a) in self.created for a in self.project.analyses):
            out.append("analyses made in Refract")
        if self.project.native_graphs:
            out.append("graphs made in Refract")
        if self.project.native_layouts:
            out.append("layouts made in Refract")
        if any(m != SM.NONE for _o, m in self._marks.values()):
            out.append("colours, notes and freezing of sheets")
        return out

    def convert_loss(self) -> list[str]:
        """What Save As .prism leaves behind of a .pzfx source: Prism's
        graphs, analyses and layouts live in its binary Template."""
        if not self.is_pzfx:
            return []
        out = []
        if self.project.graphs:
            out.append("Prism's graphs, analyses and layouts of the .pzfx file: they are stored in a binary part "
                       "Refract cannot convert yet")
        if len(self.project.infos) > 1:
            out.append(f"info sheets after the first ({len(self.project.infos) - 1})")
        dropped = [t.title for t in self.project.tables if not t.is_result and PW.x_error_dropped(t)]
        if dropped:
            out.append("X error values of " + ", ".join(dropped) + ": a .prism file written here holds X values only")
        return out

    def save(self, path: str | None = None, *, run=None) -> list[str]:
        """Write the edits into the original bundle (everything else stays
        byte-identical). Returns the bundle entries that were rewritten. A
        .pzfx source is saved in place to a .pzfx target (table edits only,
        PzfxUnsupported otherwise) and converted for a .prism one."""
        if not self.can_save():
            raise NotImplementedError("saving is supported for .prism and .pzfx files")
        target = path or self.path
        if not target:
            raise ValueError("a new project needs a file name (Save As)")
        if str(target).lower().endswith(".pzfx") and not self.is_pzfx:  # never a .prism file under a .pzfx name
            raise XW.PzfxUnsupported("Refract writes a .pzfx file only from the .pzfx file it was opened from (its data "
                                     "tables); a new project, a .prism file and everything made in Refract need Save As .prism")
        state = self._save_state()
        try:
            touched, converted = self._save(target) if run is None else run(lambda: self._save(target))
        except BaseException:  # nothing was written: what is recorded as saved must not change either
            self._restore_state(state)
            raise

        # Only the calling GUI thread changes Qt objects, after the file is committed.
        if state["format"] != self.project.source_format:
            self.sheetsChanged.emit()
        for table in converted:
            self.tableEdited.emit(table)
        self.undo.setClean()
        return touched

    # what a save records of the file it writes: restored when the save fails
    _SAVE_STATE = ("_source", "path", "archive", "new_tables", "tables_written", "written", "written_content",
                   "prism_copies", "prism_companions", "last_report", "prism_formats", "prism_formats_written",
                   "original_blobs", "saved_params", "_marks_written", "_in_prism", "_gone", "_stale", "_stale_copies", "_current_in", "_held_formats", "_texts_written", "_title_looks")

    @staticmethod
    def _held(attrs: dict) -> dict:
        """Attributes with their lists, dicts and sets copied one level (what a save rebinds or edits)."""
        return {k: (v, copy.copy(v) if isinstance(v, list | dict | set) else None) for k, v in attrs.items()}

    @staticmethod
    def _put_back(held: dict) -> dict:
        """The attributes as they were held: each container the same object, with its contents restored."""
        out = {}
        for k, (v, was) in held.items():
            if isinstance(v, list):
                v[:] = was
            elif isinstance(v, dict | set):
                v.clear()
                v.update(was)
            out[k] = v
        return out

    def _save_state(self) -> dict:
        """Everything a save changes besides the file: this document's records
        of what the source holds and the bundle identities of the project's
        sheets (uids given to new tables, analyses and graphs)."""
        p = self.project
        objs: list = [p, *p.infos, *p.analyses, *p.native_graphs, *p.graphs]
        tables = {id(t): t for t in [*p.tables, *self.new_tables.values()]}
        for t in tables.values():
            objs += [t, *(d for d in (t.row_titles, t.x, t.subcolumn_titles, *t.datasets) if d is not None)]
        return {"mine": self._held({k: getattr(self, k) for k in self._SAVE_STATE}), "format": p.source_format,
                "objects": [(o, self._held(vars(o))) for o in objs]}

    def _restore_state(self, state: dict) -> None:
        converted = self.project.source_format != state["format"]
        for k, v in self._put_back(state["mine"]).items():
            setattr(self, k, v)
        for o, held in state["objects"]:
            was = self._put_back(held)
            vars(o).clear()
            vars(o).update(was)
        if converted:  # a .pzfx document a failed Save As .prism had begun to convert
            self.sheetsChanged.emit()

    def _save(self, target: str) -> tuple[list[str], list[DataTable]]:
        converted = []
        self.project.name = os.path.splitext(os.path.basename(target))[0]
        if self.is_pzfx:
            if str(target).lower().endswith(".pzfx"):
                return self._save_pzfx(target), []
            converted = [t for t in self.project.tables if not t.is_result and PW.x_error_dropped(t)]
            self._convert_to_prism()
        arc = self.archive.fork()
        stale = self._stale_now()
        copies = {ng.prism_uid for ng in self.project.native_graphs
                  if ng.prism_uid and (ng.prism_uid in self._stale_copies or self._differs_from_saved(ng.table))}
        touched = PW.update_project(arc, self.project, self._kept_results())
        self._table_notes: list[str] = []
        touched += self._write_tables(arc)
        touched += self._write_title_looks(arc)
        touched += SM.write_restored(arc, self._restored)
        drawn = dict(self.saved_params)  # the parameters behind what Prism drew: _write_analyses records the new ones
        touched += self._write_analyses(arc)  # a survival graph may plot one of these
        touched += self._write_prism_graphs(arc)
        self.last_report[:0] = self._table_notes
        touched += self._write_prism_formats(arc)
        touched += self._write_letters(arc)
        touched += self._write_placed_tables(arc)
        self._record_prism_bases(arc)
        touched += self._write_native_graphs(arc)
        touched += self._write_marks(arc)
        notes = [(a.title, AW.compared_otherwise(arc, a.uid)) for a in self.project.analyses if a.uid]
        self.last_report += [f"{title}: {note}" for title, note in notes if note]
        touched += self._write_held_formats(arc)
        for u in stale - self._stale:
            self._current_in[u] = (self.archive, drawn)
        self._current_in = {u: v for u, v in self._current_in.items() if u in stale}
        self._stale, self._stale_copies = stale, copies
        axes = {g.uid: self._prism_ranges(g.uid) for g in self.project.graphs if g.uid in stale}
        if SM.write_stale(arc, (stale | copies) - self._gone, axes):
            touched.append(SM.STALE)
        if SM.write_clocks(arc, self.project):
            touched.append(SM.CLOCKS)
        write_atomic(target, arc)
        self.archive, self.path, self._source = arc, target, None
        self._changed_cache.clear()
        self._sheets_cache = None
        return touched, converted

    def _write_title_looks(self, arc: ZipArchive) -> list[str]:
        """The looks of a data set's title (a gene's name in italics) are kept in the file only: the ones a
        renaming or a deletion takes away are remembered, and written again with the title they belong to."""
        def title(a: ZipArchive, name: str):
            raw = a.read(name) if a.has(name) else b""
            return json.loads(raw).get("title") if b'"formatting"' in raw or name in self._title_looks and raw else None

        for name in self.archive.names():
            if name.startswith("data/sets/") and name.endswith(".json"):
                was = title(self.archive, name)
                if isinstance(was, dict) and was.get("formatting") and title(arc, name) != was:
                    self._title_looks.setdefault(name, {})[was.get("string") or ""] = was
        touched = []
        for name, looks in self._title_looks.items():
            if not arc.has(name):
                continue
            now = title(arc, name)
            was = looks.get((now.get("string") if isinstance(now, dict) else now) or "")
            if was is not None and now != was:
                B.edit_json(arc, name, lambda j, was=was: j.update(title=was))
                touched.append(name)
        return touched

    def _stale_now(self) -> set[str]:
        """The Prism graphs and analyses whose stored ranges, curves and results a save leaves out of date."""
        p = self.project
        back = {p.graphs[i].uid for i in range(len(p.graphs)) if p.graphs[i].uid in self._current_in and self._as_drawn(i)}
        back |= {a.uid for a in p.analyses if a.uid in self._current_in and self._computed_from(a)}
        out = self._stale - back
        if self.edited or any(a.parameters.get("content") != self.saved_params.get(a.uid) for a in p.analyses if a.uid):
            out |= {a.uid for a in p.analyses if a.uid and not self.is_new(a) and self._moved_on(a, {id(a)})}
            hidden = self.prism_copy_uids()
            for i, g in enumerate(p.graphs):
                if not g.uid or g.uid in hidden or g.uid in out:
                    continue
                try:
                    moved = self._prism_graph_edited(i)
                except Exception:  # noqa: BLE001, S112 - a graph that cannot be read does not stop a save
                    continue
                if moved:
                    out.add(g.uid)
        return out

    def _save_pzfx(self, target: str) -> list[str]:
        blockers = self.pzfx_blockers()
        if blockers:
            raise XW.PzfxUnsupported("a .pzfx file holds edits to its data tables only; "
                                     + ", ".join(blockers) + " need Save As .prism")
        out, touched = XW.save_pzfx(self.source, self.project)
        write_atomic(target, out)  # whole or not at all: the file that was there survives a failed write
        self._source, self.path = out, target
        self.last_report = []
        return touched

    def _convert_to_prism(self) -> None:
        """Turn this .pzfx document into a .prism one: a new bundle with the
        first info sheet; every data table becomes a new table, inserted by
        the save that follows (cells as typed, excluded values kept)."""
        info = self.project.infos[0] if self.project.infos else None
        b = BB.BundleBuilder(creator_name="Refract")
        if info is not None:
            b.add_info(info.title or "Project info 1", info.constants, info.notes)
        else:
            b.add_info()
        for t in self.project.tables:  # check everything first: a refused save changes nothing
            if t.is_result:
                continue
            if t.data_format != "y_replicates" and t.data_format not in BB.SUBCOLS:
                raise XW.PzfxUnsupported(f"{t.title}: its data format ({t.data_format}) cannot be written to .prism yet")
            xs = t.x.subcolumns[0] if t.x is not None and t.x.subcolumns else []
            if any(c.strip() and to_number(c) is None for c in xs) and t.x_clock() is None:
                raise XW.PzfxUnsupported(f"{t.title}: X values that are not numbers cannot be written to .prism")
        self.archive = b.build()
        if info is not None:  # its colour and notes go with it
            info.uid = next((n.split("/")[1] for n in self.archive.names()
                             if n.startswith("info/") and n.endswith("/sheet.json")), None)
        self._source = None
        self.project.source_format = "prism"
        self.project.graphs = []  # the Template: not carried over (convert_loss)
        for t in self.project.tables:
            if not t.is_result:
                PW.settle_dates(t)
                t.table_uid = None
                self.new_tables[id(t)] = t
        self.original_blobs = {}

    def _write_tables(self, arc: ZipArchive) -> list[str]:
        """Tables created here: inserted into the bundle (their later edits are
        then saved like any other table's), removed again when undone."""
        live = {id(t) for t in self.project.tables}
        add = [t for k, t in self.new_tables.items() if k in live and k not in self.tables_written]
        drop = [k for k in self.tables_written if k not in live]
        if not (add or drop):
            return []
        touched: list[str] = []
        for k in drop:
            BB.remove_table(arc, self.tables_written.pop(k))
            PW.forget(self.new_tables.pop(k))
            touched.append("data/")
        for t in add:
            uid = PW.insert_new_table(arc, t, getattr(self, "_table_notes", None))  # told what the bundle cannot hold
            self.tables_written[id(t)] = uid
            touched.append(f"data/sheets/{uid}/")
        return touched + ["document.json"]

    def add_table(self, table: DataTable, with_graph: bool = True, graph_style: str | None = None) -> DataTable:
        """A new data table at the end of the data tables, with its graph (as
        Prism makes one); one undo step. graph_style "" leaves the graph's
        type to be chosen (the window's new tables: Change Graph Type)."""
        names = {t.title for t in self.project.tables}
        base, n = table.title, 2
        while table.title in names:
            table.title, n = f"{base} ({n})", n + 1
        ng = native.default_for(table) if with_graph else None
        if ng is not None and graph_style is not None:
            self._start_as(ng, graph_style)
        if ng is not None and self.new_graph_format is not None:
            ng.format = self.new_graph_format(ng) or {}
        self.undo.beginMacro(f"New table: {table.title}")
        self.undo.push(_AddTable(self, table))
        if ng is not None:
            self.undo.push(_AddNative(self, ng))
        self.undo.endMacro()
        return table

    # ------------------------------------------------------ Refract graphs
    def add_native_graph(self, table: DataTable, title: str | None = None,
                         style: str | None = None) -> NativeGraph | None:
        ng = native.default_for(table)
        if ng is None:
            return None
        if style is not None:
            self._start_as(ng, style)
        if self.new_graph_format is not None:
            ng.format = self.new_graph_format(ng) or {}
        names = {g.title for g in self.project.graphs} | {g.title for g in self.project.native_graphs}
        base = title or table.title
        ng.title, n = base, 2
        while ng.title in names:
            ng.title, n = f"{base} ({n})", n + 1
        self.undo.push(_AddNative(self, ng))
        return ng

    def _start_as(self, ng, style: str) -> None:
        ng.style = style
        if not style and self.new_graph_type is not None:
            ng.style, plot, ng.options = self.new_graph_type(ng.table)
            ng.error = plot or ""

    def _comparisons(self, ng, row_map=None):
        """Identify a bracket by source analysis, column objects and original table row."""
        try:
            graph = native.graph(self.project, ng, self.results, self.source_of)
        except NotImplementedError:
            return []
        found = native.star_source(self.project, ng, self.results, self.source_of)
        if not found:
            return []
        sets = ng.table.datasets
        keys = []
        for bracket in graph.significance:
            i, j, row = bracket["comparison"]
            if row_map and row is not None:
                row = row_map(row)
            keys.append((id(found[0]), id(sets[i]), id(sets[j]), row))
        return keys

    def _bracket_edits(self, table, row_map=None):
        return [(ng, self._comparisons(ng, row_map)) for ng in self.project.native_graphs
                if ng.table is table and any(str(k).startswith(("sig.", "bracket.")) for k in (
                    *ng.format.get("texts", {}), *ng.format.get("locked", []), *itertools.chain(*ng.format.get("groups", []))))]

    def _follow_brackets(self, edits):
        for ng, old in edits:
            now = {pair: i for i, pair in enumerate(self._comparisons(ng))}

            def new(key, old=old, now=now):
                kind, _, index = key.partition(".")
                if kind not in ("sig", "bracket") or not index.isdigit():
                    return key
                i = int(index)
                return f"{kind}.{now[old[i]]}" if i < len(old) and old[i] in now else None

            fmt = formatting.rekeyed(ng.format, new)
            if fmt != ng.format:
                self.set_native_options(ng, format=fmt)

    def _push_with_brackets(self, command, edits):
        if not edits:
            self.undo.push(command)
            return
        self.undo.beginMacro(command.text())
        try:
            self.undo.push(command)
            self._follow_brackets(edits)
        finally:
            self.undo.endMacro()

    def set_native_options(self, ng: NativeGraph, **options) -> bool:
        base = ng.format
        self.undo.settle()
        if "format" in options and ng.format is not base:  # a text was still being typed: both changes
            options["format"] = rebased(options["format"], base, ng.format)
        if "style" in options and options["style"] != ng.style:  # each data set keeps its look
            n, kind = len(ng.table.datasets), ng.table.kind
            was, now = graph_types.places(ng.style, kind, n), graph_types.places(options["style"], kind, n)
            if was != now and options.get("format", ng.format) == ng.format and ng.format:
                options["format"] = _remap_format(ng.format, graph_types.moved(was, now))
        before = {k: getattr(ng, k) for k in options}
        if before == options:
            return False
        edits = self._bracket_edits(ng.table) if options.keys() & {"show_ns", "style"} else []
        self._push_with_brackets(_NativeOptions(self, ng, before, dict(options)), edits)
        return True

    def _prism_signature(self, ng: NativeGraph, source: str | None = None) -> str:
        """What the Prism copy is written from; `source`: the analysis whose
        results it plots, when it reuses the table's own (survival)."""
        import json as _json

        t = ng.table
        d = {"title": ng.format.get("title", ng.title), "style": ng.style, "error": ng.error,
             "format": links.resolved(ng.format, self.project, t, self.results, self.project.name),
             "table": t.sheet_uid, "sets": [d.uid for d in t.datasets]}
        if t.kind == "multivariable":
            d["options"] = ng.options
        if source:
            d["analysis"] = source
        return _json.dumps(d, sort_keys=True)

    def _sync_from_prism(self) -> list[str]:
        """Keep each Refract graph and its Prism graph one graph (refract.
        render.prism_sync): a graph deleted in Prism goes, one changed there
        takes the changes. Returns what was done, in words."""
        from ..formats import survival_writer as SW
        from ..render import prism_sync as PSY

        report: list[str] = []
        if not self.project.native_graphs:
            return report
        index = {g.uid: i for i, g in enumerate(self.project.graphs) if g.uid}
        keep = []
        for ng in self.project.native_graphs:
            if not ng.prism_uid:
                keep.append(ng)
                continue
            i = index.get(ng.prism_uid)
            if i is None:  # deleted in Prism
                report.append(f"{ng.title}: deleted in Prism, so deleted here too")
                self.prism_copies.pop(ng.uid, None)
                continue
            keep.append(ng)
            if not ng.prism_base:
                continue
            now = PSY.summary(self.project, i)
            if now is None or now == ng.prism_base:
                continue
            took = PSY.apply(ng, ng.prism_base, now)
            ng.prism_base = now
            own = None
            if ng.table.kind == "survival" and self.archive is not None:
                found = SW.find_analysis(self.archive, ng.table, set(self.prism_companions.values()))
                own = found[0] if found else None
            ng.prism_sig = self._prism_signature(ng, own)  # Prism's graph stays as Prism left it
            if took:
                report.append(f"{ng.title}: changed in Prism; taken here: " + ", ".join(took))
        self.project.native_graphs[:] = keep
        return report

    def _write_mv_graph(self, arc, ng, gtype, exists: bool, report: list[str]) -> str | None:
        """A bubble or scatter graph of a Multiple-variables table written as
        Prism's MV graph (refract.formats.mv_writer); the new sheet's uid."""
        from ..formats import graph_transplant as GT
        from ..formats import mv_writer as MW
        from ..render import graph_types as GTY
        from ..render import qt as Q

        if gtype.key not in ("mv_bubble", "mv_scatter"):
            report.append(f"{ng.title}: graph type \u201c{gtype.label}\u201d is not written as a Prism graph "
                          "(Prism's graphs of a Multiple-variables table are bubble and scatter graphs); Refract keeps it")
            return None
        try:
            x, y, color, size = GTY.scatter_variables(ng.table, ng.options, gtype.key == "mv_bubble")
        except NotImplementedError as e:
            report.append(f"{ng.title}: {e}")
            if exists:
                self._gone.add(ng.prism_uid)
                GT.remove_graph(arc, ng.prism_uid)
                self.prism_copies.pop(ng.uid, None)
                ng.prism_uid = ng.prism_sig = None
            return None
        g = native.graph(self.project, ng, self.results, self.source_of)
        shown = [s for s in g.series if s.xs]
        colors = {s.title: s.fill for s in shown} if color is not None else {}
        single = shown[0].fill if shown else (0, 0, 0, 255)
        left, top, right, bottom = Q.layout(g).plot
        numeric = color is not None and GTY.variables(ng.table)[color][1]
        graph = MW.graph_json(ng.table, ng.format.get("title", ng.title), x, y, color, size, colors, single,
                              Q.resolve_axes(g), (right - left, bottom - top),
                              (GTY.BUBBLE_SMALLEST, GTY.BUBBLE_LARGEST) if size is not None
                              else (shown[0].symbol_size if shown else 6.0, 0.0), numeric)
        if exists:
            self._gone.add(ng.prism_uid)
            GT.remove_graph(arc, ng.prism_uid)
        return MW.add_graph(arc, ng.format.get("title", ng.title), graph)

    def _record_prism_bases(self, arc: ZipArchive) -> None:
        """Each Prism copy as just saved, summarised (prism_sync.summary): a
        later difference is a change made in Prism."""
        from ..render import prism_sync as PSY

        copies = [ng for ng in self.project.native_graphs if ng.prism_uid]
        if not copies:
            return
        p = read_archive(arc)
        index = {g.uid: i for i, g in enumerate(p.graphs) if g.uid}
        for ng in copies:
            i = index.get(ng.prism_uid)
            ng.prism_base = PSY.summary(p, i) if i is not None else None

    def _write_prism_graphs(self, arc: ZipArchive) -> list[str]:
        """Refract's graphs written as Prism graphs (seed and patch, PLAN §2.4
        level B), so Prism shows them; rewritten when their options or data
        sets change (data edits Prism redraws by itself). What cannot be
        written is collected in self.last_report."""
        from ..formats import graph_patch as GP
        from ..formats import graph_transplant as GT
        from ..formats import seeds
        from ..formats import survival_writer as SW
        from ..formats.pcff import fonts as FT
        from ..formats.pcff import skeleton as SK
        from ..render import qt as Q

        report = self.last_report = []
        tables = {id(t) for t in self.project.tables}
        live = {g.uid: g for g in self.project.native_graphs if id(g.table) in tables and g.table.sheet_uid}
        lib = seeds.library()
        touched: list[str] = []
        for nguid, puid in list(self.prism_copies.items()):
            if nguid in live:
                continue
            self._gone.add(puid)
            if arc.has(f"graphs/{puid}/sheet.json"):
                GT.remove_graph(arc, puid)
                touched.append(f"graphs/{puid}/")
            companion = self.prism_companions.pop(nguid, None)
            if companion:
                self._gone.add(companion)
            if companion and arc.has(f"analyses/{companion}/sheet.json"):
                SW.remove_analysis(arc, companion)
                touched.append(f"analyses/{companion}/")
            del self.prism_copies[nguid]
        companions = set(self.prism_companions.values())
        from ..render import graph_types as GTY

        ids = None
        for ng in live.values():
            gtype = GTY.resolve(ng.table.kind, ng.style)
            pstyle, pnote = GTY.prism_style(gtype)
            if gtype is None:
                report.append(f"{ng.title}: not written as a Prism graph (no graph type chosen yet)")
                continue
            if gtype.family != ng.table.kind:
                pstyle, pnote = "default", f"graph type \u201c{gtype.label}\u201d (Prism shows its default graph)"
            choice = GTY.plot_option(gtype, ng.error)
            # the plot choice itself where Prism has it (centre and error bars, whiskers), else SD / SEM
            perror = choice if choice in GP.PLOT_CHOICES else {"mean_sem": "sem"}.get(choice or "", "sd")
            own = None  # the table's own survival analysis, plotted in place of a companion
            if ng.table.kind == "survival":
                found = SW.find_analysis(arc, ng.table, companions)
                own = found[0] if found else None
            sig = self._prism_signature(ng, own)
            exists = bool(ng.prism_uid) and arc.has(f"graphs/{ng.prism_uid}/sheet.json")
            if exists and ng.prism_sig == sig:
                continue
            if ng.table.kind == "multivariable":  # Prism's MV graphs are JSON, not a PCFF blob (E-mv)
                ids = None
                previous = ng.prism_uid
                uid = self._write_mv_graph(arc, ng, gtype, exists, report)
                if exists and ng.prism_uid is None:
                    touched.append(f"graphs/{previous}/")
                if uid is not None:
                    ng.prism_uid, ng.prism_sig = uid, sig
                    self.prism_copies[ng.uid] = uid
                    touched.append(f"graphs/{uid}/")
                continue
            seed = lib.get(ng.table.kind)
            built = ng.table.kind in SK.WRITTEN_KINDS and SK.available() and os.environ.get("REFRACT_GRAPHS") != "seed"
            typed = seeds.type_seed(gtype.key) if pstyle == "seed" else \
                seeds.type_seed(GTY.BORROWED[gtype.key][0]) if gtype.key in GTY.BORROWED else None
            side = GTY.BORROWED[gtype.key][1] if typed is not None and gtype.key in GTY.BORROWED else None
            if side is not None:  # a near type's seed, the plot written on it
                pstyle, pnote = "default", None
            heat = GTY.is_heat(gtype)
            if heat and gtype.key != GTY.HEAT_SEED:  # one heat map seed for every colour map (E-heat)
                typed = seeds.type_seed(GTY.HEAT_SEED)
                pstyle = "default"
                pnote = None if typed is not None else \
                    f"graph type \u201c{gtype.label}\u201d (Prism shows its default graph: no seed found)"
            if pstyle == "seed":  # written from Prism's own graph of the type (E-types)
                pstyle = "default"
                if typed is None:
                    pnote = f"graph type \u201c{gtype.label}\u201d (Prism shows its default graph: no seed found)"
                elif choice not in GP.PLOT_CODES or gtype.tab == "Box and violin":
                    perror = None  # the seed's own plot choice stays
            if typed is not None:
                seed, built = typed, False
            elif built:  # level C: Refract's own skeleton; Prism builds the rest (E-levelc)
                seed = SK.seed(ng.table.kind, ng.format.get("title", ng.title), len(ng.table.datasets),
                               SK.needs_plots(pstyle, perror, ng.format) or GTY.is_horizontal(gtype))
            if seed is None:
                why = "no seed graph file found (see refract/formats/seeds.py)" if not lib else \
                    f"Refract cannot write graphs of {ng.table.kind} tables for Prism yet"
                report.append(f"{ng.title}: not written as a Prism graph ({why}); Refract keeps it")
                continue
            g = native.graph(self.project, ng, self.results, self.source_of)
            rx, ry = Q.resolve_axes(g)
            notes: list[str] = []

            fmt = links.resolved(ng.format, self.project, ng.table, self.results, self.project.name)
            if ("width" in fmt) != ("height" in fmt):  # one length set: the other is Prism's default,
                left, top, right, bottom = Q.layout(g).plot  # not the seed's (E-layoutfix)
                fmt = {"width": round((right - left) / 72, 2), "height": round((bottom - top) / 72, 2), **fmt}

            if pnote:
                notes.append(pnote)
            horizontal = GTY.is_horizontal(gtype)
            if pstyle == "stacked_h":  # the parts' bar on its side: its chart kind says so (0x80D6 +20)
                horizontal = False
            elif horizontal and ng.table.kind not in GTY.HORIZONTAL_KINDS and typed is None:  # kept on its side
                horizontal = False
                notes.append(f"graph type \u201c{gtype.label}\u201d (Prism shows it upright)")

            family = "pie" if ng.table.kind == "parts_of_whole" else g.family  # a stacked bar is a pie's kin

            def patch(ch, ng=ng, g=g, rx=rx, ry=ry, notes=notes, seed=seed, built=built, fmt=fmt, pstyle=pstyle,
                      perror=perror, horizontal=horizontal, typed=typed, family=family, side=side, heat=heat):
                if heat:  # its caches sized for the table; Prism computes the cells (E-heat)
                    GP.fit_heat(ch, max((len(sc) for ds in ng.table.datasets for sc in ds.subcolumns), default=0),
                                len(ng.table.datasets))
                    GP.set_heat_colors(ch, g.heatmap["cmap"])
                elif (built or typed is not None) and g.extent() and family != "pie":  # the seed's caches are its own
                    plain = replace(g, significance=[])  # Prism's graph has no brackets to make room for
                    px, py = Q.resolve_axes(plain)
                    GP.write_ranges(ch, g.family, plain.extent(), px, py, horizontal, scale_of(g))
                GP.set_horizontal(ch, horizontal)  # first: which stored axis is which depends on it
                notes += GP.apply(ch, fmt, family, len(seed.y_fens), rx, ry, pstyle, perror, clock=scale_of(g),
                                  order=GTY.plot_places(ng.style, ng.table.kind, len(ng.table.datasets), len(g.series), len(seed.y_fens)),
                                  side=side, fonts=lambda name, bold: FT.index(arc, name, bold, touched), measure=Q.note_size)

            if exists:
                ids = None
                self._gone.add(ng.prism_uid)
                GT.remove_graph(arc, ng.prism_uid)
            if ng.prism_analysis and arc.has(f"analyses/{ng.prism_analysis}/sheet.json"):
                self._gone.add(ng.prism_analysis)
                SW.remove_analysis(arc, ng.prism_analysis)
                touched.append(f"analyses/{ng.prism_analysis}/")
            ng.prism_analysis = None
            plotted = ng.table.sheet_uid
            self.prism_companions.pop(ng.uid, None)
            if seed.kind == "survival":  # Prism's survival graph plots a survival analysis's results
                reuse = SW.proportions_of(arc, ng.table, companions) if own else None
                if reuse is not None:  # the table's own analysis (it stays listed)
                    plotted = reuse[1]
                    touched.append(f"analyses/{reuse[0]}/")
                else:
                    ng.prism_analysis, plotted = SW.add_companion(arc, ng.table)
                    self.prism_companions[ng.uid] = ng.prism_analysis
                    companions.add(ng.prism_analysis)  # never taken for another graph's own analysis
                    touched.append(f"analyses/{ng.prism_analysis}/")
            if ids is None:
                ids = GT.GraphIds(arc)
            uid = GT.transplant(arc, seed, plotted, ng.format.get("title", ng.title), patch=patch, ids=ids)
            if g.significance and not fmt.get("letters"):
                notes.append("significance stars (Prism can add them: Analyze ▸ pairwise comparisons on the graph)")
            if exists:
                notes.append("its earlier Prism copy was replaced (changes made to it in Prism are lost)")
            if notes:
                report.append(f"{ng.title}: " + "; ".join(notes))
            ng.prism_uid, ng.prism_sig = uid, sig
            self.prism_copies[ng.uid] = uid
            touched.append(f"graphs/{uid}/")
        return touched + ["document.json"] if touched else []

    # ------------------------------------- formatting graphs from the file
    def prism_format(self, index: int) -> dict:
        g = self.project.graphs[index]
        return self.prism_formats.get(g.uid, {}) if g.uid else {}

    def set_prism_format(self, index: int, fmt: dict) -> bool:
        g = self.project.graphs[index]
        base = copy.deepcopy(self.prism_format(index))
        self.undo.settle()
        fmt = rebased(fmt, base, self.prism_format(index))
        if not g.uid or self.prism_format(index) == fmt:
            return False
        self.undo.push(_PrismFormat(self, index, copy.deepcopy(self.prism_format(index)), copy.deepcopy(fmt)))
        return True

    def prism_graph(self, index: int):
        """A graph from the file as Refract draws it, with its formatting applied."""
        from ..render import formatting, from_prism, letters, risk_table

        project, results, source, edited = self._frozen_view(self.project.graphs[index])
        if edited is None:
            edited = self._prism_graph_edited(index)
        g = from_prism.graph(project, index, self.archive, use_cached=not edited, results=results)
        if edited and project is self.project:
            self._keep_ranges(g, project.graphs[index].uid)
        self._placed_tables(g, results, edited, self.project.graphs[index])
        fmt = self.shown_prism_format(index)
        formatting.apply(g, fmt)
        t = next(iter(from_prism.source_tables(project, index, self.archive)), None)
        risk_table.switch(g, t, fmt.get("risk"))
        shown = fmt.get("letters")
        if shown is None and edited:  # Prism's letters are of the data before
            shown = self.prism_letters(index)
        if shown is False:
            letters.without_prisms(g)
        if isinstance(shown, dict) and t is not None:
            letters.without_prisms(g)
            found = letters.source(project, t, results, source, g)
            if found is not None:
                letters.without_brackets(g)
                letters.add(g, t, found[1], found[2], shown)
                own = {k: v for k, v in (fmt.get("texts") or {}).items() if k.startswith("sig.")}
                if own:
                    formatting.apply(g, {"texts": own})
        return g

    def _placed_tables(self, g, results, edited: bool, sheet) -> None:
        """Results tables placed on a graph from the file, with the values of the present data (placed_tables)."""
        from ..render import placed_tables
        from ..stats import report

        placed = [a for a in g.annotations if a.get("table") and self._opened is not None and self._opened.has(a["table"])]
        if not placed or not edited and self.archive is self._opened and not self.modified:
            return
        held = self.marks(sheet).snapshot
        if held is not None and held is self._held_then.get(id(sheet)):  # frozen when it was opened: as the file has them
            for a in placed:
                a["data"] = None if a["table"] in held.get("no_table", ()) else self._opened.read(a["table"])
            return
        if self._pages_then is None:
            old = Document(read_archive(self._opened), None, self._opened.to_bytes())
            self._pages_then = []
            for a in old.project.analyses:
                ways = (a.results.get("content"), None if a.analysis_class in INP.NO_INPUT else old.results(a))
                src = old.source_of(a) if a.analysis_class not in INP.NO_INPUT else None
                read = None if src is None else [(d.title or "", d.uid) for k, d in enumerate(src[0].datasets)
                                                 if src[1] is None or k in src[1]]
                self._pages_then.append((a.uid, read, [report.build(r, a.parameters.get("content", {})) for r in ways
                                                 if r and not (len(r) == 1 and "error" in r)]))
        here = {a.uid: a for a in self.project.analyses if a.uid}

        def present(uid: str):
            a = here.get(uid)
            r = results(a) if a is not None else {"error": ""}
            return [] if len(r) == 1 and "error" in r else report.build(r, a.parameters.get("content", {}))

        def places(uid: str, read):
            """Where the data sets it read are now among those it reads."""
            src = self.source_of(here[uid]) if read is not None and uid in here else None
            if src is None:
                return None
            now = [d.uid for k, d in enumerate(src[0].datasets) if src[1] is None or k in src[1]]
            return [(title, now.index(u) if u in now else None) for title, u in read]

        known = [(pages, lambda uid=uid: present(uid), places(uid, read)) for uid, read, pages in self._pages_then]
        for a in placed:
            drawn = self._opened.read(a["table"])
            now = placed_tables.updated(drawn, known)
            if now is not None:
                a["data"] = now
            else:
                a["data"] = drawn if placed_tables.unchanged(
                    [(pages, lambda uid=uid: present(uid)) for uid, _read, pages in self._pages_then if edited or uid in here]) else None

    def _write_placed_tables(self, arc: ZipArchive) -> list[str]:
        """The drawings of those tables as Refract shows them: Prism draws them from there too."""
        touched = []
        for i, g in enumerate(self.project.graphs):
            sheet = f"graphs/{g.uid}/sheet.json"
            if not g.uid or not arc.has(sheet) or b'"wmf"' not in arc.read(sheet):
                continue
            try:
                shown = self.prism_graph(i).annotations
            except (NotImplementedError, ValueError, ArithmeticError, LookupError):  # not drawn: its tables stay
                continue
            for a in shown:
                name = a.get("table")
                if not name or not arc.has(name):
                    continue
                if not a["data"]:
                    held = self.marks(g).snapshot if self.marks(g).frozen else None
                    if held is not None:
                        held["no_table"] = sorted({*held.get("no_table", ()), name})
                    self.last_report.append(f"{g.title}: the results table on it is of the data before (it is not known "
                                            "which results it shows)")
                elif a["data"] != arc.read(name):
                    arc.put(name, a["data"])
                    touched.append(name)
        return touched

    def _letters_of(self, index: int) -> Analysis | None:
        """The analysis that gives a file's graph Prism's own letters."""
        from ..formats import prism_letters as PL
        from ..formats.pcff.walker import parse

        blob = self.original_blobs.get(self.project.graphs[index].uid)
        if not blob or PL.SWITCH.to_bytes(2, "little") not in blob or self.archive is None:
            return None
        found = PL.read(parse(blob))
        for a in self.project.analyses if found is not None else ():
            name = f"analyses/{a.uid}/sheet.json"
            if a.uid and self.archive.has(name) and json.loads(self.archive.read(name)).get("fenID") == found["analysis"]:
                return a
        return None

    def prism_letters(self, index: int) -> dict | None:
        """The options of the compact letter display a graph from the file came with (refract.formats.prism_letters)."""
        from ..formats import prism_letters as PL
        from ..formats.pcff.walker import parse

        blob = self.original_blobs.get(self.project.graphs[index].uid)
        if not blob or PL.SWITCH.to_bytes(2, "little") not in blob:
            return None
        found = PL.read(parse(blob))
        return None if found is None else {"case": found["case"]}

    def _write_letters(self, arc: ZipArchive) -> list[str]:
        """The letters of a graph as Prism's own compact letter display: it draws them itself, from the analysis
        named in the graph."""
        from ..formats import prism_letters as PL
        from ..formats.pcff.walker import parse, serialize
        from ..render import from_prism, letters

        def source_table(t, sheet):  # as it was when the graph was frozen
            held = self.marks(sheet).snapshot if self.marks(sheet).frozen else None
            return next((c for x, c in held["tables"] if x is t), t) if held is not None else t

        touched = []
        tables = {id(t) for t in self.project.tables}
        todo = [(ng.prism_uid, ng.title, ng.format.get("letters"), ng.table, lambda ng=ng: self.native_graph(ng), ng)
                for ng in self.project.native_graphs if ng.prism_uid and id(ng.table) in tables]
        for i, g in enumerate(self.project.graphs):
            if g.uid and "letters" in self.prism_formats.get(g.uid, {}):
                todo.append((g.uid, g.title, self.prism_formats[g.uid]["letters"],
                             next(iter(from_prism.source_tables(self.project, i, self.archive)), None),
                             lambda i=i: self.prism_graph(i), g))
        for uid, title, opt, table, drawn, sheet in todo:
            name = f"graphs/{uid}/data.bin"
            if opt is None or table is None or not arc.has(name):
                continue
            ch, number = parse(arc.read(name)), None
            if opt:
                _project, results, source, _edited = self._frozen_view(sheet)
                try:
                    found = letters.source(self.project, source_table(table, sheet), results, source, drawn())
                except (NotImplementedError, ValueError, ArithmeticError, LookupError):  # not drawn here either
                    found = None
                sheet = f"analyses/{found[0].uid}/sheet.json" if found is not None else None
                number = json.loads(arc.read(sheet)).get("fenID") if sheet and arc.has(sheet) else None
                if number is None:
                    self.last_report.append(f"{title}: the compact letter display (no analysis in the file compares "
                                            "every mean with every other)")
            changed = PL.write(ch, {**letters.DEFAULT, **opt}["case"] if number is not None else None, number)
            if number is not None:
                changed = PL.drop_brackets(ch) or changed
                other = [what for key, what in (("order", "the first letter for the smallest mean"),
                                                ("apart", "what stands between two letters"))
                         if opt.get(key, letters.DEFAULT[key]) != letters.DEFAULT[key]]
                if other:
                    self.last_report.append(f"{title}: compact letter display: {' and '.join(other)}")
            if changed:
                arc.put(name, serialize(ch))
                touched.append(name)
        return touched

    def _keep_ranges(self, g, uid: str) -> None:
        """Prism's own axis ranges stay on an edited graph as long as they suit its data."""
        from ..render import qt as Q

        Q.keep_ranges(g, self._prism_ranges(uid))

    def _prism_ranges(self, uid: str) -> list:
        """The automatic axis ranges Prism drew a graph with, before its data were edited (qt.cached_ranges)."""
        from ..render import from_prism
        from ..render import qt as Q

        then = self._current_in.get(uid) if uid in self._stale else (self.archive, None)
        if then is None or not uid:  # edited in an earlier session: the file says
            return self._axes_read.get(uid) or [None, None, None]
        arc = then[0]
        if self._ranges_then.get(uid, (None,))[0] is not arc:
            found = [None, None, None]
            try:
                if self._project_then is None or self._project_then[0] is not arc:
                    self._project_then = (arc, read_archive(arc))
                old = self._project_then[1]
                i = next((k for k, x in enumerate(old.graphs) if x.uid == uid), None)
                if i is not None:
                    found = Q.cached_ranges(from_prism.graph(old, i, arc))
            except (NotImplementedError, ValueError, ArithmeticError, LookupError):  # not drawn: nothing to keep
                pass
            self._ranges_then[uid] = (arc, found)
        return self._ranges_then[uid][1]

    def _prism_graph_edited(self, index: int) -> bool:
        from ..render import from_prism

        named = self._letters_of(index)
        if named is not None and self._changed_since_save(named, set()):  # its letters are of other comparisons
            return True
        if self.project.graphs[index].uid in self._stale:  # Prism has not drawn it since its data were edited
            return not self._as_drawn(index)
        return any(self._differs_from_saved(t)
                   for t in from_prism.source_tables(self.project, index, self.archive)) or \
            any(self._changed_since_save(a, set())  # its data or parameters: the plotted results are recomputed
                for a in from_prism.source_analyses(self.project, index, self.archive))

    def _as_drawn(self, index: int) -> bool:
        """A stale graph's data are again those Prism drew it from (edits
        that were saved, then undone): its stored ranges describe them."""
        from ..render import from_prism

        then = self._current_in.get(self.project.graphs[index].uid)
        if then is None:
            return False
        return all(self._same_in(then[0], t) for t in from_prism.source_tables(self.project, index, self.archive)) and \
            all(self._as_in(a, then, set()) for a in from_prism.source_analyses(self.project, index, self.archive))

    def _computed_from(self, a: Analysis) -> bool:
        """The same of an analysis: its data and parameters are again those of the stored results."""
        then = self._current_in.get(a.uid)
        return then is not None and self._as_in(a, then, set())

    def _as_in(self, a: Analysis, then: tuple[ZipArchive, dict], seen: set[int]) -> bool:
        """An analysis's parameters and data (another analysis's results: its own) are as in an earlier state."""
        seen.add(id(a))
        if a.parameters.get("content") != then[1].get(a.uid):
            return False
        src = self.source_of(a)
        if src is not None and not src[0].is_result:
            return self._same_in(then[0], src[0])
        owners = self._result_owners()
        by = [p for u in a.input_sheets for p in owners.get(u, []) if id(p) not in seen]
        return bool(by) and all(self._as_in(p, then, seen) for p in by)

    def _same_in(self, arc: ZipArchive, t: DataTable) -> bool:
        """The table is as an earlier state of the file has it."""
        if t.is_result or not t.sheet_uid or not arc.has(f"data/sheets/{t.sheet_uid}/sheet.json"):
            return False
        key, n = (id(t), id(arc)), self._edit_count.get(id(t), 0)
        hit = self._then_cache.get(key)
        if hit is None or hit[0] is not arc or hit[1] != n:
            try:
                same = not PW.table_changed(arc, t)
            except Exception:  # noqa: BLE001 - not comparable: taken as changed
                same = False
            hit = self._then_cache[key] = (arc, n, same)
        return hit[2]

    def native_graph(self, ng: NativeGraph):
        """A Refract graph as it is drawn: of the current data, or of those it was frozen with."""
        project, results, source, _edited = self._frozen_view(ng)
        t = next((c for x, c in self._frozen_tables(ng) if x is ng.table), ng.table)
        return native.graph(project, ng if t is ng.table else replace(ng, table=t), results, source)

    def _frozen_tables(self, sheet) -> list[tuple[DataTable, DataTable]]:
        m = self.marks(sheet)
        return m.snapshot["tables"] if m.frozen and m.snapshot is not None else []

    def _frozen_view(self, sheet):
        """(project, results, source, edited) a graph is drawn from: when it is frozen, with the tables and results
        it was frozen with (edited: None when it is not frozen)."""
        m = self.marks(sheet)
        if not m.frozen or m.snapshot is None:
            return self.project, self.results, self.source_of, None
        tables = {id(t): c for t, c in m.snapshot["tables"]}
        held = m.snapshot["results"]
        project = replace(self.project, tables=[tables.get(id(t), t) for t in self.project.tables])

        def source(a):
            src = self.source_of(a)
            return None if src is None else (tables.get(id(src[0]), src[0]), src[1])

        def results(a):
            r = SM.kept(held, a)
            return r if r is not None else self.results(a)

        return project, results, source, m.snapshot.get("edited", False)

    # ------------------------------------------------------------ sheet marks
    def marks(self, sheet) -> SM.Marks:
        """What is marked on a sheet (its object): colour, floating notes, frozen."""
        return self._marks.get(id(sheet), (None, SM.NONE))[1]

    def set_marks(self, sheet, label: str, **changes) -> bool:
        """Change a sheet's marks (sheet_marks.Marks fields); one undo step."""
        self.undo.settle()
        before = self.marks(sheet)
        after = replace(before, **changes)
        if after == before:
            return False
        self.undo.push(_SetMarks(self, sheet, label, before, after))
        return True

    def sheet(self, kind: str, i: int):
        """The object of a sheet named by the navigator's (kind, index)."""
        p = self.project
        return {"tables": p.tables, "infos": p.infos, "results": p.analyses, "graphs": p.graphs,
                "ngraphs": p.native_graphs, "layouts": p.layouts, "nlayouts": p.native_layouts}[kind][i]

    def freeze(self, sheet, on: bool) -> bool:
        """Keep a results sheet or a graph as it is now, whatever becomes of the data; or let it follow them again."""
        self.undo.settle()
        if not on:
            return self.set_marks(sheet, "Unfreeze", frozen=False, snapshot=None)
        return self.set_marks(sheet, "Freeze", frozen=True, snapshot=self._snapshot(sheet))

    def _snapshot(self, sheet) -> dict:
        if isinstance(sheet, Analysis):
            return {"results": {sheet.uid or sheet.title: self.results(sheet)}, "tables": [], "edited": False,
                    "current": self.stored_is_current(sheet)}
        from ..render import from_prism

        used: dict[str, dict] = {}

        def results(a):  # what drawing the graph asks for is what it needs
            key = a.uid or a.title  # (one not saved yet has no uid)
            used[key] = self.results(a)
            return used[key]

        if isinstance(sheet, NativeGraph):
            native.graph(self.project, sheet, results, self.source_of)
            tables, edited = [sheet.table], False
        else:
            i = next(k for k, g in enumerate(self.project.graphs) if g is sheet)
            tables, edited = from_prism.source_tables(self.project, i, self.archive), self._prism_graph_edited(i)
            from_prism.graph(self.project, i, self.archive, use_cached=not edited, results=results)
            links.resolved(self.prism_format(i), self.project, tables[0] if tables else None, results)
            for a in self.project.analyses:  # letters compare what an analysis of its table found
                src = self.source_of(a)
                if src is not None and any(src[0] is t for t in tables):
                    results(a)
            self._placed_tables(self.prism_graph(i), results, True, sheet)  # and results tables on it, of any table
        return {"results": copy.deepcopy(used), "tables": [(t, copy.deepcopy(t)) for t in tables], "edited": edited,
                "current": False}

    def _kept_results(self) -> set[str]:
        """The stored analyses whose results stay in the file though their data changed: the frozen ones."""
        return {a.uid for a in self.project.analyses if a.uid and self.marks(a).frozen and self.stored_is_current(a)}

    def _uid(self, sheet) -> str | None:
        return sheet.sheet_uid if isinstance(sheet, DataTable) else getattr(sheet, "uid", None)

    def _marked_sheets(self):
        p = self.project
        yield from (t for t in p.tables if not t.is_result)
        for group in (p.infos, p.analyses, p.graphs, p.native_graphs, p.layouts, p.native_layouts):
            yield from group

    def _read_marks(self) -> None:
        if self.archive is None:
            return
        found = {**SM.read_prism(self.archive), **SM.read_own(self.archive)}
        held = SM.read_frozen(self.archive, self.project) if any(m.frozen for m in found.values()) or \
            self.archive.has(SM.FROZEN) else {}
        both = SM.read_in_prism(self.archive) if held else set()
        copies = set(self.prism_copies.values())
        for sheet in self._marked_sheets():
            uid = self._uid(sheet)
            m = found.get(uid)
            graph = isinstance(sheet, NativeGraph) or isinstance(sheet, Graph) and uid not in copies
            there = graph and FS.flagged(self.archive, FS.prism_uid(sheet))
            if m is None and uid not in held and not there:
                continue
            m = m or SM.NONE
            if uid in held and not (graph and uid in both and not there):  # (else it was unfrozen in Prism)
                m = replace(m, frozen=True, snapshot=held[uid])
                if there:
                    self._in_prism.add(FS.prism_uid(sheet))
                    self._marks[id(sheet)] = (sheet, m)  # drawn as it was frozen here
                    if uid in both and FS.shows_other(self, sheet):
                        del self._marks[id(sheet)]
                        if (shown := FS.adopt(self, sheet)) is not None:
                            m = replace(m, snapshot=shown)
                        else:
                            self.project.warnings.append(f"{sheet.title}: frozen again in Prism, with data that are not "
                                                         "known here; Refract shows what it was frozen with before")
            elif there and uid not in held and (shown := FS.adopt(self, sheet)) is not None:
                m = replace(m, frozen=True, snapshot=shown)
                self._in_prism.add(FS.prism_uid(sheet))
            elif (m.frozen or there) and not isinstance(sheet, Analysis):
                if there:
                    self.project.warnings.append(f"{sheet.title}: frozen in Prism, with data that are not known here; "
                                                 "Refract draws it from the present data")
                m = replace(m, frozen=False)
            self._marks[id(sheet)] = (sheet, m)
        self._marks_written = dict(self._marks)
        self._held_then = {k: m.snapshot for k, (_s, m) in self._marks.items() if m.frozen and m.snapshot is not None}

    def _write_marks(self, arc: ZipArchive) -> list[str]:
        touched: list[str] = []
        own, held, both = {}, {}, set()
        copies = self.prism_copy_uids()
        written = {}
        for sheet in self._marked_sheets():
            new, old = self.marks(sheet), self._marks_written.get(id(sheet), (None, SM.NONE))[1]
            uid = self._uid(sheet)
            if new != SM.NONE:
                written[id(sheet)] = (sheet, new)
            if not uid:
                continue
            if isinstance(sheet, NativeGraph | NativeLayout):
                own[uid] = new
            elif new != old or new.snapshot is not old.snapshot:
                touched += SM.write_prism(arc, uid, sheet.title, old, new)
            graph = isinstance(sheet, NativeGraph) or isinstance(sheet, Graph) and uid not in copies
            if graph and not new.frozen and FS.prism_uid(sheet) in self._in_prism:
                touched += FS.release(self, arc, FS.prism_uid(sheet))
            if new.frozen and new.snapshot is not None:
                held[uid] = new.snapshot
                why = None
                if graph:
                    entries, why = FS.write(self, arc, sheet, new.snapshot)
                    touched += entries
                    if why is None:
                        both.add(uid)
                        continue
                if not (isinstance(sheet, Analysis) and new.snapshot.get("current")):
                    self.last_report.append(
                        f"{sheet.title}: frozen in Refract (in Prism it stays as it was frozen there)"
                        if graph and FS.flagged(arc, FS.prism_uid(sheet)) else
                        f"{sheet.title}: frozen in Refract (in Prism it follows the data" + (f": {why})" if why else ")"))
        if SM.write_own(arc, own):
            touched.append(SM.SHEETS)
        try:
            if SM.write_frozen(arc, held, both):
                touched.append(SM.FROZEN)
        except TypeError as e:
            self.last_report.append(f"what the frozen sheets show was not saved ({e}): they follow the data when opened again")
        self._marks_written = written
        return touched

    def shown_prism_format(self, index: int) -> dict:
        """A file's graph's formatting with its linked texts as they are now."""
        from ..render import from_prism, links

        fmt = self.prism_format(index)
        if not any(isinstance(n, dict) and n.get("link") for n in fmt.get("notes") or []):
            return fmt
        project, results, _source, _edited = self._frozen_view(self.project.graphs[index])
        t = next(iter(from_prism.source_tables(project, index, self.archive)), None)
        return links.resolved(fmt, project, t, results, project.name)

    def _read_held_formats(self) -> None:
        """Graphs whose last save here kept more than Prism's graph holds: as they were, formatting and all."""
        if self.archive is None:
            return
        by_uid = {g.uid: g for g in self.project.graphs if g.uid}
        for uid, (fmt, blob) in OF.read(self.archive).items():
            if uid in by_uid and (blob is None) == (uid not in self.original_blobs):
                if blob is not None:
                    self.original_blobs[uid] = by_uid[uid].blob = blob
                self.prism_formats[uid], self.prism_formats_written[uid] = fmt, copy.deepcopy(fmt)
                self._texts_written[uid] = copy.deepcopy(fmt)
                self._held_formats.add(uid)

    def _write_held_formats(self, arc: ZipArchive) -> list[str]:
        held = {u: (self._texts_written.get(u) or self.prism_formats[u], self.original_blobs.get(u)) for u in self._held_formats
                if self.prism_formats.get(u)}
        try:
            return [OF.ENTRY] if OF.write(arc, held) else []
        except TypeError as e:  # a value JSON cannot hold
            self.last_report.append(f"some formatting was not kept for Refract ({e})")
            return []

    def _write_prism_formats(self, arc: ZipArchive) -> list[str]:
        """Formatting of graphs from the file patched into their own blobs
        (PLAN §2.4 level A), always from the blob as opened, so undoing a
        change and saving restores the original bytes."""
        from ..formats import graph_patch as GP
        from ..formats.pcff import fonts as FT
        from ..formats.pcff.walker import parse, serialize
        from ..render import qt as Q

        uids = set(self.prism_formats) | set(self.prism_formats_written)
        changed = [u for u in uids if self.prism_formats.get(u, {}) != self.prism_formats_written.get(u, {})]
        index = {g.uid: i for i, g in enumerate(self.project.graphs) if g.uid}
        for u in sorted(uids - set(changed)):  # a linked text shows something else now
            fmt = self.prism_formats.get(u)
            if u in index and fmt and any(isinstance(n, dict) and n.get("link") for n in fmt.get("notes") or []) and \
                    self.shown_prism_format(index[u]) != self._texts_written.get(u):
                changed.append(u)
        if not changed:
            return []
        touched = []
        by_uid = {g.uid: i for i, g in enumerate(self.project.graphs) if g.uid}
        for uid in changed:
            i = by_uid.get(uid)
            name = f"graphs/{uid}/data.bin"
            if i is not None and uid not in self.original_blobs:  # a Multiple-variables graph
                self._held_formats.add(uid)
                self.prism_formats_written[uid] = copy.deepcopy(self.prism_formats.get(uid, {}))
                if self.prism_formats.get(uid):
                    self.last_report.append(f"{self.project.graphs[i].title}: its formatting (kept for Refract only)")
                continue
            if i is None or not arc.has(name):
                continue
            fmt = self.shown_prism_format(i) if self.prism_formats.get(uid) else {}
            blob = self.original_blobs[uid]
            if fmt:
                ch = parse(blob)
                try:
                    gr = self.prism_graph(i)
                    rx, ry = Q.resolve_axes(gr)
                except Exception as e:  # noqa: BLE001 - its analysis no longer gives it anything to draw: kept, and
                    self._held_formats.add(uid)  # written for Prism by a later save that can draw it
                    self.last_report.append(f"{self.project.graphs[i].title}: its formatting (kept for Refract only: {e})")
                    continue
                order = [s.plot for s in gr.series] if any(s.plot is not None for s in gr.series) else None
                notes = GP.apply(ch, _for_plots(fmt, gr), gr.family, 10 ** 6, rx, ry, style=None, order=order, clock=scale_of(gr),
                                 fonts=lambda name, bold: FT.index(arc, name, bold, touched), measure=Q.note_size)
                if notes:
                    self.last_report.append(f"{self.project.graphs[i].title}: " + "; ".join(notes))
                blob = serialize(ch)
                self._held_formats.add(uid)  # as it was given, for Refract to show and take off again
            else:
                self._held_formats.discard(uid)
            arc.put(name, blob)
            touched.append(name)
            if uid not in self._in_prism and FS.flagged(arc, uid) and FS.looks_other(self.original_blobs[uid], blob):
                touched.extend(FS.release(self, arc, uid))  # the places it was frozen with are not those of this formatting
                self.last_report.append(f"{self.project.graphs[i].title}: no longer frozen in Prism (its formatting changed)")
            self.prism_formats_written[uid] = copy.deepcopy(self.prism_formats.get(uid, {}))
            self._texts_written[uid] = copy.deepcopy(fmt)
        return touched

    def prism_copy_uids(self) -> set[str]:
        """Prism graphs that are copies of Refract's graphs (not listed separately)."""
        return {g.prism_uid for g in self.project.native_graphs if g.prism_uid} | set(self.prism_copies.values()) | \
            {g.uid for g in self.project.graphs if g.uid in self._gone}

    def prism_companion_uids(self) -> set[str]:
        """Analyses written only for those copies to plot (survival graphs): not listed."""
        return {g.prism_analysis for g in self.project.native_graphs if g.prism_analysis} | \
            set(self.prism_companions.values()) | {a.uid for a in self.project.analyses if a.uid in self._gone}

    def _write_native_graphs(self, arc: ZipArchive) -> list[str]:
        tables = {id(t) for t in self.project.tables}
        graphs = [g for g in self.project.native_graphs if id(g.table) in tables and g.table.sheet_uid]
        touched = [NG.ENTRY] if NG.write(arc, graphs) else []
        if NG.write_layouts(arc, self.project.native_layouts):
            touched.append(NG.LAYOUTS)
        return touched

    # ----------------------------------------------------------- layouts
    def graph_refs(self) -> list[tuple[str, str]]:
        """Every graph a layout can place: (reference, title)."""
        copies = self.prism_copy_uids()
        out = [(f"prism:{g.uid}", g.title) for g in self.project.graphs if g.uid and g.uid not in copies]
        return out + [(f"refract:{g.uid}", g.title) for g in self.project.native_graphs]

    def graph_for(self, ref: str):
        """The Graph a layout item refers to, from the current data; None if gone."""

        kind, _, uid = ref.partition(":")
        if kind == "prism":
            i = next((i for i, g in enumerate(self.project.graphs) if g.uid == uid), None)
            if i is None:
                return None
            return self.prism_graph(i)
        ng = next((g for g in self.project.native_graphs if g.uid == uid), None)
        return None if ng is None else self.native_graph(ng)

    def add_layout(self, title: str | None = None, refs: list[str] | None = None, cols: int | None = None,
                   width: float = 612.0, height: float = 792.0, items: list[LayoutItem] | None = None) -> NativeLayout:
        """A new Refract layout with these graphs arranged in a grid (or the
        given items); one undo step."""
        from ..render import page as PG

        names = {x.title for x in self.project.layouts} | {x.title for x in self.project.native_layouts}
        n = 1
        while f"Layout {n}" in names:
            n += 1
        nl = NativeLayout(title or f"Layout {n}", width, height)
        if items is not None:
            nl.items = items
        else:
            nl.items = [LayoutItem(r, *box) for r, box in zip(refs or [], PG.grid(len(refs or []), width, height, cols),
                                                                 strict=True)]
        self.undo.push(_AddLayout(self, nl))
        return nl

    def set_layout(self, nl: NativeLayout, label: str = "Change layout", **changes) -> bool:
        """Replace the layout's page size, title or items (one undo step)."""
        self.undo.settle()
        before = {k: copy.deepcopy(getattr(nl, k)) for k in changes}
        if before == changes:
            return False
        self.undo.push(_LayoutChange(self, nl, label, before, copy.deepcopy(changes)))
        return True

    def can_delete(self, kind: str, i: int) -> bool:
        """Only what was made in Refract and is not needed by other sheets: graphs, layouts, and analyses
        added since the file was opened."""
        p = self.project
        return kind in ("ngraphs", "nlayouts") or (kind == "results" and id(p.analyses[i]) in self.created)

    def delete_sheet(self, kind: str, i: int) -> bool:
        """Delete a graph, layout or analysis made in Refract; one undo step."""
        if not self.can_delete(kind, i):
            return False
        p = self.project
        if kind == "ngraphs":
            add, where = _AddNative(self, p.native_graphs[i]), p.native_graphs
        elif kind == "nlayouts":
            add, where = _AddLayout(self, p.native_layouts[i]), p.native_layouts
        else:
            a = p.analyses[i]
            add, where = _AddAnalysis(self, a, *self.created[id(a)]), p.analyses
        self.undo.push(_Delete(self, add, where, i))
        return True

    def arrange_layout(self, nl: NativeLayout, cols: int | None = None) -> bool:
        from ..render import page as PG

        boxes = PG.grid(len(nl.items), nl.width, nl.height, cols)
        return self.set_layout(nl, "Arrange graphs",
                               items=[LayoutItem(it.graph, *((it.x, it.y, it.w, it.h) if it.locked else b), it.locked, it.group)
                                      for it, b in zip(nl.items, boxes, strict=True)])

    def copy_prism_layout(self, index: int) -> NativeLayout:
        """A Refract layout with the graphs of a Prism layout where Prism places them."""
        from ..render import prism_layout as PL

        lay = self.project.layouts[index]
        items = []
        try:
            # the boxes the preview draws (scaled from the size Prism stored with each graph, at the
            # frame's top-left; checked against Prism's own PDFs): a layout item is fitted into its box,
            # so the box must have the drawn graph's own proportions
            for it in PL.page(self.project, index, self.archive, True, self.prism_graph).items:
                g = self.project.graphs[it.key] if isinstance(it.key, int) else None
                if g is not None and g.uid:
                    x0, y0, x1, y1 = it.box
                    items.append(LayoutItem(f"prism:{g.uid}", x0, y0, x1 - x0, y1 - y0))
        except NotImplementedError:  # not stored as PCFF: Prism's frames as they are
            by_fen = {g.fen: g for g in self.project.graphs if g.fen is not None and g.uid}
            for obj in PL.placed(lay.blob or b""):
                g = by_fen.get(obj.fen)
                if g is not None:
                    x0, y0, x1, y1 = obj.frame
                    items.append(LayoutItem(f"prism:{g.uid}", max(0.0, x0), max(0.0, y0), x1 - x0, y1 - y0))
        width = max([612.0] + [it.x + it.w + 36 for it in items])
        height = max([792.0] + [it.y + it.h + 36 for it in items])
        return self.add_layout(f"{lay.title} (Refract)", width=width, height=height, items=items)

    def next_table_title(self) -> str:
        names = {t.title for t in self.project.tables}
        n = 1
        while f"Data {n}" in names:
            n += 1
        return f"Data {n}"

    def _write_analyses(self, arc: ZipArchive) -> list[str]:
        """Analyses created here: added to the bundle with their parameters
        (Prism computes their results when it opens the file), updated when
        their parameters changed, removed when they were undone."""
        live = {id(a): a for a in self.project.analyses if id(a) in self.created}
        todo_add = [a for k, a in live.items() if k not in self.written]
        todo_set = [a for k, a in live.items() if k in self.written
                    and self.written_content.get(a.uid) != a.parameters["content"]]
        todo_del = [k for k in self.written if k not in live]
        todo_set += [a for a in self.project.analyses if id(a) not in self.created and a.uid in self.saved_params
                     and arc.has(f"analyses/{a.uid}/sheet.json") and a.parameters.get("content") != self.saved_params[a.uid]]
        stored = [a for a in self.project.analyses if id(a) not in self.created and a.uid
                  and arc.has(f"analyses/{a.uid}/sheet.json")]  # (not a survival copy's own, replaced by a save)
        # stored results that no longer describe the data: the analysed table was edited
        stale = [a for a in stored if self._table_edited(a) or
                 (a.uid in self._stale and a.results.get("content") and not self.marks(a).frozen)]  # frozen until now
        # analyses of all data sets: their sheets list the table's data sets, which may have changed
        here = [a for a in self.project.analyses if id(a) in self.created or a in stored]
        all_data = [a for a in here if a.all_data and self._table_edited(a)]
        # Refresh pinned inputs after undoing a deletion saved with an empty selection.
        fixed = [a for a in here if not a.all_data and a.analysis_class in INP.SINGLE_SERIES
                 and (id(a) not in live or id(a) in self.written) and self._table_edited(a)]
        # analyses of chosen data sets: one of them renamed, deleted or brought back, or its letter changed
        pinned = {id(a) for a in fixed}
        chosen = [a for a in here if not a.all_data and id(a) not in pinned and self._table_edited(a)]
        if not (todo_add or todo_set or todo_del or stale or all_data or fixed or chosen):
            return []
        touched = self._write_inputs(arc, [*all_data, *fixed, *chosen], pinned)  # first: parameters name these data sets
        for k in todo_del:
            uid = self.written.pop(k).uid
            AW.remove_analysis(arc, uid)
            self.written_content.pop(uid, None)
            touched.append(f"analyses/{uid}/")
        for a in todo_set:
            src = self.source_of(a)
            if src is not None:
                _fill_variable_uids(a, src[0])
            uid = a.uid
            AW.set_parameters(arc, uid, copy.deepcopy(a.parameters["content"]))
            if id(a) in self.written:
                self.written_content[uid] = copy.deepcopy(a.parameters["content"])
            else:
                self.saved_params[uid] = copy.deepcopy(a.parameters["content"])
                a.results = {}  # emptied in the file too: Prism recomputes it on open
            touched.append(f"analyses/{uid}/parameters.json")
        for a in todo_add:
            t, objs = self.created[id(a)]
            uids = None if objs is None else [d.uid for d in objs if any(d is x for x in t.datasets)]
            uid = AW.add_analysis(arc, a.analysis_class, copy.deepcopy(a.parameters["content"]), t.sheet_uid,
                                  uids, a.title)
            a.uid = uid
            self.written[id(a)] = a
            self.written_content[uid] = copy.deepcopy(a.parameters["content"])
            touched.append(f"analyses/{uid}/")
        touched += self._empty_stale_results(arc, stored, stale + [a for a in todo_set if id(a) not in self.created])
        if not touched:
            return []
        return touched + (["document.json"] if todo_add or todo_del else [])

    def _write_inputs(self, arc: ZipArchive, analyses: list[Analysis], pinned: set[int]) -> list[str]:
        """The data sets that the sheets of `analyses` (already in the bundle; pinned: by id, those whose
        choice is written whatever the sheet says) list, as they are now, and the titles their parameters give."""
        touched = []
        for a in analyses:
            uid = a.uid
            if not uid or not arc.has(f"analyses/{uid}/sheet.json"):
                continue
            if not a.all_data or INP.fixed_single_input(a):
                t, selected = self.source_of(a)
                if selected is None:
                    continue  # a chained analysis of an entire result table
                sets = [t.datasets[i].uid for i in selected]
                if id(a) not in pinned and not AW.inputs_changed(arc, uid, sets):
                    continue
                AW.set_inputs(arc, uid, sets, fixed=True)
                a.all_data = False
                touched.append(f"analyses/{uid}/sheet.json")
                continue
            sets = AW.all_data_inputs(arc, uid)
            if sets is not None:
                AW.set_inputs(arc, uid, sets)
                a.input_datasets = list(sets)
                touched.append(f"analyses/{uid}/sheet.json")
        return touched + [f"analyses/{a.uid}/parameters.json" for a in analyses if a.uid and AW.refresh_titles(arc, a.uid)]

    def _table_edited(self, a: Analysis) -> bool:
        src = self.source_of(a)
        return src is not None and self._differs_from_saved(src[0])

    def _differs_from_saved(self, t: DataTable) -> bool:
        """The table's content differs from the file as last saved (an edit
        undone, or typed back as it was, leaves it as saved: the analyses'
        stored results still describe it)."""
        if id(t) not in self.edited:
            return False
        if self.archive is None or not t.sheet_uid or t.is_result or \
                not self.archive.has(f"data/sheets/{t.sheet_uid}/sheet.json"):
            return True
        n = self._edit_count.get(id(t), 0)
        hit = self._changed_cache.get(id(t))
        if hit is not None and hit[0] is self.archive and hit[1] == n:
            return hit[2]
        try:
            differs = PW.table_changed(self.archive, t)
        except Exception:  # noqa: BLE001 - not comparable: taken as changed
            differs = True
        self._changed_cache[id(t)] = (self.archive, n, differs)
        return differs

    def _empty_stale_results(self, arc: ZipArchive, stored: list[Analysis], seeds: list[Analysis]) -> list[str]:
        """Empty the stored results of `seeds` (their data or parameters
        changed) and of every analysis chained off their result sheets, at
        any depth, as a parameter change does (analysis_writer.empty_stale,
        also what prism_writer.save_project does for a changed table)."""
        stale, touched = AW.empty_stale(arc, [a.uid for a in seeds if a.uid], self._kept_results())
        for a in stored:
            if a.uid in stale:
                a.results = {}
        return touched

    # ----------------------------------------------------------- analyses
    def is_new(self, a: Analysis) -> bool:
        """Created in this session (its results are computed here)."""
        return id(a) in self.created

    def stored_is_current(self, a: Analysis) -> bool:
        """Prism's stored results still describe the data and parameters: of
        this analysis and, for one chained off another's results, of every
        analysis up the chain (an edit to the first table makes them all stale)."""
        if self.is_new(a) or not a.results.get("content"):
            return False
        m = self.marks(a)
        if m.frozen:  # its results are those of the day it was frozen
            return m.snapshot is None or bool(m.snapshot.get("current"))
        return not self._changed_since_save(a, set())

    def _changed_since_save(self, a: Analysis, seen: set[int]) -> bool:
        seen.add(id(a))
        if self.is_new(a):
            return True
        if self.marks(a).frozen and self.stored_is_current(a):
            return False
        return self._moved_on(a, seen)

    def _moved_on(self, a: Analysis, seen: set[int]) -> bool:
        """The data or parameters are no longer those of the stored results (frozen or not)."""
        if a.uid in self._stale:
            return not self._computed_from(a)
        src = self.source_of(a)
        if src is not None and self._differs_from_saved(src[0]):
            return True
        if a.parameters.get("content") != self.saved_params.get(a.uid):
            return True
        owners = self._result_owners()
        return any(self._changed_since_save(p, seen) for u in a.input_sheets
                   for p in owners.get(u, []) if id(p) not in seen)

    def _result_sheets(self, a: Analysis) -> list[str]:
        """The result sheets of a stored analysis in the file as last saved (what chained analyses read)."""
        if self.archive is None or not a.uid:
            return []
        cache = getattr(self, "_sheets_cache", None)
        if cache is None or cache[0] is not self.archive:
            cache = self._sheets_cache = (self.archive, {})
        if a.uid not in cache[1]:
            cache[1][a.uid] = AW.result_sheets(self.archive, a.uid)
        return cache[1][a.uid]

    def stored_tables(self, a: Analysis) -> list[tuple[str, DataTable]]:
        """The tables Prism stored as the results of an analysis that makes tables or curves (a transform, a
        fitted curve, simulated data): (the sheet's name, its table). Its sheets of text, which repeat the
        results shown on their own pages, are left out."""
        from ..formats.prism_reader import read_table

        out = []
        arc, base = self.archive, f"analyses/{a.uid}"
        if arc is None or not a.uid or not arc.has(f"{base}/sheet.json"):
            return []
        for r in B.get_json(arc, f"{base}/sheet.json").get("resultSheets") or []:
            view = f"{base}/result_sheets/{r.get('uid')}.json" if isinstance(r, dict) else ""
            data = B.get_json(arc, view).get("dataSheet") if view and arc.has(view) else None
            if not data or not arc.has(f"data/sheets/{data}/sheet.json"):
                continue
            t = read_table(arc, data, [])
            if t.data_format != "text" or a.analysis_class in INP.NO_INPUT:
                out.append((r.get("title") or t.title or "Table", t))
        return out

    def _result_owners(self) -> dict[str, list[Analysis]]:
        """Result sheet uid -> the analysis whose results it is."""
        out: dict[str, list[Analysis]] = {}
        for p in self.project.analyses:
            for r in self._result_sheets(p):
                out.setdefault(r, []).append(p)
        return out

    def _with_chained(self, seeds: list[Analysis]) -> list[Analysis]:
        """`seeds` and every analysis chained off their results, at any depth."""
        readers: dict[str, list[Analysis]] = {}
        for a in self.project.analyses:
            for u in a.input_sheets:
                readers.setdefault(u, []).append(a)
        out, seen, todo = [], set(), list(seeds)
        while todo:
            a = todo.pop(0)
            if id(a) in seen:
                continue
            seen.add(id(a))
            out.append(a)
            for r in self._result_sheets(a):
                todo += readers.get(r, [])
        return out

    def source_of(self, a: Analysis) -> tuple[DataTable, list[int] | None] | None:
        """The table an analysis reads and its data sets' current indices (None: all)."""
        if id(a) in self.created:
            t, objs = self.created[id(a)]
            if objs is None:
                return t, None
            return t, [i for o in objs for i, d in enumerate(t.datasets) if d is o]
        return INP.source(self.project, a)

    def results(self, a: Analysis) -> dict:
        """The analysis computed by Refract from the current data (cached until
        its table or parameters change); {"error": message} when it cannot be."""
        m = self.marks(a)
        if m.frozen:
            if m.snapshot is not None:
                return SM.kept(m.snapshot["results"], a) or {"error": "its results were not kept"}
            if a.results.get("content"):  # frozen in Prism
                return a.results["content"]
        r = self._results.get(id(a))
        if r is None:
            from ..stats.errors import message

            src = self.source_of(a) if a.analysis_class not in INP.NO_INPUT else (None, None)
            try:
                if src is None and self.archive is not None:  # it reads another analysis's results
                    from ..render.result_tables import Fresh

                    src = Fresh(self.project, self.archive, self.results).source(a)
                if src is None:
                    raise ValueError("the analysed data table was not found")
                r = INP.run(a.analysis_class, a.parameters.get("content", {}), *src)
            except Exception as e:  # noqa: BLE001 - shown in the results sheet
                r = {"error": message(e)}
            self._results[id(a)] = r
        return r

    def _recompute_for(self, table: DataTable) -> None:
        """The table changed: its analyses, and those chained off their
        results, are computed anew and their views told (stale at once)."""
        seeds = [a for a in self.project.analyses
                 if (src := self.source_of(a)) is not None and src[0] is table]
        for a in self._with_chained(seeds):
            self._results.pop(id(a), None)
            self.analysisChanged.emit(a)

    def add_analysis(self, table: DataTable, choice: catalog.Choice, values: dict,
                     sets: list[int] | None = None) -> Analysis:
        """A new analysis of data sets `sets` (None: all) of table; one undo step."""
        if choice.max_sets is not None and sets is None:
            # A fixed-size selection must not expand to future data sets.
            sets = list(range(len(table.datasets)))
        content = catalog.build(choice, values, table, sets)
        cls = choice.analysis_class
        params = {"@class": "AnalysisParameters", "$id": AW.SCHEMA[cls], "version": AW.VERSION.get(cls, "0.0.0"),
                  "content": content}
        idx = list(range(len(table.datasets))) if sets is None else sets
        title = choice.title(table.title, values)
        names = {x.title for x in self.project.analyses}
        base, n = title, 2
        while title in names:
            title, n = f"{base} ({n})", n + 1
        a = Analysis(title, cls, params, {}, [table.sheet_uid] if table.sheet_uid else [],
                     [table.datasets[i].uid for i in idx if table.datasets[i].uid], all_data=sets is None)
        selected = None if sets is None else [table.datasets[i] for i in sets]
        self.undo.push(_AddAnalysis(self, a, table, selected))
        return a

    def set_parameters(self, a: Analysis, choice: catalog.Choice, values: dict, before: dict | None = None) -> None:
        """Apply the options a parameter dialog shows (`values`; `before`:
        what it showed when opened, by default what the parameters hold).
        Only what the changed options build differently is written into the
        parameters: everything the dialog does not show (Prism's own
        settings, a Multiple variables design, chosen pairs...) is kept, and
        accepting it unchanged changes nothing."""
        src = self.source_of(a)
        table, sets = (src[0], src[1]) if src is not None else (None, None)
        content = a.parameters.get("content")
        if not isinstance(content, dict):
            self.undo.push(_SetParameters(self, a, catalog.build(choice, values, table, sets)))
            return
        if before is None:
            shown = catalog.options_of(choice, content, sets)
            before = {f.key: shown.get(f.key) for f in choice.fields}
        unresolved = bool(INP.deleted_refs(content))  # a data set or row it uses was deleted: OK chooses what is shown
        if values == before and not unresolved:
            return
        new = catalog.build(choice, values, table, sets)  # the proposed values: checked against the data
        try:
            old = catalog.build(choice, before, table, sets)
        except ValueError:  # what was shown no longer fits the data (rows added since): compared, never refused
            old = catalog.build(choice, before, table, sets, strict=False)
        changed = _merge(content, old, new)
        held, built = catalog.options_of(choice, content), catalog.options_of(choice, new)
        for _ in range(3):  # (a method's group of options, then the method within it)
            # an option of which the parameters kept another value while it was of no use, or keep in two places:
            # what the dialog shows is what is used
            now = catalog.options_of(choice, changed)
            kept = {k: now[k] for k, v in values.items() if k in now and now[k] != v and built[k] == v
                    and (v != before.get(k) or held[k] == v)}
            if not kept:
                break
            changed = _merge(changed, catalog.build(choice, {**values, **kept}, table, sets, strict=False), new)
        if unresolved:
            changed = _resolve_from(changed, new)
        if changed != content:
            self._push_with_brackets(_SetParameters(self, a, changed), self._bracket_edits(table))

    def set_content(self, a: Analysis, content: dict) -> None:
        """New parameters for a sheet that reads no table (a generated curve, simulated data)."""
        if content != a.parameters.get("content"):
            self.undo.push(_SetParameters(self, a, content))

    def _parameters_changed(self, a: Analysis) -> None:
        for x in self._with_chained([a]):
            self._results.pop(id(x), None)
            self.analysisChanged.emit(x)

    # ------------------------------------------------------------ editing
    # Structural edits keep a table snapshot. Typing and pasting store only the affected cells.
    def change(self, table: DataTable, label: str, fn, *, row_map=None, structural=False, cells=None) -> bool:
        self.undo.settle()
        brackets = [] if structural else self._bracket_edits(table, row_map)
        before = _state(table) if cells is None else _cell_state(table, cells)
        previous = list(table.datasets)
        rows = _row_names(table) if row_map is not None else []
        numeric = [_numeric(d) for d in table.datasets] if table.kind == "multivariable" else None
        names = _variable_names(table) if numeric is not None else []
        fn()
        after = _state(table) if cells is None else _cell_state(table, cells)
        if (_same(before, after) if cells is None else before == after):
            return False
        follow = self._follow_variable_types(table, numeric) if numeric is not None and \
            [id(d) for d in previous] == [id(d) for d in table.datasets] else []  # added or removed: _follow_datasets
        follow += self._follow_rows(table, row_map, rows) if row_map is not None else []
        graphs = []
        if names and names != _variable_names(table):
            for ng in self.project.native_graphs:
                if ng.table is table and ng.options:
                    options = _follow_graph_variables(ng.options, names, previous, table)
                    if options != ng.options:
                        graphs.append((ng, options))
        if not follow and not graphs:
            self._push_with_brackets(_Change(self, table, label, before, after), brackets)
            return True
        self.undo.beginMacro(label)
        try:
            self.undo.push(_Change(self, table, label, before, after))
            for ng, options in graphs:
                self.set_native_options(ng, options=options)
            for a, content in follow:
                self.undo.push(_SetParameters(self, a, content))
            self._follow_brackets(brackets)
        finally:
            self.undo.endMacro()
        return True

    def _follow_variable_types(self, table: DataTable, numeric: list[bool]) -> list[tuple[Analysis, dict]]:
        """A cell edit made a variable text (or numbers again): the PCA or
        clustering analyses of all data sets that used every numeric variable
        of the table use every numeric variable still, as a new analysis would
        (a text label column drops out of their list, and a new, empty column
        typed into with text never stays in it). [(analysis, new parameters)]."""
        now = [_numeric(d) for d in table.datasets]
        if now == numeric:
            return []
        out = []
        for a in self.project.analyses:
            content = a.parameters.get("content")
            data = content.get("data") if isinstance(content, dict) else None
            refs = data.get("variables") if a.analysis_class in VARIABLE_LISTS and isinstance(data, dict) else None
            if not isinstance(refs, list) or not all(_is_ref(r) for r in refs):
                continue
            src = self.source_of(a)
            if src is None or src[0] is not table or src[1] is not None:
                continue
            if sorted(r["col"]["idx"] for r in refs) != [i for i, n in enumerate(numeric) if n]:
                continue  # a list of its own: kept as chosen
            have = {r["col"]["idx"]: r for r in refs}
            variables = [have.get(i) or {"col": {"idx": i, "title": d.title or "", **({"uid": d.uid} if d.uid else {})}}
                         for i, d in enumerate(table.datasets) if now[i]]
            if variables != refs:
                changed = copy.deepcopy(content)
                changed["data"]["variables"] = copy.deepcopy(variables)
                out.append((a, changed))
        return out

    def _follow_rows(self, table: DataTable, row_map, old_titles: list[str]) -> list[tuple[Analysis, dict]]:
        """Rows were inserted or deleted: what the parameters say of a row goes with it (the expected value
        entered for each row's outcome, a control row, the rows and cells of chosen pairs).
        old_titles: the row titles before the change."""
        out = []
        for a in self.project.analyses:
            content = a.parameters.get("content")
            src = self.source_of(a) if isinstance(content, dict) else None
            if src is None or src[0] is not table:
                continue
            changed = content
            if isinstance(content.get("postTests"), dict):
                m = {r: None if row_map(r) < 0 else row_map(r) for r in range(len(old_titles))}
                changed = {**content, "postTests": _remap_refs(content["postTests"], m, _row_names(table), old_titles, ("row",))}
            calc = content.get("calc")
            outs = calc.get("outcomes") if isinstance(calc, dict) else None
            if isinstance(outs, list) and all(isinstance(o, dict) and isinstance(o.get("rowIdx"), int) for o in outs):
                changed = {**changed, "calc": {**calc, "outcomes": copy.deepcopy(
                    [{**o, "rowIdx": row_map(o["rowIdx"] - 1) + 1} for o in outs if row_map(o["rowIdx"] - 1) >= 0])}}
            if changed != content:
                out.append((a, copy.deepcopy(changed)))
        return out

    def set_cell(self, table: DataTable, ds: DataSet, sub: int, row: int, text: str) -> None:
        self.set_cells(table, [(ds, sub, row, text)], f"Edit {table.title} row {row + 1}")

    def set_cells(self, table: DataTable, cells: list[tuple[DataSet, int, int, str]], label: str = "Paste") -> bool:
        """Cells [(data set, subcolumn, row, text)], as typed; the table grows to hold them."""

        cells = [(ds, sub, row, _as_date(table, ds, text)) for ds, sub, row, text in cells]

        def fn():
            for ds, sub, row, text in cells:
                col = ds.subcolumns[sub]
                if row >= len(col):
                    col.extend([""] * (row + 1 - len(col)))
                if not (text.strip() and col[row].strip()):  # emptied, or filled anew: the value that was
                    names = ds.cell_attributes.get((sub, row))  # excluded is gone, and its exclusion with it
                    if names and "EXCLUDED" in names:
                        names.discard("EXCLUDED")
                        if not names:
                            del ds.cell_attributes[(sub, row)]
                col[row] = text
                if text and row >= table.n_rows:
                    table.n_rows = row + 1

        return self.change(table, label, fn, cells=cells)

    def insert_rows(self, table: DataTable, at: int, n: int = 1) -> bool:
        def fn():
            for ds in _sets(table):
                for col in ds.subcolumns:
                    if at < len(col):
                        col[at:at] = [""] * n
                for name in META:
                    setattr(ds, name, {(s, r + n if r >= at else r): v for (s, r), v in getattr(ds, name).items()})
            if at < table.n_rows:
                table.n_rows += n

        return self.change(table, f"Insert {n} row(s)", fn, row_map=lambda r: r + n if r >= at else r)

    def delete_rows(self, table: DataTable, rows: set[int]) -> bool:
        gone = sorted(r for r in rows if r < table.n_rows)

        def fn():
            for ds in _sets(table):
                for col in ds.subcolumns:
                    col[:] = [v for r, v in enumerate(col) if r not in rows]
                for name in META:
                    setattr(ds, name, {(s, r - sum(1 for g in gone if g < r)): v
                                       for (s, r), v in getattr(ds, name).items() if r not in rows})
            table.n_rows -= len(gone)

        def remap(r):
            return -1 if r in rows else r - sum(g < r for g in gone)

        return self.change(table, f"Delete {len(gone)} row(s)", fn, row_map=remap) if gone else False

    def set_excluded(self, table: DataTable, cells: list[tuple[DataSet, int, int]], excluded: bool) -> bool:
        """Exclude (or include again) values: kept in the table, left out of
        analyses and graphs, shown in blue italics; saved as Prism stores them."""

        def fn():
            for ds, sub, row in cells:
                names = ds.cell_attributes.setdefault((sub, row), set())
                if excluded and ds.subcolumns[sub][row:row + 1] not in ([], [""]):
                    names.add("EXCLUDED")
                else:
                    names.discard("EXCLUDED")
                if not names:
                    del ds.cell_attributes[(sub, row)]

        return self.change(table, "Exclude" if excluded else "Include", fn, cells=cells)

    def _restore(self, table: DataTable, state) -> None:
        n_rows, title, datasets, sets = state
        renamed = table.title != title
        table.n_rows, table.title, table.datasets = n_rows, title, list(datasets)
        for ds, ds_title, subs, *meta in sets:
            ds.title = ds_title
            # An undo snapshot can predate Save As .prism, which removed PZFX X errors.
            if ds is table.x and len(subs) > len(ds.subcolumns):
                width = len(ds.subcolumns)
                subs = subs[:width]
                meta = [{k: v for k, v in m.items() if k[0] < width} for m in meta]
            ds.subcolumns = copy.deepcopy(subs)
            for name, v in zip(META, meta, strict=True):
                setattr(ds, name, copy.deepcopy(v))
        self._notify_edit(table, renamed)

    def _notify_edit(self, table, renamed=False):
        self.edited.add(id(table))
        self._edit_count[id(table)] = self._edit_count.get(id(table), 0) + 1
        self.tableEdited.emit(table)
        if renamed:
            self.sheetsChanged.emit()

    # ------------------------------------------------- data sets and titles
    def add_dataset(self, table: DataTable, at: int | None = None, title: str | None = None) -> DataSet | None:
        """A new, empty data set (column group) at position `at` (None: last)."""
        if table.kind == "nested":
            return None  # its subcolumn titles are per data set (not handled yet)
        at = len(table.datasets) if at is None else max(0, min(at, len(table.datasets)))
        n = table.subcolumns_per_dataset
        names = {d.title for d in table.datasets}
        if title is None:
            k = len(table.datasets)
            title = f"Data Set-{_letter(k)}"
            while title in names:
                k += 1
                title = f"Data Set-{_letter(k)}"
        ds = DataSet(title, [[""] * table.n_rows for _ in range(n)], format=table.data_format)
        self._change_datasets(table, f"Insert data set {title}", lambda: table.datasets.insert(at, ds))
        return ds

    def _change_datasets(self, table: DataTable, label: str, fn) -> bool:
        """A change to which data sets the table has (fn). What names data
        sets by position follows them: the parameters of the table's analyses
        (a control column, chosen pairs, variables of a model) and the
        per-data-set formatting of Refract's graphs. One undo step."""
        old = list(table.datasets)
        analysed = {id(a): self.source_of(a) for a in self.project.analyses}
        brackets = self._bracket_edits(table)
        self.undo.beginMacro(label)
        try:
            done = self.change(table, label, fn, structural=True)
            if done:
                self._follow_datasets(table, old, analysed)
                self._follow_brackets(brackets)
        finally:
            self.undo.endMacro()
        return done

    def _follow_datasets(self, table: DataTable, old: list[DataSet], analysed: dict) -> None:
        new = list(table.datasets)

        def place(items: list[DataSet], o: DataSet) -> int | None:
            return next((j for j, d in enumerate(items) if d is o), None)

        by_table = {i: place(new, o) for i, o in enumerate(old)}
        for a in self.project.analyses:
            before = analysed.get(id(a))
            if before is None or before[0] is not table or not isinstance(a.parameters.get("content"), dict):
                continue
            content = a.parameters["content"]
            cls = a.analysis_class
            if INP.refs_by_table(cls, content, table, before[1]):
                m, now, was = by_table, new, old
            else:  # by their index among the analysed data sets
                after = self.source_of(a)
                now = [new[i] for i in ((after[1] if after is not None else None) or range(len(new)))]
                m = {k: place(now, old[i]) for k, i in enumerate(before[1])}
                was = [old[i] for i in before[1]]
            variables = _variable_list(a, content, old, new, by_table, before[1] is None)
            if variables is None and all(v == k for k, v in (*m.items(), *by_table.items())):
                continue
            if "variableDesign" in content and cls not in INP.VARIABLES | INP.TABLE_REFS:
                # a t test, fit or survival analysis of variables: its design names the table's variables,
                # and a control group named by its level do; its other references (a fit's initial values per
                # group...) name the groups it makes
                design = _remap_refs({"variableDesign": content["variableDesign"]}, m,
                                     [d.title or "" for d in now], [d.title or "" for d in was])
                changed = _remap_refs({**copy.deepcopy(content), **design}, m, [d.title or "" for d in now],
                                      [d.title or "" for d in was], ("var",))
            else:
                changed = _remap_refs(content, m, [d.title or "" for d in now], [d.title or "" for d in was],
                                      by_table=by_table)
            if variables is not None:
                changed["data"]["variables"] = variables
            if cls == "SELECT_TRANSFORM":  # its definitions name the variables by letter (A: the first)
                _rename_variables(changed, m, [d.title or "" for d in was])
            if changed != content:
                self.undo.push(_SetParameters(self, a, changed))
        for ng in self.project.native_graphs:
            if ng.table is not table or not isinstance(ng.format, dict):
                continue
            was, now = (graph_types.places(ng.style, table.kind, len(x)) for x in (old, new))
            fmt = _remap_format(ng.format, graph_types.moved(was, now, by_table))
            if fmt != ng.format:
                self.undo.push(_NativeOptions(self, ng, {"format": ng.format}, {"format": fmt}))

    def delete_datasets(self, table: DataTable, sets: list[DataSet]) -> bool:
        """Remove data sets (at least one stays)."""
        if table.kind == "nested":
            return False
        keep = [d for d in table.datasets if not any(d is x for x in sets)]
        if not keep or len(keep) == len(table.datasets):
            return False

        def fn():
            table.datasets[:] = keep

        return self._change_datasets(table, f"Delete {len(table.datasets) - len(keep)} data set(s)", fn)

    def rename_dataset(self, table: DataTable, ds: DataSet, title: str) -> bool:
        return self.change(table, f"Rename data set {title}", lambda: setattr(ds, "title", title))

    def rename_table(self, table: DataTable, title: str) -> bool:
        title = title.strip()
        if not title or any(t is not table and t.title == title for t in self.project.tables):
            return False
        return self.change(table, f"Rename table {title}", lambda: setattr(table, "title", title))


META = ("cell_attributes", "cell_alignments", "cell_text_formats")


def _row_names(t: DataTable) -> list[str]:
    """Each row's title, or its number."""
    cells = t.row_titles.subcolumns[0] if t.row_titles is not None and t.row_titles.subcolumns else []
    return [(cells[r] if r < len(cells) else "") or str(r + 1) for r in range(t.n_rows)]


def _sets(t: DataTable) -> list[DataSet]:
    """The table's data sets holding cells (rows move together in all of them)."""
    return [*([t.row_titles] if t.row_titles else []), *([t.x] if t.x is not None and t.x.generated is None else []),
            *t.datasets]


def _state(t: DataTable):
    """Everything an edit can change: rows, the table title, which data sets
    it has (in order), and each data set's title, cells and cell metadata."""
    return (t.n_rows, t.title, list(t.datasets),
            [(ds, ds.title, copy.deepcopy(ds.subcolumns), *(copy.deepcopy(getattr(ds, m)) for m in META))
             for ds in _sets(t)])


def _same(a, b) -> bool:
    return (a[0] == b[0] and a[1] == b[1] and [id(d) for d in a[2]] == [id(d) for d in b[2]]
            and len(a[3]) == len(b[3])
            and all(x[0] is y[0] and x[1:] == y[1:] for x, y in zip(a[3], b[3], strict=True)))


def _merge(content: dict, old: dict, new: dict) -> dict:
    """content with what differs between `old` and `new` (parameters built
    from a dialog's values before and after the change) applied to it: keys
    whose built value changed take the new value, keys no longer built are
    removed, everything else stays as it is. Lists and data-set references
    are replaced whole."""
    out = copy.deepcopy(content)

    def walk(target: dict, o: dict, n: dict) -> None:
        for k in o.keys() - n.keys():
            target.pop(k, None)
        for k, nv in n.items():
            ov = o.get(k, _MISSING)
            if ov == nv:
                continue
            if isinstance(ov, dict) and isinstance(nv, dict) and not any(_is_ref(q, x) for q in (ov, nv) for x in AXES) \
                    and isinstance(target.get(k), dict):
                walk(target[k], ov, nv)
            else:
                target[k] = copy.deepcopy(nv)
                if k == "value" and "isAuto" in n:  # a value typed for what was automatic is used
                    target["isAuto"] = n["isAuto"]

    walk(out, old, new)
    return out


_MISSING = object()


def _resolve_from(content, built):
    """content with each reference left unresolved (its data set or row
    deleted: {"col": {"idx": None}}) replaced by the reference at the same
    place in `built` (the parameters the dialog's values build), where it
    has one: accepting Change Parameters chooses the data set it showed."""
    if isinstance(content, dict):
        if INP.unresolved(content):
            return copy.deepcopy(built) if any(_is_ref(built, x) for x in AXES) else content
        b = built if isinstance(built, dict) else {}
        # a regression's model lost the terms of a deleted variable: the terms shown, whatever their places
        return {k: copy.deepcopy(b[k]) if k in ("modelDef", "modelToCompare") and k in b and INP.deleted_refs(v)
                else _resolve_from(v, b.get(k)) for k, v in content.items()}
    if isinstance(content, list):
        b = built if isinstance(built, list) and len(built) == len(content) else [None] * len(content)
        return [_resolve_from(v, x) for v, x in zip(content, b, strict=True)]
    return content


# analyses of a Multiple-variables table that list the variables they use (data.variables)
VARIABLE_LISTS = {"PCA", "HIERARCHICAL_CLUSTERING", "K_MEANS_CLUSTERING"}


def _numeric(ds: DataSet) -> bool:
    """A variable of numbers only (a text cell makes it categorical; excluded cells do not count)."""
    return not any(c.strip() and to_number(c) is None and not ds.is_excluded(0, r)
                   for r, c in enumerate(ds.subcolumns[0] if ds.subcolumns else []))


def _variable_list(a: Analysis, content: dict, old: list[DataSet], new: list[DataSet],
                   m: dict[int, int | None], all_data: bool) -> list | None:
    """The data.variables list of a PCA or clustering after the table's data
    sets changed (old -> new, m: old index -> new index). An analysis of all
    data sets that used every numeric variable uses every numeric variable of
    the table still (one added is used too), as a new analysis would; any
    other list keeps its variables, at their new places, without the deleted
    ones (a deleted variable is not replaced by another). None: no such list,
    or nothing to change."""
    data = content.get("data")
    refs = data.get("variables") if a.analysis_class in VARIABLE_LISTS and isinstance(data, dict) else None
    if not isinstance(refs, list) or not all(_is_ref(r) for r in refs):
        return None
    was = [r["col"]["idx"] for r in refs]
    if all_data and sorted(was) == [i for i, d in enumerate(old) if _numeric(d)]:
        out = [{"col": {"idx": i, "title": d.title or "", **({"uid": d.uid} if d.uid else {})}}
               for i, d in enumerate(new) if _numeric(d)]
    else:
        out = [{**r, "col": {**r["col"], "idx": m[r["col"]["idx"]]}} for r in refs
               if m.get(r["col"]["idx"]) is not None]
    return None if out == refs else out


def _fill_variable_uids(a: Analysis, t: DataTable) -> None:
    """Complete data.variables entries without a uid (a variable added since:
    its data set got its uid when the table was written), as Prism needs."""
    content = a.parameters.get("content")
    data = content.get("data") if isinstance(content, dict) else None
    refs = data.get("variables") if a.analysis_class in VARIABLE_LISTS and isinstance(data, dict) else None
    for r in refs if isinstance(refs, list) else []:
        i = r["col"]["idx"] if _is_ref(r) else None
        if i is not None and 0 <= i < len(t.datasets) and "uid" not in r["col"] and t.datasets[i].uid:
            r["col"].update(title=t.datasets[i].title or "", uid=t.datasets[i].uid)


AXES = ("col", "row", "var")  # what a reference in analysis parameters names: a data set, a row, a level of a variable


def _is_ref(o, axis: str = "col") -> bool:
    """A data set named by position in analysis parameters: {"col": {"idx": n, ...}}. Or, by axis, a
    row ({"row": {"idx": n}}) or a group of a variable's level ({"var": {"factorList": [...]}})."""
    c = o.get(axis) if isinstance(o, dict) else None
    if axis == "var":
        return isinstance(c, dict) and isinstance(c.get("factorList"), list)
    return isinstance(c, dict) and isinstance(c.get("idx"), int) and not isinstance(c["idx"], bool)


def _remap_refs(content: dict, m: dict[int, int | None], titles: list[str],
                old_titles: list[str] | None = None, axes: tuple[str, ...] = ("col", "var"),
                by_table: dict[int, int | None] | None = None) -> dict:
    """Analysis parameters with every data-set reference moved to the data
    set's new position (m: old index -> new index, None: deleted). A
    reference to a deleted data set the analysis uses is never moved to
    another data set: it stays unresolved ({"col": {"idx": None, "title":
    ...}}), and the analysis asks for a new choice (inputs.deleted_refs).
    A chosen pair with a deleted data set is dropped while other pairs
    remain (the remaining ones keep their data sets); when none would
    remain, the pairs stay, unresolved. A reference that does not matter
    to the analysis (the control of a design without one) falls back to
    the first data set, as a new dialog would choose. old_titles: the
    titles of the data sets the old indices name (an unresolved reference
    keeps its data set's title, to say which one to choose again). A
    setting kept per data set ({"dataSet": ref, ...}) of a deleted data
    set is dropped. So is a term of a regression's second model while the
    two are not compared, and the variable a PCA would predict if asked to.
    axes: which references to move, those to data sets ("col") and to
    levels of variables ("var"), or those to rows ("row": m and the titles
    are then the rows'). by_table: the same map for what counts the table's
    data sets whatever is analysed (inputs.TABLE_KEYS)."""
    gone = object()

    def moved(ref: dict, m: dict) -> dict:
        i = ref["idx"]
        out = {**ref, "idx": gone if m[i] is None else m[i]}
        if m[i] is None and old_titles is not None and 0 <= i < len(old_titles):
            out["title"] = old_titles[i] or ref.get("title")  # its own may be from before a renaming
        return out

    def walk(o, key=None, design=(None, None), m=m):
        if isinstance(o, dict):
            inner = INP.pair_design(key, o, design)
            out = {k: walk(v, k, inner, by_table if by_table is not None and k in INP.TABLE_KEYS else m) for k, v in o.items()}
            for axis in axes:
                if axis != "var" and _is_ref(o, axis) and o[axis]["idx"] in m:
                    out[axis] = moved(o[axis], m)
                elif axis == "var" and _is_ref(o, axis):  # the variables' own places, not {"col"} references
                    v = out[axis] = dict(out[axis])
                    if isinstance(v.get("response"), dict) and v["response"].get("idx") in m:
                        v["response"] = moved(v["response"], m)
                    v["factorList"] = [{**e, "var": moved(e["var"], m)} if isinstance(e, dict) and isinstance(e.get("var"), dict)
                                       and e["var"].get("idx") in m else e for e in v["factorList"]]
            return out
        if isinstance(o, list):
            items = [walk(v, key, design, m) for v in o]
            # a setting per data set ({"dataSet": ref, ...}: a fit's initial value...) of a deleted one goes
            # with it; the others keep theirs
            items = [p for p in items if not (isinstance(p, dict) and _dead(p.get("dataSet")))]
            if key in ("variableInfo", "pointDef", "values"):  # what is kept about a variable, or its value at a point
                items = [p for p in items if not (isinstance(p, dict) and _dead(p.get("variable")))]
            if key == "selectedPairIDList":
                alive = [p for p in items if not (isinstance(p, list) and any(_dead(x, design[1]) for x in p))]
                if alive:
                    items = alive
            return items
        return o

    def _parts(x) -> list[tuple[str, dict]]:
        """The parts of a reference that name something deleted: [("col" or "row", the part)]."""
        if not isinstance(x, dict):
            return []
        v = x["var"] if _is_ref(x, "var") else {}
        found = [("col", x.get("col")), ("row", x.get("row")), ("col", v.get("response")),
                 *(("col", (e or {}).get("var")) for e in v.get("factorList") or [])]
        return [(axis, q) for axis, q in found if isinstance(q, dict) and q.get("idx") is gone]

    def _dead(x, means=None) -> bool:
        return any(INP.ref_in_use(None, None, axis, means) for axis, _ in _parts(x))

    def settle(o, key=None, design=(None, None)):
        if isinstance(o, dict):
            if _parts(o):
                o = copy.deepcopy(o, {id(gone): gone})
                for axis, c in _parts(o):
                    c.pop("uid", None)
                    if INP.ref_in_use(key, design[0], axis, design[1]):
                        c["idx"] = None  # unresolved: its title says which data set or row it was
                    else:
                        c["idx"] = 0
                        if "title" in c:
                            c["title"] = titles[0] if titles else ""
                return o
            inner = INP.pair_design(key, o, design)
            return {k: settle(v, k, inner) for k, v in o.items()}
        if isinstance(o, list):
            return [settle(v, key, design) for v in o]
        return o

    out = walk(content)
    mc = out.get("modelComparison")
    if isinstance(mc, dict) and mc.get("method") == "NO" and isinstance(mc.get("modelToCompare"), list):
        mc["modelToCompare"] = [c for c in mc["modelToCompare"] if not any(map(_dead, (c or {}).get("variables") or []))]
    pcr = (out.get("calc") or {}).get("regression") if isinstance(out.get("calc"), dict) else None
    if isinstance(pcr, dict) and not pcr.get("run") and _dead(pcr.get("dependentVariable")):
        pcr["dependentVariable"] = {"col": {"idx": -1}}
    return settle(out)


def _rename_variables(content: dict, m: dict[int, int | None], titles: list[str]) -> None:
    """Select and Transform's definitions with each variable letter following its data set (m: old
    index -> new index, None: deleted; a deleted one is kept by title, never another variable's letter).
    Its row filters name transforms entries, not variables: they stay."""
    for tr in content.get("transforms") or []:
        if isinstance(tr, dict) and isinstance(tr.get("definition"), str):
            was = tr["definition"]
            tr["definition"] = TR.rename_variables(was, m, titles)
            # a title that is its definition's text (an expression's own title) follows it; a variable's
            # title (definition "B") or one typed by the user stays
            if tr.get("title") == was and was.strip().upper() not in {TR.variable_letter(i) for i in range(len(titles))} \
                    and not TR.deleted_variables(tr["definition"]):
                tr["title"] = tr["definition"]


def _variable_names(table):
    return [ds.title or f"Variable {i + 1}" for i, ds in enumerate(table.datasets)]


def _follow_graph_variables(options, names, old, table):
    """Follow the actual column across a rename, insertion or deletion, including untitled columns."""
    updated = dict(options)
    deleted = list(options.get("deletedVariables", []))
    now = _variable_names(table)
    for role in ("x", "y", "color", "size", "lines"):
        name = options.get(role)
        if not name or names.count(name) != 1 or role in deleted:
            continue
        source = old[names.index(name)]
        index = next((i for i, ds in enumerate(table.datasets) if ds is source), None)
        if index is None:
            deleted.append(role)
        else:
            updated[role] = now[index]
    if deleted:
        updated["deletedVariables"] = deleted
    return updated


def _remap_format(fmt: dict, m: dict[int, int | None]) -> dict:
    """A Refract graph's format with what is kept per data set (its colours
    and symbols under "sets", its legend text under "texts", whether that
    is locked or grouped) moved to the data set's new position; a deleted
    data set's entries go."""
    out = dict(fmt)
    if isinstance(fmt.get("sets"), dict):
        sets = {}
        for k, v in fmt["sets"].items():
            j = m.get(int(k), int(k)) if str(k).lstrip("-").isdigit() else k
            if j is not None:
                sets[str(j)] = v
        out["sets"] = sets

    def new(k):
        kind, _, n = k.partition(".")
        if kind != "legend" or not n.isdigit():
            return k
        j = m.get(int(n), int(n))
        return None if j is None else f"legend.{j}"

    return formatting.rekeyed(out, new)


def _drop(items: list, obj) -> None:
    """Remove obj itself (list.remove would compare dataclasses by value)."""
    for i, x in enumerate(items):
        if x is obj:
            del items[i]
            return


def _letter(i: int) -> str:
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


class _PrismFormat(QUndoCommand):
    def __init__(self, doc: Document, index: int, before: dict, after: dict):
        super().__init__(f"Format graph: {doc.project.graphs[index].title}")
        self.doc, self.index, self.before, self.after = doc, index, before, after

    def _apply(self, fmt: dict) -> None:
        uid = self.doc.project.graphs[self.index].uid
        if fmt:
            self.doc.prism_formats[uid] = copy.deepcopy(fmt)
        else:
            self.doc.prism_formats.pop(uid, None)
        self.doc.prismGraphChanged.emit(self.index)

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class _SetMarks(QUndoCommand):
    """A sheet's colour, floating notes or freezing."""

    def __init__(self, doc: Document, sheet, label: str, before: SM.Marks, after: SM.Marks):
        super().__init__(f"{label}: {sheet.title}")
        self.doc, self.sheet, self.before, self.after = doc, sheet, before, after

    def _apply(self, m: SM.Marks) -> None:
        d = self.doc
        was = d.marks(self.sheet)
        d._marks[id(self.sheet)] = (self.sheet, m)
        d.marksChanged.emit(self.sheet)
        if was.frozen == m.frozen:
            return
        if isinstance(self.sheet, Analysis):
            d._parameters_changed(self.sheet)
        elif isinstance(self.sheet, NativeGraph):
            d.nativeGraphChanged.emit(self.sheet)
        else:
            d.prismGraphChanged.emit(next(i for i, g in enumerate(d.project.graphs) if g is self.sheet))

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class _AddLayout(QUndoCommand):
    def __init__(self, doc: Document, nl: NativeLayout):
        super().__init__(f"New layout: {nl.title}")
        self.doc, self.nl = doc, nl

    def redo(self) -> None:
        self.doc.project.native_layouts.append(self.nl)
        self.doc.sheetsChanged.emit()

    def undo(self) -> None:
        _drop(self.doc.project.native_layouts, self.nl)
        self.doc.sheetsChanged.emit()


class _Delete(QUndoCommand):
    """Take a sheet out again: the command that added it, the other way round."""

    def __init__(self, doc: Document, add: QUndoCommand, where: list, index: int):
        super().__init__(add.text().replace("New ", "Delete ", 1).replace("Analyze: ", "Delete results: ", 1))
        self.doc, self.add, self.where, self.index = doc, add, where, index

    def redo(self) -> None:
        self.add.undo()

    def undo(self) -> None:
        self.add.redo()  # at the end: back to its place
        self.where.insert(self.index, self.where.pop())
        self.doc.sheetsChanged.emit()


class _LayoutChange(QUndoCommand):
    def __init__(self, doc: Document, nl: NativeLayout, label: str, before: dict, after: dict):
        super().__init__(label)
        self.doc, self.nl, self.before, self.after = doc, nl, before, after

    def _apply(self, values: dict) -> None:
        for k, v in values.items():
            setattr(self.nl, k, copy.deepcopy(v))
        self.doc.layoutChanged.emit(self.nl)
        if "title" in values:
            self.doc.sheetsChanged.emit()

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class _AddNative(QUndoCommand):
    def __init__(self, doc: Document, ng: NativeGraph):
        super().__init__(f"New graph: {ng.title}")
        self.doc, self.ng = doc, ng

    def redo(self) -> None:
        self.doc.project.native_graphs.append(self.ng)
        self.doc.sheetsChanged.emit()

    def undo(self) -> None:
        _drop(self.doc.project.native_graphs, self.ng)
        self.doc.sheetsChanged.emit()


class _NativeOptions(QUndoCommand):
    def __init__(self, doc: Document, ng: NativeGraph, before: dict, after: dict):
        super().__init__(f"Format graph: {ng.title}")
        self.doc, self.ng, self.before, self.after = doc, ng, before, after

    def _apply(self, values: dict) -> None:
        for k, v in values.items():
            setattr(self.ng, k, v)
        self.doc.nativeGraphChanged.emit(self.ng)

    def redo(self) -> None:
        self._apply(self.after)

    def undo(self) -> None:
        self._apply(self.before)


class _AddTable(QUndoCommand):
    def __init__(self, doc: Document, t: DataTable):
        super().__init__(f"New table: {t.title}")
        self.doc, self.t = doc, t

    def redo(self) -> None:
        self.doc.new_tables[id(self.t)] = self.t
        tables = self.doc.project.tables
        last = max((i for i, x in enumerate(tables) if not x.is_result), default=-1)
        tables.insert(last + 1, self.t)  # after the other data tables (result tables stay last)
        self.doc.sheetsChanged.emit()

    def undo(self) -> None:
        _drop(self.doc.project.tables, self.t)
        key = id(self.t)
        if key not in self.doc.tables_written:
            self.doc.new_tables.pop(key, None)
        self.doc._changed_cache.pop(key, None)
        self.doc._edit_count.pop(key, None)
        self.doc.edited.discard(key)
        self.doc.sheetsChanged.emit()


class _AddAnalysis(QUndoCommand):
    def __init__(self, doc: Document, a: Analysis, table: DataTable, selected: list[DataSet] | None):
        super().__init__(f"Analyze: {a.title}")
        self.doc, self.a = doc, a
        self.source = table, selected

    def redo(self) -> None:
        self.doc.created[id(self.a)] = self.source
        self.doc.project.analyses.append(self.a)
        self.doc.sheetsChanged.emit()

    def undo(self) -> None:
        _drop(self.doc.project.analyses, self.a)
        self.doc.created.pop(id(self.a), None)
        self.doc._results.pop(id(self.a), None)
        self.doc.sheetsChanged.emit()


class _SetParameters(QUndoCommand):
    def __init__(self, doc: Document, a: Analysis, content: dict):
        super().__init__(f"Change parameters: {a.title}")
        self.doc, self.a = doc, a
        self.before, self.after = copy.deepcopy(a.parameters["content"]), content

    def redo(self) -> None:
        self.a.parameters["content"] = copy.deepcopy(self.after)
        self.doc._parameters_changed(self.a)

    def undo(self) -> None:
        self.a.parameters["content"] = copy.deepcopy(self.before)
        self.doc._parameters_changed(self.a)


@dataclass
class _CellState:
    rows: int
    columns: dict


def _cell_state(table, cells):
    # Preserve column lengths too: blank pastes can extend a column without growing the table.
    columns = {}
    for ds, sub, row, *_ in cells:
        col = ds.subcolumns[sub]
        values = columns.setdefault((id(ds), sub), (ds, len(col), {}))[2]
        flags = ds.cell_attributes.get((sub, row))
        values[row] = (col[row] if row < len(col) else "", None if flags is None else flags.copy())
    return _CellState(table.n_rows, columns)


def _apply_change(doc, table, state):
    if not isinstance(state, _CellState):
        doc._restore(table, state)
        return
    table.n_rows = state.rows
    for (_, sub), (ds, length, values) in state.columns.items():
        if sub >= len(ds.subcolumns):  # X errors removed by conversion from PZFX
            continue
        col = ds.subcolumns[sub]
        del col[length:]
        col.extend([""] * (length - len(col)))
        for row, (value, flags) in values.items():
            if row < length:
                col[row] = value
            if flags is None:
                ds.cell_attributes.pop((sub, row), None)
            else:
                ds.cell_attributes[sub, row] = flags.copy()
    doc._notify_edit(table)


class _Change(QUndoCommand):
    def __init__(self, doc: Document, table: DataTable, label: str, before, after):
        super().__init__(label)
        self.doc, self.table, self.before, self.after = doc, table, before, after

    def redo(self) -> None:  # also the first push: the change is already made, this re-emits it
        _apply_change(self.doc, self.table, self.after)

    def undo(self) -> None:
        _apply_change(self.doc, self.table, self.before)
