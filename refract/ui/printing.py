"""Print the shown sheet: a graph or a layout on its page, a data table, every page of a results sheet, an info
sheet. Tables run over as many pages as they need, their headings repeated."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from PySide6.QtCore import QDateTime, QLocale, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPageLayout, QPainter, QPen
from PySide6.QtWidgets import QLabel, QMessageBox

from ..render import page as PG
from ..render import qt as Q
from . import prefs

ROW, HEAD, TITLE = 14.0, 15.0, 22.0  # pt: a row, a heading row, the sheet's title
HEADER = 18.0  # pt: the line with the project's name and the date
MARGIN = 6.0  # pt inside the printer's own margins
Draw = Callable[[QPainter, float, float], None]  # draws one page of this size (points)


@dataclass
class Block:
    """A table to print: heading rows of (first column, last column, text), then rows of cells; `keep` columns are
    repeated on every page when the others do not fit one."""

    title: str
    widths: list[float]
    heads: list[list[tuple[int, int, str]]]
    rows: list[list[str]]
    keep: int = 0
    left: set[int] = field(default_factory=set)  # columns set on the left (texts)
    bold: set[int] = field(default_factory=set)  # rows in bold


def _font(size: float = 9.0, bold: bool = False) -> QFont:
    f = QFont("Arial")
    f.setPixelSize(max(1, round(size)))
    f.setBold(bold)
    return f


def _width(text: str, bold: bool = False) -> float:
    return Q.text_width(Q._metrics(Q._font("Arial", 9.0, bold)), text) + 10


def split_columns(widths: list[float], keep: int, room: float) -> list[list[int]]:
    """Columns shared out over pages `room` wide; the first `keep` on each."""
    fixed = list(range(keep))
    base = sum(widths[:keep])
    out, cur, used = [], [], base
    for c in range(keep, len(widths)):
        if cur and used + widths[c] > room:
            out.append(fixed + cur)
            cur, used = [], base
        cur.append(c)
        used += widths[c]
    if cur or not out:
        out.append(fixed + cur)
    return out


def _table_page(b: Block, cols: list[int], rows: range, title: str) -> Draw:
    def draw(p: QPainter, w: float, _h: float) -> None:
        p.setPen(Qt.black)
        p.setFont(_font(12, True))
        p.drawText(QRectF(0, 0, w, TITLE - 6), Qt.AlignLeft | Qt.AlignVCenter, title)
        room = sum(b.widths[c] for c in cols)
        k = min(1.0, w / room) if room else 1.0  # a single column wider than the page
        xs, x = {}, 0.0
        for c in cols:
            xs[c] = x
            x += b.widths[c] * k
        y = TITLE
        p.setFont(_font(9, True))
        for line in b.heads:
            for first, last, text in line:
                on = [c for c in cols if first <= c <= last]
                if on:
                    r = QRectF(xs[on[0]], y, sum(b.widths[c] * k for c in on), HEAD)
                    p.drawText(r.adjusted(3, 0, -3, 0), Qt.AlignCenter, _cut(text, r.width() - 6, True))
            y += HEAD
        if b.heads:
            p.drawLine(0, round(y), round(x), round(y))
        for i in rows:
            p.setFont(_font(9, i in b.bold))
            for c in cols:
                text = b.rows[i][c] if c < len(b.rows[i]) else ""
                if text:
                    over = c in b.left and i in b.bold  # a heading may run over the empty cells beside it
                    r = QRectF(xs[c], y, (w - xs[c]) if over else b.widths[c] * k, ROW)
                    p.drawText(r.adjusted(3, 0, -3, 0), (Qt.AlignLeft if c in b.left else Qt.AlignRight) |
                               Qt.AlignVCenter, _cut(text, r.width() - 6, i in b.bold))
            y += ROW
        if prefs.get("print/grid") and len(rows):
            p.setPen(QPen(QColor("#a0a0a0"), 0.5))
            top = y - ROW * len(rows)
            for i in range(len(rows) + 1):
                p.drawLine(QPointF(0, top + i * ROW), QPointF(x, top + i * ROW))
            for n, i in enumerate(rows):
                heading = i in b.bold and sum(map(bool, b.rows[i])) == 1  # its text runs over the cells beside it
                for at in (0.0, x) if heading else (*xs.values(), x):
                    p.drawLine(QPointF(at, top + n * ROW), QPointF(at, top + (n + 1) * ROW))

    return draw


def _cut(text: str, room: float, bold: bool) -> str:
    text = text.replace("\n", " ")
    if _width(text, bold) - 10 <= room:
        return text
    while text and _width(text + "\u2026", bold) - 10 > room:
        text = text[:-1]
    return text + "\u2026"


def broken(text: str, room: float, wide: Callable[[str], float]) -> list[str]:
    """A text's lines, none wider than room (a word that is too long for one is broken too)."""
    lines: list[str] = []
    for para in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        indent = para[:len(para) - len(para.lstrip(" "))]
        cur = ""
        for word in (indent + para[len(indent):].replace(" ", "\0")).split("\0"):
            if cur and wide(f"{cur} {word}") > room:
                lines.append(cur)
                cur = indent + word
            else:
                cur = f"{cur} {word}" if cur else word
            while len(cur) > 1 and wide(cur) > room:
                n = len(cur) - 1
                while n > 1 and wide(cur[:n]) > room:
                    n -= 1
                lines.append(cur[:n])
                cur = cur[n:]
        lines.append(cur)
    return lines


def _fitted(b: Block, w: float) -> Block:
    """The block with long texts in full: their columns take the room that is left on the page, and what still does
    not fit goes on in further rows."""
    widths = list(b.widths)
    full = {c: max((_width(row[c], i in b.bold) for i, row in enumerate(b.rows) if c < len(row) and
                    not (i in b.bold and sum(map(bool, row)) == 1)), default=0.0) for c in b.left if c < len(widths)}
    lack = {c: f - widths[c] for c, f in full.items() if f > widths[c]}
    room = w - sum(widths)
    if lack and room > 0:
        for c, f in lack.items():
            widths[c] += f * min(1.0, room / sum(lack.values()))
    rows, bold = [], set()
    for i, row in enumerate(b.rows):
        heavy = i in b.bold
        parts = {c: broken(row[c], min(widths[c], w) - 9, lambda s, heavy=heavy: _width(s, heavy) - 10)
                 for c in full if c < len(row) and not heavy}
        for n in range(max([1, *map(len, parts.values())])):
            if heavy:
                bold.add(len(rows))
            rows.append([(parts[c][n] if n < len(parts[c]) else "") if c in parts else text if n == 0 else ""
                         for c, text in enumerate(row)])
    return Block(b.title, widths, b.heads, rows, b.keep, b.left, bold)


def table_pages(b: Block, w: float, h: float) -> list[Draw]:
    out = []
    b = _fitted(b, w)
    per = max(1, int((h - TITLE - HEAD * len(b.heads)) // ROW))
    parts = split_columns(b.widths, b.keep, w)
    for at in range(0, max(len(b.rows), 1), per):
        for cols in parts:
            n = len(out) + 1
            out.append(_table_page(b, cols, range(at, min(at + per, len(b.rows))), b.title if n == 1 else
                                   f"{b.title} ({n})"))
    return out


# ------------------------------------------------------------- the sheets' content
def data_table(sheet) -> Block:
    """A data table's grid (refract.ui.grid.TableSheet): row numbers, two heading rows, the filled rows."""
    m, t = sheet.model_, sheet.table
    groups: dict = {}
    for k, c in enumerate(m.cols):
        groups.setdefault(c.gid, [k + 1, k + 1, c.title])[1] = k + 1
    last = max((r for r in range(t.n_rows) if any(m.text(r, c).strip() for c, col in enumerate(m.cols)
                                                       if not col.series)), default=-1)
    rows = [[str(r + 1), *(m.text(r, c) for c in range(len(m.cols)))] for r in range(last + 1)]
    names = [(k + 1, k + 1, c.label) for k, c in enumerate(m.cols)]
    widths = [_width(str(len(rows) + 1))]
    for k, c in enumerate(m.cols):
        widths.append(min(max([44.0, _width(c.label, True), *(_width(row[k + 1]) for row in rows)]), 160.0))
    for first, end, title in groups.values():  # room for the data sets' titles
        lack = min(_width(title, True), 160.0) - sum(widths[first:end + 1])
        for k in range(first, end + 1) if lack > 0 else ():
            widths[k] += lack / (end - first + 1)
    texts = {k + 1 for k in range(len(m.cols)) if any(row[k + 1] and not _is_number(row[k + 1]) for row in rows)}
    return Block(t.title, widths, [[tuple(g) for g in groups.values()], names], rows, 1, texts)


def _is_number(text: str) -> bool:
    from ..model.document import to_number

    return to_number(text) is not None


def widget_table(w, title: str) -> Block:
    """A results page (a QTableWidget: refract.ui.views.ReportPage, a computed table)."""
    headed = not w.horizontalHeader().isHidden() and not hasattr(w, "page")
    side = headed and not w.verticalHeader().isHidden() and w.verticalHeaderItem(0) is not None
    rows, bold = [], set()
    for r in range(w.rowCount()):
        items = [w.item(r, c) for c in range(w.columnCount())]
        rows.append(([w.verticalHeaderItem(r).text() if w.verticalHeaderItem(r) else ""] if side else []) +
                    [i.text() if i is not None else "" for i in items])
        if any(i is not None and i.text() and i.font().bold() for i in items):
            bold.add(r)
    n = w.columnCount() + side
    widths = [min(max([44.0, *(_width(row[c], i in bold) for i, row in enumerate(rows)
                               if not (i in bold and sum(map(bool, row)) == 1))]), 260.0) for c in range(n)]
    heads = [[(c + side, c + side, w.horizontalHeaderItem(c).text()) for c in range(w.columnCount())
              if w.horizontalHeaderItem(c)]] if headed else []
    for c, _c, text in heads[0] if heads else ():
        widths[c] = max(widths[c], min(_width(text, True), 160.0))
    return Block(title, widths, heads, rows, 1, {0}, bold)


def _text_pages(title: str, text: str, w: float, h: float) -> list[Draw]:
    """Running text, broken into lines and pages."""
    m = Q._metrics(Q._font("Arial", 10.0))
    lines = broken(text, w - 12, lambda s: Q.text_width(m, s))
    per = max(1, int((h - TITLE) // ROW))

    def page(part, n):
        def draw(p, w, _h):
            p.setPen(Qt.black)
            p.setFont(_font(12, True))
            p.drawText(QRectF(0, 0, w, TITLE - 6), Qt.AlignLeft | Qt.AlignVCenter, title if n == 0 else f"{title} ({n + 1})")
            p.setFont(_font(10))
            for i, line in enumerate(part):
                p.drawText(QRectF(3, TITLE + i * ROW, w, ROW), Qt.AlignLeft | Qt.AlignVCenter, line)

        return draw

    return [page(lines[at:at + per], n) for n, at in enumerate(range(0, len(lines), per))]


def graph_page(canvas) -> Draw:
    """A graph where it lies on its page: moved onto the paper's printable area when it reaches beyond it, made
    smaller when it does not fit."""
    g, lay = canvas.graph, canvas.lay
    (pw, ph), (x, y) = canvas.page, canvas.graph_at
    left, top, right, bottom = canvas.margins

    def draw(p: QPainter, w: float, h: float) -> None:
        gw, gh = lay.width + left + right, lay.height + top + bottom
        k = min(w / gw, h / gh, 1.0)
        # its middle on the page shown, from the page's middle: the paper's size need not be the page's
        cx, cy = x + (lay.width + right - left) / 2 - pw / 2, y + (lay.height + bottom - top) / 2 - ph / 2
        at_x = min(max(w / 2 + cx - gw * k / 2, 0.0), w - gw * k)
        at_y = min(max(h / 2 + cy - gh * k / 2, 0.0), h - gh * k)
        p.translate(at_x + left * k, at_y + top * k)
        p.scale(k, k)
        Q.draw(p, g, lay)

    return draw


def layout_page(page: PG.Page) -> Draw:
    def draw(p: QPainter, w: float, h: float) -> None:
        k = min(w / page.width, h / page.height, 1.0)
        p.translate((w - page.width * k) / 2, (h - page.height * k) / 2)
        p.scale(k, k)
        PG.draw(p, page)

    return draw


def printable(view) -> bool:
    from .layout_view import _Base
    from .views import GraphView, InfoView, ResultView, TableSheet

    if isinstance(view, GraphView):
        return view.graph is not None
    if isinstance(view, _Base):
        return view.page is not None and view.graph is not None
    return isinstance(view, TableSheet | ResultView | InfoView)


def landscape(view) -> bool:
    from .layout_view import _Base
    from .views import GraphView

    if isinstance(view, GraphView):  # on the page it is shown on
        return view.canvas is not None and view.canvas.page[0] > view.canvas.page[1]
    return isinstance(view, _Base) and view.page is not None and view.page.width > view.page.height


def pages(view, w: float, h: float) -> list[Draw]:
    """The pages a sheet prints as, on paper with this room (points)."""
    from .layout_view import _Base
    from .views import GraphView, InfoView, ResultView, TableSheet

    if isinstance(view, GraphView):
        return [graph_page(view.canvas)]
    if isinstance(view, _Base):
        return [layout_page(view.page)]
    if isinstance(view, TableSheet):
        return table_pages(data_table(view), w, h)
    if isinstance(view, InfoView):
        info = view.info
        out = table_pages(Block(info.title, [180.0, max(200.0, w - 180.0)], [[(0, 0, "Constant"), (1, 1, "Value")]],
                                [list(c) for c in info.constants], 0, {0, 1}), w, h) if info.constants else []
        return out + (_text_pages("Notes" if out else info.title, info.notes, w, h) if info.notes.strip() or not out
                      else [])
    if isinstance(view, ResultView):
        out = []
        for k in range(view.tabs.count()):
            tab, name = view.tabs.widget(k), f"{view.analysis.title}: {view.tabs.tabText(k)}"
            if isinstance(tab, TableSheet):
                out += table_pages(data_table(tab), w, h)
            elif hasattr(tab, "horizontalHeaderItem") and tab is not view.comparison:
                out += table_pages(widget_table(tab, name), w, h)
            elif isinstance(tab, QLabel) and tab.text():  # why there are no results
                out += _text_pages(name, tab.text(), w, h)
        return out
    return []


def page_header(words: str) -> Draw:
    """A line at the top of a page."""
    def draw(p: QPainter, w: float, _h: float) -> None:
        p.setPen(QColor("#555555"))
        p.setFont(_font(8))
        p.drawText(QRectF(0, 0, w, HEADER - 6), Qt.AlignLeft | Qt.AlignVCenter, _cut(words, w, False))

    return draw


def print_view(view, printer, header: str = "") -> int:
    """Draw the sheet on a printer whose settings were chosen, the header's words on top of each page. Returns the
    number of pages."""
    r = printer.pageRect(printer.Unit.DevicePixel)
    k = printer.resolution() / 72
    w, h = r.width() / k - 2 * MARGIN, r.height() / k - 2 * MARGIN
    down = HEADER if header else 0.0
    drawn = pages(view, w, h - down)
    first = printer.fromPage() or 1
    last = printer.toPage() or len(drawn)
    chosen = drawn[first - 1:last]
    if not chosen:  # pages beyond the last: no empty sheet
        return 0
    p = Q.painter(printer, printer.outputFileName() or printer.printerName())
    try:
        for n, draw in enumerate(chosen):
            if n:
                printer.newPage()
            p.save()
            p.scale(k, k)  # the painter's origin is the printable area's corner
            p.translate(MARGIN, MARGIN)
            if header:
                p.save()
                page_header(header)(p, w, h)
                p.restore()
                p.translate(0, down)
            draw(p, w, h - down)
            p.restore()
    finally:
        p.end()
    return len(chosen)


def header_words(window) -> str:
    """The project, the sheet and the time, for the line on top of each page."""
    item = window.nav.currentItem()
    when = QLocale().toString(QDateTime.currentDateTime(), QLocale.ShortFormat)
    return "   \u00b7   ".join(x for x in (window.doc.name, item.text(0) if item is not None else "", when) if x)


def run(window, view) -> bool:
    """The system's print dialog, then the sheet on paper."""
    from PySide6.QtPrintSupport import QPrintDialog, QPrinter

    if not printable(view):
        return False
    printer = QPrinter(QPrinter.HighResolution)
    if landscape(view):
        printer.setPageOrientation(QPageLayout.Orientation.Landscape)
    if QPrintDialog(printer, window).exec() != QPrintDialog.Accepted:
        return False
    try:
        n = print_view(view, printer, header_words(window) if prefs.get("print/header") else "")
        if not n:
            QMessageBox.information(window, "Print", "Nothing was printed: the sheet has no pages in the range chosen.")
        return n > 0
    except OSError as e:
        QMessageBox.warning(window, "Print", f"Nothing was printed:\n{e}")
        return False
