"""The Arrange group and Resize (a part of the main window): the graphs of a Refract layout, and the texts, brackets
and drawn objects of a graph - in front, behind, aligned, evenly spaced, locked, grouped."""

from __future__ import annotations

import copy

from PySide6.QtWidgets import (
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QMenu,
    QMessageBox,
)

from . import look, prefs
from .layout_view import NativeLayoutView
from .views import GraphView

PERCENTS = (50, 67, 75, 90, 110, 125, 150, 200)
EDGE = 36.0  # pt: half an inch from the page's edges


class SizeDialog(look.Dialog):
    """The size of a graph's plotting area (given and read in inches), its proportions kept or not."""

    def __init__(self, width: float, height: float, parent=None):
        super().__init__(parent)
        from PySide6.QtWidgets import QCheckBox

        self.setWindowTitle("Graph Size")
        self.ratio = width / height if height else 1.0
        form = QFormLayout(self)
        self.w, self.h = look.spin_box(QDoubleSpinBox()), look.spin_box(QDoubleSpinBox())
        self.lengths = [prefs.Inches(box, 0.2, 30.0, 0.1) for box in (self.w, self.h)]
        for x, v in zip(self.lengths, (width, height), strict=True):
            x.set(v)
        self.keep = QCheckBox("Keep the proportions")
        self.keep.setChecked(True)
        form.addRow("Width (across the page)", self.w)
        form.addRow("Height (down the page)", self.h)
        form.addRow(self.keep)
        self.given = self.size_chosen()
        self.w.valueChanged.connect(lambda v: self._follow(self.h, v / self.ratio))
        self.h.valueChanged.connect(lambda v: self._follow(self.w, v * self.ratio))
        b = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        b.accepted.connect(self.accept)
        b.rejected.connect(self.reject)
        form.addRow(b)

    def _follow(self, box, v: float) -> None:
        if self.keep.isChecked():
            box.blockSignals(True)
            box.setValue(v)
            box.blockSignals(False)

    def size_chosen(self) -> tuple[float, float]:
        w, h = (round(x.get(), 4) for x in self.lengths)
        return w, h


def moves(boxes: list[tuple], frame: tuple, x: float | None, y: float | None) -> list[tuple[float, float]]:
    """How far each box (x0, y0, x1, y1) goes to lie at x (0 left .. 1 right) and y (0 top .. 1 bottom) of a frame."""
    out = []
    for x0, y0, x1, y1 in boxes:
        dx = frame[0] + x * (frame[2] - frame[0] - (x1 - x0)) - x0 if x is not None else 0.0
        dy = frame[1] + y * (frame[3] - frame[1] - (y1 - y0)) - y0 if y is not None else 0.0
        out.append((dx, dy))
    return out


def spaced(boxes: list[tuple], across: bool) -> list[tuple[float, float]]:
    """How far each box goes for equal gaps between them, the first and the last staying."""
    a, b = (0, 2) if across else (1, 3)
    line = sorted(range(len(boxes)), key=lambda i: boxes[i][a])
    out = [(0.0, 0.0)] * len(boxes)
    if len(boxes) < 3:
        return out
    size = [boxes[i][b] - boxes[i][a] for i in line]
    gap = (boxes[line[-1]][a] - boxes[line[0]][a] - sum(size[:-1])) / (len(line) - 1)
    at = boxes[line[0]][a]
    for i, w in zip(line, size, strict=True):
        d = at - boxes[i][a]
        out[i] = (d, 0.0) if across else (0.0, d)
        at += w + gap
    return out


def _around(boxes: list[tuple]) -> tuple[float, float, float, float]:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


class ArrangeCommands:
    def _arrange_menus(self) -> None:
        m = QMenu("Align", self)
        for row in ((("Left", 0.0, None), ("Center", 0.5, None), ("Right", 1.0, None)),
                    (("Top", None, 0.0), ("Middle", None, 0.5), ("Bottom", None, 1.0))):
            for label, x, y in row:
                m.addAction(label, lambda x=x, y=y: self._align(x, y))
            m.addSeparator()
        self.a_align.setMenu(m)
        m = QMenu("Distribute", self)
        m.addAction("Horizontally", lambda: self._distribute("x", "w"))
        m.addAction("Vertically", lambda: self._distribute("y", "h"))
        m.addSeparator()
        self.column_actions = [m.addAction(f"In {n} Column{'s' if n > 1 else ''}", lambda n=n: self._arrange_columns(n))
                               for n in range(1, 5)]
        self.a_spread.setMenu(m)
        m = QMenu("Resize", self)
        for n in PERCENTS:
            m.addAction(f"{n}%", lambda n=n: self.resize_by(n / 100))
        m.addSeparator()
        self.a_size = m.addAction("Width and Height\u2026", self.size_dialog)
        self.a_default_size = m.addAction("Default Size", lambda: self._set_size(None))
        self.a_resize.setMenu(m)

    # ------------------------------------------------------------- what is chosen
    def _boxes(self, v, keys: list[str]) -> list[tuple]:
        return [v.canvas.box_of(k) for k in keys]

    def _arrange_state(self, v) -> dict[str, bool]:
        """Which commands of the group have something to work on."""
        out = dict.fromkeys(("order", "align", "spread", "lock", "locked", "group", "ungroup", "columns", "size"), False)
        if isinstance(v, NativeLayoutView):
            c, items = v.canvas, v.nl.items
            some = [items[i] for i in c.chosen if i < len(items)]
            return {"order": bool(some), "align": bool(some), "spread": len(items) > 2, "lock": bool(some),
                    "locked": bool(some) and all(i.locked for i in some),
                    "group": len(some) > 1 and len({i.group or -k for k, i in enumerate(some, 1)}) > 1,
                    "ungroup": any(i.group for i in some), "columns": bool(items), "size": bool(some)}
        if isinstance(v, GraphView) and v.canvas is not None:
            keys = v.chosen()
            groups = [set(g) for g in v.canvas.groups]
            out.update(order=any(k.startswith("shape.") for k in keys), align=bool(keys), spread=len(keys) > 2,
                       lock=bool(keys), locked=bool(keys) and all(k in v.canvas.locked for k in keys),
                       group=len(keys) > 1 and not any(set(keys) <= g for g in groups),
                       ungroup=any(k in g for k in keys for g in groups),
                       size=v.graph.family != "pie" and v.graph.heatmap is None and v.graph.waffle is None
                       and v.graph.cluster is None)
        return out

    def _update_arrange(self, v) -> None:
        s = self._arrange_state(v)
        for a, k in ((self.a_front, "order"), (self.a_back, "order"), (self.a_align, "align"), (self.a_spread, "spread"),
                     (self.a_lock, "lock"), (self.a_group, "group"), (self.a_ungroup, "ungroup"), (self.a_grid, "columns"),
                     (self.a_resize, "size")):
            a.setEnabled(s[k])
        if s["columns"]:
            self.a_spread.setEnabled(True)
        self.a_lock.setChecked(s["locked"])
        self.a_lock.setToolTip("Unlock" if s["locked"] else "Lock: cannot be moved or resized")
        for a in self.column_actions:
            a.setEnabled(s["columns"])
        for a in (self.a_size, self.a_default_size):
            a.setEnabled(isinstance(v, GraphView))

    # ----------------------------------------------------------------- layouts
    def _layout_change(self, label: str, change, need: bool = True) -> bool:
        """Move the layout's graphs: change(items, indices of the chosen ones) returns those chosen afterwards."""
        v = self._layout_view()
        if v is None or not v.nl.items:
            return False
        if need and not v.canvas.chosen:
            self.statusBar().showMessage("Click a graph on the layout first", 5000)
            return False
        items = copy.deepcopy(v.nl.items)
        chosen = change(items, list(v.canvas.chosen))
        done = self.doc.set_layout(v.nl, label, items=items)
        v.canvas.choose(chosen)
        return done

    def _layout_order(self, front: bool) -> bool:
        label = "Bring to front" if front else "Send to back"
        v = self._graph_view()
        if v is not None:
            from ..render import formatting

            keys = v.chosen()
            if not any(k.startswith("shape.") for k in keys):
                return False
            fmt, now = formatting.reordered(v.current_format(), keys, front)
            return v._set_chosen(fmt, now)

        def change(items, chosen):
            mine = [items[i] for i in sorted(chosen)]
            rest = [it for i, it in enumerate(items) if i not in chosen]
            items[:] = rest + mine if front else mine + rest
            return list(range(len(rest), len(items)) if front else range(len(mine)))

        return self._layout_change(label, change)

    def _align(self, x: float | None, y: float | None) -> bool:
        """One object: at an edge or the middle of the page (a graph's: of its plotting area). Several: with each
        other. Locked ones stay."""
        v = self._graph_view()
        if v is not None:
            keys = v.chosen()
            if not keys:
                return False
            boxes = self._boxes(v, keys)
            frame = _around(boxes) if len(keys) > 1 else v.canvas.lay.plot
            return v.place_objects({k: m for k, m in zip(keys, moves(boxes, frame, x, y), strict=True)
                                    if k not in v.canvas.locked})
        v = self._layout_view()

        def change(items, chosen):
            boxes = [(it.x, it.y, it.x + it.w, it.y + it.h) for it in (items[i] for i in chosen)]
            frame = _around(boxes) if len(chosen) > 1 else (EDGE, EDGE, v.nl.width - EDGE, v.nl.height - EDGE)
            for i, (dx, dy) in zip(chosen, moves(boxes, frame, x, y), strict=True):
                if not items[i].locked:
                    items[i].x += dx
                    items[i].y += dy
            return chosen

        return self._layout_change("Align graphs", change)

    def _distribute(self, at: str, _size: str) -> bool:
        """Equal gaps between the chosen objects (a layout: between all its graphs when fewer than three are)."""
        v = self._graph_view()
        if v is not None:
            keys = v.chosen()
            if len(keys) < 3:
                return False
            return v.place_objects({k: m for k, m in zip(keys, spaced(self._boxes(v, keys), at == "x"), strict=True)
                                    if k not in v.canvas.locked})

        def change(items, chosen):
            some = chosen if len(chosen) > 2 else list(range(len(items)))
            boxes = [(it.x, it.y, it.x + it.w, it.y + it.h) for it in (items[i] for i in some)]
            for i, (dx, dy) in zip(some, spaced(boxes, at == "x"), strict=True):
                if not items[i].locked:
                    items[i].x += dx
                    items[i].y += dy
            return chosen

        return self._layout_change("Distribute graphs", change, need=False)

    # ------------------------------------------------------------- lock, group
    def lock_chosen(self) -> bool:
        """Lock what is chosen, or unlock it when all of it is locked."""
        from ..render import formatting

        v = self.current_view()
        on = not self._arrange_state(v)["locked"]
        if isinstance(v, GraphView):
            return bool(v.chosen()) and v._set_chosen(formatting.locked(v.current_format(), v.chosen(), on))

        def change(items, chosen):
            for i in chosen:
                items[i].locked = on
            return chosen

        return self._layout_change("Lock graphs" if on else "Unlock graphs", change)

    def group_chosen(self, on: bool = True) -> bool:
        from ..render import formatting

        v = self.current_view()
        if isinstance(v, GraphView):
            keys = v.chosen()
            return bool(keys) and v._set_chosen(formatting.grouped(v.current_format(), keys, on))

        def change(items, chosen):
            new = max((it.group for it in items), default=0) + 1 if on else 0
            for i in chosen:
                items[i].group = new
            return chosen if on else chosen[:1]

        return self._layout_change("Group graphs" if on else "Ungroup graphs", change)

    # ------------------------------------------------------------------ resize
    def _axis_inches(self, v) -> tuple[float, float]:
        left, top, right, bottom = v.canvas.lay.plot
        fmt = v.current_format() or {}
        a, b = (right - left) / 72, (bottom - top) / 72
        if v.canvas.lay.horizontal:  # drawn on its side: "width" is along the categories
            a, b = b, a
        return float(fmt.get("width") or a), float(fmt.get("height") or b)

    def resize_by(self, k: float) -> bool:
        """The graph's axes, or a layout's chosen graphs, larger or smaller."""
        v = self.current_view()
        if isinstance(v, NativeLayoutView):
            def change(items, chosen):
                for i in chosen:
                    if not items[i].locked:
                        items[i].w, items[i].h = max(36.0, items[i].w * k), max(36.0, items[i].h * k)
                return chosen

            return self._layout_change("Resize graphs", change)
        if self._shown_native() is None:
            return False
        w, h = self._axis_inches(v)
        return self._set_size((w * k, h * k))

    def _set_size(self, size: tuple[float, float] | None) -> bool:
        from ..render import formatting

        v = self._shown_native()
        if v is None:
            return False
        w, h = (None, None) if size is None else (round(min(max(x, 0.2), 30.0), 3) for x in size)
        return v.set_format(formatting.merged(v.current_format(), [], {"width": w, "height": h}))

    def size_dialog(self) -> bool:
        v = self._shown_native()
        if v is None:
            return False
        turn = -1 if v.canvas.lay.horizontal else 1  # on its side the first length goes down the page
        d = SizeDialog(*self._axis_inches(v)[::turn], self)
        return bool(self._exec(d)) and d.size_chosen() != d.given and self._set_size(d.size_chosen()[::turn])

    def _no(self, text: str) -> bool:
        """Say why a command has nothing to do."""
        if self.isVisible():
            QMessageBox.information(self, "Refract", text)
        self.statusBar().showMessage(text, 8000)
        return False
