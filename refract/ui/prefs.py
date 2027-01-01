"""What the user chose in Settings (docs/ui-spec.md §8): every option's name, its default and the values it can
have. An option left at its default is not stored, so a later default reaches whoever never changed it, and a stored
value that no longer means anything reads as the default. Kept with the other preferences (refract.ui.look.setting)."""

from __future__ import annotations

import json
import os
from typing import Any, NamedTuple

from PySide6.QtCore import QStandardPaths

from . import look


class Option(NamedTuple):
    default: Any
    among: tuple = ()  # the values it can have; a number: (lowest, highest)


OPTIONS = {
    "view/theme": Option("system", ("system", "light", "dark")),
    "view/window": Option("toolbar", ("toolbar", "last")),  # the size of the window when it opens
    "view/zoom": Option("own", ("own", "fit", "same")),  # a graph or layout when it is shown
    "view/units": Option("in", ("in", "cm")),
    "toolbar/layout": Option({}),  # refract.ui.ribbon.Ribbon.arrange
    "files/projects": Option(""),  # the folder the dialogs start in; "": the last one used
    "files/exports": Option(""),
    "pictures/format": Option("pdf", ("pdf", "svg", "png")),
    "pictures/dpi": Option(300, (72, 1200)),
    "pictures/clear": Option(False),  # no white paper behind a copied graph or a PNG
    "print/header": Option(False),
    "print/grid": Option(False),
    "graphs/font": Option("Arial"),
    "graphs/ask": Option(True),  # a new graph waits for its type
    "analysis/digits": Option(4, (1, 15)),
    "analysis/p_style": Option("P_VALUE_STYLE_GP", ("P_VALUE_STYLE_GP", "P_VALUE_STYLE_APA", "P_VALUE_STYLE_NEJM",
                                                    "P_VALUE_STYLE_FULL")),
    "analysis/p_digits": Option(6, (1, 15)),
}


def get(name: str):
    o = OPTIONS[name]
    v = look.setting(name)
    if v is None:
        return o.default
    if isinstance(o.default, bool):
        return v in (True, "true", "1", 1)
    if isinstance(o.default, int):
        try:
            n = int(v)
        except (TypeError, ValueError):
            return o.default
        return n if o.among[0] <= n <= o.among[1] else o.default
    if isinstance(o.default, dict):
        try:
            d = json.loads(v)
        except (TypeError, ValueError):
            return {}
        return d if isinstance(d, dict) else {}
    return str(v) if not o.among or v in o.among else o.default


def put(name: str, value) -> None:
    if value == OPTIONS[name].default:
        look.forget_setting(name)
    else:
        look.set_setting(name, json.dumps(value) if isinstance(value, dict) else value)


def folder(name: str) -> str:
    """A folder for a file dialog to start in: the one chosen in Settings, else the last one used, else Documents."""
    for path in (get(name), look.setting(f"last/{name}", "")):
        if path and os.path.isdir(path):
            return path
    return QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)


def used(name: str, path: str) -> None:
    """A file was opened from, or written to, this folder."""
    look.set_setting(f"last/{name}", os.path.abspath(path))  # (not below `name`: forgetting that forgets what is below)


# ------------------------------------------------------------- lengths
PER_INCH = {"in": 1.0, "cm": 2.54}


def length(points: float, digits: str = ".2f") -> str:
    """A length on the page without its unit, in the unit chosen."""
    return f"{points / 72 * PER_INCH[get('view/units')]:{digits}}"


class Inches:
    """A spin box that shows inches in the unit chosen; its range and value are given and read in inches."""

    def __init__(self, box, low: float, high: float, step: float):
        self.box, self.k = box, PER_INCH[get("view/units")]
        box.setDecimals(2)
        box.setRange(low * self.k, high * self.k)
        box.setSingleStep(step if self.k == 1 else step * 2)
        box.setSuffix(f" {get('view/units')}")
        self._given = self._shown = None

    def set(self, inches: float) -> None:
        self.box.setValue(inches * self.k)
        self._given, self._shown = inches, self.box.value()

    def get(self) -> float:
        """What was set, in full, while the box still shows it (it has two decimals); else what was typed."""
        v = self.box.value()
        return self._given if v == self._shown else v / self.k
