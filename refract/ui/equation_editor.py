"""Typing or changing the equation of a curve fit (as Prism stores it: model.equation), and the list
of equations a parameter dialog offers with it."""

from __future__ import annotations

import copy
import json

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import (
    QComboBox,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..stats import equations as EQ
from ..stats.equation import EquationError, parts, problem
from . import look

SAVED = "equations"  # the user's own equations, kept in the settings
KINDS = (("", "No constraint"), ("CONST", "Equal to"), ("GREATER", "Greater than"), ("LESS", "Less than"),
         ("SHARE", "Same for all data sets"))
LIMITS = (("SYMMETRICAL", "Symmetrical (from its standard error)"),
          ("ASYMMETRICAL", "Asymmetrical (from the parameter's limits)"))
STARTS = (("MIN_X", "The smallest X of the data"), ("X=0", "X = 0"))
HELP = """<p>One line gives <b>Y=</b>. Lines above it may give names to parts of it. X is the data's X; every other
name is a parameter to fit. Text after a semicolon is a remark.</p>
<pre>Rate = ln(2)/HalfLife
Y = Plateau + (Y0-Plateau)*exp(-Rate*X)</pre>
<p>A line that begins with data sets' letters is for these only: <b>&lt;A&gt;</b> the first data set, <b>&lt;~A&gt;</b> all but
the first, <b>&lt;B:D&gt;</b> the second to the fourth, <b>&lt;A:J,3&gt;</b> every third from A to J.</p>
<p>Operators: + - * / ^, comparisons, AND, OR, NOT, and IF(condition, value, other value). Constant: PI.</p>
<p>Functions: %s.</p>
<p>LOG has base 10, LN base e; angles are in radians.</p>"""


def saved() -> list[dict]:
    """The equations the user has typed before."""
    try:
        found = json.loads(look.setting(SAVED) or "[]")
    except (TypeError, ValueError):
        return []
    return [e for e in found if isinstance(e, dict) and e.get("definition") and e.get("parameters")] \
        if isinstance(found, list) else []


def remember(equation: dict) -> None:
    """Keep an equation for later analyses, in place of the one of that name."""
    others = [e for e in saved() if e.get("name") != equation.get("name")]
    look.set_setting(SAVED, json.dumps([*others, equation]))


def forget(equation: dict) -> None:
    """Drop the user's equation that is this one (another of the same name stays)."""
    look.set_setting(SAVED, json.dumps([e for e in saved() if e != equation]))


def _number(text: str) -> float:
    return float(text.strip().replace(",", "."))


def _combo(options, chosen, width: int = 0) -> QComboBox:
    box = QComboBox()
    for key, label in options:
        box.addItem(label, key)
    if box.findData(chosen) < 0:  # one a file holds and this list does not offer: kept
        box.addItem(str(chosen), chosen)
    box.setCurrentIndex(box.findData(chosen))
    if width:
        box.setMinimumWidth(width)
    return box


def _fixed(text: str) -> QTableWidgetItem:
    it = QTableWidgetItem(text)
    it.setFlags(Qt.ItemIsEnabled)
    return it


def _table(*titles: str) -> QTableWidget:
    t = QTableWidget(0, len(titles))
    t.setHorizontalHeaderLabels(list(titles))
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    t.setMinimumHeight(180)
    return t


class EquationDialog(look.Dialog):
    """One equation: its name, definition, and what a new fit starts from. sets: the data sets it will be
    used for (by their place in the table)."""

    def __init__(self, equation: dict | None = None, sets=(0,), parent=None):
        super().__init__(parent)
        self.base = copy.deepcopy(equation or {})
        self.sets = list(sets) or [0]
        self.setWindowTitle("Edit Equation" if equation else "New Equation")
        self._names: list[str] = []
        self._middle: list[str] = []
        self.name = QLineEdit(str(self.base.get("name") or look.free_name("My equation", [e.get("name") for e in saved()])))
        self.definition = QPlainTextEdit(str(self.base.get("definition") or "Y=").replace("\r\n", "\n").rstrip("\n"))
        self.definition.setFont(QFontDatabase.systemFont(QFontDatabase.FixedFont))
        self.definition.setMinimumHeight(130)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        self.parameters = _table("Parameter", "Initial value", "Rule for it", "Constraint", "Value")
        for col in (2, 3):
            self.parameters.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.reported = _table("Name", "Computed as", "Confidence interval")
        self.start = _combo(STARTS, self.base.get("defaultMinCurveX") or "MIN_X")
        self._rules = {n: (r.get("value", 1.0), r.get("rule", "VALUE"))
                       for n, r in (self.base.get("initialValueRules") or {}).items()}
        self._constraints = {n: (c.get("type", ""), c.get("value"))
                             for n, c in (self.base.get("defaultConstraints") or {}).items()}
        for t in self.base.get("transforms") or []:
            self.add_reported(str(t.get("name", "")), str(t.get("definition", "")), t.get("ciMethod") or "SYMMETRICAL")
        top = QFormLayout()
        top.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        top.addRow("Name", self.name)
        top.addRow("Definition", self.definition)
        top.addRow("", self.note)
        add, remove = QPushButton("Add"), QPushButton("Remove")
        add.clicked.connect(lambda: (self.add_reported(), self._check()))
        remove.clicked.connect(lambda: (self.reported.removeRow(self.reported.currentRow()), self._check()))
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch(1)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addWidget(QLabel("Values computed from the fitted parameters and shown with them, such as a half-life:"))
        lay.addWidget(self.reported)
        lay.addLayout(row)
        drawn = QWidget()
        QFormLayout(drawn).addRow("The curve starts at", self.start)
        from ..stats.equation import FUNCS

        words = QLabel(HELP % ", ".join(sorted(f.upper() for f in FUNCS if f not in ("and", "or"))))
        words.setWordWrap(True)
        words.setTextFormat(Qt.RichText)
        words.setAlignment(Qt.AlignTop)
        tabs = QTabWidget()
        tabs.addTab(self.parameters, "Parameters")
        tabs.addTab(page, "Reported values")
        tabs.addTab(drawn, "Curve")
        tabs.addTab(words, "Help")
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v = QVBoxLayout(self)
        v.addLayout(top)
        v.addWidget(tabs, 1)
        v.addWidget(self.buttons)
        self.resize(760, 620)
        self.definition.textChanged.connect(self._read)
        self.name.textChanged.connect(self._check)
        self.parameters.itemChanged.connect(self._check)
        self.reported.itemChanged.connect(self._check)
        self._read()

    def add_reported(self, name: str = "", definition: str = "", limits: str = "SYMMETRICAL") -> None:
        r = self.reported.rowCount()
        self.reported.blockSignals(True)  # checked once the row is complete
        self.reported.insertRow(r)
        self.reported.setItem(r, 0, QTableWidgetItem(name))
        self.reported.setItem(r, 1, QTableWidgetItem(definition))
        self.reported.setCellWidget(r, 2, _combo(LIMITS, limits))
        self.reported.blockSignals(False)

    def accept(self) -> None:
        look.settle(self)
        if self.wrong():
            return
        new = self.equation()
        other = next((e for e in saved() if e.get("name") == new["name"]), None)
        if other not in (None, new, self.base) and not look.may_replace(self, "another equation", new["name"]):
            self.name.setFocus()
            self.name.selectAll()
            return
        super().accept()

    def _keep(self) -> None:
        """What the parameters' rows hold, before they are written anew."""
        for r in range(self.parameters.rowCount()):
            n = self.parameters.item(r, 0).text()
            self._rules[n] = (self.parameters.item(r, 1).text(), self.parameters.cellWidget(r, 2).currentData())
            self._constraints[n] = (self.parameters.cellWidget(r, 3).currentData(), self.parameters.item(r, 4).text())

    def _read(self) -> None:
        """The definition was typed: its parameters."""
        try:
            names, self._middle = parts(self.definition.toPlainText().replace("\n", "\r\n"))
        except EquationError:
            self._check()
            return
        stored = [str(n) for n in self.base.get("parameters") or []]
        self._show(stored if sorted(stored) == sorted(names) else names)
        self._check()

    def _show(self, names: list[str]) -> None:
        if names == self._names:
            return
        self._keep()
        self._names = names
        self.parameters.blockSignals(True)
        self.parameters.setRowCount(0)
        rules = [(k, f"{label}" if k == "VALUE" else f"{label}  [{k}]") for k, label in EQ.RULES.items()]
        for r, n in enumerate(names):
            value, rule = self._rules.get(n, (1.0, "VALUE"))
            kind, limit = self._constraints.get(n, ("", None))
            self.parameters.insertRow(r)
            self.parameters.setItem(r, 0, _fixed(n))
            self.parameters.setItem(r, 1, QTableWidgetItem(value if isinstance(value, str) else f"{value:.15g}"))
            self.parameters.setCellWidget(r, 2, _combo(rules, rule))
            box = _combo(KINDS, kind)
            box.currentIndexChanged.connect(self._check)
            self.parameters.setCellWidget(r, 3, box)
            self.parameters.setItem(r, 4, QTableWidgetItem(
                f"{limit:.15g}" if isinstance(limit, (int, float)) else limit if isinstance(limit, str) and
                limit != "undefined" else "0"))
        self.parameters.blockSignals(False)

    def _check(self, *_a) -> None:
        wrong = self.wrong()
        self.note.setText(f"<b>{_plain(wrong)}</b>" if wrong else "Parameters: " + ", ".join(self._names) + (
            "; computed on the way: " + ", ".join(self._middle) if self._middle else ""))
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(wrong is None)

    def wrong(self) -> str | None:
        """What is wrong with the equation as typed, in one line."""
        if not self.name.text().strip():
            return "The equation needs a name"
        try:
            names, _ = parts(self.definition.toPlainText().replace("\n", "\r\n"))
        except EquationError as e:
            return str(e)
        if not names:
            return "The equation has no parameter to fit"
        for r in range(self.parameters.rowCount()):
            n, kind = self.parameters.item(r, 0).text(), self.parameters.cellWidget(r, 3).currentData()
            for col, what in ((1, "initial value"), (4, "constraint")):
                if col == 1 or kind not in ("", "SHARE"):
                    try:
                        _number(self.parameters.item(r, col).text())
                    except ValueError:
                        return f"{n}: the {what} is not a number"
        own = [n.lower() for n in names]
        for t in self._transforms():
            if not t["name"] or not t["definition"]:
                return "A reported value needs a name and a formula"
            if t["name"].lower() in own:
                return f"The name {t['name']} is used twice"
            own.append(t["name"].lower())
        return problem(self.equation(), self.sets)

    def _transforms(self) -> list[dict]:
        t = self.reported
        return [{"name": t.item(r, 0).text().strip(), "definition": t.item(r, 1).text().strip(),
                 "ciMethod": t.cellWidget(r, 2).currentData()} for r in range(t.rowCount())
                if t.item(r, 0) is not None and t.item(r, 1) is not None]

    def equation(self) -> dict:
        """The equation as Prism stores it."""
        rules, constraints = {}, {}
        t = self.parameters
        for r, n in enumerate(self._names):
            rules[n] = {"value": _number(t.item(r, 1).text()), "rule": t.cellWidget(r, 2).currentData()}
            kind = t.cellWidget(r, 3).currentData()
            if kind:
                constraints[n] = {"type": kind, "value": "undefined" if kind == "SHARE" else _number(t.item(r, 4).text())}
        text = self.definition.toPlainText().rstrip().replace("\n", "\r\n") + "\r\n"
        return {"tip": "", "description": "", **self.base, "name": self.name.text().strip(), "definition": text,
                "parameters": list(self._names), "intermediateVariables": list(self._middle),
                "defaultMinCurveX": self.start.currentData(), "initialValueRules": rules,
                "defaultConstraints": constraints, "transforms": self._transforms()}


def _plain(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;")


class EquationBox(QComboBox):
    """The equations to choose from: Refract's, the user's own, and the one of the analysis shown."""

    edited = Signal()

    def __init__(self, options: list[tuple[str, str]], value, sets=(0,)):
        super().__init__()
        self.sets = list(sets)
        self.setMaxVisibleItems(30)
        self.setMinimumContentsLength(30)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self._own: dict[str, dict] = {}
        self._offered = {k for k, _ in options}
        for key, label in options:
            self.addItem(label, key)
        for e in saved():
            self._add(e, f"{e.get('name')} (my equation)")
        self.choose(value)

    def _add(self, equation: dict, label: str) -> int:
        key = f"own:{len(self._own)}"
        self._own[key] = equation
        self.addItem(label, key)
        return self.count() - 1

    def choose(self, value) -> None:
        """value: a key of equations.EQUATIONS, or an equation of its own."""
        if isinstance(value, dict):
            at = next((self.findData(k) for k, e in self._own.items() if e == value), -1)
            self.setCurrentIndex(at if at >= 0 else self._add(value, f"{value.get('name') or 'Equation'} (as in this file)"))
        elif value in EQ.EQUATIONS and value not in self._offered:  # a model this list does not offer
            self._offered.add(value)
            self.addItem(EQ.EQUATIONS[value]["name"], value)
            self.setCurrentIndex(self.count() - 1)
        else:
            self.setCurrentIndex(max(0, self.findData(value)))

    def chosen(self):
        """A key of equations.EQUATIONS, or an equation of its own (a dict)."""
        return self._own.get(self.currentData(), self.currentData())

    def equation(self) -> dict:
        x = self.chosen()
        return x if isinstance(x, dict) else EQ.EQUATIONS[x]

    def type_new(self) -> None:
        self._ask(None)

    def edit(self) -> None:
        self._ask(self.equation())

    def _ask(self, equation: dict | None) -> None:
        d = EquationDialog(equation, self.sets, self)
        if d.exec():
            self.take(d.equation())

    def take(self, equation: dict) -> None:
        """Use an equation just typed, and offer it again in later analyses."""
        if any(equation == e for e in EQ.EQUATIONS.values()):
            self.choose(EQ.known(equation))
            return
        others = [e for e in saved() if e.get("name") == equation["name"]]
        remember(equation)
        at = next((self.findData(k) for k, e in self._own.items() if e in others), -1)
        if at < 0:
            self.setCurrentIndex(self._add(equation, f"{equation['name']} (my equation)"))
        else:  # it takes the place of the one it replaced
            self._own[self.itemData(at)] = equation
            if self.currentIndex() == at:
                self.currentIndexChanged.emit(at)
            else:
                self.setCurrentIndex(at)
        self.edited.emit()

    def drop(self) -> None:
        """Take the chosen equation off the list of the user's own (the analysis shown keeps it)."""
        forget(self.equation())
        self.setItemText(self.currentIndex(), str(self.equation().get("name")))

    def with_buttons(self) -> QWidget:
        w = QWidget()
        w.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self, 1)
        for label, tip, call in (("New...", "Type an equation of your own", self.type_new),
                                 ("Edit...", "Change this equation, or make another one from it", self.edit)):
            b = QPushButton(label)
            b.setToolTip(tip)
            b.setAutoDefault(False)
            b.clicked.connect(call)
            lay.addWidget(b)
        self.forget_button = QPushButton("Forget")
        self.forget_button.setToolTip("Do not offer this equation again (analyses that use it keep it)")
        self.forget_button.setAutoDefault(False)
        self.forget_button.clicked.connect(self._forget)
        lay.addWidget(self.forget_button)
        self.currentIndexChanged.connect(self._own_chosen)
        self._own_chosen()
        return w

    def _own_chosen(self, *_a) -> None:
        self.forget_button.setVisible(str(self.currentData()).startswith("own:") and self.equation() in saved())

    def _forget(self) -> None:
        self.drop()
        self._own_chosen()
