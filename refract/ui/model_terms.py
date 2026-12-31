"""The parts of a multiple regression's parameter dialog: the terms of the model, the categorical
variables' reference levels, the points to predict, and the automatic choice of terms."""

from __future__ import annotations

import itertools

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QComboBox,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..stats import stepwise as SW
from ..stats import terms as TM
from . import look

MAIN, TWO, THREE, OTHER = "Main effects", "Two-way interactions", "Three-way interactions", "Other terms of this file"
TRANSFORMED = [("TRANSFORM_X2", "Squares"), ("TRANSFORM_X3", "Cubes"), ("TRANSFORM_SQRT", "Square roots"),
               ("TRANSFORM_LN", "Natural logarithms"), ("TRANSFORM_LOG10", "Logarithms (base 10)"),
               ("TRANSFORM_EXP", "Exponentials")]
MANY = 25  # with more variables in the model the three-way interactions are not listed


class Variables:
    """The variables of the table: their names, their text levels (None: a continuous variable)."""

    def __init__(self, names: list[str], columns):
        self.names = names
        self.columns = columns
        self.levels = [list(dict.fromkeys(str(x) for x in c if x not in (None, ""))) if any(isinstance(x, str) for x in c) else None
                       for c in columns]


def term_label(term, names) -> str:
    return TM.label({"componentType": term[0], "variables": [{"col": {"idx": i}} for i in term[1]]}, names)


def _same(a, b) -> bool:
    return a[0] == b[0] and sorted(a[1]) == sorted(b[1])


class Terms(QWidget):
    """A model as a list of terms to tick. Its value: [[type, [variables]]...], or None for the model of a new
    analysis (the intercept and every chosen variable as it is)."""

    changed = Signal()

    def __init__(self, variables: Variables, sets: list[int], intercept: bool, second: bool = False):
        super().__init__()
        self.variables, self.sets, self.intercept, self.second = variables, sets, intercept, second
        self.roles: list[int] = []
        self.terms: list = []
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(210)
        self.tree.itemChanged.connect(self._ticked)
        self.text = QLabel()
        self.text.setTextFormat(Qt.PlainText)
        self.text.setWordWrap(True)
        self.text.setObjectName("muted")
        self.buttons = QHBoxLayout()
        for label, act in (("All two-way", lambda: self.add_all(2)), ("All three-way", lambda: self.add_all(3)),
                           ("Main effects only", self.only_main)):
            self.add_button(label, act)
        self.buttons.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.tree, 1)
        lay.addLayout(self.buttons)
        lay.addWidget(self.text)

    def add_button(self, label: str, act) -> QPushButton:
        b = QPushButton(label)
        b.setAutoDefault(False)
        b.clicked.connect(lambda _checked=False: act())
        self.buttons.addWidget(b)
        return b

    # ------------------------------------------------------------ the model
    def default(self) -> list:
        return [*([["INTERCEPT", []]] if self.intercept else []), *(["ADDITIVE", [i]] for i in self.sets if i not in self.roles)]

    def value(self) -> list | None:
        if self.second:
            return [[k, list(v)] for k, v in self.terms] or None
        return None if self.terms == self.default() else [[k, list(v)] for k, v in self.terms]

    def show_value(self, terms) -> None:
        self.terms = [[k, list(v)] for k, v in (([] if self.second else self.default()) if terms is None else terms)]
        self._fill()
        self._say()

    def set_roles(self, roles: list[int]) -> None:
        """The outcome (and time) variables chosen: never terms. The model of a new analysis takes up the
        variables that are none any more."""
        if roles == self.roles:
            return
        plain = not self.second and self.terms == self.default()
        self.roles = list(roles)
        self.show_value(None if plain else [t for t in self.terms if not set(t[1]) & set(roles)])
        self.changed.emit()

    def used(self) -> list[int]:
        return sorted({i for _, vs in self.terms for i in vs})

    def has(self, term) -> bool:
        return any(_same(t, term) for t in self.terms)

    def add_all(self, n: int) -> None:
        """Every interaction of the variables in the model, up to n at a time."""
        new = [["MULTIPLICATIVE", list(c)] for k in range(2, n + 1) for c in itertools.combinations(self.used(), k)]
        self._set([*self.terms, *(t for t in new if not self.has(t))])

    def only_main(self) -> None:
        self._set([t for t in self.terms if t[0] in ("INTERCEPT", "ADDITIVE")])

    def _set(self, terms) -> None:
        self.show_value(terms)
        self.changed.emit()

    # ------------------------------------------------------------ the list
    def _groups(self) -> list[tuple[str, list]]:
        free = [i for i in range(len(self.variables.names)) if i not in self.roles]
        used = [i for i in self.used() if i in free]
        numeric = [i for i in free if self.variables.levels[i] is None]
        out = [("", [["INTERCEPT", []]])] if self.intercept else []
        out.append((MAIN, [["ADDITIVE", [i]] for i in free]))
        out.append((TWO, [["MULTIPLICATIVE", list(c)] for c in itertools.combinations(used, 2)]))
        out.append((THREE, [["MULTIPLICATIVE", list(c)] for c in itertools.combinations(used, 3)] if len(used) <= MANY else []))
        out += [(title, [[k, [i]] for i in numeric]) for k, title in TRANSFORMED]
        listed = [t for _, ts in out for t in ts]
        rest = [t for t in self.terms if not any(_same(t, q) for q in listed)]
        return [*out, *([(OTHER, rest)] if rest else [])]

    def _fill(self) -> None:
        closed = {self.tree.topLevelItem(k).text(0): not self.tree.topLevelItem(k).isExpanded()
                  for k in range(self.tree.topLevelItemCount())}
        self.tree.blockSignals(True)
        self.tree.clear()
        for title, terms in self._groups():
            if not title:
                self._item(self.tree, terms[0], "Intercept")
                continue
            top = QTreeWidgetItem(self.tree, [title])
            top.setFlags(Qt.ItemIsEnabled)
            for t in terms:
                self._item(top, t, term_label(t, self.variables.names))
            ticked = any(self.has(t) for t in terms)
            top.setExpanded(ticked or not closed.get(title, title != MAIN))
        self.tree.blockSignals(False)

    def _item(self, parent, term, label: str) -> None:
        it = QTreeWidgetItem(parent, [label])
        it.setData(0, Qt.UserRole, term)
        it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
        it.setCheckState(0, Qt.Checked if self.has(term) else Qt.Unchecked)

    def items(self) -> dict[str, QTreeWidgetItem]:
        """The terms offered, by their text."""
        out = {}
        for k in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(k)
            for it in [top.child(j) for j in range(top.childCount())] or [top]:
                if it.data(0, Qt.UserRole):
                    out[it.text(0)] = it
        return out

    def _ticked(self, item, _column) -> None:
        term = item.data(0, Qt.UserRole)
        if not term:
            return
        on = item.checkState(0) == Qt.Checked
        before = self.used()
        if on and not self.has(term):
            if term[0] == "INTERCEPT":
                self.terms.insert(0, [term[0], []])
            elif term[0] == "ADDITIVE":  # in the table's order, before the terms built on variables
                at = next((k for k, t in enumerate(self.terms) if t[0] not in ("INTERCEPT", "ADDITIVE") or
                           (t[0] == "ADDITIVE" and self._rank(t[1][0]) > self._rank(term[1][0]))), len(self.terms))
                self.terms.insert(at, [term[0], list(term[1])])
            else:
                self.terms.append([term[0], list(term[1])])
        elif not on:
            self.terms = [t for t in self.terms if not _same(t, term)]
        if self.used() != before:  # other interactions to offer
            self._relist()
        self._say()
        self.changed.emit()

    def _rank(self, i: int) -> int:
        return self.sets.index(i) if i in self.sets else len(self.sets) + i

    def _relist(self) -> None:
        """The interactions of the variables now in the model; the other groups stay (one of their items is
        the one just ticked)."""
        groups = dict(self._groups())
        self.tree.blockSignals(True)
        for k in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(k)
            if top.text(0) not in (TWO, THREE):
                continue
            wanted = groups.get(top.text(0), [])
            if self.tree.currentItem() is not None and self.tree.currentItem().parent() is top and \
                    len(wanted) < top.childCount():
                continue  # its own item was clicked: left in place
            top.takeChildren()
            for t in wanted:
                self._item(top, t, term_label(t, self.variables.names))
        self.tree.blockSignals(False)

    def _say(self) -> None:
        terms = [t for t in self.terms if t[0] != "INTERCEPT"]
        inside = {(k, tuple(sorted(v))) for k, v in terms}
        lone = [term_label(t, self.variables.names) for t in terms if not SW.parents(t) <= inside]
        text = f"{len(terms)} term(s)" + ("" if not self.intercept or self.has(["INTERCEPT", []]) else ", no intercept") + ". "
        if self.intercept and not self.has(["INTERCEPT", []]):
            text += "Without an intercept the prediction is 0 where every term is 0. "
        if lone:
            text += f"In the model without the terms {'it is' if len(lone) == 1 else 'they are'} built on: {', '.join(lone[:4])}" + \
                ("..." if len(lone) > 4 else "") + ". Such a coefficient depends on where the variables have their zero."
        self.text.setText(text)


class References(QTableWidget):
    """The reference level of each categorical variable: {variable: [type, level]} of those not the first."""

    def __init__(self, variables: Variables):
        self.variables = variables
        self.which = [i for i, lv in enumerate(variables.levels) if lv]
        super().__init__(len(self.which), 2)
        self.setHorizontalHeaderLabels(["Categorical variable", "Compared with its level"])
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.setMaximumHeight(34 + 32 * min(4, max(1, len(self.which))))
        for r, i in enumerate(self.which):
            it = QTableWidgetItem(variables.names[i])
            it.setFlags(Qt.ItemIsEnabled)
            self.setItem(r, 0, it)
            box, lv = QComboBox(), variables.levels[i]
            box.addItem(f"The first in the table ({lv[0]})", ["AUTO_FIRST_LEVEL", lv[0]])
            box.addItem(f"The last to appear ({lv[-1]})", ["AUTO_LAST_LEVEL", lv[-1]])
            for level in lv:
                box.addItem(level, ["MANUAL", level])
            self.setCellWidget(r, 1, box)
        self.setVisible(bool(self.which))

    def set_roles(self, roles: list[int]) -> None:
        for r, i in enumerate(self.which):
            self.setRowHidden(r, i in roles)

    def show_value(self, value) -> None:
        for r, i in enumerate(self.which):
            box, (kind, level) = self.cellWidget(r, 1), (value or {}).get(i) or ("AUTO_FIRST_LEVEL", "")
            at = next((k for k in range(box.count()) if box.itemData(k)[0] == kind and
                       (kind != "MANUAL" or box.itemData(k)[1] == level)), None)
            if at is None:
                box.addItem(f"{level} (not in the data)", [kind, level])
                at = box.count() - 1
            box.setCurrentIndex(at)

    def value(self) -> dict:
        got = {i: list(self.cellWidget(r, 1).currentData()) for r, i in enumerate(self.which)}
        return {i: v for i, v in got.items() if v[0] != "AUTO_FIRST_LEVEL"}


AUTO_WORDS = {"AUTO_MEAN": "mean", "AUTO_MIN": "min", "AUTO_MAX": "max", "AUTO": "0"}


class Points(QWidget):
    """The points to predict, one per row: [[name, {variable: [type, text]}]...]."""

    def __init__(self, variables: Variables, time: bool = False):
        super().__init__()
        self.variables, self.time = variables, time
        self.points: list = []
        self.shown: list[int] = []
        self.table = QTableWidget()
        self.table.setMinimumHeight(130)
        self.table.verticalHeader().setVisible(False)
        add, remove = QPushButton("Add a point"), QPushButton("Remove it")
        for b in (add, remove):
            b.setAutoDefault(False)
        add.clicked.connect(lambda _checked=False: self.add())
        remove.clicked.connect(lambda _checked=False: self.remove())
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(remove)
        row.addStretch(1)
        note = QLabel("Type a number, or mean, min or max for that of the variable's values."
                      + (" The survival of each point is reported at its time, and as a curve over all event times." if time else ""))
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.table, 1)
        lay.addLayout(row)
        lay.addWidget(note)

    def set_variables(self, which: list[int]) -> None:
        """The variables of the model(s), each a column."""
        if which != self.shown:
            self.points = self.value()
            self.shown = list(which)
            self._fill()

    def show_value(self, value) -> None:
        self.points = [[name, {i: list(v) for i, v in values.items()}] for name, values in value or []]
        self._fill()

    def add(self) -> None:
        self.points = [*self.value(), [f"Point {self.table.rowCount() + 1}", {}]]
        self._fill()

    def remove(self) -> None:
        points, r = self.value(), self.table.currentRow()
        self.points = [p for k, p in enumerate(points) if k != (r if r >= 0 else len(points) - 1)]
        self._fill()

    def _fill(self) -> None:
        t = self.table
        t.setRowCount(0)
        t.setColumnCount(1 + len(self.shown))
        t.setHorizontalHeaderLabels(["Name", *(self.variables.names[i] for i in self.shown)])
        t.setRowCount(len(self.points))
        for r, (name, values) in enumerate(self.points):
            t.setItem(r, 0, QTableWidgetItem(name))
            for c, i in enumerate(self.shown, 1):
                levels = self.variables.levels[i]
                kind, text = values.get(i) or (("AUTO_FIRST_LEVEL", "") if levels else ("AUTO_MEAN", ""))
                if levels:
                    box = QComboBox()
                    for lv in levels:
                        box.addItem(lv, ["MANUAL", lv])
                    level = levels[-1] if kind == "AUTO_LAST_LEVEL" else text if kind == "MANUAL" else levels[0]
                    k = next((k for k in range(box.count()) if box.itemText(k) == level), None)
                    if k is None:
                        box.addItem(f"{level} (not in the data)", [kind, text])
                        k = box.count() - 1
                    elif kind != "MANUAL":  # kept as stored until another level is chosen
                        box.setItemData(k, [kind, text])
                    box.setCurrentIndex(k)
                    t.setCellWidget(r, c, box)
                else:
                    it = QTableWidgetItem(text if kind == "MANUAL" else AUTO_WORDS.get(kind, text))
                    it.setData(Qt.UserRole, [kind, text])
                    t.setItem(r, c, it)

    def value(self) -> list:
        out = []
        for r, (_, old) in enumerate(self.points):
            values = dict(old)
            for c, i in enumerate(self.shown, 1):
                w = self.table.cellWidget(r, c)
                values[i] = list(w.currentData()) if w is not None else self._typed(self.table.item(r, c))
            out.append([self.table.item(r, 0).text(), values])
        return out

    @staticmethod
    def _typed(item) -> list:
        kind, stored = item.data(Qt.UserRole)
        text = item.text().strip()
        if text == (stored if kind == "MANUAL" else AUTO_WORDS.get(kind, stored)):
            return [kind, stored]
        auto = {w: k for k, w in AUTO_WORDS.items() if k != "AUTO"}.get(text.lower())
        return [auto, ""] if auto else ["MANUAL", text or "0"]


class ChooseTerms(look.Dialog):
    """Automatic choice of a model's terms: how, the steps taken, and the model found."""

    def __init__(self, analysis_class: str, params: dict, variables: Variables, terms: list, predictors: list[int], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Choose terms automatically")
        self.analysis_class, self.params, self.variables = analysis_class, params, variables
        self.now = [t for t in terms if t[0] != "INTERCEPT"]
        self.predictors = predictors
        self.found: list | None = None
        aic = "AIC" if analysis_class == "MULTIPLE_COX_REGRESSION" else "AICc"

        def box(*items) -> QComboBox:
            w = QComboBox()
            for key, label in items:
                w.addItem(label, key)
            return w

        self.among = box(("NOW", "The terms ticked now"), ("MAIN", "Main effects of the model's variables"),
                         ("TWO", "Main effects and two-way interactions"),
                         ("SQUARES", "Main effects, squares and two-way interactions"),
                         ("THREE", "Main effects, two- and three-way interactions"))
        self.direction = box((SW.BACKWARD, "Backward: from every candidate, removing"), (SW.FORWARD, "Forward: from none, adding"),
                             (SW.BOTH, "Both: from the terms ticked now, adding and removing"))
        self.criterion = box((SW.AIC, f"Lowest {aic}"), (SW.PVALUE, "P value of each term"))
        from .analyze import NumberBox

        self.enter, self.leave = (look.spin_box(NumberBox()) for _ in range(2))
        for w, x in ((self.enter, 0.05), (self.leave, 0.10)):
            w.setRange(0.0001, 0.9999)
            w.setSingleStep(0.01)
            w.setValue(x)
        form = QFormLayout()
        for label, w in (("Candidates", self.among), ("Search", self.direction), ("Decide by", self.criterion),
                         ("Add a term when its P value is below", self.enter),
                         ("Remove a term when its P value is above", self.leave)):
            form.addRow(label, w)
        self.criterion.currentIndexChanged.connect(self._states)
        self.direction.currentIndexChanged.connect(self._states)
        run = QPushButton("Choose")
        run.setAutoDefault(False)
        run.clicked.connect(lambda _checked=False: self.run())
        self.steps = QTableWidget(0, 4)
        self.steps.setHorizontalHeaderLabels(["Step", "Term", aic, "P value of the term"])
        self.steps.verticalHeader().setVisible(False)
        self.steps.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        for c in (0, 2, 3):
            self.steps.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        self.steps.setEditTriggers(QTableWidget.NoEditTriggers)
        self.steps.setMinimumHeight(170)
        self.message = QLabel()
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        warning = QLabel(SW.OPTIMISTIC)
        warning.setWordWrap(True)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText("Use this model")
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(run)
        lay.addWidget(self.steps, 1)
        lay.addWidget(self.message)
        lay.addWidget(warning)
        lay.addWidget(self.buttons)
        self.resize(600, 560)
        self._states()

    def _states(self, *_a) -> None:
        p, d = self.criterion.currentData() == SW.PVALUE, self.direction.currentData()
        self.enter.setEnabled(p and d != SW.BACKWARD)
        self.leave.setEnabled(p and d != SW.FORWARD)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(self.found is not None)

    def candidates(self) -> list:
        among = self.among.currentData()
        if among == "NOW":
            return self.now
        return SW.candidates(self.predictors, [i for i in self.predictors if self.variables.levels[i] is None],
                             among in ("TWO", "SQUARES", "THREE"), among == "THREE", among == "SQUARES")

    def run(self) -> None:
        self.found = None
        self.steps.setRowCount(0)
        QGuiApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            found, steps = SW.choose(self.analysis_class, self.params, self.variables.columns, self.variables.names,
                                     self.candidates(), self.now, self.direction.currentData(), self.criterion.currentData(),
                                     self.enter.value(), self.leave.value())
        except (ValueError, NotImplementedError) as e:
            self.message.setText(str(e))
            self._states()
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        for r, s in enumerate(steps):
            self.steps.insertRow(r)
            for c, text in enumerate((s.action, s.term, "" if s.aicc is None else f"{s.aicc:.2f}",
                                      "" if s.p is None else "<0.0001" if s.p < 0.0001 else f"{s.p:.4f}")):
                self.steps.setItem(r, c, QTableWidgetItem(text))
        if found:
            self.found = found
            self.message.setText("Model found: " + ", ".join(term_label(t, self.variables.names) for t in found))
        else:
            self.message.setText("No term is worth keeping: the model without predictors is the best by this rule.")
        if any(s.action.startswith("Not tried") for s in steps):
            self.message.setText(self.message.text() + " Some candidates could not be tried: the last lines above say why.")
        self._states()
