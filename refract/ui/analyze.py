"""The Analyze dialog (pick an analysis and the data sets it reads) and the
parameter dialog of each analysis (docs/ui-spec.md §6). The choices and their
options come from refract.stats.catalog."""

from __future__ import annotations

import re

from PySide6.QtCore import Qt
from PySide6.QtGui import QValidator
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..model.document import DataTable
from ..stats import catalog
from ..stats import equations as EQ
from ..stats.catalog import TEST_NAMES, Choice, Field
from . import look

KIND_NAMES = {"column": "Column", "grouped": "Grouped", "xy": "XY", "survival": "Survival",
              "contingency": "Contingency", "parts_of_whole": "Parts of whole", "multivariable": "Multiple variables",
              "nested": "Nested"}
COMPARISON_TAB = {"compare", "test", "control", "pairs"}  # fields shown on the "Multiple comparisons" tab
# analyses of the chosen variables (by choice key): their role fields (outcome, time, event, response,
# factor, X, subject) pick among the chosen data sets
MODEL_OF_SETS = {"mv_linear", "mv_logistic", "cox", "mv_t", "mv_nonlinear", "mv_survival", "nway"}
XY_EACH_Y_COMPLETE = ("Prism ignores this option when X is correlated with each Y data set: each pair uses "
                      "every row with both values. The setting is kept and saved, and applies to every pair "
                      "of Y data sets.")


def _set_label(t: DataTable, i: int) -> str:
    from .table_model import _letters

    ds = t.datasets[i]
    return f"{_letters(i)}: {ds.title}" if ds.title else _letters(i)


class AnalyzeDialog(QDialog):
    """Which analysis, of which data sets of `table`."""

    def __init__(self, table: DataTable, parent=None):
        super().__init__(parent)
        self.table = table
        self.setWindowTitle("Analyze Data")
        self.resize(860, 460)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumWidth(500)
        self.tree.itemDoubleClicked.connect(self._double_clicked)  # bound methods, not lambdas holding self
        self.tree.currentItemChanged.connect(self._changed)
        first = None
        for group, choices in catalog.CATALOG:
            sec = QTreeWidgetItem(self.tree, [group])
            f = sec.font(0)
            f.setBold(True)
            sec.setFont(0, f)
            sec.setFlags(Qt.ItemIsEnabled)
            for c in choices:
                it = QTreeWidgetItem(sec, [c.label])
                it.setData(0, Qt.UserRole, c.key)
                if table.kind not in c.kinds:
                    it.setDisabled(True)
                    it.setToolTip(0, f"Needs a {' or '.join(KIND_NAMES.get(k, k) for k in sorted(c.kinds))} table")
                elif first is None:
                    first = it
            sec.setExpanded(True)
        self.sets = QListWidget()
        for i in range(len(table.datasets)):
            it = QListWidgetItem(_set_label(table, i))
            it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            it.setCheckState(Qt.Checked)
            self.sets.addItem(it)
        self.sets.itemChanged.connect(self._validate)
        self.note = QLabel()
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        right = QVBoxLayout()
        right.addWidget(QLabel(f"Data table: <b>{table.title}</b> ({KIND_NAMES.get(table.kind, table.kind)})"))
        right.addWidget(QLabel("Analyze these data sets:"))
        right.addWidget(self.sets, 1)
        right.addWidget(self.note)
        row = QHBoxLayout()
        row.addWidget(self.tree, 3)
        row.addLayout(right, 2)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        v = QVBoxLayout(self)
        v.addLayout(row, 1)
        v.addWidget(self.buttons)
        if first is not None:
            self.tree.setCurrentItem(first)
        self._validate()

    def accept(self) -> None:
        self._validate()
        if self.buttons.button(QDialogButtonBox.Ok).isEnabled():
            super().accept()

    def _double_clicked(self, item, _column) -> None:
        if item.data(0, Qt.UserRole) and not item.isDisabled():
            self.accept()

    def choice(self) -> Choice | None:
        it = self.tree.currentItem()
        key = it.data(0, Qt.UserRole) if it is not None and not it.isDisabled() else None
        return catalog.by_key(key) if key else None

    def select(self, key: str) -> None:
        for i in range(self.tree.topLevelItemCount()):
            sec = self.tree.topLevelItem(i)
            for k in range(sec.childCount()):
                if sec.child(k).data(0, Qt.UserRole) == key:
                    self.tree.setCurrentItem(sec.child(k))

    def selected_sets(self) -> list[int]:
        return [i for i in range(self.sets.count()) if self.sets.item(i).checkState() == Qt.Checked]

    def set_checked(self, sets: list[int]) -> None:
        for i in range(self.sets.count()):
            self.sets.item(i).setCheckState(Qt.Checked if i in sets else Qt.Unchecked)

    def _changed(self, *_a) -> None:
        self._validate()

    def _validate(self, *_a) -> None:
        c = self.choice()
        ok, msg = c is not None, ""
        if c is None:
            msg = "No analysis of this kind of table is available yet." if self.tree.currentItem() is None else \
                "Choose an analysis."
        else:
            n = len(self.selected_sets())
            if n < c.min_sets or (c.max_sets is not None and n > c.max_sets):
                need = f"exactly {c.min_sets}" if c.min_sets == c.max_sets else \
                    f"at least {c.min_sets}" if c.max_sets is None else f"{c.min_sets} to {c.max_sets}"
                ok, msg = False, f"This analysis needs {need} data set(s); {n} selected."
        self.note.setText(msg)
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(ok)


class NumberBox(QDoubleSpinBox):
    """A number of any size, as typed: 0.05, 2.5e-9. (The plain box rounds to a fixed number of decimals,
    which turns a small constant into 0.)"""

    def __init__(self):
        super().__init__()
        self.setDecimals(323)

    def textFromValue(self, value: float) -> str:
        return f"{value:.15g}"

    def valueFromText(self, text: str) -> float:
        try:
            return float(text.strip().replace(",", "."))
        except ValueError:
            return self.value()

    def validate(self, text: str, pos: int):
        t = text.strip().replace(",", ".")
        try:
            ok = self.minimum() <= float(t) <= self.maximum()
        except ValueError:
            ok = False
        if ok and "n" not in t.lower():  # not "nan" or "inf"
            return QValidator.Acceptable, text, pos
        return (QValidator.Intermediate if re.fullmatch(r"[-+]?\d*\.?\d*([eE][-+]?\d*)?", t) else QValidator.Invalid), text, pos

    def sizeHint(self):
        s = super().sizeHint()
        s.setWidth(110)
        return s

    def minimumSizeHint(self):
        return self.sizeHint()


class Constraints(QTableWidget):
    """One row per parameter of the chosen equation: what its value is held to."""

    KINDS = (("", "No constraint"), ("CONST", "Equal to"), ("GREATER", "Greater than"), ("LESS", "Less than"),
             ("SHARE", "Same for all data sets"))

    def __init__(self):
        super().__init__(0, 3)
        self.setHorizontalHeaderLabels(["Parameter", "Constraint", "Value"])
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.setMinimumHeight(170)
        self.others: dict = {}  # kinds the list does not offer: kept as they are

    def show_model(self, names: list[str], values: dict) -> None:
        self.others = {n: x for n, x in values.items() if x[0] not in [k for k, _ in self.KINDS]}
        self.setRowCount(0)
        for r, n in enumerate(names):
            self.insertRow(r)
            it = QTableWidgetItem(n)
            it.setFlags(Qt.ItemIsEnabled)
            self.setItem(r, 0, it)
            kind, x = values.get(n, ["", 0.0])
            box = QComboBox()
            for k, label in self.KINDS:
                box.addItem(label, k)
            box.setCurrentIndex(max(0, box.findData(kind)))
            num = look.spin_box(NumberBox())
            num.setRange(-1e30, 1e30)
            num.setValue(float(x or 0))
            num.setEnabled(kind not in ("", "SHARE"))
            box.currentIndexChanged.connect(lambda _i, b=box, w=num: w.setEnabled(b.currentData() not in ("", "SHARE")))
            self.setCellWidget(r, 1, box)
            self.setCellWidget(r, 2, num)

    def value(self) -> dict:
        out = dict(self.others)
        for r in range(self.rowCount()):
            kind = self.cellWidget(r, 1).currentData()
            if kind:
                out[self.item(r, 0).text()] = [kind, 0.0 if kind == "SHARE" else self.cellWidget(r, 2).value()]
        return out


class ParametersDialog(QDialog):
    """The options of one analysis, on tabs."""

    def __init__(self, choice: Choice, table: DataTable, sets: list[int], values: dict | None = None, parent=None):
        super().__init__(parent)
        self.choice, self.table, self.sets = choice, table, sets
        self.setWindowTitle(f"Parameters: {choice.short or choice.label}")
        self.widgets: dict[str, QWidget] = {}
        self._own_equation: dict | None = None  # a file's equation that is not one of ours
        self._given = set(values or {})  # options the caller set (the others: the catalog's defaults)
        v = {**catalog.initial(choice), **(values or {})}
        tabs = QTabWidget()
        forms: dict[str, QFormLayout] = {}

        def form(name: str) -> QFormLayout:
            if name not in forms:
                page = QWidget()
                forms[name] = QFormLayout(page)
                forms[name].setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
                tabs.addTab(page, name)
            return forms[name]

        self._roles = self._role_defaults()
        main = form("Options")
        if not choice.fields:
            main.addRow(QLabel("This analysis has no options here yet; Prism's defaults are used."))
        for f in choice.fields:
            w = self._widget(f, v.get(f.key))
            self.widgets[f.key] = w
            if f.note:
                w.setToolTip(f.note)
            page = form(f.tab or ("Multiple comparisons" if f.key in COMPARISON_TAB else "Options"))
            page.addRow(f.label if f.kind != "bool" else "", w)
        for key in ("design", "compare"):
            w = self.widgets.get(key)
            if isinstance(w, QComboBox):
                w.currentIndexChanged.connect(self._refill_tests)
        w = self.widgets.get("against")
        if isinstance(w, QComboBox):
            w.currentIndexChanged.connect(self._refill_tests)
        self._forms = list(forms.values())
        self._refill_tests(selected=v.get("test"))
        if "constraints" in self.widgets:
            self._show_parameters(v.get("constraints"), v.get("cmp_params"))
            self.widgets["equation"].currentIndexChanged.connect(lambda _i: self._show_parameters())
        for f in choice.fields:
            w = self.widgets[f.when[0]] if f.when else None
            if isinstance(w, QComboBox):
                w.currentIndexChanged.connect(self._states)
            elif isinstance(w, QCheckBox):
                w.toggled.connect(self._states)
        self._states()
        if choice.key == "correlation" and isinstance(self.widgets.get("pairs"), QComboBox):
            self.widgets["pairs"].currentIndexChanged.connect(self._complete_rows_state)
            self._complete_rows_state()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel(f"<b>{choice.label}</b>"))
        lay.addWidget(tabs, 1)
        lay.addWidget(buttons)
        self.resize(max(560, self.sizeHint().width()), max(340, self.sizeHint().height()))

    def _states(self, *_a) -> None:
        """An option that has no use beside the others chosen is greyed out."""
        shown: dict[str, bool] = {}
        for f in self.choice.fields:
            if not f.when:
                continue
            key, values = f.when
            on = shown.get(key, True) and self.value(key) in values
            if f.key == "control" and self.choice.key == "two_way":
                on = on and self._controls()[0]
            elif f.key == "control_row":
                on = on and self._controls()[1]
            shown[f.key] = on
            w = self.widgets[f.key]
            w.setEnabled(on)
            for page in self._forms:
                label = page.labelForField(w)
                if label is not None:
                    label.setEnabled(on)

    def _controls(self) -> tuple[bool, bool]:
        """Two-way ANOVA: whether the control is a column, and whether it is a row."""
        md = str(self.value("compare"))
        return (md in ("COMPARE_COLUMNS", "COMPARE_CELLS") or md.startswith("COMPARE_CELLS_BY_COLUMNS"),
                md in ("COMPARE_ROWS", "COMPARE_CELLS") or md.startswith("COMPARE_CELLS_BY_ROWS"))

    def _show_parameters(self, constraints: dict | None = None, compared: list | None = None) -> None:
        """The chosen equation's parameters on the Constraints and Compare tabs."""
        key = self.value("equation")
        eq = key if isinstance(key, dict) else EQ.EQUATIONS[key]
        if constraints is None:
            constraints = {n: [x["type"], x["value"]] for n, x in (eq.get("defaultConstraints") or {}).items()}
        names = list(eq.get("parameters") or [])
        self.widgets["constraints"].show_model(names, constraints)
        w = self.widgets["cmp_params"]
        w.clear()
        for n in names:
            it = QListWidgetItem(n)
            it.setData(Qt.UserRole, n)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if n in (compared or []) else Qt.Unchecked)
            w.addItem(it)

    def _widget(self, f: Field, value) -> QWidget:
        if f.kind == "choice":
            w = QComboBox()
            for key, label in f.options:
                w.addItem(label, key)
            if isinstance(value, dict):  # an equation of the file's own
                self._own_equation = value
                w.addItem(f"{value.get('name') or 'Equation'} (as in this file)", "")
                value = ""
            elif f.path and isinstance(value, str) and value not in [k for k, _ in f.options]:  # one Refract does not offer
                w.addItem(f"{value.replace('_', ' ').capitalize()} (as in this file)", value)
            w.setCurrentIndex(max(0, w.findData(value)))
            return w
        if f.kind == "tests":
            return QComboBox()
        if f.kind == "control":
            w = QComboBox()
            for k, i in enumerate(self.sets):
                w.addItem(_set_label(self.table, i), k)  # the index among the analysed data sets
            w.setCurrentIndex(max(0, w.findData(value)))
            return w
        if f.kind == "pairs":  # pairs of the analysed data sets, each a checkable row
            w = QListWidget()
            chosen = {tuple(sorted(p)) for p in (value or [])}
            for a in range(len(self.sets)):
                for b in range(a + 1, len(self.sets)):
                    it = QListWidgetItem(f"{_set_label(self.table, self.sets[a])}  vs  "
                                         f"{_set_label(self.table, self.sets[b])}")
                    it.setData(Qt.UserRole, [a, b])
                    it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
                    it.setCheckState(Qt.Checked if (a, b) in chosen or (not chosen and (a, b) == (0, 1))
                                     else Qt.Unchecked)
                    w.addItem(it)
            w.setMinimumHeight(110)
            return w
        if f.kind == "constraints":
            return Constraints()
        if f.kind == "params":
            w = QListWidget()
            w.setMaximumHeight(130)
            return w
        if f.kind == "row":  # a row of the table, by its index
            from ..stats.inputs import gather

            w = QComboBox()
            titles = gather(self.choice.analysis_class, self.table, self.sets).row_titles or []
            for r, title in enumerate(titles):
                w.addItem(str(title or f"Row {r + 1}"), r)
            w.setCurrentIndex(max(0, w.findData(value)))
            return w
        if f.kind == "variable":  # a variable of the table, by its index
            w = QComboBox()
            opts = list(range(len(self.table.datasets)))
            if self.choice.key in MODEL_OF_SETS and self.sets:
                # an analysis of the chosen variables: its outcome (time, event, response, factor...) is
                # one of them; a stored analysis' own choice outside them stays shown, never silently replaced
                keep = f.key in self._given and isinstance(value, int) and 0 <= value < len(opts)
                opts = sorted(set(self.sets) | ({value} if keep else set()))
                if not keep:
                    value = self._roles[f.key]
            for i in opts:
                w.addItem(_set_label(self.table, i), i)
            w.setCurrentIndex(max(0, w.findData(value)))
            return w
        if f.kind == "text":
            w = QLineEdit(str(value or ""))
            if f.key == "defs" and not value:  # every variable, as it is
                from ..stats.transforms import variable_letter

                w.setText(", ".join(variable_letter(i) for i in range(len(self.table.datasets))))
            return w
        if f.kind == "bool":
            w = QCheckBox(f.label)
            w.setChecked(bool(value))
            return w
        w = look.spin_box(QDoubleSpinBox() if f.kind == "int" else NumberBox())
        if f.kind == "int":
            w.setDecimals(0)
        w.setRange(-1e9, 1e9) if f.kind == "int" else w.setRange(-1e30, 1e30)
        if f.range:
            w.setRange(*f.range)
            if f.range[1] <= 1:
                w.setSingleStep(0.01)
        elif f.key == "alpha":
            w.setRange(0.0001, 0.5)
            w.setSingleStep(0.01)
        elif f.key == "level":
            w.setRange(50, 99.99)
        elif f.key == "grubbs_alpha":
            w.setRange(0.0001, 0.9999)
            w.setSingleStep(0.01)
        elif f.key == "q" and self.choice.key in ("p_values", "outliers"):
            w.setRange(0.0001, 99.9999)
        if value is None and f.key in ("from", "to") and self.table.x is not None:  # the table's X range
            xs = [q for q in self.table.x_values() if q is not None]
            value = (min(xs) if f.key == "from" else max(xs)) if xs else 0.0
        w.setValue(float(value if value is not None else 0))
        return w

    def _role_defaults(self) -> dict[str, int]:
        """The variable each role field starts on when the analysis reads the chosen variables: the
        catalog's default (first, second... variable) as the first, second... chosen one; a default past
        the chosen ones takes a chosen variable no other role has, so that the roles differ where they can."""
        if self.choice.key not in MODEL_OF_SETS or not self.sets:
            return {}
        fields = [f for f in self.choice.fields if f.kind == "variable"]
        out: dict[str, int] = {}
        for f in fields:
            d = f.default if isinstance(f.default, int) else -1  # none: a variable no other role has
            if 0 <= d < len(self.sets):
                out[f.key] = self.sets[d]
        for f in fields:
            if f.key not in out:
                out[f.key] = next((i for i in self.sets if i not in out.values()), self.sets[0])
        return out

    def _refill_tests(self, *_a, selected: str | None = None) -> None:
        w = self.widgets.get("test")
        if not isinstance(w, QComboBox) or not any(f.key == "test" and f.kind == "tests" for f in self.choice.fields):
            return  # no post-test method (observed vs expected: its "test" is a choice of its own)
        keep = selected or w.currentData()
        design = self.value("design")
        compare = self.value("compare")
        tests = catalog.post_tests(self.choice.analysis_class, design, compare, self.value("against") or "ALL_VS_ALL")
        w.blockSignals(True)
        w.clear()
        for t in tests:
            w.addItem(TEST_NAMES.get(t, t), t)
        w.setCurrentIndex(max(0, w.findData(keep)))
        w.setEnabled(bool(tests))
        w.blockSignals(False)
        ctl = self.widgets.get("control")
        if ctl is not None and self.choice.key == "one_way":
            ctl.setEnabled(compare == "CONTROL_VS_ALL")
        pairs = self.widgets.get("pairs")
        if pairs is not None:
            pairs.setEnabled(compare == "SELECTED_VS_SELECTED")
        if hasattr(self, "_forms"):
            self._states()

    def _complete_rows_state(self, *_a) -> None:
        """Correlation of X with each Y: "Only rows with every value" has no effect (Prism 11.1 ignores it
        there, probe of 2026-12-15, stats.xy_basic): disabled and explained, its value kept as stored."""
        from ..stats.xy_basic import XY_EACH_Y_COMPLETE_ROWS

        w = self.widgets.get("complete")
        if not isinstance(w, QCheckBox):
            return
        each_y = self.value("pairs") == "CONTROL_VS_ALL" and not XY_EACH_Y_COMPLETE_ROWS
        w.setEnabled(not each_y)
        w.setToolTip(XY_EACH_Y_COMPLETE if each_y else "")

    def value(self, key: str):
        w = self.widgets.get(key)
        if isinstance(w, Constraints):
            return w.value()
        if isinstance(w, QComboBox):
            x = w.currentData()
            return self._own_equation if x == "" and key == "equation" else x
        if isinstance(w, QCheckBox):
            return w.isChecked()
        if isinstance(w, QDoubleSpinBox):
            return int(w.value()) if w.decimals() == 0 else w.value()
        if isinstance(w, QLineEdit):
            return w.text()
        if isinstance(w, QListWidget):
            return [w.item(k).data(Qt.UserRole) for k in range(w.count()) if w.item(k).checkState() == Qt.Checked]
        return None

    def set_value(self, key: str, value) -> None:
        w = self.widgets[key]
        if isinstance(w, Constraints):
            w.show_model([w.item(r, 0).text() for r in range(w.rowCount())], value or {})
        elif isinstance(w, QListWidget) and key == "cmp_params":
            for k in range(w.count()):
                w.item(k).setCheckState(Qt.Checked if w.item(k).data(Qt.UserRole) in (value or []) else Qt.Unchecked)
        elif isinstance(w, QComboBox):
            w.setCurrentIndex(max(0, w.findData(value)))
        elif isinstance(w, QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, QLineEdit):
            w.setText(str(value or ""))
        elif isinstance(w, QListWidget):
            chosen = {tuple(sorted(p)) for p in (value or [])}
            for k in range(w.count()):
                w.item(k).setCheckState(Qt.Checked if tuple(w.item(k).data(Qt.UserRole)) in chosen else Qt.Unchecked)
        else:
            w.setValue(float(value))

    def values(self) -> dict:
        return {f.key: self.value(f.key) for f in self.choice.fields}


def parameters_dialog(doc, a, parent=None) -> ParametersDialog | None:
    """The parameter dialog of an existing analysis (Change Parameters): the
    choice that made it (its class, the analysed table's kind and its
    parameters tell), showing the values its parameters hold. None when the
    analysis or its data table is not one Refract can edit."""
    content = a.parameters.get("content", {}) if a is not None else {}
    src = doc.source_of(a) if a is not None else None
    if src is None or not isinstance(content, dict):
        return None
    t, sets = src
    choice = catalog.for_class(a.analysis_class, content, t.kind)
    if choice is None:
        return None
    sets = list(range(len(t.datasets))) if sets is None else sets
    p = ParametersDialog(choice, t, sets, catalog.options_of(choice, content), parent)
    p.shown = p.values()  # what it shows before any change: accepting it unchanged changes nothing
    return p
