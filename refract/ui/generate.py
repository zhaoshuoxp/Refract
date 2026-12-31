"""Tables made from settings: Generate a Curve (from an equation) and
Simulate Data (random values around chosen means, counts or a curve). The
same dialogs change these settings in a file that Prism made such a sheet in.

Refract puts what it makes into an ordinary data table: random numbers stay
the ones shown (Prism draws new ones when it opens a simulation), and the
table can be graphed and analysed as any other.
"""

from __future__ import annotations

import copy
import random

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..about import APP_NAME
from ..model.document import DataSet, DataTable
from ..stats import equations as EQ
from ..stats import simulate as SIM
from ..stats.equation import EquationError, parameter_names
from ..stats.transforms import variable_letter
from . import look
from .analyze import NumberBox

KINDS = [("column", "Column table: values around each group's mean"),
         ("xy", "XY table: points around a curve"),
         ("contingency", "Contingency table: counts of two outcomes in two groups")]
SCATTER = [("GAUSSIAN_ABSOLUTE", "Gaussian, the same SD everywhere"),
           ("GAUSSIAN_RELATIVE", "Gaussian, SD in percent of the mean"),
           ("DOUBLE_GAUSSIAN", "Two Gaussians, some values with another SD"), ("T", "t distribution (wider tails)"),
           ("CAUCHY", "Lorentzian (very wide tails)"), ("BINOMIAL", "Binomial (number of successes)"),
           ("POISSON", "Poisson (number of events)"), ("NO_ERROR", "None: exactly the means")]
APPROACH = [("CROSS_SECTIONAL", "Cross-sectional: subjects taken as they come"),
            ("PROSPECTIVE", "Prospective: groups chosen by exposure"),
            ("EXPERIMENTAL", "Experiment: groups by treatment"),
            ("RETROSPECTIVE", "Case-control: groups chosen by outcome")]
OWN = ""  # the equation list's last entry
FIRST = {"YIntercept": 0.0, "Slope": 10.0, "B0": 0.0, "B1": 5.0, "B2": 0.5, "Bottom": 0.0, "Top": 100.0, "LogEC50": -6.0,
         "HillSlope": 1.0, "Bmax": 100.0, "Kd": 2.0, "Y0": 100.0, "Plateau": 0.0, "K": 0.5, "AREA": 100.0, "SD": 1.5,
         "Mean": 5.0}  # a curve worth seeing to start from
RANGE = {"log_3p": (-9.0, -3.0), "log_4p": (-9.0, -3.0)}


def _box(value: float, low: float = -1e30, high: float = 1e30) -> NumberBox:
    w = look.spin_box(NumberBox())
    w.setRange(low, high)
    w.setValue(value)
    return w


def _whole(value: int, low: int, high: int) -> QSpinBox:
    w = look.spin_box(QSpinBox())
    w.setRange(low, high)
    w.setValue(value)
    return w


def _set(v, default: float) -> float:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else default


def _choices(items, value) -> QComboBox:
    w = QComboBox()
    for k, label in items:
        w.addItem(label, k)
    if w.findData(value) < 0 and value not in (None, "", "UNKNOWN"):
        w.addItem(f"{value} (as in this file)", value)
    w.setCurrentIndex(max(0, w.findData(value)))
    return w


class CurveTable(QWidget):
    """The equation, and one row for each curve: its title and its parameters' values."""

    def __init__(self, model: dict | None = None):
        super().__init__()
        self.equation = QComboBox()
        for k, label in EQ.LABELS:
            self.equation.addItem(label, k)
        self.equation.addItem("Your own equation", OWN)
        self.text = QPlainTextEdit()
        self.text.setMaximumHeight(78)
        self.text.setToolTip("Y as a function of X. Earlier lines can define values used below: K=ln(2)/HalfLife")
        self.problem = QLabel()
        self.problem.setObjectName("muted")
        self.problem.setWordWrap(True)
        self.table = QTableWidget(0, 1)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setMinimumHeight(130)
        self.add = QPushButton("Add Curve")
        self.remove = QPushButton("Remove Curve")
        self.add.clicked.connect(self.add_curve)
        self.remove.clicked.connect(self.remove_curve)
        row = QHBoxLayout()
        row.addWidget(self.add)
        row.addWidget(self.remove)
        row.addStretch(1)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        for w in (self.equation, self.text, self.problem, self.table):
            lay.addWidget(w)
        lay.addLayout(row)
        self.names: list[str] = []
        self.given = copy.deepcopy((model or {}).get("equation"))  # a file's: its name and rules are kept
        if self.given:
            key = EQ.known(self.given)
            self.equation.setCurrentIndex(self.equation.findData(key or OWN))
            self.text.setPlainText(self.given.get("definition", "").strip())
            self._read()
            self.table.setRowCount(0)
            for c in model.get("curveInfo") or []:
                self.add_curve(c.get("title") or "", c.get("parameters") or {})
        else:
            self._chosen()
        self.equation.currentIndexChanged.connect(self._chosen)
        self.text.textChanged.connect(self._typed)

    def _chosen(self, *_a) -> None:
        key = self.equation.currentData()
        if key != OWN:
            self.text.blockSignals(True)
            self.text.setPlainText(EQ.EQUATIONS[key]["definition"].strip())
            self.text.blockSignals(False)
            self._read()
        else:
            self.text.setFocus()

    def _typed(self) -> None:
        key = EQ.known({"definition": self.text.toPlainText()}) or OWN
        self.equation.blockSignals(True)
        self.equation.setCurrentIndex(self.equation.findData(key))
        self.equation.blockSignals(False)
        self._read()

    def _read(self) -> None:
        """The typed equation's parameters as columns; what was entered for those that stay is kept."""
        try:
            names = parameter_names(self.text.toPlainText())
        except (EquationError, SyntaxError) as e:
            self.problem.setText(f"This equation cannot be read yet: {e}")
            return
        self.problem.setText("Parameters: " + (", ".join(names) or "none"))
        if names == self.names and self.table.rowCount():
            return
        old = [self._row(r) for r in range(self.table.rowCount())] or [{"title": "", "parameters": {}}]
        self.names = names
        self.table.setRowCount(0)
        self.table.setColumnCount(1 + len(names))
        self.table.setHorizontalHeaderLabels(["Curve title", *names])
        for c in old:
            self.add_curve(c["title"], c["parameters"])

    def _row(self, r: int) -> dict:
        it = self.table.item(r, 0)
        return {"title": it.text() if it is not None else "",
                "parameters": {n: self.table.cellWidget(r, 1 + k).value() for k, n in enumerate(self.names)}}

    def add_curve(self, title: str | bool = "", parameters: dict | None = None) -> None:
        r = self.table.rowCount()
        if parameters is None:  # the button: as the last curve
            parameters = self._row(r - 1)["parameters"] if r else {}
        self.table.insertRow(r)
        self.table.setItem(r, 0, QTableWidgetItem(title if isinstance(title, str) else ""))
        for k, n in enumerate(self.names):
            self.table.setCellWidget(r, 1 + k, _box(_set(parameters.get(n), FIRST.get(n, 1.0))))
        self.remove.setEnabled(self.table.rowCount() > 1)

    def remove_curve(self) -> None:
        r = self.table.currentRow()
        self.table.removeRow(r if r >= 0 else self.table.rowCount() - 1)
        self.remove.setEnabled(self.table.rowCount() > 1)

    def curves(self) -> list[dict]:
        return [self._row(r) for r in range(self.table.rowCount())]

    def model_equation(self) -> dict:
        """The equation as Prism stores one. ValueError: it cannot be used."""
        text = self.text.toPlainText().strip()
        try:
            names = parameter_names(text)
        except (EquationError, SyntaxError) as e:
            raise ValueError(f"the equation cannot be read: {e}") from e
        key = EQ.known({"definition": text})
        if self.given and EQ.known(self.given) == key and "".join(self.given.get("definition", "").split()) == "".join(text.split()):
            return copy.deepcopy(self.given)
        if key:
            return copy.deepcopy(EQ.EQUATIONS[key])
        return EQ._eq("My equation", text.replace("\n", "\r\n"), names, {n: (1.0, "VALUE") for n in names})


class _Dialog(look.Dialog):
    def _finish(self, lay: QVBoxLayout, about: str) -> None:
        note = QLabel(about)
        note.setWordWrap(True)
        note.setObjectName("muted")
        lay.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def accept(self) -> None:
        """Only settings that give a table are taken; else what is wrong is said and the dialog stays."""
        look.settle(self)
        try:
            self.check()
        except (ValueError, NotImplementedError) as e:
            text = str(e)
            QMessageBox.warning(self, APP_NAME, text[:1].upper() + text[1:] + ("" if text.endswith(".") else "."))
            return
        super().accept()

    def check(self) -> None:
        raise NotImplementedError


class CurveDialog(_Dialog):
    """Generate a Curve. content: a stored PLOT_FUNCTION's parameters to change."""

    def __init__(self, title: str = "Curve", content: dict | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Generate a Curve" if content is None else "Parameters: Generated Curve")
        self.content = copy.deepcopy(content)
        calc = (content or {}).get("calc") or {}
        xs, ys = calc.get("xValues") or {}, calc.get("yValues") or {}
        kinds = ys.get("curveTypes") or ["FUNCTION"]
        start = (ys.get("model") or {}).get("y0Value")
        self.title = QLineEdit(title)
        self.curves = CurveTable(ys.get("model"))
        self.low, self.high = _box(_set(xs.get("min"), 0.0)), _box(_set(xs.get("max"), 10.0))
        self.points = _whole(int(_set(xs.get("pointCount"), 150)), 2, SIM.MAX_POINTS)
        self.kinds = {k: QCheckBox(label) for k, label in (
            ("FUNCTION", "The curve"), ("FIRST_DERIVATIVE", "Its first derivative (slope)"),
            ("SECOND_DERIVATIVE", "Its second derivative"), ("INTEGRAL", "Its integral, starting from Y ="))}
        for k, w in self.kinds.items():
            w.setChecked(k in kinds)
        self.start = _box(_set(start, 0.0))
        self.start.setEnabled("INTEGRAL" in kinds)
        self.kinds["INTEGRAL"].toggled.connect(self.start.setEnabled)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        if content is None:
            form.addRow("Table title", self.title)
        form.addRow("Equation", self.curves)
        row = QHBoxLayout()
        for w in (QLabel("from"), self.low, QLabel("to"), self.high, QLabel("points"), self.points):
            row.addWidget(w)
        row.addStretch(1)
        form.addRow("X", row)
        last = QHBoxLayout()
        last.addWidget(self.kinds["INTEGRAL"])
        last.addWidget(self.start)
        last.addStretch(1)
        for k, w in self.kinds.items():
            form.addRow("Compute" if k == "FUNCTION" else "", last if k == "INTEGRAL" else w)
        lay = QVBoxLayout(self)
        lay.addLayout(form, 1)
        self._finish(lay, "Each curve, derivative and integral becomes a new XY table with its graph." if content is None else
                     "Prism computes the same curves when it opens the file.")
        if content is None:
            self.curves.equation.currentIndexChanged.connect(self._range)
        self.resize(640, 560)

    def _range(self, *_a) -> None:
        """An X range that shows the chosen equation, while the range is one of these."""
        if (self.low.value(), self.high.value()) in [(0.0, 10.0), *RANGE.values()]:
            low, high = RANGE.get(self.curves.equation.currentData(), (0.0, 10.0))
            self.low.setValue(low)
            self.high.setValue(high)

    def settings(self) -> dict:
        c = self.content if self.content is not None else {}
        c = copy.deepcopy(c)
        calc = c.setdefault("calc", {})
        calc["xValues"] = {**(calc.get("xValues") or {}), "min": self.low.value(), "max": self.high.value(),
                           "pointCount": self.points.value()}
        ys = calc.setdefault("yValues", {})
        ys["curveTypes"] = [k for k, w in self.kinds.items() if w.isChecked()]
        model = ys.setdefault("model", {})
        model["equation"] = self.curves.model_equation()
        model["y0Value"] = self.start.value() if self.kinds["INTEGRAL"].isChecked() else model.get("y0Value", "undefined")
        model.setdefault("curveTitlePrefix", "")
        model["curveInfo"] = self.curves.curves()
        return c

    def check(self) -> None:
        if not any(w.isChecked() for w in self.kinds.values()):
            raise ValueError("choose at least one curve to compute")
        SIM.plot_function(self.settings())

    def tables(self) -> list[DataTable]:
        c = self.settings()
        made = SIM.plot_function(c)["_tables"]
        base = self.title.text().strip() or "Curve"
        titles = SIM.curve_titles(c["calc"]["yValues"]["model"])
        out = []
        for name, tb in made.items():
            cols = list(zip(*tb["rows"], strict=True))
            out.append(_xy_table(base if name == "Function" else f"{base}: {name}", list(cols[0]),
                                 [(t or f"Curve {i + 1}", [list(y)]) for i, (t, y) in
                                  enumerate(zip(titles, cols[1:], strict=True))]))
        return out


def _text(v) -> str:
    """As a table holds it: whole numbers as they are, others to 10 digits."""
    return "" if v is None else str(int(v)) if float(v).is_integer() and abs(v) < 1e15 else f"{float(v):.10g}"


def _xy_table(title: str, x: list, sets: list[tuple[str, list[list]]]) -> DataTable:
    reps = len(sets[0][1])
    return DataTable(title, "xy", "y_single" if reps == 1 else "y_replicates",
                     [DataSet(t, [[_text(v) for v in c] for c in cols]) for t, cols in sets], len(x), replicates=reps,
                     row_titles=DataSet(None, [[""] * len(x)], role="RT", format="text"),
                     x=DataSet("X", [[_text(v) for v in x]], role="X", format="y_single"))


class SimulateDialog(_Dialog):
    """Simulate Data. analysis_class, content: a stored simulation's parameters to change."""

    def __init__(self, title: str = "Simulated data", analysis_class: str | None = None, content: dict | None = None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Simulate Data" if content is None else "Parameters: Simulated Data")
        self.content, self.cls = copy.deepcopy(content), analysis_class
        calc = (content or {}).get("calc") or {}
        self.title = QLineEdit(title)
        self.kind = _choices(KINDS, {"SIMULATE_CONTINGENCY_TABLE": "contingency"}.get(analysis_class, "column"))
        self.tabs = QTabWidget()
        self.pages = {"column": self._column_page(calc), "xy": self._xy_page(), "contingency": self._counts_page(calc)}
        self.scatter_page = self._scatter_page(calc)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        self.again = QCheckBox("Draw new random numbers; untick to repeat series number")
        self.again.setChecked(calc.get("randomSeedType") != "CUSTOM")
        self.seed = _whole(max(1, abs(int(_set(calc.get("randomSeed"), 1))) % 2_000_000_000), 1, 2_000_000_000)
        self.seed.setEnabled(not self.again.isChecked())
        self.again.toggled.connect(lambda on: self.seed.setEnabled(not on))
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        if content is None:
            form.addRow("Table title", self.title)
            form.addRow("Simulate", self.kind)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.tabs, 1)
        row = QHBoxLayout()
        row.addWidget(self.again)
        row.addWidget(self.seed)
        row.addStretch(1)
        lay.addLayout(row)
        self._finish(lay, "The values become a new data table with its graph: they stay as they are, and can be edited "
                          "and analysed." if content is None else
                     "Prism draws its own random numbers from these settings when it opens the file: its values will "
                     "not be the ones shown here.")
        self._kind_changed()
        self.resize(660, 560)

    # ------------------------------------------------------------- pages
    def _column_page(self, calc: dict) -> QWidget:
        y = calc.get("yValues") or {}
        info = (y.get("model") or {}).get("dataSetInfo") or \
            [{"columnTitle": "Control", "numberOfRows": 10, "columnMean": 100.0},
             {"columnTitle": "Treated", "numberOfRows": 10, "columnMean": 130.0}]
        self.groups = QTableWidget(0, 3)
        self.groups.setHorizontalHeaderLabels(["Data set", "Mean", "Number of values"])
        self.groups.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for e in info:
            self._add_group(e.get("columnTitle") or "", _set(e.get("columnMean"), 0.0), int(_set(e.get("numberOfRows"), 10)))
        add, self.remove_group = QPushButton("Add Data Set"), QPushButton("Remove Data Set")
        add.clicked.connect(lambda: self._add_group("", self.groups.cellWidget(self.groups.rowCount() - 1, 1).value(),
                                                    self.groups.cellWidget(self.groups.rowCount() - 1, 2).value()))
        self.remove_group.clicked.connect(self._remove_group)
        self.random_means = QCheckBox("Draw the means at random: around")
        self.random_means.setChecked(bool(y.get("columnMeansFromGaussianDistribution")))
        self.mean_of, self.sd_of = _box(_set(y.get("gaussianMean"), 100.0)), _box(_set(y.get("gaussianSD"), 10.0), 0)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addWidget(self.groups, 1)
        row = QHBoxLayout()
        row.addWidget(add)
        row.addWidget(self.remove_group)
        row.addStretch(1)
        lay.addLayout(row)
        row = QHBoxLayout()
        for w in (self.random_means, self.mean_of, QLabel("with SD"), self.sd_of):
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)
        self.random_means.toggled.connect(self._means_state)
        self._means_state()
        return page

    def _means_state(self, *_a) -> None:
        on = self.random_means.isChecked()
        self.mean_of.setEnabled(on)
        self.sd_of.setEnabled(on)
        for r in range(self.groups.rowCount()):
            self.groups.cellWidget(r, 1).setEnabled(not on)
        if hasattr(self, "remove_group"):
            self.remove_group.setEnabled(self.groups.rowCount() > 1)

    def _add_group(self, title: str, mean: float, n: int) -> None:
        r = self.groups.rowCount()
        self.groups.insertRow(r)
        self.groups.setItem(r, 0, QTableWidgetItem(title))
        self.groups.setCellWidget(r, 1, _box(mean))
        self.groups.setCellWidget(r, 2, _whole(n, 1, 100000))
        if hasattr(self, "random_means"):
            self._means_state()

    def _remove_group(self) -> None:
        r = self.groups.currentRow()
        self.groups.removeRow(r if r >= 0 else self.groups.rowCount() - 1)
        self._means_state()

    def _xy_page(self) -> QWidget:
        self.curves = CurveTable()
        self.low, self.high = _box(0.0), _box(10.0)
        self.points, self.replicates = _whole(11, 2, SIM.MAX_POINTS), _whole(3, 1, 256)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.addWidget(self.curves, 1)
        row = QHBoxLayout()
        for w in (QLabel("X from"), self.low, QLabel("to"), self.high, QLabel("values of X"), self.points,
                  QLabel("replicates"), self.replicates):
            row.addWidget(w)
        row.addStretch(1)
        lay.addLayout(row)
        self.curves.equation.currentIndexChanged.connect(lambda _i: CurveDialog._range(self))
        return page

    def _scatter_page(self, calc: dict) -> QWidget:
        e, o = calc.get("error") or {}, calc.get("outliers") or {}

        def stored(block, key, default):
            return _set((e.get(block) or {}).get(key), default)
        self.scatter = _choices(SCATTER, e.get("type") or "GAUSSIAN_ABSOLUTE")
        kind = e.get("type")
        block = {"GAUSSIAN_RELATIVE": "gaussianRelative", "T": "tDistribution", "CAUCHY": "cauchy"}.get(kind, "gaussianAbsolute")
        self.sd = _box(stored(block, "sd", 10.0), 0)
        self.sd1, self.sd2 = _box(stored("doubleGaussian", "sd1", 10.0), 0), _box(stored("doubleGaussian", "sd2", 50.0), 0)
        self.percent = _box(stored("doubleGaussian", "percent", 90.0), 0, 100)
        self.df = _box(stored("tDistribution", "df", 4.0), 1)
        self.trials = _whole(int(stored("binomial", "n", 20)), 1, 1_000_000_000)
        self.unit = _choices([("FRACTIONS", "from 0 to 1"), ("PERCENTAGES", "in percent")], (e.get("binomial") or {}).get("valueAs"))
        self.outliers = QCheckBox("Add outliers")
        self.outliers.setChecked(bool(o.get("enabled")))
        self.n_out = _whole(int(_set(o.get("count"), 1)), 0, 1_000_000)
        self.near, self.far = _box(_set(o.get("errorRangeLower"), 40.0), 0), _box(_set(o.get("errorRangeUpper"), 60.0), 0)
        page = QWidget()
        form = QFormLayout(page)
        form.addRow("Random scatter", self.scatter)
        self.rows = {}  # a label's setting -> the kinds of scatter that use it
        for label, w, kinds in (("SD", self.sd, ("GAUSSIAN_ABSOLUTE", "GAUSSIAN_RELATIVE", "T", "CAUCHY")),
                                ("SD of most values", self.sd1, ("DOUBLE_GAUSSIAN",)), ("SD of the others", self.sd2, ("DOUBLE_GAUSSIAN",)),
                                ("Values with the first SD (%)", self.percent, ("DOUBLE_GAUSSIAN",)),
                                ("Degrees of freedom", self.df, ("T",)), ("Number of trials (N)", self.trials, ("BINOMIAL",)),
                                ("The means are probabilities", self.unit, ("BINOMIAL",))):
            form.addRow(label, w)
            self.rows[w] = kinds
        box = QGroupBox()
        inner = QFormLayout(box)
        inner.addRow(self.outliers)
        inner.addRow("Outliers in each data set", self.n_out)
        inner.addRow("Smallest distance from the mean", self.near)
        inner.addRow("Largest distance from the mean", self.far)
        form.addRow(box)
        self.form = form
        self.scatter.currentIndexChanged.connect(self._scatter_state)
        self.outliers.toggled.connect(self._scatter_state)
        self._scatter_state()
        return page

    def _scatter_state(self, *_a) -> None:
        kind = self.scatter.currentData()
        for w, kinds in self.rows.items():
            self.form.setRowVisible(w, kind in kinds)
        self.form.labelForField(self.sd).setText("SD (% of the mean)" if kind == "GAUSSIAN_RELATIVE" else "SD")
        for w in (self.n_out, self.near, self.far):
            w.setEnabled(self.outliers.isChecked())

    def _counts_page(self, calc: dict) -> QWidget:
        design = calc.get("experimentalDesign") or {}
        self.approach = _choices(APPROACH, design.get("approach") or "PROSPECTIVE")
        self.subjects = _whole(int(_set(design.get("sampleSize"), 100)), 1, 1_000_000_000)
        self.names = [QLineEdit() for _ in range(4)]  # rows, then columns
        self.split, self.first, self.second = _box(50.0, 0, 100), _box(60.0, 0, 100), _box(30.0, 0, 100)
        page = QWidget()
        form = QFormLayout(page)
        form.addRow("Study", self.approach)
        form.addRow("Subjects in all", self.subjects)
        for label, w in zip(("First row", "Second row", "First column", "Second column"), self.names, strict=True):
            form.addRow(label, w)
        self.labels = [QLabel(), QLabel(), QLabel()]
        for label, w in zip(self.labels, (self.split, self.first, self.second), strict=True):
            form.addRow(label, w)
        self.stored = calc
        self.approach.currentIndexChanged.connect(self._approach_changed)
        self._approach_changed()
        return page

    def _approach_changed(self, *_a) -> None:
        key = self.approach.currentData()
        retro = key == "RETROSPECTIVE"
        self.labels[0].setText({"CROSS_SECTIONAL": "Chance of being in the first row (%)",
                                "RETROSPECTIVE": "Subjects in the first column (%)"}.get(key, "Subjects in the first row (%)"))
        self.labels[1].setText("First column: chance of the first row (%)" if retro else "First row: chance of the first column (%)")
        self.labels[2].setText("Second column: chance of the first row (%)" if retro else "Second row: chance of the first column (%)")
        b = self.stored.get(SIM.APPROACHES.get(key, "")) or {}
        rows, cols = b.get("rowsRiskFactor") or b.get("rowsTreatment") or {}, b.get("columnsOutcome") or {}
        words = {"RETROSPECTIVE": ("Exposed", "Not exposed", "Cases", "Controls"),
                 "EXPERIMENTAL": ("Treated", "Control", "Event", "No event")}.get(key, ("Exposed", "Not exposed", "Disease", "No disease"))
        for w, v, d in zip(self.names, (rows.get("titleRow1"), rows.get("titleRow2"), cols.get("titleColumnA"),
                                        cols.get("titleColumnB")), words, strict=True):
            w.setText(v if b else d)
        if retro:
            values = (_set(cols.get("fractionColumnA"), .5) * 100, rows.get("probabilityRow1ColumnA"), rows.get("probabilityRow1ColumnB"))
        else:
            values = (rows.get("probabilityRow1") if key == "CROSS_SECTIONAL" else _set(rows.get("fractionRow1"), .5) * 100,
                      cols.get("probabilityColumnARow1"), cols.get("probabilityColumnARow2"))
        for w, v, d in zip((self.split, self.first, self.second), values, (50.0, 60.0, 30.0), strict=True):
            w.setValue(_set(v, d))

    def _kind_changed(self, *_a) -> None:
        kind = self.kind.currentData()
        self.tabs.clear()
        self.tabs.addTab(self.pages[kind], {"column": "Data Sets", "xy": "Curve", "contingency": "Study"}[kind])
        if kind != "contingency":
            self.tabs.addTab(self.scatter_page, "Random Scatter")

    # ----------------------------------------------------------- results
    def _seeded(self, calc: dict) -> None:
        if self.again.isChecked():
            self.seed.setValue(random.SystemRandom().randint(1, 2_000_000_000))
        calc["randomSeed"], calc["randomSeedType"] = self.seed.value(), "AUTO" if self.again.isChecked() else "CUSTOM"

    def _scatter(self) -> tuple[dict, dict]:
        """error and outliers blocks. Prism keeps one SD whatever the distribution: written to each."""
        sd = {"sd": self.sd.value()}
        return ({"type": self.scatter.currentData(), "gaussianAbsolute": dict(sd), "gaussianRelative": dict(sd),
                 "doubleGaussian": {"sd1": self.sd1.value(), "sd2": self.sd2.value(), "percent": self.percent.value()},
                 "tDistribution": {**sd, "df": self.df.value()}, "cauchy": dict(sd),
                 "binomial": {"valueAs": self.unit.currentData(), "n": self.trials.value()}},
                {"enabled": self.outliers.isChecked(), "count": self.n_out.value(), "errorRangeLower": self.near.value(),
                 "errorRangeUpper": self.far.value()})

    def settings(self) -> tuple[str, dict]:
        """The analysis class and its parameters (not for XY tables)."""
        kind = self.kind.currentData()
        c = copy.deepcopy(self.content) if self.content is not None else {}
        calc = c.setdefault("calc", {})
        if kind == "column":
            rows = range(self.groups.rowCount())
            random_means = self.random_means.isChecked()
            calc["yValues"] = {
                "columnMeansFromGaussianDistribution": random_means,
                "gaussianMean": self.mean_of.value() if random_means else "undefined",
                "gaussianSD": self.sd_of.value() if random_means else "undefined",
                "model": {"dataSetCount": len(rows), "dataSetInfo": [
                    {"columnTitle": self.groups.item(r, 0).text() if self.groups.item(r, 0) else "",
                     "numberOfRows": self.groups.cellWidget(r, 2).value(), "columnMean": self.groups.cellWidget(r, 1).value()}
                    for r in rows]}}
            calc["error"], calc["outliers"] = self._scatter()
            self._seeded(calc)
            return "SIMULATE_COLUMN_DATA", c
        key = self.approach.currentData()
        calc["experimentalDesign"] = {"sampleSize": self.subjects.value(), "approach": key}
        r1, r2, a, b = (w.text() for w in self.names)
        split, first, second = self.split.value(), self.first.value(), self.second.value()
        rows, cols = {"titleRow1": r1, "titleRow2": r2}, {"titleColumnA": a, "titleColumnB": b}
        if key == "RETROSPECTIVE":
            rows.update(probabilityRow1ColumnA=first, probabilityRow1ColumnB=second)
            cols["fractionColumnA"] = split / 100
        else:
            rows.update({"probabilityRow1": split} if key == "CROSS_SECTIONAL" else {"fractionRow1": split / 100})
            cols.update(probabilityColumnARow1=first, probabilityColumnARow2=second)
        calc[SIM.APPROACHES[key]] = {"rowsRiskFactor" if key in ("CROSS_SECTIONAL", "PROSPECTIVE") else "rowsTreatment": rows,
                                     "columnsOutcome": cols}
        self._seeded(calc)
        return "SIMULATE_CONTINGENCY_TABLE", c

    def check(self) -> None:
        self.made = self._make()

    def tables(self) -> list[DataTable]:
        return [self.made] if isinstance(self.made, DataTable) else []

    def _make(self):
        title = self.title.text().strip() or "Simulated data"
        if self.kind.currentData() == "xy":
            x = SIM.grid(self.low.value(), self.high.value(), self.points.value())
            seed: dict = {}
            self._seeded(seed)
            error, outliers = self._scatter()
            curves = self.curves.curves()
            sets = SIM.simulate_xy(x, self.curves.model_equation(), curves, self.replicates.value(), error, outliers,
                                   seed["randomSeed"])
            return _xy_table(title, x, [(c["title"] or f"Data Set-{variable_letter(i)}", s)
                                        for i, (c, s) in enumerate(zip(curves, sets, strict=True))])
        cls, content = self.settings()
        self.parameters = content
        tb = SIM.compute(cls, content)["_tables"]["Simulated data"]
        cols = [list(c) for c in zip(*tb["rows"], strict=True)]
        names = [t or f"Data Set-{variable_letter(i)}" for i, t in enumerate(tb["columns"])]
        n = len(tb["rows"])
        rows = DataSet(None, [list(tb["row_titles"] or [""] * n)], role="RT", format="text")
        return DataTable(title, "contingency" if cls == "SIMULATE_CONTINGENCY_TABLE" else "column", "y_single",
                         [DataSet(t, [[_text(v) for v in c]]) for t, c in zip(names, cols, strict=True)], n, row_titles=rows)


def change_dialog(analysis_class: str, content: dict, parent=None) -> CurveDialog | SimulateDialog:
    """The dialog that changes such a stored sheet's settings."""
    if analysis_class == "PLOT_FUNCTION":
        return CurveDialog(content=content, parent=parent)
    return SimulateDialog(analysis_class=analysis_class, content=content, parent=parent)


def changed_content(dialog: CurveDialog | SimulateDialog) -> dict:
    return dialog.settings() if isinstance(dialog, CurveDialog) else dialog.parameters


