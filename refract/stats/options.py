"""The options of the parameter dialogs that map onto one stored parameter
each (`Field.path`), and the few that build a small block of parameters
(comparisons with a control, constraints and comparison of models). Only what
refract.stats computes is offered here. refract.stats.catalog adds these
fields to its choices, writes them (`write`) and reads them back (`read`)."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field, replace
from typing import Any

from . import equations as EQ


@dataclass
class Field:
    key: str
    label: str
    # choice | float | int | bool | control (a data set of the analysis) | row (a row of the table) |
    # tests (post-test method) | pairs (pairs of the analysis's data sets, by their index among them) | text |
    # lines (text of several lines) | variable (a data set of the table, by its index: a Multiple-variables table's variable) |
    # factors (some of the chosen variables, by their index) |
    # constraints ({parameter: [type, value]} of the chosen equation) | params (some of its parameters) |
    # terms (a regression's model: [[type, [variables]]...], see stats.terms; None: the intercept and every
    # chosen variable as it is) | references ({variable: [type, level]}) | checks (some of the options) |
    # variables (some of the table's numeric ones; None: those chosen) |
    # points ([[title, {variable: [type, text]}]...], see multiple_regression.entered_value)
    # initial ({parameter: [a value per data set, None: automatic]} of the chosen equation) |
    # equation (one of equations.LABELS, or an equation typed by the user or read from a file: a dict)
    kind: str
    options: list[tuple[Any, str]] = field(default_factory=list)
    default: Any = None  # None with a path: what Prism stores in a new analysis (defaults.json)
    path: str = ""  # where the value is stored in the parameters, as it is
    tab: str = ""  # the dialog's tab ("": Options)
    when: tuple = ()  # (key, values): only of use while that option has one of the values
    range: tuple | None = None
    note: str = ""


def get(content: dict, path: str, default=None):
    for k in path.split("."):
        if not isinstance(content, dict) or k not in content:
            return default
        content = content[k]
    return content


def put(content: dict, path: str, value) -> None:
    *head, last = path.split(".")
    for k in head:
        if not isinstance(content.get(k), dict):
            content[k] = {}
        content = content[k]
    content[last] = value


COMPARE_TAB, REPORT, CURVE = "Multiple comparisons", "Report", "Fitting"
MODEL, SECOND, PREDICT, GRAPHS = "Model", "Compare", "Predict", "Graphs"
COMPARED = ("ALL_VS_ALL", "CONTROL_VS_ALL", "SELECTED_VS_SELECTED")
# a three-way ANOVA's repeated-measures designs, by what one subject's values are. Prism's names mislead: these are
# the factors its own report says are matched (E-anova-posttests)
THREE_WAY_DESIGNS = [
    ("ORDINARY_ANOVA", "Ordinary three-way ANOVA (no matching)"),
    ("REPEATED_MEASURES_BY_ROWS_AND_COLS_AC_BD", "Repeated measures: a subcolumn is matched down the rows"),
    ("REPEATED_MEASURES_BY_ROWS_AND_COLS_AB_CD", "Repeated measures: A is matched with B, and C with D"),
    ("REPEATED_MEASURES_BY_COLS_AB_CD", "Repeated measures: matched across A, B, C and D"),
    ("REPEATED_MEASURES_BY_ROWS", "Repeated measures: down the rows, and A with B, C with D"),
    ("REPEATED_MEASURES_BY_COLS_AC_BD", "Repeated measures: down the rows, and A with C, B with D"),
    ("REPEATED_MEASURES_BY_ALL_FACTORS", "Repeated measures: down the rows and across A, B, C and D"),
]
MATCHED_3 = tuple(k for k, _ in THREE_WAY_DESIGNS[1:])
UNKNOWNS, INTERVALS, DIAGNOSTICS, FLAGS = "Unknowns", "Intervals", "Diagnostics", "Flag"
SUMMARY, GRAPH = "Summary", "Graph"
MC = "postTests.pairwiseTests.multipleComparisons."
TWO, ONE = "P_VALUE_TWO_TAILED", "P_VALUE_ONE_TAILED"
DIRECTED = ("UNPAIRED_T_TEST", "WELCH_T_TEST", "PAIRED_T_TEST", "RATIO_PAIRED_T_TEST", "MANN_WHITNEY_TEST", "WILCOXON_TEST")
CI_KIND = [("PROFILE_LIKELIHOOD", "Profile likelihood (asymmetrical)"), ("WALD", "Asymptotic (symmetrical)")]
PROPORTION_CI = [("CI_PROPORTION_METHOD_WILSON_BROWN", "Wilson/Brown"),
                 ("CI_PROPORTION_METHOD_CLOPPER_PEARSON", "Clopper-Pearson"), ("CI_PROPORTION_METHOD_WILSON", "Wilson")]


def _tails(when=()) -> Field:
    return Field("tails", "P value", "choice", [(TWO, "Two-tailed"), (ONE, "One-tailed")], TWO,
                 "options.pValueTailType", when=when,
                 note="One-tailed: half the two-tailed P value, in the direction the data differ (as in Prism). "
                      "Use it only when that direction was predicted before the data were collected.")


def _swap(path: str, first: bool, when=(), tab: str = "") -> Field:
    """first: the stored value that means first minus second."""
    return Field("swap", "Difference", "choice", [(first, "First minus second (A - B)"),
                                                  (not first, "Second minus first (B - A)")], None, path, tab, when)


def _level(path: str, label: str = "Confidence level (%)", tab: str = "", key: str = "level") -> Field:
    return Field(key, label, "float", path=path, tab=tab, range=(50, 99.99))


def _checks(base: str, tab: str, *items: tuple[str, str]) -> list[Field]:
    return [Field(name, label, "bool", path=f"{base}.{name}", tab=tab) for name, label in items]


_T = [_tails(("design", DIRECTED)), _swap("options.swapDirection", False, ("design", DIRECTED)),
      Field("pratt", "Wilcoxon: rows without a difference", "choice",
            [(False, "Left out (Wilcoxon's method)"), (True, "Counted in the ranks (Pratt's method)")], None,
            "calc.usePrattMethod", when=("design", ("WILCOXON_TEST",)))]
_SPHERE = Field("sphericity", "Assume sphericity (no Geisser-Greenhouse correction)", "bool",
                path="repeatedMeasures.assumeSphericity")
_FDR_Q = Field("fdr_q", "False discovery rate Q (0.05: 5 %)", "float", path=MC + "fdr.options.discoveryLevel",
               tab=COMPARE_TAB, when=("test", ("FDR",)), range=(0.0001, 0.9999))
FDR_TESTS = [("BENJAMINI_KRIEGER_YEKUTIELI", "Two-stage step-up (Benjamini, Krieger, Yekutieli)"),
             ("BENJAMINI_HOCHBERG", "Benjamini and Hochberg"), ("BENJAMINI_YEKUTIELI", "Benjamini and Yekutieli")]
_FDR_TEST = Field("fdr_test", "False discovery rate method", "choice", FDR_TESTS, "BENJAMINI_KRIEGER_YEKUTIELI",
                  MC + "fdr.test", COMPARE_TAB, ("test", ("FDR",)))
_PAIRS = Field("pair_text", "Pairs to compare", "text", default="", tab=COMPARE_TAB, when=("against", ("SELECTED_VS_SELECTED",)),
               note="Separated by commas. Columns: A vs B. Rows: 1 vs 3. Cells (data set and row): A1 vs B1, A2 vs B2.")
AGAINST = [("ALL_VS_ALL", "Compare every mean with every other"), ("CONTROL_VS_ALL", "Compare each mean with a control"),
           ("SELECTED_VS_SELECTED", "Compare the pairs typed below")]


def _residuals(*tests: str, comparisons: bool = True) -> list[Field]:
    """The tests of an ANOVA's residuals, and the tables behind the graphs of them."""
    names = {"normalityTests": "Residuals: normality tests",
             "heteroscedasticityTests": "Residuals: does their spread change with the predicted value? (Spearman)"}
    graphs = {"residualsPlot": "Table for a graph of the residuals", "homoscedasticityPlot":
              "Table for a graph of the residuals' absolute values", "qqPlot": "Table for a QQ plot of the residuals"}
    out = _checks("residuals.diagnostics", REPORT, *((t, names[t]) for t in tests))
    out += _checks("residuals.graphs", REPORT, *graphs.items())
    return out + [Field("ci_table", "Table for a graph of the comparisons' confidence intervals", "bool", tab=REPORT,
                        path="postTests.pairwiseTests.graph.confidenceIntervals")] if comparisons else out


CORRECTIONS = [("HOLM_SIDAK", "Holm-Šídák"), ("BONFERRONI_SIDAK", "Šídák"), ("BONFERRONI_DUNN", "Bonferroni-Dunn")]
_VARIANCE = [("RECOMMENDED", "Recommended (the variance of the deaths)"),
             ("CONSERVATIVE", "Conservative (from expected deaths alone: a larger P value)")]
_SURVIVAL = [
    Field("show", "Tabulate and plot", "choice", [("EVENT", "Survival"), ("CENSOR", "Deaths (1 - survival)")], None, "calc.tabulate"),
    Field("as", "As", "choice", [("PERCENTAGE", "Percentages"), ("FRACTION", "Fractions")], None, "calc.probabilityAs"),
    Field("errors", "Error of the survival proportions", "choice", [("NONE", "None"), ("SE", "Standard error"),
                                                                    ("CI", "Confidence interval")], None, "graph.errorBars"),
    Field("ci", "Its confidence interval", "choice", [
        ("ASYMMETRICAL", "Asymmetrical (log-log)"), ("SYMMETRICAL", "Symmetrical (Greenwood)")], None, "calc.ciMethod",
          when=("errors", ("CI",))),
    Field("logrank_method", "Log-rank test: method", "choice", _VARIANCE, None, "calc.logrankTestMethod"),
    Field("trend_method", "Test for trend: method", "choice", _VARIANCE, None, "calc.logrankTestForTrendMethod"),
    _level("calc.ciLevel"), *_checks(
    "calc", "", ("logrankTest", "Log-rank (Mantel-Cox) test"),
    ("logrankTestForTrend", "Log-rank test for trend (three or more curves)"),
    ("twoGroupsGehanBreslowWilcoxonTest", "Gehan-Breslow-Wilcoxon test of two curves"),
    ("gehanBreslowWilcoxonTest", "Gehan-Breslow-Wilcoxon test of three or more curves"))]
_TESTS_OF_FIT = [("normalityTestDP", "Residuals: D'Agostino-Pearson normality test"),
                 ("normalityTestAD", "Residuals: Anderson-Darling normality test"),
                 ("normalityTestSW", "Residuals: Shapiro-Wilk normality test"),
                 ("normalityTestKS", "Residuals: Kolmogorov-Smirnov normality test"),
                 ("homoscedasticityTest", "Residuals: does their size change along the curve?"),
                 ("runsTest", "Runs test: do the points depart from the curve systematically?"),
                 ("replicatesTest", "Replicates test: are the points too far from the curve for their scatter?")]
_WEIGHTS = [("NO_WEIGHTING", "None: the same scatter everywhere"), ("1/Y", "1/Y: scatter grows with the square root of Y"),
            ("1/Y^2", "1/Y\u00b2: scatter in proportion to Y"), ("1/Y^K", "1/Y^K: K entered below"), ("1/X", "1/X"),
            ("1/X^2", "1/X\u00b2"), ("1/SD^2", "1/SD\u00b2: the SD entered in the table")]
_METHOD = [
    Field("robust", "Fitting method", "choice", [
        ("LS", "Least squares"), ("ROBUST", "Robust (no P values or intervals)"),
        ("POISSON", "Poisson regression (Y are counts of events)"),
        ("DO_NOT_FIT", "Do not fit: draw the curve of the initial values")], None, "method.fittingMethod", CURVE),
    Field("outliers", "Outliers", "choice", [("DO_NOT_HANDLE", "Keep every point"),
                                             ("ELIMINATE", "Find and leave out outliers (ROUT)")],
          None, "method.outliers.method", CURVE, ("robust", ("LS",))),
    Field("rout_q", "ROUT: Q (%)", "float", path="method.outliers.q", tab=CURVE, when=("outliers", ("ELIMINATE",)),
          range=(0, 99.9999)),
    Field("weights", "Weights", "choice", _WEIGHTS, None, "method.weighting.type", CURVE, ("robust", ("LS",)),
          note="Weights in Y follow the height of the fitted curve, not the data (as in Prism)."),
    Field("weight_k", "Weights 1/Y^K: K", "float", default=0.0, path="method.weighting.k", tab=CURVE,
          when=("weights", ("1/Y^K",)), range=(-100, 100))]
_READ_X = [Field("ip_ci", "Confidence intervals of the X values", "bool", path="interpolation.calcCI", tab=UNKNOWNS),
           Field("ip_level", "Confidence level (%)", "float", path="interpolation.confidenceLevel", tab=UNKNOWNS,
                 when=("ip_ci", (True,)), range=(50, 99.99))]


def _flag(name: str, label: str, threshold: float, limits: tuple) -> list[Field]:
    return [Field(f"flag_{name}", label, "bool", path=f"flagging.{name}.enabled", tab=FLAGS),
            Field(f"flag_{name}_at", "   limit", "float", default=threshold, path=f"flagging.{name}.threshold", tab=FLAGS,
                  when=(f"flag_{name}", (True,)), range=limits)]


_FIT = [
    Field("constraints", "Constraints", "constraints", tab="Constraints"),
    Field("initial", "Initial values", "initial", default={}, tab="Initial values",
          note="Empty: chosen from the data by the equation's own rule."),
    Field("reps", "Replicates", "choice", [("INDIVIDUAL", "Each replicate is a point"),
                                           ("AVERAGE", "Only the mean of each row")], None, "data.handleReplicatesAs", CURVE),
    *_METHOD,
    Field("cleaned", "Also a table of the data without the outliers", "bool", path="method.outliers.outputCleanedData",
          tab=CURVE, when=("outliers", ("ELIMINATE",))),
    Field("calc_ci", "Confidence intervals of the parameters", "bool", path="confidence.calcCI", tab=INTERVALS),
    Field("ci", "Confidence intervals", "choice", CI_KIND, None, "confidence.ciMethod", INTERVALS, ("calc_ci", (True,))),
    Field("ci_format", "Show an interval as", "choice", [("RANGE", "One line: lower to upper"),
                                                         ("SEPARATE", "Two lines: lower limit, upper limit")], None,
          "confidence.ciOutputFormat", INTERVALS, ("calc_ci", (True,))),
    Field("vague", "A fit is ambiguous when", "choice", [
        ("CONDITION_NUMBER", "Its equations cannot be solved for a parameter"),
        ("PAR_DEPENDENCY", "A parameter's dependency is above 0.9999")], None, "confidence.ambiguityTestMethod", INTERVALS),
    Field("cmp", "Question", "choice", [
        ("NO_COMPARISON", "No comparison"),
        ("SHARED_PARAMETERS", "Do the chosen parameters differ between the data sets?"),
        ("CONSTRAINED_PARAMETER", "Does the chosen parameter differ from a value?"),
        ("TWO_MODLES", "Which of two equations fits better?")], "NO_COMPARISON", tab="Compare"),
    Field("cmp_params", "Parameters", "params", tab="Compare", when=("cmp", ("SHARED_PARAMETERS", "CONSTRAINED_PARAMETER"))),
    Field("cmp_value", "Hypothetical value", "float", default=0.0, tab="Compare", when=("cmp", ("CONSTRAINED_PARAMETER",))),
    Field("cmp_equation", "Second equation", "equation", EQ.LABELS, "log_3p", tab="Compare", when=("cmp", ("TWO_MODLES",))),
    Field("cmp_method", "Method", "choice", [("STAT_TEST", "Extra sum-of-squares F test"),
                                            ("AIC_TEST", "Akaike's information criterion (AICc)")], None,
          "modelComparison.method", "Compare", ("cmp", ("SHARED_PARAMETERS", "CONSTRAINED_PARAMETER", "TWO_MODLES"))),
    Field("ip", "Find X for each Y entered without an X", "bool", path="interpolation.enabled", tab=UNKNOWNS),
    *(replace(f, when=f.when or ("ip", (True,))) for f in _READ_X),
    Field("ip_layout", "Several data sets", "choice", [("STACKED", "One below the other"), ("REPLICATES", "Side by side")],
          None, "interpolation.xOutputFormat", UNKNOWNS, ("ip", (True,))),
    *_checks("diagnostics", DIAGNOSTICS, ("r2", "R squared"), ("adjR2", "Adjusted R squared"), ("lfv", "Sum of squares"),
             ("syx", "Sy.x"), ("rmse", "RMSE"), ("aicc", "AICc"), *_TESTS_OF_FIT,
             ("parCovariance", "Covariance of the parameters"), ("parDependency", "Dependency of each parameter"),
             ("parSkewness", "Hougaard's skewness of each parameter")),
    Field("diag_alpha", "Significance level of these tests", "float", path="diagnostics.alpha", tab=DIAGNOSTICS,
          range=(0.0001, 0.5)),
    *_flag("r2", "R squared is below", 0.9, (0, 1)), *_flag("pointCount", "Fewer points than", 5.0, (0, 1e6)),
    *_flag("parDependency", "A parameter's dependency is above", 0.99, (0, 1)),
    *_flag("normalityTest", "The residuals' normality test has P below", 0.01, (0, 1)),
    *_flag("curveDeviationTest", "The replicates test has P below", 0.01, (0, 1)),
    *_flag("outliersCount", "Fewer outliers than", 1.0, (0, 1e6)),
    Field("summary", "Summary table and graph of the chosen parameters", "bool", path="summaryTable.enabled", tab=SUMMARY),
    Field("summary_params", "Parameters", "params", default=[], tab=SUMMARY, when=("summary", (True,))),
    Field("summary_error", "With", "choice", [("PARAMETERS_AND_SE", "Standard errors"),
                                              ("PARAMETERS_AND_CI", "Confidence limits"),
                                              ("PARAMETERS_ONLY", "The values alone")], None,
          "summaryTable.outputFormat", SUMMARY, ("summary", (True,))),
    Field("summary_graph", "Rows named by", "choice", [
        ("BAR_GRAPH_COLUMN_TITLES", "The data sets' titles"), ("BAR_GRAPH_COLUMN_LABELS", "The data sets' letters"),
        ("XY_GRAPH", "X: the numbers in the data sets' titles")], None, "summaryTable.graph", SUMMARY, ("summary", (True,))),
    Field("bands", "Bands around the curve", "choice", [
        ("NONE", "None"), ("CONFIDENCE", "Confidence band (where the curve may be)"),
        ("PREDICTION", "Prediction band (where new points may be)")], None, "graph.curveBands.type", GRAPH),
    Field("bands_level", "Level of the bands (%)", "float", path="graph.curveBands.level", tab=GRAPH,
          when=("bands", ("CONFIDENCE", "PREDICTION")), range=(50, 99.99)),
    Field("qq", "QQ plot of the residuals", "bool", default=False, tab=GRAPH),
    Field("actual", "Actual against predicted Y", "bool", default=False, tab=GRAPH),
]
_MODEL_CI = [_level("confidence.confidenceLevel"), Field("ci", "Confidence intervals", "choice", CI_KIND, None, "confidence.ciMethod"),
             *_checks("confidence", "", ("calcCI", "Report confidence intervals"),
                      ("calcSE", "Report standard errors (with asymptotic intervals)"))]


def _regression(outcomes: str, second: str) -> list[Field]:
    """The model of a multiple regression, and the second one it may be compared with. outcomes: the roles
    that are not predictors; second: the test of nested models."""
    return [
        Field("terms", "", "terms", tab=MODEL, note=f"The {outcomes} cannot be in the model."),
        Field("references", "", "references", tab=MODEL),
        Field("cmp", "Compare with a second model", "choice", [
            ("NO", "No"), ("STAT_TEST", second), ("AIC_TEST", "Akaike's information criterion")],
            None, "modelComparison.method", SECOND),
        Field("cmp_alpha", "Significance level (alpha)", "float", path="modelComparison.alpha", tab=SECOND,
              when=("cmp", ("STAT_TEST",)), range=(0.0001, 0.5)),
        Field("terms2", "", "terms", tab=SECOND, when=("cmp", ("STAT_TEST", "AIC_TEST")))]


def _predict(outcome: str) -> list[Field]:
    return [Field("from_data", f"Predict the rows of the table without {outcome}", "bool", path="interpolation.fromData",
                  tab=PREDICT),
            Field("from_list", "Predict at the values entered here", "bool", path="interpolation.fromList", tab=PREDICT),
            Field("points", "", "points", tab=PREDICT, when=("from_list", (True,)))]


def _plots(*items: tuple[str, str]) -> Field:
    return Field("plots", "Graphs of the results", "checks", list(items), None, "graph.plots", GRAPHS)

_STANDARD, _SPECIAL, _USER = ("STANDARD",), ("SPECIAL",), ("USER_DEFINED_Y", "USER_DEFINED_X")
_TRANSFORM = [
    Field("kind", "Transform with", "choice", [
        ("STANDARD", "The functions chosen above"), ("SPECIAL", "A pharmacology or enzyme kinetics plot"),
        ("USER_DEFINED_Y", "My own function of Y"), ("USER_DEFINED_X", "My own function of X")], "STANDARD",
          "calc.transformType"),
    Field("x_k_own", "Another K for the X function", "bool", default=False, when=("kind", _STANDARD)),
    Field("x_k", "K of the X function", "float", default=1.0, when=("x_k_own", (True,))),
    Field("k_each", "A K of its own for each data set (Y function)", "bool", default=False, when=("kind", _STANDARD)),
    Field("k_list", "K of each data set (comma separated)", "text", default="", when=("k_each", (True,))),
    Field("swap_xy", "First interchange X and Y", "bool", path="calc.standardFunction.interchangeXY", when=("kind", _STANDARD),
          note="The data sets then have different X values: each starts where the one before it ended."),
    Field("reps", "Replicates", "choice", [("INDIVIDUAL", "Transform each replicate"),
                                           ("AVERAGE", "Transform the mean of each row")], None, "data.handleReplicatesAs"),
    Field("errors", "Entered SD or SEM, when the function bends the scale", "choice", [
        ("DELETE", "Leave out the errors"), ("CONVERT_TO_CI", "Transform the 95% confidence limits (needs N)")], None,
          "calc.standardFunction.handleSDAs"),
    Field("special", "Plot", "choice", [
        ("SCATCHARD", "Scatchard: bound / free against bound"), ("EADIE_HOFSTEE", "Eadie-Hofstee: V against V / [S]"),
        ("HANES_WOOLF", "Hanes-Woolf: [S] / V against [S]"), ("HILL", "Hill: log(Y / (Ymax - Y)) against log(X)"),
        ("LOG_LOG", "Log-log: log(Y) against log(X)")], None, "calc.specialFunction.function", "Special", ("kind", _SPECIAL),
          note="Lineweaver-Burk: choose the functions Y = 1 / Y and X = 1 / X instead."),
    Field("ymax", "Hill: Ymax", "float", default=100.0, tab="Special", when=("special", ("HILL",))),
    Field("x_as", "Hill: X values are", "choice", [("LOG_CONCENTRATION", "Logarithms already"),
                                                   ("CONCENTRATION", "Concentrations (take their logarithm)")], None,
          "calc.specialFunction.xValuesAs", "Special", ("special", ("HILL",))),
    Field("fname", "Name", "text", default="", tab="My function", when=("kind", _USER)),
    Field("definition", "Function, e.g. Y=A*Y+B or X=log(X)", "lines", default="", tab="My function", when=("kind", _USER),
          note="One line per step; the last one gives Y (or X). A line that starts with <A> is for data set A alone."),
    Field("constants", "Its constants, e.g. A=2, B=1", "text", default="", tab="My function", when=("kind", _USER))]
PLOTS = {"qq": "QQ_PLOT", "actual": "ACTUAL_VS_PREDICTED"}

EXTRA: dict[str, list[Field]] = {
    "transform": _TRANSFORM,
    "normalize": [
        Field("zero_out", "Leave the row that is 0 % out of the results", "bool", path="calc.value_0.removeFromResults",
              when=("zero", ("FIRST",))),
        Field("hundred_out", "Leave the row that is 100 % out of the results", "bool", path="calc.value_100.removeFromResults",
              when=("hundred", ("LAST",)))],
    "baseline": [
        Field("first_n", "Rows averaged at the start", "int", path="data.rowBaseline.firstRowsMeanCount",
              when=("where", ("MEAN_OF_FIRST_AND_LAST_ROWS",)), range=(0, 10000)),
        Field("last_n", "Rows averaged at the end", "int", path="data.rowBaseline.lastRowsMeanCount",
              when=("where", ("MEAN_OF_FIRST_AND_LAST_ROWS",)), range=(0, 10000)),
        Field("subs", "Replicates", "choice", [
            ("MEANS", "Compare the means, with their standard error"), ("REPLICATES", "Each replicate with the baseline's mean"),
            ("REPEATED_MEASURES", "Each replicate with the same replicate of the baseline")], None, "data.treatSubcolumnsAs"),
        Field("remove", "Leave the baseline rows out of the results", "bool", path="options.removeBaselineFromResults",
              when=("where", ("FIRST_ROW", "LAST_ROW", "MEAN_OF_FIRST_AND_LAST_ROWS"))),
        Field("titles", "Titles of the results", "choice", [
            ("EXPRESSION_COLUMN_SHORTCUTS", "The calculation, with letters (A - B)"),
            ("EXPRESSION_COLUMN_TITLES", "The calculation, with the data sets' titles"),
            ("COLUMN_TITLES", "The data sets' titles")], None, "options.labelingColumnResults")],
    "column_stats": [_level("options.percentileLevel", "Percentiles reported: level (%)", key="percentile")],
    "mv_desc": [_level("options.percentileLevel", "Percentiles reported: level (%)", key="percentile"),
                Field("geometric", "Also the geometric mean", "bool", path="calc.geometricMean")],
    "row_stats": [Field("percentile", "Percentiles: level (%)", "float", path="options.percentileLevel",
                        when=("stat", ("MEDIAN_WITH_PERCENTILES",)), range=(50, 99.99))],
    "t_test": _T,
    "mv_t": _T,
    "one_way": [
        Field("sphericity", _SPHERE.label, "bool", path=_SPHERE.path, when=("design", ("REPEATED_MEASURES_ANOVA",))),
        _FDR_TEST, _FDR_Q, _swap("postTests.pairwiseTests.options.swapDirection", False,
                                 ("compare", ("ALL_VS_ALL", "CONTROL_VS_ALL", "SELECTED_VS_SELECTED")), COMPARE_TAB),
        Field("aic", "Compare one mean for all columns with a mean for each (AICc)", "bool", path="calc.modelComparisonAIC",
              tab=REPORT),
        *_checks("report", REPORT, ("goodnessOfFit", "Goodness of fit of the mixed model")),
        *_residuals("normalityTests")],
    "two_way": [
        Field("sphericity", _SPHERE.label, "bool", path=_SPHERE.path, when=("design", (
            "REPEATED_MEASURES_BY_ROWS", "REPEATED_MEASURES_BY_COLS", "REPEATED_MEASURES_BY_BOTH_FACTORS"))),
        Field("against", "Within each family", "choice", AGAINST, "ALL_VS_ALL",
              "postTests.pairwiseTests.pairwiseDesign.type", COMPARE_TAB),
        Field("control", "Control column", "control", default=0, tab=COMPARE_TAB, when=("against", ("CONTROL_VS_ALL",))),
        Field("control_row", "Control row", "row", default=0, tab=COMPARE_TAB, when=("against", ("CONTROL_VS_ALL",))),
        _PAIRS, _FDR_TEST, _FDR_Q, _swap("postTests.pairwiseTests.options.swapDirection", False, tab=COMPARE_TAB),
        *_checks("report", REPORT, ("goodnessOfFit", "Goodness of fit of the mixed model")),
        *_residuals("normalityTests", "heteroscedasticityTests")],
    "three_way": [
        Field("sphericity", _SPHERE.label, "bool", path=_SPHERE.path, when=("design", MATCHED_3)),
        Field("control", "Control: data set", "control", default=0, tab=COMPARE_TAB, when=("against", ("CONTROL_VS_ALL",))),
        Field("control_row", "Control: row", "row", default=0, tab=COMPARE_TAB, when=("against", ("CONTROL_VS_ALL",))),
        _PAIRS, _FDR_TEST, _FDR_Q, _swap("postTests.pairwiseTests.options.swapDirection", False, tab=COMPARE_TAB),
        *_checks("report", REPORT, ("goodnessOfFit", "Goodness of fit of the mixed model")),
        *_residuals("normalityTests", "heteroscedasticityTests")],
    "nested_one_way": [
        _FDR_TEST, _FDR_Q, _swap("postTests.pairwiseTests.options.swapDirection", False,
                                 ("compare", ("ALL_VS_ALL", "CONTROL_VS_ALL", "SELECTED_VS_SELECTED")), COMPARE_TAB),
        *_checks("report", REPORT, ("goodnessOfFit", "Goodness of fit of the mixed model")), *_residuals()],
    "multiple_t": [
        Field("stat_test", "Correction", "choice", CORRECTIONS, "HOLM_SIDAK",
              "multipleComparisons.statistical.test", when=("correction", ("STATISTICAL",))),
        Field("alpha", "Significance level (alpha)", "float", path="multipleComparisons.statistical.options.significanceLevel",
              when=("correction", ("STATISTICAL",))),
        Field("fdr_test", _FDR_TEST.label, "choice", FDR_TESTS, "BENJAMINI_KRIEGER_YEKUTIELI", "multipleComparisons.fdr.test", when=("correction", ("FDR",))),
        Field("q", "False discovery rate Q (%)", "float", default=1.0, path="multipleComparisons.fdr.options.discoveryLevel",
              when=("correction", ("FDR",)), range=(0.0001, 99.9999)),
        Field("raw_alpha", "Significance level, no correction", "float", path="multipleComparisons.noCorrection.options.significanceLevel",
              when=("correction", ("NO_CORRECTION",)), range=(0.0001, 0.5)),
        *_checks("report", "", ("negLog10", "Also -log10 of the P value (adjusted P or q, when corrected)"),
                 ("negLog2", "Also its -log2")),
        _swap("options.swapDirection", False)],
    "one_sample": [Field("pratt", "Wilcoxon: values equal to the hypothetical one", "choice",
                         [(True, "Counted in the ranks (Pratt's method)"), (False, "Left out (Wilcoxon's method)")], None,
                         "calc.usePrattMethod", when=("design", ("WILCOXON_SIGNED_RANK_TEST",)))],
    "normality": [Field("lognormal", "Also test for a lognormal distribution", "bool", path="calc.testforLognormality"),
                  Field("likelihood", "Compare the likelihood of normal and lognormal", "bool",
                        path="calc.testRelativeLikelihood")],
    "frequency": [Field("no_bins", "No bins: count each distinct value", "bool", default=False),
                  Field("centers", "Choose the first and last bin centers", "bool", default=False),
                  Field("first", "First bin center", "float", default=0.0, when=("centers", (True,))),
                  Field("last", "Last bin center", "float", default=0.0, when=("centers", (True,)))],
    "linear": [
        Field("reps", "Replicates", "choice", [("AVERAGE", "Only the mean of each row"),
                                               ("INDIVIDUAL", "Each replicate is a point")], None, "data.handleReplicatesAs"),
        Field("fixed", "Force the line through a point", "bool", path="model.constrainLineToFixedPoint"),
        Field("x0", "Point: X", "float", path="model.fixedPoint.x", when=("fixed", (True,))),
        Field("y0", "Point: Y", "float", path="model.fixedPoint.y", when=("fixed", (True,))),
        Field("compare_lines", "Test whether slopes and intercepts differ between the data sets", "bool",
              path="calc.modelComparisonTest", tab=REPORT),
        Field("runs", "Test departure from linearity (runs test; with replicates as points, the replicates test)", "bool",
              path="calc.departureFromLinearityTest", tab=REPORT),
        Field("ip", "Find X for each Y entered without an X", "bool", path="calc.interpolation", tab=REPORT),
        Field("x_at", "Report X where Y =", "float", path="calc.xCI.y", tab=REPORT),
        Field("y_at", "Report Y where X =", "float", path="calc.yCI.x", tab=REPORT)],
    "nonlinear": _FIT,
    "mv_nonlinear": _FIT,
    "interpolate": [*_METHOD, *_READ_X, *_checks("diagnostics", DIAGNOSTICS, *_TESTS_OF_FIT[-2:])],
    "auc": [
        Field("base", "Baseline is", "choice", [(True, "The Y value above"), (False, "The mean of the first and last rows")],
              True, "calc.baseline.useSpecificValue"),
        Field("first_n", "Rows averaged at the start", "int", path="calc.baseline.firstRowsMeanCount",
              when=("base", (False,)), range=(1, 10000)),
        Field("last_n", "Rows averaged at the end", "int", path="calc.baseline.lastRowsMeanCount",
              when=("base", (False,)), range=(0, 10000)),
        Field("height", "Ignore peaks lower than (% of the Y range)", "float",
              path="calc.peak.height.minimumAmplitudePercentage", range=(0, 100)),
        Field("narrow", "Ignore narrow peaks", "bool", path="calc.peak.width.ignoreNarrowPeak"),
        Field("width", "Fewest adjacent points in a peak", "int", path="calc.peak.width.adjacentPointCount",
              when=("narrow", (True,)), range=(1, 10000))],
    "logistic": _checks("calc", REPORT, ("rocCurve", "ROC curve"), ("r2TJ", "Tjur's R squared"),
                        ("r2CS", "Cox-Snell's R squared"), ("deviance", "Deviance"),
                        ("likelihoodRatioTest", "Likelihood ratio test")),
    "nested_t": [_swap("options.swapDirection", False)],
    "mv_linear": [
        Field("family", "Regression", "choice", [("LS", "Least squares (a measured outcome)"),
                                                 ("POISSON", "Poisson (an outcome of counts)")], None, "model.regressionType"),
        Field("weight", "Weights", "choice", [("NO_WEIGHTING", "None"), ("Y", "1/Y (variance proportional to the predicted Y)"),
                                              ("Y2", "1/Y^2 (SD proportional to the predicted Y)"), ("YK", "1/Y^K")],
              None, "model.weighting.type", when=("family", ("LS",))),
        Field("weight_k", "K", "float", path="model.weighting.k", when=("weight", ("YK",)), range=(-10, 10)),
        *_MODEL_CI, *_regression("dependent variable", "F test (Poisson: likelihood ratio test)"), *_predict("an outcome"),
        Field("predict_ci", "Confidence intervals of the predictions", "bool", path="interpolation.calcCI", tab=PREDICT,
              when=("family", ("LS",))),
        _plots(("ACTUAL_VS_PREDICTED", "Actual against predicted Y"), ("Y_VS_RESIDUAL", "Residuals against predicted Y"),
               ("Y_VS_ABS_RESIDUAL", "Absolute residuals against predicted Y"), ("ROW_VS_RESIDUAL", "Residuals in row order"),
               ("QQ_PLOT", "QQ plot of the residuals")),
        *_checks("diagnostics", REPORT, ("parSignificanceTest", "Test of each parameter"),
                 ("parCorrelation", "Correlation of the parameters"), ("parMulticollinearity", "Multicollinearity (VIF)"),
                 ("r2", "R squared (Poisson: pseudo R squared)"), ("adjR2", "Adjusted R squared"),
                 ("multipleR", "Multiple R"), ("ss", "Sum of squares"), ("syx", "Sy.x"), ("rmse", "RMSE"), ("aicc", "AICc"),
                 ("normalityTestDP", "Residuals: D'Agostino-Pearson"), ("normalityTestAD", "Residuals: Anderson-Darling"),
                 ("normalityTestSW", "Residuals: Shapiro-Wilk"), ("normalityTestKS", "Residuals: Kolmogorov-Smirnov"))],
    "mv_logistic": [
        *_MODEL_CI, Field("cutoff", "Classification cutoff", "float", path="diagnostics.classificationCutoff",
                          range=(0.0001, 0.9999)),
        *_regression("outcome variable", "Likelihood ratio test"),
        _plots(("PREDICTED_VS_OBSERVED", "Predicted probability against the outcome"),
               ("LOGISTIC_PLOT", "Logistic curve (a model of one variable)"), ("ROC_CURVE_PLOT", "ROC curve")),
        *_checks("diagnostics", REPORT, ("oddsRatio", "Odds ratios"), ("parSignificanceTest", "Test of each parameter"),
                 ("parCorrelation", "Correlation of the parameters"), ("parMulticollinearity", "Multicollinearity (VIF)"),
                 ("r2TJ", "Tjur's R squared"), ("r2MF", "McFadden's R squared"), ("r2CS", "Cox-Snell's R squared"),
                 ("r2NA", "Nagelkerke's R squared"), ("logLikelihood", "Log-likelihood"), ("deviance", "Deviance"),
                 ("aicc", "AICc"), ("hlTest", "Hosmer-Lemeshow test"), ("likelihoodRatioTest", "Likelihood ratio test"),
                 ("classificationTable", "Classification table"), ("rowClassification", "Predicted probability of each row"),
                 ("roc", "ROC curve"))],
    "cox": [
        Field("ties", "Tied event times", "choice", [("EFRON", "Efron"), ("BRESLOW", "Breslow"),
                                                     ("EXACT", "Exact (slow with many ties)")], None, "model.tiesMethod"),
        *_MODEL_CI, *_regression("time and event variables", "Likelihood ratio test"), *_predict("a coded event"),
        _plots(("SURVIVAL_GRAPH", "Baseline survival"), ("LOG_MINUS_LOG_SURVIVAL_PLOT", "Log-minus-log survival"),
               ("SCALED_SCHOENFELD_RESIDUALS_VS_TIME_ROW_PLOT", "Scaled Schoenfeld residuals against time"),
               ("SCHOENFELD_RESIDUALS_VS_TIME_ROW_PLOT", "Schoenfeld residuals against time"),
               ("DEVIANCE_RESIDUALS_VS_HR_PLOT", "Deviance residuals against the hazard ratio"),
               ("DEVIANCE_RESIDUALS_VS_COV_PLOT", "Deviance residuals against each covariate"),
               ("MARTINGALE_RESIDUALS_VS_HR_PLOT", "Martingale residuals against the hazard ratio"),
               ("MARTINGALE_RESIDUALS_VS_COV_PLOT", "Martingale residuals against each covariate")),
        *_checks("diagnostics", REPORT, ("hazardRatio", "Hazard ratios"), ("parSignificanceTest", "Test of each parameter"),
                 ("parCorrelation", "Correlation of the parameters"), ("parMulticollinearity", "Multicollinearity (VIF)"),
                 ("logLikelihood", "Log-likelihood"), ("neg2logLikelihood", "-2 log-likelihood"),
                 ("pseudoR2", "Pseudo R squared"), ("aic", "AIC"), ("likelihoodRatioTest", "Likelihood ratio test"),
                 ("waldTest", "Wald test"), ("scoreTest", "Score (log-rank) test"), ("harrellC", "Harrell's C"))],
    "pca": [Field("variables", "Variables analysed", "variables"), Field("threshold", "Eigenvalue threshold", "float", path="calc.eigenvalueThreshold",
                  when=("method", ("EIGENVALUE_ABOVE_THRESHOLD",)), range=(0, 1e6)),
            Field("explained", "Variance to explain (%)", "float", path="calc.explainedVariance",
                  when=("method", ("TOTAL_EXPLAINED_VARIANCE",)), range=(0.01, 100)),
            Field("percentile", "Parallel analysis: percentile (%)", "float", path="calc.parallelAnalysis.percentileLevel",
                  when=("method", ("PARALLEL_ANALYSIS",)), range=(50, 99.99)),
            Field("scale", "Transform first", "choice", [("STANDARDIZE_DATA", "Standardize each variable"),
                                                         ("CENTER_DATA", "Center each variable")], None, "calc.transform"),
            Field("regress", "Predict a variable from the components kept (principal component regression)", "bool",
                  path="calc.regression.run"),
            Field("regress_y", "Variable to predict", "variable", when=("regress", (True,)),
                  note="It must not be one of the variables analysed."),
            *_checks("report", REPORT, ("transformedData", "The standardized (or centered) data"),
                     ("eigenvectors", "Eigenvectors"), ("variablesContributionMatrix", "Contribution of each variable"),
                     ("variablesComponentsCorrelationMatrix", "Correlation of variables and components"),
                     ("casesContributionMatrix", "Contribution of each row"),
                     ("variablesCorrelationMatrix", "Correlation (or covariance) matrix"))],
    "hclust": [Field("distance", "Distance", "choice", [("EUCLIDIAN", "Euclidean"), ("MANHATTAN", "Manhattan"),
                                                        ("MINKOWSKI", "Minkowski"), ("CHEBYSHEV", "Chebyshev"),
                                                        ("PEARSON", "1 - Pearson correlation"), ("COSINE", "1 - cosine")],
                     None, "calc.distance.type"),
               Field("power", "Minkowski power", "float", path="calc.distance.value", when=("distance", ("MINKOWSKI",)),
                     range=(1, 100)),
               Field("height", "Cut the rows' tree at this height (0: no; used without a number of clusters)", "float",
                     default=0.0, range=(0, 1e9)),
               Field("col_clusters", "Number of clusters of variables (0: none)", "int", default=0,
                     when=("columns", (True,)), range=(0, 10000))],
    "kmeans": [Field("distance", "Distance", "choice", [
        ("EUCLIDIAN", "Euclidean (clusters around their means)"), ("MANHATTAN", "Manhattan (around their medians)"),
        ("MINKOWSKI", "Minkowski"), ("PEARSON", "1 - Pearson correlation"), ("COSINE", "1 - cosine")],
                     None, "calc.distance.type"),
               Field("power", "Minkowski power", "float", path="calc.distance.value", when=("distance", ("MINKOWSKI",)),
                     range=(1, 100))],
    "nway": [
        Field("random", "Random factors", "factors", default=[],
              note="Tick a factor whose levels are a sample of many (donors, litters, days): it and its interactions then "
                   "add to the variation, and the other factors are tested against it in a mixed model. The name under "
                   "which Prism stores this choice could not be confirmed, so Prism may show it as a fixed factor."),
        Field("post", "Multiple comparisons", "choice", [
            ("NO_TESTS", "No multiple comparisons"), ("ALL_VS_ALL", "Compare every mean with every other"),
            ("CONTROL_VS_ALL", "Compare each mean with a control"), ("SELECTED_VS_SELECTED", "Compare the pairs typed below")],
              "NO_TESTS", tab=COMPARE_TAB),
        Field("factor", "Factor", "variable", tab=COMPARE_TAB, when=("post", COMPARED)),
        Field("scope", "Its levels are compared", "choice", [
            ("MAIN", "On average over the other factors"),
            ("WITHIN", "Within each combination of the other factors, a family each"),
            ("WITHIN_SINGLE", "Within each combination of the other factors, one family"),
            ("CELLS", "With the other factors': every combination with every other")], "MAIN", tab=COMPARE_TAB, when=("post", COMPARED)),
        Field("level", "Control level (blank: the first)", "text", default="", tab=COMPARE_TAB, when=("post", ("CONTROL_VS_ALL",)),
              note="A combination of every factor's levels: joined by colons, in the order of the factors (low:male)."),
        Field("pair_text", "Pairs to compare", "text", default="", tab=COMPARE_TAB, when=("post", ("SELECTED_VS_SELECTED",)),
              note="Separated by commas: low vs high. Combinations of every factor's levels: low:male vs high:male."),
        Field("test", "Method", "tests", default="TUKEY", tab=COMPARE_TAB, when=("post", COMPARED)),
        Field("alpha", "Significance level (alpha)", "float", default=0.05, tab=COMPARE_TAB, when=("post", COMPARED)),
        Field("fdr_test", _FDR_TEST.label, "choice", FDR_TESTS, "BENJAMINI_KRIEGER_YEKUTIELI", tab=COMPARE_TAB, when=("test", ("FDR",))),
        Field("fdr_q", "False discovery rate Q (%)", "float", default=1.0, tab=COMPARE_TAB, when=("test", ("FDR",)),
              range=(0.0001, 99.9999)),
        Field("swap", "Difference", "choice", [(False, "First minus second (A - B)"), (True, "Second minus first (B - A)")], False,
              tab=COMPARE_TAB, when=("post", COMPARED)),
        *_residuals("normalityTests", "heteroscedasticityTests", comparisons=False)],
    "survival": _SURVIVAL,
    "mv_survival": [Field("test", "Correct those P values", "choice", CORRECTIONS, "HOLM_SIDAK",
                          MC + "statistical.test", when=("post", ("CONTROL_VS_ALL", "ALL_VS_ALL"))), *_SURVIVAL],
    "transpose": [
        Field("to", "New table", "choice", [("XY_TABLE", "XY (the data sets' titles become X)"),
                                            ("GROUPED_TABLE", "Grouped (the data sets' titles become row titles)")], "XY_TABLE"),
        Field("name_by", "Title the new data sets with", "choice", [
            ("X_VALUES_OF_ORIGINAL_TABLE", "The X values"), ("ROW_TITLES_OF_ORIGINAL_TABLE", "The row titles")],
              "X_VALUES_OF_ORIGINAL_TABLE", "calc.transposedTable.columnTitles", note="A table without X values: its row titles.")],
    "contingency": [
        _tails(),
        Field("rr", "Relative risk", "bool", path="calc.relativeRisk.calculate", tab=REPORT),
        Field("rr_ci", "Its interval", "choice", [("CI_RELATIVE_RISK_METHOD_KOOPMAN", "Koopman asymptotic score"),
                                                  ("CI_RELATIVE_RISK_METHOD_KATZ_LOG", "Katz (log)")], None,
              "calc.relativeRisk.ciMethod", REPORT, ("rr", (True,))),
        Field("diff", "Difference between proportions (attributable risk) and NNT", "bool",
              path="calc.differenceBetweenProportions.calculate", tab=REPORT),
        Field("diff_ci", "Its interval", "choice", [
            ("CI_PROPORTIONS_DIFFERENCE_METHOD_NEWCOMBE_WILSON_CC", "Newcombe/Wilson, continuity corrected"),
            ("CI_PROPORTIONS_DIFFERENCE_METHOD_NEWCOMBE_WILSON", "Newcombe/Wilson"),
            ("CI_PROPORTIONS_DIFFERENCE_METHOD_ASYMPTOTIC", "Asymptotic")], None,
              "calc.differenceBetweenProportions.ciMethod", REPORT, ("diff", (True,))),
        Field("odds", "Odds ratio", "bool", path="calc.oddsRatio.calculate", tab=REPORT),
        Field("odds_ci", "Its interval", "choice", [("CI_ODDS_RATIO_METHOD_BAPTISTA_PIKE", "Baptista-Pike"),
                                                    ("CI_ODDS_RATIO_METHOD_WOOLF_LOGIT", "Woolf (logit)")], None,
              "calc.oddsRatio.ciMethod", REPORT, ("odds", (True,))),
        Field("props", "Sensitivity, specificity and predictive values", "bool", path="calc.proportions.calculate", tab=REPORT),
        Field("props_ci", "Their intervals", "choice", PROPORTION_CI, None, "calc.proportions.ciMethod", REPORT, ("props", (True,)))],
}

OUTPUT = [  # every analysis whose results are numbers to read
    Field("digits", "Significant digits of results", "int", path="output.significantDigitCount", tab="Output", range=(1, 15)),
    Field("p_style", "P values", "choice", [
        ("P_VALUE_STYLE_GP", "GraphPad: 0.1234, <0.0001 (up to ****)"), ("P_VALUE_STYLE_APA", "APA: .123, <.001 (up to ***)"),
        ("P_VALUE_STYLE_NEJM", "NEJM: 0.12, 0.002, <0.001 (up to ***)"),
        ("P_VALUE_STYLE_FULL", "In full (up to ****)")], None, "output.pValueStyle.type", "Output"),
    Field("p_digits", "Digits of P values in full", "int", path="output.pValueStyle.decimalDigitCount", tab="Output",
          when=("p_style", ("P_VALUE_STYLE_FULL",)), range=(1, 15))]


def fields(key: str, defaults: dict) -> list[Field]:
    """The fields added to a choice; a default not given is the one Prism stores in a new analysis."""
    out = [copy.copy(f) for f in EXTRA.get(key, [])] + ([copy.copy(f) for f in OUTPUT] if "output" in defaults else [])
    for f in out:
        if f.path and f.default is None:
            f.default = get(defaults, f.path)
    return out


# ------------------------------------------------------------------- writing
def _letter(j: int) -> str:
    return (_letter(j // 26 - 1) if j >= 26 else "") + chr(65 + j % 26)


def _place(ref: dict, sets: list[int] | None = None) -> str:
    """A compared mean as it is typed: A (a data set), 3 (a row), A3 (a cell). sets: the analysed data
    sets, which the parameters count among; the letter is the data set's own in the table."""
    c, r = (ref.get("col") or {}).get("idx"), (ref.get("row") or {}).get("idx")
    if isinstance(c, int) and sets is not None and 0 <= c < len(sets):
        c = sets[c]
    return (_letter(c) if isinstance(c, int) else "") + (str(r + 1) if isinstance(r, int) else "")


def _halves(text) -> list[tuple[str, str]]:
    """'a vs b, c vs d' -> [(a, b), (c, d)]."""
    out = []
    for part in re.split(r"[,;\n]", str(text or "")):
        if part.strip():
            ends = [q.strip() for q in re.split(r"\s+vs?\.?\s+", part.strip(), flags=re.IGNORECASE)]
            if len(ends) != 2 or not all(ends):
                raise ValueError(f"pairs to compare: {part.strip()!r} is not a pair (type A1 vs B1)")
            out.append((ends[0], ends[1]))
    if not out:
        raise ValueError("pairs to compare: type at least one pair, as the note of that field shows")
    return out


def pairs_of(text, means: str, sets: list[int] | None, rows: int | None) -> list[list[dict]]:
    """The typed pairs of a two- or three-way ANOVA (selectedPairIDList). A letter is the data set's in
    the table; sets: the analysed ones (indices in the table), which the parameters count among."""
    want = {"COMPARE_COLUMNS": "a data set (A)", "COMPARE_ROWS": "a row (1)"}.get(means, "a data set and a row (A1)")

    def end(s: str) -> dict:
        m = re.fullmatch(r"([A-Za-z]*)(\d*)", s)
        c = r = None
        if m and m[1]:
            c = -1
            for ch in m[1].upper():
                c = 26 * (c + 1) + ord(ch) - 65
        if m and m[2]:
            r = int(m[2]) - 1
        if m is None or (c is None) != (means == "COMPARE_ROWS") or (r is None) != (means == "COMPARE_COLUMNS"):
            raise ValueError(f"pairs to compare: {s!r} is not {want}")
        if r is not None and (r < 0 or (rows is not None and r >= rows)):
            raise ValueError(f"pairs to compare: {s} is not in the table")
        if c is not None and sets is not None:
            if c not in sets:
                raise ValueError(f"pairs to compare: {m[1].upper()} is not one of the data sets analysed "
                                 f"({', '.join(map(_letter, sets))})")
            c = sets.index(c)
        return {**({"col": {"idx": c}} if c is not None else {}), **({"row": {"idx": r}} if r is not None else {})}

    out = [[end(a), end(b)] for a, b in _halves(text)]
    if any(a == b for a, b in out):
        raise ValueError("pairs to compare: a mean cannot be compared with itself")
    return out


def pair_text(ids, sets: list[int] | None = None) -> str:
    pairs = [[_place(q, sets) for q in p] for p in ids or [] if isinstance(p, list) and len(p) == 2]
    return ", ".join(" vs ".join(p) for p in pairs if all(p))  # (a deleted data set or row has no name to type)


def write(key: str, fs: list[Field], c: dict, v: dict, levels) -> None:
    """The chosen values in the parameters `c`; levels(i): the levels of variable i."""
    for f in fs:
        if f.key.startswith("flag_") and f.key.endswith("_at") and not v.get(f.when[0]):
            continue  # Prism stores no limit for a flag that is off
        if f.key == "weight_k" and v.get(f.when[0]) not in f.when[1]:
            continue
        if f.path and v.get(f.key) is not None:
            x = v[f.key]
            put(c, f.path, int(x) if f.kind == "int" else float(x) if f.kind == "float" else x)
    if key in ("two_way", "three_way") and v["against"] == "CONTROL_VS_ALL" and v["compare"] not in (
            "NO_TESTS", "COMPARE_CELLS_THAT_DIFFER_BY_SINGLE_FACTOR", "COMPARE_CELLS_BY_ROWS_WITHIN_COLUMNS"):
        md = v["compare"]
        columns = md in ("COMPARE_COLUMNS", "COMPARE_CELLS") or md.startswith("COMPARE_CELLS_BY_COLUMNS")
        rows = md in ("COMPARE_ROWS", "COMPARE_CELLS") or md.startswith("COMPARE_CELLS_BY_ROWS")
        put(c, "postTests.pairwiseTests.pairwiseDesign.controlID",
            {**({"col": {"idx": int(v.get("control") or 0)}} if columns else {}),
             **({"row": {"idx": int(v.get("control_row") or 0)}} if rows else {})})
    elif key == "transform":
        if v["kind"] == "SPECIAL" and v["special"] == "HILL":
            put(c, "calc.specialFunction.vMax", float(v["ymax"]))
        elif v["kind"] in _USER:
            put(c, f"calc.userDefined{v['kind'][-1]}Function", {
                "name": str(v["fname"] or "").strip() or "My function", "definition": str(v["definition"] or ""),
                "parameters": _constants(v["constants"])})
    elif key == "transpose":
        xy = v["to"] == "XY_TABLE"
        c["calc"]["transposedTable"].update(
            type=v["to"], rowTitles="NONE" if xy else "COLUMN_TITLES_OF_ORIGINAL_TABLE",
            xValues="COLUMN_TITLES_OF_ORIGINAL_TABLE" if xy else "NONE")
    elif key == "frequency" and v["centers"]:
        for name, x in (("binCenterFirst", v["first"]), ("binCenterLast", v["last"])):
            put(c, f"calc.{name}", {**(get(c, f"calc.{name}") or {}), "isAuto": False, "value": float(x)})
    elif key == "hclust":
        if float(v["height"] or 0) > 0 and not float(v["clusters"] or 0) > 0:
            put(c, "defineClusters.rows.method", "CUTOFF_HEIGHT")
            put(c, "defineClusters.rows.cutoffHeight", float(v["height"]))
        n = int(v["col_clusters"] or 0)
        put(c, "defineClusters.columns.method", "NUMBER_OF_CLUSTERS" if n > 0 and v["columns"] else "NONE")
        put(c, "defineClusters.columns.clusterCount", max(n, 2))
    elif key == "nway" and v["post"] != "NO_TESTS":
        _factor_tests(c, v, levels)
    elif key == "nonlinear":
        _models(c, v)


def _constants(text) -> dict[str, float]:
    """"A=2, B=1" -> {"A": 2.0, "B": 1.0}."""
    out = {}
    for part in str(text or "").replace(";", ",").replace("\n", ",").split(","):
        name, eq, x = (q.strip() for q in part.partition("="))
        if not name and not x:
            continue
        try:
            if not eq or not name.isidentifier():
                raise ValueError
            out[name] = float(x)
        except ValueError:
            raise ValueError(f"constants: {part.strip()!r} is not of the form A=2") from None
    return out


def _factor_tests(c: dict, v: dict, levels) -> None:
    """A multifactor ANOVA's comparisons: which factors' levels, against what, within which others."""
    ids = [q["id"]["col"]["idx"] for q in c["model"]["predictor"]["variables"]]
    if not ids:
        raise ValueError("multiple comparisons: this analysis has no factor (a text variable) whose levels could be compared")
    f = ids[0] if v["factor"] is None else int(v["factor"])
    if f not in ids:
        raise ValueError("multiple comparisons: the factor chosen is not one of the analysis's factors")
    every = v["scope"] == "CELLS"
    between = ids if every else [f]
    within = [i for i in ids if i != f] if v["scope"] in ("WITHIN", "WITHIN_SINGLE") else []

    def mean(text: str, of: list[int]) -> dict:
        names = [q.strip() for q in text.split(":")] if len(of) > 1 else [text.strip()]
        if len(names) != len(of):
            raise ValueError(f"multiple comparisons: {text!r} does not name a level of each of the {len(of)} factors")
        for i, name in zip(of, names, strict=True):
            if levels(i) and name not in levels(i):
                raise ValueError(f"multiple comparisons: {name!r} is not one of the factor's levels ({', '.join(levels(i))})")
        return {"var": {"response": {"idx": -3}, "factorList": [{"var": {"idx": i}, "value": name}
                                                                for i, name in zip(of, names, strict=True)]}}

    def mc(design: str, method: str) -> dict:
        chosen = v["test"] if design == v["post"] else method
        kind = {"FDR": "FDR", "FISHER_LSD": "NO_CORRECTION"}.get(chosen, "STATISTICAL")
        alpha = float(v["alpha"]) if design == v["post"] else 0.05
        return {"type": kind, "statistical": {"test": chosen if kind == "STATISTICAL" else method, "report": {"adjustedPValues": True},
                                              "options": {"significanceLevel": alpha if kind == "STATISTICAL" else 0.05}},
                "fdr": {"test": v["fdr_test"], "options": {"discoveryLevel": float(v["fdr_q"])}},
                "noCorrection": {"options": {"significanceLevel": alpha if kind == "NO_CORRECTION" else 0.05}}}

    control, chosen = None, []
    if v["post"] == "CONTROL_VS_ALL":
        text = str(v["level"] or "").strip() or ":".join((levels(i) or [""])[0] for i in between)
        control = mean(text, between)
    elif v["post"] == "SELECTED_VS_SELECTED":
        of = between if v["scope"] == "MAIN" else ids
        chosen = [[mean(a, of), mean(b, of)] for a, b in _halves(v["pair_text"])]
    c["postTests"] = {"type": "PAIRWISE_TESTS", "pairwiseTests": {
        "design": v["post"], "allVsAll": {"multipleComparisons": mc("ALL_VS_ALL", "TUKEY")},
        "ctrlVsAll": {"controlID": control, "multipleComparisons": mc("CONTROL_VS_ALL", "DUNNET")},
        "selVsSel": {"selectedPairIDList": chosen, "multipleComparisons": mc("SELECTED_VS_SELECTED", "HOLM_SIDAK")},
        "graph": {"differences": False, "confidenceIntervals": True}, "options": {"swapDirection": bool(v["swap"])}},
        "betweenFactorList": [{"varIdx": ids.index(i)} for i in between],
        "withinFactorList": [{"varIdx": ids.index(i)} for i in within], "withinAsSingleFamily": v["scope"] == "WITHIN_SINGLE"}


def _factor_tests_read(c: dict) -> dict[str, Any]:
    pt = c.get("postTests") or {}
    pw = pt.get("pairwiseTests") or {}
    var = get(c, "model.predictor.variables") or []
    ids = [get(q, "id.col.idx") for q in var]
    out: dict[str, Any] = {"random": [i for i, q in zip(ids, var, strict=True) if q.get("effectType") == "RANDOM"]}
    block = {"ALL_VS_ALL": "allVsAll", "CONTROL_VS_ALL": "ctrlVsAll", "SELECTED_VS_SELECTED": "selVsSel"}.get(pw.get("design"))
    if pt.get("type") != "PAIRWISE_TESTS" or block is None:
        return out
    mc = get(pw, f"{block}.multipleComparisons") or {}
    kind = mc.get("type", "STATISTICAL")
    out.update(post=pw["design"], swap=bool(get(pw, "options.swapDirection", False)),
               test={"FDR": "FDR", "NO_CORRECTION": "FISHER_LSD"}.get(kind) or get(mc, "statistical.test", "TUKEY"),
               alpha=get(mc, ("noCorrection" if kind == "NO_CORRECTION" else "statistical") + ".options.significanceLevel", 0.05),
               fdr_test=get(mc, "fdr.test", "BENJAMINI_KRIEGER_YEKUTIELI"), fdr_q=get(mc, "fdr.options.discoveryLevel", 1.0))

    def named(ref) -> dict:
        return {get(e, "var.idx"): str(e.get("value", "")) for e in get(ref or {}, "var.factorList") or []}

    control = named(get(pw, "ctrlVsAll.controlID")) if block == "ctrlVsAll" else {}
    pairs = [[named(q) for q in p] for p in get(pw, "selVsSel.selectedPairIDList") or []] if block == "selVsSel" else []
    between = [ids[q["varIdx"]] for q in pt.get("betweenFactorList") or [] if q.get("varIdx", -1) in range(len(ids))]
    between = between or list(control) or (list(pairs[0][0]) if pairs and pairs[0] else [])
    if between:
        out["factor"] = between[0]
    out["scope"] = "CELLS" if len(between) > 1 else "MAIN" if not pt.get("withinFactorList") else \
        "WITHIN_SINGLE" if pt.get("withinAsSingleFamily") else "WITHIN"
    if control:
        out["level"] = ":".join(control[i] for i in ids if i in control)
    if pairs:
        out["pair_text"] = ", ".join(" vs ".join(":".join(q[i] for i in ids if i in q) for q in p) for p in pairs)
    return out


def _stored(names, chosen: dict) -> dict:
    return {n: {"type": t, "value": "undefined" if t == "SHARE" else float(x or 0)}
            for n, (t, x) in chosen.items() if n in names}


def _models(c: dict, v: dict) -> None:
    """The constraints of the fit, and the second model it is compared with."""
    m = c["model"]
    names = m["equation"]["parameters"]
    if v.get("constraints") is not None:
        m["constraints"] = _stored(names, v["constraints"])
    for n, given in (v.get("initial") or {}).items():
        for e in m["initialValues"].get(n, []):
            x = given.get(e["dataSet"]["col"]["idx"])
            if x is not None:
                e.update(isAuto=False, value=float(x))
    if v.get("summary"):  # none chosen: every parameter
        put(c, "summaryTable.parameters", [n for n in v.get("summary_params") or [] if n in EQ.reported(m["equation"])] or names)
    plots = [p for p in get(c, "graph.plots") or [] if p not in PLOTS.values()] + [p for k, p in PLOTS.items() if v.get(k)]
    put(c, "graph.plots", plots)
    kind = v.get("cmp") or "NO_COMPARISON"
    mc = c.setdefault("modelComparison", {})
    mc["type"] = kind
    if kind == "NO_COMPARISON":
        return
    other = copy.deepcopy({k: m[k] for k in ("equation", "constraints", "initialValues") if k in m})
    chosen = [n for n in v.get("cmp_params") or [] if n in names]
    if kind == "TWO_MODLES":
        sets = [q["dataSet"]["col"]["idx"] for q in next(iter(m["initialValues"].values()), [])]
        other = EQ.model(v["cmp_equation"], sets)
        mc.pop("options", None)
    elif not chosen:
        raise ValueError("comparing fits: choose the parameter to compare (Compare tab)")
    elif kind == "SHARED_PARAMETERS":
        for n in chosen:
            m["constraints"].pop(n, None)
            other["constraints"][n] = {"type": "SHARE", "value": "undefined"}
        mc["options"] = {"sharedParameters": chosen}
    else:
        if len(chosen) != 1:
            raise ValueError("comparing a parameter with a hypothetical value: choose exactly one parameter (Compare tab)")
        m["constraints"].pop(chosen[0], None)
        other["constraints"][chosen[0]] = {"type": "CONST", "value": float(v["cmp_value"])}
        mc["options"] = {"parameterName": chosen[0], "hypoteticalValue": float(v["cmp_value"])}  # sic
    mc["modelToCompare"] = other


# ------------------------------------------------------------------- reading
def read(key: str, fs: list[Field], c: dict, sets: list[int] | None = None) -> dict[str, Any]:
    """The values the parameters `c` hold for these fields (sets: the analysed data sets)."""
    out: dict[str, Any] = {}
    for f in fs:
        if f.path:
            x = get(c, f.path)
            if x is not None and (f.kind not in ("float", "int") or (isinstance(x, int | float) and not isinstance(x, bool))):
                out[f.key] = x
    if key in ("two_way", "three_way"):
        out["pair_text"] = pair_text(get(c, "postTests.pairwiseTests.pairwiseDesign.selectedPairIDList"), sets)
        ctl = get(c, "postTests.pairwiseTests.pairwiseDesign.controlID") or {}
        out.update(control=(ctl.get("col") or {}).get("idx", 0), control_row=(ctl.get("row") or {}).get("idx", 0))
    elif key == "transform":
        ymax = get(c, "calc.specialFunction.vMax")
        if isinstance(ymax, int | float):
            out["ymax"] = float(ymax)
        if out.get("kind") in _USER:
            f = get(c, f"calc.userDefined{out['kind'][-1]}Function") or {}
            out.update(fname=str(f.get("name") or ""), definition=str(f.get("definition") or ""), constants=", ".join(
                f"{n}={x:.15g}" if isinstance(x, int | float) else str(n) for n, x in (f.get("parameters") or {}).items()))
    elif key == "transpose":
        out["to"] = get(c, "calc.transposedTable.type") or "XY_TABLE"
    elif key == "frequency":
        out["no_bins"] = get(c, "calc.binWidth.type") == "NO_BINS"
        a, b = get(c, "calc.binCenterFirst") or {}, get(c, "calc.binCenterLast") or {}
        out["centers"] = not (a.get("isAuto", True) and b.get("isAuto", True))
        for name, x in (("first", a), ("last", b)):
            y = x.get("value") if not x.get("isAuto", True) else x.get("autoValue", x.get("value"))
            if out["centers"] and isinstance(y, int | float):
                out[name] = float(y)
    elif key == "hclust":
        rows, cols = get(c, "defineClusters.rows") or {}, get(c, "defineClusters.columns") or {}
        if rows.get("method") == "CUTOFF_HEIGHT":
            out["height"] = float(rows.get("cutoffHeight") or 0)
        if cols.get("method") == "NUMBER_OF_CLUSTERS":
            out["col_clusters"] = int(cols.get("clusterCount") or 0)
    elif key == "nway":
        out.update(_factor_tests_read(c))
    elif key in ("nonlinear", "mv_nonlinear"):
        out["constraints"] = {n: [x["type"], x["value"] if isinstance(x.get("value"), int | float) else 0.0]
                              for n, x in (get(c, "model.constraints") or {}).items() if isinstance(x, dict) and "type" in x}
        default = {n: [x["type"], x["value"]] for n, x in (get(c, "model.equation.defaultConstraints") or {}).items()}
        if out["constraints"] == default:
            out["constraints"] = None  # the equation's own
        out["initial"] = {}
        for n, each in (get(c, "model.initialValues") or {}).items():
            given = {((e.get("dataSet") or {}).get("col") or {}).get("idx"): float(e["value"]) for e in each or []
                     if not e.get("isAuto", True) and isinstance(e.get("value"), int | float)}
            if given:
                out["initial"][n] = given
        out["summary_params"] = list(get(c, "summaryTable.parameters") or [])
        out.update({k: p in (get(c, "graph.plots") or []) for k, p in PLOTS.items()})
        mc = c.get("modelComparison") or {}
        opt = mc.get("options") or {}
        out["cmp"] = mc.get("type", "NO_COMPARISON")
        if mc.get("type") == "SHARED_PARAMETERS":
            out["cmp_params"] = list(opt.get("sharedParameters") or [])
        elif mc.get("type") == "CONSTRAINED_PARAMETER":
            out["cmp_params"] = [opt.get("parameterName", "")]
            out["cmp_value"] = opt.get("hypoteticalValue", 0.0)
        elif mc.get("type") == "TWO_MODLES":
            other = get(mc, "modelToCompare.equation") or {}
            out["cmp_equation"] = EQ.known(other) or (other if other.get("definition") else "log_3p")
    return out
