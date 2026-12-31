"""The options of the parameter dialogs that map onto one stored parameter
each (`Field.path`), and the few that build a small block of parameters
(comparisons with a control, constraints and comparison of models). Only what
refract.stats computes is offered here. refract.stats.catalog adds these
fields to its choices, writes them (`write`) and reads them back (`read`)."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from . import equations as EQ


@dataclass
class Field:
    key: str
    label: str
    # choice | float | int | bool | control (a data set of the analysis) | row (a row of the table) |
    # tests (post-test method) | pairs (pairs of the analysis's data sets, by their index among them) | text |
    # variable (a data set of the table, by its index: a Multiple-variables table's variable) |
    # constraints ({parameter: [type, value]} of the chosen equation) | params (some of its parameters)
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
_SURVIVAL = [_level("calc.ciLevel"), *_checks(
    "calc", "", ("logrankTest", "Log-rank (Mantel-Cox) test"),
    ("logrankTestForTrend", "Log-rank test for trend (three or more curves)"),
    ("twoGroupsGehanBreslowWilcoxonTest", "Gehan-Breslow-Wilcoxon test of two curves"),
    ("gehanBreslowWilcoxonTest", "Gehan-Breslow-Wilcoxon test of three or more curves"))]
_FIT = [
    Field("constraints", "Constraints", "constraints", tab="Constraints"),
    Field("reps", "Replicates", "choice", [("INDIVIDUAL", "Each replicate is a point"),
                                           ("AVERAGE", "Only the mean of each row")], None, "data.handleReplicatesAs", CURVE),
    Field("robust", "Fitting method", "choice", [("LS", "Least squares"), ("ROBUST", "Robust (no P values or intervals)")],
          None, "method.fittingMethod", CURVE),
    Field("outliers", "Outliers", "choice", [("DO_NOT_HANDLE", "Keep every point"),
                                             ("ELIMINATE", "Find and leave out outliers (ROUT)")],
          None, "method.outliers.method", CURVE, ("robust", ("LS",))),
    Field("rout_q", "ROUT: Q (%)", "float", path="method.outliers.q", tab=CURVE, when=("outliers", ("ELIMINATE",)),
          range=(0.0001, 99.9999)),
    Field("ci", "Confidence intervals", "choice", CI_KIND, None, "confidence.ciMethod", CURVE),
    Field("cmp", "Question", "choice", [
        ("NO_COMPARISON", "No comparison"),
        ("SHARED_PARAMETERS", "Do the chosen parameters differ between the data sets?"),
        ("CONSTRAINED_PARAMETER", "Does the chosen parameter differ from a value?"),
        ("TWO_MODLES", "Which of two equations fits better?")], "NO_COMPARISON", tab="Compare"),
    Field("cmp_params", "Parameters", "params", tab="Compare", when=("cmp", ("SHARED_PARAMETERS", "CONSTRAINED_PARAMETER"))),
    Field("cmp_value", "Hypothetical value", "float", default=0.0, tab="Compare", when=("cmp", ("CONSTRAINED_PARAMETER",))),
    Field("cmp_equation", "Second equation", "choice", EQ.LABELS, "log_3p", tab="Compare", when=("cmp", ("TWO_MODLES",))),
    Field("cmp_method", "Method", "choice", [("STAT_TEST", "Extra sum-of-squares F test"),
                                            ("AIC_TEST", "Akaike's information criterion (AICc)")], None,
          "modelComparison.method", "Compare", ("cmp", ("SHARED_PARAMETERS", "CONSTRAINED_PARAMETER", "TWO_MODLES"))),
]
_MODEL_CI = [_level("confidence.confidenceLevel"), Field("ci", "Confidence intervals", "choice", CI_KIND, None, "confidence.ciMethod")]

EXTRA: dict[str, list[Field]] = {
    "column_stats": [_level("options.percentileLevel", "Percentiles reported: level (%)", key="percentile")],
    "mv_desc": [_level("options.percentileLevel", "Percentiles reported: level (%)", key="percentile"),
                Field("geometric", "Also the geometric mean", "bool", path="calc.geometricMean")],
    "row_stats": [Field("percentile", "Percentiles: level (%)", "float", path="options.percentileLevel",
                        when=("stat", ("MEDIAN_WITH_PERCENTILES",)), range=(50, 99.99))],
    "t_test": _T,
    "mv_t": _T,
    "one_way": [
        Field("sphericity", _SPHERE.label, "bool", path=_SPHERE.path, when=("design", ("REPEATED_MEASURES_ANOVA",))),
        _FDR_Q, _swap("postTests.pairwiseTests.options.swapDirection", False,
                      ("compare", ("ALL_VS_ALL", "CONTROL_VS_ALL", "SELECTED_VS_SELECTED")), COMPARE_TAB)],
    "two_way": [
        Field("sphericity", _SPHERE.label, "bool", path=_SPHERE.path, when=("design", (
            "REPEATED_MEASURES_BY_ROWS", "REPEATED_MEASURES_BY_COLS", "REPEATED_MEASURES_BY_BOTH_FACTORS"))),
        Field("against", "Within each family", "choice", [("ALL_VS_ALL", "Compare every mean with every other"),
                                                          ("CONTROL_VS_ALL", "Compare each mean with a control")],
              "ALL_VS_ALL", "postTests.pairwiseTests.pairwiseDesign.type", COMPARE_TAB),
        Field("control", "Control column", "control", default=0, tab=COMPARE_TAB, when=("against", ("CONTROL_VS_ALL",))),
        Field("control_row", "Control row", "row", default=0, tab=COMPARE_TAB, when=("against", ("CONTROL_VS_ALL",))),
        _FDR_Q, _swap("postTests.pairwiseTests.options.swapDirection", False, tab=COMPARE_TAB)],
    "multiple_t": [
        Field("stat_test", "Correction", "choice", [("HOLM_SIDAK", "Holm-Šídák"), ("BONFERRONI_SIDAK", "Šídák"),
                                                    ("BONFERRONI_DUNN", "Bonferroni-Dunn")], "HOLM_SIDAK",
              "multipleComparisons.statistical.test", when=("correction", ("STATISTICAL",))),
        Field("alpha", "Significance level (alpha)", "float", path="multipleComparisons.statistical.options.significanceLevel",
              when=("correction", ("STATISTICAL",))),
        Field("fdr_test", "False discovery rate method", "choice", [
            ("BENJAMINI_KRIEGER_YEKUTIELI", "Two-stage step-up (Benjamini, Krieger, Yekutieli)"),
            ("BENJAMINI_HOCHBERG", "Benjamini and Hochberg"), ("BENJAMINI_YEKUTIELI", "Benjamini and Yekutieli")],
              "BENJAMINI_KRIEGER_YEKUTIELI", "multipleComparisons.fdr.test", when=("correction", ("FDR",))),
        Field("q", "False discovery rate Q (%)", "float", default=1.0, path="multipleComparisons.fdr.options.discoveryLevel",
              when=("correction", ("FDR",)), range=(0.0001, 99.9999)),
        Field("raw_alpha", "Significance level, no correction", "float", path="multipleComparisons.noCorrection.options.significanceLevel",
              when=("correction", ("NO_CORRECTION",)), range=(0.0001, 0.5)),
        _swap("options.swapDirection", False)],
    "one_sample": [Field("pratt", "Wilcoxon: values equal to the hypothetical one", "choice",
                         [(True, "Counted in the ranks (Pratt's method)"), (False, "Left out (Wilcoxon's method)")], None,
                         "calc.usePrattMethod", when=("design", ("WILCOXON_SIGNED_RANK_TEST",)))],
    "normality": [Field("lognormal", "Also test for a lognormal distribution", "bool", path="calc.testforLognormality"),
                  Field("likelihood", "Compare the likelihood of normal and lognormal", "bool",
                        path="calc.testRelativeLikelihood")],
    "frequency": [Field("centers", "Choose the first and last bin centers", "bool", default=False),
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
        Field("x_at", "Report X where Y =", "float", path="calc.xCI.y", tab=REPORT),
        Field("y_at", "Report Y where X =", "float", path="calc.yCI.x", tab=REPORT)],
    "nonlinear": _FIT,
    "mv_nonlinear": _FIT,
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
    "mv_linear": [*_MODEL_CI, *_checks(
        "diagnostics", REPORT, ("parSignificanceTest", "t test of each parameter"),
        ("parCorrelation", "Correlation of the parameters"), ("parMulticollinearity", "Multicollinearity (VIF)"),
        ("normalityTestDP", "Residuals: D'Agostino-Pearson"), ("normalityTestAD", "Residuals: Anderson-Darling"),
        ("normalityTestSW", "Residuals: Shapiro-Wilk"), ("normalityTestKS", "Residuals: Kolmogorov-Smirnov"))],
    "mv_logistic": [*_MODEL_CI, Field("cutoff", "Classification cutoff", "float", path="diagnostics.classificationCutoff",
                                      range=(0.0001, 0.9999)), *_checks(
        "diagnostics", REPORT, ("oddsRatio", "Odds ratios"), ("parSignificanceTest", "Test of each parameter"),
        ("parMulticollinearity", "Multicollinearity (VIF)"), ("hlTest", "Hosmer-Lemeshow test"),
        ("likelihoodRatioTest", "Likelihood ratio test"), ("classificationTable", "Classification table"),
        ("roc", "ROC curve"))],
    "cox": [Field("ties", "Tied event times", "choice", [("EFRON", "Efron"), ("BRESLOW", "Breslow")], None, "model.tiesMethod"),
            *_MODEL_CI, *_checks(
        "diagnostics", REPORT, ("hazardRatio", "Hazard ratios"), ("parSignificanceTest", "Test of each parameter"),
        ("parMulticollinearity", "Multicollinearity (VIF)"), ("logLikelihood", "Log-likelihood"),
        ("neg2logLikelihood", "-2 log-likelihood"), ("pseudoR2", "Pseudo R squared"), ("aic", "AIC"),
        ("likelihoodRatioTest", "Likelihood ratio test"), ("waldTest", "Wald test"), ("scoreTest", "Score (log-rank) test"),
        ("harrellC", "Harrell's C"))],
    "pca": [Field("threshold", "Eigenvalue threshold", "float", path="calc.eigenvalueThreshold",
                  when=("method", ("EIGENVALUE_ABOVE_THRESHOLD",)), range=(0, 1e6)),
            Field("explained", "Variance to explain (%)", "float", path="calc.explainedVariance",
                  when=("method", ("TOTAL_EXPLAINED_VARIANCE",)), range=(0.01, 100)),
            Field("percentile", "Parallel analysis: percentile (%)", "float", path="calc.parallelAnalysis.percentileLevel",
                  when=("method", ("PARALLEL_ANALYSIS",)), range=(50, 99.99)),
            Field("scale", "Transform first", "choice", [("STANDARDIZE_DATA", "Standardize each variable"),
                                                         ("CENTER_DATA", "Center each variable")], None, "calc.transform")],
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
    "nway": [Field("post", "Compare the levels of one factor with a control level", "bool", default=False, tab=COMPARE_TAB),
             Field("factor", "Factor", "variable", tab=COMPARE_TAB, when=("post", (True,))),
             Field("level", "Control level (blank: the first)", "text", default="", tab=COMPARE_TAB, when=("post", (True,))),
             Field("test", "Method", "choice", [("DUNNET", "Dunnett"), ("BONFERRONI_SIDAK", "Šídák"),
                                                ("HOLM_SIDAK", "Holm-Šídák")], "DUNNET", tab=COMPARE_TAB, when=("post", (True,))),
             Field("alpha", "Significance level (alpha)", "float", default=0.05, tab=COMPARE_TAB, when=("post", (True,)))],
    "survival": _SURVIVAL,
    "mv_survival": _SURVIVAL,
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
def write(key: str, fs: list[Field], c: dict, v: dict, levels) -> None:
    """The chosen values in the parameters `c`; levels(i): the levels of variable i."""
    for f in fs:
        if f.path and v.get(f.key) is not None:
            x = v[f.key]
            put(c, f.path, int(x) if f.kind == "int" else float(x) if f.kind == "float" else x)
    if key == "two_way" and v["against"] == "CONTROL_VS_ALL":
        md = v["compare"]
        columns = md in ("COMPARE_COLUMNS", "COMPARE_CELLS") or md.startswith("COMPARE_CELLS_BY_COLUMNS")
        rows = md in ("COMPARE_ROWS", "COMPARE_CELLS") or md.startswith("COMPARE_CELLS_BY_ROWS")
        put(c, "postTests.pairwiseTests.pairwiseDesign.controlID",
            {**({"col": {"idx": int(v.get("control") or 0)}} if columns else {}),
             **({"row": {"idx": int(v.get("control_row") or 0)}} if rows else {})})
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
    elif key == "nway" and v["post"]:
        f = v["factor"]
        if f is None:  # not chosen: the first factor
            f = c["model"]["predictor"]["variables"][0]["id"]["col"]["idx"]
        _control_level(c, {**v, "factor": f}, levels(f))
    elif key == "nonlinear":
        _models(c, v)


def _control_level(c: dict, v: dict, levels: list[str]) -> None:
    level = str(v["level"] or "").strip() or (levels[0] if levels else "")
    if levels and level not in levels:
        raise ValueError(f"control level: {level!r} is not one of the factor's levels ({', '.join(levels)})")

    def mc(test: str) -> dict:
        return {"type": "STATISTICAL", "statistical": {"test": test, "report": {"adjustedPValues": True},
                                                       "options": {"significanceLevel": float(v["alpha"])}},
                "fdr": {"test": "BENJAMINI_KRIEGER_YEKUTIELI", "options": {"discoveryLevel": 1.0}},
                "noCorrection": {"options": {"significanceLevel": 0.05}}}
    f = int(v["factor"])
    control = {"var": {"response": {"idx": -3}, "factorList": [{"var": {"idx": f}, "value": level}]}}
    c["postTests"] = {"type": "PAIRWISE_TESTS", "pairwiseTests": {
        "design": "CONTROL_VS_ALL", "allVsAll": {"multipleComparisons": mc("TUKEY")},
        "ctrlVsAll": {"controlID": control, "multipleComparisons": mc(v["test"])},
        "selVsSel": {"selectedPairIDList": [], "multipleComparisons": mc("HOLM_SIDAK")},
        "graph": {"differences": False, "confidenceIntervals": True}, "options": {"swapDirection": False}},
        "betweenFactorList": [], "withinFactorList": [], "withinAsSingleFamily": False}


def _stored(names, chosen: dict) -> dict:
    return {n: {"type": t, "value": "undefined" if t == "SHARE" else float(x or 0)}
            for n, (t, x) in chosen.items() if n in names}


def _models(c: dict, v: dict) -> None:
    """The constraints of the fit, and the second model it is compared with."""
    m = c["model"]
    names = m["equation"]["parameters"]
    if v.get("constraints") is not None:
        m["constraints"] = _stored(names, v["constraints"])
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
def read(key: str, fs: list[Field], c: dict) -> dict[str, Any]:
    """The values the parameters `c` hold for these fields."""
    out: dict[str, Any] = {}
    for f in fs:
        if f.path:
            x = get(c, f.path)
            if x is not None and (f.kind not in ("float", "int") or (isinstance(x, int | float) and not isinstance(x, bool))):
                out[f.key] = x
    if key == "two_way":
        ctl = get(c, "postTests.pairwiseTests.pairwiseDesign.controlID") or {}
        out.update(control=(ctl.get("col") or {}).get("idx", 0), control_row=(ctl.get("row") or {}).get("idx", 0))
    elif key == "frequency":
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
        pw = get(c, "postTests.pairwiseTests") or {}
        fl = get(pw, "ctrlVsAll.controlID.var.factorList") or []
        if get(c, "postTests.type") == "PAIRWISE_TESTS" and pw.get("design") == "CONTROL_VS_ALL" and len(fl) == 1:
            st = get(pw, "ctrlVsAll.multipleComparisons.statistical") or {}
            out.update(post=True, factor=(fl[0].get("var") or {}).get("idx"), level=str(fl[0].get("value", "")),
                       test=st.get("test", "DUNNET"), alpha=get(st, "options.significanceLevel", 0.05))
    elif key in ("nonlinear", "mv_nonlinear"):
        out["constraints"] = {n: [x["type"], x["value"] if isinstance(x.get("value"), int | float) else 0.0]
                              for n, x in (get(c, "model.constraints") or {}).items() if isinstance(x, dict) and "type" in x}
        default = {n: [x["type"], x["value"]] for n, x in (get(c, "model.equation.defaultConstraints") or {}).items()}
        if out["constraints"] == default:
            out["constraints"] = None  # the equation's own
        mc = c.get("modelComparison") or {}
        opt = mc.get("options") or {}
        out["cmp"] = mc.get("type", "NO_COMPARISON")
        if mc.get("type") == "SHARED_PARAMETERS":
            out["cmp_params"] = list(opt.get("sharedParameters") or [])
        elif mc.get("type") == "CONSTRAINED_PARAMETER":
            out["cmp_params"] = [opt.get("parameterName", "")]
            out["cmp_value"] = opt.get("hypoteticalValue", 0.0)
        elif mc.get("type") == "TWO_MODLES":
            out["cmp_equation"] = EQ.known(get(mc, "modelToCompare.equation") or {}) or "log_3p"
    return out
