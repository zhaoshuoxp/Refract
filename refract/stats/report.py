"""Results laid out for reading: the `content` of a results.json (Prism's or
ours, the same vocabulary) turned into pages of labelled rows and tables,
with numbers and P values formatted by the analysis's output settings.

The layout is generic, driven by the shape of the results, so any analysis
class gets a readable page:
  * a P value block ({"value", "level", "isSignificant"}) becomes the P value,
    its summary (stars) and whether it is significant;
  * a confidence interval ({"lower", "upper", "level"}) becomes "a to b";
  * entries keyed by internal ids show their data set's title;
  * data sets side by side (descriptive statistics, per-data-set tests and
    fits) become a table with one column per data set;
  * sources of an ANOVA table, multiple comparisons and per-row tests become
    tables with one row each.
Labels are our own wording, built from the result keys.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

from .fit_report import Name, arrange

# ---------------------------------------------------------------- formatting


@dataclass
class Style:
    digits: int = 4  # significant digits of numbers
    p_style: str = "P_VALUE_STYLE_GP"
    p_digits: int = 6  # P_VALUE_STYLE_FULL: significant digits

    @classmethod
    def of(cls, params: dict | None) -> Style:
        """The output settings of an analysis's parameters (their content, or the parameters holding it)."""
        if isinstance(params, dict) and isinstance(params.get("content"), dict):
            params = params["content"]
        out = (params or {}).get("output", {}) or {}
        ps = out.get("pValueStyle", {}) or {}
        return cls(int(out.get("significantDigitCount", 4) or 4), ps.get("type", "P_VALUE_STYLE_GP"),
                   int(ps.get("decimalDigitCount", 6) or 6))


COUNTISH = ("Count", "Analyzed", "Skipped", "Values", "Replicates", "count")
INT_KEYS = {"n", "n1", "n2", "df", "dfNumerator", "dfDenominator", "count", "levelCount", "pointCount",
            "matchedCount", "missingCount", "comparisonCount", "significantCount", "rank", "rowsTotal", "parTotal", "tiesCount",
            "eventsCount", "censoredCount"}


def number(v: Any, s: Style, key: str = "") -> str:
    if isinstance(v, bool):
        return "Yes" if v else "No"
    if isinstance(v, str):
        return SPECIAL.get(v, v)
    if not isinstance(v, int | float):
        return str(v)
    v = float(v)
    if not math.isfinite(v):
        return "Infinity" if v > 0 else "-Infinity" if v < 0 else "Undefined"
    if (key in INT_KEYS or key.endswith(COUNTISH) or re.fullmatch(r"n\d?", key)) and v.is_integer() and abs(v) < 1e15:
        return str(int(v))
    if v == 0:
        return "0"
    a = abs(v)
    if 10 ** s.digits <= a < 1e9:
        return f"{v:.0f}"
    if a < 1e-4 or a >= 1e9:
        return f"{v:.{s.digits - 1}e}"
    return f"{v:#.{s.digits}g}".rstrip(".")


def p_text(p: float, s: Style) -> str:
    if not isinstance(p, int | float) or not math.isfinite(p):
        return number(p, s)
    st = s.p_style
    if st == "P_VALUE_STYLE_APA":
        return "<.001" if p < 0.001 else f"{p:.3f}".lstrip("0")
    if st == "P_VALUE_STYLE_NEJM":
        return "<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}"
    if st == "P_VALUE_STYLE_FULL":
        return f"{p:.{s.p_digits}g}" if p >= 1e-15 else "<1e-15"
    if p < 0.0001:
        return "<0.0001"
    if p > 0.9999:
        return ">0.9999"
    return f"{p:.4f}"


# styles whose summary goes to **** (P < 0.0001). APA and NEJM end at <0.001 and ***; full precision
# has **** as well (a comparison of P = 1.8e-6 in a Prism 11 file of that style; E-marks)
FOUR_STARS = {"P_VALUE_STYLE_GP", "P_VALUE_STYLE_FULL"}


def stars(p: float, s: Style) -> str:
    if not isinstance(p, int | float) or not math.isfinite(p):
        return ""
    cuts = (0.0001, 0.001, 0.01, 0.05) if s.p_style in FOUR_STARS else (None, 0.001, 0.01, 0.05)
    marks = ("****", "***", "**", "*")
    for c, m in zip(cuts, marks, strict=True):
        if c is not None and p < c:
            return m
    return "ns"


# a test's status saying it was not computed: whatever P value it carries is none
NOT_COMPUTED = {"UNKNOWN", "TOO_FEW_POINTS", "NOT_ENOUGH_DATA", "INTERRUPTED", "NOT_ESTIMABLE", "UNAVAILABLE",
                "NOT_APPLICABLE", "CORRECTION_NOT_APPLICABLE", "POSTTEST_NOT_APPLICABLE"}


def not_computed(status) -> bool:
    """A status of a test that was not computed (INVALID..., too few points, not estimable...). Not
    every status other than VALID is one: Prism tests a pair of constant non-zero differences
    (SD_ZERO) with P = 0, significant (E-audit4)."""
    return isinstance(status, str) and (status.startswith("INVALID") or status in NOT_COMPUTED)


def significance(block, status=None) -> bool | None:
    """Whether a P (or q) value block is significant, as the analysis decided it (its isSignificant,
    or a q value's isDiscovery): the one source for the report, graph stars and brackets and exports,
    so none of them decides from the number. None: no valid P - the test's status says it was not
    computed (an unavailable comparison), the value is not a probability, or the block carries no
    decision."""
    if not_computed(status):
        return None
    if not isinstance(block, dict):
        return None
    p = block.get("value")
    if isinstance(p, bool) or not isinstance(p, int | float) or not math.isfinite(p) or not 0 <= p <= 1:
        return None
    flag = block.get("isSignificant", block.get("isDiscovery"))
    return flag if isinstance(flag, bool) else None


def summary(block, s: Style, status=None) -> str:
    """A P value's summary (ns, *, **, ***, ****) from the analysis's decision: "ns" when it is not
    significant whatever the number, at least one star when it is (a P equal to the threshold that the
    analysis counts as significant), the number deciding only how many; "" without a valid P."""
    sig = significance(block, status)
    if sig is None:
        return ""
    if not sig:
        return "ns"
    mark = stars(block["value"], s)
    return "*" if mark == "ns" else mark


# -------------------------------------------------------------------- labels
LABELS = {
    "n": "Number of values", "n1": "Number of values, first", "n2": "Number of values, second",
    "mean": "Mean", "mean1": "Mean of first", "mean2": "Mean of second", "sd": "SD", "meanSE": "SEM",
    "sem": "SEM", "meanCI": "CI of mean", "median": "Median", "medianCI": "CI of median",
    "minimum": "Minimum", "maximum": "Maximum", "range": "Range", "firstQuartile": "25% percentile",
    "thirdQuartile": "75% percentile", "sum": "Sum", "cv": "Coefficient of variation",
    "coefficientOfVariation": "Coefficient of variation", "skewness": "Skewness", "kurtosis": "Kurtosis",
    "geometricMean": "Geometric mean", "geometricSD": "Geometric SD factor", "harmonicMean": "Harmonic mean",
    "quadraticMean": "Quadratic mean", "lowerPercentile": "Lower percentile", "upperPercentile": "Upper percentile",
    "t": "t", "df": "df", "f": "F", "q": "q", "u": "Mann-Whitney U", "w": "W", "D": "D", "statistic": "Statistic",
    "dfNumerator": "DFn", "dfDenominator": "DFd", "chiSquared": "Chi-square", "z": "z",
    "ss": "SS", "ms": "MS", "r2": "R squared", "rSquared": "R squared", "r": "r",
    "difference": "Difference", "stdErrorOfDifference": "SE of difference",
    "confidenceIntervalOfDifference": "CI of difference", "meansDifference": "Mean difference",
    "meansDifferenceSE": "SE of difference", "meansDifferenceCI": "CI of difference",
    "colFactor": "Between columns", "rowFactor": "Between rows", "interaction": "Interaction",
    "residual": "Residual", "total": "Total", "subjects": "Subjects (matching)",
    "dataSummary": "Data summary", "levelCount": "Number of groups", "pointCount": "Number of values (total)",
    "matchedCount": "Number of subjects", "missingCount": "Number of missing values",
    "comparisonCount": "Number of comparisons", "significantCount": "Number significant",
    "method": "Method", "equation": "Equation", "goodnessOfFit": "Goodness of fit",
    "syx": "Sy.x", "rmse": "RMSE", "adjR2": "Adjusted R squared", "sumOfSquares": "Sum of squares",
    "parameters": "Best-fit values", "estimate": "Value", "stdError": "SE", "ci": "CI",
    "pValue": "P value", "pValueAdjusted": "Adjusted P value", "pValueExact": "Exact P value",
    "pValueIndividual": "Individual P value", "pValueOneTailed": "P value (one-tailed)",
    "descriptiveStatistics": "Descriptive statistics", "multipleComparisons": "Multiple comparisons",
    "anovaTable": "ANOVA table", "fixedEffects": "Fixed effects", "randomEffects": "Random effects",
    "curveComparison": "Comparison of survival curves", "medianSurvival": "Median survival",
    "ratios": "Hazard ratios", "ratio": "Ratio", "ratioReciprocal": "Reciprocal ratio",
    "ggEpsilon": "Geisser-Greenhouse epsilon", "factorNames": "Factor names", "warning": "Warnings",
    "xIntercept": "X intercept", "yIntercept": "Y intercept", "slope": "Slope",
    "sample1": "First", "sample2": "Second", "rankMeansDifference": "Difference of mean ranks",
    "meanRanks": "Mean rank", "sumOfRanks": "Sum of ranks", "rankSumsDifference": "Difference of mean ranks",
    "missing": "Missing values", "hypotheticalValue": "Hypothetical value", "discrepancy": "Discrepancy",
    "rowFactorVsColFactor": "Interaction", "colCount": "Number of columns", "rowCount": "Number of rows",
    "isBalancedDesign": "Balanced design", "nnt": "Number needed to treat", "dAgostinoPearsonTest":
    "D'Agostino-Pearson omnibus test", "coeffOfVariation": "Coefficient of variation", "qcLines": "Quality-control lines",
    "valueCount": "Number of values", "blankRowCount": "Blank rows", "eventCount": "Events",
    "censoredCount": "Censored", "impossibleDataRowCount": "Rows with impossible data",
    "xValuesAnalyzed": "X values analyzed", "yValuesAnalyzed": "Y values analyzed",
    "yValuesSkipped": "Y values skipped", "pointsAnalyzed": "Points analyzed", "pointsSkipped": "Points skipped",
    "negLog10Value": "-log10 of it", "negLog2Value": "-log2 of it",
    "r2Weighted": "Weighted R squared", "adjR2Weighted": "Weighted adjusted R squared",
    "ssWeighted": "Weighted sum of squares", "pseudoR2": "Pseudo R squared", "rsdr": "Robust SD of the residuals (RSDR)",
    "pointsAboveCount": "Points above the curve",
    "pointsBelowCount": "Points below the curve", "runsCount": "Runs",
    "homoscedasticityTest": "Test for homoscedasticity", "sdReplicates": "SD of the replicates",
    "sdLackOfFit": "SD lack of fit", "se": "SE",
    "lfv": "Sum of squares", "isDiscovery": "Discovery?", "qValue": "q value", "ciMethod": "CI method",
    "allTestsPassed": "Passed all tests?", "variation": "% of total variation",
    "differenceBetweenColMeans": "Difference between column means",
    "differenceBetweenRowMeans": "Difference between row means", "means": "Means", "rows": "Rows", "cols": "Columns", "cells": "Cells",
    # three-way ANOVA (Prism's factor names)
    "colABCDFactor": "(AB vs CD)", "colACBDFactor": "(AC vs BD)", "rowFactorVsColABCDFactor": "Row factor x (AB vs CD)",
    "rowFactorVsColACBDFactor": "Row factor x (AC vs BD)", "colABCDFactorVsColACBDFactor": "(AB vs CD) x (AC vs BD)",
    "rowFactorVsColABCDFactorVsColACBDFactor": "Row factor x (AB vs CD) x (AC vs BD)",
    "colsABCD": "(AB vs CD)", "colsACBD": "(AC vs BD)", "colsABCDRows": "(AB vs CD) by row",
    "colsACBDRows": "(AC vs BD) by row", "colsABCDColsACBD": "(AB vs CD) by (AC vs BD)",
    "ordinaryAnovaModel": "ANOVA",
    # clustering
    "models": "Models", "iterationCount": "Iterations", "wcss": "WCSS (within-cluster sum of squares)",
    "percentOfTotalVariation": "% of total variation within clusters",
    "percentOfExplainedVariation": "% of variation explained", "silhouetteScore": "Silhouette score",
    "gap": "Gap statistic", "logWObserved": "log(W) observed", "logWExpected": "log(W) expected",
    "calinskiHarabasz": "Calinski-Harabasz", "daviesBouldin": "Davies-Bouldin", "cIndex": "C index",
    "ratkowsky": "Ratkowsky", "ballHall": "Ball-Hall", "gamma": "Gamma", "gplus": "G plus", "tau": "Tau",
    "dunn": "Dunn", "ptbiserial": "Point-biserial", "hartigan": "Hartigan", "mcclain": "McClain-Rao",
    "frey": "Frey", "krzanowskiLai": "Krzanowski-Lai", "optimalClustering": "Optimal number of clusters",
    "optimalClusterCount": "Number of clusters (most indices)", "clusterCount": "Number of clusters",
    "metrics": "By index", "copheneticCorrelation": "Cophenetic correlation", "clusters": "Clusters",
    "variablesCount": "Number of variables", "rowsTotal": "Rows in table", "rowsSkipped": "Rows skipped (missing data)",
    "rowsAnalyzed": "Rows analyzed", "columnsSkipped": "Variables skipped", "columnsAnalyzed": "Variables analyzed",
    # logistic regression: which outcome level the model predicts (text outcomes are coded by first appearance)
    "outcome0Label": "Outcome 0 (reference) level", "outcome1Label": "Outcome 1 (event, modelled) level",
    "outcome0Count": "Outcome 0 (reference) count", "outcome1Count": "Outcome 1 (event) count",
    "meanOfLogRatios": "Mean of log10 ratios",
    # ANOVA: comparisons, residuals, models compared (E-anova-posttests)
    "familyCount": "Number of families", "comparisonPerFamilyCount": "Comparisons per family", "treatmentCount": "Number of groups",
    "normalityTests": "Normality of the residuals", "spearmanTestForHetroscedasticity":
    "Spread of the residuals against the predicted value (Spearman)", "pValueKind": "Kind of P value",
    "modelsComparisonAIC": "One mean for all groups, or one for each? (AICc)", "aic": "AICc", "AICc": "AICc",
    "aicDifference": "Difference in AICc", "probability": "Probability it is correct",
    "probabilitiesRatio": "Ratio of the probabilities", "preferredModelName": "Preferred model",
    "linearTrend": "Test for linear trend", "slopeSE": "SE of slope", "r2Alerting": "R squared (alerting)",
    "r2effectSize": "R squared (effect size)", "K2": "K2", "A2": "A2", "matchedFactorVsColABCDFactor": "Matched factor vs (AB vs CD)",
    "matchedFactorVsColACBDFactor": "Matched factor vs (AC vs BD)",
    "ordinaryModel": "ANOVA", "remlModel": "Mixed model (REML)", "partialEta2": "Partial eta squared", "CohenF": "Cohen's f",
    "chiSquareTestYatesCorrection": "Chi-square test with Yates' correction", "chiSquareTestForTrend": "Chi-square test for trend",
    # multiple regression
    "parTotal": "Parameters", "casesParRatio": "Rows per parameter", "tiesCount": "Tied events", "eventsCount": "Events",
    "censoredEventsRatio": "Censored / events", "censoredObservationsRatio": "Censored / rows analyzed",
    "eventsParRatio": "Events per parameter", "observationsParRatio": "Rows per parameter",
    "observations0ParRatio": "Rows of outcome 0 per parameter", "observations1ParRatio": "Rows of outcome 1 per parameter",
}
NAMES = {"tukey": "Tukey", "dunnett": "Dunnett", "dunnet": "Dunnett", "welch": "Welch", "brown": "Brown",
         "forsythe": "Forsythe", "bartlett": "Bartlett", "mann": "Mann", "whitney": "Whitney",
         "wilcoxon": "Wilcoxon", "kolmogorov": "Kolmogorov", "smirnov": "Smirnov", "fisher": "Fisher",
         "pearson": "Pearson", "spearman": "Spearman", "gehan": "Gehan", "breslow": "Breslow",
         "mantel": "Mantel", "cox": "Cox", "haenszel": "Haenszel", "kruskal": "Kruskal", "wallis": "Wallis",
         "friedman": "Friedman", "dunn": "Dunn", "shapiro": "Shapiro", "shapro": "Shapiro", "wilks": "Wilk",
         "wilk": "Wilk", "anderson": "Anderson", "darling": "Darling", "agostino": "D'Agostino",
         "geisser": "Geisser", "greenhouse": "Greenhouse", "holm": "Holm", "sidak": "Šídák",
         "bonferroni": "Bonferroni", "kaplan": "Kaplan", "meier": "Meier", "newman": "Newman",
         "keuls": "Keuls", "games": "Games", "howell": "Howell", "tamhane": "Tamhane", "yates": "Yates",
         "koopman": "Koopman", "logrank": "Log-rank", "huber": "Huber", "lowess": "Lowess",
         "hodges": "Hodges", "lehmann": "Lehmann", "anova": "ANOVA", "reml": "REML", "glm": "GLM", "ci": "CI", "sd": "SD", "se": "SE", "sem": "SEM",
         "auc": "AUC", "roc": "ROC", "fdr": "FDR", "lsd": "LSD", "aicc": "AICc", "x": "X", "y": "Y"}
JOIN = [("Mann Whitney", "Mann-Whitney"), ("Brown Forsythe", "Brown-Forsythe"),
        ("Kolmogorov Smirnov", "Kolmogorov-Smirnov"), ("Gehan Breslow Wilcoxon", "Gehan-Breslow-Wilcoxon"),
        ("Mantel Cox", "Mantel-Cox"), ("Mantel Haenszel", "Mantel-Haenszel"), ("Kruskal Wallis", "Kruskal-Wallis"),
        ("Shapiro Wilk", "Shapiro-Wilk"), ("Anderson Darling", "Anderson-Darling"), ("Holm Šídák", "Holm-Šídák"),
        ("Geisser Greenhouse", "Geisser-Greenhouse"), ("D'Agostino Pearson", "D'Agostino-Pearson"),
        ("Newman Keuls", "Newman-Keuls"), ("Games Howell", "Games-Howell"), ("Kaplan Meier", "Kaplan-Meier")]


def label(key: str) -> str:
    if isinstance(key, Name):
        return str(key)
    if key in LABELS:
        return LABELS[key]
    words = re.findall(r"[A-Z]{2,}(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|[A-Z]|\d+", key) or [key]
    out = []
    for w in words:
        lw = w.lower()
        out.append(NAMES.get(lw, w if (w.isupper() and len(w) > 1) else lw))
    if len(out) > 1 and out[-1] == "model":
        out = out[:-1]
    s = " ".join(out)
    for a, b in JOIN:
        s = s.replace(a, b)
    s = s.replace(" t test", " t test").replace(" test test", " test")
    return s[:1].upper() + s[1:]


SPECIAL = {"undefined": "Undefined", "+inf": "Infinity", "-inf": "-Infinity", "inf": "Infinity",
           "CONVERGED": "Converged"}


def enum_text(v: str) -> str:
    """UPPER_SNAKE enum values in words; CI method enums by the method's name."""
    if v in SPECIAL:
        return SPECIAL[v]
    if "_METHOD_" in v:
        words = v.split("_METHOD_", 1)[1].split("_")
        return " ".join(w.upper() if len(w) <= 2 else w.capitalize() for w in words)
    if re.fullmatch(r"[A-Z0-9_]+", v) and "_" in v:
        return label("".join(w.capitalize() if i else w.lower() for i, w in enumerate(v.split("_"))))
    return v


# -------------------------------------------------------------------- shapes
def is_p(v) -> bool:
    return isinstance(v, dict) and "value" in v and ("isSignificant" in v or "state" in v)


def is_ci(v) -> bool:
    return isinstance(v, dict) and "lower" in v and "upper" in v and len(set(v) - {"lower", "upper", "level"}) == 0


def is_entry(v) -> bool:
    if not (isinstance(v, dict) and "value" in v):
        return False
    i = v.get("id")
    return isinstance(i, dict) or (isinstance(i, list) and bool(i) and all(isinstance(x, dict) for x in i))


def entry_title(ident) -> str:
    if isinstance(ident, list):  # a pair, e.g. the groups of a hazard ratio
        return " / ".join(entry_title(x) for x in ident)
    if isinstance(ident.get("var"), dict):  # the levels of a multifactor ANOVA's factors
        return ":".join(str(e.get("value", "")) for e in ident["var"].get("factorList") or []) or "?"
    parts = []
    for k in ("row", "col", "model"):
        x = ident.get(k)
        if isinstance(x, dict):
            t = x.get("title") or x.get("name")
            if t is None and "idx" in x:
                t = f"{k.capitalize()} {x['idx'] + 1}" if x["idx"] >= 0 else "X"
            if t:
                parts.append(str(t))
    for k, x in ident.items():
        if k not in ("row", "col", "model") and isinstance(x, dict) and x.get("title"):
            parts.append(str(x["title"]))
    return " · ".join(parts) or "?"


def ci_text(v: dict, s: Style) -> str:
    return f"{number(v['lower'], s)} to {number(v['upper'], s)}"


def ci_label(key: str, v: dict) -> str:
    lv = v.get("level")
    base = label(key)
    for tail in (" confidence interval", " CI"):
        if base.endswith(tail) and base != tail.strip():
            stem = base[: -len(tail)]
            base = "CI of " + (stem[:1].lower() + stem[1:] if stem[:1].isupper() and stem[1:2].islower()
                               and re.split(r"[ -]", stem)[0].lower() not in NAMES else stem)
    for head in ("Confidence interval of ", "Confidence interval "):
        if base.startswith(head):
            base = "CI of " + base[len(head):]
    if isinstance(lv, int | float):
        # stored in percent, as a fraction, or (observed vs expected) as the alpha of the interval
        pct = lv if lv > 1 else 100 * (1 - lv if lv < 0.5 else lv)
        return f"{pct:g}% {base}" if base.startswith("CI") else f"{base} ({pct:g}% CI)"
    return base


# ---------------------------------------------------------------------- model
@dataclass
class Row:
    label: str
    cells: list[str]
    level: int = 0  # indent
    head: bool = False  # a section heading
    flag: str = ""  # "sig" for significant P values
    path: str = ""  # where it came from (aligns data sets side by side)


@dataclass
class Table:
    title: str
    columns: list[str]  # headers of the value columns (the label column has none)
    rows: list[Row] = field(default_factory=list)


@dataclass
class Page:
    name: str
    tables: list[Table] = field(default_factory=list)


SKIP = {"status", "$id", "@class", "id", "_errors", "factorNames",
        "points", "dendrogram", "clusteringDetails"}  # clustering: shown in its result tables


OK_STATUS = {"VALID", "REGULAR", "COMPLETED", "CALCULATED"}
STATUS_REASON = {  # a nested test's or fit's status string, as a reason a reader can act on
    "SD_ZERO": "Not calculated: the standard deviation is zero (the values do not vary)",
    "TOO_FEW_POINTS": "Not calculated: too few data points",
    "NOT_ENOUGH_DATA": "Not calculated: not enough data",
    "EQUAL_VALUES": "Not calculated: all values are equal",
    "CONSTANT": "Not calculated: the values are constant",
    "NON_POSITIVE_VALUES": "Not calculated: the values must all be positive",
    "INVALID_VALUES": "Not calculated: the data contain invalid values",
    "UNDEFINED_LOGNORMAL_MODEL": "Not calculated: a lognormal model needs positive values",
    "INVALID": "Not calculated",
    "INTERRUPTED": "Not calculated: the fit did not converge",
    "UNKNOWN": "Not calculated",
    # a family of comparisons with a pair that cannot be tested
    "INVALID_INDIVIDUAL_TTEST": "Some pairs cannot be tested; the correction of the others counts them too",
    "CORRECTION_NOT_APPLICABLE": "The P values cannot be corrected, as some pairs cannot be tested",
}


WARNING_REASON = {
    "POSTTEST_DISABLED": "There are no multiple comparisons: with this matching, these means have no single error to be "
                         "compared with. Compare the cell means within each row or within each data set instead",
    "Y_NOT_VALID_CODE": "Some rows have a code that is neither a death nor a censored subject: they are left out",
    "OVERLAPPING_VALUES": "Some Y values repeat at one X of one data set: Prism's table keeps one of them, this one keeps all",
}


def status_text(v: str) -> str:
    """A status string as text: the reason for a known one, else its words."""
    return STATUS_REASON.get(v, enum_text(v))


MAIN_P = {"pValue", "pValueAdjusted"}


def decides(key: str, v: dict) -> bool:
    """The P value of a test that decides: an uncorrected one where it is the only one (Fisher's LSD)."""
    return key in MAIN_P or key == "pValueIndividual" and not any(k in v for k in (*MAIN_P, "qValue"))


NOT_TESTED = "Not available"  # a comparison or test without a valid P value: no summary, never significant


def _p_rows(key: str, v: dict, s: Style, level: int, path: str = "", status=None) -> list[Row]:
    p = v.get("value")
    lv = v.get("level", 0.05)
    sig = significance(v, status)
    out = [Row(label(key), [p_text(p, s)], level, flag="sig" if sig else "", path=path)]
    if key in MAIN_P and isinstance(p, int | float):
        out.append(Row(f"{label(key)} summary", [summary(v, s, status)], level, path=path + "#stars"))
    if key in MAIN_P and ("isSignificant" in v or isinstance(p, int | float)):
        out.append(Row(f"Significant (alpha = {lv:g})?", [_yes_no(sig)], level, path=path + "#sig"))
    return out


def _yes_no(sig: bool | None) -> str:
    return NOT_TESTED if sig is None else "Yes" if sig else "No"


def _collapse(parent: str, v: dict) -> dict:
    """{"unpairedTTest": {...}} inside "unpairedTTestModel": one heading, not two."""
    out = {}
    for k, x in v.items():
        if isinstance(x, dict) and not is_p(x) and not is_ci(x) and not is_entry(x) and label(k) == parent:
            out.update(x)
        else:
            out[k] = x
    return out


def _combined(d: dict, s: Style) -> tuple[list[tuple[str, str, str]], set[str]]:
    """Statistics read together: F with its two df, t (or another statistic)
    with its df. -> [(key, label, text)], keys used."""
    out, used = [], set()
    def num(k: str) -> bool:
        return isinstance(d.get(k), int | float) and not isinstance(d.get(k), bool)

    for stat in ("f", "statistic", "w"):
        if num(stat) and num("dfNumerator") and num("dfDenominator"):
            dfs = f"{number(d['dfNumerator'], s, 'df')}, {number(d['dfDenominator'], s, 'df')}"
            out.append((stat, f"{label(stat)} (DFn, DFd)", f"{number(d[stat], s)} ({dfs})"))
            used |= {stat, "dfNumerator", "dfDenominator"}
            break
    if not used:
        for stat in ("t", "q"):
            if num(stat) and num("df"):
                out.append((stat, f"{label(stat)}, df", f"{label(stat)}={number(d[stat], s)}, df={number(d['df'], s, 'df')}"))
                used |= {stat, "df"}
                break
    return out, used


def _rows(d: dict, s: Style, level: int = 0, path: str = "") -> list[Row]:
    """Label/value rows of a results subtree (one value column)."""
    out: list[Row] = []
    combos, used = _combined(d, s)
    for k, v in d.items():
        here = f"{path}/{k}"
        if k in used:
            for ck, lab, txt in combos:
                if ck == k:
                    out.append(Row(lab, [txt], level, path=here))
            continue
        if k in SKIP:
            if k == "status" and isinstance(v, str) and v not in ("VALID", "COMPLETED"):
                out.append(Row("Note", [status_text(v)], level, path=here))
            continue
        if is_entry(v):
            name, v = entry_title(v["id"]), v["value"]
        else:
            name = label(k)
        if is_p(v):
            out += _p_rows(k, v, s, level, here, d.get("status"))
        elif is_ci(v):
            out.append(Row(ci_label(k, v), [ci_text(v, s)], level, path=here))
        elif isinstance(v, dict):
            sub = _rows(_collapse(name, v), s, level + 1, here)
            if sub:
                out.append(Row(name, [""], level, head=True, path=here))
                out += sub
        elif isinstance(v, list):
            if not v:
                continue
            if all(not isinstance(x, dict | list) for x in v):
                out.append(Row(name, [", ".join(enum_text(x) if isinstance(x, str) else number(x, s, k) for x in v)],
                               level, path=here))
            else:
                for i, x in enumerate(v):
                    if isinstance(x, dict):
                        sub = _rows(x, s, level + 1, f"{here}[{i}]")
                        if sub:
                            out.append(Row(f"{name} {i + 1}", [""], level, head=True, path=f"{here}[{i}]"))
                            out += sub
        elif isinstance(v, str):
            out.append(Row(name, [enum_text(v)], level, path=here))
        else:
            out.append(Row(name, [number(v, s, k)], level, path=here))
    return out


def _cells(v, s: Style, key: str = "") -> dict[str, str]:
    """Flat cells of one table row: {column label: text}."""
    out: dict[str, str] = {}
    if not isinstance(v, dict):
        return {"Value": number(v, s)} if v is not None else out
    combos, used = _combined(v, s)
    for k, x in v.items():
        if k in used:
            for ck, lab, txt in combos:
                if ck == k:
                    out[lab] = txt
            continue
        if k in SKIP:
            continue
        if is_entry(x):
            x = x["value"]
        if is_p(x):
            out[label(k)] = p_text(x.get("value"), s)
            if decides(k, v):
                out["Summary"] = summary(x, s, v.get("status"))
                out["Significant?"] = _yes_no(significance(x, v.get("status")))
        elif is_ci(x):
            out[ci_label(k, x)] = ci_text(x, s)
        elif isinstance(x, dict):
            for ck, cv in _cells(x, s).items():
                name = label(k) if ck in ("Value", "Statistic") else ck
                if k in ("sample1", "sample2"):
                    name = f"{ck} ({label(k).lower()})"
                out.setdefault(name, cv)
        elif isinstance(x, list):
            continue
        else:
            out[label(k)] = enum_text(x) if isinstance(x, str) else number(x, s, k)
    return out


def _reason(v) -> str:
    """Why a comparison or a term of an ANOVA has no result; "" when it has one."""
    if isinstance(v, dict) and any(k.startswith("pValue") and is_p(p) and isinstance(p["value"], int | float)
                                   for k, p in v.items()):
        return "All differences are equal: their standard deviation is zero" if v.get("status") == "SD_ZERO" else ""
    for x in (v, v.get("fTest")) if isinstance(v, dict) else ():
        if isinstance(x, dict) and isinstance(x.get("status"), str) and x["status"] not in OK_STATUS:
            return status_text(x["status"])
    return ""


def _row_table(title: str, rows: list[tuple[str, dict]], s: Style, reasons: bool = False) -> Table:
    """One row per item, the union of their cells as columns (first-seen order); reasons: and why one has none."""
    cells = [(name, {**_cells(v, s), **({"Note": why} if reasons and (why := _reason(v)) else {})}) for name, v in rows]
    cols: list[str] = []
    for _n, c in cells:
        cols += [k for k in c if k not in cols]
    if reasons and "Note" in cols:  # last, beside the empty cells it explains
        cols.append(cols.pop(cols.index("Note")))
    return Table(title, cols, [Row(n, [c.get(k, "") for k in cols]) for n, c in cells])


def _column_table(title: str, entries: list[tuple[str, dict]], s: Style) -> Table:
    """One column per data set; rows from the first data set's layout."""
    per = [(n, _rows(v, s)) for n, v in entries]
    order: list[str] = []
    first: dict[str, Row] = {}
    for _n, rows in per:
        for r in rows:
            if r.path not in first:
                first[r.path] = r
                order.append(r.path)
    t = Table(title, [n for n, _ in per])
    look = [{r.path: r.cells[0] for r in rows} for _n, rows in per]
    for p in order:
        r = first[p]
        t.rows.append(Row(r.label, ["" if r.head else m.get(p, "") for m in look], r.level, r.head, path=p))
    return t


def _entries(v) -> list[tuple[str, dict]] | None:
    """A dict whose values are all id entries -> [(title, value)]."""
    if isinstance(v, dict) and v and all(is_entry(x) for x in v.values()):
        return [(entry_title(x["id"]), x["value"]) for x in v.values()]
    return None


def _pairs(tests: dict) -> list[tuple[str, dict]]:
    """Multiple-comparison tests nested as {item i: {item j: test}} -> rows "i vs. j"."""
    out = []
    for e in tests.values():
        if not is_entry(e):
            continue
        if isinstance(e["id"], list):  # keyed by the pair itself (multifactor ANOVA)
            out.append((" vs. ".join(entry_title(q) for q in e["id"]), e["value"]))
            continue
        a = entry_title(e["id"])
        for f in (e["value"] or {}).values():
            if is_entry(f):
                out.append((f"{a} vs. {entry_title(f['id'])}", f["value"]))
    return out


def _sources(v) -> bool:
    """An ANOVA-style table: named sources, each a dict of statistics."""
    return isinstance(v, dict) and len(v) >= 2 and all(isinstance(x, dict) and not is_entry(x) and not is_p(x)
                                                        for k, x in v.items() if k not in SKIP)


TABLE_KEYS = {"anovaTable", "fixedEffects"}


# survival: Prism computes the hazard-ratio and median-ratio intervals with z = 1.96 whatever ciLevel
# (labelled with ciLevel) and the median survival interval at ciLevel (labelled 95); stats.survival
# reproduces both fields, the report states the level each interval really has
SURVIVAL_95_CI = {"logrankHazardRatioConfidenceInterval", "mantelHaenszelHazardRatioConfidenceInterval",
                  "medianSurvivalRatioConfidenceInterval"}


def _display(o, ci_level):
    """A copy of results with Prism's representational quirks restated for reading (stored fields stay
    untouched): interval levels as computed, and the mean log10 ratio Prism stores as the geometric mean
    of ratios when every ratio is equal (multiple ratio paired t tests) shown as the ratio itself."""
    if isinstance(o, list):
        return [_display(x, ci_level) for x in o]
    if not isinstance(o, dict):
        return o
    out = {k: _display(v, ci_level) for k, v in o.items()}
    for k in SURVIVAL_95_CI & set(out):
        if is_ci(out[k]):
            out[k] = {**out[k], "level": 95.0}
    if is_ci(out.get("medianSurvivalCI")) and isinstance(ci_level, int | float):
        out["medianSurvivalCI"] = {**out["medianSurvivalCI"], "level": float(ci_level)}
    table = out.get("anovaTable")
    if isinstance(table, dict) and isinstance(table.get("fixedEffects"), list):  # a multifactor ANOVA's list of terms
        terms = {Name(e.get("name", "")): {k: 100 * v if k == "variation" else v for k, v in e.items() if k != "name"}
                 for e in table["fixedEffects"]}  # (stored as a fraction)
        if "residuals" not in table:  # a mixed model: F tests only
            out = {("fixedEffects" if k == "anovaTable" else k): v for k, v in out.items()}
            out["fixedEffects"] = terms
        else:
            out["anovaTable"] = {**terms, **{k: table[n] for k, n in (("residual", "residuals"), ("total", "total")) if n in table}}
    if isinstance(out.get("randomEffects"), list):
        out["randomEffects"] = {Name(e.get("name", "")): {k: v for k, v in e.items() if k != "name"} for e in out["randomEffects"]}
    if isinstance(out.get("modelsComparisonAIC"), dict):
        out["modelsComparisonAIC"] = {k: {a: b for a, b in v.items() if a != "key"} if isinstance(v, dict) else v
                                      for k, v in out["modelsComparisonAIC"].items() if k not in ("isRun", "preferredModelKey")}
    rank = out.get("spearmanTestForHetroscedasticity")
    if isinstance(rank, dict) and "pValue" in rank:  # the P value once
        out["spearmanTestForHetroscedasticity"] = {
            **{k: v for k, v in rank.items() if k not in ("pValueExactOneTailed", "pValueApproximateOneTailed")},
            "pValueKind": "One-tailed, by the t approximation"}
    test, pairs = out.get("ratioPairedTTest"), out.get("ratioOfPairs")
    if isinstance(test, dict) and test.get("status") == "SD_ZERO" and isinstance(pairs, dict):
        g, m1, m2 = (pairs.get(k) for k in ("geometricMeanOfRatios", "meanOfLog1", "meanOfLog2"))
        if all(isinstance(v, int | float) and not isinstance(v, bool) for v in (g, m1, m2)) \
                and math.isclose(g, m1 - m2, rel_tol=1e-9, abs_tol=1e-12):
            rest = {k: v for k, v in pairs.items() if k != "geometricMeanOfRatios"}
            out["ratioOfPairs"] = {"geometricMeanOfRatios": 10.0 ** g, "meanOfLogRatios": g, **rest}
    return out


def _outcome_rows(content: dict) -> list[Row]:
    """Logistic regression of a text outcome: which level is the event (outcome 1), first on the summary."""
    ds = content.get("dataSummary")
    if not isinstance(ds, dict) or "outcome1Label" not in ds:
        return []
    return [Row("Event (outcome 1, modelled)", [str(ds["outcome1Label"])]),
            Row("Reference (outcome 0)", [str(ds.get("outcome0Label", ""))])]


ONE_TAILED = {"unpairedTTestModel", "welchTTestModel", "pairedTTestModel", "ratioPairedTTestModel", "mannWhitneyTestModel",
              "wilcoxonTestModel"}  # the two-sample tests that have a direction (Kolmogorov-Smirnov has none)


TABLE_TESTS = {"fisherExactTest", "chiSquareTest", "chiSquareTestYatesCorrection", "chiSquareTestForTrend"}


def _tails(content: dict, params: dict | None) -> str:
    """Whether the P value is one- or two-tailed, as computed ("": a result without that choice). A
    contingency table larger than 2 x 2 is two-tailed whatever was asked for."""
    tail = (((params or {}).get("options") or {}) if isinstance(params, dict) else {}).get("pValueTailType")
    if tail is None or not (ONE_TAILED | TABLE_TESTS) & set(content):
        return ""
    one = tail == "P_VALUE_ONE_TAILED"
    if one and TABLE_TESTS & set(content):
        size = content.get("dataSummary") or {}
        one = size.get("rowCount") == 2 and size.get("colCount") == 2
    return "One-tailed" if one else "Two-tailed"


def build(content: dict, params: dict | None = None, meta: list[tuple[str, str]] | None = None) -> list[Page]:
    """Pages for a results `content`. meta: rows put first on the summary
    (what was analysed)."""
    notes = [str(n) for n in content.get("_notes") or []]  # Refract's own notes on the results
    content = {k: v for k, v in content.items() if not str(k).startswith("_")}  # "_tables": shown on their own
    ci_level = ((params or {}).get("calc") or {}).get("ciLevel", 95.0) if params is not None else None
    content = arrange(_display(content, ci_level), params)
    s = Style.of(params)
    pages: list[Page] = []
    summary = Table("", ["Value"], [Row(k, [v]) for k, v in (meta or [])] + _outcome_rows(content)
                    + [Row("Note", [n]) for n in notes])
    extra: list[Page] = []
    from .report_models import split  # (it uses this module)

    fits, fit_pages, shown = split(content, params, s)
    clusters = "optimalClustering" in content  # k-means: its models are keyed by the number of clusters

    def visit(d: dict, level: int, into: Table, page_name: str | None = None) -> None:
        combos, used = _combined(d, s)
        for k, v in d.items():
            if k in used:
                into.rows += [Row(lab, [txt], level) for ck, lab, txt in combos if ck == k]
                continue
            if k in SKIP:
                if k == "status" and isinstance(v, dict) and v.get("error") not in (None, "VALID"):
                    into.rows.append(Row("Status", [enum_text(str(v.get("error")))], level))
                if k == "status" and isinstance(v, str) and v not in OK_STATUS:
                    into.rows.append(Row("Status", [status_text(v)], level))
                if k == "status" and isinstance(v, dict) and v.get("warning"):
                    into.rows.append(Row("Warnings", ["; ".join(WARNING_REASON.get(str(w)) or enum_text(str(w)) for w in v["warning"])], level))
                continue
            ents = _entries(v)
            if ents is not None and all(not isinstance(e[1], dict | list) for e in ents):
                into.rows.append(Row(label(k), [""], level, head=True))  # e.g. row means: one row each
                into.rows += [Row(n, [number(x, s)], level + 1) for n, x in ents]
                continue
            if k == "multipleComparisons" and isinstance(v, dict):
                mc = Page("Multiple comparisons")
                info = Table("", ["Value"], _rows({a: b for a, b in v.items() if a != "tests"}, s))
                if info.rows:
                    mc.tables.append(info)
                pairs = _pairs(v.get("tests", {}) or {})
                if pairs:
                    mc.tables.append(_row_table("Comparisons", pairs, s, reasons=True))
                extra.append(mc)
                continue
            if k in TABLE_KEYS and _sources(v):
                for src, x in v.items():  # the F tests also on the summary
                    test = x.get("fTest") if isinstance(x, dict) else None
                    if isinstance(test, dict) and is_p(test.get("pValue")):
                        into.rows.append(Row(label(src), [""], level, head=True))
                        into.rows += _rows({a: b for a, b in test.items() if a != "status"}, s, level + 1)
                    elif _reason(x):
                        into.rows += [Row(label(src), [""], level, head=True), Row("Note", [_reason(x)], level + 1)]
                extra.append(Page(label(k), [_row_table(label(k), [(label(a), b) for a, b in v.items()
                                                                     if a not in SKIP], s, reasons=True)]))
                continue
            if ents is not None and len(ents) >= 1:
                kinds = {next(iter(x["id"]), "") if isinstance(x["id"], dict) else "pair" for x in v.values()}
                name = label(k) if k not in ("samples", "models", "rows") else \
                    {"samples": "Data sets", "models": "Fits", "rows": "Rows"}[k]
                if kinds <= {"col", "model"} and len(ents) <= 12 and all(isinstance(e[1], dict) for e in ents):
                    extra.append(Page(name, [_column_table(name, ents, s)]))
                else:
                    extra.append(Page(name, [_row_table(name, ents, s)]))
                continue
            if is_p(v):
                into.rows += _p_rows(k, v, s, level)
            elif is_ci(v):
                name = f"{v.get('level', 95):g}% limits of agreement" if k == "ci" and "bias" in d else ci_label(k, v)
                into.rows.append(Row(name, [ci_text(v, s)], level))
            elif isinstance(v, dict):
                n0 = len(into.rows)
                name = "Number of clusters" if k == "models" and clusters else label(k)
                into.rows.append(Row(name, [""], level, head=True))
                visit(_collapse(name, v), level + 1, into)
                if len(into.rows) == n0 + 1:
                    into.rows.pop()
            else:
                into.rows += _rows({k: v}, s, level)

    summary.rows += fits
    extra += fit_pages
    visit({k: v for k, v in content.items() if k not in shown}, 0, summary)
    tails = _tails(content, params)
    if tails:
        at = next((i + 1 for i, r in enumerate(summary.rows) if r.label.startswith("Significant (alpha")), len(meta or []))
        level = summary.rows[at - 1].level if at else 0
        summary.rows.insert(at, Row("One- or two-tailed P value?", [tails], level))
    if summary.rows:
        pages.append(Page("Summary", [summary]))
    pages += extra
    return pages


def text(pages: list[Page]) -> str:
    """Tab-separated text of the pages (for copying)."""
    out = []
    for p in pages:
        out.append(p.name)
        for t in p.tables:
            if t.title:
                out.append(t.title)
            out.append("\t".join(["", *t.columns]))
            out += ["\t".join(["  " * r.level + r.label, *r.cells]) for r in t.rows]
            out.append("")
    return "\n".join(out)
