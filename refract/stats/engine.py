"""Compute an analysis from Prism's own parameter vocabulary.

    compute("T_TESTS_AND_NONPARAMETRIC", parameters["content"], [colA, colB])
returns a dict shaped like the `content` of Prism's results.json for the
parts we implement (verified field by field against Prism: tools/stats_parity.py,
tools/anova_parity.py).
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any

import numpy as np

from . import contingency as CT
from . import cox as CX
from . import deming as DM
from . import diagnostics as DG
from . import fit_tables as FT
from . import frequency as FQ
from . import logistic as LG
from . import mixed as MX
from . import multiple_comparisons as MC
from . import multiple_regression as MR
from . import multiple_t as MT
from . import nested as NSD
from . import nonlinear as NL
from . import nonlinear_global as NLG
from . import normality as NT
from . import nway as NWY
from . import one_sample as OS
from . import one_way as OW
from . import outliers as OL
from . import p_values as PV
from . import pca as PCA
from . import roc as RC
from . import smooth as SM
from . import survival as SV
from . import three_way_compare as TWC
from . import two_way as TW
from . import xy_basic as XB
from ._scipy import stats
from .descriptive import describe
from .numeric import Summary
from .two_sample import DESIGNS, two_sample

IMPLEMENTED = {"COLUMN_STATISTICS", "T_TESTS_AND_NONPARAMETRIC", "ONE_WAY_ANOVA", "TWO_WAY_ANOVA",
               "MULTIPLE_TWO_SAMPLE_TESTS", "ONE_SAMPLE_TESTS", "NORMALITY_TESTS",
               "FREQUENCY_DISTRIBUTION", "SURVIVAL", "CORRELATION", "SIMPLE_LINEAR_REGRESSION",
               "CONTINGENCY_TABLE", "NONLINEAR_REGRESSION", "SIMPLE_LOGISTIC_REGRESSION", "IDENTIFY_OUTLIERS",
               "BLAND_ALTMAN", "MULTI_FACTOR_ANOVA", "MULTIPLE_COX_REGRESSION", "ROC_CURVE", "AREA_UNDER_CURVE",
               "NESTED_T_TEST", "ONE_WAY_NESTED_ANOVA", "MULTIPLE_LINEAR_REGRESSION",
               "MULTIPLE_LOGISTIC_REGRESSION", "PCA", "MULTIPLE_COMPARISONS", "SMOOTH_CURVE", "DEMING_REGRESSION",
               "INTERPOLATION", "FIT_SPLINE_LOWESS", "CHI2", "HIERARCHICAL_CLUSTERING",
               "K_MEANS_CLUSTERING", "THREE_WAY_ANOVA", "DESCRIPTIVE_STATISTICS"}
# analyses whose output is a data table: refract.stats.transforms.ANALYSES

_ONE_WAY = {  # experimentalDesign -> (model function, multiple-comparison kind)
    "ORDINARY_ANOVA": (OW.ordinary, "ordinary"),
    "BROWN_FORSYTHE_ANOVA": (OW.brown_forsythe_welch, "welch"),
    "KRUSKAL_WALLIS_TEST": (OW.kruskal_wallis, "kruskal"),
    "FRIEDMAN_TEST": (OW.friedman, "friedman"),
    "REPEATED_MEASURES_ANOVA": (None, "rm"),
}
_ONE_WAY_DESC = ("n", "mean", "sd", "meanSE", "meanCI", "minimum", "firstQuartile", "median", "thirdQuartile", "maximum")


def _col_id(i: int, titles: list[str]) -> dict:
    return {"col": {"title": titles[i], "idx": i}}


def _first_p(d) -> dict | None:
    """The first P value block ({"value", "isSignificant"}) of a results tree."""
    if isinstance(d, dict):
        if "isSignificant" in d and "value" in d:
            return d
        for v in d.values():
            p = _first_p(v)
            if p is not None:
                return p
    return None


def _significant(t: dict) -> bool:
    """A comparison counted as significant: its deciding P value's own decision (report.significance:
    never one without a valid P value, e.g. an unavailable comparison)."""
    from .report import significance

    for k in ("pValueAdjusted", "pValue", "pValueMultiplicityAdjusted", "pValueIndividual"):  # the last: no correction
        if isinstance(t.get(k), dict) and "isSignificant" in t[k]:
            return bool(significance(t[k], t.get("status")))
    return bool(t.get("isSignificant", False))


def _letters(columns, tests: dict, titles: list[str]) -> dict:
    """Prism's compact letter display of a one-way ANOVA's comparisons (E-stats8)."""
    means = [float(np.mean([v for v in c if v is not None and np.isfinite(v)])) for c in columns]
    diff = {(min(i, j), max(i, j)) for (i, j), t in tests.items() if _significant(t)}
    letters = MC.compact_letters(means, diff)
    return {"status": "VALID", "letterCount": len({x for s in letters for x in s.split()}), "sampleCount": len(columns),
            "samples": {f"col{i}": {"id": _col_id(i, titles), "value": s} for i, s in enumerate(letters)}}


def _plain_least_squares(opts, what: str, key: str, known=("LS",)) -> None:
    """Refuse the fitting options that are not computed (weighting, Poisson regression): fitting
    them as ordinary least squares would give numbers that look right and are not."""
    opts = opts or {}
    kind = opts.get(key, "LS")
    if kind not in known:
        raise NotImplementedError(f"{what} with the {kind} fitting method")
    weighting = (opts.get("weighting") or {}).get("type", "NO_WEIGHTING")
    if weighting != "NO_WEIGHTING":
        raise NotImplementedError(f"{what} with weighting ({weighting})")


def _is_value(v) -> bool:
    return v is not None and bool(np.isfinite(v))


def _renumber(o, key: str, kept: list[int]):
    """A result computed on the kept levels of a factor, with its ids ({key: {"idx": ...}}) and
    its "<key><n>" keys numbered as in the whole table again."""
    if isinstance(o, list):
        return [_renumber(v, key, kept) for v in o]
    if not isinstance(o, dict):
        return o
    out = {}
    for k, v in o.items():
        m = re.fullmatch(key + r"(\d+)", k)
        if m and int(m.group(1)) < len(kept):
            k = f"{key}{kept[int(m.group(1))]}"
        if k == key and isinstance(v, dict) and isinstance(v.get("idx"), int) and 0 <= v["idx"] < len(kept):
            v = {**v, "idx": kept[v["idx"]]}
        out[k] = _renumber(v, key, kept)
    return out


def _kept_ref(ref, key: str, kept: list[int], what: str) -> None:
    """Point a stored {key: {"idx": ...}} reference at the level's place among the kept ones."""
    r = ref.get(key) if isinstance(ref, dict) else None
    if isinstance(r, dict) and isinstance(r.get("idx"), int) and r["idx"] >= 0:
        if r["idx"] not in kept:
            raise ValueError(f"the {what} chosen as the control has no values")
        r["idx"] = kept.index(r["idx"])


def _kept_pairs(pd_: dict, kept: dict[str, list[int]], used: tuple[str, ...]) -> None:
    """The same of the chosen pairs (kept: the levels left of each factor, "col" and "row"); a pair with a
    level that has no values goes. used: the factors whose levels are compared."""
    if "selectedPairIDList" not in pd_:
        return
    pairs = []
    for pr in pd_.get("selectedPairIDList") or []:
        if not (isinstance(pr, list) and len(pr) == 2) or \
                any((q.get(k) or {}).get("idx") not in kept[k] for q in pr for k in used):
            continue
        pairs.append([{**q, **{k: {**q[k], "idx": kept[k].index(q[k]["idx"])} for k in used}} for q in pr])
    pd_["selectedPairIDList"] = pairs


def _fdr_test(mcp: dict) -> str:
    """The false discovery rate method of a multipleComparisons block."""
    test = (mcp.get("fdr") or {}).get("test")
    return test if test not in (None, "", "NO_TEST") else "BENJAMINI_KRIEGER_YEKUTIELI"


def one_way(params: dict[str, Any], columns: list[list[float | None]], titles: list[str]) -> dict[str, Any]:
    """One-way ANOVA and its relatives. A data set without any value is not a group: it is left
    out, and the results keep the other data sets' own indices."""
    kept = [i for i, c in enumerate(columns) if any(_is_value(v) for v in c)]
    if len(kept) == len(columns):
        return _one_way(params, columns, titles)
    params = copy.deepcopy(params)
    pd_ = ((params.get("postTests") or {}).get("pairwiseTests") or {}).get("pairwiseDesign") or {}
    if pd_.get("type", "ALL_VS_ALL") == "CONTROL_VS_ALL":
        _kept_ref(pd_.get("controlID"), "col", kept, "data set")
    else:  # not used: any kept data set
        (pd_.get("controlID") or {}).get("col", {}).pop("idx", None)
    _kept_pairs(pd_, {"col": kept}, ("col",))
    params["_sets"] = [(params.get("_sets") or range(len(columns)))[i] for i in kept]
    out = _one_way(params, [columns[i] for i in kept], [titles[i] for i in kept])
    return _renumber(out, "col", kept)


def _insert_before(body: dict, key: str, extra: dict) -> dict:
    """body with the entries of extra before its entry key (at the end when it has none)."""
    out: dict = {}
    for k, v in body.items():
        if k == key:
            out.update(extra)
        out[k] = v
    return {**out, **extra} if key not in body else out


NO_ERROR = ("There is no F or P value: the values do not vary within the groups, so the differences between the "
            "groups have no error to be tested against")
SAME_VALUES = "There is no P value: all values are equal"


def _noted(out: dict, *notes: str) -> dict:
    """The results with plain sentences on what they leave out (the report's own notes)."""
    said = [n for n in notes if n]
    return {**out, "_notes": [*(out.get("_notes") or []), *said]} if said else out


def _with_sheets(params: dict, out: dict, sheets: dict | None = None) -> dict:
    """An ANOVA's results with the tables of the graphs that are asked for: the residuals' (`sheets`) and the
    comparisons' confidence intervals."""
    tables = {**DG.interval_sheet(params, out), **(sheets or {}), **out.pop("_tables", {})}
    return {**out, "_tables": tables} if tables else out


def _one_way_residuals(params: dict, columns: list, titles: list[str]) -> dict:
    """The tables of the graphs of an ordinary one-way ANOVA's residuals."""
    at, pred, res = [], [], []
    for j, c in enumerate(columns):
        rows = [i for i, v in enumerate(c) if v is not None and np.isfinite(v)]
        v = np.array([float(c[i]) for i in rows])
        if len(v):
            at += [(i, j) for i in rows]
            pred += [float(v.mean())] * len(v)
            res += ((v - v[0]) - (v - v[0]).mean()).tolist()
    return DG.residual_sheets(params, pred, res, DG.cell_labels(params, at), (titles, at))


def _one_way_extras(params: dict, body: dict, columns: list, fit: dict | None) -> dict:
    """The parts of a one-way ANOVA's report that are asked for: the two hypotheses compared by AICc
    (ordinary and repeated measures), normality tests of the residuals (ordinary only) and the goodness of
    fit of the mixed model (Prism 11.1, E-anova-posttests)."""
    table = body.get("anovaTable") or {}
    design = params.get("experimentalDesign", "ORDINARY_ANOVA")
    summary = all(isinstance(c, Summary) for c in columns)
    if (params.get("calc") or {}).get("modelComparisonAIC") and design in ("ORDINARY_ANOVA", "REPEATED_MEASURES_ANOVA") and table:
        res, col = table["residual"], table["colFactor"]
        cmp_ = DG.model_comparison(int(table["total"]["df"]) + 1, (res["ss"] + col["ss"], res["df"] + col["df"]),
                                   (res["ss"], res["df"]))
        if cmp_ is not None:
            body = _insert_before(body, "anovaTable", {"modelsComparisonAIC": cmp_})
    if (((params.get("residuals") or {}).get("diagnostics") or {}).get("normalityTests") and design == "ORDINARY_ANOVA"
            and table and not summary):
        g = OW.clean_groups(columns)
        res = np.concatenate([(a - a[0]) - (a - a[0]).mean() for a in g])
        body = _insert_before(body, "dataSummary", {"normalityTests": DG.residual_normality(res)})
    if (params.get("report") or {}).get("goodnessOfFit") and fit is not None:
        body = _insert_before(body, "dataSummary", {"goodnessOfFit": DG.reml_fit(*fit["goodness"], criteria=True)})
    return body


def _one_way(params: dict[str, Any], columns: list[list[float | None]], titles: list[str]) -> dict[str, Any]:
    design = params.get("experimentalDesign", "ORDINARY_ANOVA")
    if design not in _ONE_WAY:
        raise NotImplementedError(f"one-way design {design}")
    fn, kind = _ONE_WAY[design]
    if len(columns) < 3:
        return {"status": {"error": "INVALID_DATA_TOO_FEW_COLUMNS", "warning": []}}
    pt = params.get("postTests", {})
    pw = pt.get("pairwiseTests", {})
    mcp = pw.get("multipleComparisons", {})
    mc_type = mcp.get("type", "STATISTICAL")
    alpha = mcp.get("statistical", {}).get("options", {}).get("significanceLevel", 0.05)
    if mc_type == "NO_CORRECTION":
        alpha = mcp.get("noCorrection", {}).get("options", {}).get("significanceLevel", alpha)
    rm = params.get("repeatedMeasures", {})
    mixed = False
    # groups entered as mean, SD and N: the ANOVA from those sufficient statistics (numeric.Summary, H09)
    summary = bool(columns) and all(isinstance(c, Summary) for c in columns)
    if kind == "rm":
        # a row without any value is no subject (Prism 11.1, E-scan4)
        n = max(len(c) for c in columns)
        here = [r for r in range(n) if any(r < len(c) and c[r] is not None and math.isfinite(c[r]) for c in columns)]
        if 0 < len(here) < n:
            columns = [[c[r] if r < len(c) else None for r in here] for c in columns]
        x = OW.complete_rows(columns)
        if len(x) < max(len(c) for c in columns):  # missing values: Prism fits a mixed model (REML)
            mixed = True
            model = MX.one_way_mixed(columns, assume_sphericity=rm.get("assumeSphericity", False),
                                     remove_nonpositive=rm.get("removeNonPositiveRandomEffects", True))
            ow_warn = model.pop("_warnings")
            ow_fit = model["repeatedMeasuresRemlAnovaModel"].pop("_fit", None)
        else:
            model = OW.repeated_measures(columns, assume_sphericity=rm.get("assumeSphericity", False))
    else:  # the ANOVA itself is reported at 0.05 whatever the post-test alpha
        model = (OW.SUMMARY[design] if summary else fn)(columns)
    key = next(iter(model))
    body = model[key]
    if body != {"status": "VALID"}:
        body = model[key] = _one_way_extras(params, body, columns, ow_fit if mixed else None)
    pt_warn: list[str] = []
    if pt.get("type") == "PAIRWISE_TESTS" and body != {"status": "VALID"}:  # no residual variance: none (E-audit5)
        pd_ = pw.get("pairwiseDesign", {})
        pair_design = pd_.get("type", "ALL_VS_ALL")
        if pair_design not in ("ALL_VS_ALL", "CONTROL_VS_ALL", "SELECTED_VS_SELECTED"):
            raise NotImplementedError(f"pairwise design {pair_design}")
        control = pd_.get("controlID", {}).get("col", {}).get("idx", 0)
        method = mcp.get("statistical", {}).get("test", "TUKEY")
        pooled = {}
        if mixed and rm.get("assumeSphericity", False):
            pooled = {"ls_fit": (ow_fit["lsm"], ow_fit["lscov"], ow_fit["df"])}
        elif kind == "rm" and rm.get("assumeSphericity", False):
            resid = body.get("anovaTable", {}).get("residual", {"ms": None, "df": None})
            pooled = {"ms_error": resid["ms"], "df_error": resid["df"]}
        elif summary and kind == "ordinary":  # the residual mean square of the entered SDs
            resid = body["anovaTable"]["residual"]
            pooled = {"ms_error": resid["ms"], "df_error": resid["df"]}
        chosen = [(int(p[0]["col"]["idx"]), int(p[1]["col"]["idx"])) for p in pd_.get("selectedPairIDList") or []
                  if isinstance(p, list) and len(p) == 2]
        mc = MC.compare(columns, method, pair_design, kind, mc_type, alpha=alpha, control=control, titles=titles,
                        discovery_level=mcp.get("fdr", {}).get("options", {}).get("discoveryLevel", 0.05),
                        selected=chosen, fdr_test=_fdr_test(mcp), **pooled)
        tests = mc.pop("tests")
        if pw.get("options", {}).get("swapDirection", False):
            tests = {(j, i): MC.swapped(t) for (i, j), t in tests.items()}
        nested: dict[str, dict] = {}
        for (i, j), t in tests.items():
            t["sample1"] = {"id": _col_id(i, titles), "value": t.get("sample1", {}).get("value", {})}
            t["sample2"] = {"id": _col_id(j, titles), "value": t.get("sample2", {}).get("value", {})}
            if summary:  # the stand-in values are centred: each sample's mean is the entered one
                for side, c in (("sample1", i), ("sample2", j)):
                    if "mean" in t[side]["value"]:
                        t[side]["value"]["mean"] = columns[c].entered_mean
            nested.setdefault(f"col{i}", {"id": _col_id(i, titles), "value": {}})["value"][f"col{j}"] = {
                "id": _col_id(j, titles), "value": t}
        mc["tests"] = nested
        body["multipleComparisons"] = mc
        if pair_design == "ALL_VS_ALL" and mc_type != "FDR":  # none with an untestable pair (verified, E-audit4)
            # a pair without a statistic: too few subjects, or every paired difference 0 (E-audit5)
            # (or no pair tested at all: a Welch family with a constant group, E-audit6)
            untestable = any(t.get("status") in ("TOO_FEW_POINTS", "INVALID") or
                             (t.get("status") == "SD_ZERO" and "statistic" not in t) for t in tests.values())
            body["compactLetterDisplay"] = {"status": "INVALID"} if untestable else _letters(columns, tests, titles)
        pt_warn += [{"CORRECTION_NOT_APPLICABLE": "POSTTEST_NOT_APPLICABLE",
                     "INVALID_INDIVIDUAL_TTEST": "POSTTEST_INVALID_INDIVIDUAL_TTEST"}.get(mc["status"], "")]
        # verified: 20 Prism-saved analyses at 0.01; none after a Welch ANOVA (E-scan4)
        if mc_type == "STATISTICAL" and alpha != 0.05 and kind != "welch":
            pt_warn.append("POST_TESTS_SIG_LEVEL_OTHER_THAN_0_05")
    elif pt.get("type") == "LINEAR_TREND_TEST" and kind in ("ordinary", "rm") and body != {"status": "VALID"}:
        trend = OW.linear_trend(body, columns, ow_fit if mixed else None)
        if trend is not None:  # before the data summary, as Prism
            summary_ = body.pop("dataSummary", None)
            body["linearTrend"] = trend
            if summary_ is not None:
                body["dataSummary"] = summary_
    if mixed:  # dataSummary after the post tests, as Prism
        nmax = max(len(c) for c in columns)
        nobs = sum(1 for c in columns for v in c if v is not None and np.isfinite(v))
        body["dataSummary"] = {"levelCount": len(columns), "matchedCount": nmax, "missingCount": len(columns) * nmax - nobs}
    # descriptive statistics of each column (+ mean ranks for the rank tests)
    desc: dict[str, dict] = {}
    if kind == "kruskal":
        g = OW.clean_groups(columns)
        r = stats.rankdata(np.concatenate(g))
        off = np.cumsum([0] + [len(a) for a in g])
        mean_ranks = [float(r[off[i]:off[i + 1]].mean()) for i in range(len(g))]
    elif kind == "friedman":
        x = OW.complete_rows(columns)
        mean_ranks = [float(v) for v in np.apply_along_axis(stats.rankdata, 1, x).mean(axis=0)]
    for i, col in enumerate(columns):
        d = describe(col)
        v = {k: d[k] for k in _ONE_WAY_DESC if k in d}
        if kind in ("kruskal", "friedman"):
            v["meanRanks"] = mean_ranks[i]
        elif kind == "rm":
            v["missing"] = int(max(len(c) for c in columns) - d["n"])
        desc[f"col{i}"] = {"id": _col_id(i, titles), "value": v}
    warn = (ow_warn if mixed else []) + [w for w in pt_warn if w]
    out = _with_sheets(params, {"status": {"error": "VALID", "warning": warn}, key: body, "descriptiveStatistics": desc},
                       _one_way_residuals(params, columns, titles) if kind == "ordinary" and not summary else None)
    flat = kind == "welch" and (body.get("multipleComparisons") or {}).get("status") == "INVALID"
    return _noted(out, "" if set(body) - {"status"} else SAME_VALUES if kind == "kruskal" else NO_ERROR,
                  "There are no multiple comparisons: the values of one group do not vary" if flat else "")


def _selected_items(pd_: dict, means_design: str, nc: int) -> list[tuple[int, int]]:
    """The selected pairs of a two-way ANOVA (each end {"col": ..., "row": ...}, as its means design needs),
    by their place among the items compared (two_way._ids: columns, rows, or the cells row by row)."""
    out = []
    for p in pd_.get("selectedPairIDList") or []:
        ends = []
        for q in p if isinstance(p, list) and len(p) == 2 else []:
            c, r = (q.get("col") or {}).get("idx"), (q.get("row") or {}).get("idx")
            need = {"COMPARE_COLUMNS": (c,), "COMPARE_ROWS": (r,)}.get(means_design, (r, c))
            if all(isinstance(v, int) for v in need):
                ends.append(need[0] if len(need) == 1 else r * nc + c)
        if len(ends) == 2:
            out.append((ends[0], ends[1]))
    return out


def _cell_letters(items: list, tests: dict) -> dict:
    """Compact letter display of a two-way ANOVA with every cell compared with every other: the cells from
    the largest mean down (Prism 11.1, E-anova-posttests)."""
    means: dict[int, float] = {}
    for (i, j), t in tests.items():
        for at, side in ((i, "sample1"), (j, "sample2")):
            m = ((t.get(side) or {}).get("value") or {}).get("mean")
            if isinstance(m, (int, float)):
                means.setdefault(at, float(m))
    if len(means) < len(items) or any(t.get("status") in ("TOO_FEW_POINTS", "INVALID") or
                                      (t.get("status") == "SD_ZERO" and "statistic" not in t) for t in tests.values()):
        return {"status": "INVALID"}
    values = [means[i] for i in range(len(items))]
    letters = MC.compact_letters(values, {(min(p), max(p)) for p, t in tests.items() if _significant(t)})
    order = sorted(range(len(items)), key=lambda i: -values[i])
    return {"status": "VALID", "letterCount": len({x for s in letters for x in s.split()}), "sampleCount": len(items),
            "samples": {f"item{i}": {"id": items[i][0], "value": letters[i]} for i in order}}


_TWO_WAY = {"ORDINARY_ANOVA": None, "REPEATED_MEASURES_BY_ROWS": TW.rm_by_rows,
            "REPEATED_MEASURES_BY_COLS": TW.rm_by_cols, "REPEATED_MEASURES_BY_BOTH_FACTORS": TW.rm_by_both}


def two_way(params: dict[str, Any], columns: list[list[list[float | None]]], titles: list[str],
            row_titles: list[str] | None = None) -> dict[str, Any]:
    """columns[c][s][r]: data set c, replicate subcolumn s, row r (Prism's grouped table). A row or
    a data set without any value is not a level of its factor: it is left out, and the results
    keep the other rows' and data sets' own indices."""
    nr = max((len(sc) for col in columns for sc in col), default=0)
    rows = [r for r in range(nr) if any(r < len(sc) and _is_value(sc[r]) for col in columns for sc in col)]
    cols = [c for c, col in enumerate(columns) if any(_is_value(v) for sc in col for v in sc)]
    if not rows or not cols:  # no value at all (before: max() of an empty sequence)
        raise ValueError("two-way ANOVA needs at least two rows and two data sets with values; the table has none")
    if len(rows) == nr and len(cols) == len(columns):
        return _two_way(params, columns, titles, row_titles)
    params = copy.deepcopy(params)
    pw = (params.get("postTests") or {}).get("pairwiseTests") or {}
    pd_ = pw.get("pairwiseDesign") or {}
    cid = pd_.get("controlID")
    if pd_.get("type", "ALL_VS_ALL") == "CONTROL_VS_ALL" and isinstance(cid, dict):
        md = pw.get("meansDesignType", "NO_TESTS")
        simple = TW.SIMPLE.get(md)
        if md in ("COMPARE_COLUMNS", "COMPARE_CELLS") or (simple and not simple[0]):
            _kept_ref(cid, "col", cols, "data set")
        if md in ("COMPARE_ROWS", "COMPARE_CELLS") or (simple and simple[0]):
            _kept_ref(cid, "row", rows, "row")
    _kept_pairs(pd_, {"col": cols, "row": rows},
                {"COMPARE_COLUMNS": ("col",), "COMPARE_ROWS": ("row",)}.get(pw.get("meansDesignType"), ("col", "row")))
    for key in ("col", "row"):  # a reference the comparisons do not use: any kept level
        r = (cid or {}).get(key) if isinstance(cid, dict) else None
        if isinstance(r, dict) and isinstance(r.get("idx"), int) and r["idx"] >= len(cols if key == "col" else rows):
            r["idx"] = 0
    row_titles = row_titles or [f"Row {r + 1}" for r in range(nr)]
    params["_sets"], params["_rows"] = [(params.get("_sets") or range(len(columns)))[c] for c in cols], rows
    out = _two_way(params, [[[sc[r] if r < len(sc) else None for r in rows] for sc in columns[c]] for c in cols],
                   [titles[c] for c in cols], [row_titles[r] for r in rows])
    return _renumber(_renumber(out, "row", rows), "col", cols)


def _present_subjects(cells: list, design: str) -> list:
    """cells[row][col][subcolumn] without the subjects that have no value at all. A group with
    fewer subjects than another is not a group with missing values: Prism fits the repeated-measures
    ANOVA to such a table, and the mixed model only when a subject lacks some of its values
    (verified: unequal groups give repeatedMeasuresGlmAnovaModel without a warning)."""
    def value(v) -> bool:
        return v is not None and bool(np.isfinite(v))

    nr, nc = len(cells), len(cells[0])
    reps = max(len(cell) for row in cells for cell in row)

    def at(r, c, s):
        return cells[r][c][s] if s < len(cells[r][c]) else None

    if design == "REPEATED_MEASURES_BY_ROWS":  # a subject: one subcolumn of a data set, down the rows
        keep = [[s for s in range(reps) if any(value(at(r, c, s)) for r in range(nr))] for c in range(nc)]
        return [[[at(r, c, s) for s in keep[c]] for c in range(nc)] for r in range(nr)]
    if design == "REPEATED_MEASURES_BY_COLS":  # one subcolumn of a row, across the data sets
        keep = [[s for s in range(reps) if any(value(at(r, c, s)) for c in range(nc))] for r in range(nr)]
        return [[[at(r, c, s) for s in keep[r]] for c in range(nc)] for r in range(nr)]
    both = [s for s in range(reps) if any(value(at(r, c, s)) for r in range(nr) for c in range(nc))]
    return [[[at(r, c, s) for s in both] for c in range(nc)] for r in range(nr)]


def _two_way_residuals(params: dict, cells: list, interaction: bool) -> tuple[dict, dict]:
    """The tests and the graphs' tables of an ordinary two-way ANOVA's residuals that are asked for."""
    asked = params.get("residuals") or {}
    if not any(v for part in ("diagnostics", "graphs") for v in (asked.get(part) or {}).values()):
        return {}, {}
    g, y, ri, ci = TW.design(cells)
    items = [({}, (r, c)) for r in range(len(g)) for c in range(len(g[0]))]
    pred = np.asarray(TW.lsmeans(cells, items, interaction)[0]).reshape(len(g), -1)[ri, ci]
    return DG.requested(params, pred, y - pred), DG.residual_sheets(
        params, pred, y - pred, DG.cell_labels(params, zip(ri, ci, strict=True)))


def _two_way(params: dict[str, Any], columns: list[list[list[float | None]]], titles: list[str],
             row_titles: list[str] | None = None) -> dict[str, Any]:
    design = params.get("experimentalDesign", "ORDINARY_ANOVA")
    if design not in _TWO_WAY:
        raise NotImplementedError(f"two-way design {design}")
    nr = max(len(sc) for col in columns for sc in col)
    cells = [[[col[s][r] if r < len(col[s]) else None for s in range(len(col))] for col in columns] for r in range(nr)]
    row_titles = row_titles or [f"Row {r + 1}" for r in range(nr)]
    rm = params.get("repeatedMeasures", {})
    sph = rm.get("assumeSphericity", False)
    mixed_warn: Any = None
    mixed_fit = None
    if design != "ORDINARY_ANOVA":
        cells = _present_subjects(cells, design)
        most = max(len(cell) for row in cells for cell in row)
        if most < 2:
            raise ValueError("a repeated-measures two-way ANOVA needs at least two subjects (subcolumns with values)")
    if design == "ORDINARY_ANOVA":
        model = TW.ordinary(cells, interaction=params.get("options", {}).get("includeInteractionTerm", True),
                            row_titles=row_titles, col_titles=titles)
    elif any(v is None or not np.isfinite(v) for row in cells for cell in row for v in cell):
        # missing values: Prism fits a mixed-effects model (REML) instead
        mixed_warn = MX.two_way_mixed(cells, design, assume_sphericity=sph, row_titles=row_titles, col_titles=titles,
                                      remove_nonpositive=rm.get("removeNonPositiveRandomEffects", True))
        model = {k: v for k, v in mixed_warn.items() if not k.startswith("_")}
        mixed_fit = model["repeatedMeasuresRemlAnovaModel"].pop("_fit", None)
        mixed_warn = mixed_warn["_warnings"]
    else:
        model = _TWO_WAY[design](cells, assume_sphericity=sph, row_titles=row_titles, col_titles=titles)
    key = next(iter(model))
    body = model[key]
    errors = body.pop("_errors", None)
    if errors is not None:  # RM designs: two-level difference blocks before the means
        extra = TW.rm_difference_blocks(cells, errors)
        body = {**{k: v for k, v in body.items() if k not in ("means", "dataSummary")}, **extra,
                "means": body["means"], "dataSummary": body["dataSummary"]}
    sheets: dict = {}
    if design == "ORDINARY_ANOVA" and "anovaTable" in body:
        tests, sheets = _two_way_residuals(params, cells, TW.fitted_interaction(cells, params.get("options", {}).get(
            "includeInteractionTerm", True)))
        body = _insert_before(body, next((k for k in body if k.startswith("differenceBetween")), "means"), tests)
    elif mixed_fit is not None and (params.get("report") or {}).get("goodnessOfFit"):
        body = _insert_before(body, next((k for k in body if k.startswith("differenceBetween")), "means"),
                              {"goodnessOfFit": DG.reml_fit(*mixed_fit["goodness"])})
    body = {"status": body["status"], "factorNames": {"rowFactor": params.get("factorNames", {}).get("rowFactor", "Row Factor"),
                                                      "colFactor": params.get("factorNames", {}).get("colFactor", "Column Factor"),
                                                      **({"matchedFactor": params.get("factorNames", {}).get("matchedFactor", "Subject")}
                                                         if design != "ORDINARY_ANOVA" else {})},
            **{k: v for k, v in body.items() if k != "status"}}
    warnings: list[str] = list(mixed_warn or [])
    note = "" if "anovaTable" in body or "fixedEffects" in body else NO_ERROR
    pt = params.get("postTests", {})
    pw = pt.get("pairwiseTests", {})
    if (pt.get("type") == "PAIRWISE_TESTS" and pw.get("meansDesignType", "NO_TESTS") != "NO_TESTS"
            and ("anovaTable" in body or "fixedEffects" in body)):
        # an ordinary model without residual variance has no ANOVA table and no post tests (E-audit6)
        s = MC.settings(pw)
        mc_type, alpha = s["mc_type"], s["alpha"]
        md = pw["meansDesignType"]
        pd_ = pw.get("pairwiseDesign", {})
        pair_design = pd_.get("type", "ALL_VS_ALL")
        if pair_design not in ("ALL_VS_ALL", "CONTROL_VS_ALL", "SELECTED_VS_SELECTED"):
            raise NotImplementedError(f"pairwise design {pair_design}")
        cid = pd_.get("controlID", {})
        ci, ri = cid.get("col", {}).get("idx", 0), cid.get("row", {}).get("idx", 0)
        control = {"COMPARE_COLUMNS": ci, "COMPARE_ROWS": ri, "COMPARE_CELLS": ri * len(columns) + ci}.get(md, 0)
        if md in TW.SIMPLE:  # control level within each family
            control = ri if TW.SIMPLE[md][0] else ci
        subjects, warn, run = None, None, True
        resid = body.get("anovaTable", {}).get("residual", {"ms": None, "df": None})
        two_levels = (md == "COMPARE_COLUMNS" and len(columns) == 2) or (md == "COMPARE_ROWS" and nr == 2)
        if md in TW.SIMPLE and not TW.SIMPLE[md][1]:  # separate families of a single comparison: none
            two_levels = two_levels or (nr == 2 if TW.SIMPLE[md][0] else len(columns) == 2)
        if two_levels:
            run = False  # one comparison: reported in differenceBetween...Means instead
            if md in TW.SIMPLE:
                note = "There are no multiple comparisons: each family would hold a single comparison"
        elif design != "ORDINARY_ANOVA":
            subjects, warn = TW.rm_subjects(design, md, cells)
            run = subjects is not None
            if warn:
                warnings.append(warn)
            elif not run:  # (Prism leaves them out without a word)
                note = ("There are no multiple comparisons: with one matched factor, every cell mean cannot be compared "
                        "with every other. Compare the cell means within each row or within each data set instead")
            if subjects == "BETWEEN" and errors is not None:
                key_ = "col" if md == "COMPARE_COLUMNS" else "row"
                resid = {"ms": errors[key_][0], "df": errors[key_][1]}
        if run:
            mc = TW.compare(cells, design, md, s["method"] if mc_type == "STATISTICAL" else "TUKEY",
                            pair_design, mc_type, alpha, control,
                            row_titles, titles, resid["ms"], resid["df"], s["discovery_level"],
                            subjects=subjects,
                            interaction=TW.fitted_interaction(cells, params.get("options", {}).get(
                                "includeInteractionTerm", True)) if design == "ORDINARY_ANOVA" else
                            params.get("options", {}).get("includeInteractionTerm", True),
                            rm_pooled=design != "ORDINARY_ANOVA" and sph, mixed_fit=mixed_fit,
                            selected=_selected_items(pd_, md, len(columns)), fdr_test=s["fdr_test"])
            blk = mc.pop("tests")
            warnings += [w for w in mc.pop("_warnings", []) if w not in warnings]
            items, tests = blk["items"], blk["pairs"]
            if pw.get("options", {}).get("swapDirection", False):
                tests = {(j, i): MC.swapped(t) for (i, j), t in tests.items()}
            nested: dict[str, dict] = {}
            for (i, j), t in tests.items():
                nested.setdefault(f"item{i}", {"id": items[i][0], "value": {}})["value"][f"item{j}"] = {
                    "id": items[j][0], "value": t}
            mc["tests"] = nested
            letters = {}
            if md == "COMPARE_CELLS" and pair_design == "ALL_VS_ALL" and mc_type != "FDR":
                letters = {"compactLetterDisplay": _cell_letters(items, tests)}
            body = {**{k: v for k, v in body.items() if k != "dataSummary"}, "multipleComparisons": mc, **letters,
                    "dataSummary": body["dataSummary"]}
    return _noted(_with_sheets(params, {"status": {"error": "VALID", "warning": warnings}, key: body}, sheets), note)


def result_table(columns: list[str], rows: list[list], row_titles: list[str] | None = None) -> dict:
    """A result table as Refract shows it (results "_tables": title -> table)."""
    return {"columns": list(columns), "rows": [list(r) for r in rows], "row_titles": row_titles}


_SUMMARY_DESC = ("n", "mean", "sd", "meanSE", "meanCI")


def from_summary(analysis_class: str, out: dict, columns: list, titles: list[str], params: dict) -> dict:
    """Results of a table of entered mean, SD and N, as Prism gives them (E-stats8): a t test adds each
    group's n, mean, SD, SEM and CI; an ANOVA leaves out the tests of equal variances and the medians
    and quartiles (none can be had from summaries)."""
    level = 100 * (1 - (params.get("options", {}) or {}).get("significanceLevel", 0.05))
    if analysis_class == "T_TESTS_AND_NONPARAMETRIC":
        desc = {}
        for i, col in enumerate(columns):
            d = describe(col, level)
            desc[f"col{i}"] = {"id": _col_id(i, titles), "value": {k: d[k] for k in _SUMMARY_DESC if k in d}}
        return {**out, "descriptiveStatistics": desc}
    if analysis_class == "ONE_WAY_ANOVA":
        out = dict(out)
        for k, body in list(out.items()):
            if isinstance(body, dict) and k.endswith("Model"):
                out[k] = {kk: vv for kk, vv in body.items() if kk not in ("brownForsytheTest", "bartlettTest")}
        if "descriptiveStatistics" in out:
            out["descriptiveStatistics"] = {c: {**e, "value": {kk: vv for kk, vv in e["value"].items()
                                                                if kk in _SUMMARY_DESC}}
                                            for c, e in out["descriptiveStatistics"].items()}
    return out


_TWO_GROUP_DESC = ("n", "mean", "sd", "meanSE", "meanCI", "minimum", "firstQuartile", "median", "thirdQuartile",
                   "maximum")


def _effect_sizes(design: str, out: dict, columns: list) -> None:
    """report.effectSizes: Cohen's d and Hedges' g in the t test's model. Paired: the mean of the
    differences over their SD, g = d (1 - 3 / (4 df - 1)), df = n - 1 (verified on Prism's own
    template). Unpaired: the difference of the means over the pooled SD, g = d (1 - 3 / (4 (n1 + n2) - 9))."""
    key = {"PAIRED_T_TEST": "pairedTTestModel", "UNPAIRED_T_TEST": "unpairedTTestModel",
           "WELCH_T_TEST": "welchTTestModel"}.get(design)
    model = out.get(key) if key else None
    if not isinstance(model, dict):
        return
    test = model.get(key.removesuffix("Model"))
    if not isinstance(test, dict) or test.get("status", "VALID") != "VALID":
        return  # no test (e.g. SD_ZERO): nothing to size, the nested status reports why
    if design == "PAIRED_T_TEST":
        m = model["meanOfDifferences"]
        n = model["pairedTTest"]["df"] + 1
        d = m["mean"] / m["stdDeviationOfDifferences"] if m["stdDeviationOfDifferences"] else math.nan
        g = d * (1 - 3 / (4 * (n - 1) - 1))
    else:
        a, b = ([v for v in c if v is not None and math.isfinite(v)] for c in columns[:2])
        n1, n2 = len(a), len(b)
        v1, v2 = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
        sp = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
        d = model["differenceOfMeans"]["difference"] / sp if sp else math.nan
        g = d * (1 - 3 / (4 * (n1 + n2) - 9))
    model["effectSizes"] = {"cohenD": d, "hedgesG": g}


def two_group_descriptives(out: dict, columns: list, titles: list[str], params: dict) -> dict:
    """A t test (or its nonparametric form) of an XY or grouped table: Prism adds each group's
    descriptive statistics, and their mean ranks for a rank test (E-kinds)."""
    from ._scipy import stats as _st

    level = 100 * (1 - (params.get("options", {}) or {}).get("significanceLevel", 0.05))
    design = params.get("experimentalDesign", "UNPAIRED_T_TEST")
    clean = [[v for v in c if v is not None and np.isfinite(v)] for c in columns]
    ranks = None
    if design == "MANN_WHITNEY_TEST" and len(clean) == 2:  # the mean ranks of the pooled values
        r = _st.rankdata(clean[0] + clean[1])
        ranks = [float(np.mean(r[:len(clean[0])])), float(np.mean(r[len(clean[0]):]))]
    desc = {}
    for i, col in enumerate(clean):
        d = describe(col, level)
        v = {k: d[k] for k in _TWO_GROUP_DESC if k in d}
        if ranks is not None:
            v["meanRanks"] = ranks[i]
        desc[f"col{i}"] = {"id": _col_id(i, titles), "value": v}
    if design == "PAIRED_T_TEST" and len(columns) == 2:  # (checked for the paired t test)
        pairs = [(a, b) for a, b in zip(columns[0], columns[1], strict=False)
                 if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
        d = describe([b - a for a, b in pairs], level)  # the second minus the first, as Prism
        desc["differences"] = {"id": [_col_id(1, titles), _col_id(0, titles)],
                               "value": {k: d[k] for k in _TWO_GROUP_DESC if k in d}}
    elif design == "WILCOXON_TEST" and len(columns) == 2:  # Prism: the differences, with no id (E-mv)
        pairs = [(a, b) for a, b in zip(columns[0], columns[1], strict=False)
                 if a is not None and b is not None and np.isfinite(a) and np.isfinite(b)]
        d = describe([b - a for a, b in pairs], level)
        desc["differences"] = {"value": {k: d[k] for k in _TWO_GROUP_DESC if k in d}}
    return {**out, "descriptiveStatistics": desc}


def _nl_stored_form(out: dict) -> None:
    """Per-data-set nonlinear fits in the form Prism stores them (verified on every Prism-saved
    nonlinear result in the corpus, also with an empty data set left out): each parameter names the
    data set it belongs to (dsList: the data set's index in the analysis, kept when empty data sets
    are left out), and each data set's counts sit in a top-level dataSummary beside the models, not
    inside the fit. Prism's iterationCount (its optimiser's step count) is not reproduced."""
    summary = {}
    for key, m in out["models"].items():
        v, col = m["value"], m["id"]["col"]
        for par in (v.get("parameters") or {}).values():
            if isinstance(par, dict) and "estimate" in par:
                par["dsList"] = [col["idx"]]
        if isinstance(v.get("dataSummary"), dict):
            summary[key] = {"id": {"col": dict(col)}, "value": v.pop("dataSummary")}
    if summary:
        out["dataSummary"] = summary


def _one_tailed(res: dict, alpha: float) -> None:
    """A t or rank test's one-tailed P values, in the direction observed: half the two-tailed ones (Prism 11.1's
    Mann-Whitney tests, exact, with ties and approximate). The tests beside it (equal variances, effective pairing)
    keep theirs, and so does Kolmogorov-Smirnov, which has no direction."""
    for name in ("unpairedTTest", "welchTTest", "pairedTTest", "ratioPairedTTest", "mannWhitneyTest", "wilcoxonTest"):
        test = (res.get(name + "Model") or {}).get(name)
        for p in (v for k, v in (test or {}).items() if k.startswith("pValue") and isinstance(v, dict)):
            if isinstance(p.get("value"), float):
                p["value"] /= 2
                p["isSignificant"] = bool(p["value"] < alpha)


COMPARED = {  # the means whose comparison is known, per ANOVA (None: it has no such setting)
    "ONE_WAY_ANOVA": None, "TWO_WAY_ANOVA": {"NO_TESTS", "COMPARE_COLUMNS", "COMPARE_ROWS", "COMPARE_CELLS", *TW.SIMPLE},
    "THREE_WAY_ANOVA": {"NO_TESTS", *TWC.DESIGNS}}


def _unknown_comparisons(analysis_class: str, params: dict) -> bool:
    """Whether an ANOVA's parameters ask for comparisons Prism itself does not know (it keeps such a
    setting as UNKNOWN) or Refract does not."""
    pt = params.get("postTests") or {}
    if analysis_class not in COMPARED or pt.get("type") != "PAIRWISE_TESTS":
        return False
    pw = pt.get("pairwiseTests") or {}
    known = COMPARED[analysis_class]
    if analysis_class == "THREE_WAY_ANOVA" and pw.get("meansDesignType") in TWC.GIVEN:
        return False  # (Prism stores UNKNOWN for which pairs)
    return known is not None and pw.get("meansDesignType", "NO_TESTS") not in known or \
        (pw.get("pairwiseDesign") or {}).get("type", "ALL_VS_ALL") not in ("ALL_VS_ALL", "CONTROL_VS_ALL", "SELECTED_VS_SELECTED")


def compute(analysis_class: str, params: dict[str, Any], columns: list,
            titles: list[str] | None = None, row_titles: list[str] | None = None,
            x_values: list | None = None) -> dict[str, Any]:
    """The results of an analysis (_compute); an ANOVA whose comparisons are not known is given without them."""
    if not _unknown_comparisons(analysis_class, params):
        return _compute(analysis_class, params, columns, titles, row_titles, x_values)
    out = _compute(analysis_class, {**params, "postTests": {**params["postTests"], "type": "NO_TESTS"}},
                   columns, titles, row_titles, x_values)
    for body in out.values():
        if isinstance(body, dict) and ("anovaTable" in body or "fixedEffects" in body):  # as Prism stores it
            body["multipleComparisons"] = {"status": "UNKNOWN", "method": "", "comparisonCount": 0, "tests": {}}
    note = "The multiple comparisons were not computed: the parameters do not say which means to compare. " \
           "Choose them with Change Parameters."
    out["_notes"] = [*(out.get("_notes") or []), note]
    return out


def _compute(analysis_class: str, params: dict[str, Any], columns: list,
            titles: list[str] | None = None, row_titles: list[str] | None = None,
            x_values: list | None = None) -> dict[str, Any]:
    """columns: one list of values per data set; for TWO_WAY_ANOVA,
    MULTIPLE_TWO_SAMPLE_TESTS, CORRELATION and SIMPLE_LINEAR_REGRESSION, one
    list of replicate subcolumns (each a list of row values) per data set;
    for CONTINGENCY_TABLE, one list of row counts per outcome column. XY
    analyses take the X column as x_values."""
    titles = titles or [chr(65 + i) for i in range(len(columns))]
    if analysis_class in ("SIMPLE_LOGISTIC_REGRESSION", "MULTIPLE_COMPARISONS") and len(columns) != 1:
        raise ValueError("this analysis needs exactly one data set")
    if analysis_class == "COLUMN_STATISTICS":
        opt = params.get("options", {})
        samples = {}
        for i, col in enumerate(columns):
            samples[f"col{i}"] = {"id": {"col": {"title": titles[i], "idx": i}},
                                  "value": {"descriptiveStatistics": describe(
                                      col, opt.get("confidenceLevel", 95.0), opt.get("percentileLevel", 90.0))}}
        return {"status": {"error": "VALID", "warning": []}, "samples": samples}
    if analysis_class == "T_TESTS_AND_NONPARAMETRIC":
        design = params.get("experimentalDesign", "UNPAIRED_T_TEST")
        if design not in DESIGNS:
            raise NotImplementedError(f"two-sample design {design}")
        if len(columns) < 2:  # e.g. one of the chosen data sets was deleted (Prism 11.1, E-audit5)
            return {"status": {"error": "INVALID_INPUT_DATA_TOO_FEW_SAMPLES", "warning": []}}
        if len(columns) != 2:
            raise ValueError("two-sample tests need exactly two columns")
        opt = params.get("options", {})
        res = two_sample(design, columns[0], columns[1], swap=opt.get("swapDirection", True),
                         alpha=opt.get("significanceLevel", 0.05), level=100 * (1 - opt.get("significanceLevel", 0.05)),
                         pratt=bool((params.get("calc") or {}).get("usePrattMethod")))
        if opt.get("pValueTailType") == "P_VALUE_ONE_TAILED":
            _one_tailed(res, opt.get("significanceLevel", 0.05))
        out = {"status": {"error": "VALID", "warning": []}, **res}
        if (params.get("report") or {}).get("effectSizes") and params.get("_mv"):  # Prism: a Multiple-variables
            _effect_sizes(design, out, columns)  # table's t test only (a column table's ignores it, E-mv)
        p = _first_p(res)
        if p is not None:  # Prism's letters: one when the two do not differ (E-stats8)
            out["compactLetterDisplay"] = _letters(columns, {(0, 1): {"pValue": p}}, titles)
        return out
    if analysis_class == "ONE_WAY_ANOVA":
        return one_way(params, columns, titles)
    if analysis_class == "TWO_WAY_ANOVA":
        return two_way(params, columns, titles, row_titles)
    if analysis_class == "SURVIVAL":  # columns: event codes per group; x_values: times
        # a data set without any subject is left out altogether, the others keep their indices (Prism:
        # with three data sets and the middle one empty it compares the other two, ratios included)
        xs = x_values or []
        kept = [i for i, c in enumerate(columns) if any(v is not None and r < len(xs) and xs[r] is not None
                                                        for r, v in enumerate(c))]
        if columns and 0 < len(kept) < len(columns) and not params.get("_mv"):
            out = SV.survival(params, xs, [columns[i] for i in kept], [titles[i] for i in kept])
            tables = SV.blank_columns(out.pop("_tables"), kept, len(columns))
            return {**_renumber(out, "col", kept), "_tables": tables}
        return SV.survival(params, xs, columns, titles)
    if analysis_class == "FREQUENCY_DISTRIBUTION":
        # results.json content; the histogram table and automatic bin values are
        # in refract.stats.frequency.frequency(...)["table"] / ["auto"]
        fq = FQ.frequency(params, columns, titles)
        return {**fq["results"], "_tables": {"Frequency distribution": result_table(
            ["Bin center", *titles], [[x, *(s[r] for s in fq["table"]["sets"])] for r, x in enumerate(fq["table"]["x"])])}}
    if analysis_class == "NORMALITY_TESTS":
        return NT.normality(params, columns, titles)
    if analysis_class == "ONE_SAMPLE_TESTS":
        return OS.one_sample(params, columns, titles)
    if analysis_class == "MULTIPLE_TWO_SAMPLE_TESTS":
        if len(columns) != 2:
            raise ValueError("multiple two-sample tests need exactly two data sets")
        nr = max(len(sc) for col in columns for sc in col)
        return MT.multiple_t(params, columns[0], columns[1], row_titles or [f"Row {r + 1}" for r in range(nr)])
    if analysis_class == "CORRELATION":
        # every pair of data sets: a column or Multiple-variables table, or an XY table's Y data sets
        if x_values is None or (params.get("pairwiseDesign") or {}).get("type") == "ALL_VS_ALL":
            return XB.correlation_matrix(params, columns, titles)
        return XB.correlation(params, x_values or [], columns, titles)
    if analysis_class == "SIMPLE_LINEAR_REGRESSION":
        return XB.linear_regression(params, x_values or [], columns, titles)
    if analysis_class == "CHI2":  # observed vs expected
        from . import observed_expected as OE

        return OE.observed_expected(params, columns, row_titles)
    if analysis_class == "FIT_SPLINE_LOWESS":
        from . import spline as SPL

        return SPL.fit_spline(params, x_values or [], columns, titles)
    if analysis_class == "INTERPOLATION":  # a standard curve: columns [subcolumn][row] per data set
        from . import interpolation as IP

        fmt = "y_replicates" if any(len(c) > 1 for c in columns) else "y_single"
        FT.check_method(params, "interpolation")
        return IP.interpolate(params, x_values or [], columns, titles, fmt)
    if analysis_class == "NONLINEAR_REGRESSION":  # columns: [subcolumn][row] per data set
        eq = params["model"]["equation"]
        fmt = "y_replicates" if any(len(c) > 1 for c in columns) else "y_single"
        FT.check_method(params, "nonlinear regression")
        # data sets without a point are left out of the models, and with none at all the analysis is
        # INVALID_DATA (both verified: Prism 11.1, third external review probe and corpus files)
        kept = [i for i, subs in enumerate(columns) if NL.has_points(params, x_values or [], subs, fmt)]
        if not kept:
            return {"status": {"error": "INVALID_DATA", "warning": []}}
        if FT.wrong_equation(params, kept):
            return {"status": {"error": "INVALID_EQUATION", "warning": []}}
        if FT.not_counts(params, x_values or [], [columns[i] for i in kept], fmt):
            return {"status": {"error": "INVALID_DATA_POISSON", "warning": []}}
        if (params.get("modelComparison") or {}).get("type", "NO_COMPARISON") != "NO_COMPARISON" or \
                NLG._shared(params["model"].get("constraints")):
            if len(kept) < len(columns):
                raise ValueError("a global fit or model comparison needs data in every data set; data set "
                                 + ", ".join(titles[i] for i in range(len(columns)) if i not in kept)
                                 + " has no point to fit (leave it out of the analysis)")
            return FT.finish(NLG.analysis(params, x_values or [], columns, titles, fmt), params, x_values or [], columns,
                             titles, fmt)
        models = {f"col{i}": {"id": {"col": {"title": titles[i], "idx": i},
                                     "model": {"name": "Model 1", "title": eq.get("name", "")}},
                              "value": NL.fit_dataset(params, x_values or [], columns[i], i, data_format=fmt)}
                  for i in kept}
        out = {"status": {"error": "VALID", "warning": []}, "models": models}
        for m in models.values():
            out["status"]["warning"] += [w for w in m["value"].pop("_warnings", []) if w not in out["status"]["warning"]]
        if NLG._has_unstable(models):  # as the global fits: the warning whenever a parameter is UNSTABLE
            out["status"]["warning"].insert(0, "UNSTABLE_PARAMETERS")
        _nl_stored_form(out)
        outl = {k: m["value"].pop("_outliers") for k, m in models.items() if "_outliers" in m["value"]}
        if outl:  # ROUT elimination: Prism's top-level outliers entry per data set
            out["outliers"] = {k: {"id": {"col": dict(models[k]["id"]["col"])}, "value": v} for k, v in outl.items()}
        return FT.finish(out, params, x_values or [], columns, titles, fmt)
    if analysis_class == "SIMPLE_LOGISTIC_REGRESSION":  # columns: [Y outcomes]; x_values: X
        y = columns[0][0] if columns and isinstance(columns[0], list) and columns[0] and isinstance(columns[0][0], list) \
            else columns[0]
        return LG.simple_logistic(params, x_values or [], y, titles[0] if titles else "Y")
    if analysis_class == "IDENTIFY_OUTLIERS":
        return OL.identify_outliers(params, columns, titles)["results"]
    if analysis_class == "BLAND_ALTMAN":
        return OL.bland_altman(params, columns)["results"]
    if analysis_class == "ROC_CURVE":  # columns: one list of values per data set
        return RC.roc_curve(params, columns)
    if analysis_class == "AREA_UNDER_CURVE":  # columns: Y data sets; x_values: X (None: row numbers)
        return RC.area_under_curve(params, x_values, columns, titles)
    if analysis_class == "NESTED_T_TEST":  # columns: per group, its subcolumns (lists of values)
        return NSD.nested_t(params, columns)
    if analysis_class == "ONE_WAY_NESTED_ANOVA":
        return _with_sheets(params, NSD.nested_one_way(params, columns, titles))
    if analysis_class == "MULTIPLE_COX_REGRESSION":  # columns: the multiple-variables table
        return CX.cox_from_params(params, columns, titles)
    if analysis_class == "MULTI_FACTOR_ANOVA":  # columns: the multiple-variables table, one list per variable
        return _with_sheets(params, NWY.from_params(params, columns, titles))
    if analysis_class == "MULTIPLE_LINEAR_REGRESSION":  # columns: the multiple-variables table
        return MR.multiple_linear(params, columns, titles)
    if analysis_class == "MULTIPLE_LOGISTIC_REGRESSION":
        return MR.multiple_logistic(params, columns, titles)
    if analysis_class == "DEMING_REGRESSION":  # columns: each Y data set (replicates averaged); x_values: X
        return DM.deming(params, x_values or [], columns, titles)
    if analysis_class == "SMOOTH_CURVE":  # columns: each Y data set (replicates averaged); x_values: X
        return SM.smooth_curve(params, x_values or [], columns, titles)
    if analysis_class == "MULTIPLE_COMPARISONS":  # a stack of P values: the first column
        return PV.stack(params, columns)
    if analysis_class == "DESCRIPTIVE_STATISTICS":  # a Multiple-variables table: each numeric variable
        opt = params.get("options", {}) or {}
        calc = params.get("calc", {}) or {}
        samples = {}
        warn: list = []
        for i, col in enumerate(columns):
            vals = [v for v in col if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)]
            if any(isinstance(v, str) for v in col) or not vals:  # a categorical variable: not described
                continue
            if min(vals) <= 0 and not warn:
                # Prism warns whenever a described value is not positive, whatever is asked for (9 of 9
                # Prism-saved analyses in the corpus, E-audit6 probe mv_desc_one_zero)
                warn.append("NON_POSITIVE_VALUES")
            d = describe(vals, opt.get("confidenceLevel", 95.0), opt.get("percentileLevel", 90.0))
            if not calc.get("geometricMean"):
                for k in ("geometricMean", "geometricMeanCI", "geometricSD"):
                    d.pop(k, None)
            from .descriptive import extras

            d.update(extras(vals, opt.get("confidenceLevel", 95.0), calc))
            q1, q3 = d.get("firstQuartile"), d.get("thirdQuartile")
            if isinstance(q1, float) and isinstance(q3, float):  # Prism: Tukey's fences
                d["iqr"] = {"iqr": q3 - q1, "q1MinusIQR": q1 - 1.5 * (q3 - q1), "q3PlusIQR": q3 + 1.5 * (q3 - q1)}
            samples[f"col{i}"] = {"id": {"col": {"title": titles[i], "idx": i}}, "value": d}
        return {"status": {"error": "VALID", "warning": warn}, "samples": samples}
    if analysis_class == "THREE_WAY_ANOVA":  # columns: per data set its replicate subcolumns
        from .three_way import three_way

        out = _with_sheets(params, three_way(params, columns, titles, row_titles))
        model = next((v for k, v in out.items() if k.endswith("AnovaModel")), None)
        pt = params.get("postTests") or {}
        rows = pt.get("type") == "PAIRWISE_TESTS" and (pt.get("pairwiseTests") or {}).get("meansDesignType") == "COMPARE_ROWS"
        return out if model is None else _noted(
            out, "" if "anovaTable" in model or "fixedEffects" in model else NO_ERROR,
            "There are no multiple comparisons of the row means: with two rows, the P value of the row factor compares "
            "them" if rows and model.get("dataSummary", {}).get("rowCount") == 2 and "multipleComparisons" not in model else "")
    if analysis_class == "HIERARCHICAL_CLUSTERING":  # columns: the multiple-variables table
        from . import clustering as CL

        return CL.hierarchical(params, columns, titles)
    if analysis_class == "K_MEANS_CLUSTERING":
        from . import clustering as CL

        return CL.k_means(params, columns, titles)
    if analysis_class == "PCA":  # the results only; the loadings/scores tables: refract.stats.pca.pca
        return PCA.pca(params, columns, titles)["results"]
    if analysis_class == "CONTINGENCY_TABLE":
        nr = max(len(c) for c in columns)
        table = [[(c[r] if r < len(c) and c[r] is not None else 0) for c in columns] for r in range(nr)]
        return CT.contingency(params, table)
    raise NotImplementedError(analysis_class)
