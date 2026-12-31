"""The results pages of the multiple regressions (linear, Poisson, logistic, Cox) and of a principal component
regression: a row per parameter, an ANOVA table with a row per term, the comparison of two models in words.
Prism's results hold everything a fit gives; its switches (`diagnostics`) say what to show, here too."""

from __future__ import annotations

from .report import (
    Page,
    Row,
    Style,
    Table,
    _row_table,
    _yes_no,
    ci_text,
    enum_text,
    is_ci,
    is_p,
    label,
    number,
    p_text,
    summary,
)

FIT = {  # goodness of fit: key -> (text, its switch)
    "df": ("Degrees of freedom", ""), "r2": ("R squared", "r2"), "adjR2": ("Adjusted R squared", "adjR2"),
    "multipleR": ("Multiple R", "multipleR"), "r2Weighted": ("R squared (weighted)", "r2"),
    "adjR2Weighted": ("Adjusted R squared (weighted)", "adjR2"), "ss": ("Sum of squares", "ss"),
    "ssWeighted": ("Sum of squares (weighted)", "ss"), "syx": ("Sy.x", "syx"), "rmse": ("RMSE", "rmse"),
    "pseudoR2": ("Pseudo R squared", "r2"), "lfv": ("Log-likelihood (negative)", ""), "deviance": ("Deviance", ""),
    "dispersion": ("Dispersion (Pearson chi-square / df)", ""), "aicc": ("AICc", "aicc")}
R2 = {"r2TJ": "Tjur's R squared", "r2MF": "McFadden's R squared", "r2CS": "Cox-Snell's R squared",
      "r2NA": "Nagelkerke's R squared"}
DIAGNOSTIC = {"df": ("Degrees of freedom", ""), "parameterCount": ("Degrees of freedom", ""), "aicc": ("AICc", "aicc"),
              "aic": ("AIC", "aic"), "logLikelihood": ("Log-likelihood (negative)", "logLikelihood"),
              "neg2logLikelihood": ("-2 log-likelihood", "neg2logLikelihood"), "deviance": ("Deviance", "deviance"),
              "pseudoR2": ("Pseudo R squared", "pseudoR2")}
TESTS = {"hlTest": "Hosmer-Lemeshow test", "likelihoodRatioTest": "Likelihood ratio test", "waldTest": "Wald test",
         "scoreTest": "Score (log-rank) test"}


def is_regression(content: dict) -> bool:
    models = content.get("models")
    return isinstance(models, dict) and bool(models) and set(models) <= {"Model 1", "Model 2"} and all(
        isinstance(m, dict) and isinstance((m.get("model") or {}).get("parameters"), dict) for m in models.values())


def _head(text: str, level: int = 0) -> Row:
    return Row(text, [""], level, head=True)


def _p_rows(p: dict, s: Style, level: int, status=None) -> list[Row]:
    if not is_p(p) or isinstance(p.get("value"), str):
        return []
    from .report import _p_rows as rows

    return rows("pValue", p, s, level, "", status)


def _comparison(mc: dict, s: Style) -> list[Row]:
    (kind, t), = next(iter(mc.values())).items()
    a, c, got = t["simpleModel"], t["complexModel"], t.get("summary") or {}
    out = [_head("Comparison of models"), Row("Preferred model", [t["preferredModelName"]], 1)]
    if t["status"] == "COMPLETED_VS_NOT_CONVERGED":
        return [*out, Row("Note", ["The other model has no finite fit, so they cannot be compared"], 1)]
    if kind == "aicTest":
        name = "AIC" if "aic" in c else "AICc"
        out += [Row(f"Probability that {m['name']} is correct", [f"{100 * m['probability']:.2f} %"], 1) for m in (a, c)]
        return [*out, Row(f"Difference in {name} ({a['name']} - {c['name']})", [number(got["aicDifference"], s)], 1),
                Row("Ratio of probabilities", [number(got["probabilitiesRatio"], s)], 1)]
    out.append(Row("Null hypothesis", [f"{a['name']} (the simpler one)"], 1))
    if t["status"] == "MODELS_EQUAL_DF":
        return [*out, Row("Note", ["Both models have as many parameters: no test, the better fit is preferred"], 1)]
    if t["status"] == "SIMPLE_MODEL_FITS_BETTER":
        return [*out, Row("Note", ["The simpler model fits better: no test"], 1)]
    if kind == "fTest":
        dfs = f"{number(got['dfNumerator'], s, 'df')}, {number(got['dfDenominator'], s, 'df')}"
        out.append(Row("F (DFn, DFd)", [f"{number(got['f'], s)} ({dfs})"], 1))
    else:
        out.append(Row("Likelihood ratio (chi-square)", [number(got["likelihoodRatio"], s)], 1))
    return out + _p_rows(got["pValue"], s, 1)


def _parameters(title: str, pars: dict, s: Style, statistic: str, vif: dict | None = None) -> Table:
    """One row per parameter; statistic: the name of its test's."""
    tests = [q.get("significanceTest") or {} for q in pars.values()]
    level = next((q["ci"]["level"] for q in pars.values() if is_ci(q.get("ci"))), None)
    shown = {"Estimate": True, "SE": any(not isinstance(q.get("se", ""), str) for q in pars.values()),
             f"{level:g}% CI" if level is not None else "": level is not None, statistic: any(tests), "P value": any(tests),
             "Summary": any(tests), "Significant?": any(tests), "VIF": bool(vif)}
    rows = []
    for (key, q), t in zip(pars.items(), tests, strict=True):
        p = t.get("pValue") or {}
        tested = is_p(p)
        cells = [number(q.get("estimate"), s), number(q.get("se", "undefined"), s),
                 ci_text(q["ci"], s) if is_ci(q.get("ci")) else "", number(t["statistic"], s) if "statistic" in t else "",
                 p_text(p.get("value"), s) if tested else enum_text(t["status"]) if t.get("status") else "",
                 summary(p, s, t.get("status")) if tested else "",
                 _yes_no(bool(p.get("isSignificant")) if tested else None) if t else "",
                 "" if isinstance((vif or {}).get(key), str | None) else number(vif[key], s)]
        rows.append(Row(str(q.get("variableName", key)), [c for c, on in zip(cells, shown.values(), strict=True) if on]))
    return Table(title, [k for k, on in shown.items() if on], rows)


def _anova(a: dict, s: Style) -> Table:
    rows = [("Regression", a["regression"]), *(a.get("componentList") or {}).items(), ("Residual", a["residual"]),
            ("Total", a["total"])]
    out = []
    for name, v in rows:
        f = v.get("fStatistic") or {}
        q = {"ss": v.get("ss"), "df": v.get("df", f.get("dfNumerator"))}
        if "ms" in v:
            q["ms"] = v["ms"]
        out.append((name, {**q, **{k: x for k, x in f.items() if k in ("f", "dfNumerator", "dfDenominator", "pValue")}}))
    return _row_table("ANOVA table", out, s)


def _matrix(cov: dict, names: dict, s: Style) -> Table:
    return Table("Correlation of the parameters", [names.get(k, k) for k in cov],
                 [Row(names.get(k, k), [number(v.get(j), s) for j in cov]) for k, v in cov.items()])


def _fit_rows(m: dict, on, s: Style, level: float | None) -> list[Row]:
    """What describes one model's fit, but its parameters."""
    out = []
    status = (m.get("model") or {}).get("status")
    if status not in (None, "COMPLETED"):
        out.append(Row("Status", [enum_text(str(status))], 1))
    if m.get("tiesMethod"):
        out.append(Row("Tied event times", [enum_text(m["tiesMethod"]).capitalize()], 1))
    out += [Row(FIT.get(k, (label(k),))[0], [number(v, s, k)], 1) for k, v in (m.get("goodnessOfFit") or {}).items()
            if on(FIT.get(k, ("", ""))[1])]
    regression = ((m.get("anovaTable") or {}).get("regression") or {}).get("fStatistic")
    if regression:
        dfs = f"{number(regression['dfNumerator'], s, 'df')}, {number(regression['dfDenominator'], s, 'df')}"
        out += [_head("Is the regression significant?", 1), Row("F (DFn, DFd)", [f"{number(regression['f'], s)} ({dfs})"], 2),
                *_p_rows(regression["pValue"], s, 2)]
    out += [Row(text, [number(m["r2"][k], s)], 1) for k, text in R2.items() if k in (m.get("r2") or {}) and on(k)]
    diagnostics = m.get("modelDiagnostics") or {}
    for text, q in zip(("Without predictors", "This model"), diagnostics.values(), strict=False):
        rows = [Row(DIAGNOSTIC.get(k, (label(k),))[0], [number(v, s, "df" if k == "parameterCount" else k)], 2)
                for k, v in q.items() if on(DIAGNOSTIC.get(k, ("", ""))[1])]
        out += [_head(text, 1), *rows]
    for k, t in (m.get("hypothesisTests") or {}).items():
        out.append(_head(TESTS.get(k, label(k)), 1))
        if "statistic" not in t:
            out.append(Row("Note", [enum_text(str(t.get("status")))], 2))
            continue
        out += [Row("Statistic", [number(t["statistic"], s)], 2), *_p_rows(t.get("pValue"), s, 2, t.get("status"))]
    roc = m.get("rocAnalysis") or {}
    if "area" in roc and on("roc"):
        out += [_head("ROC curve", 1), Row("Area", [number(roc["area"], s)], 2), Row("SE", [number(roc.get("se"), s)], 2)]
        if is_ci(roc.get("ci")):
            out.append(Row(f"{roc['ci']['level']:g}% CI", [ci_text(roc["ci"], s)], 2))
        out += _p_rows(roc.get("pValue"), s, 2)
    c = (m.get("concordanceProbability") or {}).get("harrellC")
    if c:
        out.append(Row("Harrell's C", [number(c["value"], s)], 1))
        if is_ci(c.get("ci")) and not isinstance(c["ci"]["lower"], str):  # Prism labels it with level 1
            out.append(Row(f"{level:g}% CI of Harrell's C" if level else "CI of Harrell's C", [ci_text(c["ci"], s)], 1))
    return out


def _classification(t: dict, labels: tuple[str, str], s: Style) -> Table:
    return Table("Classification table", [f"Predicted {labels[0]}", f"Predicted {labels[1]}", "Total", "% correct"],
                 [Row(f"Observed {name}", [number(q["predicted0"], s, "count"), number(q["predicted1"], s, "count"),
                                           number(q["total"], s, "count"), number(q["percentCorrect"], s)])
                  for name, q in zip(labels, (t["observed0"], t["observed1"]), strict=True)])


def _statistic(m: dict, conf: dict) -> str:
    if "anovaTable" in m:
        return "|t|"
    if not conf:
        return "Statistic"
    return "Likelihood ratio" if conf.get("ciMethod", "PROFILE_LIKELIHOOD") == "PROFILE_LIKELIHOOD" and conf.get("calcCI", True) \
        else "|z|"


def _model_pages(m: dict, tail: str, on, s: Style, conf: dict, labels) -> list[Page]:
    fit, test = m["model"], _statistic(m, conf)
    names = {k: str(q.get("variableName", k)) for k, q in fit["parameters"].items()}
    tables = [_parameters("Parameters", fit["parameters"], s, test, (fit.get("multcollinearity") or {}).get("vif"))]
    for key, text in (("oddsRatios", "Odds ratios"), ("hazardRatios", "Hazard ratios")):
        if m.get(key):
            tables.append(_parameters(text, m[key], s, test))
    if fit.get("covariance") and on("parCorrelation"):
        tables.append(_matrix(fit["covariance"], names, s))
    pages = [Page(f"Parameters{tail}", tables)]
    if m.get("anovaTable"):
        pages.append(Page(f"ANOVA table{tail}", [_anova(m["anovaTable"], s)]))
    if m.get("normalityTests"):
        pages.append(Page(f"Normality of residuals{tail}", [_row_table(
            "Normality of residuals", [(label(k), {"statistic": next((v for q, v in t.items() if q not in ("status", "pValue")), None),
                                                   **({"pValue": t["pValue"]} if "pValue" in t else {}), "status": t.get("status")}
                                        if "pValue" in t else {"note": enum_text(str(t.get("status")))})
                                       for k, t in m["normalityTests"].items()], s)]))
    if m.get("classificationTable"):
        pages.append(Page(f"Classification{tail}", [_classification(m["classificationTable"], labels, s)]))
    return pages


def split(content: dict, params: dict | None, s: Style) -> tuple[list[Row], list[Page], set[str]]:
    """(rows of the summary, further pages, the keys of the results they show)."""
    diag, conf = (params or {}).get("diagnostics") or {}, (params or {}).get("confidence") or {}

    def on(switch: str) -> bool:
        return not switch or diag.get(switch, True)

    if not is_regression(content):
        pcr = content.get("pcr")
        if not isinstance(pcr, dict) or "model" not in pcr:
            return [], [], set()
        return [_head("Principal component regression"), *_fit_rows(pcr, on, s, None)], \
            _model_pages(pcr, " (PCR)", on, s, conf, ("0", "1")), {"pcr"}
    ds, models = content.get("dataSummary") or {}, content["models"]
    labels = tuple(str(ds.get(f"outcome{k}Label", k)) for k in (0, 1))
    mc = content.get("modelComparison")
    rows, pages = _comparison(mc, s) if mc else [], []
    rows.append(_head("Models" if len(models) > 1 else "Model"))
    for name, m in models.items():
        if len(models) > 1:
            rows.append(_head(name, 1))
        got = _fit_rows(m, on, s, conf.get("confidenceLevel"))
        for r in got if len(models) > 1 else []:
            r.level += 1
        rows += got
        pages += _model_pages(m, f" ({name})" if len(models) > 1 else "", on, s, conf, labels)
    return rows, pages, {"models", "modelComparison"}
