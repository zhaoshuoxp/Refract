"""Automatic choice of a regression's terms, by AICc or by P value. Prism has no such analysis: what is
chosen here fills in the ordinary model of the dialog, and the stored analysis is a plain multiple regression.

Every model is fitted to the same rows, those with a value of every candidate, so that their AICc and
likelihoods are comparable. A term stays while a higher one is built on it (A and B while A : B is in the
model, A while A^2 is), and a higher one enters only after them; a categorical variable enters or leaves with
all its levels. The P value is that of the F test (least squares) or the likelihood ratio test of the term."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from . import terms as TM
from ._scipy import stats
from .errors import message

FORWARD, BACKWARD, BOTH = "FORWARD", "BACKWARD", "BOTH"
AIC, PVALUE = "AICC", "P"
OPTIMISTIC = ("The P values and confidence intervals of a model chosen this way are too optimistic: they take no "
              "account of the search among the candidates. Say in your report that the terms were chosen "
              "automatically, and check the model on new data.")


@dataclass
class Step:
    action: str  # Start | Added | Removed | Not tried: why (its candidates: `term`)
    term: str
    aicc: float | None
    p: float | None  # of the term added or removed
    size: int  # terms in the model after it


def _key(term) -> tuple:
    return term[0], tuple(sorted(term[1]))


def parents(term) -> set[tuple]:
    """The lower terms a term is built on: of a product each product of fewer of its variables, of a
    square the variable itself, of a cube both."""
    kind, vs = term
    if kind == "MULTIPLICATIVE":
        return {("ADDITIVE", c) if n == 1 else ("MULTIPLICATIVE", c) for n in range(1, len(vs))
                for c in itertools.combinations(sorted(vs), n)}
    lower = {"TRANSFORM_X2": ["ADDITIVE"], "TRANSFORM_X3": ["ADDITIVE", "TRANSFORM_X2"]}.get(kind, [])
    return {(k, tuple(vs)) for k in lower}


def candidates(variables, numeric, two_way: bool = False, three_way: bool = False, squares: bool = False) -> list[list]:
    """The terms to choose from: each variable, and the products and squares asked for."""
    out = [["ADDITIVE", [i]] for i in variables]
    if squares:
        out += [["TRANSFORM_X2", [i]] for i in variables if i in numeric]
    for n, wanted in ((2, two_way or three_way), (3, three_way)):
        if wanted:
            out += [["MULTIPLICATIVE", list(c)] for c in itertools.combinations(variables, n)]
    return out


def _definition(terms, intercept: bool) -> list[dict]:
    return [*([{"componentType": "INTERCEPT", "variables": []}] if intercept else []),
            *({"componentType": k, "variables": [{"col": {"idx": i}} for i in vs]} for k, vs in terms)]


class _Fits:
    """The fits of the models tried: {"free", "score" (SS or minus the log-likelihood), "df", "aicc"}."""

    def __init__(self, analysis_class: str, params: dict, columns, titles, terms, intercept: bool):
        off = {k: False for k, v in (params.get("diagnostics") or {}).items() if isinstance(v, bool)}
        self.params = {**params, "diagnostics": off,
                       "confidence": {"ciMethod": "WALD", "calcCI": False, "calcSE": True, "confidenceLevel": 95.0}}
        self.columns, self.titles, self.intercept = columns, titles, intercept
        self.all = _definition(terms, intercept)
        self.kind = {"MULTIPLE_COX_REGRESSION": "cox", "MULTIPLE_LOGISTIC_REGRESSION": "logistic"}.get(
            analysis_class, "poisson" if params["model"].get("regressionType") == "POISSON" else "linear")
        self.known: dict = {}
        self.why = ""  # why the last model that failed did
        self.reasons: dict = {}  # and every one

    def __call__(self, terms) -> dict | None:
        """None: the model cannot be fitted (collinear terms, no finite estimate, too few rows)."""
        key = frozenset(map(_key, terms))
        if key not in self.known:
            try:
                self.known[key] = self._fit(terms) if terms else self._empty()
            except (ValueError, ArithmeticError) as e:
                self.known[key] = None
                self.why = self.reasons[key] = message(e)
        return self.known[key]

    def _fit(self, terms) -> dict:
        from . import cox
        from . import multiple_regression as MR

        own, args = _definition(terms, self.intercept), (self.params, self.columns, self.titles)
        if self.kind == "cox":
            got = cox._subjects(self.params["model"], self.columns, self.titles, own, self.all)
            if got is None:
                raise ValueError("no row has a time, an outcome and a value of every candidate")
            side = cox._cox_model(self.params, got)[1]
            return {k: side[k] for k in ("free", "score", "df", "aicc")}
        if self.kind == "logistic":
            fit = MR._logistic_model(*args, own, self.all, MR._outcome(*args)[0])[0]
            if isinstance(fit.score, str):
                raise ValueError("the outcome is separated by the predictors: no finite estimate")
        else:
            fit = (MR._poisson_model if self.kind == "poisson" else MR._linear_model)(*args, own, self.all)[0]
        return {"free": len(fit.b), "score": fit.score, "df": fit.df, "aicc": fit.aicc}

    def _empty(self) -> dict:
        """The model without terms: the intercept alone, or nothing."""
        from . import cox
        from . import multiple_regression as MR

        m = self.params["model"]
        if self.kind == "cox":
            t, d, x, *_ = cox._subjects(m, self.columns, self.titles, self.all)
            score = -float(cox.partial_loglik(np.zeros(x.shape[1]), t, d, x - x.mean(axis=0), ties=m.get("tiesMethod", "EFRON")))
            return {"free": 0, "score": score, "df": len(t), "aicc": 2 * score}
        x, _names, keep, yi, _i, _c = MR._matrix(self.params, self.columns, self.titles, self.all)
        n, k = len(x), int(self.intercept)
        if self.kind == "logistic":
            ref = MR._outcome(self.params, self.columns, self.titles)[0]
            y = np.array([0.0 if MR._level(self.columns[yi][r]) == ref else 1.0 for r in keep])
            p = y.mean() if k else 0.5
            score = -float(n * (p * math.log(p) + (1 - p) * math.log(1 - p)))
        else:
            y = np.array([float(self.columns[yi][r]) for r in keep])
            if self.kind == "poisson":
                score = -float(MR._poisson_loglik(np.full(n, math.log(y.mean()) if k else 0.0), y))
            else:
                power, mean = MR._weight_power(m), float(y.mean()) if k else 0.0
                if power is not None and not mean:
                    raise ValueError("weights by the predicted Y need a model with an intercept or a term")
                score = float(((y - mean) ** 2).sum()) / (1.0 if power is None else abs(mean) ** power)
                return {"free": k, "score": score, "df": n - k, "aicc": MR._aicc(n * math.log(score / n), n, k + 1)}
        return {"free": k, "score": score, "df": n - k, "aicc": MR._aicc(2 * score, n, k)}

    def log_p(self, small: dict, large: dict) -> float:
        """ln P of the terms the larger model has more."""
        q = large["free"] - small["free"]
        gain = max(0.0, small["score"] - large["score"])
        if self.kind == "linear":
            return float(stats.f.logsf(gain / q / (large["score"] / large["df"]), q, large["df"]))
        return float(stats.chi2.logsf(2 * gain, q))


def _number(aicc) -> float:
    return math.inf if isinstance(aicc, str) or aicc is None else float(aicc)


def choose(analysis_class: str, params: dict, columns, titles, terms, start=(), direction: str = BOTH,
           criterion: str = AIC, enter: float = 0.05, leave: float = 0.10) -> tuple[list[list], list[Step]]:
    """The terms chosen among `terms` ([[componentType, [variables]]...], in the model's order) and the steps
    taken. start: the terms the search in both directions starts from (forward: none, backward: all)."""
    if not terms:
        raise ValueError("choosing terms: no candidates")
    if criterion == PVALUE and direction == BOTH and leave < enter:
        raise ValueError("choosing terms: the P value to remove a term must not be below the one to add it")
    intercept = TM.has_intercept(params["model"].get("modelDef")) and analysis_class != "MULTIPLE_COX_REGRESSION"
    terms = [[k, list(vs)] for k, vs in terms]
    available = {_key(t) for t in terms}
    fits = _Fits(analysis_class, params, columns, titles, terms, intercept)
    began = {_key(t) for t in start} & available
    inside = {FORWARD: set(), BACKWARD: set(available)}.get(direction, began)
    if direction == BOTH:  # with what its terms are built on
        for t in terms:
            if _key(t) in began:
                inside |= parents(t) & available

    def model(keys) -> list[list]:
        return [t for t in terms if _key(t) in keys]

    def name(t) -> str:
        return TM.label({"componentType": t[0], "variables": [{"col": {"idx": i}} for i in t[1]]}, titles)

    now = fits(model(inside))
    if now is None or (criterion == AIC and math.isinf(_number(now["aicc"])) and inside):
        why = fits.why if now is None else "too few rows for so many terms"
        raise ValueError(f"the model to start from cannot be used ({why}): start from no term, or choose fewer candidates")
    steps = [Step("Start", "every candidate" if direction == BACKWARD else ", ".join(map(name, model(inside))) or "no term",
                  now["aicc"] if not isinstance(now["aicc"], str) else None, None, len(inside))]
    seen = {frozenset(inside)}
    while True:
        unusable: dict[str, list[str]] = {}  # why -> the candidates that cannot be added to this model
        moves = []  # (its measure: the lower the better, action, term, fit, P)
        for t in terms:
            key = _key(t)
            if key in inside:
                if direction == FORWARD or any(key in parents(o) for o in model(inside)):
                    continue
                got = fits(model(inside - {key}))
                if got is None or got["free"] == now["free"]:
                    continue
                lp = fits.log_p(got, now)
                measure = _number(got["aicc"]) if criterion == AIC else -lp
                good = measure < _number(now["aicc"]) if criterion == AIC else lp > math.log(leave)
                action = "Removed"
            else:
                if direction == BACKWARD or not parents(t) & available <= inside:
                    continue
                got = fits(model(inside | {key}))
                if got is None:
                    unusable.setdefault(fits.reasons[frozenset(inside | {key})], []).append(name(t))
                    continue
                if got["free"] == now["free"]:
                    continue
                lp = fits.log_p(now, got)
                measure = _number(got["aicc"]) if criterion == AIC else lp
                good = measure < _number(now["aicc"]) if criterion == AIC else lp < math.log(enter)
                action = "Added"
            if good and frozenset(inside ^ {key}) not in seen:
                moves.append((criterion == PVALUE and action == "Added", measure, len(moves), action, t, got, lp))
        if not moves:
            steps += [Step(f"Not tried: {why}", ", ".join(ts), None, None, len(inside)) for why, ts in unusable.items()]
            return model(inside), steps
        # by P value a term that has lost its use leaves before another one enters
        _, _, _, action, t, now, lp = min(moves)
        inside = inside ^ {_key(t)}
        seen.add(frozenset(inside))
        steps.append(Step(action, name(t), None if isinstance(now["aicc"], str) else now["aicc"], math.exp(lp), len(inside)))
