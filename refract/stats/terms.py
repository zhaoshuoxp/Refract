"""The terms of a multiple regression's model (`model.modelDef`, one entry {componentType, variables}
per term), as columns of the design matrix. Names and rules as Prism 11.1 keeps and computes them (E-reg):

  INTERCEPT               the constant
  ADDITIVE                a variable itself (a categorical one: an indicator per level but the reference)
  MULTIPLICATIVE          the product of two or three variables; the same variable twice is its square
  TRANSFORM_X2, _X3, _SQRT, _LN, _LOG10, _EXP    a function of one variable
"""

from __future__ import annotations

import itertools
import math

TRANSFORMS = {  # componentType -> (label, function)
    "TRANSFORM_X2": ("{}^2", lambda v: v * v),
    "TRANSFORM_X3": ("{}^3", lambda v: v * v * v),
    "TRANSFORM_SQRT": ("sqrt({})", math.sqrt),
    "TRANSFORM_LN": ("ln({})", math.log),
    "TRANSFORM_LOG10": ("log({})", math.log10),
    "TRANSFORM_EXP": ("exp({})", math.exp),
}
KNOWN = {"INTERCEPT", "ADDITIVE", "MULTIPLICATIVE", *TRANSFORMS}
MAX_FACTORS = 3  # Prism drops a product of four variables


def kind(comp: dict) -> str:
    return comp.get("componentType", "ADDITIVE")


def variables(comp: dict) -> list[int]:
    """The table's variables of a term, by their index."""
    return [((v or {}).get("col") or {}).get("idx") for v in comp.get("variables") or []]


def used(comps) -> list[int]:
    """The variables of the terms, each once, in the order they appear."""
    return list(dict.fromkeys(i for c in comps for i in variables(c)))


def predictors(model_def) -> list[dict]:
    """The terms but the intercept; an entry that is no term Prism keeps is refused."""
    out = [c for c in model_def or [] if kind(c) != "INTERCEPT"]
    for c in out:
        n, k = len(variables(c)), kind(c)
        if k not in KNOWN:
            raise NotImplementedError(f"a model term of the type {k}")
        if (n != 1) if k != "MULTIPLICATIVE" else not 2 <= n <= MAX_FACTORS:
            raise ValueError(f"a model term has {n} variables: an interaction takes two or three, every other term one")
    return out


def has_intercept(model_def) -> bool:
    return any(kind(c) == "INTERCEPT" for c in model_def or [])


def label(comp: dict, titles) -> str:
    """A term's name: "A", "A : B", "ln(A)"."""
    names = [titles[i] for i in variables(comp)]
    k = kind(comp)
    return TRANSFORMS[k][0].format(names[0]) if k in TRANSFORMS else " : ".join(names)


def _is_blank(v) -> bool:
    return v is None or v == ""


def _same(a, b) -> bool:
    """Whether two levels are one number, whatever each is kept as (1, "1", "1.0")."""
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def coding(i: int, columns, info) -> list[tuple[str, object]] | None:
    """A categorical variable's levels but the reference one, as (text in brackets, value); None for a
    continuous variable."""
    k = next((v for v in info or [] if ((v.get("variable") or {}).get("col") or {}).get("idx") == i), {})
    if k.get("variableType", "CONTINUOUS") != "CATEGORICAL":
        return None
    levels = list(dict.fromkeys(v for v in columns[i] if not _is_blank(v)))  # entry order
    if not levels:
        return []
    how = k.get("referenceLevelType", "AUTO_FIRST_LEVEL")  # AUTO_FIRST_LEVEL, AUTO_LAST_LEVEL or MANUAL (E-reg)
    ref = levels[0] if how == "AUTO_FIRST_LEVEL" else levels[-1] if how == "AUTO_LAST_LEVEL" \
        else k.get("referenceLevelValue", levels[0])
    ref = next((v for v in levels if v == ref or _same(v, ref)), None)
    if ref is not None:
        levels.remove(ref)
        levels.insert(0, ref)
    return [(f"[{lv}]", lv) for lv in levels[1:]]


def _parts(i: int, columns, titles, info) -> list[tuple[str, list]]:
    """The columns a variable enters the model with: itself, or an indicator per level."""
    levels, vals = coding(i, columns, info), columns[i]
    if levels is None:
        return [(titles[i], [None if _is_blank(v) else float(v) for v in vals])]
    return [(titles[i] + text, [None if _is_blank(v) else (1.0 if v == lv else 0.0) for v in vals]) for text, lv in levels]


def _transformed(k: str, name: str, col: list) -> tuple[str, list]:
    text, f = TRANSFORMS[k]
    title, out = text.format(name), []
    for r, v in enumerate(col):
        try:
            out.append(None if v is None else f(v))
        except (ValueError, OverflowError):
            raise ValueError(f"{title} has no value in row {r + 1}, where {name} is {v:g}: "
                             "remove the term, or exclude that row") from None
    return title, out


def term_columns(comp: dict, columns, titles, info) -> list[tuple[str, list]]:
    """(name, values) of each column of one term. A product of categorical variables has a column per
    combination of their levels, the last variable's changing fastest."""
    k = kind(comp)
    parts = [_parts(i, columns, titles, info) for i in variables(comp)]
    if k in TRANSFORMS:
        return [_transformed(k, name, col) for name, col in parts[0]]
    out = []
    for combo in itertools.product(*parts):
        cols = [c for _, c in combo]
        vals = cols[0] if len(cols) == 1 else \
            [None if any(v is None for v in row) else math.prod(row) for row in zip(*cols, strict=True)]
        out.append((" : ".join(n for n, _ in combo), vals))
    return out


def design(columns, titles, info, model_def) -> tuple[list[list], list[str]]:
    """-> (columns of the design matrix, their names), without the intercept."""
    cols, names = [], []
    for comp in predictors(model_def):
        for name, col in term_columns(comp, columns, titles, info):
            names.append(name)
            cols.append(col)
    return cols, names


def crossed_categories(comps, info) -> bool:
    """Whether a term multiplies two categorical variables (Prism then leaves out the F test per term)."""
    cat = {((v.get("variable") or {}).get("col") or {}).get("idx") for v in info or []
           if v.get("variableType") == "CATEGORICAL"}
    return any(kind(c) == "MULTIPLICATIVE" and sum(i in cat for i in variables(c)) > 1 for c in comps)
