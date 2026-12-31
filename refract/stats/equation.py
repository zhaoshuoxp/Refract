"""Prism user-equation language -> vectorised Python functions.

A definition is one or more lines "name = expression"; the line assigning Y gives the model, earlier
lines define intermediate variables. Names and functions are case-insensitive; every other name is a
parameter. Operators, tightest first: ^ (from the left, tighter than a minus before it:
-X^2 = -(X^2)), NOT, * / MOD, + -, comparisons (1 or 0), AND, OR; ( ), [ ] and { } are the same;
AND, OR and NOT may also be written as functions. FUNCS lists the functions; "text" in double quotes is
a tail ("left", "right", "two") or a text result of IF. A semicolon starts a comment, and a backslash at
the end of a line continues it on the next one. A line may begin with the data sets it is for: <C>,
<A:D>, <A:J,3> (every third of them) or, with a ~, all the others (<~B>); the letters are the places of
the analysed data sets. (Compared with Prism 11.1, docs/format/findings.md, E-fit.)

The parser builds code from tokens that only references the equation's own names, so evaluation runs no
user-supplied code.
"""

from __future__ import annotations

import math
import re

import numpy as np

from . import equation_functions as fn
from ._scipy import special

_NUMBER = r"\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?"
_TOKEN = re.compile(rf"\s*(?:({_NUMBER})|([A-Za-z_][A-Za-z_0-9]*)|(<=|>=|<>|[-+*/^(),<>=\[\]{{}}])|(\"[^\"]*\"))")
_NAME = re.compile(r"[A-Za-z_]\w*")
_PREFIX = re.compile(r"<\s*(~?)\s*([A-Za-z]{1,3})\s*(?::\s*([A-Za-z]{1,3})\s*(?:,\s*(\d+)\s*)?)?>")

# name: code; the numpy ones above the line are analytic (complex-step derivatives)
FUNCS = {
    "exp": "np.exp", "ln": "np.log", "log": "np.log10", "log10": "np.log10", "log2": "np.log2", "sqrt": "np.sqrt",
    "sqr": "np.square", "sin": "np.sin", "cos": "np.cos", "tan": "np.tan", "arcsin": "np.arcsin", "arccos": "np.arccos",
    "arctan": "np.arctan", "atan": "np.arctan", "sinh": "np.sinh", "cosh": "np.cosh", "tanh": "np.tanh",
    "arcsinh": "np.arcsinh", "arccosh": "np.arccosh", "arctanh": "np.arctanh", "sum": "fn.total",
    # ---- not analytic
    "abs": "np.abs", "int": "np.trunc", "ceil": "np.ceil", "floor": "np.floor", "round": "fn.round_", "mod": "fn.mod",
    "sign": "np.sign", "sgn": "np.sign", "min": "fn.minimum", "max": "fn.maximum", "fact": "fn.fact",
    "arctan2": "np.arctan2", "rad": "np.radians", "deg": "np.degrees", "logit": "fn.logit",
    "normdist": "fn.normdist", "norminv": "fn.norminv", "normpdf": "fn.normpdf", "zdist": "fn.zdist", "zinv": "fn.zinv",
    "zpdf": "fn.zpdf", "tdist": "fn.tdist", "tinv": "fn.tinv", "tpdf": "fn.tpdf", "chidist": "fn.chidist",
    "chiinv": "fn.chiinv", "chisqc": "fn.chisqc", "fdist": "fn.fdist", "finv": "fn.finv", "fpdf": "fn.fpdf",
    "binomial": "fn.binomial", "erf": "special.erf", "erfc": "special.erfc", "probit": "fn.probit",
    "gamma": "special.gamma", "gammaln": "special.gammaln", "igamma": "special.gammainc", "igammac": "special.gammaincc",
    "psi": "special.digamma", "beta": "special.beta", "ibeta": "fn.ibeta", "besselj": "fn.besselj", "bessely": "fn.bessely",
    "besseli": "fn.besseli", "besselk": "fn.besselk", "hypgeometricm": "special.hyp1f1", "hypgeometricu": "special.hyperu",
    "hypgeometricf": "special.hyp2f1", "is_defined": "fn.is_defined", "perc": "fn.perc", "and": "fn.both", "or": "fn.either",
}
_ANALYTIC = set(list(FUNCS)[:list(FUNCS).index("abs")])
# how many values each takes, where it is not one (None: any number)
ARITY = {"round": (1, 2), "mod": (2, 2), "min": (1, None), "max": (1, None), "sum": (1, None), "arctan2": (2, 2),
         "normdist": (1, 4), "norminv": (1, 4), "normpdf": (1, 3), "zdist": (1, 2), "zinv": (1, 2), "tdist": (2, 2),
         "tinv": (2, 2), "tpdf": (2, 2), "chidist": (2, 2), "chiinv": (2, 2), "chisqc": (2, 2), "fdist": (3, 3),
         "finv": (3, 3), "fpdf": (3, 3), "binomial": (3, 3), "igamma": (2, 2), "igammac": (2, 2), "beta": (2, 2),
         "ibeta": (3, 3), "besselj": (2, 2), "bessely": (2, 2), "besseli": (2, 2), "besselk": (2, 2),
         "hypgeometricm": (3, 3), "hypgeometricu": (3, 3), "hypgeometricf": (4, 4), "and": (2, None), "or": (2, None),
         "if": (3, 3)}
CONSTS = {"pi": "np.pi"}
WORDS = {"mod", "and", "or", "not"}  # operators written as words
LONGEST = 13  # characters in a name (Prism's limit)
_OPEN, _CLOSE = {"(": "(", "[": "(", "{": "("}, {")": ")", "]": ")", "}": ")"}


class EquationError(ValueError):
    """What is wrong with an equation, in one line."""


def _tokens(s: str) -> list[str]:
    out, pos = [], 0
    s = s.strip()
    while pos < len(s):
        m = _TOKEN.match(s, pos)
        if not m or m.end() == pos:
            raise EquationError(f"cannot read {s[pos:pos + 12]!r}")
        tok = next(g for g in m.groups() if g is not None)
        out.append(_OPEN.get(tok) or _CLOSE.get(tok) or tok)
        pos = m.end()
    return out


class _Parser:
    """unknown: a list to collect the names that stand for nothing yet (a new equation's parameters)
    instead of refusing them."""

    def __init__(self, toks: list[str], names: dict[str, str], unknown: list[str] | None = None):
        self.t, self.i, self.names, self.unknown, self.analytic = toks, 0, names, unknown, True

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def word(self) -> str:
        return (self.peek() or "").lower()

    def take(self, want=None):
        tok = self.peek()
        if tok is None:
            raise EquationError(f"{want!r} is missing at the end" if want else "something is missing at the end")
        if want is not None and tok != want:
            raise EquationError(f"{want!r} is missing before {tok!r}")
        self.i += 1
        return tok

    def parse(self) -> str:
        e = self.either()
        tok = self.peek()
        if tok is not None:
            if tok == ")":
                raise EquationError("a bracket is closed that was not opened")
            if tok == "(" or _NAME.fullmatch(tok) or re.fullmatch(_NUMBER, tok):
                raise EquationError(f"an operator is missing before {tok!r} (write * to multiply)")
            raise EquationError(f"unexpected {tok!r}")
        return e

    def either(self) -> str:
        a = self.both()
        while self.word() == "or":
            self.take()
            a, self.analytic = f"fn.either({a}, {self.both()})", False
        return a

    def both(self) -> str:
        a = self.comparison()
        while self.word() == "and":
            self.take()
            a, self.analytic = f"fn.both({a}, {self.comparison()})", False
        return a

    def comparison(self) -> str:
        a = self.additive()
        ops = {"<": "<", ">": ">", "<=": "<=", ">=": ">=", "=": "==", "<>": "!="}
        if self.peek() in ops:
            op = ops[self.take()]
            self.analytic = False
            return f"(({a} {op} {self.additive()}) * 1.0)"
        return a

    def additive(self) -> str:
        a = self.multiplicative()
        while self.peek() in ("+", "-"):
            op = self.take()
            a = f"({a} {op} {self.multiplicative()})"
        return a

    def multiplicative(self) -> str:
        a = self.unary()
        while self.peek() in ("*", "/") or self.word() == "mod":
            op = self.take()
            if op.lower() == "mod":
                a, self.analytic = f"fn.mod({a}, {self.unary()})", False
            else:
                a = f"({a} {op} {self.unary()})"
        return a

    def unary(self) -> str:
        if self.peek() in ("-", "+"):
            op = self.take()
            return f"({op}{self.unary()})"
        if self.word() == "not":  # of the value that follows, not of a comparison without brackets (Prism)
            self.take()
            self.analytic = False
            return f"fn.negated({self.unary()})"
        return self.power()

    def power(self) -> str:
        out = self.atom()
        while self.peek() == "^":  # from the left, 2^3^2 = 64, as Prism (2^-3 is allowed)
            self.take()
            sign = ""
            while self.peek() in ("-", "+"):
                sign += self.take()
            out = f"np.power({out}, {sign}{self.atom()})"
        return out

    def atom(self) -> str:
        tok = self.take()
        if tok == "(":
            e = self.either()
            self.take(")")
            return e
        if re.fullmatch(_NUMBER, tok):
            return f"np.float64({float(tok)!r})"  # (1/0 is infinite, as with every other value)
        if tok.startswith('"'):  # a tail, or a text value (Select and transform: if(E<=100, "Normal", ...)), a literal
            self.analytic = False
            return repr(tok[1:-1])
        key = tok.lower()
        if self.peek() == "(" and (key in FUNCS or key == "if"):
            return self.call(tok, key)
        if key in self.names:
            return self.names[key]
        if key in CONSTS:
            return CONSTS[key]
        if not _NAME.fullmatch(tok):
            raise EquationError(f"unexpected {tok!r}")
        if self.peek() == "(":
            raise EquationError(f"{tok} is not a function (write * to multiply)")
        if key in FUNCS or key in WORDS or key == "if":
            raise EquationError(f"{tok} needs its values in brackets")
        if self.unknown is None:
            raise EquationError(f"unknown name {tok!r}")
        if len(tok) > LONGEST:
            raise EquationError(f"the name {tok!r} is longer than {LONGEST} characters")
        self.unknown.append(tok)
        self.names[key] = _safe(tok)
        return self.names[key]

    def call(self, tok: str, key: str) -> str:
        self.take("(")
        args = [self.either()]
        while self.peek() == ",":
            self.take()
            args.append(self.either())
        self.take(")")
        lo, hi = ARITY.get(key, (1, 1))
        if len(args) < lo or (hi is not None and len(args) > hi):
            want = f"{lo} or more" if hi is None else str(lo) if lo == hi else f"{lo} to {hi}"
            raise EquationError(f"{tok.upper()} takes {want} value{'' if want == '1' else 's'}, not {len(args)}")
        if key in ("normdist", "norminv", "zdist", "zinv") and args[-1][0] in "'\"" and args[-1][1:-1].lower() not in fn.TAILS:
            raise EquationError(f'{tok.upper()}: the tail is "left", "right" or "two", not {args[-1]}')
        if key not in _ANALYTIC:
            self.analytic = False
        if key == "if":
            return f"np.where({args[0]}, {args[1]}, {args[2]})"
        return f"{FUNCS[key]}({', '.join(args)})"


def _safe(name: str) -> str:
    return "v_" + re.sub(r"\W", "_", name.lower())


def _place(letters: str) -> int:
    n = 0
    for c in letters.upper():
        n = n * 26 + ord(c) - 64
    return n - 1


class _Line:
    """One assignment: name, expression, and the data sets it is for."""

    def __init__(self, text: str):
        self.text, m = text, _PREFIX.match(text)
        self.first = self.last = None
        self.step, self.but = 1, False
        if m:
            self.but, self.first = m[1] == "~", _place(m[2])
            self.last = _place(m[3]) if m[3] else self.first
            self.step = max(int(m[4] or 1), 1)
            text = text[m.end():]
            if self.last < self.first:
                raise EquationError(f"{m[0]} names no data set")
        elif text.lstrip().startswith("<"):
            raise EquationError(f"cannot read the data sets in {text[:text.find('>') + 1] or text[:12]!r}")
        if "=" not in text:
            raise EquationError(f"{text.strip()!r} is not of the form name = expression")
        lhs, self.rhs = text.split("=", 1)
        self.name = lhs.strip()
        self.key = self.name.lower()
        if not _NAME.fullmatch(self.name):
            raise EquationError(f"{self.name!r} is not a name that can be given a value" if self.name else
                                f"a name is missing before = in {text.strip()!r}")
        if self.key == "x" or self.key in CONSTS or self.key in WORDS:
            raise EquationError(f"{self.name} cannot be given a value")
        if not self.rhs.strip():
            raise EquationError(f"nothing after = in {text.strip()!r}")

    def applies(self, d: int) -> bool:
        if self.first is None:
            return True
        return (self.first <= d <= self.last and (d - self.first) % self.step == 0) != self.but

    def shares(self, other: _Line) -> bool:
        """Whether some data set gets both lines."""
        top = max(self.last or 0, other.last or 0) + max(self.step, other.step) + 1
        return any(self.applies(d) and other.applies(d) for d in range(top + 1))


def _lines(definition: str) -> list[_Line]:
    text = re.sub(r"\r\n?", "\n", definition)
    text = "\n".join(_uncommented(ln) for ln in text.split("\n"))
    text = re.sub(r"\\[ \t]*\n", " ", text)
    out = [_Line(ln.strip()) for ln in text.split("\n") if ln.strip()]
    if not out:
        raise EquationError("there is no equation")
    for i, ln in enumerate(out):
        if any(ln.key == o.key and ln.shares(o) for o in out[:i]):  # Prism: INVALID_EQUATION
            raise EquationError(f"{ln.name} is given a value twice for the same data set")
    if not any(ln.key == "y" for ln in out):
        raise EquationError("no line gives Y a value (Y = ...)")
    return out


def _uncommented(line: str) -> str:
    quoted = False
    for i, c in enumerate(line):
        quoted ^= c == '"'
        if c == ";" and not quoted:
            return line[:i]
    return line


class Model:
    """A compiled equation: model(x, params_vector) -> y. data_set: the place of the data set among the
    analysed ones, for the lines that begin with the data sets they are for."""

    def __init__(self, definition: str, parameters: list[str], data_set: int = 0):
        self.parameters = list(parameters)
        lines = _lines(definition)
        assigned = {ln.key for ln in lines}
        names = {p.lower(): _safe(p) for p in parameters if p.lower() not in assigned}
        names["x"] = "x"
        body, y_expr, self.analytic = [], None, True
        for ln in lines:
            if not ln.applies(data_set):
                continue
            p = _Parser(_tokens(ln.rhs), names)
            code = p.parse()
            self.analytic &= p.analytic
            if ln.key == "y":
                y_expr = code
            else:
                names[ln.key] = _safe(ln.name)
                body.append(f"    {_safe(ln.name)} = {code}")
        if y_expr is None:
            raise EquationError(f"no line gives Y a value for data set {_letter(data_set)}")
        unpack = "".join(f"    {_safe(p)} = p[{i}]\n" for i, p in enumerate(self.parameters))
        src = "def f(x, p):\n" + unpack + "\n".join(body) + ("\n" if body else "") + f"    return {y_expr} + 0 * x\n"
        ns: dict = {"np": np, "fn": fn, "special": special}
        exec(compile(src, "<equation>", "exec"), ns)  # noqa: S102 - code generated from parsed tokens only
        self._f = ns["f"]
        self.source = src
        _numbers(definition, lambda: self(np.ones(2), np.ones(len(self.parameters))))

    def __call__(self, x, p):
        with np.errstate(all="ignore"):
            return self._f(np.asarray(x, float), np.asarray(p, float))

    def gradient(self, x, p, k: int):
        """d model / d p[k] at x by the complex step (exact to rounding, no cancellation: a line's
        intercept and slope stay distinguishable with X on an offset of 1e8), or None when the
        equation is not analytic or the step leaves the real domain. p: a vector, or a column of
        parameters for each X."""
        if not self.analytic:
            return None
        p = np.asarray(p, float).astype(complex)
        h = 1e-30 * np.maximum(np.abs(p[k].real), 1.0)
        p[k] += 1j * h
        with np.errstate(all="ignore"):
            v = np.asarray(self._f(np.asarray(x, float).astype(complex), p))
        d = v.imag / h
        if not np.all(np.isfinite(d)) or not np.all(np.isfinite(v.real)):
            return None
        return np.broadcast_to(d, np.shape(x)).astype(float)


def _numbers(definition: str, value, texts: bool = False) -> None:
    """Refuse an equation with a text where a number is needed (IF(X>1, "a", 2) * A): it can be compiled, but
    has no value. texts: its value may be a text itself (IF(X>1, "a", "b"))."""
    if '"' in definition or "'" in definition:
        try:
            v = value()
            if not texts:
                np.asarray(v, float)
        except (TypeError, ValueError):
            raise EquationError("a text stands where a number is needed") from None


def _letter(i: int) -> str:
    s, i = "", i + 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def expression(definition: str, parameters: list[str], texts: bool = False):
    """Compile a transform such as "10^logEC50" -> f(params_vector). texts: it may give a text."""
    names = {p.lower(): f"p[{i}]" for i, p in enumerate(parameters)}
    parser = _Parser(_tokens(definition), names)
    code = parser.parse()
    ns: dict = {"np": np, "fn": fn, "special": special}
    exec(compile(f"def g(p):\n    return {code}\n", "<transform>", "exec"), ns)  # noqa: S102 - parsed tokens only
    ns["g"].analytic = parser.analytic
    _numbers(definition, lambda: ns["g"](np.ones(len(parameters))), texts)
    return ns["g"]


def slope(g, p, i: int, unit: float = 0.0) -> float:
    """d g / d p[i] of an expression at p (unit: a change of p[i] that matters, where p[i] is about 0)."""
    p = np.asarray(p, float)
    with np.errstate(all="ignore"):
        there = math.isfinite(float(g(p)))
    if g.analytic and there:  # the complex step: exact to rounding
        z = p.astype(complex)
        h = 1e-30 * max(abs(p[i]), 1.0)
        z[i] += 1j * h
        with np.errstate(all="ignore"):
            v = complex(g(z))
        if math.isfinite(v.real) and math.isfinite(v.imag):
            return v.imag / h
    h = 1e-7 * (max(abs(p[i]), 1e-3 * unit) or 1e-8)
    a, b = p.copy(), p.copy()
    a[i] += h
    b[i] -= h
    with np.errstate(all="ignore"):
        return (float(g(a)) - float(g(b))) / (2 * h)


def problem(equation: dict, sets=(0,)) -> str | None:
    """What is wrong with a stored equation (model.equation) for these data sets of the table (by index),
    in one line; None: nothing."""
    try:
        names = [str(p) for p in equation.get("parameters") or []]
        for d in sets:
            Model(str(equation.get("definition") or ""), names, d)
        for t in equation.get("transforms") or []:
            try:
                expression(str(t.get("definition") or ""), names)
            except EquationError as e:
                raise EquationError(f"{t.get('name') or 'reported value'}: {e}") from None
    except EquationError as e:
        return str(e)
    return None


def parts(definition: str) -> tuple[list[str], list[str]]:
    """(parameters, intermediate variables) of a typed equation, in order of appearance. EquationError:
    what is wrong with it."""
    lines = _lines(definition)
    unknown: list[str] = []
    names = {"x": "x"}
    middle: list[str] = []
    for ln in lines:
        own = dict(names)
        found: list[str] = []
        _Parser(_tokens(ln.rhs), own, found).parse()
        for nm in found:
            if nm.lower() == "y":
                raise EquationError("Y is what the equation computes: it cannot be used in it")
            if any(o.key == nm.lower() for o in lines):
                raise EquationError(f"{nm} is used before the line that gives it a value")
            if len(nm) > LONGEST:
                raise EquationError(f"the name {nm!r} is longer than {LONGEST} characters")
            if nm.lower() not in {u.lower() for u in unknown}:
                unknown.append(nm)
        if ln.key != "y":
            if len(ln.name) > LONGEST:
                raise EquationError(f"the name {ln.name!r} is longer than {LONGEST} characters")
            if ln.key in {u.lower() for u in unknown}:
                raise EquationError(f"{ln.name} is used before the line that gives it a value")
            if ln.key not in {m.lower() for m in middle}:
                middle.append(ln.name)
            names[ln.key] = _safe(ln.name)
    return unknown, middle


def parameter_names(definition: str) -> list[str]:
    """The parameters of a typed equation (see parts), which can be computed. EquationError: it cannot be read."""
    out = parts(definition)[0]
    Model(definition, out)
    return out
