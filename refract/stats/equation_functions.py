"""The functions of Prism's equation language beyond numpy's own (refract.stats.equation).

Each takes arrays or numbers and works element by element; where a function has no value the result is
NaN. Prism 11.1's own values were compared over a range of arguments (docs/format/findings.md, E-fit);
the choices that differ from the usual conventions are noted at each function."""

from __future__ import annotations

import numpy as np

from ._scipy import special, stats

TAILS = ("left", "right", "two")


def round_(x, digits=0.0):
    """Halves away from zero; a negative number of decimals counts as none (Prism)."""
    f = 10.0 ** np.maximum(np.trunc(digits), 0.0)
    return np.sign(x) * np.floor(np.abs(x) * f + 0.5) / f


def mod(a, b):
    """The remainder with the divisor's sign (-1.5 MOD 2 = 0.5)."""
    return np.mod(a, b)


def maximum(*v):
    out = v[0]
    for u in v[1:]:
        out = np.maximum(out, u)
    return out


def minimum(*v):
    out = v[0]
    for u in v[1:]:
        out = np.minimum(out, u)
    return out


def total(*v):
    return sum(v[1:], v[0])


def fact(n):
    return special.factorial(np.floor(np.asarray(n, float)))


def logit(p):
    return np.log(np.asarray(p, float) / (1 - np.asarray(p, float)))


# ------------------------------------------------------------ distributions
def normdist(x, mean=0.0, sd=1.0, tail="left"):
    z = (np.asarray(x, float) - mean) / np.where(np.asarray(sd, float) > 0, sd, np.nan)
    return zdist(z, tail)


def zdist(z, tail="left"):
    """tail: one of TAILS; anything else has no value (Prism)."""
    t = str(tail).lower()
    return (stats.norm.cdf(z) if t == "left" else stats.norm.sf(z) if t == "right" else
            2 * stats.norm.sf(np.abs(z)) if t == "two" else np.full(np.shape(z), np.nan))


def norminv(p, mean=0.0, sd=1.0, tail="right"):
    """Unlike NORMDIST and ZINV, the right tail unless told otherwise (Prism)."""
    return mean + np.asarray(sd, float) * zinv(p, tail)


def zinv(p, tail="left"):
    t = str(tail).lower()
    return (stats.norm.ppf(p) if t == "left" else stats.norm.isf(p) if t == "right" else
            stats.norm.isf(np.asarray(p, float) / 2) if t == "two" else np.full(np.shape(p), np.nan))


def normpdf(x, mean=0.0, sd=1.0):
    return stats.norm.pdf(x, mean, sd)


def zpdf(z):
    return stats.norm.pdf(z)


def tdist(t, df):
    """One tail, the same for -t as for t (Prism)."""
    return stats.t.sf(np.abs(t), df)


def tinv(p, df):
    return stats.t.isf(np.asarray(p, float) / 2, df)


def tpdf(t, df):
    return stats.t.pdf(t, df)


def chidist(x, df):
    return stats.chi2.sf(x, df)


def chiinv(p, df):
    return stats.chi2.isf(p, df)


def chisqc(x, df):
    return stats.chi2.cdf(x, df)


def fdist(f, dfn, dfd):
    return stats.f.sf(f, dfn, dfd)


def finv(p, dfn, dfd):
    return stats.f.isf(p, dfn, dfd)


def fpdf(f, dfn, dfd):
    return stats.f.pdf(f, dfn, dfd)


def binomial(k, n, p):
    """The chance of k or more of n."""
    return stats.binom.sf(np.asarray(k, float) - 1, n, p)


def probit(p):
    return stats.norm.ppf(p) + 5


# ------------------------------------------------------------ special functions
def _whole(n):
    """A Bessel function's order: a whole number (Prism has no value for others)."""
    n = np.asarray(n, float)
    return np.where(n == np.round(n), n, np.nan)


def besselj(n, x):
    return special.jv(_whole(n), x)


def bessely(n, x):
    return special.yv(_whole(n), x)


def besseli(n, x):
    return special.iv(_whole(n), x)


def besselk(n, x):
    return special.kv(_whole(n), x)


def ibeta(a, b, x):
    return special.betainc(a, b, x)


def is_defined(x):
    return np.isfinite(np.asarray(x, float))


def perc(x):
    """x per cent."""
    return np.asarray(x, float) / 100


# ------------------------------------------------------------ logic: 1 or 0
def both(*v):
    out = True
    for u in v:
        out = np.logical_and(out, u)
    return out * 1.0


def either(*v):
    out = False
    for u in v:
        out = np.logical_or(out, u)
    return out * 1.0


def negated(v):
    return np.logical_not(v) * 1.0
