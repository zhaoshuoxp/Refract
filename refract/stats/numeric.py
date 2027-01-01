"""Shared numerical rules for every statistics module.

One implementation per rule, so that a correction reaches every analysis that relies on it:

* Spread. Raw entered values have no spread only when they are exactly equal (`no_spread`): a
  tolerance relative to the values themselves is not translation invariant. Values computed from
  entered numbers (differences, ratios, means) may differ in their last bits; `no_spread_derived`
  compares them against the rounding of the operands they came from.
* Centring. Means, sums of squares, cross products and residuals are formed after subtracting a
  value of the data (`reference`). The subtraction of two nearby doubles is exact, so a large common
  baseline (time stamps, 1e14 + small differences) never enters the rounding of the moments.
* Statuses. A quantity that cannot be estimated is reported as a status or as "undefined", never as
  a NaN or infinity inside a VALID result (`finite`).
* Differences. Whether the paired differences b - a have a spread is decided per pair
  (`differences_no_spread`): a difference that is not constant beyond the representation error of
  its own two operands is tested, however large the baseline. Rank tests rank the differences as
  entered (`entered_differences`), tying only differences whose operands' representation errors
  overlap.
* Sufficient statistics. `moments` returns n, centred mean, variance and offset for raw values, and
  the entered mean, SD and N for a `Summary` (a Mean/SD/N or Mean/SEM/N row), so summary tables are
  analysed from what was typed rather than from synthetic observations.

Analyses keep the Prism conventions documented in docs/experiments.md; these helpers only decide
when the numbers support a result at all and keep the arithmetic translation invariant.
"""

from __future__ import annotations

import math

import numpy as np

# a few ulps: how far apart values computed from the same entered numbers can be
DERIVED_ULPS = 8 * float(np.finfo(float).eps)


def reference(*arrays) -> float:
    """A value of the data (the first finite one): subtracting it from every value before means and
    sums keeps a large common baseline out of their rounding (translation invariance, E-audit5);
    0 without data. A `Summary` group's value is its entered mean."""
    for v in arrays:
        if isinstance(v, Summary):
            if v.n:
                return v.entered_mean
            continue
        v = np.asarray(v, float).ravel()
        v = v[np.isfinite(v)]
        if len(v):
            return float(v[0])
    return 0.0


def centered(values, ref: float | None = None) -> np.ndarray:
    """values - ref as floats (ref defaults to `reference(values)`)."""
    v = np.asarray(values, float)
    return v - (reference(v) if ref is None else ref)


def stored(x):
    """A computed number as Prism stores it: a finite float as it is, an infinity as "+inf" / "-inf",
    NaN (0/0, a quantity with no value) as "undefined" (never a float NaN or inf in a result)."""
    x = float(x)
    if math.isfinite(x):
        return x
    return "undefined" if math.isnan(x) else ("+inf" if x > 0 else "-inf")


def no_spread(d) -> bool:
    """Raw values without spread: every value exactly equal. 0.1 x 3 is SD_ZERO in Prism (E-audit4)
    although its binary mean is 0.10000000000000002 and its computed variance is not exactly 0; an
    exact comparison, unlike a tolerance relative to the values, is translation invariant
    ([-5, 0, 5] + 1e13 keeps its variance of 25 in Prism, E-audit5)."""
    d = np.asarray(d, float)
    return len(d) > 0 and float(np.ptp(d)) == 0


def no_spread_derived(d, scale: float) -> bool:
    """Computed values (paired differences, log ratios) without spread: equal up to a few ulps of the
    operands they were computed from (scale: the largest magnitude of those operands), not of the
    result. Log ratios such as log 1 - log 2 and log 2 - log 4 differ in the last bit and Prism calls
    them SD_ZERO (E-audit3); differences of values on a large baseline keep their spread (E-audit5)."""
    d = np.asarray(d, float)
    return len(d) > 0 and float(np.ptp(d)) <= DERIVED_ULPS * scale


def differences_scale(a, b) -> float:
    """The operand scale of the differences b - a (no_spread_derived)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(max(np.abs(a).max(initial=0.0), np.abs(b).max(initial=0.0)))


def log_ratio_scale(lr) -> float:
    """The operand scale of log ratios: a ratio's relative rounding is an absolute error of its log."""
    return 1.0 + float(np.abs(np.asarray(lr, float)).max(initial=0.0))


# entered numbers agree to 12 significant digits at most: differences further apart than this, relative
# to their size, are distinct however their operands were rounded (the Wilcoxon ties Prism reports for
# decimals, verified, and exactly representable data on a large baseline, H10)
DIFFERENCE_REL = 1e-12


def _half_ulp(v: np.ndarray) -> np.ndarray:
    """Half the spacing of doubles at each |v|: the most an entered decimal moves when it is stored."""
    return np.abs(np.spacing(np.abs(v))) / 2


def differences_no_spread(a, b) -> bool:
    """Paired differences b - a without spread, decided per pair: they are consistent with one constant
    difference of the numbers as entered (each stored double within half an ulp of its entered value,
    the subtraction itself compared exactly), and they agree to DIFFERENCE_REL. 0.2 - 0.1, 1.2 - 1.1
    and 2.1 - 2.0 differ in their last bits only because 0.1 .. 2.1 are not binary fractions (no
    spread); exactly representable differences on a large baseline (1e14 + k/64, differences of 1..4
    sixty-fourths, H10) and decimals 0.1 apart there (differences 6/64 and 7/64, which Prism 11.1 also
    tests) keep their spread (E-audit6)."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if not len(a):
        return False
    d = b - a
    span = float(np.ptp(d))
    if span == 0:
        return True
    if span >= DIFFERENCE_REL * float(np.abs(d).max()):
        return False
    from fractions import Fraction

    r = _half_ulp(a) + _half_ulp(b)
    lo = max(Fraction(y) - Fraction(x) - Fraction(e) for x, y, e in zip(a, b, r, strict=True))
    hi = min(Fraction(y) - Fraction(x) + Fraction(e) for x, y, e in zip(a, b, r, strict=True))
    return lo < hi


def differences_kind(a, b) -> str | None:
    """How the paired differences b - a fail to vary, decided per pair (`differences_no_spread`):
    None when they vary, "zero" when every difference is 0 as entered (within its operands' half ulps),
    "flat" for a non-zero constant. Post tests of repeated measures use it as the paired t test does,
    so a 1e14 baseline in 1/64 steps neither hides a spread nor turns 1/64 into 0 (H10)."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if not len(a) or not differences_no_spread(a, b):
        return None
    tol = _half_ulp(a) + _half_ulp(b)
    return "zero" if bool(np.all(np.abs(b - a) <= tol)) else "flat"


def entered_differences(a, b) -> np.ndarray:
    """b - a for rank tests of differences (Wilcoxon), differences that are equal as entered made
    equal: two tie when they are closer than the sum of their operands' half ulps and agree to
    DIFFERENCE_REL. 0.3 - 0.1 and 0.5 - 0.3 tie (Prism's rank sums, verified); distinct values against
    a hypothetical 0 (1e14 + k/64) and distinct differences on a large baseline keep their order. Zero
    differences are exactly 0. Groups are anchored at their smallest magnitude, so a chain of near
    neighbours never merges values further apart."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    out = (b - a).astype(float)
    r = _half_ulp(a) + _half_ulp(b) + _half_ulp(out)  # and the subtraction's own rounding
    mag = np.abs(out)
    order = np.argsort(mag, kind="stable")
    start = 0
    for k in range(1, len(order) + 1):
        if k < len(order):
            i, j = order[start], order[k]
            gap = mag[j] - mag[i]
            if gap < r[i] + r[j] and gap < DIFFERENCE_REL * mag[j]:
                continue
        out[order[start:k]] = np.copysign(mag[order[start]], out[order[start:k]])
        start = k
    return out


class Moments(tuple):
    """n, mean, sample variance and the mean's offset from a reference value (`moments`)."""

    __slots__ = ()

    def __new__(cls, n: int, mean: float, var: float, offset: float):
        return tuple.__new__(cls, (n, mean, var, offset))

    n = property(lambda s: s[0])
    mean = property(lambda s: s[1])
    var = property(lambda s: s[2])  # n - 1 denominator; 0.0 without spread; nan below two values
    offset = property(lambda s: s[3])  # mean - ref, formed without the baseline


def number_title(v: float) -> str:
    """A number as a title: every digit of it, so that two different numbers never share one."""
    t = f"{v:.15g}"
    return t if float(t) == v else repr(float(v))


class Summary(list):
    """A group known by its entered mean, SD and N (Mean/SD/N or Mean/SEM/N tables). The moments are
    the entered ones, exactly (`moments`); the list holds N stand-in values with that mean and SD,
    centred on `frame` (value - frame), for routines that only take values (post tests): they keep the
    SD however large the mean, and their results are shifted back by the analysis (H09, E-audit6)."""

    def __init__(self, mean: float, sd: float, n: int, frame: float = 0.0):
        self.entered_mean, self.entered_sd, self.n, self.frame = float(mean), abs(float(sd)), int(n), float(frame)
        if self.n == 1:
            values = [self.entered_mean - self.frame]
        else:
            z = [j - (self.n - 1) / 2 for j in range(self.n)]  # centred, scaled to a sample SD of exactly 1
            s = math.sqrt(sum(v * v for v in z) / (self.n - 1))
            centre = self.entered_mean - self.frame
            values = [centre + self.entered_sd * v / s for v in z]
        super().__init__(values)

    def moments(self, ref: float | None = None) -> Moments:
        ref = self.entered_mean if ref is None else ref
        var = self.entered_sd ** 2 if self.n > 1 else math.nan
        return Moments(self.n, self.entered_mean, var, self.entered_mean - ref)


class Entered(list):
    """A data set entered as one mean per row ([[means]], as an ordinary data set's only subcolumn) with
    each row's SD (None: not given) and N (None: a table without N). A curve fit weights the means by them."""

    def __init__(self, means, sd=None, n=None):
        super().__init__([list(means)])
        self.sd = None if sd is None else list(sd)
        self.n = None if n is None else list(n)


def moments(values, ref: float | None = None) -> Moments:
    """n, mean, sample variance (exactly 0 without spread, `no_spread`) and the mean's offset from
    ref (default: `reference(values)`), all formed about a value of the data, so a large common
    baseline never enters the rounding (E-audit5); a `Summary` gives its entered moments."""
    if isinstance(values, Summary):
        return values.moments(ref)
    x = np.asarray([v for v in values if v is not None and math.isfinite(v)], float)
    n = len(x)
    ref = reference(x) if ref is None else ref
    if not n:
        return Moments(0, math.nan, math.nan, math.nan)
    c = x - ref
    off = float(c.mean())
    if n < 2:
        var = math.nan
    elif no_spread(x):
        var = 0.0
    else:
        var = float(((c - off) ** 2).sum() / (n - 1))
    return Moments(n, ref + off, var, off)


def finite(x) -> bool:
    """A real number that can be reported in a VALID result."""
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False
