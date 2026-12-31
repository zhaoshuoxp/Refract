"""Normality and lognormality tests per column (Prism: NORMALITY_TESTS).

Tests: D'Agostino-Pearson omnibus K2, Anderson-Darling A2, Shapiro-Wilk W,
Kolmogorov-Smirnov (Lilliefors distance, Dallal-Wilkinson P, "> 0.10" above
0.1, decided above alpha 0.1 from a simulated Lilliefors table), plus the relative likelihood of a normal vs a lognormal fit. Result keys
follow Prism's results.json.
"""

from __future__ import annotations

import math

import numpy as np

from ._scipy import stats
from .descriptive import describe
from .numeric import centered, moments


def _p(value: float, alpha: float, state: str = "P_VALUE_EQUAL") -> dict:
    return {"value": float(value), "level": alpha, "isSignificant": bool(value < alpha), "state": state}


def _skew_z(b1: float, n: int) -> float:
    """D'Agostino's (1970) normal score of the sample skewness b1 (D'Agostino, Belanger & D'Agostino
    1990). b1 = 0 scores 0: SciPy's skewtest scores it as if b1 were 1 (it replaces y = 0 by 1), which
    Prism does not (values 0..11: Prism's K2 1.310727 is the kurtosis score alone, E-audit6)."""
    y = b1 * math.sqrt((n + 1) * (n + 3) / (6.0 * (n - 2)))
    beta2 = 3.0 * (n * n + 27 * n - 70) * (n + 1) * (n + 3) / ((n - 2.0) * (n + 5) * (n + 7) * (n + 9))
    w2 = -1 + math.sqrt(2 * (beta2 - 1))
    delta = 1 / math.sqrt(0.5 * math.log(w2))
    a = math.sqrt(2.0 / (w2 - 1))
    return delta * math.asinh(y / a)


def _kurtosis_z(b2: float, n: int) -> float:
    """Anscombe & Glynn's (1983) normal score of the sample kurtosis b2 (as SciPy's kurtosistest)."""
    e = 3.0 * (n - 1) / (n + 1)
    var = 24.0 * n * (n - 2) * (n - 3) / ((n + 1) ** 2 * (n + 3) * (n + 5))
    x = (b2 - e) / math.sqrt(var)
    sb1 = 6.0 * (n * n - 5 * n + 2) / ((n + 7) * (n + 9)) * math.sqrt(6.0 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3)))
    a = 6.0 + 8.0 / sb1 * (2.0 / sb1 + math.sqrt(1 + 4.0 / sb1 ** 2))
    denom = 1 + x * math.sqrt(2 / (a - 4.0))
    if denom == 0:
        return math.nan
    term2 = math.copysign(((1 - 2 / a) / abs(denom)) ** (1 / 3), denom)
    return (1 - 2 / (9.0 * a) - term2) / math.sqrt(2 / (9.0 * a))


def dagostino_pearson(x: np.ndarray, alpha: float) -> dict:
    """D'Agostino-Pearson omnibus K2 = Z(skewness)^2 + Z(kurtosis)^2, chi-square with 2 df; the moments
    about the mean of values centred on one of them (H12)."""
    n = len(x)
    c = centered(x)
    c = c - c.mean()
    m2, m3, m4 = (float(np.mean(c ** k)) for k in (2, 3, 4))
    if not m2 ** 2 > 0:  # no scatter
        return {"status": "INVALID"}
    k2 = _skew_z(m3 / m2 ** 1.5, n) ** 2 + _kurtosis_z(m4 / m2 ** 2, n) ** 2
    if not math.isfinite(k2):
        return {"status": "INVALID"}
    return {"status": "VALID", "K2": float(k2), "pValue": _p(stats.chi2.sf(k2, 2), alpha)}


AD_P_ZERO = 10.0  # corrected A2 from which Prism's P is 0 (verified: 9.967 -> 4.49e-24, 10.035 -> 0)


def anderson_darling(x: np.ndarray, alpha: float) -> dict:
    x = centered(x)  # location-free: values about one of them keep a large baseline out (H12)
    n = len(x)
    z = np.sort((x - x.mean()) / x.std(ddof=1))
    cdf = stats.norm.cdf(z)
    i = np.arange(1, n + 1)
    with np.errstate(divide="ignore"):
        a2 = float(-n - np.sum((2 * i - 1) * (np.log(cdf) + np.log1p(-cdf[::-1]))) / n)
    if not math.isfinite(a2):  # a CDF of exactly 0 or 1 (a far outlier): Prism reports no statistic
        return {"status": "INVALID"}
    a = a2 * (1 + 0.75 / n + 2.25 / n ** 2)  # D'Agostino & Stephens (1986) correction
    if a >= AD_P_ZERO:
        p = 0.0  # beyond the approximation's range (it turns upward near a = 153): Prism reports 0
    elif a >= 0.6:
        p = math.exp(1.2937 - 5.709 * a + 0.0186 * a * a)
    elif a >= 0.34:
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a * a)
    elif a >= 0.2:
        p = 1 - math.exp(-8.318 + 42.796 * a - 59.938 * a * a)
    else:
        p = 1 - math.exp(-13.436 + 101.14 * a - 223.73 * a * a)
    return {"status": "VALID", "A2": a2, "pValue": _p(min(1.0, max(0.0, p)), alpha)}


def shapiro_wilk(x: np.ndarray, alpha: float) -> dict:
    w, p = stats.shapiro(centered(x))  # location-free (H12)
    if len(x) == 3:  # exact n = 3 formula with Prism's 7-digit constants for 6/pi and pi/3 (verified)
        p = min(1.0, max(0.0, 1.909859 * (math.asin(math.sqrt(w)) - 1.047198)))
    return {"status": "VALID", "W": float(w), "pValue": _p(p, alpha)}


# Lilliefors' distribution by simulation (tools/lilliefors_table.py --reps 400000 --seed 20261215): for
# each n, sqrt(n) D exceeded with probability P. Used only to decide a test at a significance level
# above 0.10, where Prism's own report "P > 0.10" is no decision (H30, E-audit6).
LILLIEFORS_P = (0.1, 0.12, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
LILLIEFORS_N = (5, 6, 7, 8, 9, 10, 12, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 1000)
LILLIEFORS_Q = (  # sqrt(n) D exceeded with probability P, per n
    (0.7126, 0.6971, 0.6764, 0.6470, 0.6205, 0.5958, 0.5534, 0.5214, 0.4938, 0.4668, 0.4365, 0.3940, 0.3598, 0.3043),  # n = 5
    (0.7279, 0.7104, 0.6882, 0.6583, 0.6336, 0.6116, 0.5725, 0.5361, 0.5025, 0.4712, 0.4397, 0.4015, 0.3711, 0.3164),  # n = 6
    (0.7410, 0.7225, 0.6989, 0.6674, 0.6411, 0.6188, 0.5798, 0.5454, 0.5119, 0.4784, 0.4435, 0.4033, 0.3746, 0.3243),  # n = 7
    (0.7499, 0.7316, 0.7080, 0.6755, 0.6483, 0.6252, 0.5854, 0.5510, 0.5184, 0.4852, 0.4491, 0.4059, 0.3759, 0.3287),  # n = 8
    (0.7564, 0.7377, 0.7140, 0.6814, 0.6543, 0.6308, 0.5903, 0.5549, 0.5220, 0.4894, 0.4537, 0.4092, 0.3780, 0.3309),  # n = 9
    (0.7625, 0.7438, 0.7193, 0.6862, 0.6590, 0.6352, 0.5944, 0.5589, 0.5255, 0.4925, 0.4570, 0.4126, 0.3806, 0.3317),  # n = 10
    (0.7709, 0.7512, 0.7269, 0.6936, 0.6664, 0.6425, 0.6013, 0.5652, 0.5315, 0.4982, 0.4625, 0.4181, 0.3858, 0.3335),  # n = 12
    (0.7794, 0.7602, 0.7355, 0.7015, 0.6739, 0.6497, 0.6083, 0.5718, 0.5378, 0.5040, 0.4677, 0.4231, 0.3908, 0.3388),  # n = 15
    (0.7887, 0.7691, 0.7443, 0.7101, 0.6818, 0.6571, 0.6148, 0.5780, 0.5435, 0.5094, 0.4733, 0.4284, 0.3958, 0.3437),  # n = 20
    (0.7940, 0.7744, 0.7496, 0.7156, 0.6869, 0.6623, 0.6198, 0.5831, 0.5487, 0.5145, 0.4777, 0.4326, 0.3998, 0.3476),  # n = 25
    (0.7987, 0.7788, 0.7533, 0.7188, 0.6904, 0.6657, 0.6234, 0.5865, 0.5516, 0.5173, 0.4805, 0.4348, 0.4018, 0.3496),  # n = 30
    (0.8045, 0.7837, 0.7584, 0.7238, 0.6956, 0.6705, 0.6280, 0.5909, 0.5560, 0.5212, 0.4843, 0.4387, 0.4054, 0.3519),  # n = 40
    (0.8083, 0.7881, 0.7622, 0.7274, 0.6983, 0.6733, 0.6308, 0.5933, 0.5587, 0.5243, 0.4873, 0.4416, 0.4084, 0.3553),  # n = 50
    (0.8144, 0.7940, 0.7683, 0.7327, 0.7037, 0.6787, 0.6362, 0.5987, 0.5636, 0.5288, 0.4918, 0.4456, 0.4123, 0.3602),  # n = 75
    (0.8174, 0.7974, 0.7712, 0.7364, 0.7073, 0.6820, 0.6389, 0.6013, 0.5663, 0.5315, 0.4941, 0.4481, 0.4148, 0.3614),  # n = 100
    (0.8216, 0.8012, 0.7751, 0.7400, 0.7110, 0.6855, 0.6421, 0.6043, 0.5691, 0.5344, 0.4970, 0.4508, 0.4174, 0.3634),  # n = 150
    (0.8234, 0.8027, 0.7766, 0.7416, 0.7127, 0.6874, 0.6439, 0.6062, 0.5710, 0.5361, 0.4986, 0.4526, 0.4190, 0.3654),  # n = 200
    (0.8255, 0.8047, 0.7787, 0.7434, 0.7142, 0.6890, 0.6455, 0.6078, 0.5727, 0.5377, 0.5008, 0.4549, 0.4213, 0.3676),  # n = 300
    (0.8279, 0.8072, 0.7814, 0.7463, 0.7171, 0.6914, 0.6484, 0.6108, 0.5757, 0.5409, 0.5031, 0.4570, 0.4233, 0.3692),  # n = 500
    (0.8306, 0.8098, 0.7838, 0.7484, 0.7195, 0.6944, 0.6511, 0.6132, 0.5779, 0.5428, 0.5052, 0.4592, 0.4251, 0.3717),  # n = 1000
)


def lilliefors_p(d: float, n: int) -> float:
    """Upper-tail probability of the Lilliefors distance d for n values, from LILLIEFORS_Q: linear in
    P between the tabulated quantiles and in 1/sqrt(n) between tabulated n (the largest n beyond),
    within [0.10, 0.99] (outside: that bound)."""
    ns = np.array(LILLIEFORS_N, float)
    q = np.array(LILLIEFORS_Q)
    if n >= ns[-1]:
        row = q[-1]
    else:
        k = int(np.searchsorted(ns, n))
        if ns[k] == n or k == 0:
            row = q[k]
        else:
            w = (1 / math.sqrt(n) - 1 / math.sqrt(ns[k - 1])) / (1 / math.sqrt(ns[k]) - 1 / math.sqrt(ns[k - 1]))
            row = q[k - 1] + w * (q[k] - q[k - 1])
    s = math.sqrt(n) * d
    # row decreases with P: interpolate P over the reversed (increasing) quantiles
    return float(np.interp(s, row[::-1], np.array(LILLIEFORS_P)[::-1]))


def kolmogorov_smirnov(x: np.ndarray, alpha: float) -> dict:
    x = centered(x)  # location-free: values about one of them keep a large baseline out (H12)
    n = len(x)
    z = np.sort((x - x.mean()) / x.std(ddof=1))
    cdf = stats.norm.cdf(z)
    i = np.arange(1, n + 1)
    d = float(max((i / n - cdf).max(), (cdf - (i - 1) / n).max()))
    nn, dd = (n, d) if n <= 100 else (100, d * (n / 100) ** 0.49)
    p = math.exp(-7.01256 * dd * dd * (nn + 2.78019) + 2.99587 * dd * math.sqrt(nn + 2.78019) - 0.122119
                 + 0.974598 / math.sqrt(nn) + 1.67997 / nn)  # Dallal & Wilkinson (1986)
    if p > 0.1:
        # Prism reports "P > 0.10" (the approximation holds up to 0.10). That bound decides the test at
        # alpha <= 0.10 only; above, Lilliefors' distribution does (Prism 11.1 calls P > 0.10 significant
        # at alpha 0.2, which the bound cannot show: H30, E-audit6)
        significant = alpha > 0.1 and lilliefors_p(d, n) < alpha
        return {"status": "VALID", "distance": d,
                "pValue": {"value": 0.1, "level": alpha, "isSignificant": bool(significant), "state": "P_VALUE_GREATER"}}
    return {"status": "VALID", "distance": d, "pValue": _p(p, alpha)}


TESTS = (("dAgostinoPearson", "dAgostinoPearsonTest", dagostino_pearson, 8),
         ("andersonDarling", "andersonDarlingTest", anderson_darling, 8),
         ("shaproWilks", "shapiroWilkTest", shapiro_wilk, 3),  # sic: Prism's parameter key
         ("kolmogorovSmirnov", "kolmogorovSmirnovTest", kolmogorov_smirnov, 5))


def _model(x: np.ndarray, which: dict, alpha: float, run: bool) -> dict:
    out = {"status": "VALID"}
    passed = True
    if run:
        for key, name, fn, nmin in TESTS:
            if not which.get(key, True):
                continue
            if len(x) < nmin:
                out[name] = {"status": "TOO_FEW_POINTS"}
                continue
            if np.ptp(x) == 0:  # no spread: no test statistic
                out[name] = {"status": "EQUAL_VALUES"}
                continue
            t = fn(x, alpha)
            out[name] = t
            if "pValue" in t:  # a test without a statistic does not fail the column (as Prism)
                passed = passed and not t["pValue"]["isSignificant"]
    out["allTestsPassed"] = passed
    return out


def relative_likelihood(x: np.ndarray) -> dict:
    """Likelihoods of a normal and a lognormal fit, as Prism computes them:
    (2 pi s^2)^(-n/2) exp(-n/2) with the n-1 SD (lognormal: of ln x, times the
    Jacobian prod 1/x). The ratio is the same as with MLE SDs."""
    n = len(x)
    s2 = moments(x).var if n >= 2 else 0.0  # about a value of the data (H12)
    ln = np.log(x)
    sl2 = ln.var(ddof=1)
    if n < 2 or s2 <= 0 or sl2 <= 0:
        return {"status": "EQUAL_VALUES" if n >= 2 else "TOO_FEW_POINTS"}
    # in logarithms: the likelihoods themselves leave the range of a float with a few hundred values
    a = -n / 2 * math.log(2 * math.pi * s2) - n / 2
    b = -n / 2 * math.log(2 * math.pi * sl2) - n / 2 - float(ln.sum())

    def ex(v: float):
        return math.exp(v) if v < 709 else "+inf"

    return {"status": "VALID", "likelihoodRatio": ex(a - b), "likelihoodRatioInverse": ex(b - a),
            "likelihoodNormal": ex(a), "likelihoodLognormal": ex(b),
            "probabilityNormal": 1 / (1 + math.exp(b - a)) if b - a < 709 else 0.0,
            "probabilityLognormal": 1 / (1 + math.exp(a - b)) if a - b < 709 else 0.0,
            "preferredDistribution": "PREFERRED_DISTRIBUTION_NORMAL" if a >= b else "PREFERRED_DISTRIBUTION_LOGNORMAL"}


def normality(params: dict, columns: list, titles: list[str]) -> dict:
    calc = params.get("calc", {})
    which = calc.get("tests", {})
    alpha = params.get("options", {}).get("significanceLevel", 0.05)
    samples = {}
    for i, col in enumerate(columns):
        x = np.asarray([v for v in col if v is not None and math.isfinite(v)], float)
        d = describe(list(x))
        normal = _model(x, which, alpha, calc.get("testforNormality", True))
        normal["descriptiveStatistics"] = {k: d[k] for k in ("n", "mean", "sd") if k in d}
        positive = bool((x > 0).all())
        want_log = calc.get("testforLognormality", False)
        want_rl = calc.get("testRelativeLikelihood", False)
        if positive:
            logm = _model(np.log(x), which, alpha, want_log)
            if len(x):
                logm["descriptiveStatistics"] = {"n": len(x), **{k: d[k] for k in ("geometricMean", "geometricSD") if k in d}}
        else:
            logm = {"status": "NON_POSITIVE_VALUES", "allTestsPassed": True}
        v = {"normalityModel": normal, "lognormalityModel": logm}
        if want_rl:
            v["relativeLikelihoodTest"] = (relative_likelihood(x) if positive else
                                           {"status": "UNDEFINED_LOGNORMAL_MODEL",
                                            "preferredDistribution": "PREFERRED_DISTRIBUTION_NORMAL"})
        v["dataSummary"] = {"valueCount": len(x)}
        if want_log or want_rl:
            v["dataSummary"]["impossibleValues"] = {"zeroCount": int((x == 0).sum()), "negativeCount": int((x < 0).sum())}
        samples[f"col{i}"] = {"id": {"col": {"title": titles[i], "idx": i}}, "value": v}
    return {"status": {"error": "VALID", "warning": []}, "samples": samples}
