"""Curve fits: units that do not matter, two-phase fits from Prism's own steps, shared fits, and faults a scan
found. Synthetic data."""

from __future__ import annotations

import math

import numpy as np
import pytest

from refract.stats import catalog as C
from refract.stats import equation, fit_report, nonlinear_global
from refract.stats import fit_diagnostics as FD
from tests.test_fit_options import model, table
from tests.test_options import run as run_and_params

CONC = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0]
BOUND = [11.9, 19.2, 34.8, 48.1, 68.3, 78.0, 91.1, 92.7]
FALLING = [82.0, 71.5, 49.0, 36.5, 24.0, 13.5, 8.2, 4.1]


def run(key, t, **options):
    return run_and_params(key, t, **options)[0]


def close(a, b, rel=1e-6):
    return a == b if isinstance(a, str) or isinstance(b, str) else math.isclose(a, b, rel_tol=rel)


@pytest.mark.parametrize("sx,sy", [(1e-12, 1.0), (1e-9, 1.0), (1e12, 1.0), (1.0, 1e-12), (1.0, 1e-7), (1.0, 1e12), (1e-12, 1e-12)])
@pytest.mark.parametrize("name,y,units", [
    ("michaelis", BOUND, {"Vmax": (0, 1), "Km": (1, 0)}),
    ("dose_3p", BOUND, {"Bottom": (0, 1), "Top": (0, 1), "EC50": (1, 0), "Span": (0, 1)}),
    ("decay", FALLING, {"Y0": (0, 1), "Plateau": (0, 1), "K": (-1, 0)}),
])
@pytest.mark.parametrize("how", [{}, {"weights": "1/Y^2"}, {"robust": "ROBUST"}, {"outliers": "ELIMINATE"}])
def test_units_do_not_change_a_fit(name, y, units, sx, sy, how):
    def fit(a, b):
        return run("nonlinear", table([v * a for v in CONC], [v * b for v in y]), equation=name, **how)

    one, other = model(fit(1.0, 1.0)), model(fit(sx, sy))
    assert one["status"] == other["status"] == "COMPLETED"
    for n, (px, py) in units.items():
        f, p, q = sx ** px * sy ** py, one["parameters"][n], other["parameters"][n]
        assert p["status"] == q["status"], n
        assert close(p["estimate"] * f, q["estimate"]), n
        if "se" in p:
            assert close(p["se"] * f, q["se"]), n
        for end in ("lower", "upper") if "ci" in p else ():
            v = p["ci"][end]
            assert close(v if isinstance(v, str) else v * f, q["ci"][end]), (n, end)


@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e-12, 1e12])
def test_interpolation_reads_a_curve_of_any_size(scale):
    x, y = [0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, ""], [0.01, 0.2, 0.34, 0.5, 0.67, 0.8, 0.89, 0.5]
    got = run("interpolate", table(x, [v * scale for v in y]), equation="quadratic")["_tables"]["Interpolated X values"]["rows"]
    assert got[0][0] == pytest.approx(5.8, abs=0.5)


def test_a_spline_ends_where_its_data_end_whatever_the_units():
    x, ys = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ([1.0, 3, 2, 5, 4, None], [1.0, 3, 2, 5, 4, 6])
    a, b = (run("spline", table([v * s for v in x], *ys))["_tables"]["Curve"]["rows"] for s in (1.0, 1e-12))
    assert [r[1] is None for r in a] == [r[1] is None for r in b] and any(r[1] is None for r in a)


# noise about a two-phase decay and association, X 0 to 40 by 2; what Prism 11.1 makes of them
TWO = [
    ("decay2", [100.985, 47.437, 34.579, 24.941, 27.636, 23.349, 18.02, 19.055, 16.604, 14.842, 12.753, 13.096, 8.472, 9.283,
                7.671, 10.154, 8.051, 6.67, 4.905, 6.085, 6.572], 42.299697, 0.7946917, 0.06099918),
    ("assoc2", [5.358, 59.528, 73.188, 76.644, 78.417, 83.953, 89.166, 90.301, 87.429, 87.39, 90.552, 93.58, 87.803, 94.629,
                92.404, 94.466, 95.511, 96.595, 99.04, 101.153, 98.085], 94.914458, 0.7177854, 0.03839977),
]
POOR = [5.985, 62.246, 72.304, 72.631, 82.524, 84.195, 83.919, 89.258, 90.474, 91.835, 92.409, 95.02, 92.33, 94.788, 94.581,
        98.259, 97.176, 96.663, 95.638, 97.449, 98.474]
EVERY_2 = [2.0 * i for i in range(21)]


@pytest.mark.parametrize("name,y,ss,fast,slow", TWO)
def test_two_phase_fits_reach_the_optimum_prism_reaches(name, y, ss, fast, slow):
    m = model(run("nonlinear", table(EVERY_2, y), equation=name))
    assert m["goodnessOfFit"]["ss"] == pytest.approx(ss, rel=1e-6)
    assert m["parameters"]["KFast"]["estimate"] == pytest.approx(fast, rel=1e-5)
    assert m["parameters"]["KSlow"]["estimate"] == pytest.approx(slow, rel=1e-5)


def test_a_two_phase_fit_that_prism_leaves_in_the_worse_optimum_says_so():
    r, p = run_and_params("nonlinear", table(EVERY_2, POOR, TWO[1][1]), equation="assoc2")
    assert model(r)["goodnessOfFit"]["ss"] == pytest.approx(44.787729, rel=1e-6)  # Prism's
    assert model(r)["parameters"]["KFast"]["status"] == "UNSTABLE"
    shown = list(fit_report.arrange(r, p)["models"].values())
    assert "KFast = 1.46" in shown[0]["value"]["Better fit"] and "Better fit" not in shown[1]["value"]
    assert not any(k.startswith("_") for m in r["models"].values() for k in m["value"])


def shared(n_sets, n_points):
    rng, x = np.random.default_rng(3), np.linspace(-9, -3, n_points)
    return table(x.tolist(), *[(5 + 100 / (1 + 10 ** ((-6 + 0.1 * k - x) * 1.2)) + rng.normal(0, 3, n_points)).tolist()
                               for k in range(n_sets)])


def test_a_shared_fit_of_many_points_does_not_take_long(monkeypatch):
    counted, model = [0], nonlinear_global._GlobalModel

    def counting(own):
        def call(self, *a, **k):
            counted[0] += 1
            return own(self, *a, **k)

        return call

    for name in ("__call__", "jacobian", "gradient"):  # counted, not timed: a build machine can be ten times slower
        monkeypatch.setattr(model, name, counting(vars(model)[name]))
    r = run("nonlinear", shared(10, 100), equation="log_4p", constraints={"LogEC50": ["SHARE", 0.0]})
    assert counted[0] < 40000  # 13000; many times as much when every data set's parameters moved one by one
    m = next(iter(r["models"].values()))["value"]
    assert m["status"] == "COMPLETED" and "INCOMPLETE_CI" not in r["status"]["warning"]


def test_shared_profile_limits_are_where_the_sum_of_squares_says():
    from scipy import optimize, stats

    t = shared(3, 14)
    m = next(iter(run("nonlinear", t, equation="log_4p", constraints={"LogEC50": ["SHARE", 0.0]})["models"].values()))["value"]
    x = np.linspace(-9, -3, 14)
    ys = [np.array([float(v) for v in d.subcolumns[0]]) for d in t.datasets]
    p, e = m["parameters"], m["parameters"]["LogEC50"]["shared"]

    def rest(q, at):
        return np.concatenate([q[3 * d] + (q[3 * d + 1] - q[3 * d]) / (1 + 10 ** ((at - x) * q[3 * d + 2])) - y
                               for d, y in enumerate(ys)])

    def least(at):
        start = [p[n][str(d)]["estimate"] for d in range(3) for n in ("Bottom", "Top", "HillSlope")]
        return 2 * optimize.least_squares(rest, start, args=(at,), xtol=1e-14, ftol=1e-14, gtol=1e-14).cost

    df = 42 - 10
    want = least(e["estimate"]) * (1 + stats.f.ppf(0.95, 1, df) / df)
    for end in ("lower", "upper"):
        assert least(e["ci"][end]) == pytest.approx(want, rel=1e-7)


def test_a_shared_fit_reports_a_parameter_at_its_bound():
    x = np.linspace(0, 20, 12)
    ys = [(p + 80 * np.exp(-0.3 * x) + np.random.default_rng(5 + i).normal(0, 1, 12)).tolist() for i, p in enumerate((-4, 8))]
    r = run("nonlinear", table(x.tolist(), *ys), equation="decay", constraints={"K": ["SHARE", 0.0], "Plateau": ["GREATER", 0.0]})
    m = next(iter(r["models"].values()))["value"]
    at = m["parameters"]["Plateau"]
    assert m["status"] == at["0"]["status"] == "HIT_CONSTRAINT"
    assert at["0"]["se"] == at["0"]["ci"]["lower"] == "undefined" and at["1"]["status"] == "REGULAR"


def test_a_small_constrained_parameter_is_not_at_its_bound():
    m = model(run("nonlinear", table([v * 1e-10 for v in CONC], BOUND), equation="michaelis"))
    assert m["status"] == "COMPLETED" and 0 < m["parameters"]["Km"]["se"] < m["parameters"]["Km"]["estimate"] < 1e-9


def test_residuals_of_one_size_are_ties_for_the_homoscedasticity_test():
    fitted = np.arange(1.0, 11.0)
    r = np.array([1, -2, 3, -1, 2, -3, 1, 4, -4, 5], float) / 10
    off = r * (1 + np.array([0, 1, -1, 1, -1, 1, -1, 0, 1, 0]) * 2.0 ** -52)
    assert FD.homoscedasticity(off, fitted, 0.05) == FD.homoscedasticity(r, fitted, 0.05)


def test_rout_finds_the_point_off_a_line_through_all_others():
    y = [2.0 * v + 1 for v in range(1, 9)]
    y[3] = 40.0
    r = run("nonlinear", table([float(v) for v in range(1, 9)], y), equation="line", outliers="ELIMINATE")
    assert r["_tables"]["Outliers"]["rows"] == [[4.0, 40.0]]
    assert model(r)["parameters"]["Slope"]["estimate"] == pytest.approx(2.0)


def test_an_automatic_initial_value_keeps_to_its_constraint():
    x = np.arange(0, 21, 1.5)
    y = 100 * (0.5 / 100) ** np.exp(-0.35 * x)
    y[0] = -0.4
    m = model(run("nonlinear", table(x.tolist(), y.tolist()), equation="gompertz"))
    assert m["status"] == "COMPLETED" and m["parameters"]["YM"]["estimate"] == pytest.approx(100, rel=0.02)


@pytest.mark.parametrize("definition", ['Y=IF(X>1, "a", 2)*A', 'Y=A*"b"', 'Y=IF(X>"a", A, 1)'])
def test_a_text_where_a_number_is_needed_is_an_invalid_equation(definition):
    assert "text" in equation.problem({"definition": definition, "parameters": ["A"]})


def test_an_option_that_does_nothing_is_not_offered():
    # Prism's own results are the same with calcCIForAmbiguous on and off
    assert "vague_ci" not in {f.key for f in C.by_key("nonlinear").fields}


def test_smoothing_warns_of_unequal_steps_in_any_unit():
    for scale in (1.0, 1e-12):
        r = run("smooth", table([v * scale for v in CONC], BOUND))
        assert "NON_EQUAL_SPACING" in str(r), scale
    assert "NON_EQUAL_SPACING" not in str(run("smooth", table([v * 1e-12 for v in range(1, 9)], BOUND)))


@pytest.mark.parametrize("seed", range(4))
def test_the_limit_of_a_shared_fit_whose_other_parameters_run_away_is_found(seed):
    # along this limit one data set's plateaus go to infinity, which must not use up the search
    x = [-9.0, -8.4545, -7.9091, -7.3636, -6.8182, -6.2727, -5.7273, -5.1818, -4.6364, -4.0909, -3.5455, -3.0]
    a = [5.212, 5.181, -0.364, 11.806, 24.176, 46.803, 82.054, 89.02, 87.858, 88.694, 88.128, 95.495]
    b = [1.853, 18.072, 6.313, 16.13, 11.358, 4.402, 22.751, 47.463, 90.98, 76.451, 95.244, 101.215]
    noise = np.random.default_rng(seed)  # rounding, as another processor's: it once decided whether there was a limit
    a, b = ([float(v * (1 + 1e-13 * bool(seed) * noise.normal())) for v in y] for y in (a, b))
    r = run("nonlinear", table(x, a, b), equation="log_4p", constraints={"LogEC50": ["SHARE", 0.0]})
    p = next(iter(r["models"].values()))["value"]["parameters"]["LogEC50"]["shared"]
    assert p["ci"]["lower"] == pytest.approx(-5.740946, abs=1e-5) and p["ci"]["upper"] == pytest.approx(-4.63088, abs=1e-3)


def test_a_limit_the_sum_of_squares_only_jumps_over_is_not_defined_and_leaves_the_other():
    # as KSlow goes to 0 the slow phase becomes a line, and at 0 it is gone: no lower limit, as in Prism
    # (its limits of these data: KSlow up to 0.1707374, HalfLifeSlow from 4.0597275)
    y = [98.142, 44.598, 38.379, 30.534, 20.378, 22.062, 17.773, 17.822, 10.982, 14.692, 13.343, 16.028, 11.474, 11.202, 4.79,
         14.868, 2.478, 10.643, 6.193, 4.308, 4.679]
    p = model(run("nonlinear", table(EVERY_2, y), equation="decay2"))["parameters"]
    assert p["KSlow"]["ci"]["lower"] == "undefined" and p["KSlow"]["ci"]["upper"] == pytest.approx(0.1707374, abs=1e-6)
    assert p["HalfLifeSlow"]["ci"]["upper"] == "undefined"
    assert p["HalfLifeSlow"]["ci"]["lower"] == pytest.approx(4.0597275, abs=1e-6)
