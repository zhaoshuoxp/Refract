"""Additional closed-form checks for tables, fitted lines and column analyses.

Ported from the audit-4 bundle (test_more.py); node ids are mapped in tests/audit/MANIFEST.csv."""

import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid

from refract.stats import catalog, inputs

from .support import run, table


@pytest.mark.parametrize("seed", range(32))
def test_tables(seed):
    rng = np.random.default_rng(1772 + seed)
    a, b, c = rng.uniform(1, 15, size=(3, 16))
    t = table(a, b, c)

    def values(t, key, **opts):
        return np.array(run(t, key, **opts)["_tables"]["Result"]["rows"])

    m = np.column_stack((a, b, c))
    near = np.testing.assert_allclose
    near(values(t, "normalize"), (m - m.min(0)) / np.ptp(m, axis=0) * 100, atol=1e-12)
    near(values(t, "transform", y="Y*K", k=3), m * 3)
    near(values(t, "fraction"), m / m.sum(0))
    near(
        values(t, "row_stats"),
        np.column_stack((m.mean(1), m.std(1, ddof=1), np.full(16, 3))),
    )
    xy = table(a, b, x=range(16))
    near(values(xy, "baseline")[:, 1], a - b)
    near(values(xy, "transpose")[:, 1:], m[:, :2].T)
    near(values(xy, "prune", mode="PAIRS")[:, 1:], m[:, :2].reshape(8, 2, 2).mean(1))
    s = table(a, x=range(16))
    integral = run(s, "smooth", what="INTEGRAL", smooth=False, y0=0)["_tables"][
        "X Y coordinates"
    ]
    near(np.array(integral["rows"])[:, 1], cumulative_trapezoid(a, initial=0))
    f = run(table(a), "frequency")["samples"]["col0"]["value"]["dataSummary"]
    near([f["n"], f["mean"], f["sd"]], [16, a.mean(), a.std(ddof=1)])
    m = run(table(a, b), "bland_altman")
    near([m["bias"], m["sd"]], [(a - b).mean(), (a - b).std(ddof=1)])
    mv = table(a, b, c, kind="multivariable")
    near(values(mv, "select", defs="B, log(C)"), np.column_stack((b, np.log10(c))))
    near(run(mv, "mv_desc")["samples"]["col1"]["value"]["sd"], b.std(ddof=1))
    for key in ["interpolate", "nonlinear"]:
        pars = run(s, key, equation="line")["models"]["col0"]["value"]["parameters"]
        near(
            [pars["Slope"]["estimate"], pars["YIntercept"]["estimate"]],
            np.polyfit(np.arange(16), a, 1),
            atol=1e-6,
        )


def test_global_empty():
    t = table([1, 3, 4, 8, 7], [None] * 5, [2, 5, 6, 5, 10], x=range(5))
    c = catalog.by_key("nonlinear")
    p = catalog.build(c, {"equation": "line"}, t, None)
    p["model"]["constraints"] = {"Slope": {"type": "SHARE", "value": "undefined"}}
    with pytest.raises(ValueError, match="data set B"):
        inputs.run(c.analysis_class, p, t, None)
