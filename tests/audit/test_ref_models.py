"""Independent model fits, identities, and randomized cross-checks on ordinary data.

Ported from the audit-4 bundle (test_reference.py); node ids are mapped in tests/audit/MANIFEST.csv."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats
from scipy.integrate import trapezoid
from statsmodels.discrete.discrete_model import Logit
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from refract.stats import multiple_t, one_way, two_sample, two_way, xy_basic

from .support import run, table


def near(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-10)


@pytest.mark.parametrize("seed", range(50))
def test_anova(seed):
    rng = np.random.default_rng(seed + 4461)
    groups = [rng.normal(i * 0.1, 1 + i / 4, 12 + i) for i in range(3)]
    model = one_way.brown_forsythe_welch(groups)["brownForsytheAnovaModel"]
    near(
        model["anovaWelchTest"]["pValue"]["value"],
        anova_oneway(groups, use_var="unequal").pvalue,
    )
    near(
        model["anovaBrownForsytheTest"]["F"],
        anova_oneway(groups, use_var="bf").statistic,
    )
    y = np.array([g[:12] for g in groups])
    fit = one_way.repeated_measures(y, assume_sphericity=True)[
        "repeatedMeasuresGlmAnovaModel"
    ]["anovaTable"]
    residual = y - y.mean(1, keepdims=True) - y.mean(0) + y.mean()
    near(fit["residual"]["ss"], np.sum(residual**2))
    near(
        fit["colFactor"]["fTest"]["f"],
        12 * np.var(y.mean(1), ddof=1) / (np.sum(residual**2) / 22),
    )
    z = rng.normal(size=(3, 2, 5))
    f = two_way.ordinary(z.tolist())["ordinaryAnovaModel"]["anovaTable"]
    ms = ((z - z.mean(2, keepdims=True)) ** 2).sum() / 24
    near(f["rowFactor"]["fTest"]["f"], 10 * z.mean((1, 2)).var(ddof=1) / ms)
    near(f["colFactor"]["fTest"]["f"], 15 * z.mean((0, 2)).var(ddof=1) / ms)


@pytest.mark.parametrize("seed", range(32))
def test_models(seed):
    rng = np.random.default_rng(73433 + seed)
    a, b, v = rng.normal(size=(3, 36))
    y = a + 2 * b + v
    X = np.column_stack((np.ones(len(y)), a, b))

    def coefs(res):
        return [
            p["estimate"]
            for p in res["models"]["Model 1"]["model"]["parameters"].values()
        ]

    near(
        coefs(run(table(y, a, b, kind="multivariable"), "mv_linear", y=0)),
        np.linalg.lstsq(X, y, rcond=None)[0],
    )
    u = (v + 0.2 * a + 0.2 * b > 0).astype(int)
    near(
        coefs(run(table(u, a, b, kind="multivariable"), "mv_logistic", y=0)),
        Logit(u, X).fit(disp=False).params,
    )
    reg = run(table(u, x=a), "logistic")["models"]["col0"]["value"]["model"][
        "parameters"
    ]
    near(
        [reg["β0"]["estimate"], reg["β1"]["estimate"]],
        Logit(u, X[:, :2]).fit(disp=False).params,
    )
    t = rng.permutation(36) + 1
    near(
        coefs(run(table(t, u, a, kind="multivariable"), "cox", time=0, event=1)),
        PHReg(t, a[:, None], status=u).fit().params,
    )
    ev = run(
        table(a, b, v, kind="multivariable"),
        "pca",
        method="SPECIFIC_NUMBER",
        components=2,
    )["eigenvalues"]
    near(
        [e["value"] for e in ev.values()],
        np.linalg.eigvalsh(np.corrcoef([a, b, v]))[::-1][: len(ev)],
    )
    slope = run(table(y, x=a), "linear")["models"]["col0"]["value"]["model"][
        "parameters"
    ]["Slope"]["estimate"]
    near(slope, stats.linregress(a, y).slope)


@pytest.mark.parametrize("seed", range(64))
def test_counts_curve_and_pairs(seed):
    rng = np.random.default_rng(971 + seed)
    a, b = rng.integers(1, 50, (2, 12))
    c = table(a[:2], b[:2], kind="contingency")
    near(
        run(c, "contingency")["fisherExactTest"]["pValue"]["value"],
        stats.fisher_exact([a[:2], b[:2]]).pvalue,
    )
    near(
        run(c, "contingency", method="CHI_SQUARE_TEST")["chiSquareTest"]["pValue"][
            "value"
        ],
        stats.chi2_contingency([a[:2], b[:2]], correction=False).pvalue,
    )
    near(
        run(table(a[:4]), "observed_expected", expected="25,25,25,25")["chiSquareTest"][
            "pValueTwoTailed"
        ]["value"],
        stats.chisquare(a[:4]).pvalue,
    )
    auc = run(table(a, x=(rng_x := rng.permutation(12))), "auc")["samples"]["col0"][
        "value"
    ]["summary"]
    near(auc["totalArea"], trapezoid(a[np.argsort(rng_x)]))
    raw = np.mean(np.sign(b[:, None] - a)) / 2 + 0.5
    near(run(table(a, b), "roc")["aucTest"]["area"], max(raw, 1 - raw))
    order = rng.permutation(24)
    t = table(
        np.r_[a, b][order],
        np.repeat(["F", "M"], 12)[order],
        np.tile(np.arange(12), 2)[order],
        kind="multivariable",
    )
    model = run(t, "mv_t", design="PAIRED_T_TEST", y=0, factor=1, subject=2)[
        "pairedTTestModel"
    ]["pairedTTest"]
    near(model["pValue"]["value"], stats.ttest_rel(a, b).pvalue)
    p = rng.uniform(size=20).tolist()
    near(
        multiple_t.correct(p, {"type": "FDR", "fdr": {"test": "BENJAMINI_HOCHBERG"}})[
            "q"
        ],
        multipletests(p, method="fdr_bh")[1],
    )


@given(st.lists(st.integers(-100, 100), min_size=6, max_size=18, unique=True))
@settings(max_examples=250, deadline=None, derandomize=True, database=None)
def test_permutation_and_scaling(rows):
    a = np.array(rows, dtype=float)
    b = np.roll(a, 1)
    r = xy_basic.pearson(a, b)
    near(r["pValue"]["value"], stats.pearsonr(a, b).pvalue)
    near(
        xy_basic.pearson(3 * a[::-1] + 42, b[::-1] - 11)["pValue"]["value"],
        r["pValue"]["value"],
    )

    def pair(a, b):
        return two_sample.paired_t(a, b)["pairedTTestModel"]["pairedTTest"]["pValue"][
            "value"
        ]

    near(pair(a + 1e12, b + 1e12), pair(b[::-1], a[::-1]))
