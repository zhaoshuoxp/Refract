"""Earlier external checks: numerical checks on reproducible ordinary samples (100 cases).

Ported from the audit-4 bundle (test_controls.py); node ids are mapped in tests/audit/MANIFEST.csv.
A test that ends early on a ValueError now requires a domain refusal (support.is_domain_refusal):
a LinAlgError or an arithmetic message such as "math domain error" fails."""

import numpy as np
import pytest
from scipy import stats

from refract.stats import one_sample, one_way, two_sample, xy_basic
from refract.stats.multiple_t import correct

from .support import assert_p_close


@pytest.mark.parametrize("seed", range(100))
def test_ordinary_samples(seed):
    rng = np.random.default_rng(seed)
    a, b, c = rng.normal(size=(3, 20))
    b = b * 2 + 0.5
    c = c - 0.2
    p = rng.uniform(size=20)
    for method, args in [
        ("one_sample", (one_sample.t_test(a, 0.25)["tTestModel"]["tTest"], stats.ttest_1samp(a, 0.25))),
        ("unpaired", (two_sample.unpaired_t(a, b)["unpairedTTestModel"]["unpairedTTest"], stats.ttest_ind(a, b))),
        ("welch", (two_sample.unpaired_t(a, b, welch=True)["welchTTestModel"]["welchTTest"],
                   stats.ttest_ind(a, b, equal_var=False))),
        ("paired", (two_sample.paired_t(a, b)["pairedTTestModel"]["pairedTTest"], stats.ttest_rel(a, b))),
        ("anova", (one_way.ordinary([a, b, c])["ordinaryAnovaModel"]["anovaTable"]["colFactor"]["fTest"],
                   stats.f_oneway(a, b, c))),
        ("pearson", (xy_basic.pearson(a, b), stats.pearsonr(a, b))),
    ]:
        res, ref = args
        assert_p_close(res["pValue"]["value"], ref.pvalue, rel=1e-9)  # was abs=1e-12: accepted P = 0
    q = correct(p.tolist(), {"type": "FDR", "fdr": {"test": "BENJAMINI_HOCHBERG"}})["q"]
    np.testing.assert_allclose(q, stats.false_discovery_control(p), rtol=1e-9, atol=1e-12)
