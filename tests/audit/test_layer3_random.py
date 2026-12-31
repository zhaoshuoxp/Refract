"""Layer 3 - randomized inputs with a rotating seed.

The audit's fixed-seed suites stay as they were (test_ref_models: 250 derandomized Hypothesis
examples and 64 shuffled pairings; test_ref_lifecycle: 64 censored survival comparisons and 32
edit histories of 30 steps). This module repeats those generators with REFRACT_AUDIT_SEED
(default 20261215; the scheduled CI run passes a new seed every night) and
REFRACT_AUDIT_EXAMPLES examples per test (default 20 in the quick run, the runner raises it in the
full run). On failure the seed and the synthetic input (for Hypothesis the minimised example,
which it replays last) are written to <results>/counterexamples/ and printed; promote a confirmed
one to a fixed test as described in docs/testing.md."""

from __future__ import annotations

import os

import numpy as np
import pytest
from hypothesis import HealthCheck, given, seed, settings
from hypothesis import strategies as st
from scipy import stats
from statsmodels.duration.survfunc import survdiff

from refract.stats import catalog, two_sample, xy_basic
from refract.ui.document import Document

from .support import assert_p_close, audit_seed, record, run, same, table

SEED = audit_seed()
EXAMPLES = int(os.environ.get("REFRACT_AUDIT_EXAMPLES", "20"))


def _rng(offset: int):
    return np.random.default_rng([SEED, offset])


def test_two_sample_against_scipy(request):
    rng = _rng(1)
    for k in range(EXAMPLES):
        n1, n2 = rng.integers(3, 30, 2)
        a = np.round(rng.normal(rng.normal(), rng.uniform(0.2, 5), n1), int(rng.integers(0, 5)))
        b = np.round(rng.normal(rng.normal(), rng.uniform(0.2, 5), n2), int(rng.integers(0, 5)))
        record(request.node.nodeid, example=k, a=a, b=b)
        if np.ptp(a) == 0 and np.ptp(b) == 0:
            continue
        m = two_sample.unpaired_t(a, b)["unpairedTTestModel"]["unpairedTTest"]
        assert m["status"] == "VALID"
        assert_p_close(m["pValue"]["value"], stats.ttest_ind(a, b).pvalue, rel=1e-8)
        w = two_sample.unpaired_t(a, b, welch=True)["welchTTestModel"]["welchTTest"]
        assert_p_close(w["pValue"]["value"], stats.ttest_ind(a, b, equal_var=False).pvalue, rel=1e-8)
        assert m["pValue"]["isSignificant"] == (m["pValue"]["value"] < 0.05)


def test_shuffled_pairing(request):
    rng = _rng(2)
    for k in range(EXAMPLES):
        n = int(rng.integers(4, 20))
        a = rng.integers(1, 50, n)
        b = a + rng.integers(-10, 12, n)
        order = rng.permutation(2 * n)
        record(request.node.nodeid, example=k, a=a, b=b, order=order)
        if np.ptp(b - a) == 0:
            continue
        t = table(
            np.r_[a, b][order],
            np.repeat(["F", "M"], n)[order],
            np.tile(np.arange(n), 2)[order],
            kind="multivariable",
        )
        m = run(t, "mv_t", design="PAIRED_T_TEST", y=0, factor=1, subject=2)["pairedTTestModel"]["pairedTTest"]
        assert_p_close(m["pValue"]["value"], stats.ttest_rel(a, b).pvalue, rel=1e-8)


def test_censored_logrank(request):
    rng = _rng(3)
    for k in range(EXAMPLES):
        n = int(rng.integers(12, 80))
        times = rng.integers(1, 25, n)
        event = rng.binomial(1, rng.uniform(0.3, 0.9), n)
        g = rng.integers(0, 2, n)
        record(request.node.nodeid, example=k, times=times, event=event, group=g)
        if len(set(g)) < 2 or event.sum() == 0:
            continue
        t = table(*[[e if i == j else None for e, i in zip(event, g, strict=True)] for j in (0, 1)], x=times)
        t.kind = "survival"
        out = run(t, "survival")
        m = out["curveComparison"]["logrankMantelCoxTest"]
        if not any({0, 1} <= set(g[times >= x]) for x in times[event == 1]):
            assert m["status"] == "NOT_ENOUGH_DATA"  # one group left at every event: no variance (statsmodels raises)
            continue
        chi, p = survdiff(times, event, g)
        assert m["chiSquared"] == pytest.approx(chi, rel=1e-8)
        assert_p_close(m["pValue"]["value"], p, rel=1e-7)


def test_edit_history(request, tmp_path):
    rng = _rng(4)
    for k in range(max(2, EXAMPLES // 5)):
        d = Document.new()
        t = d.add_table(table(*rng.integers(0, 50, (3, 12))), with_graph=False)
        a = d.add_analysis(t, catalog.by_key("column_stats"), {})
        ops = []
        for i in range(30):
            j, r, op = int(rng.integers(3)), int(rng.integers(t.n_rows)), int(rng.integers(7))
            ops.append((op, j, r))
            record(request.node.nodeid, history=k, ops=ops)
            ds = t.datasets[j]
            if op == 0:
                d.set_cell(t, ds, 0, r, str(int(rng.integers(50))))
            elif op == 1:
                d.set_excluded(t, [(ds, 0, r)], not ds.is_excluded(0, r))
            elif op == 2:
                d.insert_rows(t, r)
            elif op == 3 and t.n_rows > 7:
                d.delete_rows(t, {r})
            elif op == 4 and d.undo.index() > 2:
                d.undo.undo()
            elif op == 5 and d.undo.canRedo():
                d.undo.redo()
            elif op == 6:
                path = str(tmp_path / f"h{k}-{i}.prism")
                d.save(path)
                d = Document.open(path)
                t, a = d.project.tables[0], d.project.analyses[0]
            res = d.results(a)
            same(run(t, "column_stats"), res)
            for jj, dd in enumerate(t.datasets):
                obs = [float(x) for r2, x in enumerate(dd.subcolumns[0]) if x and not dd.is_excluded(0, r2)]
                if len(obs) > 1:
                    s = res["samples"][f"col{jj}"]["value"]["descriptiveStatistics"]
                    assert s["n"] == len(obs)
                    assert s["mean"] == pytest.approx(np.mean(obs))
                    assert s["sd"] == pytest.approx(np.std(obs, ddof=1))


@seed(SEED)
@settings(max_examples=EXAMPLES * 5, deadline=None, database=None, derandomize=False,
          suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.integers(-1000, 1000), min_size=6, max_size=30, unique=True),
       st.integers(-6, 6), st.integers(-50, 50))
def test_pearson_permutation_and_affine(rows, log2_scale, offset):
    """Pearson P is invariant to a joint row permutation and to exact affine changes (a power-of-two
    scale and an integer offset), and agrees with SciPy."""
    a = np.array(rows, dtype=float)
    b = np.roll(a, 1) + np.arange(len(a)) % 3
    record(_NODE["id"], rows=rows, log2_scale=log2_scale, offset=offset)
    r = xy_basic.pearson(a, b)
    p = r["pValue"]["value"]
    assert_p_close(p, stats.pearsonr(a, b).pvalue, rel=1e-7)
    perm = np.random.default_rng(len(rows)).permutation(len(a))
    scale = 2.0**log2_scale
    q = xy_basic.pearson(a[perm] * scale + offset, b[perm])["pValue"]["value"]
    assert q == pytest.approx(p, rel=1e-7, abs=1e-15)


_NODE = {"id": "tests/audit/test_layer3_random.py::test_pearson_permutation_and_affine"}


@pytest.fixture(autouse=True)
def _node(request):
    _NODE["id"] = request.node.nodeid
    yield


def test_seed_is_reported():
    assert isinstance(SEED, int)
    assert EXAMPLES >= 1


def test_r09_random_half_bin_endpoints(request):
    rng = _rng(909)
    for k in range(EXAMPLES):
        width = float(rng.choice([0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 1.5]))
        values = (rng.integers(-50, 51, rng.integers(2, 50)) + 0.5) * width
        record(request.node.nodeid, example=k, values=values, width=width)
        result = run(table(values), "frequency", bin=width)
        rows = result["_tables"]["Frequency distribution"]["rows"]
        assert sum(r[1] for r in rows) == len(values)
        assert result["samples"]["col0"]["value"]["binsSummary"]["excludedValuesCount"] == 0
