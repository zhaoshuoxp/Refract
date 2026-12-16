"""Independent log-rank checks and deterministic edit histories.

Ported from the audit-4 bundle (test_lifecycle.py); node ids are mapped in tests/audit/MANIFEST.csv."""

import numpy as np
import pytest
from statsmodels.duration.survfunc import survdiff

from refract.stats import catalog
from refract.ui.document import Document

from .support import run, same, table


@pytest.mark.parametrize("seed", range(64))
def test_survival(seed):
    rng = np.random.default_rng(seed + 180)
    times = rng.integers(1, 15, 60)
    event = rng.binomial(1, 0.57, 60)
    g = rng.integers(0, 2, 60)
    t = table(
        *[
            [e if i == j else None for e, i in zip(event, g, strict=True)]
            for j in [0, 1]
        ],
        x=times,
    )
    t.kind = "survival"
    m = run(t, "survival")["curveComparison"]["logrankMantelCoxTest"]
    chi, p = survdiff(times, event, g)
    assert chi == pytest.approx(m["chiSquared"])
    assert p == pytest.approx(m["pValue"]["value"])


@pytest.mark.parametrize("seed", range(32))
def test_history(seed, tmp_path):
    rng = np.random.default_rng(seed + 900)
    d = Document.new()
    t = d.add_table(table(*rng.integers(0, 50, (3, 12))), with_graph=False)
    a = d.add_analysis(t, catalog.by_key("column_stats"), {})

    def check():
        res = d.results(a)
        same(run(t, "column_stats"), res)
        for j, ds in enumerate(t.datasets):
            obs = [
                float(x)
                for r, x in enumerate(ds.subcolumns[0])
                if x and not ds.is_excluded(0, r)
            ]
            if len(obs) > 1:
                stats = res["samples"][f"col{j}"]["value"]["descriptiveStatistics"]
                assert stats["mean"] == pytest.approx(np.mean(obs))
                assert stats["n"] == len(obs)
                assert stats["sd"] == pytest.approx(np.std(obs, ddof=1))

    for i in range(30):
        j = int(rng.integers(3))
        ds = t.datasets[j]
        r = int(rng.integers(t.n_rows))
        op = int(rng.integers(7))
        if op == 0:
            d.set_cell(t, ds, 0, r, str(int(rng.integers(50))))
        if op == 1:
            d.set_excluded(t, [(ds, 0, r)], not ds.is_excluded(0, r))
        if op == 2:
            d.insert_rows(t, r)
        if op == 3 and t.n_rows > 7:
            d.delete_rows(t, {r})
        if op == 4 and d.undo.index() > 2:
            d.undo.undo()
        if op == 5 and d.undo.canRedo():
            d.undo.redo()
        if op == 6:
            path = str(tmp_path / f"step{i}.prism")
            d.save(path)
            d = Document.open(path)
            t = d.project.tables[0]
            a = d.project.analyses[0]
        check()
