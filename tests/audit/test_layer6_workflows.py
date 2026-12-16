"""Layer 6 - end-to-end workflows over every catalog entry, plus independent assertions on the
outputs behind H01, H02, H24, H26 and H29 for valid neighbouring inputs.

* lifecycle matrix (was matrix.py): per entry, the dialog round trip keeps the parameters, the
  report is not empty, a cell edit recomputes and undo/redo restore it, the CSV export recomputes
  the same results, save/reopen keeps them; and the baseline status is VALID.
* exclusion (was exclusion.py): excluding a value equals blanking it, undo restores, the exclusion
  survives save/reopen with the same results.
* exported scripts (was exports.py): after save/reopen, the generated analyses.py and graphs.py of
  every entry exit 0 (49 + 49 reruns; three representative entries in the quick run).

The finding cases themselves (with the edits that break today) are in test_findings.py.
"""

from __future__ import annotations

import copy
import itertools
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from refract import export_scripts
from refract import reproduce as rp
from refract.render import native
from refract.stats import catalog, inputs
from refract.ui.analyze import parameters_dialog
from refract.ui.document import Document

from .support import (
    ROOT,
    case,
    holm_sidak,
    level,
    logrank_two,
    matrix_keys,
    multivar,
    normalize,
    rm_by_columns_simple_effects,
    run,
    same,
    table,
)

KEYS = matrix_keys()
STEPS = ["dialog", "report", "edit", "export", "save"]
QUICK_EXPORTS = {"column_stats", "linear", "survival"}


def _setup(key):
    c, source, sets, opts = case(key)
    d = Document.new()
    t = d.add_table(source, with_graph=False)
    a = d.add_analysis(t, c, opts, sets)
    return c, d, t, a, sets


@pytest.mark.parametrize("key", KEYS)
def test_matrix_baseline_valid(key):
    _, d, _, a, _ = _setup(key)
    v = d.results(a)
    assert "error" not in v, v.get("error")
    assert v.get("status", {}).get("error") == "VALID", v.get("status")


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("key", KEYS)
def test_matrix_lifecycle(key, step, tmp_path):
    c, d, t, a, sets = _setup(key)
    v = d.results(a)
    par = copy.deepcopy(a.parameters["content"])
    spec = dict(title=a.title, content=par, sets=sets, **{"class": a.analysis_class})
    if step == "dialog":
        p = parameters_dialog(d, a)
        assert p.choice.key == c.key
        d.set_parameters(a, p.choice, p.values(), p.shown)
        assert a.parameters["content"] == par
    elif step == "report":
        assert rp.report_text(t, spec, v).strip()
    elif step == "edit":
        ds = t.datasets[(sets or [0])[0]]
        d.set_cell(t, ds, 0, 0, "0" if ds.subcolumns[0][0] == "1" else "1")
        new = d.results(a)
        same(new, inputs.run(a.analysis_class, par, t, sets))
        d.undo.undo()
        same(v, d.results(a))
        d.undo.redo()
        same(new, d.results(a))
        d.undo.undo()
        same(v, d.results(a))
    elif step == "export":
        fmt, titles, cols = export_scripts.table_spec(t)
        out = str(tmp_path / "input.csv")
        export_scripts.write_csv(out, titles, cols)
        same(v, rp.compute(rp.load_table(fmt, out), [spec])[0])
    elif step == "save":
        path = str(tmp_path / (c.key + ".prism"))
        d.save(path)
        new = Document.open(path)
        same(normalize(v), normalize(new.results(new.project.analyses[0])))


@pytest.mark.parametrize("key", KEYS)
def test_exclusion_equals_blank(key, tmp_path):
    c, d, t, a, sets = _setup(key)
    j = (sets or [0])[0]
    ds = t.datasets[j]
    index = next(i for i, v in enumerate(ds.subcolumns[0]) if v)
    v = normalize(d.results(a))
    d.set_excluded(t, [(ds, 0, index)], True)
    excluded = normalize(d.results(a))
    assert "error" not in excluded, excluded["error"]
    d.undo.undo()
    same(v, normalize(d.results(a)))
    d.set_cell(t, ds, 0, index, "")
    same(excluded, normalize(d.results(a)))
    d.undo.undo()
    d.set_excluded(t, [(ds, 0, index)], True)
    path = tmp_path / (c.key + ".prism")
    d.save(str(path))
    reopened = Document.open(str(path))
    t2 = reopened.project.tables[0]
    assert t2.datasets[j].is_excluded(0, index)
    same(excluded, normalize(reopened.results(reopened.project.analyses[0])))


def _export_param(key):
    return pytest.param(key, marks=() if key in QUICK_EXPORTS else pytest.mark.full)


@pytest.mark.parametrize("key", [_export_param(k) for k in KEYS])
def test_exported_scripts_rerun(key, tmp_path):
    c, source, sets, opts = case(key)
    d = Document.new()
    t = d.add_table(source, with_graph=True)
    d.add_analysis(t, c, opts, sets)
    path = str(tmp_path / (c.key + ".prism"))
    d.save(path)
    d = Document.open(path)
    t = d.project.tables[0]
    exp = export_scripts.export_document_table(d, t, str(tmp_path), name="run_" + c.key)
    assert len(exp.graphs) >= 1, "no graph script exported"
    env = {**os.environ, "PYTHONPATH": str(ROOT), "QT_QPA_PLATFORM": "offscreen"}
    for name in ["analyses", "graphs"]:
        res = subprocess.run(
            [sys.executable, name + ".py"], check=False, cwd=exp.folder, env=env, timeout=120, capture_output=True, text=True
        )
        assert res.returncode == 0, f"{name}.py exit {res.returncode}: {(res.stdout + res.stderr)[-800:]}"


# ----------------------------------------------------------------- H01/H02 neighbours
@pytest.mark.parametrize("key", ["select", "extract"])
def test_h01_h02_cell_edit_undo_redo_reopen(key, tmp_path):
    """Valid neighbour of H01/H02: no structural edit. Editing a referenced value updates the
    output, undo/redo restore it, save/reopen keeps the identities and values."""
    d = Document.new()
    t = d.add_table(multivar(), with_graph=False)
    opts = {"fmt": "COLUMN", "y": 1, "rows": 2} if key == "extract" else {"defs": "B"}
    a = d.add_analysis(t, catalog.by_key(key), opts, [1, 2, 3])
    before = d.results(a)["_tables"]["Result"]
    expected_before = [[5, 7], [8, 6]] if key == "extract" else [[5], [8], [7], [6]]
    assert before["rows"] == expected_before
    d.set_cell(t, t.datasets[1], 0, 0, "50")
    edited = d.results(a)["_tables"]["Result"]["rows"]
    assert edited == ([[50, 7], [8, 6]] if key == "extract" else [[50], [8], [7], [6]])
    d.undo.undo()
    assert d.results(a)["_tables"]["Result"]["rows"] == expected_before
    d.undo.redo()
    assert d.results(a)["_tables"]["Result"]["rows"] == edited
    path = str(tmp_path / "edited.prism")
    d.save(path)
    d2 = Document.open(path)
    assert d2.results(d2.project.analyses[0])["_tables"]["Result"]["rows"] == edited
    assert normalize(d2.project.analyses[0].parameters["content"]) == normalize(a.parameters["content"])


# ----------------------------------------------------------------- H24 neighbours
@pytest.mark.parametrize("raw", [0.02, 0.024, 0.026, 0.03])
@pytest.mark.parametrize("method", ["BONFERRONI_DUNN", "HOLM_SIDAK"])
def test_h24_neighbours_agree(raw, method):
    """Raw flag, adjusted flag, summary count and displayed tables agree away from the boundary
    (equality rule documented in docs/testing.md: P equal to alpha is not significant)."""
    v = run(table([raw, 0.4]), "p_values", method=method)
    r = v["rows"]["row0"]["value"]
    adj = r["pValueAdjusted"]["value"]
    m = 2
    expected = min(1.0, raw * m) if method == "BONFERRONI_DUNN" else 1 - (1 - raw) ** m
    assert adj == pytest.approx(expected, rel=1e-12)
    flag = adj < 0.05
    assert r["pValueAdjusted"]["isSignificant"] == flag
    assert r["pValue"]["isSignificant"] == flag
    assert v["summary"]["significantCount"] == int(flag)
    assert v["_tables"]["Adjusted P values"]["rows"][0][0] == ("Yes" if flag else "No")
    assert len(v["_tables"]["P small enough?"]["rows"]) == int(flag)


# ----------------------------------------------------------------- H26 neighbours
@pytest.mark.parametrize("n", [4, 6, 10])
def test_h26_all_estimable_family(n):
    """Valid neighbour of H26: every group has events. Each pair's log-rank statistic, the
    Holm-Sidak family of all three pairs, the significant count and the graph's star source
    are checked against an independent computation, for every permutation of the groups."""
    rng = np.random.default_rng(1000 + n)
    base = {
        "A": (np.arange(1, n + 1), np.ones(n, int)),
        "B": (np.arange(1, n + 1) + 0.5 * n, np.r_[np.ones(n - 1, int), 0]),
        "C": (np.arange(1, n + 1) + 2.0 * n, np.ones(n, int)),
    }
    for perm in itertools.permutations("ABC"):
        rename = dict(zip("ABC", perm, strict=True))
        rows = [(float(tt), int(ee), rename[g]) for g, (ts, es) in base.items() for tt, ee in zip(ts, es, strict=True)]
        rows = [rows[i] for i in rng.permutation(len(rows))]
        t = table(*map(list, zip(*rows, strict=True)), kind="multivariable")
        out = run(t, "mv_survival", x=0, y=1, factor=2, post="ALL_VS_ALL")
        m = out["multipleComparisons"]
        pairs = {}
        for e in m["tests"].values():
            for f in e["value"].values():
                pairs[frozenset((level(e["id"]), level(f["id"])))] = f["value"]
        names = sorted({rename[g] for g in base})
        inverse = {v: k for k, v in rename.items()}
        keys = [frozenset(p) for p in itertools.combinations(names, 2)]
        chis = []
        for k in keys:
            g1, g2 = sorted(k)
            chis.append(logrank_two(*base[inverse[g1]], *base[inverse[g2]]))
        raw = [stats.chi2.sf(c, 1) for c in chis]
        adj = holm_sidak(raw)
        for k, c, a in zip(keys, chis, adj, strict=True):
            v = pairs[k]
            assert v["status"] == "VALID"
            assert v["statistic"] == pytest.approx(c, rel=1e-9), (perm, sorted(k))
            assert v["pValueAdjusted"]["value"] == pytest.approx(a, rel=1e-9), (perm, sorted(k))
            assert v["pValueAdjusted"]["isSignificant"] == (a < 0.05)
        assert m["comparisonCount"] == 3
        assert m["significantCount"] == sum(a < 0.05 for a in adj)
        shown = {frozenset((level(a), level(b))): p for a, b, p in native.comparisons(out)}
        for k, a in zip(keys, adj, strict=True):
            assert shown[k] == pytest.approx(a, rel=1e-12)


# ----------------------------------------------------------------- H29 neighbour
def test_h29_within_rows_family_and_graph():
    """Valid neighbour of H29 (no identical row): each within-row comparison of the repeated
    measures two-way ANOVA uses the pooled residual MS of the within-subject stratum (Prism's rule
    for two repeated levels, verified in Prism 11.1, E-audit6), Holm-Sidak over the family; the
    graph draws one star bar per significant adjusted P."""
    _, t, _, _ = case("two_way")
    rng = np.random.default_rng(29)
    for ds in t.datasets:
        ds.subcolumns = [[str(round(float(v) + rng.normal(), 3)) if v else v for v in col] for col in ds.subcolumns]
    opts = {
        "compare": "COMPARE_CELLS_BY_COLUMNS_WITHIN_ROWS_SINGLE_FAMILY",
        "design": "REPEATED_MEASURES_BY_COLS",
        "test": "HOLM_SIDAK",
    }
    d = Document.new()
    t = d.add_table(t, with_graph=False)
    a = d.add_analysis(t, catalog.by_key("two_way"), opts)
    out = d.results(a)
    assert out["status"]["error"] == "VALID"
    model = next(v for k, v in out.items() if k.endswith("Model"))
    tests = model["multipleComparisons"]["tests"]
    found = {}
    for e in tests.values():
        for f in e["value"].values():
            found[f["id"]["row"]["idx"]] = f["value"]
    assert sorted(found) == list(range(t.n_rows))
    raw = []
    for row, (_, se, df, p) in enumerate(rm_by_columns_simple_effects(t)):
        raw.append(p)
        assert found[row]["status"] == "VALID"
        assert found[row]["meansDifferenceSE"] == pytest.approx(se, rel=1e-9) and found[row]["df"] == df
        assert found[row]["pValueIndividual"]["value"] == pytest.approx(p, rel=1e-9)
    adj = holm_sidak(raw)
    for row in range(t.n_rows):
        assert found[row]["pValueAdjusted"]["value"] == pytest.approx(adj[row], rel=1e-9)
        assert found[row]["pValueAdjusted"]["isSignificant"] == (adj[row] < 0.05)
    g = native.graph(d.project, d.add_native_graph(t, style="grp_bars"), d.results, d.source_of)
    bars = [b for b in g.significance if "*" in b["label"]]
    assert len(bars) == sum(p < 0.05 for p in adj), g.significance
    assert all(math.isfinite(b["y"]) for b in g.significance)


def test_root_is_repository():
    assert (Path(ROOT) / "refract" / "stats" / "catalog.py").is_file()
