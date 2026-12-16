"""Layer 1 - entry coverage. The expected set is the live catalog (refract.stats.catalog): every
entry must have exactly one matrix row (tests/audit/support.MATRIX), a coverage record
(tests/audit/coverage.csv: workflows, boundary cases, golden variants, independent verification),
boundary expectations and a golden snapshot. A new catalog entry without them fails here, a
removed one leaves stale rows that fail too, and duplicate keys fail."""

from __future__ import annotations

import collections
import csv
import json

import pytest

from refract.stats import catalog

from .support import AUDIT_DIR, MATRIX, case, catalog_keys

COVERAGE = AUDIT_DIR / "coverage.csv"
COLUMNS = ["entry", "table", "matrix", "workflows", "boundary_cases", "golden_variants",
           "independent_verification", "reference_tests"]


def coverage_rows():
    with COVERAGE.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_catalog_has_no_duplicate_keys():
    keys = catalog_keys()
    dup = [k for k, n in collections.Counter(keys).items() if n > 1]
    assert not dup, f"duplicate catalog keys: {dup}"
    classes = collections.Counter((c.analysis_class, c.key) for _, cs in catalog.CATALOG for c in cs)
    assert all(n == 1 for n in classes.values())


def test_matrix_matches_catalog():
    keys = set(catalog_keys())
    missing = sorted(keys - set(MATRIX))
    stale = sorted(set(MATRIX) - keys)
    assert not missing, f"catalog entries without a matrix row (tests/audit/support.py MATRIX): {missing}"
    assert not stale, f"matrix rows for entries no longer in the catalog: {stale}"
    assert len(keys) >= 49  # 49 at the audit


@pytest.mark.parametrize("key", list(dict.fromkeys(catalog_keys() + list(MATRIX))))
def test_matrix_case_builds(key):
    c, t, sets, _ = case(key)
    assert c.key == key
    assert t.kind in c.kinds
    n = len(sets) if sets is not None else len(t.datasets)
    assert n >= c.min_sets


def test_coverage_record_per_entry():
    rows = coverage_rows()
    assert rows and list(rows[0]) == COLUMNS, list(rows[0]) if rows else "empty coverage.csv"
    entries = [r["entry"] for r in rows]
    dup = [k for k, n in collections.Counter(entries).items() if n > 1]
    assert not dup, f"duplicate coverage rows: {dup}"
    assert set(entries) == set(catalog_keys()), (
        f"coverage.csv vs catalog: missing {sorted(set(catalog_keys()) - set(entries))}, "
        f"stale {sorted(set(entries) - set(catalog_keys()))}"
    )
    for r in rows:
        assert r["matrix"] == "yes", r
        assert r["workflows"] == "lifecycle;exclusion;exported scripts", r
        assert r["independent_verification"].strip(), f"{r['entry']}: record the independent check (or 'none')"
        assert MATRIX[r["entry"]].kind == r["table"], r


def test_coverage_counts_match_data_files():
    from tools.audit import boundary_expectations as be

    boundary = collections.Counter(r["analysis"] for r in be.load())
    golden = json.loads((AUDIT_DIR / "golden.json").read_text(encoding="utf-8"))["entries"]
    for r in coverage_rows():
        assert int(r["boundary_cases"]) == boundary[r["entry"]], r
        assert int(r["golden_variants"]) == len(golden.get(r["entry"], {})), r


def test_reference_tests_exist():
    """Each test named as independent verification exists (module::function)."""
    import importlib

    for r in coverage_rows():
        for ref in filter(None, (x.strip() for x in r["reference_tests"].split(";"))):
            module, func = ref.split("::")
            mod = importlib.import_module(f"{__package__}.{module}")
            assert hasattr(mod, func), f"{r['entry']}: {ref} not found"


def test_independently_verified_share():
    rows = coverage_rows()
    verified = [r for r in rows if r["reference_tests"].strip()]
    # 36 of 49 at the audit had a reference; the share must not fall
    assert len(verified) >= 36, f"only {len(verified)} entries have an independent reference"


@pytest.mark.parametrize("key", [c.key for _, group in catalog.CATALOG for c in group if c.max_sets is not None])
def test_r05_fixed_selection_dialog_contract(key):
    from refract.ui.analyze import AnalyzeDialog

    c, t, sets, _ = case(key)
    dlg = AnalyzeDialog(t)
    dlg.select(key)
    valid = sets if sets is not None else list(range(len(t.datasets)))
    assert c.min_sets <= len(valid) <= c.max_sets
    dlg.set_checked(valid[:c.min_sets - 1])
    dlg.accept()
    assert not dlg.result()
    dlg.set_checked(valid)
    dlg.accept()
    assert dlg.result()
