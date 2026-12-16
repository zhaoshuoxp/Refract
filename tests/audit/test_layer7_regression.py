"""Layer 7 - version regression.

* The 49 case identities of the audit (tests/audit/cases.csv, finding id -> original pytest case
  -> permanent test id) are kept, every permanent id names a test of test_findings.py, and the
  three formerly passing cases (H08, H10, H11, regressed since e5668f7) stay in the register.
* Golden snapshot (tests/audit/golden.json, tools/audit/golden.py): per catalog entry, added or
  removed fields, status, decision and warning changes and numeric drift beyond rel 1e-6 fail
  unless tests/audit/intentional_changes.csv lists them with evidence.
"""

from __future__ import annotations

import csv
import re

import pytest

from tools.audit import golden as gd

from . import test_findings
from .support import AUDIT_DIR, catalog_keys

CASES = AUDIT_DIR / "cases.csv"
GOLDEN = gd.load() if gd.PATH.is_file() else {"entries": {}, "meta": {}}
RULES = gd.load_intentional()


def case_rows():
    with CASES.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_case_register_identities():
    rows = case_rows()
    assert len(rows) == 49
    assert {r["finding"] for r in rows} == {f"H{i:02d}" for i in range(1, 32)}
    assert len({r["original_pytest_case"] for r in rows}) == 49
    assert len({r["permanent_test_id"] for r in rows}) == 49
    for r in rows:
        pid = r["permanent_test_id"]
        assert pid.startswith("tests/audit/test_findings.py::"), pid
        name = pid.split("::", 1)[1]
        assert name == r["original_pytest_case"].split("::", 1)[1], r
        func = re.sub(r"\[.*\]$", "", name)
        assert callable(getattr(test_findings, func, None)), pid


def test_review_regressions_are_mandatory():
    from tools.audit import manifest

    rows = [r for r in manifest.load() if r["original_suite"] == "review-2aea9d2"]
    assert {r["finding"] for r in rows} == {f"R{i:02d}" for i in range(1, 17)}
    assert len({r["permanent_id"] for r in rows}) == len(rows)
    for row in rows:
        assert row["scope"] == "quick" and row["layer"] == manifest.layer_of(row["permanent_id"])
        assert f"::test_{row['finding'].lower()}_" in row["permanent_id"]


def test_formerly_passing_cases_kept():
    rows = {r["finding"]: r for r in case_rows()}
    for f in ("H08", "H10", "H11"):
        assert rows[f]["e5668f7"] == "pass" and rows[f]["regressed"] == "yes", rows[f]
        assert rows[f]["permanent_test_id"], rows[f]
    regressed = sorted(f for f, r in rows.items() if r["regressed"] == "yes")
    assert regressed == ["H08", "H10", "H11"]


def test_findings_are_never_skipped():
    """No skip/xfail marker may sit on a finding test (the runner also rejects skipped outcomes)."""
    src = (AUDIT_DIR / "test_findings.py").read_text(encoding="utf-8")
    for bad in ("pytest.mark.skip", "pytest.mark.xfail", "pytest.skip(", "pytest.xfail(", "importorskip"):
        assert bad not in src, bad


def test_golden_covers_catalog():
    assert GOLDEN["entries"], f"{gd.PATH} missing: python -m tools.audit.golden --write"
    missing = sorted(set(catalog_keys()) - set(GOLDEN["entries"]))
    stale = sorted(set(GOLDEN["entries"]) - set(catalog_keys()))
    assert not missing, f"catalog entries without a golden snapshot: {missing}"
    assert not stale, f"golden entries no longer in the catalog: {stale}"


def test_intentional_changes_file_is_valid():
    with gd.INTENTIONAL.open(newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == ["entry", "variant", "path", "kind", "old", "new", "evidence"]
    for r in RULES:
        assert r["evidence"].strip()


@pytest.mark.parametrize("key", list(dict.fromkeys(catalog_keys() + list(GOLDEN["entries"]))))
def test_golden(key):
    assert key in GOLDEN["entries"], "new catalog entry: regenerate golden.json and review"
    assert key in catalog_keys(), "entry removed from the catalog: regenerate golden.json"
    problems = gd.unexplained(key, GOLDEN, RULES)
    assert not problems, "\n".join(problems[:25]) + (f"\n... {len(problems)} in all" if len(problems) > 25 else "")
