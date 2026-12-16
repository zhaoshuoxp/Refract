"""The mandatory-case manifest: tests/audit/MANIFEST.csv.

Columns: original_suite, original_id, permanent_id, layer, scope, finding, note.

* original_suite/original_id: where a case came from - "project" (the 787 tests of tests/ at the
  audit baseline), an audit-4 bundle file (test_*.py node ids, or a CSV script row such as
  boundary.py::two_way/zero), or "new" (added with the permanent suite).
* permanent_id: the pytest node id that now carries the assertion (several originals may map to
  one permanent test; deduplication keeps equivalent assertions).
* scope: quick (python -m tools.audit), full (only --full), local (needs the private local
  corpus or Prism documents found on this machine; without corpus/ it may be skipped or, when it is
  parametrized over local files, not collected at all - never in a local run with the corpus),
  local-prism (the --local-prism step, not pytest). Set REFRACT_LOCAL_DATA_ROOTS= (empty) to
  simulate a machine without local Prism documents.

    python -m tools.audit.manifest --check REPORT.json --mode quick|full
    python -m tools.audit.manifest --update     # refresh "new"/"project" rows from collection

--update never drops a mapped row (bundle origins): a mapped permanent id that is no longer
collected is an error to resolve by hand. Review every MANIFEST diff like code.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "tests" / "audit" / "MANIFEST.csv"
FIELDS = ["original_suite", "original_id", "permanent_id", "layer", "scope", "finding", "note"]
SCOPES = ("quick", "full", "local", "local-prism")
REGRESSION_PREFIXES = ("tests/test_audit4_",)  # project regression tests that are mandatory as well
OK_LOCAL_SKIP = ("not present", "not generated locally", "local corpus", "no local", "needs the local")


def load(path: Path = PATH) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if r["scope"] not in SCOPES:
            raise ValueError(f"MANIFEST.csv: bad scope {r['scope']!r} in {r}")
    return rows


def write(rows: list[dict], path: Path = PATH) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def mandatory(rows: list[dict], mode: str) -> dict[str, list[dict]]:
    """permanent id -> manifest rows that require it in this mode (local rows included: they are
    judged by check())."""
    scopes = {"quick": ("quick",), "full": ("quick", "full", "local")}[mode]
    out: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        if r["scope"] in scopes:
            out[r["permanent_id"]].append(r)
    return out


def check(report: dict, mode: str, rows: list[dict] | None = None, corpus_present: bool = False) -> dict:
    """Compare a pytest_plugin report with the manifest. Returns {problems: [...], counts: {...}}.

    Problems: a mandatory case not collected (missing/uncollected or deselected), collected twice,
    skipped (except a local case skipped for missing private data when the corpus is absent),
    xfailed/xpassed, failed or errored; any skip/xfail anywhere under tests/audit; collection
    errors."""
    rows = load() if rows is None else rows
    need = mandatory(rows, mode)
    tests = report.get("tests", {})
    collected = report.get("collected", [])
    counts = collections.Counter(collected)
    problems: list[str] = []
    for nodeid, entry in tests.items():
        if entry.get("outcome") == "collection_error":
            problems.append(f"collection error: {nodeid}: {entry.get('text', '')[:300]}")
    for nodeid, n in counts.items():
        if n > 1:
            problems.append(f"duplicated: {nodeid} collected {n} times")
    outcome_counts: collections.Counter = collections.Counter()
    for pid, origin in sorted(need.items()):
        scope = origin[0]["scope"]
        if counts.get(pid, 0) == 0:
            if scope == "local" and not corpus_present:
                # parametrized over files of the private corpus: not even collected without it
                outcome_counts["not collected (local data absent)"] += 1
                continue
            why = "deselected" if pid in report.get("deselected", []) else "not collected"
            problems.append(f"missing mandatory case ({why}): {pid} [from {origin[0]['original_id']}]")
            outcome_counts["missing"] += 1
            continue
        e = tests.get(pid, {"outcome": "not run"})
        o = e["outcome"]
        outcome_counts[o] += 1
        if o == "passed":
            continue
        if o == "skipped" and scope == "local" and not corpus_present and any(
                s in e.get("text", "") for s in OK_LOCAL_SKIP):
            outcome_counts["skipped (local data absent)"] += 1
            continue
        if o in ("failed", "error"):
            continue  # reported with the failures
        problems.append(f"mandatory case {o}: {pid}: {e.get('text', '')[:200]}")
    for nodeid, e in tests.items():
        if nodeid.startswith("tests/audit/") and e["outcome"] in ("skipped", "xfailed", "xpassed") \
                and nodeid not in need:
            problems.append(f"audit test {e['outcome']} (not allowed): {nodeid}")
    return {"problems": problems, "mandatory": len(need), "outcomes": dict(outcome_counts)}


def collect() -> dict:
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "collect.json"
        env = {**os.environ, "REFRACT_AUDIT_REPORT": str(out), "QT_QPA_PLATFORM": "offscreen"}
        subprocess.run(
            [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
             "-p", "tools.audit.pytest_plugin", "tests"],
            cwd=ROOT, env=env, check=True, capture_output=True,
        )
        return json.loads(out.read_text(encoding="utf-8"))


def layer_of(pid: str) -> str:
    name = pid.split("::")[0].rsplit("/", 1)[-1]
    for k, layer in (("layer1", "1"), ("layer2", "2"), ("layer3", "3"), ("layer4", "4"), ("layer5", "5"),
                     ("layer6", "6"), ("layer7", "7"), ("layer8", "8"), ("test_findings", "findings"), ("test_prior", "2/6"),
                     ("test_ref_models", "2/3"), ("test_ref_lifecycle", "2/3/6"), ("test_ref_more", "2"),
                     ("test_enforcement", "enforcement")):
        if k in name:
            return layer
    return "project"


def update(path: Path = PATH) -> int:
    rows = load(path)
    rep = collect()
    collected = set(rep["collected"])
    full = set(rep["full_only"])
    mapped = [r for r in rows if r["original_suite"] not in ("new", "project")]
    gone = sorted({r["permanent_id"] for r in mapped if r["permanent_id"] not in collected and r["scope"] != "local-prism"})
    if gone:
        for g in gone:
            print(f"mapped permanent id no longer collected: {g}", file=sys.stderr)
        return 1
    known = {r["permanent_id"] for r in rows}
    project = [r for r in rows if r["original_suite"] == "project"]
    new = [r for r in rows if r["original_suite"] == "new" and r["permanent_id"] in collected]
    for pid in rep["collected"]:
        if pid.startswith("tests/audit/") and pid not in known:
            new.append({"original_suite": "new", "original_id": "-", "permanent_id": pid, "layer": layer_of(pid),
                        "scope": "full" if pid in full else "quick", "finding": "", "note": ""})
        elif pid.startswith(REGRESSION_PREFIXES) and pid not in known:
            # the regression tests written with the fixes of the fourth review (and its integration):
            # mandatory in the full run, which collects the whole project suite
            new.append({"original_suite": "new", "original_id": "-", "permanent_id": pid, "layer": "regression",
                        "scope": "full", "finding": "", "note": "fourth review fix regression test"})
    dropped = [r["permanent_id"] for r in rows if r["original_suite"] == "new" and r["permanent_id"] not in collected]
    for d in dropped:
        print(f"dropped new row (no longer collected): {d}")
    write(mapped + project + new, path)
    print(f"{path}: {len(mapped)} mapped, {len(project)} project, {len(new)} new rows")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", type=Path, help="a tools.audit.pytest_plugin report")
    ap.add_argument("--mode", choices=["quick", "full"], default="quick")
    ap.add_argument("--update", action="store_true")
    a = ap.parse_args(argv)
    if a.update:
        return update()
    if a.check:
        res = check(json.loads(a.check.read_text(encoding="utf-8")), a.mode)
        for p in res["problems"]:
            print(p)
        print(f"{res['mandatory']} mandatory cases, outcomes {res['outcomes']}, {len(res['problems'])} problems")
        return 1 if res["problems"] else 0
    rows = load()
    print(collections.Counter((r["original_suite"], r["scope"]) for r in rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
