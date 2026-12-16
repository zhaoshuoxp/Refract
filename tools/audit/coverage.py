"""Layer-1 coverage record: tests/audit/coverage.csv, one row per catalog entry.

    python -m tools.audit.coverage            # check the file is current
    python -m tools.audit.coverage --write    # regenerate it

Columns: the entry, its matrix table kind, the workflows run on it, the number of boundary
combinations and golden variants, and the independent references applied to it (from
tests/audit/test_layer2_references.REFERENCES; 'none' means workflow and boundary checks only).
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
PATH = ROOT / "tests" / "audit" / "coverage.csv"
COLUMNS = ["entry", "table", "matrix", "workflows", "boundary_cases", "golden_variants",
           "independent_verification", "reference_tests"]


def rows() -> list[dict]:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from tests.audit.support import MATRIX, catalog_keys
    from tests.audit.test_layer2_references import REFERENCES
    from tools.audit import boundary_expectations as be

    boundary = collections.Counter(r["analysis"] for r in be.load())
    golden = json.loads((ROOT / "tests" / "audit" / "golden.json").read_text(encoding="utf-8"))["entries"]
    refs = collections.defaultdict(list)
    for entry, quantity, reference, method, tail, ci, corr, tol, test in REFERENCES:
        refs[entry].append((f"{quantity}: {reference} ({method}; tail {tail}; correction {corr}; {tol})", test))
    out = []
    for key in catalog_keys():
        r = refs.get(key, [])
        out.append({
            "entry": key,
            "table": MATRIX[key].kind if key in MATRIX else "?",
            "matrix": "yes" if key in MATRIX else "no",
            "workflows": "lifecycle;exclusion;exported scripts",
            "boundary_cases": boundary.get(key, 0),
            "golden_variants": len(golden.get(key, {})),
            "independent_verification": " | ".join(d for d, _ in r) or "none (workflow, boundary and golden only)",
            "reference_tests": ";".join(dict.fromkeys(t for _, t in r)),
        })
    return out


def render(data: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    return buf.getvalue()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    text = render(rows())
    if a.write:
        PATH.write_text(text, encoding="utf-8")
        print(f"wrote {PATH}")
        return 0
    if not PATH.is_file() or PATH.read_text(encoding="utf-8") != text:
        print(f"{PATH} is not current: python -m tools.audit.coverage --write", file=sys.stderr)
        return 1
    print(f"{PATH} is current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
