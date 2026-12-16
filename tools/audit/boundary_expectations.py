"""Expected outcome per (analysis, boundary case): the reviewed data file of layer 5.

    python -m tools.audit.boundary_expectations            # compare, print the differences
    python -m tools.audit.boundary_expectations --write    # regenerate tests/audit/boundary_expectations.csv

Each catalog entry's matrix table is varied 13 ways (16 with X: missing, blank first/last data set,
one or two rows, zero, constant, decimal, ties, negative, sparse, every other value excluded,
reversed, blank X, equal X, reversed X). Each run is classified (tests/audit/support.classify):

    valid        a result with no unavailable part
    unavailable  a defined unavailable field or an explicit non-valid status
    rejected     a domain refusal (a ValueError with a meaningful message)
    crash / nonfinite / p_range / empty   defects: an exception that is not a domain refusal, NaN/inf
                 or a P outside [0, 1] under a VALID status, or no output at all

with the result's status code and the Python warnings it raised. A defect row is only accepted when
TRIAGE below names the finding (or new observation) it belongs to; tests/audit/
test_layer5_boundary.py fails on any row that differs from the file, on an untriaged defect and on
a catalog entry without rows. After a deliberate change: run --write, review the diff of the CSV
(git diff tests/audit/boundary_expectations.csv) and commit it with the change.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PATH = ROOT / "tests" / "audit" / "boundary_expectations.csv"
FIELDS = ["analysis", "case", "outcome", "status", "warnings", "triage"]

# Reviewed dispositions of the defect rows (key, case) -> finding id and note. "*" matches any case.
# A defect row without an entry is written as "untriaged" and fails the boundary test.
TRIAGE: dict[tuple[str, str], str] = {
    ("bland_altman", "missing"): "H21: no usable pairs gives VALID with NaN bias/SD/limits",
    ("bland_altman", "blank_first"): "H21: no usable pairs gives VALID with NaN bias/SD/limits",
    ("bland_altman", "sparse"): "H21: no usable pairs gives VALID with NaN bias/SD/limits",
    ("bland_altman", "one"): "H21: one pair gives VALID with NaN SD/limits",
    ("one_way", "two"): "H16: Brown-Forsythe variance test with undefined F under VALID",
    ("one_way", "ties"): "H16: Brown-Forsythe variance test with undefined F/P under VALID",
    ("one_way", "sparse"): "H16: Brown-Forsythe variance test with undefined F under VALID",
    ("two_way", "zero"): "H17: zero residual divides by zero (two-way ANOVA)",
    ("nested_t", "zero"): "H17: zero residual divides by zero (nested t)",
    ("nested_one_way", "zero"): "H17 sibling: zero residual, singular matrix (nested one-way)",
    ("nested_t", "constant"): "H17 sibling: nesting test chi-square NaN under VALID",
    ("nested_one_way", "constant"): "H17 sibling: nesting test chi-square NaN under VALID",
    ("cox", "missing"): "H18: Cox without complete records indexes an empty array",
    ("cox", "blank_first"): "H18: Cox without complete records indexes an empty array",
    ("cox", "sparse"): "H18: Cox without complete records indexes an empty array",
    ("cox", "two"): "H07/H18: Cox on two rows raises a math domain error",
    ("auc", "one"): "H23: one-point AUC percentage NaN under VALID",
    ("auc", "equal_x"): "H23 sibling: zero-width AUC percentage NaN under VALID",
    ("nonlinear", "equal_x"): "B-new-1: nonlinear fit with all X equal raises LinAlgError (SVD)",
    ("interpolate", "equal_x"): "B-new-1: interpolation fit with all X equal raises LinAlgError (SVD)",
    ("interpolate", "missing"): "B-new-2: interpolation with no usable point raises a zero-size array error",
    ("interpolate", "blank_first"): "B-new-2: interpolation with no usable point raises a zero-size array error",
    ("interpolate", "blank_last"): "B-new-2: interpolation with no usable point raises a zero-size array error",
    ("interpolate", "blank_x"): "B-new-2: interpolation with no usable point raises a zero-size array error",
    ("column_stats", "one"): "B-new-3: SD/SEM/CI of a single value are NaN under VALID (not 'undefined')",
    ("one_way", "one"): "B-new-3: SD/SEM/CI of a single value are NaN under VALID (not 'undefined')",
    ("one_sample", "one"): "B-new-3: SD/SEM/CI of a single value are NaN under VALID (not 'undefined')",
    ("normality", "one"): "B-new-3: SD/SEM/CI of a single value are NaN under VALID (not 'undefined')",
    ("frequency", "one"): "B-new-3: SD/SEM/CI of a single value are NaN under VALID (not 'undefined')",
    ("mv_desc", "one"): "B-new-3: SD/SEM/CI of a single value are NaN under VALID (not 'undefined')",
    ("mv_t", "two"): "B-new-3: SD/SEM/CI of a single value are NaN under VALID (not 'undefined')",
    ("column_stats", "zero"): "B-new-4: coefficient of variation of all-zero data is NaN under VALID",
    ("mv_desc", "zero"): "B-new-4: coefficient of variation of all-zero data is NaN under VALID",
    ("hclust", "*"): "B-new-5: cophenetic correlation of tied distances is NaN under VALID",
    ("kmeans", "ties"): "B-new-6: k-means Calinski-Harabasz/F NaN under VALID for tied data",
}


def triage_of(key: str, name: str) -> str:
    return TRIAGE.get((key, name)) or TRIAGE.get((key, "*")) or "untriaged"


def compute() -> list[dict]:
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from tests.audit import support

    support.ensure_app()
    rows = []
    for key, name in support.boundary_combinations():
        o = support.boundary_outcome(key, name)
        rows.append(
            {
                "analysis": key,
                "case": name,
                "outcome": o["outcome"],
                "status": o["status"],
                "warnings": " | ".join(o["warnings"]),
                "triage": triage_of(key, name) if o["outcome"] in support.DEFECTS else "",
            }
        )
    return rows


def load(path: Path = PATH) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write(rows: list[dict], path: Path = PATH) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def diff(expected: list[dict], observed: list[dict]) -> list[str]:
    e = {(r["analysis"], r["case"]): r for r in expected}
    o = {(r["analysis"], r["case"]): r for r in observed}
    out = []
    for k in sorted(set(e) | set(o)):
        if k not in e:
            out.append(f"{k}: new combination {o[k]['outcome']}")
        elif k not in o:
            out.append(f"{k}: combination gone (expected {e[k]['outcome']})")
        else:
            for f in ("outcome", "status", "warnings"):
                if e[k][f] != o[k][f]:
                    out.append(f"{k}: {f} {e[k][f]!r} -> {o[k][f]!r}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="regenerate the expectations file")
    ap.add_argument("--path", type=Path, default=PATH)
    a = ap.parse_args(argv)
    rows = compute()
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    print(f"{len(rows)} combinations: {counts}")
    untriaged = [r for r in rows if r["triage"] == "untriaged"]
    if a.write:
        write(rows, a.path)
        print(f"wrote {a.path}")
        for r in untriaged:
            print(f"UNTRIAGED defect: {r['analysis']}/{r['case']}: {r['outcome']} (add it to TRIAGE)")
        return 1 if untriaged else 0
    if not a.path.is_file():
        print(f"missing {a.path}: run with --write", file=sys.stderr)
        return 2
    d = diff(load(a.path), rows)
    for line in d:
        print(line)
    return 1 if d or untriaged else 0


if __name__ == "__main__":
    sys.exit(main())
