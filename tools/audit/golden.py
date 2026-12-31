"""Golden snapshot of layer 7 (version regression): numeric outputs, statuses, decisions and
warnings of every catalog entry on a fixed synthetic set.

    python -m tools.audit.golden            # compare the working tree with tests/audit/golden.json
    python -m tools.audit.golden --write    # regenerate tests/audit/golden.json (review the diff)

The set: each entry's matrix case (tests/audit/support.MATRIX) with its default options, plus one
variant per option of each choice field of its dialog but the Output tab's (the other fields at their defaults). A
variant that Refract refuses is recorded with its refusal message.

Comparison (also tests/audit/test_layer7_regression.py) reports added and removed fields, status,
decision (isSignificant, isDiscovery, ...) and warning changes, and numbers that drift beyond
REL/ABS. A difference is accepted only when a row of tests/audit/intentional_changes.csv matches it
(entry, variant and path are fnmatch patterns; kind is one of added, removed, status, decision,
warning, numeric, text or *; evidence names the commit, finding or decision). After an accepted
change the integrator regenerates the snapshot with --write and empties the matched rows.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PATH = ROOT / "tests" / "audit" / "golden.json"
INTENTIONAL = ROOT / "tests" / "audit" / "intentional_changes.csv"
REL, ABS = 1e-6, 1e-9  # numeric drift tolerance (iterative fits differ in the last digits across BLAS)
KINDS = ("added", "removed", "status", "decision", "warning", "numeric", "text")


# Options a variant needs to be determinate on its set. The default second equation, a dose-response
# curve, has no best fit to the straight line of mv_nonlinear: where it stops depends on the platform.
WITH = {("mv_nonlinear", "cmp=TWO_MODLES"): {"cmp_equation": "quadratic"}}


def variants(key: str) -> list[tuple[str, dict]]:
    from refract.stats import catalog
    from tests.audit.support import case

    _, _, _, opts = case(key)
    out = [("default", dict(opts))]
    for f in catalog.by_key(key).fields:
        if f.kind not in ("choice", "equation") or f.tab == "Output":  # Output: how the numbers are written, not the numbers
            continue
        for value, _label in f.options:
            if value == f.default or f.key in opts:
                continue
            name = f"{f.key}={value}"
            out.append((name, {**opts, f.key: value, **WITH.get((key, name), {})}))
    return out


def snapshot_entry(key: str) -> dict:
    from tests.audit.support import case, is_domain_refusal, leaves, run

    out = {}
    for name, opts in variants(key):
        _, t, sets, _ = case(key)
        try:
            res = run(t, key, sets, **opts)
        except Exception as exc:  # noqa: BLE001 - recorded
            kind = "refused" if is_domain_refusal(exc) else "crash"
            out[name] = {"/_outcome": f"{kind}: {type(exc).__name__}: {str(exc)[:160]}"}
            continue
        lv = {p: v for p, v in leaves(res).items() if not _beyond_rows(p)}
        out[name] = {p: (list(v) if isinstance(v, tuple) else _num(v)) for p, v in lv.items()}
    return out


TABLE_ROWS = 20  # result tables (curves, listings) are kept to their first rows


def _beyond_rows(path: str) -> bool:
    m = re.search(r"/_tables/.*?\[(\d+)\]", path)
    return bool(m) and int(m.group(1)) >= TABLE_ROWS


def _num(v):
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)  # 'nan', 'inf', '-inf' (JSON has no non-finite numbers)
    return v


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def snapshot() -> dict:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from tests.audit.support import catalog_keys, ensure_app

    ensure_app()
    import numpy
    import scipy

    return {
        "meta": {
            "generated_from": _git_commit(),
            "numpy": numpy.__version__,
            "scipy": scipy.__version__,
            "tolerance": {"rel": REL, "abs": ABS},
            "note": "Regenerate with python -m tools.audit.golden --write after an accepted change.",
        },
        "entries": {key: snapshot_entry(key) for key in catalog_keys()},
    }


def kind_of(path: str, old, new) -> str:
    if old is None:
        return "added"
    if new is None:
        return "removed"
    last = path.rsplit("/", 1)[-1]
    if last in ("status", "error", "_outcome") or path.endswith("/status/error"):
        return "status"
    if last in ("isSignificant", "isDiscovery", "isGaussian", "passedNormalityTest"):
        return "decision"
    if last == "warning":
        return "warning"
    if isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool):
        return "numeric"
    return "text"


_MISSING = object()


def compare_variant(old: dict, new: dict) -> list[tuple[str, str, object, object]]:
    """[(kind, path, old, new)] for one variant."""
    out = []
    for p in sorted(set(old) | set(new)):
        a, b = old.get(p, _MISSING), new.get(p, _MISSING)
        if a is _MISSING:
            out.append(("added", p, None, b))
        elif b is _MISSING:
            out.append(("removed", p, a, None))
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) \
                and not isinstance(b, bool):
            if not (a == b or abs(a - b) <= max(ABS, REL * max(abs(a), abs(b)))):
                out.append(("numeric", p, a, b))
        elif a != b:
            out.append((kind_of(p, a, b), p, a, b))
    return out


def compare_entry(key: str, old: dict | None, new: dict) -> list[tuple[str, str, str, object, object]]:
    """[(variant, kind, path, old, new)]; a missing golden entry is one 'added' difference."""
    if old is None:
        return [("*", "added", "(entry)", None, "not in golden.json")]
    out = []
    for v in sorted(set(old) | set(new)):
        if v not in old:
            out.append((v, "added", "(variant)", None, "new variant"))
        elif v not in new:
            out.append((v, "removed", "(variant)", "variant", None))
        else:
            out += [(v, k, p, a, b) for k, p, a, b in compare_variant(old[v], new[v])]
    return out


def load_intentional(path: Path = INTENTIONAL) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("entry") or "").strip() and not r["entry"].startswith("#")]
    for r in rows:
        if r["kind"] not in (*KINDS, "*"):
            raise ValueError(f"intentional_changes.csv: unknown kind {r['kind']!r}")
        if not (r.get("evidence") or "").strip():
            raise ValueError(f"intentional_changes.csv: row {r} has no evidence")
    return rows


def accepted(key: str, variant: str, kind: str, path: str, rules: list[dict]) -> bool:
    return any(
        fnmatch.fnmatchcase(key, r["entry"])
        and fnmatch.fnmatchcase(variant, r["variant"] or "*")
        and fnmatch.fnmatchcase(path, r["path"] or "*")
        and r["kind"] in (kind, "*")
        for r in rules
    )


def unexplained(key: str, golden: dict, rules: list[dict]) -> list[str]:
    new = snapshot_entry(key)
    old = golden["entries"].get(key)
    return [
        f"{key} [{v}] {k} {p}: {a!r} -> {b!r}"
        for v, k, p, a, b in compare_entry(key, old, new)
        if not accepted(key, v, k, p, rules)
    ]


def load(path: Path = PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="regenerate tests/audit/golden.json")
    ap.add_argument("--path", type=Path, default=PATH)
    a = ap.parse_args(argv)
    if a.write:
        snap = snapshot()
        a.path.write_text(json.dumps(snap, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        n = sum(len(v) for v in snap["entries"].values())
        print(f"wrote {a.path}: {len(snap['entries'])} entries, {n} variants")
        return 0
    if not a.path.is_file():
        print(f"missing {a.path}: run with --write", file=sys.stderr)
        return 2
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from tests.audit.support import catalog_keys, ensure_app

    ensure_app()
    golden, rules = load(a.path), load_intentional()
    problems = []
    for key in catalog_keys():
        problems += unexplained(key, golden, rules)
    problems += [f"{k}: entry in golden.json but not in the catalog" for k in golden["entries"] if k not in catalog_keys()]
    for line in problems:
        print(line)
    print(f"{len(problems)} unexplained differences")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
