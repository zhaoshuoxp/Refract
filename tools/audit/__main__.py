"""Refract's audit runner - the same command locally and in CI (see docs/testing.md).

    python -m tools.audit                  quick: lint, the original reproductions, R01-R16, earlier checks,
                                           deterministic references, layers 1/2/3/4-light/5/6-light/7/8-light,
                                           mandatory-case manifest check
    python -m tools.audit --full           everything: the full project suite, all exported-script
                                           reruns, layer-4 stress (4,000 shifts, mixed models),
                                           more randomized examples and layer-8 resource stress
    python -m tools.audit --local-prism    adds the private local Prism reference checks
                                           (licensed machine only; refused in CI)

Options: --results DIR (default build/audit/<mode>-<time>), --seed N (REFRACT_AUDIT_SEED),
--examples N (randomized examples per test), --corpus PATH (local Prism data).

Exit status: 0 green; 1 a failure, a lint error, or a missing/uncollected/skipped/xfailed/duplicated
mandatory case; 2 a missing dependency or test file. Writes summary.json, summary.md, junit.xml,
pytest.log and report.json into the results directory.
"""

from __future__ import annotations

import argparse
import collections
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.audit import manifest as mf

REQUIRED_MODULES = ["numpy", "scipy", "PySide6", "pytest", "hypothesis", "statsmodels", "pandas", "patsy"]
REQUIRED_FILES = [
    "tests/audit/__init__.py",
    "tests/audit/conftest.py",
    "tests/audit/support.py",
    "tests/audit/test_layer8_performance.py",
    "tests/audit/MANIFEST.csv",
    "tests/audit/cases.csv",
    "tests/audit/coverage.csv",
    "tests/audit/boundary_expectations.csv",
    "tests/audit/golden.json",
    "tests/audit/intentional_changes.csv",
    "tools/audit/pytest_plugin.py",
]
LINT_PATHS = ["refract", "tests", "tools/audit", "tools/audit_parity.py"]
DEFAULT_SEED = 20261215


def preflight() -> list[str]:
    problems = []
    for m in REQUIRED_MODULES:
        try:
            importlib.import_module(m)
        except ImportError as e:
            problems.append(f"missing dependency {m!r} ({e}); install with: python -m pip install -e \".[test]\" "
                            "-c tools/audit/constraints.txt")
    ruff = subprocess.run([sys.executable, "-m", "ruff", "--version"], capture_output=True, text=True, check=False)
    if ruff.returncode:
        problems.append("missing dependency 'ruff' (python -m ruff); install the [test] extra")
    for f in REQUIRED_FILES:
        if not (ROOT / f).is_file():
            problems.append(f"missing required file {f}")
    if (ROOT / "tests/audit/MANIFEST.csv").is_file():
        try:
            rows = mf.load()
        except (ValueError, KeyError) as e:
            problems.append(f"unreadable MANIFEST.csv: {e}")
            rows = []
        for path in sorted({r["permanent_id"].split("::")[0] for r in rows if r["scope"] != "local-prism"}):
            if not (ROOT / path).is_file():
                problems.append(f"missing test file named by MANIFEST.csv: {path}")
    return problems


def versions() -> dict:
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for m in ["numpy", "scipy", "PySide6", "pytest", "hypothesis", "statsmodels", "pandas"]:
        try:
            out[m] = importlib.import_module(m).__version__
        except Exception:  # noqa: BLE001 - reported as missing
            out[m] = "missing"
    return out


def git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def lint(results: Path) -> tuple[bool, str]:
    res = subprocess.run([sys.executable, "-m", "ruff", "check", *LINT_PATHS], cwd=ROOT, capture_output=True,
                         text=True, check=False)
    (results / "ruff.log").write_text(res.stdout + res.stderr, encoding="utf-8")
    return res.returncode == 0, (res.stdout + res.stderr).strip()


def run_pytest(mode: str, results: Path, seed: int, examples: int) -> tuple[int, dict, float]:
    report = results / "report.json"
    env = {
        **os.environ,
        "QT_QPA_PLATFORM": "offscreen",
        "REFRACT_AUDIT_SEED": str(seed),
        "REFRACT_AUDIT_EXAMPLES": str(examples),
        "REFRACT_AUDIT_RESULTS": str(results),
        "REFRACT_AUDIT_REPORT": str(report),
        "REFRACT_SETTINGS": str(results / "refract.ini"),
        "HYPOTHESIS_STORAGE_DIRECTORY": str(results / "hypothesis"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    targets = ["tests/audit", "-m", "not full"] if mode == "quick" else ["tests"]
    cmd = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-p", "tools.audit.pytest_plugin",
           f"--junitxml={results / 'junit.xml'}", "-q", "-rfEsx", "--tb=short", *targets]
    print("$ " + " ".join(cmd[1:]), flush=True)
    t0 = time.time()
    with (results / "pytest.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            if not line.startswith(("qt.", "  warnings.warn")):
                sys.stdout.write(line)
        rc = proc.wait()
    elapsed = time.time() - t0
    data = json.loads(report.read_text(encoding="utf-8")) if report.is_file() else {"tests": {}, "collected": []}
    return rc, data, elapsed


def layer_counts(data: dict, rows: list[dict]) -> dict:
    layer = {r["permanent_id"]: r["layer"] for r in rows}
    out: dict = collections.defaultdict(collections.Counter)
    for nodeid, e in data.get("tests", {}).items():
        out[layer.get(nodeid) or mf.layer_of(nodeid)][e["outcome"]] += 1
    return {k: dict(v) for k, v in sorted(out.items())}


def finding_of(nodeid: str, rows: list[dict]) -> str:
    return next((r["finding"] for r in rows if r["permanent_id"] == nodeid and r["finding"]), "")


def write_summary(results: Path, summary: dict) -> None:
    (results / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    s = summary
    lines = [
        f"# Refract audit - {s['mode']} - {'PASS' if s['exit'] == 0 else 'FAIL'}",
        "",
        f"- commit `{s['commit']}`{' (uncommitted changes)' if s['dirty'] else ''}, branch `{s['branch']}`",
        f"- {', '.join(f'{k} {v}' for k, v in s['versions'].items())}",
        f"- seed REFRACT_AUDIT_SEED={s['seed']}, randomized examples per test {s['examples']}",
        f"- lint: {'ok' if s['lint_ok'] else 'FAILED (ruff.log)'}",
        f"- pytest exit {s['pytest_exit']}, {s['elapsed']:.0f} s; outcomes {s['outcomes']}",
        f"- mandatory cases: {s['manifest']['mandatory']} required; {len(s['manifest']['problems'])} problems",
        "",
        "## Tests per layer",
        "",
        "| layer | outcomes |",
        "|---|---|",
        *[f"| {k} | {v} |" for k, v in s["layers"].items()],
    ]
    if s["manifest"]["problems"]:
        lines += ["", "## Mandatory-case problems", "", *[f"- {p}" for p in s["manifest"]["problems"][:200]]]
    if s["failures"]:
        lines += ["", f"## Failures ({len(s['failures'])})", ""]
        for f in s["failures"][:300]:
            tag = f" [{f['finding']}]" if f["finding"] else ""
            lines.append(f"- `{f['test']}`{tag}: {f['message'][:240]}")
            lines.append(f"  - reproduce: `{f['reproduce']}`")
    if s.get("counterexamples"):
        lines += ["", "## Counterexamples", "", *[f"- {c}" for c in s["counterexamples"]]]
    if s.get("local_prism"):
        lines += ["", "## Local Prism checks (private, not for upload)", ""]
        lines += [f"- {k}: {'ok' if not v else '; '.join(v)[:500]}" for k, v in s["local_prism"].items()]
    (results / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.audit", description=__doc__.split("\n\n")[0])
    ap.add_argument("--full", action="store_true", help="everything (nightly, before packaging)")
    ap.add_argument("--local-prism", action="store_true", help="private local Prism checks (never in CI)")
    ap.add_argument("--results", type=Path, help="results directory (default build/audit/<mode>-<time>)")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("REFRACT_AUDIT_SEED", DEFAULT_SEED)))
    ap.add_argument("--examples", type=int, help="randomized examples per test (default 20 quick, 200 full)")
    ap.add_argument("--corpus", type=Path, default=ROOT / "corpus", help="local Prism data (--local-prism)")
    a = ap.parse_args(argv)
    mode = "full" if a.full else "quick"
    examples = a.examples or (200 if a.full else 20)
    if a.local_prism and (os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS")):
        print("error: --local-prism uses private local data and never runs in CI", file=sys.stderr)
        return 2
    if a.local_prism:
        from tools.audit import local_prism

        try:
            local_prism.check_corpus(a.corpus)
        except local_prism.Unavailable as e:
            print(f"error: --local-prism cannot run here: {e}. The private Prism documents exist only on the "
                  "licensed development machine.", file=sys.stderr)
            return 2
    stamp = time.strftime("%Y%m%d-%H%M%S")
    results = (a.results or ROOT / "build" / "audit" / f"{mode}-{stamp}").resolve()
    results.mkdir(parents=True, exist_ok=True)
    print(f"refract audit ({mode}); results in {results}", flush=True)

    problems = preflight()
    if problems:
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        (results / "summary.md").write_text("# Refract audit - preflight FAILED\n\n" + "\n".join(f"- {p}" for p in problems)
                                            + "\n", encoding="utf-8")
        return 2

    t0 = time.time()
    lint_ok, lint_tail = lint(results)
    print(f"lint (ruff check {' '.join(LINT_PATHS)}): {'ok' if lint_ok else 'FAILED'}", flush=True)
    if not lint_ok:
        print(lint_tail)
    rc, data, elapsed = run_pytest(mode, results, a.seed, examples)
    rows = mf.load()
    corpus_present = (a.corpus / "auto" / "audit1").is_dir()
    mres = mf.check(data, mode, rows, corpus_present=corpus_present)
    for p in mres["problems"]:
        print(f"MANDATORY: {p}")

    local = {}
    if a.local_prism:
        with (results / "local_prism.log").open("w", encoding="utf-8") as log:
            try:
                local = local_prism.run_all(a.corpus.resolve(), log)
            except local_prism.Unavailable as e:
                local = {"unavailable": [str(e)]}
        for k, v in local.items():
            print(f"local-prism {k}: {'ok' if not v else str(len(v)) + ' problems'}")
            for p in v[:20]:
                print(f"  {p}")

    outcomes = collections.Counter(e["outcome"] for e in data.get("tests", {}).values())
    failures = []
    for nodeid, e in sorted(data.get("tests", {}).items()):
        if e["outcome"] in ("failed", "error", "collection_error"):
            failures.append({
                "test": nodeid,
                "finding": finding_of(nodeid, rows),
                "message": e.get("text", "").strip().splitlines()[0] if e.get("text") else "",
                "reproduce": f"REFRACT_AUDIT_SEED={a.seed} REFRACT_AUDIT_EXAMPLES={examples} QT_QPA_PLATFORM=offscreen "
                             f"python -m pytest '{nodeid}'",
                "counterexample": e.get("counterexample", ""),
            })
    counterexamples = sorted(str(p.relative_to(results)) for p in (results / "counterexamples").glob("*.json")) \
        if (results / "counterexamples").is_dir() else []
    failed = bool(rc != 0 or not lint_ok or mres["problems"] or any(local.values()) or not data.get("collected"))
    summary = {
        "mode": mode,
        "commit": git("rev-parse", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(git("status", "--porcelain")),
        "versions": versions(),
        "seed": a.seed,
        "examples": examples,
        "lint_ok": lint_ok,
        "pytest_exit": rc,
        "elapsed": elapsed,
        "total_seconds": time.time() - t0,
        "collected": len(data.get("collected", [])),
        "outcomes": dict(outcomes),
        "layers": layer_counts(data, rows),
        "manifest": mres,
        "failures": failures,
        "findings_failing": sorted({f["finding"] for f in failures if f["finding"]}),
        "counterexamples": counterexamples,
        "local_prism": local,
        "exit": 1 if failed else 0,
    }
    write_summary(results, summary)
    print(f"\n{'PASS' if not failed else 'FAIL'}: {dict(outcomes)}; lint {'ok' if lint_ok else 'failed'}; "
          f"{len(mres['problems'])} mandatory-case problems; {summary['total_seconds']:.0f} s")
    if failures:
        print(f"{len(failures)} failing tests; findings still failing: {', '.join(summary['findings_failing']) or '-'}")
    print(f"summary: {results / 'summary.md'}")
    return summary["exit"]


if __name__ == "__main__":
    sys.exit(main())
