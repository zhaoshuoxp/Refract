"""The audit stays wired in: CI runs it, packaging waits for it, test-only
dependencies stay out of the application and its bundle (docs/testing.md)."""

import re

from .support import ROOT

WORKFLOWS = ROOT / ".github" / "workflows"
TEST_ONLY = ("pytest", "hypothesis", "statsmodels", "pandas", "ruff")


def _jobs(text: str) -> dict[str, str]:
    """Top-level jobs of a workflow file, name -> body (plain text, no YAML library)."""
    body = text.split("\njobs:\n", 1)[1]
    parts = re.split(r"^  ([A-Za-z0-9_-]+):\n", body, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def test_ci_runs_quick_and_full_audit():
    text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    jobs = _jobs(text)
    assert "python -m tools.audit --results" in jobs["quick"]
    assert "python -m tools.audit --full" in jobs["full"]
    assert "REFRACT_AUDIT_SEED" in jobs["full"] and "github.run_number" in jobs["full"]
    for trigger in ("push:", "pull_request:", "schedule:", "workflow_dispatch:"):
        assert f"\n  {trigger}" in text, trigger
    assert "--local-prism" not in text.replace("`--local-prism` refuses", "")
    assert "corpus" not in "\n".join(jobs.values())


def test_every_package_job_needs_the_full_audit():
    jobs = _jobs((WORKFLOWS / "package.yml").read_text(encoding="utf-8"))
    assert "python -m tools.audit --full" in jobs["check"]
    builds = [name for name in jobs if name != "check"]
    assert builds, "no build jobs found"
    for name in builds:
        assert re.search(r"^    needs: (check|\[[^\]]*\bcheck\b[^\]]*\])$", jobs[name], re.MULTILINE), \
            f"package job {name!r} does not need the check job"


def test_packaging_installs_no_test_dependencies():
    for script in (ROOT / "tools" / "packaging").iterdir():
        if script.suffix not in {".sh", ".ps1", ".py"}:
            continue
        for line in script.read_text(encoding="utf-8").splitlines():
            if "pip install" not in line or "venv-test" in line:  # the pre-build test venv is separate
                continue
            for name in TEST_ONLY:
                assert not re.search(rf"\b{name}\b", line), f"{script.name}: {line.strip()}"
            assert "[dev]" not in line and "[test]" not in line, f"{script.name}: {line.strip()}"


def test_application_does_not_import_test_dependencies():
    pattern = re.compile(rf"^\s*(import|from)\s+({'|'.join(TEST_ONLY)})\b", re.MULTILINE)
    offenders = [str(p.relative_to(ROOT)) for p in (ROOT / "refract").rglob("*.py")
                 if pattern.search(p.read_text(encoding="utf-8"))]
    assert not offenders, offenders


def test_project_dependencies_are_runtime_only():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    deps = re.search(r"^dependencies = \[(.*?)\]", text, re.MULTILINE | re.DOTALL).group(1)
    for name in TEST_ONLY:
        assert name not in deps, name


def _row(pid, scope):
    return {"original_suite": "project", "original_id": pid, "permanent_id": pid, "layer": "project",
            "scope": scope, "finding": "", "note": ""}


def test_manifest_check_rules():
    from tools.audit import manifest as mf
    rows = [_row("t.py::quick", "quick"), _row("t.py::full", "full"), _row("t.py::local[a.prism]", "local"),
            _row("t.py::local_skip", "local")]
    ok = {"collected": ["t.py::quick", "t.py::full", "t.py::local_skip"],
          "tests": {"t.py::quick": {"outcome": "passed"}, "t.py::full": {"outcome": "passed"},
                    "t.py::local_skip": {"outcome": "skipped", "text": "Skipped: no local Prism corpus"}}}
    # without the private data a local case may be absent (parametrized over local files) or skipped
    assert mf.check(ok, "full", rows, corpus_present=False)["problems"] == []
    # with it, both are problems
    probs = mf.check(ok, "full", rows, corpus_present=True)["problems"]
    assert any("missing mandatory case" in p and "local[a.prism]" in p for p in probs)
    assert any("mandatory case skipped" in p and "local_skip" in p for p in probs)
    # a quick or full case is never excused: dropped, skipped, or xfailed
    dropped = {"collected": ["t.py::quick"], "tests": {"t.py::quick": {"outcome": "passed"}}}
    assert any("t.py::full" in p for p in mf.check(dropped, "full", rows)["problems"])
    skipped = {"collected": ["t.py::quick", "t.py::full"],
               "tests": {"t.py::quick": {"outcome": "skipped", "text": "Skipped: no local Prism corpus"},
                         "t.py::full": {"outcome": "xfailed"}}}
    probs = mf.check(skipped, "full", rows)["problems"]
    assert any("t.py::quick" in p for p in probs) and any("t.py::full" in p for p in probs)


def test_manifest_has_no_machine_file_ids_outside_local_scope():
    """Ids parametrized over documents found on this machine cannot exist on public CI."""
    from tools.audit import manifest as mf
    for r in mf.load():
        if r["permanent_id"].endswith((".prism]", ".prismt]", ".pzfx]")):
            assert r["scope"] == "local", r["permanent_id"]
