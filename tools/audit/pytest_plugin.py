"""A pytest plugin the runner loads (-p tools.audit.pytest_plugin) to record exactly what ran:
every collected node id, every deselected one and each test's outcome (passed, failed, error,
skipped, xfailed, xpassed) with its duration and a short failure text. The JSON goes to the file
named by REFRACT_AUDIT_REPORT; the runner compares it with tests/audit/MANIFEST.csv."""

from __future__ import annotations

import json
import os
import time

import pytest

_STATE: dict = {"collected": [], "deselected": [], "full_only": [], "tests": {}, "started": time.time()}


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    _STATE["collected"] = [i.nodeid for i in items]
    _STATE["full_only"] = sorted({i.nodeid for i in items if i.get_closest_marker("full")} | set(_STATE["full_only"]))


def pytest_itemcollected(item):
    if item.get_closest_marker("full"):
        _STATE["full_only"].append(item.nodeid)


def pytest_deselected(items):
    _STATE["deselected"] += [i.nodeid for i in items]


def pytest_collectreport(report):
    if report.failed:
        _STATE["tests"].setdefault(report.nodeid or "<collection>", {})
        _STATE["tests"][report.nodeid or "<collection>"].update(
            outcome="collection_error", text=str(report.longrepr)[-2000:]
        )


def pytest_runtest_logreport(report):
    entry = _STATE["tests"].setdefault(report.nodeid, {"outcome": "passed", "duration": 0.0})
    entry["duration"] = entry.get("duration", 0.0) + float(report.duration or 0.0)
    if hasattr(report, "wasxfail"):
        entry["outcome"] = "xfailed" if report.skipped else "xpassed"
        return
    if report.failed:
        entry["outcome"] = "failed" if report.when == "call" else "error"
        crash = getattr(report.longrepr, "reprcrash", None)
        entry["text"] = (crash.message if crash is not None else str(report.longrepr))[-1500:]
        for title, content in report.sections:
            if "counterexample" in title:
                entry["counterexample"] = content[-1500:]
    elif report.skipped and entry["outcome"] == "passed":
        entry["outcome"] = "skipped"
        lr = report.longrepr
        entry["text"] = (lr[2] if isinstance(lr, tuple) and len(lr) == 3 else str(lr))[-500:]


def pytest_sessionfinish(session, exitstatus):
    path = os.environ.get("REFRACT_AUDIT_REPORT")
    if not path:
        return
    _STATE["exitstatus"] = int(exitstatus)
    _STATE["elapsed"] = time.time() - _STATE["started"]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_STATE, f, indent=1)
