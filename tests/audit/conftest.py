"""Audit suite fixtures: offscreen Qt, an isolated settings file, and the counterexample
writer of the randomized layer (seed + minimised synthetic input on failure)."""

from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from . import support


@pytest.fixture(scope="session", autouse=True)
def audit_app(tmp_path_factory):
    """One offscreen QApplication; preferences go to a throwaway ini file, never the user's."""
    os.environ["REFRACT_SETTINGS"] = str(tmp_path_factory.mktemp("settings") / "refract.ini")
    return support.ensure_app()


def pytest_report_header(config):
    return f"refract audit seed: REFRACT_AUDIT_SEED={support.audit_seed()}"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when != "call":
        return
    data = support.recorded(item.nodeid)
    if report.failed and data is not None:
        path = support.write_counterexample(item.nodeid, data)
        text = f"seed {data.get('seed')}; counterexample written to {path}\n{data}"
        report.sections.append(("refract audit counterexample", text))
        print(f"\n[refract audit] counterexample for {item.nodeid}: {path}\n{data}")
