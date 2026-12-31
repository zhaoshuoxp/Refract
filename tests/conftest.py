"""A test that needs a file of the local corpus (corpus/ is git-ignored: Prism-made
probes and parameter seeds that are not distributed) is skipped, not failed, in a
checkout without it."""

from __future__ import annotations

import os

import pytest

CORPUS = os.sep + "corpus" + os.sep


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    exc = call.excinfo
    if report.failed and exc is not None and exc.errisinstance(FileNotFoundError) and CORPUS in str(exc.value):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, "Skipped: needs the local corpus (not distributed)")



def pytest_sessionfinish(session, exitstatus):
    session.config._refract_status = int(exitstatus)


@pytest.hookimpl(tryfirst=True)
def pytest_unconfigure(config):
    """With PySide 6.8 (the Qt of the Linux packages), windows that tests leave
    behind crash the interpreter's shutdown (after every test has passed; the
    app itself closes its windows and quits cleanly, checked in CI). Exit with
    the tests' status before that teardown, and before pytest's own (since 9 it
    collects garbage there, which takes the same windows apart)."""
    try:
        import PySide6
    except ImportError:
        return
    if tuple(int(x) for x in PySide6.__version__.split(".")[:2]) < (6, 9):
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(getattr(config, "_refract_status", 0))
