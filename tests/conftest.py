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
    """Windows that tests leave behind can crash the interpreter's shutdown, after
    every test has passed: always with PySide 6.8 (the Qt of the Linux packages),
    now and then with 6.12. The app itself closes its windows and quits cleanly
    (checked in CI). Exit with the tests' status before that teardown, and before
    pytest's own (since 9 it collects garbage there, which takes the same windows
    apart). On Windows os._exit still lets every library clean up, and Qt's can crash
    there over the same windows: the process is ended without that."""
    import sys

    if "PySide6" in sys.modules:
        sys.stdout.flush()
        sys.stderr.flush()
        status = getattr(config, "_refract_status", 0)
        if sys.platform == "win32":
            import ctypes

            kernel = ctypes.WinDLL("kernel32")
            kernel.GetCurrentProcess.restype = ctypes.c_void_p
            kernel.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
            kernel.TerminateProcess(kernel.GetCurrentProcess(), status)
        os._exit(status)
