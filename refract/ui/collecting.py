"""Python's garbage collection stays on the window's thread. A collection that starts on another thread (saving,
opening, loading scipy) takes apart windows and dialogs Qt has deleted already, which crashes the app
(shiboken's mainThreadDeletionHandler). It cannot be kept off one thread only, so it waits until the thread is done."""

from __future__ import annotations

import gc

_held = 0  # background threads at work
_was = True


def hold() -> None:
    """No collection from now on; called on the window's thread before another one starts."""
    global _held, _was
    if _held == 0:
        _was = gc.isenabled()
        gc.disable()
    _held += 1


def release() -> None:
    """The thread has ended; called on the window's thread (on the ending one, it would collect there at once)."""
    global _held
    _held -= 1
    if _held == 0 and _was:
        gc.enable()


def release_after(thread) -> None:
    """release() when a threading.Thread has ended, looked at from the window's thread."""
    from PySide6.QtCore import QTimer

    if thread.is_alive():
        QTimer.singleShot(100, lambda: release_after(thread))
    else:
        release()
