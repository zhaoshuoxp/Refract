"""scipy, loaded on first use. Importing it takes most of the program's start-up
(0.45 of 0.6 s), and neither the window nor a project with stored results needs
it: the statistics modules take their scipy modules from here, the app loads
them in the background once its window is up (preload)."""

from __future__ import annotations

import importlib
import threading
from typing import TYPE_CHECKING

_LOCK = threading.RLock()  # one importer at a time: the background thread or the first computation


class _Lazy:
    def __init__(self, name: str):
        self.__dict__["_name"] = name

    def __getattr__(self, attr: str):
        with _LOCK:
            value = getattr(importlib.import_module(self._name), attr)
        self.__dict__[attr] = value  # the next look-up finds it here
        return value

    def __repr__(self) -> str:
        return f"<lazy {self._name}>"


if TYPE_CHECKING:  # never run; PyInstaller finds the modules to pack by it
    from scipy import integrate, interpolate, linalg, optimize, signal, special, stats
    from scipy.cluster import hierarchy
    from scipy.spatial import distance
else:
    hierarchy = _Lazy("scipy.cluster.hierarchy")
    linalg = _Lazy("scipy.linalg")
    distance = _Lazy("scipy.spatial.distance")
    integrate = _Lazy("scipy.integrate")
    interpolate = _Lazy("scipy.interpolate")
    optimize = _Lazy("scipy.optimize")
    signal = _Lazy("scipy.signal")
    special = _Lazy("scipy.special")
    stats = _Lazy("scipy.stats")


def preload() -> None:
    """Import them all, a module at a time so that a computation waiting for one gets its turn."""
    for m in (special, linalg, optimize, integrate, stats, interpolate, signal, distance, hierarchy):
        with _LOCK:
            importlib.import_module(m._name)


def preload_in_background() -> threading.Thread:
    t = threading.Thread(target=preload, name="scipy", daemon=True)
    t.start()
    return t
