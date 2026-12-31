"""What an analysis that could not be computed says."""

from __future__ import annotations

import re

UNSUITABLE = ("it cannot be computed from these data: too few values, or no variation where the analysis needs some")


def message(e: BaseException) -> str:
    """The text of an analysis's error: the reason Refract gave, or a plain one for an error of the arithmetic."""
    text = str(e)
    if isinstance(e, NotImplementedError):
        return f"not computed by Refract yet ({text})"
    found = re.match(r"could not convert string to float: (.*)", text)
    if found:
        return f"a variable that must hold numbers holds the text {found[1]}"
    # numpy's LinAlgError is a ValueError; one with Refract's own words is raised as a plain ValueError
    if type(e) is ValueError and _own(e):
        return text
    return f"{UNSUITABLE} ({type(e).__name__}: {text})" if text else UNSUITABLE


def _own(e: BaseException) -> bool:
    """Raised by Refract's own code, not inside numpy or scipy."""
    tb = e.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    return tb is None or str(tb.tb_frame.f_globals.get("__name__", "")).startswith("refract")
