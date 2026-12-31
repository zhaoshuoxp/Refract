"""Dates and elapsed times as X values (E-dates in docs/format/findings.md).

Prism keeps such a column as text ("2013-07-13 00:00:00", "9:00:00") and turns
it into numbers for graphs and analyses: elapsed times in the data set's
units, dates as the time since a starting date in those units.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable
from dataclasses import dataclass

UNITS = {"Milliseconds": 0.001, "Seconds": 1.0, "Minutes": 60.0, "Hours": 3600.0, "Days": 86400.0, "Weeks": 604800.0,
         "Years": 365.25 * 86400.0}  # seconds; years as Prism's guide has them
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
               "November", "December")
EPOCH = dt.datetime(1601, 1, 1)  # of the dates in a graph's axis records
TICKS_PER_SECOND = 10_000_000  # those are Windows file times: steps of 100 nanoseconds

_CLOCK = r"(?:[ T]+(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?)?"
_YMD = re.compile(r"(\d{4})[-/.\u5e74](\d{1,2})[-/.\u6708](\d{1,2})\u65e5?" + _CLOCK + r"Z?")
_D_MON_Y = re.compile(r"(\d{1,2})[- ]([A-Za-z]{3,9})\.?[-, ]+(\d{4}|\d{2})" + _CLOCK)
_MON_D_Y = re.compile(r"([A-Za-z]{3,9})\.? +(\d{1,2}),? +(\d{4}|\d{2})" + _CLOCK)
_NUMBERS = re.compile(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4}|\d{2})" + _CLOCK)
_ELAPSED = re.compile(r"(-?)(\d+):(\d{1,2})(?::(\d{1,2}(?:\.\d*)?))?")


@dataclass(frozen=True)
class Clock:
    """How a column of dates or elapsed times becomes numbers."""

    dates: bool  # calendar dates (else elapsed times)
    seconds: float  # one unit
    zero: dt.datetime = EPOCH  # dates: the number 0

    def number(self, cell: str) -> float | None:
        if self.dates:
            d = parse_date(cell)
            return None if d is None else self.of(d)
        s = parse_elapsed(cell)
        return None if s is None else s / self.seconds

    def settings(self, cells: Iterable[str]) -> dict:
        """As the dateTimeConversion of a data set with these cells."""
        unit = next(u for u, size in UNITS.items() if size == self.seconds)
        if not self.dates:
            return {"units": unit}
        first = next((d for d in map(parse_date, cells) if d is not None), None)
        return {"units": unit, **({"flags": ["ZERO_DATE"]} if first in (None, self.zero) else {}),
                "zeroDate": stored(self.zero)}

    def of(self, d: dt.datetime) -> float:
        return (d - self.zero).total_seconds() / self.seconds

    def file_time(self, v: float) -> int:
        """As a graph's axis keeps this number: whole steps from EPOCH (dates) or from 0:00."""
        start = (self.zero - EPOCH) if self.dates else dt.timedelta()
        return (start.days * 86400 + start.seconds) * TICKS_PER_SECOND + round(v * self.seconds * TICKS_PER_SECOND)

    def from_file_time(self, t: int) -> float:
        start = (self.zero - EPOCH) if self.dates else dt.timedelta()
        return (t / TICKS_PER_SECOND - (start.days * 86400 + start.seconds)) / self.seconds

    def date(self, v: float) -> dt.datetime | None:
        try:
            return self.zero + dt.timedelta(seconds=v * self.seconds)
        except (OverflowError, ValueError):
            return None


def _month(name: str) -> int | None:
    k = name[:3].title()
    if k not in MONTHS or not MONTH_NAMES[MONTHS.index(k)].lower().startswith(name.lower()):
        return 9 if name.lower() == "sept" else None
    return MONTHS.index(k) + 1


def _year(text: str) -> int:
    y = int(text)
    return y if len(text) > 2 else y + (2000 if y < 50 else 1900)


def parse_date(text: str) -> dt.datetime | None:
    """A date as Prism stores, shows or accepts it; None: not one. 1/2/2014 is 2 January (the US order)."""
    s = text.strip()
    if m := _YMD.fullmatch(s):
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
    elif m := _D_MON_Y.fullmatch(s):
        y, mo, d = _year(m[3]), _month(m[2]), int(m[1])
    elif m := _MON_D_Y.fullmatch(s):
        y, mo, d = _year(m[3]), _month(m[1]), int(m[2])
    elif m := _NUMBERS.fullmatch(s):
        y, mo, d = _year(m[3]), int(m[1]), int(m[2])
        if mo > 12 >= d:
            mo, d = d, mo
    else:
        return None
    if mo is None:
        return None
    try:
        return dt.datetime(y, mo, d, int(m[4] or 0), int(m[5] or 0), int(m[6] or 0), int((m[7] or "0")[:6].ljust(6, "0")))
    except ValueError:
        return None


def parse_elapsed(text: str) -> float | None:
    """Seconds of h:mm or h:mm:ss(.fff); None: not a time."""
    m = _ELAPSED.fullmatch(text.strip())
    if m is None:
        return None
    s = int(m[2]) * 3600 + int(m[3]) * 60 + float(m[4] or 0)
    return -s if m[1] else s


def stored(d: dt.datetime) -> str:
    """As a .prism file has it."""
    part = f".{d.microsecond:06d}".rstrip("0") if d.microsecond else ""
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d} {d.hour:02d}:{d.minute:02d}:{d.second:02d}{part}"


_STORED = {"date": re.compile(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(\.\d+)?"), "time": re.compile(r"-?\d+:\d\d:\d\d(\.\d+)?")}


def stored_cell(kind: str, text: str) -> str:
    """A cell of a column of dates or times as a .prism file has it; text that is neither: unchanged."""
    s = text.strip()
    if not s or _STORED[kind].fullmatch(s):
        return text
    if kind == "date":
        d = parse_date(s)
        return text if d is None else stored(d)
    m = _ELAPSED.fullmatch(s)
    if m is None:
        return text
    whole, dot, part = (m[4] or "0").partition(".")
    return f"{m[1]}{int(m[2])}:{int(m[3]):02d}:{int(whole):02d}{dot + part if part else ''}"


def shown(d: dt.datetime) -> str:
    """As Prism's tables show it: 13-Jul-2013, with the time of day when there is one."""
    day = f"{d.day}-{MONTHS[d.month - 1]}-{d.year}"
    return day if (d.hour, d.minute, d.second) == (0, 0, 0) else f"{day} {d.hour:02d}:{d.minute:02d}:{d.second:02d}"


def kind_of(format_name: str | None, raw: dict | None = None) -> str | None:
    """"date" or "time" for a column of those, else None: by the data set's format, or its cells' type."""
    names = [format_name or ""] + [str((r or {}).get("valueType", "")) for r in (raw or {}).get("replicates", [])
                                   if isinstance(r, dict)]
    for n in (x.lower() for x in names):
        if n.startswith("date") or n == "startenddate":
            return "date"
        if n in ("time", "timespan"):
            return "time"
    return None


AUTO_UNITS = (("Days", 10 * 86400.0), ("Hours", 86400.0), ("Minutes", 120.0))  # (Prism's 8-hour sample: minutes)


def fitted(kind: str, cells: list[str], numbers: list[float | None]) -> dict | None:
    """The settings under which these cells are these numbers (a .pzfx file holds both); None: none."""
    for unit in ("Days", "Hours", "Minutes", "Seconds", "Weeks", "Years", "Milliseconds"):
        size, zero, seen = UNITS[unit], None, 0
        for cell, v in zip(cells, numbers, strict=False):
            if v is None:
                continue
            if kind == "date":
                d = parse_date(cell)
                if d is None:
                    continue
                at = d - dt.timedelta(seconds=v * size)
                zero = at if zero is None else zero
                off = abs((at - zero).total_seconds())
            else:
                s = parse_elapsed(cell)
                if s is None:
                    continue
                off = abs(s - v * size)
            if off > 1e-3 * size:
                break
            seen += 1
        else:
            if seen > (kind == "date"):  # one date fits every unit
                return {"units": unit, **({"zeroDate": stored(zero)} if zero is not None else {})}
    return None


def clock(kind: str, settings: dict | None, cells: Iterable[str], stored_by_prism: bool = False) -> Clock:
    """The conversion a data set asks for (its dateTimeConversion, E-dates-prism). Dates count from the first
    row's when its flags have ZERO_DATE, else from zeroDate; elapsed times from 0:00. What a .prism file does
    not say is Prism's default: milliseconds, and dates from 1601. In a table of another origin it is chosen:
    days from the first date, elapsed times in the largest unit that suits them."""
    settings = settings or {}
    unit = UNITS.get(str(settings.get("units")))
    zero = parse_date(str(settings.get("zeroDate") or ""))
    if stored_by_prism and unit is None:
        unit = UNITS["Milliseconds"]
    if kind == "date":
        if "ZERO_DATE" in (settings.get("flags") or ()) or (zero is None and not stored_by_prism):
            zero = next((d for d in map(parse_date, cells) if d is not None), zero)
        return Clock(True, unit or UNITS["Days"], zero or EPOCH)
    if unit is None:
        longest = max((abs(s) for s in map(parse_elapsed, cells) if s is not None), default=0.0)
        unit = next((UNITS[u] for u, least in AUTO_UNITS if longest >= least), 1.0)
    return Clock(False, unit)


# Prism's number formats for a date axis, in the order of its Format Axes dialog
DATE_FORMATS = (
    lambda d: f"{d.day}-{MONTHS[d.month - 1]}-{d.year}",
    lambda d: f"{d.day} {MONTHS[d.month - 1]} {d.year}",
    lambda d: f"{MONTHS[d.month - 1]} {d.day}, {d.year}",
    lambda d: f"{d.month}/{d.year % 100:02d}",
    lambda d: f"{d.month}/{d.year}",
    lambda d: f"{d.month}/{d.day}/{d.year}",
    lambda d: f"{d.month}/{d.day}/{d.year % 100:02d}",
    lambda d: MONTHS[d.month - 1],
    lambda d: MONTH_NAMES[d.month - 1],
    lambda d: str(d.year),
    lambda d: f"{d.day}-{MONTHS[d.month - 1]}",
    lambda d: f"{MONTHS[d.month - 1]} {d.day}",
    lambda d: f"{MONTH_NAMES[d.month - 1]} {d.day}",
    lambda d: f"{d.day}/{d.month}/{d.year}",
    lambda d: f"{d.day}/{d.month}/{d.year % 100:02d}",
)


def elapsed_text(seconds: float, parts: int = 2) -> str:
    """h, h:mm, h:mm:ss or h:mm:ss.fff (parts 1 to 4). What is left over is cut off, as Prism does (0:33:20: 0:33)."""
    step = (3600000, 60000, 1000, 1)[parts - 1]
    ms = round(abs(seconds) * 1000) // step * step
    sign = "-" if seconds < 0 and ms else ""
    h, rest = divmod(ms, 3600000)
    m, rest = divmod(rest, 60000)
    s, f = divmod(rest, 1000)
    return sign + (f"{h}", f"{h}:{m:02d}", f"{h}:{m:02d}:{s:02d}", f"{h}:{m:02d}:{s:02d}.{f:03d}")[parts - 1]
