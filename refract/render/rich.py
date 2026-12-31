"""Texts with more than one look: sub- and superscripts, and words bold, italic, larger or in another colour than the
text's first ones.

A Rich text is a str (the plain words: titles are compared, edited and written as before) that also knows the look
of each character where it differs from the text's own style. What cuts or joins texts for drawing (a slice, strip,
split, `lines`, `join`) keeps the looks; every other operation gives plain text.
"""

from __future__ import annotations

from typing import NamedTuple

SCRIPT = 0.75  # a script's size on the text's (Prism's PDFs: 12, 10, 9 and 8 pt texts)


class Look(NamedTuple):
    script: int = 0  # 1 superscript, -1 subscript
    bold: bool | None = None  # None: as the text
    italic: bool | None = None
    scale: float = 1.0  # size on the text's
    color: tuple[int, int, int, int] | None = None


PLAIN = Look()


def script_shift(script: int, size: float) -> float:
    """How far a script's baseline lies below the text's, whole points (Prism's PDFs: down 3 at 10 pt, 2 at 9 and
    8 pt; up 4 at 12 pt)."""
    return -round(size / 3) if script > 0 else float(int(size / 4 + 0.5)) if script < 0 else 0.0


class Rich(str):
    looks: tuple[Look, ...] = ()

    def __new__(cls, text: str, looks=()):
        out = super().__new__(cls, text)
        out.looks = tuple(looks) if looks else (PLAIN,) * len(text)
        return out

    def __getitem__(self, key):
        text = super().__getitem__(key)
        if isinstance(key, slice):
            return make(text, self.looks[key])
        return text

    def strip(self, chars=None):
        n = len(self)
        a = n - len(super().lstrip(chars))
        return self[a:max(a, len(super().rstrip(chars)))]

    def split(self, sep=None, maxsplit=-1):
        if sep is None or maxsplit != -1:
            return super().split(sep, maxsplit)
        out, at = [], 0
        for part in super().split(sep):
            out.append(self[at:at + len(part)])
            at += len(part) + len(sep)
        return out

    def segments(self) -> list[tuple[str, Look]]:
        """The text cut where its look changes."""
        out: list[tuple[str, Look]] = []
        for ch, look in zip(str(self), self.looks, strict=True):
            if out and out[-1][1] == look:
                out[-1] = (out[-1][0] + ch, look)
            else:
                out.append((ch, look))
        return out


def make(text: str, looks) -> str:
    """The text with these looks; plain when none differs."""
    return Rich(text, looks) if any(x != PLAIN for x in looks) else str(text)


def looks_of(text: str) -> tuple[Look, ...]:
    return text.looks if isinstance(text, Rich) else (PLAIN,) * len(text)


def join(sep: str, parts: list[str]) -> str:
    looks: list[Look] = []
    for k, x in enumerate(parts):
        looks += ((PLAIN,) * len(sep) if k else ()) + looks_of(x)
    return make(sep.join(parts), looks)


def lines(text: str) -> list[str]:
    """The lines of a stored text (Prism writes a line break as CR; CR LF is one)."""
    out, start, i = [], 0, 0
    while i < len(text):
        if text[i] in "\r\n":
            out.append(text[start:i])
            i += 2 if text[i:i + 2] == "\r\n" else 1
            start = i
        else:
            i += 1
    return [*out, text[start:]]


def retext(old: str, new: str) -> str:
    """`new` typed over `old`: what was kept at both ends keeps its look, what was typed between takes the look the
    characters around it share (none: the text's own)."""
    if isinstance(new, Rich) or not isinstance(old, Rich) or not new:
        return new
    n = min(len(old), len(new))
    a = next((i for i in range(n) if str.__getitem__(old, i) != new[i]), n)
    b = next((i for i in range(n - a) if str.__getitem__(old, len(old) - 1 - i) != new[len(new) - 1 - i]), n - a)
    before = old.looks[a - 1] if a else None
    after = old.looks[len(old) - b] if b else before
    typed = before if before is not None and before == after else PLAIN
    return make(new, old.looks[:a] + (typed,) * (len(new) - a - b) + (old.looks[len(old) - b:] if b else ()))


def scripts(text: str) -> list[list[int]]:
    """The raised and lowered parts of a text: [[start, end, 1 | -1]]."""
    out, at = [], 0
    for part, look in text.segments() if isinstance(text, Rich) else ():
        if look.script:
            if out and out[-1][1] == at and out[-1][2] == look.script:
                out[-1][1] = at + len(part)
            else:
                out.append([at, at + len(part), look.script])
        at += len(part)
    return out


def with_scripts(text: str, parts) -> str:
    """The text with exactly these parts raised or lowered; its other looks stay."""
    looks = [x._replace(script=0) for x in looks_of(text)]
    for part in parts if isinstance(parts, list) else ():
        if isinstance(part, list | tuple) and len(part) == 3 and all(isinstance(v, int) for v in part):
            for i in range(max(part[0], 0), min(part[1], len(looks))):
                looks[i] = looks[i]._replace(script=(part[2] > 0) - (part[2] < 0))
    return make(str(text), looks)


def from_runs(text: str, runs: list[tuple[int, Look]]) -> str:
    """A text from [(start, look)], each to the next one's start."""
    looks = [PLAIN] * len(text)
    for k, (start, look) in enumerate(runs):
        end = runs[k + 1][0] if k + 1 < len(runs) else len(text)
        for i in range(max(start, 0), min(end, len(text))):
            looks[i] = look
    return make(text, looks)


def _italic(at: dict) -> bool:
    return at.get("fontStyle") == "italic" or at.get("italic") is True


def from_json(value, own: bool = True) -> str:
    """A rich text of Prism's JSON: {"string", "formatting": [{"range": "4" | "4~16", "attributes"}]}. A script's
    fontSize there is the size of the text it stands in. own: its first words' look is the text's own (else the
    text is drawn in a style from elsewhere, a data set's title in the axis labels', and all it says counts)."""
    if not isinstance(value, dict):
        return value if isinstance(value, str) else ""
    text = value.get("string") or ""
    looks = [PLAIN] * len(text)
    first: dict | None = None if own else {}
    for part in value.get("formatting") or []:
        a, _, b = str(part.get("range", "")).partition("~")
        at = part.get("attributes") or {}
        if not a.isdigit():
            continue
        first = at if first is None else first
        bold, italic = at.get("fontWeight") == "bold", _italic(at)
        base = first.get("fontSize")
        look = Look({"subscript": -1, "superscript": 1}.get(at.get("baseline"), 0),
                    None if bold == (first.get("fontWeight") == "bold") else bold,
                    None if italic == _italic(first) else italic,
                    at["fontSize"] / base if at.get("fontSize") and base else 1.0)
        for i in range(int(a), min(int(b) if b.isdigit() else int(a), len(text) - 1) + 1):
            looks[i] = look
    return make(text, looks)
