"""Match a short answer as a whole, including word order.

Searching for the reference as a substring accepts "thirty-five seconds" when the reference is 30. A
set of allowed words does not help either: "assigned to X" and "assigned by X" share the same words.
So the possible phrasings are listed for each answer, and an answer that fits none of them does not
pass: the probe has not verified what it claims.

Phrasing syntax: words separated by spaces, [optional], (one|of), "word*" for any ending, {NAME} for
a substitution from the dictionary. Case, articles and punctuation do not matter; the sign of a
number does. A colon (or a dash) is allowed anywhere in the answer; ":" in a phrasing makes it
mandatory.
"""
from __future__ import annotations

import functools
import re

_SIGN = r"\-−–‑"
# A signed number, a word, then any other character: it changes the meaning ("<30", "30 %", "30?").
_TOKEN = re.compile(rf"(?<![\w{_SIGN}])[{_SIGN}](?=\d)|\w+(?:[.,]\d+)*|:|[^\w\s.,:;!\"'`«»“”„‘’()\[\]—{_SIGN}]")
ARTICLES = frozenset(("the", "a", "an"))


def tokens(text) -> list[str]:
    text = str(text or "").lower().replace("ё", "е").replace("**", " ")
    text = re.sub(r"(?<=\d)[ ,\u00a0\u202f](?=\d{3}\b)", "", text)  # "14 000" is one number
    text = re.sub(r"(?<![\w.])[.,](?=\d)", "0.", text)  # ".30" is 0.30, not 30
    text = re.sub(r"−\s+(?=\d)", "−", text)  # a mathematical minus sign, also a minus followed by a space
    text = re.sub(r"(?<![\w.])(\d+)(?=[a-zа-я]+\b)", r"\1 ", text)  # "30s" is a number and a unit
    text = re.sub(r"—|(?<=\s)[-–](?=\s)", " : ", text)  # a dash, but not a minus
    return [t for t in _TOKEN.findall(text) if t not in ARTICLES]


@functools.lru_cache(maxsize=None)
def _compiled(phrase: str) -> re.Pattern:
    marks = {"[": "(?:", "(": "(?:", "|": "|", ")": ")", "]": ")?", ":": ": "}
    return re.compile("".join(marks.get(p) or "(?:: )?" + re.escape(p).replace(r"\*", r"\w*") + " "
                              for p in re.findall(r"[\[\]()|]|[^\s\[\]()|]+", phrase)))


def expand(phrase: str, names: dict[str, str]) -> str:
    """Expand {NAME}; substitutions may refer to one another."""
    while (new := re.sub(r"\{(\w+)\}", lambda m: f"({names[m[1]]})", phrase)) != phrase:
        phrase = new
    return phrase


def says(text, phrases: tuple[str, ...] | list[str], names: dict[str, str] | None = None) -> bool:
    """The whole answer fits one of the phrasings."""
    line = "".join(t + " " for t in tokens(text))
    return bool(line) and any(_compiled(expand(p, names or {})).fullmatch(line) for p in phrases)
