"""Whole-token word matching on labels and ids (shared by ``candidates`` and ``scoring``)."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

_SPLIT = re.compile(r"[\s_\-]+")


def tokens(text: str | None) -> list[str]:
    """Lower-case tokens split on whitespace, ``_`` and ``-``."""
    return [t for t in _SPLIT.split((text or "").casefold()) if t]


def has_phrase(haystack: Sequence[str], phrase: str) -> bool:
    """``phrase``'s tokens appear as a consecutive run in ``haystack`` (whole tokens only)."""
    needle = tokens(phrase)
    n = len(needle)
    return n > 0 and any(list(haystack[i:i + n]) == needle for i in range(len(haystack) - n + 1))


def has_any_phrase(text: str | None, phrases: Iterable[str]) -> bool:
    """Any of ``phrases`` occurs in ``text`` as whole consecutive tokens."""
    toks = tokens(text)
    return any(has_phrase(toks, p) for p in phrases)
