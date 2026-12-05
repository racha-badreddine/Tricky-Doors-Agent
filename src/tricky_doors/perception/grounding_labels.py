"""Keep decoded object evidence distinct from the phrase used to request a box."""

from __future__ import annotations

import re

from .small_objects import class_key, visible_phrase

_RELATION = re.compile(r"\s+(?:on|in|inside|under|behind|near|with|of)\s+")


def _subject(value: str) -> str:
    return class_key(_RELATION.split(value.casefold(), maxsplit=1)[0])


def label_status(label: str, decoded: str | None, prompts: tuple[str, ...]) -> str:
    """Check the decoded subject against a requested subject without matching context nouns."""
    if not visible_phrase(label):
        return "unknown"
    if decoded is None:
        # Lightweight or custom grounders may report a label directly.
        return "reported"
    if not visible_phrase(decoded):
        return "unknown"
    subject = _subject(decoded)
    return "supported" if any(
        subject == (requested := _subject(prompt)) or subject.endswith(" " + requested)
        or (requested.endswith(" " + subject) and subject not in {"control", "panel", "device"})
        for prompt in prompts if visible_phrase(prompt)
    ) else "unknown"
