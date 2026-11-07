"""Memory policies, kept apart from storage so they are easy to unit-test and change."""

from __future__ import annotations

from tricky_doors.contracts.facts import Fact, FactStatus

from .tables import Attempt


def outranks(new: Fact, old: Fact) -> bool:
    """Should ``new`` replace ``old`` for the same (subject, predicate)?

    Trust order: verified action result > CV/OCR > VLM > LLM. Within the same source,
    the more recent fact wins. A hypothesis never overwrites a known fact.
    """
    if old.status in (FactStatus.KNOWN_TRUE, FactStatus.KNOWN_FALSE) and new.status == FactStatus.HYPOTHESIS:
        return new.source > old.source
    if new.source != old.source:
        return new.source > old.source
    return new.step >= old.step


def retry_allowed(history: list[Attempt], scene_id: str, target: str, item: str | None, ctx: str) -> bool:
    """A failed attempt may be retried only if the context (inventory / target state) changed."""
    for a in history:
        if (a.scene_id, a.target, a.item) == (scene_id, target, item) and a.context == ctx:
            return False
    return True
