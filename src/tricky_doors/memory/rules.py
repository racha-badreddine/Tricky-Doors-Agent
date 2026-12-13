"""Memory policies, kept apart from storage so they are easy to unit-test and change."""

from __future__ import annotations

from tricky_doors.contracts.facts import Fact, FactStatus

from .tables import Attempt, Box, BoxHistory

KNOWN = (FactStatus.KNOWN_TRUE, FactStatus.KNOWN_FALSE)
MOVED_IOU = 0.3          # verified box overlapping the latest seen box less than this -> the object moved


def outranks(new: Fact, old: Fact) -> bool:
    """Should ``new`` replace ``old`` for the same (subject, predicate)?

    Trust order: verified action result > CV/OCR > VLM > LLM. Within the same source,
    the more recent fact wins. A hypothesis never overwrites a known fact.
    """
    if old.status in KNOWN and new.status == FactStatus.HYPOTHESIS:
        return new.source > old.source
    if new.source != old.source:
        return new.source > old.source
    return new.step >= old.step


def conflicts(new: Fact, old: Fact) -> bool:
    """Is ``new`` evidence against a fact memory holds as *known*? Hypotheses never conflict."""
    if old.status not in KNOWN or new.status not in KNOWN:
        return False
    return new.value != old.value or new.status != old.status


def retry_allowed(history: list[Attempt], scene_id: str, target: str, item: str | None, ctx: str) -> bool:
    """A failed attempt may be retried only if the context (inventory / target state) changed."""
    for a in history:
        if (a.scene_id, a.target, a.item) == (scene_id, target, item) and a.context == ctx:
            return False
    return True


def iou(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def best_box(hist: BoxHistory) -> Box | None:
    """Box to act on: the verified one, unless the latest sighting shows the object has moved."""
    latest = hist.recent[-1] if hist.recent else None
    if hist.verified is None:
        return latest
    if latest is None or iou(hist.verified, latest) >= MOVED_IOU:
        return hist.verified
    return latest
