"""Memory policies, kept apart from storage so they are easy to unit-test and change."""

from __future__ import annotations

from tricky_doors.contracts.facts import Fact, FactStatus

from .tables import Attempt, Box, BoxHistory, Point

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


def centre(b: Box) -> Point:
    return (b[0] + b[2]) // 2, (b[1] + b[3]) // 2


def inside(p: Point, b: Box) -> bool:
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def core(b: Box) -> Box:
    """The middle half of a box (half its width and half its height, same centre)."""
    w, h = (b[2] - b[0]) / 4, (b[3] - b[1]) / 4
    return (round(b[0] + w), round(b[1] + h), round(b[2] - w), round(b[3] - h))


def tapped_there(box: Box | None, xy: Point | None, target: Box) -> bool:
    """Would tapping ``target`` (at its centre) land where a tap at ``xy`` on ``box`` landed?

    Labels and ids are not looked at: perception gives one object a new box, id and label on each
    look (16 Dec: one table read as 4 vases, then 8 heart diagrams, then 7 cauldrons).

    * a box tap: the target's centre lies in the middle half of the tapped box, and the tap point in
      the middle half of the target. Both ways round, so a big box (a whole desk) does not swallow
      the small objects on it, nor a small box the big one it sits on, unless the two taps fall on
      the same spot; a neighbour overlapping half of the box does not count either;
    * a coordinate tap (no box): the point lies in the middle half of the target.
    """
    if box is not None:
        p = xy or centre(box)
        return inside(centre(target), core(box)) and inside(p, core(target))
    return xy is not None and inside(xy, core(target))


def best_box(hist: BoxHistory) -> Box | None:
    """Box to act on: the verified one, unless the latest sighting shows the object has moved."""
    latest = hist.recent[-1] if hist.recent else None
    if hist.verified is None:
        return latest
    if latest is None or iou(hist.verified, latest) >= MOVED_IOU:
        return hist.verified
    return latest


def same_spot(a: Box | None, b: Box | None) -> bool:
    """Either box's centre lies in the other: the same object, one box maybe a part of it (a door and its
    lock plate)."""
    return a is not None and b is not None and (inside(centre(a), b) or inside(centre(b), a))


def near(a: Box, b: Box, gap: int) -> bool:
    """The boxes overlap or are at most ``gap`` px apart."""
    return a[0] - gap <= b[2] and b[0] - gap <= a[2] and a[1] - gap <= b[3] and b[1] - gap <= a[3]


def hull(boxes: list[Box]) -> Box:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
