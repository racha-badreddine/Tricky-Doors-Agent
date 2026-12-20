"""Execute-and-verify (Member 5): compare observations before/after an action -> Feedback.

Hotspots are compared as objects, not as ids: real perception can give the same object a new
``hotspot_<hash>`` id between two frames. Hotspots with the same id are paired first (as before);
the rest are paired by box overlap (IoU >= ``MATCH_IOU``, best overlap first). The screen changed if
a paired hotspot changed ``state``, or a hotspot appeared / disappeared (no partner on the other side).
"""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.contracts.text_feedback import ActionTextEvent

MATCH_IOU = 0.5     # a hotspot with a new id overlapping an old one this much is the same object
SLOT_PX = 24


def inventory_slot_matches(
    before: list[InventoryItem], after: list[InventoryItem], *,
    excluded: str | None = None, visual_continuity: bool = False,
) -> dict[str, InventoryItem]:
    """Conservatively pair a disappeared ID with a unique replacement in its slot."""
    old_ids = {item.id for item in before}
    current_ids = {item.id for item in after}
    gone = [item for item in before if item.id not in current_ids and item.id != excluded]
    candidates = {
        item.id: [old for old in gone
                  if all(abs(a - b) <= SLOT_PX for a, b in zip(old.xy, item.xy, strict=True))
                  and (visual_continuity or not old.label or not item.label
                       or old.label.casefold() == item.label.casefold())]
        for item in after if item.id not in old_ids
    }
    return {key: options[0] for key, options in candidates.items()
            if len(options) == 1 and sum(options[0] in peers for peers in candidates.values()) == 1}


def keep_item_ids(
    before: Observation, after: Observation, action: Action | None = None, *,
    world_changed: bool = False, visual_continuity: bool = False,
) -> Observation:
    """Keep a continuing item's ID after perception, with a guard for successful use."""
    if not (before.inventory_known and after.inventory_known):
        return after
    excluded = (action.item if action is not None and action.kind == ActionKind.USE_ITEM
                and (world_changed or before.scene_id != after.scene_id) else None)
    matches = inventory_slot_matches(before.inventory, after.inventory, excluded=excluded,
                                     visual_continuity=visual_continuity)
    if not matches:
        return after
    return after.model_copy(update={"inventory": [
        item.model_copy(update={"id": matches[item.id].id, "label": item.label or matches[item.id].label})
        if item.id in matches else item for item in after.inventory
    ]})


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def hotspots_changed(before: list[Hotspot], after: list[Hotspot], min_iou: float = MATCH_IOU) -> bool:
    """True if any object appeared, disappeared or changed state (ids may differ for the same object)."""
    left, right = list(before), list(after)
    pairs: list[tuple[Hotspot, Hotspot]] = []
    for b in list(left):                                   # 1. same id: same object
        a = next((h for h in right if h.id == b.id), None)
        if a is not None:
            pairs.append((b, a))
            left.remove(b)
            right.remove(a)
    overlaps = sorted(                                     # 2. new id: best box overlap first
        ((_iou(b.bbox, a.bbox), i, j) for i, b in enumerate(left) for j, a in enumerate(right)),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    used_l: set[int] = set()
    used_r: set[int] = set()
    for score, i, j in overlaps:
        if score < min_iou:
            break
        if i in used_l or j in used_r:
            continue
        used_l.add(i)
        used_r.add(j)
        pairs.append((left[i], right[j]))
    if len(used_l) < len(left) or len(used_r) < len(right):
        return True                                        # appeared / disappeared
    return any(b.state != a.state for b, a in pairs)


def build_feedback(
    step: int, action: Action, before: Observation, after: Observation, *,
    text_events: list[ActionTextEvent] | None = None,
) -> Feedback:
    gained, lost = [], []
    if before.inventory_known and after.inventory_known:
        inv_b = {i.id for i in before.inventory}
        inv_a = {i.id for i in after.inventory}
        gained, lost = sorted(inv_a - inv_b), sorted(inv_b - inv_a)
    changed = bool(
        before.scene_id != after.scene_id or gained or lost
        or hotspots_changed(before.hotspots, after.hotspots) or after.puzzle_kind != before.puzzle_kind
    )
    return Feedback(
        step=step,
        action=action,
        scene_before=before.scene_id,
        scene_after=after.scene_id,
        changed=changed,
        gained_items=gained,
        lost_items=lost,
        message=next((event.capture.text for event in text_events or [] if event.attribution == "likely"), None),
        text_events=text_events or [],
    )
