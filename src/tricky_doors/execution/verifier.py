"""Execute-and-verify (Member 5): compare observations before/after an action -> Feedback.

Hotspots are compared as objects, not as ids: real perception can give the same object a new
``hotspot_<hash>`` id between two frames. Hotspots with the same id are paired first (as before);
the rest are paired by box overlap (IoU >= ``MATCH_IOU``, best overlap first). The screen changed if
a paired hotspot changed ``state``, or a hotspot appeared / disappeared (no partner on the other side).
"""

from __future__ import annotations

from tricky_doors.contracts.actions import Action
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.contracts.text_feedback import ActionTextEvent

MATCH_IOU = 0.5     # a hotspot with a new id overlapping an old one this much is the same object
SLOT_PX = 24        # an inventory item within this many px of where an item was is in the same slot


_NAME_FILLERS = {"with", "and", "the", "of", "small", "large", "big", "old", "metal", "wooden", "golden"}


def _same_name(a: str | None, b: str | None) -> bool:
    """Two inventory labels name the same thing: they share a word (20 Dec emulator run: the selected broom came
    back as "broom with handle" after "broom with bristles", under a new id, after every use)."""
    if not a or not b:
        return False
    words = [{w for w in label.casefold().split() if len(w) >= 3 and w not in _NAME_FILLERS} for label in (a, b)]
    return bool(words[0] & words[1])


def keep_item_ids(before: Observation, after: Observation, slot_px: int = SLOT_PX,
                  used_up: str | None = None) -> Observation:
    """Safety net behind perception's own matching: an item that stays in its inventory slot keeps its id.

    18 Dec phone run: after every use the used item looked selected and came back under a new id
    (``_0001`` <-> ``_0002``); each failed use then counted as a new item gained, so the agent never left the
    table. Perception's selected-icon matcher (inventory_identity) now handles the icons it was tested on; this
    covers the rest. A never-seen id in the slot of an item that just went away is that item, except for
    ``used_up``: the item of a use that visibly worked may be gone, and a new id in its slot is a new item.
    """
    if not (before.inventory_known and after.inventory_known):
        return after
    now = {i.id for i in after.inventory}
    gone = [i for i in before.inventory if i.id not in now]
    if not gone:
        return after
    known = {i.id for i in before.inventory}
    if used_up is not None and used_up not in now and len(after.inventory) <= len(before.inventory):
        after = _shifted(before, after, used_up)
        now = {i.id for i in after.inventory}
        gone = [i for i in before.inventory if i.id not in now]
    items, renamed = [], False
    for item in after.inventory:
        if item.id not in known:
            same = next((g for g in gone if abs(g.xy[0] - item.xy[0]) <= slot_px
                         and abs(g.xy[1] - item.xy[1]) <= slot_px
                         and (g.id != used_up or _same_name(g.label, item.label))), None)
            if same is not None:
                gone.remove(same)
                item = item.model_copy(update={"id": same.id, "label": item.label or same.label})
                renamed = True
        items.append(item)
    return after.model_copy(update={"inventory": items}) if renamed else after


def _shifted(before: Observation, after: Observation, used_up: str) -> Observation:
    """The used item went away and the items right of it moved one slot left: they keep their ids, in order.
    A reward that came with the use is the last item, and stays new.

    20 Dec emulator run: the broom was used up on the cobweb, the key with balls moved into its slot and came
    back as a new item (the run then named it after the cobweb and never tried it on the lock).
    """
    rest = sorted((i for i in before.inventory if i.id != used_up), key=lambda i: i.xy[0])
    now = sorted(after.inventory, key=lambda i: i.xy[0])
    taken = {i.id for i in after.inventory}
    ids: dict[int, tuple[str, str | None]] = {}
    for old, new in zip(rest, now, strict=False):
        if new.id == old.id:
            continue
        if new.id in {i.id for i in before.inventory} or old.id in taken:
            return after            # perception already placed these ids: trust it
        if old.label and new.label and not _same_name(old.label, new.label):
            return after            # a different thing in that slot: no shift
        ids[id(new)] = (old.id, new.label or old.label)
    if not ids:
        return after
    items = [i.model_copy(update={"id": ids[id(i)][0], "label": ids[id(i)][1]}) if id(i) in ids else i
             for i in after.inventory]
    return after.model_copy(update={"inventory": items})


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
