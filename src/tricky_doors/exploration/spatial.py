"""Same object, new id: match hotspots by box overlap (Member 3, issue #64).

Real perception can give an object a fresh ``hotspot_<hash>`` id on an ambiguous match. Exploration
tracks what was tried by id (``world.attempts_on``), so a re-id'd object looks untried again.
Here a visible hotspot inherits the attempts of an *earlier* id of the same scene when:

* that id is no longer visible in the scene (two hotspots on screen are never merged), and
* their boxes overlap with IoU >= ``iou_threshold`` (default 0.5), and
* this hotspot is the visible one that overlaps it best.

Earlier boxes come from M2's box history (``world.box_history``) when the world model offers it;
otherwise from a small record kept here per world model (scene -> {id: last box}), refreshed from
``world.hotspots`` whenever exploration looks at a scene (``remember``). Nothing is written to the world.
"""

from __future__ import annotations

from collections.abc import Callable
from weakref import WeakKeyDictionary

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

Box = tuple[int, int, int, int]
DEFAULT_IOU = 0.5

# Fallback box record while the world model has no box history: world -> scene -> {id: last box}.
_SEEN: WeakKeyDictionary[WorldModel, dict[str, dict[str, Box]]] = WeakKeyDictionary()


def iou(a: Box, b: Box) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _history_api(world: WorldModel) -> Callable | None:
    return getattr(world, "box_history", None)


def remember(world: WorldModel, scene_id: str | None = None) -> None:
    """Record the boxes now shown for ``scene_id`` (only needed without M2's box history)."""
    if _history_api(world) is not None:
        return
    sid = scene_id or world.scene_id or ""
    seen = _SEEN.setdefault(world, {}).setdefault(sid, {})
    for h in world.hotspots(sid):
        seen[h.id] = tuple(h.bbox)


def last_box(world: WorldModel, scene_id: str, hotspot_id: str) -> Box | None:
    """Last box seen for ``hotspot_id`` in ``scene_id`` (M2 history, else the local record)."""
    api = _history_api(world)
    if api is not None:
        hist = api(hotspot_id, scene_id)
        if hist is None:
            return None
        recent = getattr(hist, "recent", None) or []
        box = recent[-1] if recent else getattr(hist, "verified", None)
        return tuple(box) if box else None
    remember(world, scene_id)
    return _SEEN.get(world, {}).get(scene_id, {}).get(hotspot_id)


def _tried_ids(world: WorldModel, scene_id: str) -> list[str]:
    """Ids with recorded attempts in ``scene_id``, in first-attempt order."""
    out: dict[str, None] = {}
    for a in world.state.attempts:
        if a.scene_id == scene_id:
            out.setdefault(a.target, None)
    return list(out)


def aliases(world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU) -> list[str]:
    """Earlier ids of the object ``h`` shows (not visible any more, tried, best box overlap is ``h``)."""
    visible = world.hotspots(scene_id)
    shown = {v.id for v in visible}
    out = []
    for hid in _tried_ids(world, scene_id):
        if hid in shown:
            continue
        box = last_box(world, scene_id, hid)
        if box is None:
            continue
        overlaps = [(iou(box, tuple(v.bbox)), i) for i, v in enumerate(visible)]
        best, idx = max(overlaps, default=(0.0, -1))
        if best >= threshold and visible[idx].id == h.id:
            out.append(hid)
    return out


def same_object_ids(world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU) -> list[str]:
    """``h.id`` followed by its earlier ids (see ``aliases``)."""
    return [h.id, *aliases(world, scene_id, h, threshold)]


def attempts_for(world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU) -> list:
    """Attempts on ``h`` under any of its ids, oldest first.

    With M2's ``attempts_at`` it also gets attempts made at ``h``'s place under any other id: the
    box at the time of the action counts, labels are ignored, and memory's own (stricter) overlap
    threshold applies, so this only adds matches.
    """
    out = [a for hid in same_object_ids(world, scene_id, h, threshold) for a in world.attempts_on(scene_id, hid)]
    at_place = getattr(world, "attempts_at", None)
    if at_place is not None:
        seen = {id(a) for a in out}
        out += [a for a in at_place(h, scene_id) if id(a) not in seen]
    return sorted(out, key=lambda a: a.step)


def transition_of(world: WorldModel, scene_id: str, h: Hotspot, threshold: float = DEFAULT_IOU) -> str | None:
    """Known destination of ``h`` under any of its ids."""
    for hid in same_object_ids(world, scene_id, h, threshold):
        dst = world.transition(scene_id, hid)
        if dst is not None:
            return dst
    return None


def visible_id(world: WorldModel, scene_id: str, hotspot_id: str, threshold: float = DEFAULT_IOU) -> str | None:
    """The id ``hotspot_id`` has on screen now: itself, or the visible hotspot overlapping its last box."""
    visible = world.hotspots(scene_id)
    if any(v.id == hotspot_id for v in visible):
        return hotspot_id
    box = last_box(world, scene_id, hotspot_id)
    if box is None:
        return None
    best, hid = max(((iou(box, tuple(v.bbox)), v.id) for v in visible), default=(0.0, None))
    return hid if best >= threshold else None


def visible_hotspot(world: WorldModel, scene_id: str, hotspot_id: str, threshold: float = DEFAULT_IOU) -> Hotspot | None:
    vid = visible_id(world, scene_id, hotspot_id, threshold)
    return next((v for v in world.hotspots(scene_id) if v.id == vid), None) if vid else None
