"""Objects of the room that still show behind a close-up (Member 3, issue #127).

In the 20 Dec emulator run the mask close-up kept the room's "wooden chest" in view, in the same place as in
the room. Explore tapped the chest (it is a very promising object) and left without touching the golden mask.
A box of a close-up that sits on an object of the room's last frame (IoU at least ``background_iou_sure``, or
``background_iou`` when the labels share a word: "chest" / "wooden chest") is that room object, not an object
of the close-up: it is treated like the back control, outside the candidates, so the close-up's own objects
are tried first. Both boxes must be named; unnamed boxes are never matched by place alone.

Only close-ups (a back control) entered from a room (no back control) are affected. The object we tapped to
get in is not counted as background: a close-up of the desk may well show the desk where the desk was.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

from .hud import is_back
from .spatial import iou

BACKGROUND_DEFAULTS: dict[str, Any] = {
    "background_objects": True,       # room objects that show behind a close-up are not its candidates
    "background_iou": 0.5,            # overlap with a box of the room's last frame that makes it that object ...
    "background_iou_sure": 0.9,       # ... when the labels share a word; without that, this overlap is needed
}


def _words(h: Hotspot) -> set[str]:
    return set(re.findall(r"[a-z]+", (h.label or "").casefold()))


def is_room(world: WorldModel, scene_id: str) -> bool:
    """A scene with objects and no back control: a room (an overview) rather than a close-up."""
    spots = world.hotspots(scene_id)
    return bool(spots) and not any(is_back(h) for h in spots)


def room_entered_from(world: WorldModel, scene_id: str) -> tuple[str, str] | None:
    """(room, the object tapped there) of the latest move into ``scene_id`` made in a room, else None."""
    for a in reversed(world.state.attempts):
        if a.outcome == f"moved:{scene_id}" and a.scene_id != scene_id and is_room(world, a.scene_id):
            return a.scene_id, a.target
    return None


def background_ids(world: WorldModel, scene_id: str, opts: Mapping[str, Any]) -> set[str]:
    """Ids of the boxes of ``scene_id`` that are room objects seen behind this close-up."""
    if not opts.get("background_objects", True):
        return set()
    spots = world.hotspots(scene_id)
    if not any(is_back(h) for h in spots):
        return set()
    came = room_entered_from(world, scene_id)
    if came is None:
        return set()
    room, entry = came
    limit = float(opts.get("background_iou", BACKGROUND_DEFAULTS["background_iou"]))
    sure = float(opts.get("background_iou_sure", BACKGROUND_DEFAULTS["background_iou_sure"]))
    behind = [h for h in world.hotspots(room) if h.kind != "ui" and h.id != entry and not is_back(h)]

    def same_object(h: Hotspot, o: Hotspot) -> bool:
        if not (h.label and o.label):
            return False                                # an unnamed box is not told from a neighbour by place
        overlap = iou(tuple(h.bbox), tuple(o.bbox))
        return overlap >= sure or (overlap >= limit and bool(_words(h) & _words(o)))

    return {h.id for h in spots if h.kind != "ui" and not is_back(h) and any(same_object(h, o) for o in behind)}
