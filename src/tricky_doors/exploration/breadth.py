"""Visit every close-up of a room once before going deep into one (Member 3, issue #114).

The 18 Dec phone run spent its first ~25 actions in a chain (table -> paper -> chest -> back) and never
looked at the rest of the room, where the key was. With ``room_breadth_first`` a close-up entered from a room
and visited for the first time is left after ``breadth_closeup_taps`` taps while the room still has objects
that were never tapped. Once every object of the room was tapped once the limit is gone, and the frontier
walks back into the half-seen close-ups (their second visit is not limited).

An *excursion* is the run of attempts since the last one made in a room: the close-ups we went into from
it, however deep. It is judged only from ``world.state.attempts``, like the unproductive rule; nothing is
stored. Not limited: a screen with a puzzle, a pending pickup retry, a revealed (novel) object not tried yet,
and an excursion that gave an item.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

from .hud import is_back
from .puzzle_screen import unrecognized_puzzle
from .scoring import is_novel, pickup_retry_index, untried
from .words import has_any_phrase


def is_room(world: WorldModel, scene_id: str) -> bool:
    """A scene with objects and no back control: a room (an overview) rather than a close-up."""
    spots = world.hotspots(scene_id)
    return bool(spots) and not any(is_back(h) for h in spots)


def excursion(world: WorldModel) -> tuple[str | None, list]:
    """(the room we left, the attempts made since in close-ups); (None, []) when no room was visited yet."""
    attempts = world.state.attempts
    for i in range(len(attempts) - 1, -1, -1):
        if is_room(world, attempts[i].scene_id):
            return attempts[i].scene_id, list(attempts[i + 1:])
    return None, []


def _forward_taps(origin: str, run: list, options: Mapping[str, Any]) -> int:
    """Taps of the excursion that were not a step back to a scene already seen in it.

    A repeated tap on a pickup (``pickup_retries``) is not counted again, like in the unproductive rule.
    """
    seen = {origin}
    tapped: set[tuple[str, str]] = set()
    n = 0
    for a in run:
        seen.add(a.scene_id)
        if a.target == "-":
            continue
        if a.outcome.startswith("moved:") and a.outcome.split(":", 1)[1] in seen:
            continue
        name = a.label or a.target
        if (a.scene_id, name) in tapped and has_any_phrase(name, options["pickup_words"]):
            continue
        tapped.add((a.scene_id, name))
        n += 1
    return n


def _entered_from_room(world: WorldModel, here: str) -> bool:
    """The last move into ``here`` was made in a room. Coming back from a deeper close-up does not count, so the
    way out of an aborted descent goes on up to the room."""
    for a in reversed(world.state.attempts):
        if a.outcome == f"moved:{here}":
            return is_room(world, a.scene_id)
    return True


def breadth_leave_target(world: WorldModel, options: Mapping[str, Any]) -> Hotspot | None:
    """The back control to tap because this close-up was entered from a room that still has objects we
    never tapped and its first-visit taps are used up, or None (no limit applies)."""
    limit = int(options["breadth_closeup_taps"])
    here = world.scene_id or ""
    if not options["room_breadth_first"] or limit <= 0 or is_room(world, here):
        return None
    back = next((h for h in world.hotspots() if is_back(h)), None)
    origin, run = excursion(world)
    if back is None or origin is None or not run or origin == here:
        return None
    if any(a.scene_id == here for a in world.state.attempts[: len(world.state.attempts) - len(run)]):
        return None                                     # not the first visit of this close-up
    if any(a.outcome.startswith("gained:") for a in run):
        return None                                     # the excursion paid off: let it go on
    if options["breadth_mode"] == "depth":
        if _entered_from_room(world, here):
            return None                                 # first level: no limit
    elif _forward_taps(origin, run, options) < limit:
        return None
    if world.puzzle_kind or world.scene_puzzle(here)[0] or unrecognized_puzzle(world, here, options):
        return None
    thr = float(options["iou_threshold"])
    fresh = [h for h in untried(world, here, options) if not is_back(h)]
    if any(is_novel(world, here, h, thr, options) or pickup_retry_index(world, here, h, options, thr) is not None
           for h in fresh):
        return None
    if not [h for h in untried(world, origin, options) if not is_back(h)]:
        return None                                     # the room is done: go as deep as you like
    return back
