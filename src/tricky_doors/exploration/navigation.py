"""Path-finding over the discovered scene graph (Member 3)."""

from __future__ import annotations

from collections import deque

from tricky_doors.core.puzzles import puzzle_unsolvable
from tricky_doors.memory.ids import context_sig, is_point_target, point_of
from tricky_doors.memory.rules import centre
from tricky_doors.memory.world_model import WorldModel

from .scoring import is_back
from .spatial import DEFAULT_IOU, attempts_for, last_box, transition_of, visible_hotspot, visible_id

Point = tuple[int, int]


def inferred_back_edges(world: WorldModel, threshold: float = DEFAULT_IOU) -> dict[str, tuple[str, str]]:
    """Assumed ``scene -> (back hotspot, previous scene)`` edges not yet confirmed by a tap.

    If we went A -> B and B has a ``back`` control that was never tapped, assume it returns to A.
    Only when B has exactly one known predecessor (otherwise "back" is ambiguous); arriving at B
    through a back control is a return, not an entrance, so it does not count. A real tap on the
    back control records the true transition and replaces the guess.
    """
    preds: dict[str, set[str]] = {}
    for key, dst in world.state.transitions.items():
        src, hid = key.split("/", 1)
        via = visible_hotspot(world, src, hid, threshold)          # the control may have a new id now
        came_back = via is not None and is_back(via)
        if src != dst and not came_back:
            preds.setdefault(dst, set()).add(src)
    out: dict[str, tuple[str, str]] = {}
    for scene, sources in preds.items():
        if len(sources) != 1:
            continue
        for h in world.hotspots(scene):
            if is_back(h) and transition_of(world, scene, h, threshold) is None \
                    and not attempts_for(world, scene, h, threshold):
                out[scene] = (h.id, next(iter(sources)))
                break
    return out


def edges(
    world: WorldModel, infer_back: bool = False, threshold: float = DEFAULT_IOU,
) -> dict[str, list[tuple[str, str]]]:
    """``scene -> [(hotspot, next_scene)]`` from known transitions (+ inferred back edges)."""
    out: dict[str, list[tuple[str, str]]] = {}
    for key, nxt in world.state.transitions.items():
        s, h = key.split("/", 1)
        out.setdefault(s, []).append((h, nxt))
    if infer_back:
        for scene, (hotspot, prev) in inferred_back_edges(world, threshold).items():
            out.setdefault(scene, []).append((hotspot, prev))
    return out


def _shown(world: WorldModel, scene_id: str, hotspot_id: str, threshold: float) -> str | None:
    """``hotspot_id`` as shown now; unchanged when its box was never seen (nothing to compare).

    ``-`` is a coordinate tap (a sweep cell), not a hotspot: no way to tap it again by id (20 Dec emulator run:
    a sweep tap that opened the chest became a "door", and explore sent ``tap(-)`` six times in a row).
    """
    if is_point_target(hotspot_id):
        return None
    vid = visible_id(world, scene_id, hotspot_id, threshold)
    if vid is None and last_box(world, scene_id, hotspot_id) is None:
        return hotspot_id
    return vid


def _hidden_point(world: WorldModel, scene_id: str, hotspot_id: str, dst: str) -> Point | None:
    """Where to tap a transition whose hotspot is not on screen now: the centre of its last known box; for a
    coordinate tap (``-``, a sweep cell) the point of the latest tap that led to ``dst``, and for ``-@x,y`` (memory
    keeps each tapped point's transition) that point."""
    if (point := point_of(hotspot_id)) is not None:
        return point
    if hotspot_id == "-":
        for a in reversed(world.state.attempts):
            if a.scene_id == scene_id and a.target == "-" and a.outcome == f"moved:{dst}" and a.xy is not None:
                return tuple(a.xy)
        return None
    box = world.object_box(hotspot_id, scene_id) or last_box(world, scene_id, hotspot_id)
    return centre(tuple(box)) if box else None


def _hidden_tap_failed(world: WorldModel, scene_id: str, hotspot_id: str, point: Point, dst: str) -> bool:
    """True when tapping ``point`` for this transition already failed (it did not lead to ``dst``) with the
    inventory the agent has now: the same blind tap is not repeated until an item comes or goes."""
    inventory = context_sig(world.inventory, None).split("|")[0]
    for a in reversed(world.attempts_on(scene_id, "-" if is_point_target(hotspot_id) else hotspot_id)):
        if a.xy is not None and tuple(a.xy) == tuple(point) and a.item is None \
                and a.context.split("|")[0] == inventory:
            return a.outcome != f"moved:{dst}"
    return False


def _hidden_step(world: WorldModel, src: str, hotspot: str, dst: str) -> tuple[str | None, Point] | None:
    point = _hidden_point(world, src, hotspot, dst)
    if point is None or _hidden_tap_failed(world, src, hotspot, point, dst):
        return None
    return (None if is_point_target(hotspot) else hotspot, point)


def hop_step(
    world: WorldModel, src: str, dst: str, infer_back: bool = False, threshold: float = DEFAULT_IOU,
    *, avoid_unready_puzzles: bool = False, allow_hidden: bool = False,
) -> tuple[str | None, Point | None] | None:
    """The first tap on the shortest known path ``src`` -> ``dst`` as ``(hotspot id, point)``, or None.

    A hotspot shown now comes back with no point (the executor taps its box). With ``allow_hidden`` a first
    step whose hotspot is not detected any more, but whose box (or tapped point, for a coordinate tap) is
    known, comes back with the point to tap; the tap is made with the hotspot id so that it is recorded as
    that transition (20 Dec emulator run: the mask box was never detected again and the agent walked back
    and forth between close-ups). A first step with no known place is skipped.
    """
    if src == dst:
        return None
    graph = edges(world, infer_back, threshold)
    queue: deque[tuple[str, tuple[str | None, Point | None] | None]] = deque([(src, None)])
    seen = {src}
    while queue:
        node, first = queue.popleft()
        for hotspot, nxt in graph.get(node, []):
            if nxt in seen:
                continue
            f = first
            if f is None:
                shown = _shown(world, src, hotspot, threshold)
                if shown is not None and src == world.scene_id and allow_hidden \
                        and shown not in {h.id for h in world.hotspots(src)}:
                    shown = None                    # an id with no box on screen and no known place: not a way
                    f = _hidden_step(world, src, hotspot, nxt)
                if f is not None:
                    pass
                elif shown is not None:
                    f = (shown, None)
                elif allow_hidden:
                    f = _hidden_step(world, src, hotspot, nxt)
            if f is None:
                continue
            if nxt == dst:
                return f
            if avoid_unready_puzzles and puzzle_unsolvable(*world.scene_puzzle(nxt)):
                continue
            seen.add(nxt)
            queue.append((nxt, f))
    return None


def first_hop(
    world: WorldModel, src: str, dst: str, infer_back: bool = False, threshold: float = DEFAULT_IOU,
    *, avoid_unready_puzzles: bool = False,
) -> str | None:
    """Hotspot id in ``src`` that starts the shortest known path to ``dst`` (BFS).

    ``infer_back`` also walks untried back controls (see ``inferred_back_edges``). The id returned
    is the one shown now: a transition learned under an earlier id maps to the visible hotspot whose
    box overlaps it (``spatial.visible_id``); a first step whose box is known but not on screen is skipped
    (``hop_step`` with ``allow_hidden`` taps it by its last box).
    """
    step = hop_step(world, src, dst, infer_back, threshold, avoid_unready_puzzles=avoid_unready_puzzles)
    return step[0] if step else None
