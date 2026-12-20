"""Path-finding over the discovered scene graph (Member 3)."""

from __future__ import annotations

from collections import deque

from tricky_doors.core.puzzles import puzzle_unsolvable
from tricky_doors.memory.world_model import WorldModel

from .scoring import is_back
from .spatial import DEFAULT_IOU, attempts_for, last_box, transition_of, visible_hotspot, visible_id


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
    if hotspot_id == "-":
        return None
    vid = visible_id(world, scene_id, hotspot_id, threshold)
    if vid is None and last_box(world, scene_id, hotspot_id) is None:
        return hotspot_id
    return vid


def first_hop(
    world: WorldModel, src: str, dst: str, infer_back: bool = False, threshold: float = DEFAULT_IOU,
    *, avoid_unready_puzzles: bool = False,
) -> str | None:
    """Hotspot id in ``src`` that starts the shortest known path to ``dst`` (BFS).

    ``infer_back`` also walks untried back controls (see ``inferred_back_edges``). The id returned
    is the one shown now: a transition learned under an earlier id maps to the visible hotspot whose
    box overlaps it (``spatial.visible_id``); a first step whose box is known but not on screen is skipped.
    """
    if src == dst:
        return None
    graph = edges(world, infer_back, threshold)
    queue: deque[tuple[str, str | None]] = deque([(src, None)])
    seen = {src}
    while queue:
        node, first = queue.popleft()
        for hotspot, nxt in graph.get(node, []):
            if nxt in seen:
                continue
            f = first or _shown(world, src, hotspot, threshold)
            if f is None:
                continue
            if nxt == dst:
                return f
            if avoid_unready_puzzles and puzzle_unsolvable(*world.scene_puzzle(nxt)):
                continue
            seen.add(nxt)
            queue.append((nxt, f))
    return None
