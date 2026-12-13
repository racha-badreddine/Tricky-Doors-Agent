"""Path-finding over the discovered scene graph (Member 3)."""

from __future__ import annotations

from collections import deque

from tricky_doors.memory.world_model import WorldModel

from .scoring import is_back


def inferred_back_edges(world: WorldModel) -> dict[str, tuple[str, str]]:
    """Assumed ``scene -> (back hotspot, previous scene)`` edges not yet confirmed by a tap.

    If we went A -> B and B has a ``back`` control that was never tapped, assume it returns to A.
    Only when B has exactly one known predecessor (otherwise "back" is ambiguous); arriving at B
    through a back control is a return, not an entrance, so it does not count. A real tap on the
    back control records the true transition and replaces the guess.
    """
    preds: dict[str, set[str]] = {}
    for key, dst in world.state.transitions.items():
        src, hid = key.split("/", 1)
        came_back = any(h.id == hid and is_back(h) for h in world.hotspots(src))
        if src != dst and not came_back:
            preds.setdefault(dst, set()).add(src)
    out: dict[str, tuple[str, str]] = {}
    for scene, sources in preds.items():
        if len(sources) != 1:
            continue
        for h in world.hotspots(scene):
            if is_back(h) and world.transition(scene, h.id) is None and not world.attempts_on(scene, h.id):
                out[scene] = (h.id, next(iter(sources)))
                break
    return out


def edges(world: WorldModel, infer_back: bool = False) -> dict[str, list[tuple[str, str]]]:
    """``scene -> [(hotspot, next_scene)]`` from known transitions (+ inferred back edges)."""
    out: dict[str, list[tuple[str, str]]] = {}
    for key, nxt in world.state.transitions.items():
        s, h = key.split("/", 1)
        out.setdefault(s, []).append((h, nxt))
    if infer_back:
        for scene, (hotspot, prev) in inferred_back_edges(world).items():
            out.setdefault(scene, []).append((hotspot, prev))
    return out


def first_hop(world: WorldModel, src: str, dst: str, infer_back: bool = False) -> str | None:
    """Hotspot id in ``src`` that starts the shortest known path to ``dst`` (BFS).

    ``infer_back`` also walks untried back controls (see ``inferred_back_edges``).
    """
    if src == dst:
        return None
    graph = edges(world, infer_back)
    queue: deque[tuple[str, str | None]] = deque([(src, None)])
    seen = {src}
    while queue:
        node, first = queue.popleft()
        for hotspot, nxt in graph.get(node, []):
            if nxt in seen:
                continue
            f = first or hotspot
            if nxt == dst:
                return f
            seen.add(nxt)
            queue.append((nxt, f))
    return None
