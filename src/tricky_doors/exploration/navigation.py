"""Path-finding over the discovered scene graph (Member 3)."""

from __future__ import annotations

from collections import deque

from tricky_doors.memory.world_model import WorldModel


def first_hop(world: WorldModel, src: str, dst: str) -> str | None:
    """Hotspot id in ``src`` that starts the shortest known path to ``dst`` (BFS)."""
    if src == dst:
        return None
    # edges: scene -> [(hotspot, next_scene)]
    edges: dict[str, list[tuple[str, str]]] = {}
    for key, nxt in world.state.transitions.items():
        s, h = key.split("/", 1)
        edges.setdefault(s, []).append((h, nxt))
    queue: deque[tuple[str, str | None]] = deque([(src, None)])
    seen = {src}
    while queue:
        node, first = queue.popleft()
        for hotspot, nxt in edges.get(node, []):
            if nxt in seen:
                continue
            f = first or hotspot
            if nxt == dst:
                return f
            seen.add(nxt)
            queue.append((nxt, f))
    return None
