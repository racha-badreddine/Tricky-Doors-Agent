"""Which scenes still have untried hotspots, nearest first (Member 3)."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any

from tricky_doors.core.puzzles import puzzle_unsolvable
from tricky_doors.memory.world_model import WorldModel

from .navigation import inferred_back_edges
from .scoring import explore_options, hotspot_score, untried
from .unproductive import left_unproductive


def scene_distances(world: WorldModel, src: str, infer_back: bool = False) -> dict[str, int]:
    """Hop count from ``src`` over known transitions (BFS); unreachable scenes are absent.

    ``infer_back`` also counts untried back controls (``navigation.inferred_back_edges``).
    """
    graph = world.scene_graph()
    if infer_back:
        graph = {k: set(v) for k, v in graph.items()}
        for scene, (_, prev) in inferred_back_edges(world).items():
            graph.setdefault(scene, set()).add(prev)
    dist = {src: 0}
    queue = deque([src])
    while queue:
        node = queue.popleft()
        for nxt in sorted(graph.get(node, ())):
            if nxt not in dist:
                dist[nxt] = dist[node] + 1
                queue.append(nxt)
    return dist


def _unsolvable_puzzle(world: WorldModel, scene_id: str) -> bool:
    """A scene showing a puzzle solve_puzzle cannot handle (strategy's leave_puzzle takes us out)."""
    return puzzle_unsolvable(*world.scene_puzzle(scene_id))


def frontier_scenes(world: WorldModel, options: Mapping[str, Any] | None = None) -> list[str]:
    """Scenes with untried hotspots, sorted by (distance from here, best hotspot score desc).

    Scenes we cannot reach through known transitions go last (still sorted by best score).
    Scenes holding a puzzle we cannot solve are skipped, so exploration does not walk back into them.
    Scenes left after taps without progress (``unproductive.left_unproductive``) are skipped too while
    another frontier scene exists; when none does, they come back, so the agent never locks itself out.
    """
    opts = explore_options(options)
    dist = scene_distances(world, world.scene_id or "")
    keyed, left = [], []
    for i, sid in enumerate(world.state.scenes):
        if sid != world.scene_id and _unsolvable_puzzle(world, sid):
            continue
        spots = untried(world, sid, opts)
        if not spots:
            continue
        best = max(hotspot_score(world, h, opts, sid) for h in spots)
        d = dist.get(sid)
        key = ((d is None, d if d is not None else 0, -best, i), sid)
        (left if left_unproductive(world, sid, opts) else keyed).append(key)
    return [sid for _, sid in sorted(keyed or left)]
