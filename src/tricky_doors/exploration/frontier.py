"""Which scenes still have untried hotspots, nearest first (Member 3)."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from typing import Any

from tricky_doors.core.puzzles import puzzle_unsolvable
from tricky_doors.memory.ids import context_sig
from tricky_doors.memory.world_model import WorldModel

from .hud import is_back
from .navigation import hop_step, inferred_back_edges
from .scoring import explore_options, hotspot_score, object_attempts, pickup_retry_index, untried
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


def worth_a_visit(world: WorldModel, scene_id: str, opts: Mapping[str, Any]) -> list:
    """The untried objects of ``scene_id`` that make walking there worth it.

    Back controls do not (a scene whose only untried control is back is done). An object that was tapped
    before and is only untried for a retry (changed once, a puzzle entrance, a pickup retry) counts only when
    the inventory is not the one of its last tap: a scene with everything tried comes back once a new item
    arrives (20 Dec run: close-ups with nothing left were walked to again and again).
    """
    threshold = float(opts["iou_threshold"])
    inventory = context_sig(world.inventory, None).split("|")[0]
    out = []
    for h in untried(world, scene_id, opts):
        if is_back(h):
            continue
        taps = [a for a in object_attempts(world, scene_id, h, opts, threshold) if a.item is None]
        if not taps or inventory != taps[-1].context.split("|")[0]:
            out.append(h)
        elif pickup_retry_index(world, scene_id, h, opts, threshold) is not None:
            out.append(h)
    return out


def frontier_scenes(world: WorldModel, options: Mapping[str, Any] | None = None) -> list[str]:
    """Scenes with untried hotspots, sorted by (distance from here, best hotspot score desc).

    Scenes we cannot reach through known transitions go last (still sorted by best score).
    Scenes holding a puzzle we cannot solve are skipped, so exploration does not walk back into them.
    A scene counts only through ``worth_a_visit`` (no back controls; tried objects only with a new item), and
    not when the first step towards it is a transition that is not on screen and has no known box.
    Scenes left after taps without progress (``unproductive.left_unproductive``) are skipped too while
    another frontier scene exists; when none does, they come back, so the agent never locks itself out.
    """
    opts = explore_options(options)
    dist = scene_distances(world, world.scene_id or "")
    keyed, left = [], []
    for i, sid in enumerate(world.state.scenes):
        if sid != world.scene_id and _unsolvable_puzzle(world, sid):
            continue
        spots = worth_a_visit(world, sid, opts) if sid != world.scene_id else untried(world, sid, opts)
        if not spots:
            continue
        best = max(hotspot_score(world, h, opts, sid) for h in spots)
        d = dist.get(sid)
        if sid != world.scene_id and d is not None and not hop_step(
            world, world.scene_id or "", sid, threshold=float(opts["iou_threshold"]),
            avoid_unready_puzzles=True, allow_hidden=True,
        ):
            continue                      # a way is known but its first step has no place to tap: not now
        key = ((d is None, d if d is not None else 0, -best, i), sid)
        (left if left_unproductive(world, sid, opts) else keyed).append(key)
    return [sid for _, sid in sorted(keyed or left)]
