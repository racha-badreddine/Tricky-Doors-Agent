"""frontier_scenes: nearest first (BFS), ties by best hotspot score, unreachable last."""

from __future__ import annotations

from explore_helpers import hs, see, tap

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.frontier import frontier_scenes, scene_distances
from tricky_doors.memory.world_model import WorldModel


def _map() -> WorldModel:
    """hub -> mid -> far and hub -> near. far is discovered before near; island is unreachable.

    hub (current) and mid are fully explored; near, far and island still have untried hotspots.
    """
    w = WorldModel()
    see(w, "island", hs("rock", label="cabinet"))
    see(w, "far", hs("statue"))
    see(w, "mid", hs("to_far", "door"))
    tap(w, 1, "to_far", "mid", after="far")
    see(w, "near", hs("vase"))
    hub = (hs("to_mid", "door"), hs("to_near", "door"))
    see(w, "hub", *hub)
    tap(w, 2, "to_mid", "hub", after="mid")
    tap(w, 3, "to_near", "hub", after="near")
    see(w, "hub", *hub, step=4)
    return w


def test_distances_bfs():
    assert scene_distances(_map(), "hub") == {"hub": 0, "mid": 1, "near": 1, "far": 2}


def test_frontier_sorted_by_distance_then_unreachable_last():
    # discovery order is island, far, near; distance order must win, island (unreachable) last
    assert frontier_scenes(_map()) == ["near", "far", "island"]


def test_unreachable_scenes_sorted_by_best_score():
    w = _map()
    see(w, "attic", hs("plant"))                          # also unreachable, worse hotspot than island
    see(w, "hub", hs("to_mid", "door"), hs("to_near", "door"), step=5)
    assert frontier_scenes(w)[-2:] == ["island", "attic"]


def test_tie_broken_by_best_hotspot_score():
    w = WorldModel()
    see(w, "a", hs("plant"))
    see(w, "b", hs("hotspot_1", label="chest"))
    see(w, "hub", hs("to_a"), hs("to_b"))
    tap(w, 1, "to_a", "hub", after="a")
    tap(w, 2, "to_b", "hub", after="b")
    see(w, "hub", hs("to_a"), hs("to_b"), step=3)
    assert frontier_scenes(w) == ["b", "a"]               # both 1 hop; b holds a chest


def test_explore_walks_to_nearest_frontier():
    w = _map()
    p = ExploreSkill().propose(w, Goal(kind=GoalKind.EXPLORE))
    assert p.actions[0].target == "to_near"
    assert "'near'" in p.rationale
