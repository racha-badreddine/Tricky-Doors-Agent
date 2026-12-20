"""The dependency plan only walks to a known lock that its scene still shows (21 Dec run 001047, steps 43-54)."""

from explore_helpers import hs, see, tap

from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.observation import InventoryItem, Observation
from tricky_doors.execution.planning.dependency_planner import next_planned_action
from tricky_doors.memory.world_model import WorldModel


def _world(lock_still_seen: bool) -> WorldModel:
    w = WorldModel()
    see(w, "hall", hs("to_far", "door", "door"))
    tap(w, 1, "to_far", "hall", "far")                                  # hall -> far
    see(w, "far", hs("lock", "unknown", "metal lock"), hs("back", "ui", "back"), step=2)
    w.update(facts=[Fact(subject="far/lock", predicate="opens_with", value="key", status=FactStatus.KNOWN_TRUE,
                         confidence=1.0, source=Source.ACTION_RESULT, step=2)])
    if not lock_still_seen:                                             # the lock came back under another id
        see(w, "far", hs("lock_7", "unknown", "metal lock"), hs("back", "ui", "back"), step=3)
    tap(w, 4, "back", "far", "hall")
    w.update(observation=Observation(step=5, scene_id="hall", hotspots=[hs("to_far", "door", "door")],
                                     inventory=[InventoryItem(id="key", xy=(751, 993))]))
    return w


def test_the_plan_walks_to_a_lock_its_scene_still_shows():
    action = next_planned_action(_world(lock_still_seen=True))
    assert action is not None and action.target == "to_far"


def test_no_walk_to_a_lock_the_scene_no_longer_shows():
    assert next_planned_action(_world(lock_still_seen=False)) is None
