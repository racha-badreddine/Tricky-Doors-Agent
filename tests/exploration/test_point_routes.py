"""Every blind tap that led somewhere stays a way there (21 Dec run 153557).

Perception boxed nothing in the room; the sweep's taps at points opened five close-ups. Memory kept one
"room/-" transition, which each new close-up (and every BACK press) overwrote, so only the last close-up could
be walked back to and explore waited once the grid was used up.
"""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Observation
from tricky_doors.exploration.frontier import scene_distances
from tricky_doors.exploration.navigation import hop_step
from tricky_doors.memory import ids
from tricky_doors.memory.world_model import WorldModel


def go(w, n, before, after, action):
    w.update(feedback=Feedback(step=n, action=action, scene_before=before, scene_after=after, changed=True),
             observation=Observation(step=n, scene_id=after, hotspots=[], inventory=[], inventory_known=True))


def blind_room() -> WorldModel:
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="room", hotspots=[], inventory=[], inventory_known=True))
    go(w, 1, "room", "shelf", Action(kind=ActionKind.TAP, xy=(100, 200)))
    go(w, 2, "shelf", "room", Action(kind=ActionKind.BACK))
    go(w, 3, "room", "desk", Action(kind=ActionKind.TAP, xy=(300, 400)))
    go(w, 4, "desk", "room", Action(kind=ActionKind.BACK))
    return w


def test_point_ids():
    assert ids.point_target((12, 34)) == "-@12,34"
    assert ids.point_of("-@12,34") == (12, 34)
    assert ids.point_of("-") is None and ids.point_of("door") is None
    assert ids.is_point_target("-") and ids.is_point_target("-@1,2") and not ids.is_point_target("door")


def test_each_tapped_point_keeps_its_close_up():
    w = blind_room()
    assert w.transition("room", "-@100,200") == "shelf"
    assert w.transition("room", "-@300,400") == "desk"
    assert set(scene_distances(w, "room")) >= {"room", "shelf", "desk"}


def test_both_close_ups_can_be_walked_to_by_their_point():
    w = blind_room()
    assert hop_step(w, "room", "shelf", allow_hidden=True) == (None, (100, 200))
    assert hop_step(w, "room", "desk", allow_hidden=True) == (None, (300, 400))


def test_point_edges_are_not_planner_edges():
    plan = blind_room().to_planning_state()
    assert all(not ids.is_point_target(h) for edges in plan.graph.values() for h in edges)


def test_a_point_that_stopped_working_is_not_tapped_again():
    w = blind_room()
    w.update(feedback=Feedback(step=5, action=Action(kind=ActionKind.TAP, xy=(100, 200)), scene_before="room",
                               scene_after="room", changed=False),
             observation=Observation(step=5, scene_id="room", hotspots=[], inventory=[], inventory_known=True))
    assert hop_step(w, "room", "shelf", allow_hidden=True) is None
    assert hop_step(w, "room", "desk", allow_hidden=True) == (None, (300, 400))
