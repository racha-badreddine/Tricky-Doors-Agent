"""Inferred back edges: an untried back control is assumed to return (issue #53)."""

from __future__ import annotations

from explore_helpers import box_for, hs, see, tap

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.exploration.frontier import scene_distances
from tricky_doors.exploration.navigation import first_hop, inferred_back_edges
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.investigate_skill import InvestigateSkill


def _corridor() -> WorldModel:
    """hall -(to_b)-> b -(to_c)-> c, back controls never tapped; key found in c."""
    w = WorldModel()
    see(w, "hall", hs("to_b", "door"), Hotspot(id="exit_door", bbox=box_for("exit_door"), state="locked"))
    tap(w, 1, "to_b", "hall", after="b")
    see(w, "b", hs("to_c", "door"), hs("back"), step=1)
    tap(w, 2, "to_c", "b", after="c")
    w.update(observation=Observation(step=2, scene_id="c", hotspots=[hs("back")],
                                     inventory=[InventoryItem(id="key", xy=(0, 0))]))
    return w


def test_untried_back_is_assumed_to_return():
    w = _corridor()
    assert inferred_back_edges(w) == {"b": ("back", "hall"), "c": ("back", "b")}
    assert first_hop(w, "c", "hall") is None                    # default: only known transitions
    assert first_hop(w, "c", "hall", infer_back=True) == "back"
    assert "hall" not in scene_distances(w, "c")
    assert scene_distances(w, "c", infer_back=True)["hall"] == 2


def test_back_arrival_is_not_a_second_predecessor():
    w = _corridor()
    tap(w, 3, "back", "c", after="b")                           # real return c -> b
    see(w, "b", hs("to_c", "door"), hs("back"), step=3)
    assert inferred_back_edges(w) == {"b": ("back", "hall")}    # c's back is now known, b's still inferred


def test_two_entrances_make_back_ambiguous():
    w = WorldModel()
    see(w, "x", hs("to_m", "door"))
    tap(w, 1, "to_m", "x", after="m")
    see(w, "y", hs("to_m", "door"))
    tap(w, 2, "to_m", "y", after="m")
    see(w, "m", hs("back"), step=2)
    assert inferred_back_edges(w) == {}


def test_tapped_back_that_did_not_move_is_not_inferred():
    w = _corridor()
    tap(w, 3, "back", "c")                                       # no_change
    assert "c" not in inferred_back_edges(w)


def test_investigate_walks_back_toward_far_target():
    """With infer_back (default) the ranking reaches hall through the untried back controls."""
    w = _corridor()
    goal = Goal(kind=GoalKind.EXPLORE)
    assert InvestigateSkill().propose(w, goal).actions == [Action(kind=ActionKind.TAP, target="back")]
    assert not InvestigateSkill(infer_back=False).can_run(w, goal)
