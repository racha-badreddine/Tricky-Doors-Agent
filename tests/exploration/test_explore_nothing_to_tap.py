"""Explore on a screen where perception found nothing to tap (18 Dec phone runs: 12-28 waits in a row)."""

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.memory.world_model import WorldModel

GOAL = Goal(kind=GoalKind.EXPLORE)
MENU = Hotspot(id="menu", bbox=(170, 946, 290, 1064), kind="ui", label="menu")
HINT = Hotspot(id="hint", bbox=(1854, 945, 1970, 1065), kind="ui", label="hint")
BACK = Hotspot(id="back", bbox=(2106, 946, 2226, 1064), kind="ui", label="back")


def _see(w, step, scene, *spots):
    w.update(observation=Observation(step=step, scene_id=scene, hotspots=list(spots)))


def test_a_close_up_with_nothing_to_tap_is_left():
    w = WorldModel()
    _see(w, 0, "board", MENU, HINT, BACK)
    first = ExploreSkill().propose(w, GOAL)
    assert first.actions[0].kind == ActionKind.TAP and first.actions[0].target == "back"
    w.update(feedback=Feedback(step=1, action=first.actions[0], scene_before="board", scene_after="board",
                               changed=False))
    _see(w, 1, "board", MENU, HINT, BACK)
    assert ExploreSkill().propose(w, GOAL).actions[0].kind == ActionKind.BACK      # the control did nothing


def test_a_room_with_nothing_to_tap_still_waits_for_the_next_look():
    w = WorldModel()
    _see(w, 0, "room", MENU, HINT)
    p = ExploreSkill().propose(w, GOAL)
    assert p.actions == [Action(kind=ActionKind.WAIT)]


def test_a_sweep_tap_that_opened_a_screen_is_not_a_door_to_walk_through():
    """20 Dec emulator run: explore sent tap(-) six times (a coordinate tap recorded as a transition)."""
    from tricky_doors.exploration.navigation import first_hop

    w = WorldModel()
    _see(w, 0, "room", MENU, HINT)
    w.update(feedback=Feedback(step=1, action=Action(kind=ActionKind.TAP, xy=(1806, 622)), scene_before="room",
                               scene_after="chest", changed=True))
    _see(w, 1, "chest", MENU, HINT, BACK)
    w.update(feedback=Feedback(step=2, action=Action(kind=ActionKind.TAP, target="back"), scene_before="chest",
                               scene_after="room", changed=True))
    _see(w, 2, "room", MENU, HINT)
    assert first_hop(w, "room", "chest") is None
    assert ExploreSkill().propose(w, GOAL).actions[0].target != "-"



def test_explore_says_when_it_could_only_wait():
    """20 Dec emulator run: B2's LLM chose explore over the sweep on a blind room and it waited 25 times."""
    w = WorldModel()
    _see(w, 0, "room", MENU, HINT)
    assert ExploreSkill().only_waits(w)
    _see(w, 1, "board", MENU, HINT, BACK)
    assert not ExploreSkill().only_waits(w)                       # a close-up: explore leaves via back
