"""leave_screen: a hard limit of actions per screen without progress (strategy/leave_screen_skill.py)."""

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.contracts.skill import Termination
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.leave_screen_skill import LeaveScreenSkill, visit_actions

GOAL = Goal(kind=GoalKind.EXPLORE)
BACK = Hotspot(id="back", bbox=(2106, 946, 2226, 1064), kind="ui", label="back")


def _board(back=True, n=0, start=0):
    """A screen where every tap changes nothing; perception invents new boxes each time (churn)."""
    w = WorldModel()
    spots = [BACK] if back else []
    w.update(observation=Observation(step=start, scene_id="board", hotspots=spots))
    _taps(w, n, start, back=back)
    return w


def _taps(w, n, start=0, target="-", back=True):
    for i in range(start + 1, start + n + 1):
        w.update(feedback=Feedback(step=i, action=Action(kind=ActionKind.TAP, xy=(100 + i, 100))
                                   if target == "-" else Action(kind=ActionKind.TAP, target=f"{target}{i}"),
                                   scene_before="board", scene_after="board", changed=False))
        w.update(observation=Observation(step=i, scene_id="board", hotspots=[BACK] * back + [
            Hotspot(id=f"switch{i}", bbox=(10 * i, 10, 10 * i + 50, 60), label="small light switch")]))


def test_counts_every_action_of_the_visit_including_coordinate_taps():
    w = _board(n=5)
    _taps(w, 3, start=5, target="switch")
    assert visit_actions(w) == 8


def test_leaves_after_cap_actions_even_with_untried_objects():
    s = LeaveScreenSkill(cap=10)
    w = _board(n=9)
    assert not s.can_run(w, GOAL)
    _taps(w, 1, start=9, target="switch")                   # a new "untried" switch appears every time
    assert s.can_run(w, GOAL)
    assert s.propose(w, GOAL).actions == [Action(kind=ActionKind.TAP, target="back")]


def test_progress_restarts_the_count():
    w = _board(n=10)
    w.update(feedback=Feedback(step=11, action=Action(kind=ActionKind.TAP, target="drawer"),
                               scene_before="board", scene_after="board", changed=True, gained_items=["key"]))
    assert visit_actions(w) == 0 and not LeaveScreenSkill(cap=10).can_run(w, GOAL)


def test_no_back_control_no_leaving():
    assert not LeaveScreenSkill(cap=3).can_run(_board(back=False, n=10), GOAL)


def test_a_failed_back_tap_falls_back_to_the_back_key_then_stops():
    s = LeaveScreenSkill(cap=5)
    w = _board(n=6)
    tap = s.propose(w, GOAL).actions[0]
    w.update(feedback=Feedback(step=7, action=tap, scene_before="board", scene_after="board", changed=False))
    assert s.check_termination(w, Feedback(step=7, action=tap, scene_before="board", scene_after="board",
                                           changed=False)) == Termination.FAILED
    assert s.can_run(w, GOAL) and s.propose(w, GOAL).actions == [Action(kind=ActionKind.BACK)]
    key = Action(kind=ActionKind.BACK)
    w.update(feedback=Feedback(step=8, action=key, scene_before="board", scene_after="board", changed=False))
    s.check_termination(w, Feedback(step=8, action=key, scene_before="board", scene_after="board", changed=False))
    assert not s.can_run(w, GOAL)                           # two tries failed: off until progress


def test_leaving_ends_the_skill():
    s = LeaveScreenSkill(cap=1)
    w = _board(n=2)
    done = Feedback(step=3, action=Action(kind=ActionKind.TAP, target="back"), scene_before="board",
                    scene_after="room", changed=True)
    assert s.check_termination(w, done) == Termination.DONE


def test_status_tells_the_llm_router_how_close_the_limit_is():
    s = LeaveScreenSkill(cap=10)
    assert s.status(_board(n=3)) is None
    assert s.status(_board(n=7)) == "7 actions on this screen without a new screen or item (leave_screen leaves at 10)"


def test_looking_at_a_known_note_and_back_does_not_restart_the_count():
    """18 Dec: the agent opened the note on the table and closed it again; each return reset the count."""
    w = _board(n=10)
    for step, (before, after) in enumerate([("board", "note"), ("note", "board")] * 2, start=11):
        w.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.TAP, target="x"),
                                   scene_before=before, scene_after=after, changed=True))
        w.update(observation=Observation(step=step, scene_id=after, hotspots=[BACK]))
    # the first move to "note" was new (progress); the second round trip was not
    assert visit_actions(w) == 1
    _taps(w, 3, start=20)
    assert visit_actions(w) == 4
