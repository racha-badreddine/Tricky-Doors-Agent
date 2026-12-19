"""Leave a screen after several taps without progress (issue #87)."""

from __future__ import annotations

import pytest
from explore_helpers import hs, see, tap

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.exploration.scoring import DEFAULTS, explore_options
from tricky_doors.exploration.unproductive import leave_target, left_unproductive, unproductive_taps
from tricky_doors.memory.world_model import WorldModel

GOAL = Goal(kind=GoalKind.EXPLORE)
OBJECTS = [f"obj{i}" for i in range(8)]
BACK = hs("back", "ui", label="back")


def opts(**kw):
    return explore_options(kw)


def closeup(n_taps: int, back: bool = True, objects=OBJECTS) -> WorldModel:
    """overview -(desk)-> closeup; ``n_taps`` plain taps there without effect."""
    w = WorldModel()
    see(w, "overview", hs("desk"), hs("plant"))
    tap(w, 1, "desk", "overview", after="closeup")
    spots = [hs(o) for o in objects] + ([BACK] if back else [])
    see(w, "closeup", *spots, step=1)
    for i in range(n_taps):
        tap(w, 2 + i, objects[i], "closeup")
    return w


def back_out(w: WorldModel, step: int) -> None:
    tap(w, step, "back", "closeup", after="overview")
    see(w, "overview", hs("desk"), hs("plant"), step=step)


# ------------------------------------------------------------------ the counter
def test_defaults_and_config(cfg_path):
    from tricky_doors.core.config import load_config
    assert (DEFAULTS["unproductive_taps"], DEFAULTS["unproductive_changed_is_progress"],
            DEFAULTS["unproductive_wait_untried"], DEFAULTS["unproductive_grace"]) == (4, False, False, 2)
    explore = load_config(cfg_path()).skills["explore"]
    assert (explore["unproductive_taps"], explore["unproductive_changed_is_progress"],
            explore["unproductive_wait_untried"], explore["unproductive_grace"]) == (4, False, False, 2)


def test_counts_plain_taps_of_the_current_visit_only():
    w = closeup(3)
    assert unproductive_taps(w, "closeup", opts()) == 3
    assert unproductive_taps(w, "overview", opts()) == 0         # not where we are
    tap(w, 9, "obj3", "closeup", item="key")                      # item tries are investigate's
    assert unproductive_taps(w, "closeup", opts()) == 3


@pytest.mark.parametrize(("outcome", "resets"), [
    ({"gained": ["coin"]}, True),
    ({"after": "drawer_view"}, True),
    ({"changed": True}, False),
])
def test_progress_resets_the_count(outcome, resets):
    w = closeup(3)
    tap(w, 9, "obj3", "closeup", **outcome)
    if "after" in outcome:                                        # moved away and came back: a new visit
        tap(w, 10, "back", "drawer_view", after="closeup")
    tap(w, 11, "obj4", "closeup")
    assert unproductive_taps(w, "closeup", opts()) == (1 if resets else 5)


def test_changed_counts_as_progress_when_asked():
    w = closeup(3)
    tap(w, 9, "obj3", "closeup", changed=True)
    tap(w, 10, "obj4", "closeup")
    assert unproductive_taps(w, "closeup", opts(unproductive_changed_is_progress=True)) == 1


# ------------------------------------------------------------------ leaving
def test_leaves_via_back_after_n_taps_without_progress():
    assert leave_target(closeup(3), opts()) is None
    w = closeup(4)
    assert leave_target(w, opts()).id == "back"
    p = ExploreSkill().propose(w, GOAL)
    assert p.actions == [Action(kind=ActionKind.TAP, target="back")]
    assert "without progress" in p.rationale


def test_threshold_is_an_option_and_zero_turns_it_off():
    assert leave_target(closeup(3), opts(unproductive_taps=3)).id == "back"
    assert leave_target(closeup(6), opts(unproductive_taps=0)) is None
    assert ExploreSkill(unproductive_taps=0, room_breadth_first=False).propose(closeup(6), GOAL).actions[0].target == "obj6"


def test_no_back_control_no_back_key():
    """On a room overview the Android back key may open the quit menu: never send it."""
    w = closeup(6, back=False)
    assert leave_target(w, opts()) is None
    p = ExploreSkill().propose(w, GOAL)
    assert p.actions[0].kind == ActionKind.TAP and p.actions[0].target == "obj6"   # normal exploration


def test_revealed_object_is_tried_before_leaving():
    w = WorldModel()
    see(w, "overview", hs("desk"))
    tap(w, 1, "desk", "overview", after="closeup")
    drawer = hs("drawer", bbox=(100, 100, 500, 400))
    see(w, "closeup", drawer, *[hs(o) for o in OBJECTS[:5]], BACK, step=1)
    tap(w, 2, "drawer", "closeup", changed=True)                  # opens: not progress by default
    for i in range(3):
        tap(w, 3 + i, OBJECTS[i], "closeup")
    coin = hs("coin", bbox=(200, 200, 260, 260))                  # appeared inside the open drawer
    see(w, "closeup", drawer, coin, *[hs(o) for o in OBJECTS[:5]], BACK, step=6)
    assert unproductive_taps(w, "closeup", opts()) == 4
    assert leave_target(w, opts()) is None
    assert ExploreSkill().propose(w, GOAL).actions[0].target == "coin"


def test_last_never_tapped_object_is_tried_before_leaving():
    """One untapped object left: trying it costs as much as leaving, and it may be the way on."""
    w = closeup(4, objects=OBJECTS[:5])
    assert leave_target(w, opts()) is None
    tap(w, 9, "obj4", "closeup")
    assert leave_target(w, opts()).id == "back"                   # none left: leave


def test_wait_untried_leaves_only_after_every_detected_object():
    """For a sweep skill (M4): detected objects first, then the sweep, then the exit."""
    w = closeup(4)
    assert leave_target(w, opts(unproductive_wait_untried=True)) is None
    for i in range(4, 8):
        tap(w, 10 + i, OBJECTS[i], "closeup")
    assert leave_target(w, opts(unproductive_wait_untried=True)).id == "back"


# ------------------------------------------------------------------ grace (real-run finding)
def test_exceptions_hold_between_the_limit_and_limit_plus_grace_only():
    w = closeup(4, objects=OBJECTS[:5])                           # one never-tapped object left
    assert leave_target(w, opts()) is None
    w = closeup(5, objects=OBJECTS[:5] + ["extra"])               # still one never tapped: 5 < 4 + 2
    assert leave_target(w, opts()) is None
    w = closeup(6, objects=OBJECTS[:6] + ["extra"])               # 6 = 4 + 2: leave, the exception is ignored
    assert leave_target(w, opts()).id == "back"


def test_novel_exception_is_also_limited_by_the_grace():
    w = WorldModel()
    see(w, "overview", hs("desk"))
    tap(w, 1, "desk", "overview", after="closeup")
    drawer = hs("drawer", bbox=(100, 100, 500, 400))
    coin = hs("coin", bbox=(200, 200, 260, 260))
    objs = [hs(o) for o in OBJECTS[:5]]
    see(w, "closeup", drawer, coin, *objs, BACK, step=1)
    tap(w, 2, "drawer", "closeup", changed=True)
    for i in range(3):
        tap(w, 3 + i, OBJECTS[i], "closeup")
    assert unproductive_taps(w, "closeup", opts()) == 4
    assert leave_target(w, opts()) is None                        # the coin in the open drawer first
    tap(w, 7, "obj3", "closeup")
    assert leave_target(w, opts()) is None                        # 5 < 6
    tap(w, 8, "obj4", "closeup")
    assert leave_target(w, opts()).id == "back"                   # 6: the coin is never tapped, leave anyway


def test_grace_is_an_option_and_zero_means_the_old_exceptions_do_not_wait():
    w = closeup(4, objects=OBJECTS[:5])
    assert leave_target(w, opts(unproductive_grace=0)).id == "back"
    assert leave_target(w, opts(unproductive_grace=5)) is None
    assert leave_target(w, opts(unproductive_grace=-3)).id == "back"      # negative counts as 0


def test_grace_does_not_touch_wait_untried():
    w = closeup(6)                                                # 8 objects, 6 tapped, 2 left
    assert leave_target(w, opts()).id == "back"
    assert leave_target(w, opts(unproductive_wait_untried=True)) is None
    w = closeup(7)
    assert leave_target(w, opts(unproductive_wait_untried=True)) is None    # one left, still waits
    tap(w, 30, "obj7", "closeup")
    assert leave_target(w, opts(unproductive_wait_untried=True)).id == "back"


@pytest.mark.parametrize("novel", [False, True])
def test_a_closeup_with_new_boxes_in_every_frame_is_left_after_4_plus_2_taps(novel):
    """Real run: perception invents a new, never-tapped box in each frame, so an untried object is always there."""
    w = WorldModel()
    see(w, "overview", hs("desk"), hs("plant"))
    tap(w, 1, "desk", "overview", after="closeup")
    drawer = hs("drawer", bbox=(100, 100, 500, 400))
    skill = ExploreSkill()
    wasted = 0
    for step in range(2, 20):
        fresh = hs(f"fresh_{step}", bbox=(200, 200, 260, 260) if novel else None)
        spots = ([drawer, fresh] if novel else [fresh]) + [BACK]
        see(w, "closeup", *spots, step=step)
        if novel and step == 2:
            tap(w, step, "drawer", "closeup", changed=True)          # the drawer opened: everything in it is novel
            wasted += 1
            continue
        target = skill.propose(w, GOAL).actions[0].target
        if target == "back":
            break
        tap(w, step, target, "closeup")
        wasted += 1
    assert target == "back"
    assert wasted <= 4 + 2


# ------------------------------------------------------------------ frontier
def two_left_scenes() -> WorldModel:
    """closeup left after 4 empty taps; the overview still has the plant untried."""
    w = closeup(4)
    back_out(w, 7)
    return w


def test_left_scene_is_skipped_while_another_frontier_exists():
    w = two_left_scenes()
    assert left_unproductive(w, "closeup", opts())
    assert frontier_scenes(w) == ["overview"]
    assert set(frontier_scenes(w, {"unproductive_taps": 0})) == {"overview", "closeup"}   # rule off


def test_left_scene_comes_back_when_it_is_the_only_frontier():
    w = two_left_scenes()
    tap(w, 8, "plant", "overview")                                 # nothing: the overview is done
    tap(w, 9, "desk", "overview", after="closeup")
    tap(w, 10, "back", "closeup", after="overview")                # (re-entered and left at once)
    see(w, "overview", hs("desk"), hs("plant"), step=10)
    assert frontier_scenes(w) == ["closeup"]                       # soft: never locked out
    p = ExploreSkill().propose(w, GOAL)
    assert p.actions == [Action(kind=ActionKind.TAP, target="desk")]


def test_left_scene_comes_back_when_the_inventory_grows():
    w = two_left_scenes()
    see(w, "overview", hs("desk"), hs("plant"), hs("rug"), step=7)
    assert frontier_scenes(w) == ["overview"]
    tap(w, 8, "plant", "overview", gained=["key"])
    assert not left_unproductive(w, "closeup", opts())
    assert "closeup" in frontier_scenes(w)


def test_scene_left_with_progress_is_not_skipped():
    w = closeup(2)
    back_out(w, 7)
    assert not left_unproductive(w, "closeup", opts())
    assert set(frontier_scenes(w)) == {"overview", "closeup"}
