"""Visit every close-up once before going deep (issue #114, 18 Dec phone run): exploration/breadth.py."""

from __future__ import annotations

import pytest
from explore_helpers import hs, see, tap

from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.exploration.breadth import breadth_leave_target, excursion, is_room
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.scoring import explore_options
from tricky_doors.memory.world_model import WorldModel

GOAL = Goal(kind=GoalKind.EXPLORE)


def opts(**over):
    """Tap-limit mode unless told otherwise (the depth mode, the default, has its own tests below)."""
    return explore_options({"breadth_mode": "taps", **over})


def room_spots():
    return [hs("table", label="table"), hs("fireplace", label="fireplace"), hs("cabinet", label="cabinet")]


def closeup_spots(prefix, n=4, deeper=None):
    spots = [hs(f"{prefix}{i}", label=f"{prefix} {i}") for i in range(n)]
    if deeper:
        spots[0] = hs(f"{prefix}0", label=f"{prefix} 0")
    return [*spots, hs(f"back_{prefix}", kind="ui", label="back")]


class Run:
    """Builds a world: the room, then taps that move through close-ups."""

    def __init__(self):
        self.w = WorldModel()
        self.step = 0
        self.scenes = {"room": room_spots()}
        see(self.w, "room", *self.scenes["room"])

    def add(self, scene, spots):
        self.scenes[scene] = spots

    def go(self, target, before, after):
        """Tap ``target`` in ``before`` and arrive in ``after``."""
        self.step += 1
        tap(self.w, self.step, target, before, after)
        see(self.w, after, *self.scenes[after], step=self.step)

    def tap(self, target, scene, **kw):
        self.step += 1
        tap(self.w, self.step, target, scene, **kw)
        see(self.w, scene, *self.scenes[scene], step=self.step)


@pytest.fixture
def run():
    r = Run()
    r.add("desk", closeup_spots("d"))
    r.add("chest", closeup_spots("c"))
    r.go("table", "room", "desk")
    return r


def test_room_and_closeup_are_told_apart():
    r = Run()
    r.add("desk", closeup_spots("d"))
    assert is_room(r.w, "room") and not is_room(r.w, "desk") and not is_room(r.w, "nowhere")


def test_new_closeup_is_left_after_the_limit_while_the_room_has_untried_objects(run):
    for i in range(2):
        run.tap(f"d{i}", "desk")
        assert breadth_leave_target(run.w, opts()) is None
    run.tap("d2", "desk")
    back = breadth_leave_target(run.w, opts())
    assert back is not None and back.id == "back_d"
    p = ExploreSkill(breadth_mode="taps").propose(run.w, GOAL)
    assert (p.actions[0].kind, p.actions[0].target) == (ActionKind.TAP, "back_d")
    assert "the room has untried objects" in p.rationale


def test_limit_is_an_option_and_the_flag_turns_it_off(run):
    for i in range(3):
        run.tap(f"d{i}", "desk")
    assert breadth_leave_target(run.w, opts(breadth_closeup_taps=4)) is None
    assert breadth_leave_target(run.w, opts(breadth_closeup_taps=2)).id == "back_d"
    assert breadth_leave_target(run.w, opts(room_breadth_first=False)) is None
    assert breadth_leave_target(run.w, opts(breadth_closeup_taps=0)) is None
    assert ExploreSkill(breadth_mode="taps", room_breadth_first=False).propose(run.w, GOAL).actions[0].target == "d3"


def test_limit_is_lifted_once_every_object_of_the_room_was_tapped():
    r = Run()
    r.add("desk", closeup_spots("d"))
    r.tap("cabinet", "room")
    r.go("fireplace", "room", "desk")
    r.go("back_d", "desk", "room")
    r.go("table", "room", "desk")                   # fireplace, cabinet and table were tapped: nothing left
    for i in range(4):
        r.tap(f"d{i}", "desk")
    assert breadth_leave_target(r.w, opts()) is None


def test_second_visit_of_a_closeup_is_not_limited(run):
    for i in range(3):
        run.tap(f"d{i}", "desk")
    run.go("back_d", "desk", "room")
    run.go("table", "room", "desk")                  # a second visit
    for i in range(3, 4):
        run.tap(f"d{i}", "desk")
    assert breadth_leave_target(run.w, opts()) is None


def test_a_deep_chain_counts_as_one_excursion_and_stays_capped_on_the_way_back(run):
    run.go("d0", "desk", "chest")                   # 1 tap in the desk, moved on
    run.tap("c0", "chest")                          # 2
    assert breadth_leave_target(run.w, opts()) is None
    run.tap("c1", "chest")                          # 3
    assert breadth_leave_target(run.w, opts()).id == "back_c"
    run.go("back_c", "chest", "desk")
    assert breadth_leave_target(run.w, opts()).id == "back_d"      # the desk is not entered again
    run.go("back_d", "desk", "room")
    assert breadth_leave_target(run.w, opts()) is None                # back in the room
    assert excursion(run.w)[0] == "room"


def test_the_room_itself_and_a_start_inside_a_closeup_are_never_capped():
    r = Run()
    for _ in range(6):
        r.tap("cabinet", "room")
    assert breadth_leave_target(r.w, opts()) is None
    w = WorldModel()
    see(w, "desk", *closeup_spots("d"))
    for i in range(4):
        tap(w, i + 1, f"d{i}", "desk")
        see(w, "desk", *closeup_spots("d"), step=i + 1)
    assert breadth_leave_target(w, opts()) is None            # no room visited before: nothing to go back to


def test_a_gained_item_keeps_the_excursion_going(run):
    run.tap("d0", "desk")
    run.step += 1
    tap(run.w, run.step, "d1", "desk", changed=True, gained=["key"])
    see(run.w, "desk", *run.scenes["desk"], step=run.step)
    run.tap("d2", "desk")
    run.tap("d3", "desk")
    assert breadth_leave_target(run.w, opts()) is None


@pytest.mark.parametrize("revealed", [False, True])
def test_a_revealed_object_is_tried_first(revealed):
    r = Run()
    drawer = hs("drawer", label="drawer", bbox=(100, 100, 600, 600))
    far = [hs(f"f{i}", label=f"far {i}", bbox=(1000 + 100 * i, 800, 1050 + 100 * i, 850)) for i in range(2)]
    new = [hs("latch", label="small latch", bbox=(200, 200, 260, 260))] if revealed else []
    r.add("desk", [drawer, *far, *new, hs("back_d", kind="ui", label="back", bbox=(2098, 939, 2235, 1070))])
    r.go("table", "room", "desk")
    r.tap("f0", "desk")
    r.tap("f1", "desk")
    r.tap("drawer", "desk", changed=True)                  # the drawer opened: what lies in it is novel
    assert (breadth_leave_target(r.w, opts()) is None) == revealed


def test_pickup_retries_do_not_use_up_the_limit():
    r = Run()
    r.add("desk", [hs("key", label="key"), *closeup_spots("d", 3)])
    r.go("table", "room", "desk")
    for _ in range(3):
        r.tap("key", "desk")                              # a pickup tapped three times (centre + 2 retries)
    assert breadth_leave_target(r.w, opts()) is None
    r.tap("d0", "desk")
    r.tap("d1", "desk")
    assert breadth_leave_target(r.w, opts()).id == "back_d"


def test_a_puzzle_screen_is_not_capped(run):
    for i in range(3):
        run.tap(f"d{i}", "desk")
    run.w.update(observation=_with_puzzle(run))
    assert breadth_leave_target(run.w, opts()) is None


def _with_puzzle(run):
    from tricky_doors.contracts.observation import Observation
    return Observation(step=50, scene_id="desk", hotspots=run.scenes["desk"], puzzle_kind="queens")


# --- depth mode (the default): no limit in a close-up entered from the room, back from a deeper one
def depth(**over):
    return explore_options({"breadth_mode": "depth", **over})


def test_depth_mode_has_no_tap_limit_in_the_first_level_closeup(run):
    for i in range(4):
        run.tap(f"d{i}", "desk")
    assert breadth_leave_target(run.w, depth()) is None
    assert explore_options()["breadth_mode"] == "depth"


def test_depth_mode_leaves_a_second_level_closeup_at_once_and_walks_back(run):
    run.go("d0", "desk", "chest")                       # one level down, entered from the desk
    assert breadth_leave_target(run.w, depth()).id == "back_c"
    run.go("back_c", "chest", "desk")
    assert breadth_leave_target(run.w, depth()).id == "back_d"    # an aborted descent goes on up to the room
    run.go("back_d", "desk", "room")
    assert breadth_leave_target(run.w, depth()) is None
    assert breadth_leave_target(run.w, depth(room_breadth_first=False)) is None


def test_depth_mode_lifts_the_limit_when_the_room_is_done_and_on_a_second_visit():
    r = Run()
    r.add("desk", closeup_spots("d"))
    r.add("chest", closeup_spots("c"))
    r.tap("cabinet", "room")
    r.go("fireplace", "room", "desk")
    r.go("back_d", "desk", "room")
    r.go("table", "room", "desk")                       # fireplace, cabinet, table: nothing untried in the room
    r.go("d0", "desk", "chest")
    assert breadth_leave_target(r.w, depth()) is None
