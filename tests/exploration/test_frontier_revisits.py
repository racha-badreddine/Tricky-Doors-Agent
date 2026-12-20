"""Frontier and revisits (issue #127, 20 Dec emulator run): a) tried scenes are not a frontier, b) item-free
puzzles are not re-entered after every new item, c) a way in that perception lost is tapped by its last box."""

from __future__ import annotations

from pathlib import Path

import pytest
from explore_helpers import hs, tap

import tricky_doors.exploration.spatial as spatial
from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import InventoryItem, Observation
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.frontier import frontier_scenes, worth_a_visit
from tricky_doors.exploration.navigation import first_hop, hop_step
from tricky_doors.exploration.scoring import explore_options, untried
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.replay import replay_run

GOAL = Goal(kind=GoalKind.EXPLORE)
OPTS = explore_options()
BACK = hs("back", "ui", "back")


def look(w, scene, *spots, items=(), puzzle=None, step=0):
    w.update(observation=Observation(
        step=step, scene_id=scene, hotspots=list(spots), puzzle_kind=puzzle,
        inventory=[InventoryItem(id=i, xy=(0, 0)) for i in items]))


# ------------------------------------------------------------------------- a) tried scenes are not a frontier
def two_scenes(items=()):
    w = WorldModel()
    look(w, "room", hs("desk", label="desk"), hs("shelf", label="shelf"), items=items)
    tap(w, 1, "desk", "room", "closeup")
    look(w, "closeup", hs("pen", label="pen"), BACK, items=items, step=1)
    tap(w, 2, "pen", "closeup", "room")                                   # left by another way: back stays untried
    tap(w, 4, "shelf", "room")
    look(w, "room", hs("desk", label="desk"), hs("shelf", label="shelf"), items=items, step=4)
    return w


def test_a_scene_whose_only_untried_control_is_back_is_not_a_frontier():
    w = two_scenes()
    assert [h.id for h in untried(w, "closeup", OPTS)] == ["back"]       # explore would still tap it in there
    assert worth_a_visit(w, "closeup", OPTS) == []
    assert "closeup" not in frontier_scenes(w, OPTS)


def test_a_scene_with_a_never_tapped_object_is_a_frontier():
    w = two_scenes()
    look(w, "closeup", hs("pen", label="pen"), hs("ink", label="ink"), BACK, step=5)
    look(w, "room", hs("desk", label="desk"), hs("shelf", label="shelf"), step=6)
    assert frontier_scenes(w, OPTS) == ["closeup"]


def test_an_object_tapped_once_with_a_change_comes_back_only_with_a_new_item():
    w = WorldModel()
    look(w, "room", hs("desk", label="desk"))
    tap(w, 1, "desk", "room", "closeup")
    look(w, "closeup", hs("drawer", label="drawer"), BACK, step=1)
    tap(w, 2, "drawer", "closeup", changed=True)                          # changed once: retry_changed_once
    tap(w, 3, "back", "closeup", "room")
    look(w, "room", hs("desk", label="desk"), step=3)
    assert [h.id for h in untried(w, "closeup", OPTS) if h.id != "back"] == ["drawer"]
    assert worth_a_visit(w, "closeup", OPTS) == []                        # same inventory as at its last tap
    look(w, "room", hs("desk", label="desk"), items=["key"], step=4)       # a new item arrives
    assert [h.id for h in worth_a_visit(w, "closeup", OPTS)] == ["drawer"]
    assert frontier_scenes(w, OPTS) == ["closeup"]


# ---------------------------------------------------------- b) puzzles that take no items are entered once
def puzzle_room(kind, items=()):
    w = WorldModel()
    look(w, "room", hs("board_door", label="board"), items=())
    tap(w, 1, "board_door", "room", "board_screen")
    look(w, "board_screen", BACK, puzzle=kind, step=1)
    tap(w, 2, "back", "board_screen", "room")
    look(w, "room", hs("board_door", label="board"), items=items, step=2)
    return w


@pytest.mark.parametrize("kind", ["sliding_block", "sliding", "queens"])
def test_an_item_free_puzzle_is_not_entered_again_after_a_new_item(kind):
    w = puzzle_room(kind)
    assert untried(w, "room", OPTS) == []
    w = puzzle_room(kind, items=["key"])
    assert untried(w, "room", OPTS) == []                                 # the inventory changed: still no
    assert untried(w, "room", explore_options({"puzzle_no_item_kinds": []})) != []   # (the old behaviour)


def test_the_first_entry_and_other_kinds_are_unchanged():
    w = WorldModel()
    look(w, "room", hs("board_door", label="board"))
    assert [h.id for h in untried(w, "room", OPTS)] == ["board_door"]     # never entered
    w = puzzle_room("keypad", items=["key"])
    assert [h.id for h in untried(w, "room", OPTS)] == ["board_door"]     # keypad: a new item may matter


# ----------------------------------------------- c) a way in that perception lost is tapped by its last box
def lost_way():
    """room -(desk)-> closeup (a never tapped object); back in the room the desk box is no longer reported."""
    w = WorldModel()
    look(w, "room", hs("desk", label="desk", bbox=(560, 560, 1000, 880)), hs("shelf", label="shelf"))
    tap(w, 1, "desk", "room", "closeup")
    look(w, "closeup", hs("pen", label="pen"), hs("ink", label="ink"), BACK, step=1)
    tap(w, 2, "back", "closeup", "room")
    tap(w, 3, "shelf", "room")
    look(w, "room", hs("shelf", label="shelf"), step=3)
    return w


def test_a_hidden_first_step_is_tapped_at_the_centre_of_its_last_box():
    w = lost_way()
    assert first_hop(w, "room", "closeup") is None                        # the old answer: no way
    assert hop_step(w, "room", "closeup", allow_hidden=True) == ("desk", (780, 720))
    assert frontier_scenes(w, OPTS) == ["closeup"]
    a = ExploreSkill().propose(w, GOAL).actions[0]
    assert (a.kind, a.target, a.xy) == (ActionKind.TAP, "desk", (780, 720))


def test_a_scene_with_no_known_place_to_tap_leaves_the_frontier():
    w = lost_way()
    w.state.scenes["room"].boxes.pop("desk", None)                        # nothing known about where it was
    spatial._SEEN.get(w, {}).get("room", {}).pop("desk", None)
    assert hop_step(w, "room", "closeup", allow_hidden=True) is None
    assert frontier_scenes(w, OPTS) == []


def test_a_coordinate_tap_that_opened_a_scene_is_repeated_at_its_point():
    w = WorldModel()
    look(w, "room", hs("shelf", label="shelf"))
    from tricky_doors.contracts.actions import Action
    from tricky_doors.contracts.feedback import Feedback
    w.update(feedback=Feedback(step=1, action=Action(kind=ActionKind.TAP, xy=(1300, 400)), scene_before="room",
                               scene_after="closeup", changed=True))
    look(w, "closeup", hs("pen", label="pen"), BACK, step=1)
    tap(w, 2, "back", "closeup", "room")
    tap(w, 3, "shelf", "room")
    look(w, "room", hs("shelf", label="shelf"), step=3)
    assert hop_step(w, "room", "closeup") is None                         # a sweep cell is never "a door by id"
    assert hop_step(w, "room", "closeup", allow_hidden=True) == (None, (1300, 400))
    a = ExploreSkill().propose(w, GOAL).actions[0]
    assert (a.kind, a.target, a.xy) == (ActionKind.TAP, None, (1300, 400))


def blind_tap(w, step, after="room"):
    from tricky_doors.contracts.actions import Action
    from tricky_doors.contracts.feedback import Feedback
    w.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.TAP, target="desk", xy=(780, 720)),
                               scene_before="room", scene_after=after, changed=after != "room"))


def test_a_blind_tap_that_changed_nothing_is_not_repeated_until_an_item_comes():
    w = lost_way()
    assert hop_step(w, "room", "closeup", allow_hidden=True) == ("desk", (780, 720))
    blind_tap(w, 4)                                                       # no_change
    assert hop_step(w, "room", "closeup", allow_hidden=True) is None
    assert frontier_scenes(w, OPTS) == []                                 # no other way: the scene leaves the list
    a = ExploreSkill().propose(w, GOAL).actions[0]
    assert (a.kind, a.xy) != (ActionKind.TAP, (780, 720))
    look(w, "room", hs("shelf", label="shelf"), items=["key"], step=5)    # the inventory changed: one more try
    assert hop_step(w, "room", "closeup", allow_hidden=True) == ("desk", (780, 720))


def test_a_blind_tap_that_lands_in_another_scene_is_not_repeated():
    w = lost_way()
    blind_tap(w, 4, after="elsewhere")
    assert hop_step(w, "room", "closeup", allow_hidden=True) is None


def test_a_blind_tap_that_worked_may_be_used_again():
    w = lost_way()
    blind_tap(w, 4, after="closeup")
    look(w, "room", hs("shelf", label="shelf"), step=5)
    assert hop_step(w, "room", "closeup", allow_hidden=True) == ("desk", (780, 720))


# ------------------------------------------------------------------------------ real frames, 20 Dec run
RUN = Path(__file__).parents[1] / "fixtures" / "real_runs" / "live_phone_b2-20261220-134013"
LIVE = Path(__file__).parents[2] / "configs" / "live_phone_b2.yaml"


@pytest.fixture(scope="module")
def replay():
    return {s.step: s for s in replay_run(RUN, LIVE).steps}


def test_real_run_closeups_offer_their_own_objects_first(replay):
    assert replay[17].proposal_label != "wooden chest"              # 0006: the lock close-up, chest behind it
    assert replay[31].proposal_label == "golden mask"               # 0007
    assert replay[36].proposal_label != "wooden chest"


def test_real_run_item_free_puzzle_is_not_entered_again(replay):
    for step in (50, 66, 110):                                      # the phone tapped the chest to the sliding board
        assert replay[step].proposal_target != replay[step].phone_target or "frontier" in replay[step].rationale
        assert "untried hotspot" not in replay[step].rationale


def test_real_run_walks_to_the_mask_by_its_last_box(replay):
    hidden = [s for s in replay.values() if "not on screen: tapping its last place" in s.rationale]
    assert len(hidden) >= 10
    assert all(s.proposal_target and s.proposal_target.endswith("b84a6a05") or "frontier scene" in s.rationale
               for s in hidden)
    for step in (53, 55, 56, 68, 74):
        assert "not on screen" in replay[step].rationale or "frontier" in replay[step].rationale
