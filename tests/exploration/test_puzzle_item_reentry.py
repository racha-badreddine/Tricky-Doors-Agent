"""An item-free puzzle is entered again for a new item that fits it, once (issue #139, run 190208: the ruby,
"colorful gemstone", was never brought back to the chest's sliding board)."""

from __future__ import annotations

import pytest
from explore_helpers import hs, tap

from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import InventoryItem, Observation
from tricky_doors.exploration.affinity import GENERIC_AFFINITY, affinity_match
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.scoring import explore_options, pair_score, untried
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.leave_puzzle_skill import LeavePuzzleSkill

GOAL = Goal(kind=GoalKind.EXPLORE)
BACK = hs("back", "ui", "back")
RECESS = hs("hole", label="round recess")


def look(w, scene, *spots, items=None, puzzle=None, step=0):
    """``items``: id -> name."""
    w.update(observation=Observation(
        step=step, scene_id=scene, hotspots=list(spots), puzzle_kind=puzzle,
        inventory=[InventoryItem(id=i, xy=(0, 0), label=n) for i, n in (items or {}).items()]))


def visited(entrance="wooden chest", on_board=(RECESS,), items=None, step=0, w=None):
    """In the room again after one visit of the sliding board behind ``entrance``."""
    w = w or WorldModel()
    chest = hs("chest", label=entrance)
    look(w, "room", chest, items=items, step=step)
    tap(w, step + 1, "chest", "room", "board")
    look(w, "board", *on_board, BACK, items=items, puzzle="sliding_block", step=step + 1)
    tap(w, step + 2, "back", "board", "room")
    look(w, "room", chest, items=items, step=step + 2)
    return w, chest


def reopened(w):
    return [h.id for h in untried(w, "room", explore_options())] == ["chest"]


@pytest.mark.parametrize("name", ["colorful gemstone", "red stone", "ruby", "gem"])
def test_gem_names_fit_a_recess(name):
    assert affinity_match(name, RECESS, GENERIC_AFFINITY)


@pytest.mark.parametrize(("entrance", "on_board", "item", "again"), [
    ("wooden chest", (RECESS,), "colorful gemstone", True),          # fits an object on the board's screen
    ("chest with round recess", (), "colorful gemstone", True),      # fits the entrance's name
    ("wooden chest", (RECESS,), "broom", False),
    ("wooden chest", (), "colorful gemstone", True),                 # a gem fits a chest
    ("wooden box", (), "colorful gemstone", False),                  # nothing seen that it fits
])
def test_a_new_item_that_fits_reopens_the_entrance(entrance, on_board, item, again):
    w, chest = visited(entrance, on_board)
    assert not reopened(w)
    look(w, "room", chest, items={"item_1": item}, step=3)
    assert reopened(w) is again


def test_an_item_carried_in_the_last_visit_does_not_count():
    w, _ = visited(items={"item_1": "ruby"})
    assert not reopened(w)


def test_only_once_per_item():
    w, chest = visited()
    ruby = {"item_1": "ruby"}
    look(w, "room", chest, items=ruby, step=3)
    assert reopened(w)
    visited(items=ruby, step=4, w=w)
    assert not reopened(w)
    look(w, "room", chest, items={**ruby, "item_2": "blue gem"}, step=8)
    assert reopened(w)                                                # another item: once more


def in_the_puzzle(items):
    w, chest = visited()
    look(w, "room", chest, items=items, step=3)
    tap(w, 4, "chest", "room", "board")
    look(w, "board", RECESS, BACK, items=items, puzzle="sliding_block", step=4)
    return w


@pytest.mark.parametrize("skill", [LeavePuzzleSkill(), ExploreSkill()], ids=["leave_puzzle", "explore"])
def test_the_item_is_used_before_the_puzzle_is_left(skill):
    """The router offers only these two skills while the board is open."""
    w = in_the_puzzle({"item_1": "ruby"})
    (a,) = skill.propose(w, GOAL).actions
    assert (a.kind, a.item, a.target) == (ActionKind.USE_ITEM, "item_1", "hole")
    tap(w, 5, "hole", "board", item="item_1")                         # nothing happens
    (b,) = skill.propose(w, GOAL).actions
    assert (b.kind, b.target) == (ActionKind.TAP, "back")


def test_without_a_fitting_item_the_puzzle_is_left_at_once():
    (a,) = LeavePuzzleSkill().propose(in_the_puzzle({"item_1": "broom"}), GOAL).actions
    assert (a.kind, a.target) == (ActionKind.TAP, "back")


# ---------------------------------------------------------------------- the item used on the entrance itself
def with_item(name, entrance="wooden chest", puzzle="sliding_block"):
    w = WorldModel()
    chest = hs("chest", label=entrance)
    look(w, "room", chest)
    tap(w, 1, "chest", "room", "board")
    look(w, "board", BACK, puzzle=puzzle, step=1)                     # run 190208: only HUD on the board
    tap(w, 2, "back", "board", "room")
    look(w, "room", chest, items={"item_1": name}, step=2)
    return w, chest


@pytest.mark.parametrize(("name", "entrance", "score"), [
    ("colorful gemstone", "wooden chest", 1.0), ("ruby", "stone table", 1.0),      # fits "chest" / "puzzle"
    ("broom", "wooden chest", 0.0),
])
def test_a_fitting_item_may_be_used_on_the_way_into_an_unsolvable_puzzle(name, entrance, score):
    w, chest = with_item(name, entrance)
    assert pair_score(w, "room", "item_1", chest) == score
    assert [c.target_id for c in candidate_pairs(w) if c.fits] == (["chest"] if score else [])


def test_an_entrance_to_an_ordinary_closeup_stays_at_zero():
    w, chest = with_item("ruby", puzzle=None)
    assert pair_score(w, "room", "item_1", chest) == 0.0


def test_the_entrance_takes_each_item_once():
    """The use only opens the board again (memory takes that for an unlock): another gem stays free."""
    w, chest = with_item("ruby")
    tap(w, 3, "chest", "room", "board", item="item_1")
    look(w, "board", BACK, items={"item_1": "ruby"}, puzzle="sliding_block", step=3)
    tap(w, 4, "back", "board", "room")
    look(w, "room", chest, items={"item_1": "ruby", "item_2": "blue gem"}, step=4)
    assert pair_score(w, "room", "item_1", chest) == 0.0
    assert pair_score(w, "room", "item_2", chest) == 1.0
