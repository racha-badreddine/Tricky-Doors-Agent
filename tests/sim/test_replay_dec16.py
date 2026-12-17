"""Regressions from the 16 Dec phone run ``eval_phone_b1-20261216-155853`` (issue #105)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.exploration.exits import exit_likelihood, likely_exit
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.hud import is_back
from tricky_doors.exploration.puzzle_screen import unrecognized_puzzle
from tricky_doors.exploration.scoring import candidates, object_groups, same_boxes, untried
from tricky_doors.exploration.sweep import sweep_cells
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.replay import load_observation, replay_run

RUN = Path(__file__).parents[1] / "fixtures" / "real_runs" / "eval_phone_b1-20261216-155853"
GOAL = Goal(kind=GoalKind.EXPLORE)
BLOCKS = [(803, 301, 950, 724), (1390, 301, 1537, 724), (1682, 301, 1829, 724)]


def look(ref: str, world: WorldModel | None = None):
    world = world or WorldModel()
    obs = load_observation(RUN, ref)
    world.update(observation=obs)
    return world, obs.scene_id


def tap(world: WorldModel, step: int, target: str, scene: str) -> None:
    world.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.TAP, target=target),
                                   scene_before=scene, scene_after=scene, changed=False))


def objects(world: WorldModel, scene: str, opts) -> list:
    return [h for h in candidates(world, scene, opts) if not is_back(h) and h.kind != "ui"]


@pytest.mark.parametrize(("ref", "boxes", "groups"), [
    ("obs_0001", 13, 7), ("obs_0005", 15, 9), ("obs_0006", 16, 15), ("obs_0009", 11, 7),
    ("obs_0015", 7, 7), ("obs_0016", 19, 17),
])
def test_boxes_become_objects(ref, boxes, groups):
    world, scene = look(ref)
    opts = ExploreSkill().opts
    found = [g for g in object_groups(world, scene, opts) if not is_back(g[0]) and g[0].kind != "ui"]
    assert (sum(len(g) for g in found), len(found)) == (boxes, groups)


def test_the_blocks_of_the_board_stay_apart():
    world, scene = look("obs_0016")
    opts = ExploreSkill().opts
    reps = []
    for box in BLOCKS:
        spot = next(h for h in world.hotspots(scene) if tuple(h.bbox) == box)
        reps.append(same_boxes(world, scene, spot, opts)[0].id)
    assert len(set(reps)) == len(BLOCKS)


def test_explore_never_taps_a_second_box_of_a_tapped_object():
    """Every tap changes nothing, so explore walks the table close-up until it leaves."""
    world, scene = look("obs_0001")
    skill = ExploreSkill(unproductive_taps=0)             # no early exit: visit every object
    groups = object_groups(world, scene, skill.opts)
    want = len(objects(world, scene, skill.opts))
    hit: list[int] = []
    for step in range(1, want + 1):
        target = skill.propose(world, GOAL).actions[0].target
        hit.append(next(i for i, g in enumerate(groups) if any(m.id == target for m in g)))
        tap(world, step, target, scene)
    assert len(set(hit)) == want == 7
    assert [h for h in untried(world, scene, skill.opts) if not is_back(h)] == []


def test_the_next_frame_brings_back_almost_nothing():
    """The same table seen later, under other labels. One box looks new (known limit of issue #105):
    a detail nested in the book. The narrow box of the bottle ("small cauldron", 1529,28,1649,187) is
    tried by place: the tap on its full box ("jar", 1529,28,1696,186) landed in it and changed nothing."""
    world, scene = look("obs_0001")
    opts = ExploreSkill().opts
    tapped = objects(world, scene, opts)
    for step, h in enumerate(tapped, 1):
        tap(world, step, h.id, scene)
    look("obs_0005", world)
    again = {tuple(h.bbox) for h in untried(world, scene, opts) if not is_back(h)}
    assert again == {(1365, 284, 1525, 428)}
    assert len(objects(world, scene, opts)) == 9


def test_the_barrel_is_a_likely_exit():
    world, scene = look("obs_0007")
    barrel = next(h for h in world.hotspots(scene) if h.label == "wooden barrel")
    assert likely_exit(world, scene, barrel)


def test_small_things_on_the_table_are_not_exits():
    world, scene = look("obs_0001")
    spots = objects(world, scene, ExploreSkill().opts)
    assert spots and all(exit_likelihood(world, scene, h) == 0.0 for h in spots)


def test_the_replay_changes_only_where_a_second_box_was_tapped(cfg_path):
    rr = replay_run(RUN, cfg_path())
    assert len(rr.steps) == 84 and not rr.skipped
    boxes = {s.step: next((tuple(h.bbox) for h in s.hotspots if h.id == s.proposal_target), None) for s in rr.steps}
    # steps 2 and 3: the phone tapped other boxes of objects it had tapped already
    assert boxes[2] == boxes[3] == (577, 31, 820, 281)
    assert rr.same_count == 9


# ---------------------------------------------------------------- the unrecognised board (issue #107)
@pytest.mark.parametrize("ref", [f"obs_{i:04d}" for i in range(8, 18)])
def test_every_frame_of_the_board_is_an_unrecognized_puzzle(ref):
    world, scene = look(ref)
    assert unrecognized_puzzle(world, scene)
    assert sweep_cells(world, scene) == []


@pytest.mark.parametrize("ref", ["obs_0001", "obs_0006", "obs_0007"])      # table, room, barrel
def test_other_screens_are_not(ref):
    world, scene = look(ref)
    assert not unrecognized_puzzle(world, scene)


@pytest.mark.parametrize("ref", ["obs_0008", "obs_0003"])                   # barrel, table
def test_frames_of_the_15_dec_run_are_not(ref):
    """obs_0003 is a table with a visible key; perception calls its book stand a "wooden puzzle piece"."""
    world = WorldModel()
    obs = load_observation(RUN.parent / "colab_perception-20261215-164855", ref)
    world.update(observation=obs)
    assert not unrecognized_puzzle(world, obs.scene_id)

