"""Room objects that show behind a close-up are not its candidates (issue #127, 20 Dec emulator run)."""

from __future__ import annotations

from pathlib import Path

import pytest
from explore_helpers import see, tap

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot
from tricky_doors.exploration.background import background_ids, is_room, room_entered_from
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.hud import is_back
from tricky_doors.exploration.scoring import candidates, explore_options, untried
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.replay import load_observation

RUN = Path(__file__).parents[1] / "fixtures" / "real_runs" / "live_phone_b2-20261220-134013"
GOAL = Goal(kind=GoalKind.EXPLORE)
OPTS = explore_options()


def box(id_, bbox, label, kind="unknown"):
    return Hotspot(id=id_, bbox=bbox, kind=kind, label=label)


BACK = box("back", (2100, 942, 2229, 1068), "back", "ui")
CHEST = (1684, 531, 2165, 886)


def room_world(closeup_spots, entry="mask"):
    w = WorldModel()
    see(w, "room", box("chest", CHEST, "wooden chest"), box("mask", (1965, 126, 2128, 397), "mask"),
        box("table", (486, 356, 965, 656), "table"))
    tap(w, 1, entry, "room", "mask_closeup")
    see(w, "mask_closeup", *closeup_spots, BACK, step=1)
    return w


def ids(spots):
    return {h.id for h in spots}


def test_a_room_box_behind_the_closeup_is_not_a_candidate():
    w = room_world([box("gold", (718, 72, 1638, 775), "golden mask"), box("chest2", (1684, 531, 2170, 886), "wooden chest")])
    assert background_ids(w, "mask_closeup", OPTS) == {"chest2"}
    assert ids(candidates(w, "mask_closeup", OPTS)) == {"gold", "back"}
    assert ids(untried(w, "mask_closeup", OPTS)) == {"gold", "back"}
    assert ExploreSkill().propose(w, GOAL).actions[0].target == "gold"


def test_label_words_lower_the_overlap_needed():
    shifted = (1750, 560, 2230, 900)                                     # IoU with the room's chest about 0.6
    w = room_world([box("c", shifted, "small wooden chest")])
    assert background_ids(w, "mask_closeup", OPTS) == {"c"}
    w = room_world([box("c", shifted, "treasure")])                      # no shared word: not sure enough
    assert background_ids(w, "mask_closeup", OPTS) == set()


def test_a_different_object_at_the_same_place_is_background_only_when_nearly_identical():
    w = room_world([box("c", CHEST, "treasure")])
    assert background_ids(w, "mask_closeup", OPTS) == {"c"}              # same place, same size: still the chest
    w = room_world([box("c", (1700, 540, 2000, 700), "treasure")])
    assert background_ids(w, "mask_closeup", OPTS) == set()


def test_unnamed_boxes_are_never_matched_by_place_alone():
    w = room_world([box("c", CHEST, None)])
    assert background_ids(w, "mask_closeup", OPTS) == set()


def test_the_object_tapped_to_get_in_is_not_background():
    w = room_world([box("zoom", (1965, 126, 2128, 397), "mask")], entry="mask")
    assert background_ids(w, "mask_closeup", OPTS) == set()
    w = room_world([box("zoom", (1965, 126, 2128, 397), "mask")], entry="table")
    assert background_ids(w, "mask_closeup", OPTS) == {"zoom"}


def test_only_a_closeup_entered_from_a_room_is_affected():
    w = room_world([box("c", CHEST, "wooden chest")])
    assert is_room(w, "room") and not is_room(w, "mask_closeup")
    assert room_entered_from(w, "mask_closeup") == ("room", "mask")
    assert background_ids(w, "room", OPTS) == set()                       # the room itself
    deeper = room_world([box("c", CHEST, "wooden chest")])
    see(deeper, "second", box("chest3", CHEST, "wooden chest"), BACK)
    tap(deeper, 2, "c", "mask_closeup", "second")
    assert room_entered_from(deeper, "second") is None
    assert background_ids(deeper, "second", OPTS) == set()
    assert background_ids(WorldModel(), "nowhere", OPTS) == set()


def test_the_option_turns_it_off():
    w = room_world([box("c", CHEST, "wooden chest")])
    assert background_ids(w, "mask_closeup", explore_options({"background_objects": False})) == set()


# --- real frames of the 20 Dec run -----------------------------------------------------------------------
def real_world(room_ref, entry_suffix, closeup_ref):
    w = WorldModel()
    room = load_observation(RUN, room_ref)
    w.update(observation=room)
    entry = next(h.id for h in room.hotspots if h.id.endswith(entry_suffix))
    closeup = load_observation(RUN, closeup_ref)
    tap(w, room.step, entry, room.scene_id, closeup.scene_id)
    w.update(observation=closeup)
    return w, closeup


def labels(w, scene, spots):
    return {h.label for h in spots if not is_back(h) and h.kind != "ui"}


def test_real_mask_closeup_0007_offers_the_golden_mask_not_the_chest():
    w, closeup = real_world("obs_0021", "4b246a05", "obs_0022")
    assert closeup.scene_id.endswith("_0007")
    assert {h.label for h in closeup.hotspots if h.label == "wooden chest"}            # perception does list it
    assert labels(w, closeup.scene_id, candidates(w, closeup.scene_id, OPTS)) == {"golden mask"}
    assert ExploreSkill().propose(w, GOAL).actions[0].target.endswith("a5fcc4a2")


@pytest.mark.parametrize("ref", ["obs_0012"])
def test_real_lock_closeup_0006_keeps_only_its_own_objects(ref):
    w, closeup = real_world("obs_0009", "4c76d0a5", ref)
    assert closeup.scene_id.endswith("_0006")
    behind = {h.label for h in closeup.hotspots if h.label in {"wooden chest", "wooden cabinet", "wooden shelf"}}
    assert behind == {"wooden chest", "wooden cabinet", "wooden shelf"}
    assert labels(w, closeup.scene_id, candidates(w, closeup.scene_id, OPTS)) == {"metal lock plate", "wooden door"}
