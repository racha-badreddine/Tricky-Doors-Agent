"""Exploration ignores boxes that cannot be objects: tiny and near-full-screen (exploration/boxes.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from explore_helpers import see, tap

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.exploration.boxes import BOX_DEFAULTS, non_objects, screen_estimate
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.exploration.navigation import first_hop
from tricky_doors.exploration.scoring import DEFAULTS, candidates, hotspot_score, untried
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.simulator import SCENARIO_DIR, SimDevice

GOAL = Goal(kind=GoalKind.EXPLORE)


def h(id_, bbox, kind="unknown", label=None, state=None):
    return Hotspot(id=id_, bbox=bbox, kind=kind, label=label, state=state)


# Live landscape screen, 2340x1080. HUD boxes follow Member 1's normalized windows on that screen.
MENU = h("hotspot_m", (164, 940, 304, 1069), "ui", "menu")
HINT = h("hotspot_h", (1848, 940, 1989, 1069), "ui", "hint")
BACK = h("hotspot_b", (2099, 940, 2235, 1069), "ui", "back")
PLUS = h("hotspot_p", (2249, 0, 2321, 73), "ui", "currency_plus")
HUD = [MENU, HINT, BACK, PLUS]
TINY_KEY = h("hotspot_t", (1200, 600, 1206, 613), "item", "small key", state="locked")     # 6x13 px
FULL = h("hotspot_f", (0, 0, 2340, 1080), label="room", state="locked")                   # whole screen
KEY = h("hotspot_k", (700, 600, 780, 660), "item", "key")
DRAWER = h("hotspot_w", (300, 500, 600, 700), label="drawer", state="locked")
LIVE = [*HUD, FULL, TINY_KEY, KEY, DRAWER]


def world(spots, items=(), scene="room"):
    w = WorldModel()
    inv = [InventoryItem(id=i, xy=(50, 50)) for i in items]
    w.update(observation=Observation(step=0, scene_id=scene, hotspots=list(spots), inventory=inv))
    return w


def ids(spots):
    return {s.id for s in spots}


# --- tiny boxes ----------------------------------------------------------------------------------

def test_tiny_small_key_is_never_chosen_and_a_normal_item_goes_first():
    w = world(LIVE)
    assert TINY_KEY.id not in ids(candidates(w, "room", DEFAULTS))
    assert hotspot_score(w, TINY_KEY) == float("-inf")
    assert ExploreSkill().propose(w, GOAL).actions[0].target == KEY.id


def test_tiny_box_is_never_tapped_in_any_explore_phase():
    w = world([TINY_KEY, KEY, DRAWER])                 # no HUD: only the size rule can drop it
    skill = ExploreSkill()
    for step in range(1, 20):                          # untried, then retry phases
        action = skill.propose(w, GOAL).actions[0]
        assert action.target != TINY_KEY.id
        if action.target:
            tap(w, step, action.target, "room")


def test_tiny_box_is_not_untried_frontier_or_a_candidate_pair():
    w = world(LIVE, items=["key"])
    assert TINY_KEY.id not in ids(untried(w, "room", DEFAULTS))
    assert TINY_KEY.id not in {c.target_id for c in candidate_pairs(w)}
    see(w, "hall", h("to_room", (0, 0, 100, 100), "door"))
    tap(w, 1, "to_room", "hall", after="room")
    see(w, "room", MENU, HINT, PLUS, TINY_KEY, step=1)            # only HUD and the tiny box left
    assert frontier_scenes(w) == []


def test_default_min_box_side_boundary():
    """Default 8 px: the live 6x13 box is dropped; 8 px and larger stay (M1's perception filter is the main one)."""
    seven = h("hotspot_7", (100, 100, 107, 140), "item", "coin")
    eight = h("hotspot_8", (200, 100, 208, 140), "item", "coin")
    assert non_objects([TINY_KEY, seven, eight], DEFAULTS) == {TINY_KEY.id, seven.id}


def test_config_mirrors_the_code_defaults():
    cfg = yaml.safe_load((Path(__file__).resolve().parents[2] / "configs/default.yaml").read_text())
    explore = cfg["skills"]["explore"]
    assert {k: explore[k] for k in BOX_DEFAULTS} == BOX_DEFAULTS


def test_min_box_side_is_an_option():
    w = world([TINY_KEY, KEY])
    assert TINY_KEY.id in ids(candidates(w, "room", {**DEFAULTS, "min_box_side": 5}))
    assert KEY.id not in ids(candidates(w, "room", {**DEFAULTS, "min_box_side": 100}))


# --- near-full-screen boxes ----------------------------------------------------------------------

def test_full_screen_box_is_never_chosen():
    w = world(LIVE, items=["key"])
    assert FULL.id not in ids(candidates(w, "room", DEFAULTS))
    assert FULL.id not in {c.target_id for c in candidate_pairs(w)}
    assert DRAWER.id in {c.target_id for c in candidate_pairs(w)}
    skill = ExploreSkill()
    for step in range(1, 20):
        action = skill.propose(w, GOAL).actions[0]
        assert action.target != FULL.id
        if action.target:
            tap(w, step, action.target, "room")


def test_screen_is_estimated_from_the_other_hotspots_and_the_origin():
    assert screen_estimate(LIVE, DEFAULTS, exclude=FULL) == (2321, 1069)     # back / currency plus edges
    assert screen_estimate([KEY, DRAWER], DEFAULTS) is None                    # no HUD: not trusted


@pytest.mark.parametrize(("share", "kind"), [(0.3, "unknown"), (0.4, "unknown"), (0.6, "container"), (0.8, "container")])
def test_large_object_in_a_zoomed_view_is_kept(share, kind):
    """A close-up where a real object fills much of the screen (but not all of it). Boxes of kind
    "unknown" have the lower limit ``unknown_max_box_area`` (0.5); a known kind keeps ``max_box_area``."""
    w_, h_ = int(2340 * share ** 0.5), int(1080 * share ** 0.5)
    x1, y1 = (2340 - w_) // 2, 20
    painting = h("hotspot_z", (x1, y1, x1 + w_, y1 + h_), kind=kind, label="painting")
    knob = h("hotspot_n", (x1 + 50, y1 + 50, x1 + 110, y1 + 110), label="knob")
    w = world([*HUD, painting, knob])
    assert {painting.id, knob.id} <= ids(candidates(w, "room", DEFAULTS))


def test_without_hud_the_area_rule_is_off():
    """No trusted screen estimate: a huge box stays, and a lone close-up object is never measured
    against a smaller hotspot on it."""
    painting = h("hotspot_z", (100, 50, 2200, 1050), label="painting")
    knob = h("hotspot_n", (150, 100, 210, 160), label="knob")
    w = world([FULL, painting, knob])
    # painting and FULL are nearly the same box (IoU 0.83), so merging is off: only the area rule is meant here
    assert ids(candidates(w, "room", {**DEFAULTS, "merge_duplicates": False})) == {FULL.id, painting.id, knob.id}


def test_max_box_area_and_screen_min_controls_are_options():
    assert FULL.id in non_objects(LIVE, DEFAULTS)
    assert FULL.id not in non_objects(LIVE, {**DEFAULTS, "max_box_area": 1.5, "unknown_max_box_area": 1.5})
    assert FULL.id not in non_objects(LIVE, {**DEFAULTS, "screen_min_controls": 5})


# --- back and ui controls ------------------------------------------------------------------------

def test_back_and_ui_controls_are_not_filtered():
    tiny_back = h("back", (2200, 1040, 2210, 1050), "ui")
    tiny_ui = h("hotspot_s", (10, 10, 20, 20), "ui", "settings")
    full_ui = h("hotspot_o", (0, 0, 2340, 1080), "ui", "overlay")
    assert non_objects([*HUD, tiny_back, tiny_ui, full_ui], DEFAULTS) == set()


def test_back_control_stays_usable_for_navigation():
    w = WorldModel()
    see(w, "hall", h("to_room", (0, 0, 100, 100), "door"), h("vase", (200, 0, 300, 100)))
    tap(w, 1, "to_room", "hall", after="room")
    see(w, "room", *LIVE, step=1)
    assert BACK.id in ids(candidates(w, "room", DEFAULTS))
    assert first_hop(w, "room", "hall", infer_back=True) == BACK.id


# --- unstable ids, options, simulator ------------------------------------------------------------

def test_rule_holds_when_every_id_changes():
    w = world(LIVE)
    skill = ExploreSkill()
    for step in range(1, 13):
        spots = [s.model_copy(update={"id": f"hotspot_{step:02d}{i}"}) for i, s in enumerate(LIVE)]
        bad = {spots[LIVE.index(TINY_KEY)].id, spots[LIVE.index(FULL)].id}
        see(w, "room", *spots, step=step)
        assert not bad & ids(candidates(w, "room", DEFAULTS))
        action = skill.propose(w, GOAL).actions[0]
        assert action.target not in bad
        if action.target:
            tap(w, step, action.target, "room")


def test_options_reach_explore_and_candidate_pairs():
    off = {"min_box_side": 0, "max_box_area": 99.0, "unknown_max_box_area": 99.0, "background_min_contained": 99}
    w = world(LIVE, items=["key"])
    assert {TINY_KEY.id, FULL.id} <= ids(untried(w, "room", {**DEFAULTS, **off}))
    assert {TINY_KEY.id, FULL.id} <= {c.target_id for c in candidate_pairs(w, limit=50, options=off)}
    # item, listed first (with the box filters off; pickup_min_side 0 so the tiny key also gets the pickup bonus)
    assert ExploreSkill(**off, pickup_min_side=0).propose(w, GOAL).actions[0].target == TINY_KEY.id


def test_box_defaults_are_in_explore_defaults():
    assert all(DEFAULTS[k] == v for k, v in BOX_DEFAULTS.items())


@pytest.mark.parametrize("scenario", sorted(p.stem for p in SCENARIO_DIR.glob("*.yaml")))
def test_sim_scenarios_have_no_non_object_boxes(scenario):
    """Every scene of every scenario, generated keypad digits included: nothing is dropped by size or as a
    background, except the planted non-objects of live_like (a 6x13 "small key", a full-screen "room" box
    and a 69% "blue-tiled floor")."""
    device = SimDevice(scenario=scenario)
    for sid, scene in device.scenes.items():
        spots = [h(s["id"], tuple(s["bbox"]), s.get("kind", "unknown"), s.get("label"))
                 for s in scene["hotspots"]]
        planted = {"small key", "room", "blue-tiled floor"}
        want = {s.id for s in spots if s.label in planted} if scenario == "live_like" else set()
        assert non_objects(spots, DEFAULTS) == want, sid
