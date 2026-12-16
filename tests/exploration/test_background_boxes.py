"""Background boxes: large unknown boxes and boxes that hold most of the others (issue #91)."""

from __future__ import annotations

import pytest
from explore_helpers import see, tap

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.config import load_config
from tricky_doors.exploration.boxes import BOX_DEFAULTS, is_background, non_objects
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.exploration.scoring import DEFAULTS, candidates, untried
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.simulator import SimDevice

GOAL = Goal(kind=GoalKind.EXPLORE)


def h(id_, bbox, kind="unknown", label=None, state=None):
    return Hotspot(id=id_, bbox=bbox, kind=kind, label=label, state=state)


# Live landscape screen 2340x1080 with its HUD (the estimate is (2321, 1069), as in test_box_size).
HUD = [
    h("hotspot_m", (164, 940, 304, 1069), "ui", "menu"),
    h("hotspot_h", (1848, 940, 1989, 1069), "ui", "hint"),
    h("hotspot_b", (2099, 940, 2235, 1069), "ui", "back"),
    h("hotspot_p", (2249, 0, 2321, 73), "ui", "currency_plus"),
]
FLOOR_BOX = (100, 50, 2060, 940)        # 1960 x 890 = 69% of 2340 x 1080
SMALL = [h(f"hotspot_o{i}", (300 + 350 * i, 300, 380 + 350 * i, 380), label=f"thing {i}") for i in range(4)]


def world(spots, items=(), scene="room") -> WorldModel:
    w = WorldModel()
    inv = [InventoryItem(id=i, xy=(50, 50)) for i in items]
    w.update(observation=Observation(step=0, scene_id=scene, hotspots=list(spots), inventory=inv))
    return w


def ids(spots) -> set[str]:
    return {s.id for s in spots}


# ------------------------------------------------------------------ (a) lower limit for unknown kinds
def test_a_69_percent_unknown_floor_is_not_chosen():
    floor = h("hotspot_floor", FLOOR_BOX, label="blue-tiled floor")             # passed 0.85 on the phone
    w = world([*HUD, floor, SMALL[0]], items=["key"])
    assert floor.id in non_objects([*HUD, floor, SMALL[0]], DEFAULTS)
    assert floor.id not in ids(candidates(w, "room", DEFAULTS))
    assert floor.id not in ids(untried(w, "room", DEFAULTS))
    skill = ExploreSkill()
    for step in range(1, 12):
        action = skill.propose(w, GOAL).actions[0]
        assert action.target != floor.id
        if action.target:
            tap(w, step, action.target, "room")


def test_the_same_box_with_a_known_kind_is_still_selectable():
    """Known kinds keep ``max_box_area`` (0.85): 69% is fine for them."""
    floor = h("hotspot_floor", FLOOR_BOX, kind="container", label="blue-tiled floor")
    w = world([*HUD, floor])
    assert floor.id in ids(candidates(w, "room", DEFAULTS))
    assert floor.id in ids(untried(w, "room", DEFAULTS))
    assert ExploreSkill().propose(w, GOAL).actions[0].target == floor.id


def test_a_40_percent_unknown_object_in_a_closeup_is_selectable():
    painting = h("hotspot_z", (400, 20, 1800, 720), label="painting")                    # 1400 x 700 = 38% of 2340 x 1080
    knob = h("hotspot_n", (1000, 100, 1060, 160), label="knob")
    w = world([*HUD, painting, knob])
    assert painting.id not in non_objects([*HUD, painting, knob], DEFAULTS)
    assert {painting.id, knob.id} <= ids(untried(w, "room", DEFAULTS))


def test_without_a_screen_estimate_rule_a_is_off():
    floor = h("hotspot_floor", FLOOR_BOX, label="blue-tiled floor")
    w = world([floor, SMALL[0]])                                                         # no HUD: no estimate
    assert floor.id in ids(candidates(w, "room", DEFAULTS))


def test_unknown_max_box_area_is_an_option():
    spots = [*HUD, h("hotspot_floor", FLOOR_BOX, label="floor")]
    assert "hotspot_floor" in non_objects(spots, DEFAULTS)
    assert "hotspot_floor" not in non_objects(spots, {**DEFAULTS, "unknown_max_box_area": 0.85})


# ------------------------------------------------------------------ (b) background boxes
def test_a_box_holding_four_others_is_dropped_and_a_cabinet_with_one_is_not():
    """Neither box is large enough for rule (a): this is rule (b) alone, and it needs no HUD."""
    floor = h("hotspot_floor", (200, 200, 1500, 500), label="floor")                     # holds the 4 things' centres
    cabinet = h("hotspot_cab", (1700, 600, 1900, 800), kind="container", label="cabinet")
    inside_cabinet = h("hotspot_c1", (1760, 660, 1800, 700), label="lock")
    spots = [floor, *SMALL, cabinet, inside_cabinet]
    assert is_background(floor, spots, DEFAULTS) and not is_background(cabinet, spots, DEFAULTS)
    assert non_objects(spots, DEFAULTS) == {floor.id}
    w = world(spots)
    assert floor.id not in ids(candidates(w, "room", DEFAULTS))
    assert {cabinet.id, inside_cabinet.id, *ids(SMALL)} <= ids(candidates(w, "room", DEFAULTS))


@pytest.mark.parametrize(("inside", "outside", "dropped"), [
    (4, 0, True),
    (3, 1, True),       # 3 of 4: share 0.75
    (3, 3, True),       # 3 of 6: exactly the share
    (3, 4, False),      # 3 of 7: below the share (a table with some things on it)
    (2, 0, False),      # fewer than background_min_contained
])
def test_thresholds_are_the_count_and_the_share(inside, outside, dropped):
    floor = h("hotspot_floor", (0, 0, 1000, 300), label="floor")
    ins = [h(f"hotspot_i{i}", (50 + 100 * i, 100, 90 + 100 * i, 140)) for i in range(inside)]
    outs = [h(f"hotspot_x{i}", (50 + 100 * i, 600, 90 + 100 * i, 640)) for i in range(outside)]
    assert (floor.id in non_objects([floor, *ins, *outs], DEFAULTS)) is dropped


def test_hud_controls_tiny_and_oversized_boxes_do_not_count_as_contained():
    panel = h("hotspot_panel", (0, 900, 2340, 1080), label="panel")                      # holds menu, hint, back centres
    tiny = [h(f"hotspot_t{i}", (100 + 10 * i, 950, 103 + 10 * i, 960)) for i in range(4)]     # 3 px wide
    assert not is_background(panel, [panel, *HUD[:3], *tiny], DEFAULTS)
    other = h("hotspot_a", (100, 950, 200, 1000))
    room = h("hotspot_room", (0, 0, 2340, 1080), label="room")                           # too large itself
    assert not is_background(panel, [*HUD, panel, other, room], DEFAULTS)


def test_back_and_ui_controls_are_never_a_background():
    spots = [h("hotspot_big", (0, 0, 1000, 300), "ui", "tray"), h("back", (0, 0, 1000, 300), "ui", "back"),
             *[h(f"hotspot_i{i}", (50 + 100 * i, 100, 90 + 100 * i, 140)) for i in range(4)]]
    assert non_objects(spots, DEFAULTS) == set()


def test_background_options_and_defaults():
    floor = h("hotspot_floor", (200, 200, 1500, 500), label="floor")
    spots = [floor, *SMALL]
    assert floor.id in non_objects(spots, DEFAULTS)
    assert floor.id not in non_objects(spots, {**DEFAULTS, "background_min_contained": 5})
    assert floor.id not in non_objects(spots, {**DEFAULTS, "background_contained_share": 1.1})
    assert (BOX_DEFAULTS["unknown_max_box_area"], BOX_DEFAULTS["background_min_contained"],
            BOX_DEFAULTS["background_contained_share"]) == (0.5, 3, 0.5)


def test_config_mirrors_the_code_defaults(cfg_path):
    explore = load_config(cfg_path()).skills["explore"]
    for key in ("unknown_max_box_area", "background_min_contained", "background_contained_share"):
        assert explore[key] == BOX_DEFAULTS[key], key


# ------------------------------------------------------------------ where the rules apply
def test_dropped_backgrounds_leave_untried_frontier_and_candidate_pairs():
    floor = h("hotspot_floor", FLOOR_BOX, label="blue-tiled floor", state="locked")
    hud = [x for x in HUD if x.label != "back"]                  # no back control: nothing else is left untried
    w = WorldModel()
    see(w, "hall", h("to_room", (50, 50, 150, 150), "door"), *hud)
    tap(w, 1, "to_room", "hall", after="room")
    w.update(observation=Observation(step=1, scene_id="room", hotspots=[*hud, floor],
                                     inventory=[InventoryItem(id="key", xy=(50, 50))]))
    w.update(observation=Observation(step=2, scene_id="hall", hotspots=[h("to_room", (50, 50, 150, 150), "door"), *hud],
                                     inventory=[InventoryItem(id="key", xy=(50, 50))]))
    off = {"unknown_max_box_area": 0.85, "background_min_contained": 99}
    assert floor.id not in ids(untried(w, "room", DEFAULTS))
    assert "room" not in frontier_scenes(w)
    assert floor.id not in {c.target_id for c in candidate_pairs(w, limit=50)}
    assert "room" in frontier_scenes(w, off)                      # the rules did that
    assert floor.id in {c.target_id for c in candidate_pairs(w, limit=50, options=off)}


@pytest.mark.parametrize("salt", ["a", "b"])
def test_rules_hold_when_every_id_changes(salt):
    floor = h(f"hotspot_{salt}0f1", FLOOR_BOX, label="floor")
    things = [h(f"hotspot_{salt}{i}7c", t.bbox, label=t.label) for i, t in enumerate(SMALL)]
    spots = [*HUD, floor, *things]
    assert non_objects(spots, DEFAULTS) == {floor.id}


# ------------------------------------------------------------------ in the simulator
def _run_live_like(cfg_path, **options):
    cfg = load_config(cfg_path(), {
        "device": {"kind": "sim", "options": {"scenario": "live_like"}},
        "skills": {"explore": dict(options), "investigate": dict(options)},
    })
    parts = build(cfg)
    return Agent(cfg, parts, None).run(), parts


def _floor_taps(parts) -> int:
    floor = next(x["id"] for x in parts.device.scenes["overview"]["hotspots"] if x.get("label") == "blue-tiled floor")
    return sum(hit == floor for _, _, _, hit in parts.device.tap_log)


def test_live_like_floor_is_69_percent_and_never_tapped(cfg_path):
    floor = next(x for x in SimDevice("live_like").scenes["overview"]["hotspots"] if x.get("label") == "blue-tiled floor")
    area = (floor["bbox"][2] - floor["bbox"][0]) * (floor["bbox"][3] - floor["bbox"][1])
    assert floor.get("kind", "unknown") == "unknown" and 0.68 < area / (2340 * 1080) < 0.70
    result, parts = _run_live_like(cfg_path)
    assert result.solved and _floor_taps(parts) == 0


@pytest.mark.parametrize("rule_off", [{"unknown_max_box_area": 0.85}, {"background_min_contained": 99}])
def test_either_rule_alone_keeps_the_agent_off_the_floor(cfg_path, rule_off):
    result, parts = _run_live_like(cfg_path, **rule_off)
    assert result.solved and _floor_taps(parts) == 0


def test_without_the_rules_the_agent_taps_the_floor(cfg_path):
    """The test above would pass trivially if explore never reached the floor: it does."""
    result, parts = _run_live_like(cfg_path, unknown_max_box_area=0.85, background_min_contained=99)
    assert result.solved and _floor_taps(parts) >= 1
