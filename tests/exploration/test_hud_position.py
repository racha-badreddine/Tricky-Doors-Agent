"""Exploration never taps HUD controls by position, not only by label (exploration/hud.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from explore_helpers import see, tap

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.exploration.hud import HUD_DEFAULTS, hud_hits, strip_top
from tricky_doors.exploration.navigation import first_hop
from tricky_doors.exploration.scoring import DEFAULTS, candidates, hotspot_score, is_blocked, untried
from tricky_doors.memory.world_model import WorldModel

GOAL = Goal(kind=GoalKind.EXPLORE)
SCENARIOS = Path(__file__).resolve().parents[2] / "src/tricky_doors/sim/scenarios"


def h(id_, bbox, kind="unknown", label=None, state=None):
    return Hotspot(id=id_, bbox=bbox, kind=kind, label=label, state=state)


# Live run 1, step 4 (2340x1080 landscape): the hint counter next to the hint button, labelled
# "small light switch". HUD control boxes follow Member 1's normalized windows on that screen.
COUNTER = h("hotspot_5f2c", (1987, 967, 2087, 1045), label="small light switch", state="locked")
MENU = h("hotspot_m", (164, 940, 304, 1069), "ui", "menu")
HINT = h("hotspot_h", (1848, 940, 1989, 1069), "ui", "hint")
BACK = h("hotspot_b", (2099, 940, 2235, 1069), "ui", "back")
PLUS = h("hotspot_p", (2249, 0, 2321, 73), "ui", "currency_plus")
DOOR = h("hotspot_d", (900, 150, 1300, 800), "door", "door", state="locked")
DRAWER = h("hotspot_w", (300, 500, 600, 700), label="drawer", state="locked")
PAINTING = h("hotspot_q", (1500, 200, 1800, 450), label="painting")
LIVE = [MENU, HINT, BACK, PLUS, DOOR, DRAWER, PAINTING, COUNTER]


def live_world(spots=LIVE, items=()):
    w = WorldModel()
    inv = [InventoryItem(id=i, xy=(50, 50)) for i in items]
    w.update(observation=Observation(step=0, scene_id="room", hotspots=list(spots), inventory=inv))
    return w


def ids(spots):
    return {s.id for s in spots}


# --- the live-run box ------------------------------------------------------------------------------

def test_live_counter_label_is_not_blocked_by_text():
    """The bug: the wrong label slips past blocked_keywords."""
    assert not is_blocked(COUNTER, DEFAULTS)


def test_live_counter_is_never_a_candidate_untried_or_frontier():
    w = live_world()
    assert COUNTER.id not in ids(candidates(w, "room", DEFAULTS))
    assert COUNTER.id not in ids(untried(w, "room", DEFAULTS))
    assert hotspot_score(w, COUNTER) == float("-inf")
    see(w, "hall", h("to_room", (0, 0, 100, 100), "door"))
    tap(w, 1, "to_room", "hall", after="room")
    see(w, "room", MENU, HINT, PLUS, COUNTER, step=1)             # only HUD and the counter are left
    assert frontier_scenes(w) == []


def test_live_counter_is_never_tapped_by_explore():
    """Untried, frontier and retry phases: explore never picks the counter."""
    w = live_world()
    skill = ExploreSkill()
    for step in range(1, 25):
        action = skill.propose(w, GOAL).actions[0]
        assert action.target != COUNTER.id
        if action.target:
            tap(w, step, action.target, "room")


def test_live_counter_is_never_a_candidate_pair():
    w = live_world(items=["key"])
    targets = {c.target_id for c in candidate_pairs(w)}
    assert COUNTER.id not in targets
    assert {DOOR.id, DRAWER.id} <= targets             # locked room objects still are


def test_live_strip_is_the_bottom_row():
    assert strip_top(LIVE, DEFAULTS) == 940
    assert hud_hits(LIVE, DEFAULTS) == {COUNTER.id, MENU.id, HINT.id}   # back is kept


# --- rule (a): covered by a ui control ----------------------------------------------------------

def test_box_covered_by_a_ui_control_is_not_chosen():
    """A single ui control: no strip; what lies mostly on it is HUD, what does not is kept."""
    settings = h("hotspot_s", (1000, 20, 1200, 120), "ui", "settings")
    badge = h("hotspot_x", (1150, 10, 1230, 60), label="red lamp")     # half on the control
    lamp = h("hotspot_l", (1190, 115, 1400, 400), label="lamp")        # touches it only
    w = live_world([settings, badge, lamp, DRAWER])
    assert strip_top([settings, badge, lamp, DRAWER], DEFAULTS) is None
    assert ids(candidates(w, "room", DEFAULTS)) == {settings.id, lamp.id, DRAWER.id}


def test_box_covered_by_a_hud_label_without_ui_kind_is_not_chosen():
    """kind is unknown, but the label is a HUD label: still a HUD control."""
    strip = h("hotspot_i", (0, 0, 120, 1080), label="inventory strip")
    icon = h("hotspot_k", (10, 100, 110, 200), label="golden key")
    w = live_world([strip, icon, DRAWER])
    assert icon.id not in ids(candidates(w, "room", DEFAULTS))
    assert DRAWER.id in ids(candidates(w, "room", DEFAULTS))


def test_overlap_threshold_is_an_option():
    settings = h("hotspot_s", (1000, 20, 1200, 120), "ui", "settings")
    badge = h("hotspot_x", (1150, 10, 1230, 60), label="red lamp")     # 50 % covered
    assert badge.id in hud_hits([settings, badge], DEFAULTS)
    assert badge.id not in hud_hits([settings, badge], {**DEFAULTS, "hud_overlap": 0.6})


# --- room objects and back ----------------------------------------------------------------------

def test_room_objects_above_the_strip_are_untouched():
    w = live_world()
    assert {DOOR.id, DRAWER.id, PAINTING.id} <= ids(candidates(w, "room", DEFAULTS))
    assert {DOOR.id, DRAWER.id, PAINTING.id} <= ids(untried(w, "room", DEFAULTS))


def test_back_control_stays_usable_for_navigation():
    w = WorldModel()
    see(w, "hall", h("to_room", (0, 0, 100, 100), "door"), h("vase", (200, 0, 300, 100)))
    tap(w, 1, "to_room", "hall", after="room")
    see(w, "room", *LIVE, step=1)
    assert BACK.id in ids(candidates(w, "room", DEFAULTS))     # in the strip, but back is kept
    assert BACK.id not in hud_hits(LIVE, DEFAULTS)
    assert first_hop(w, "room", "hall", infer_back=True) == BACK.id


# --- strip only when the controls show it --------------------------------------------------------

def test_no_ui_controls_no_change():
    spots = [DOOR, DRAWER, PAINTING, COUNTER]
    w = live_world(spots)
    assert hud_hits(spots, DEFAULTS) == set()
    assert ids(candidates(w, "room", DEFAULTS)) == ids(spots)


def test_strip_needs_two_controls_in_a_row():
    alone = [BACK, DOOR, COUNTER]
    assert strip_top(alone, DEFAULTS) is None
    assert strip_top(alone, {**DEFAULTS, "hud_strip_min_controls": 1}) == BACK.bbox[1]


def test_controls_with_objects_below_are_not_a_bottom_strip():
    """hud_room keeps menu / hint at the top of the screen: the room below must not be cut off."""
    room = [h("m", (20, 40, 140, 140), "ui", "menu"), h("hi", (160, 40, 280, 140), "ui", "hint"),
            h("sofa", (60, 600, 500, 900))]
    assert strip_top(room, DEFAULTS) is None
    assert hud_hits(room, DEFAULTS) == set()


def test_strip_margin_is_an_option():
    above = h("hotspot_a", (1000, 900, 1100, 960), label="rug")        # centre y 930, row top 940
    spots = [*LIVE, above]
    assert above.id not in hud_hits(spots, DEFAULTS)
    assert above.id in hud_hits(spots, {**DEFAULTS, "hud_strip_margin": 20})


def test_options_reach_explore_and_candidate_pairs():
    w = live_world(items=["key"])
    off = {"hud_strip_min_controls": 99, "hud_overlap": 1.01}
    assert COUNTER.id in ids(untried(w, "room", {**DEFAULTS, **off}))
    assert COUNTER.id in {c.target_id for c in candidate_pairs(w, options=off)}


def test_hud_defaults_are_in_explore_defaults():
    assert all(DEFAULTS[k] == v for k, v in HUD_DEFAULTS.items())


# --- unstable ids (spatial) --------------------------------------------------------------------

def test_rule_holds_when_every_id_changes():
    """New ids for the controls and the counter every frame: position and labels still decide."""
    w = live_world()
    skill = ExploreSkill()
    for step in range(1, 13):
        spots = [s.model_copy(update={"id": f"hotspot_{step:02d}{i}"}) for i, s in enumerate(LIVE)]
        counter_id = spots[LIVE.index(COUNTER)].id
        see(w, "room", *spots, step=step)
        assert counter_id not in ids(candidates(w, "room", DEFAULTS))
        action = skill.propose(w, GOAL).actions[0]
        assert action.target != counter_id
        if action.target:
            tap(w, step, action.target, "room")


# --- simulator scenarios ------------------------------------------------------------------------

def _scenes():
    for path in sorted(SCENARIOS.glob("*.yaml")):
        data = yaml.safe_load(path.read_text())
        for name, scene in data["scenes"].items():
            spots = [h(s["id"], tuple(s["bbox"]), s.get("kind", "unknown"), s.get("label"))
                     for s in scene.get("hotspots", [])]
            yield pytest.param(path.stem, spots, id=f"{path.stem}/{name}")


# live_like plants the live run's HUD mistakes, and sweep_closeup has a real HUD row (it is what lets
# exploration estimate the screen): in these scenarios exactly these labels are removed (dead_chain too).
LIVE_LIKE_HUD = {"menu", "hint", "small light switch", "currency", "+"}
WITH_HUD = {
    "background_room", "blind_screens", "breadth_room", "dead_chain", "decor_items", "gem_chest", "gem_puzzle",
    "item_free_puzzle", "live_like", "lock_keys", "lost_hop", "pickup_offset", "sweep_closeup",
}


@pytest.mark.parametrize(("scenario", "spots"), list(_scenes()))
def test_sim_scenarios_have_no_hud_by_position(scenario, spots):
    """Behaviour in the simulator is unchanged: no hotspot of any scene is removed by position
    (live_like and sweep_closeup: exactly their HUD controls, live_like's mislabelled hint counter included)."""
    hud = LIVE_LIKE_HUD - ({"small light switch"} if scenario == "dead_chain" else set())    # real switches there
    want = {s.id for s in spots if s.label in hud} if scenario in WITH_HUD else set()
    assert hud_hits(spots, DEFAULTS) == want
