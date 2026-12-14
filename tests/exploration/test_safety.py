"""Exploration must never tap menu / hint / currency / shop controls."""

from __future__ import annotations

import pytest
from explore_helpers import hs, see, tap

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.core.config import load_config
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.exploration.scoring import DEFAULTS, candidates, hotspot_score, is_blocked, untried
from tricky_doors.memory.world_model import WorldModel

GOAL = Goal(kind=GoalKind.EXPLORE)
HUD = [
    hs("hotspot_aa", "ui", "menu"),
    hs("hotspot_bb", "ui", "hint"),
    hs("hotspot_cc", "ui", "currency_plus"),
    hs("menu_button", "unknown"),              # by id, and not only when kind=ui
    hs("hotspot_dd", "unknown", "Shop"),       # case-insensitive
    hs("coin_plus"),
]


@pytest.mark.parametrize("h", HUD, ids=lambda h: h.id)
def test_blocked_by_id_or_label(h):
    assert is_blocked(h, DEFAULTS)
    assert hotspot_score(WorldModel(), h) == float("-inf")


def test_plain_objects_and_back_are_not_blocked():
    for h in [hs("hotspot_01", label="cabinet"), hs("back", "ui"), hs("hotspot_02", "ui", "back")]:
        assert not is_blocked(h, DEFAULTS)


def test_passive_ui_without_a_blocked_keyword_is_excluded():
    passive = hs("display", "ui", "status").model_copy(update={"state": "passive"})
    back = hs("back", "ui", "back")
    world = WorldModel()
    see(world, "room", passive, back)
    assert is_blocked(passive, DEFAULTS)
    assert candidates(world, "room", DEFAULTS) == [back]


def test_blocked_are_removed_from_candidates_untried_and_frontier():
    w = WorldModel()
    see(w, "room", *HUD)
    assert candidates(w, "room", DEFAULTS) == []
    assert untried(w, "room", DEFAULTS) == []
    assert frontier_scenes(w) == []


def test_explore_waits_instead_of_tapping_hud_only_screen():
    w = WorldModel()
    see(w, "room", *HUD)
    p = ExploreSkill().propose(w, GOAL)
    assert [a.kind for a in p.actions] == [ActionKind.WAIT]


def test_explore_never_taps_hud_even_when_everything_else_is_exhausted():
    w = WorldModel()
    see(w, "room", *HUD, hs("hotspot_01", label="painting"))
    skill = ExploreSkill()
    for step in range(1, 15):                  # untried, frontier and retry phases
        target = skill.propose(w, GOAL).actions[0].target
        assert target == "hotspot_01"
        tap(w, step, target, "room")


def test_blocked_keywords_come_from_options():
    w = WorldModel()
    see(w, "room", hs("hotspot_01", label="trophy"), hs("hotspot_02", label="vase"))
    skill = ExploreSkill(blocked_keywords=["trophy"])
    assert skill.propose(w, GOAL).actions[0].target == "hotspot_02"
    assert not is_blocked(hs("x", "ui", "menu"), {**DEFAULTS, "blocked_keywords": ["trophy"]})


@pytest.mark.parametrize("unknown_kinds", [False, True])
def test_agent_never_visits_hud_screens(cfg_path, unknown_kinds):
    """Full agent on the hud_room scenario: the menu, hint and shop screens are never opened."""
    ov = {"device": {"kind": "sim", "options": {"scenario": "hud_room"}}, "run": {"max_steps": 40}}
    if unknown_kinds:
        ov["perception"] = {"kind": "sim", "options": {"unknown_kinds": True}}
    cfg = load_config(cfg_path(), ov)
    parts = build(cfg)
    result = Agent(cfg, parts).run()
    assert result.solved
    assert not {"menu_screen", "hint_screen", "shop"} & set(parts.device.history)


def test_agent_never_visits_hud_screens_when_stuck(cfg_path, tmp_path):
    """Unsolvable room: explore cycles through STUCK recovery for many steps and still avoids HUD."""
    scenario = tmp_path / "stuck.yaml"
    scenario.write_text(
        "start: room\ngoal_scene: exit\nscenes:\n"
        "  room:\n    hotspots:\n"
        "      - {id: hotspot_m, bbox: [20, 40, 140, 140], kind: ui, label: menu, goto: trap}\n"
        "      - {id: hotspot_h, bbox: [160, 40, 280, 140], kind: ui, label: hint, goto: trap}\n"
        "      - {id: hotspot_1, bbox: [60, 200, 340, 500], kind: unknown, label: painting}\n"
        "      - {id: hotspot_2, bbox: [60, 600, 340, 900], kind: door, requires: nothing, goto: exit}\n"
        "  trap:\n    hotspots:\n"
        "      - {id: back, bbox: [880, 1560, 1040, 1680], kind: ui, goto: room}\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path(), {"device": {"kind": "sim", "options": {"path": str(scenario)}},
                                   "run": {"max_steps": 60}})
    parts = build(cfg)
    result = Agent(cfg, parts).run()
    assert not result.solved and result.steps == 60
    assert "trap" not in parts.device.history
