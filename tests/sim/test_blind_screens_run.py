"""Blind room and blind close-up in a full run (issue #114, #113): the sweep finds the way, nothing loops."""

from __future__ import annotations

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config


def run(cfg_path, config, unknown_kinds=False, id_noise=0.0, **explore):
    over = {"device": {"kind": "sim", "options": {"scenario": "blind_screens"}},
            "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds, "id_noise": id_noise}},
            "router": {"kind": "rule"}, "llm": {"kind": "none"},
            "run": {"fast_wait_s": 0.0, "fast_animation_gap_s": 0.0, "max_steps": 60},
            "skills": {"explore": explore}}
    cfg = load_config(cfg_path(config), over)
    parts = build(cfg)
    return Agent(cfg, parts, None).run(), parts


@pytest.mark.parametrize("unknown_kinds", [False, True])
@pytest.mark.parametrize("id_noise", [0.0, 0.3])
@pytest.mark.parametrize("breadth", [True, False])
def test_the_sweep_gets_through_a_blind_room_and_a_blind_closeup(cfg_path, breadth, unknown_kinds, id_noise):
    r, parts = run(cfg_path, "live_phone_b2", unknown_kinds, id_noise, room_breadth_first=breadth)
    assert r.solved and r.steps <= 30
    scenes = [a.scene_id for a in parts.world.state.attempts]
    assert "fireplace_closeup" in scenes
    assert any(a.outcome == "gained:key" for a in parts.world.state.attempts)


def test_without_the_sweep_skill_a_blind_room_stays_unsolved_but_the_run_ends(cfg_path):
    """default.yaml has no sweep skill: explore only waits on a blind room (known, #113); max_steps ends it."""
    r, _ = run(cfg_path, "default")
    assert not r.solved and r.steps == 60
