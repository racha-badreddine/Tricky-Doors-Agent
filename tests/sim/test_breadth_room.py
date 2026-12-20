"""Breadth first in a room (issue #114): the 18 Dec chain table -> paper -> chest, the key in the fireplace."""

from __future__ import annotations

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config

# Steps with the rule off / on, by config (normal perception); the rule must stay clearly ahead.
STEPS = {"default": (20, 10), "live_phone_b2": (74, 10)}


def run(cfg_path, config, unknown_kinds=False, id_noise=0.0, **explore):
    over = {"device": {"kind": "sim", "options": {"scenario": "breadth_room"}},
            "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds, "id_noise": id_noise}},
            "router": {"kind": "rule"}, "llm": {"kind": "none"},
            "run": {"fast_wait_s": 0.0, "fast_animation_gap_s": 0.0}, "skills": {"explore": explore}}
    cfg = load_config(cfg_path(config), over)
    parts = build(cfg)
    return Agent(cfg, parts, None).run(), parts


@pytest.mark.parametrize("unknown_kinds", [False, True])
@pytest.mark.parametrize("id_noise", [0.0, 0.3])
@pytest.mark.parametrize("config", ["default", "live_phone_b2"])
def test_the_room_is_seen_before_the_chain_is_walked(cfg_path, config, unknown_kinds, id_noise):
    off, p_off = run(cfg_path, config, unknown_kinds, id_noise, room_breadth_first=False)
    on, p_on = run(cfg_path, config, unknown_kinds, id_noise)
    assert off.solved and on.solved
    assert on.steps + 5 <= off.steps and on.steps <= 15
    attempts = p_on.world.state.attempts
    key = next(i for i, a in enumerate(attempts) if a.outcome == "gained:key")
    chain = [a for a in attempts[:key] if a.scene_id.endswith("_closeup") and a.scene_id != "fireplace_closeup"]
    assert len(chain) <= 7                       # three taps down the chain and the way back, not a tour of it
    assert any(a.scene_id == "fireplace_closeup" for a in attempts[:key + 1])


def test_expected_step_counts(cfg_path):
    for config, (off_steps, on_steps) in STEPS.items():
        assert run(cfg_path, config, room_breadth_first=False)[0].steps == off_steps
        assert run(cfg_path, config)[0].steps == on_steps
