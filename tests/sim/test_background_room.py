"""The close-up that shows a room object behind it (issue #127): the close-up's own object is tapped first."""

from __future__ import annotations

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config


def run(cfg_path, config="default", unknown_kinds=False, id_noise=0.0, **explore):
    over = {"device": {"kind": "sim", "options": {"scenario": "background_room"}},
            "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds, "id_noise": id_noise}},
            "router": {"kind": "rule"}, "llm": {"kind": "none"},
            "run": {"fast_wait_s": 0.0, "fast_animation_gap_s": 0.0}, "skills": {"explore": explore}}
    cfg = load_config(cfg_path(config), over)
    parts = build(cfg)
    return Agent(cfg, parts, None).run(), parts


@pytest.mark.parametrize("unknown_kinds", [False, True])
@pytest.mark.parametrize("id_noise", [0.0, 0.3])
@pytest.mark.parametrize("config", ["default", "live_phone_b2"])
def test_the_mask_is_tapped_before_the_chest_behind_it(cfg_path, config, unknown_kinds, id_noise):
    off, p_off = run(cfg_path, config, unknown_kinds, id_noise, background_objects=False)
    on, p_on = run(cfg_path, config, unknown_kinds, id_noise)
    assert on.solved and off.solved and on.steps <= off.steps
    inside = [a.label for a in p_on.world.state.attempts if a.scene_id == "mask_closeup"]
    assert inside[0] == "golden mask" and "wooden chest" not in inside
    if config == "default":                      # the live config ties: the sweep dominates both runs
        assert on.steps < off.steps
        assert "wooden chest" in [a.label for a in p_off.world.state.attempts if a.scene_id == "mask_closeup"]
