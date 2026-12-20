"""Scenarios of the 20 Dec emulator run (issue #127): a lost way in, and a puzzle that takes no items."""

from __future__ import annotations

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.exploration import explore_skill, frontier, navigation


def run(cfg_path, scenario, config="default", unknown_kinds=False, id_noise=0.0, **explore):
    over = {"device": {"kind": "sim", "options": {"scenario": scenario}},
            "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds, "id_noise": id_noise}},
            "router": {"kind": "rule"}, "llm": {"kind": "none"},
            "run": {"fast_wait_s": 0.0, "fast_animation_gap_s": 0.0, "max_steps": 60},
            "skills": {"explore": explore}}
    cfg = load_config(cfg_path(config), over)
    parts = build(cfg)
    return Agent(cfg, parts, None).run(), parts


@pytest.fixture
def no_hidden_hops(monkeypatch):
    """The behaviour before #127: a first step that is not on screen is skipped."""
    real = navigation.hop_step

    def hop(*args, **kw):
        return real(*args, **{**kw, "allow_hidden": False})

    monkeypatch.setattr(explore_skill, "hop_step", hop)
    monkeypatch.setattr(frontier, "hop_step", hop)


@pytest.mark.parametrize("unknown_kinds", [False, True])
@pytest.mark.parametrize("id_noise", [0.0, 0.3])
@pytest.mark.parametrize("config", ["default", "live_phone_b2"])
def test_the_desk_is_entered_again_by_its_last_box(cfg_path, config, unknown_kinds, id_noise):
    r, parts = run(cfg_path, "lost_hop", config, unknown_kinds, id_noise)
    assert r.solved and r.steps <= 20
    if config == "default":     # live: the sweep taps the whole close-up at once, no return needed
        assert parts.device.history.count("desk_closeup") == 2


def test_lost_hop_is_unsolved_without_the_last_box_tap(cfg_path, no_hidden_hops):
    r, _ = run(cfg_path, "lost_hop", "default")
    assert not r.solved


DECOR = {"decor_words": ["gem"], "decor_penalty": 5.0}      # the puzzle door is what explore wants most


@pytest.mark.parametrize("unknown_kinds", [False, True])
@pytest.mark.parametrize("id_noise", [0.0, 0.3])
def test_the_item_free_puzzle_is_entered_once(cfg_path, unknown_kinds, id_noise):
    on, p_on = run(cfg_path, "item_free_puzzle", "default", unknown_kinds, id_noise, **DECOR)
    off, p_off = run(cfg_path, "item_free_puzzle", "default", unknown_kinds, id_noise, puzzle_no_item_kinds=[], **DECOR)
    assert on.solved and off.solved
    def entries(parts, with_item):
        return [a.item for a in parts.world.state.attempts
                if a.outcome == "moved:board_screen" and bool(a.item) is with_item]
    assert len(entries(p_on, False)) == 1 and len(entries(p_off, False)) >= 2
    used = entries(p_on, True)                      # #139: each gem is used once on the way into the puzzle
    assert len(used) == len(set(used)) and set(used) <= {"gem1", "gem2"}
    assert on.steps < off.steps
