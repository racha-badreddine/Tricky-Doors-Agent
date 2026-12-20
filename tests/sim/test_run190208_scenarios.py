"""Scenarios of run 190208 (issue #139): keyholes read as keys, items tried on decor, a gem for a puzzle."""

from __future__ import annotations

import pytest
import yaml

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.sim.simulator import ScenarioError, SimDevice

MODES = [("default", False, 0.0), ("default", True, 0.0), ("default", False, 0.3),
         ("live_phone_b2", False, 0.0), ("live_phone_b2", True, 0.0), ("live_phone_b2", False, 0.3)]
DECOR = {"metal pot", "metal cup", "silver vase"}


def run(cfg_path, scenario, config="default", unknown_kinds=False, id_noise=0.0, explore=None, investigate=None):
    over = {"device": {"kind": "sim", "options": {"scenario": scenario}},
            "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds, "id_noise": id_noise}},
            "router": {"kind": "rule"}, "llm": {"kind": "none"},
            "run": {"fast_wait_s": 0.0, "fast_animation_gap_s": 0.0},
            "skills": {"explore": explore or {}, "investigate": investigate or {}}}
    parts = build(load_config(cfg_path(config), over))
    return Agent(load_config(cfg_path(config), over), parts, None).run(), parts


def key_taps(parts):
    return sum(a.scene_id == "lock_closeup" and a.item is None and a.label == "key"
               for a in parts.world.state.attempts)


def test_reply_is_shown_until_the_next_tap():
    d = SimDevice("lock_keys", start="lock_closeup")
    d.tap(850, 325)                                                   # a "key" box: the plate takes the tap
    assert d.screenshot()["texts"] == ["It is locked with a key."]
    d.tap(50, 800)                                                    # nothing there
    assert d.screenshot()["texts"] == []


def test_reply_must_be_a_text(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({"start": "a", "goal_scene": "exit", "scenes": {"a": {"hotspots": [
        {"id": "k", "bbox": [100, 100, 300, 300], "reply": ""}]}}}), encoding="utf-8")
    with pytest.raises(ScenarioError, match="reply"):
        SimDevice(path=str(path))


@pytest.mark.parametrize(("config", "unknown_kinds", "id_noise"), MODES)
def test_keyholes_read_as_keys_are_tapped_once_each(cfg_path, config, unknown_kinds, id_noise):
    old = {"pickup_retry_lock_words": [], "pickup_retries_per_visit": 99}
    off, p_off = run(cfg_path, "lock_keys", config, unknown_kinds, id_noise, explore=old)
    on, p_on = run(cfg_path, "lock_keys", config, unknown_kinds, id_noise)
    assert on.solved and off.solved and on.steps < off.steps
    assert key_taps(p_on) <= 4 < key_taps(p_off)


@pytest.mark.parametrize(("config", "unknown_kinds", "id_noise"), MODES)
def test_each_item_is_tried_on_decor_at_most_once(cfg_path, config, unknown_kinds, id_noise):
    r, parts = run(cfg_path, "decor_items", config, unknown_kinds, id_noise)
    assert r.solved
    uses = [(a.item, a.label) for a in parts.world.state.attempts if a.item and a.label in DECOR]
    assert len(uses) == len(set(uses))
    old, p_old = run(cfg_path, "decor_items", config, unknown_kinds, id_noise,
                     investigate={"pair_no_evidence": 1.0, "pair_tries_without_affinity": 99})
    before = [a for a in p_old.world.state.attempts if a.item and a.label in DECOR]
    assert len(uses) < len(before) and r.steps < old.steps


@pytest.mark.parametrize(("config", "unknown_kinds", "id_noise"), MODES)
def test_the_gem_is_brought_back_to_the_puzzle(cfg_path, config, unknown_kinds, id_noise):
    r, parts = run(cfg_path, "gem_puzzle", config, unknown_kinds, id_noise)
    assert r.solved and r.steps <= 12
    assert parts.device.history.count("board_screen") == 2            # seen once, entered again with the gem
    last = parts.world.state.attempts[-1]
    assert last.item == "item_7f3a" and last.label == "round recess"


@pytest.mark.parametrize(("config", "unknown_kinds", "id_noise"), MODES)
def test_the_gem_is_used_on_the_chest_of_an_empty_puzzle(cfg_path, config, unknown_kinds, id_noise):
    r, parts = run(cfg_path, "gem_chest", config, unknown_kinds, id_noise)
    assert r.solved and r.steps <= 12
    last = parts.world.state.attempts[-1]
    assert last.item == "item_7f3a" and last.label == "wooden chest"


@pytest.mark.parametrize("on_item", [{"goto": "exit"}, {"item": "k", "jump": "exit"}, "k"])
def test_on_item_is_checked(tmp_path, on_item):
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({"start": "a", "goal_scene": "exit", "scenes": {"a": {"hotspots": [
        {"id": "k", "bbox": [100, 100, 300, 300], "on_item": on_item}]}}}), encoding="utf-8")
    with pytest.raises(ScenarioError):
        SimDevice(path=str(path))
