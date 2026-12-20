"""A key that only reacts off the centre of its box (issue #114): ``hit`` in the scenario, retries in explore."""

from __future__ import annotations

import pytest
import yaml

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.sim.simulator import ScenarioError, SimDevice


def run(cfg_path, config="default", unknown_kinds=False, id_noise=0.0, **explore):
    over = {"device": {"kind": "sim", "options": {"scenario": "pickup_offset"}},
            "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds, "id_noise": id_noise}},
            "router": {"kind": "rule"}, "llm": {"kind": "none"},
            "run": {"fast_wait_s": 0.0, "fast_animation_gap_s": 0.0}, "skills": {"explore": explore}}
    cfg = load_config(cfg_path(config), over)
    parts = build(cfg)
    return Agent(cfg, parts, None).run(), parts


def test_hit_box_only_reacts_inside():
    d = SimDevice("pickup_offset")
    d.tap(1775, 270)                                       # not the door: stays in the room (locked, no key)
    d.scene = "fireplace_closeup"
    for xy in [(1200, 450), (1100, 375), (1005, 305)]:     # centre and the other corner: inside bbox, outside hit
        d.tap(*xy)
        assert not d.inventory
    d.tap(1300, 525)
    assert d.inventory == ["key"]


@pytest.mark.parametrize("hit", [[250, 250, 350, 350], [150, 150, 150, 250], [1, 2, 3]])
def test_hit_must_lie_inside_the_bbox(tmp_path, hit):
    spec = {"start": "a", "goal_scene": "exit", "scenes": {"a": {"hotspots": [
        {"id": "k", "bbox": [100, 100, 300, 300], "hit": hit}]}}}
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    with pytest.raises(ScenarioError, match="hit"):
        SimDevice(path=str(path))


@pytest.mark.parametrize("unknown_kinds", [False, True])
@pytest.mark.parametrize("id_noise", [0.0, 0.3])
@pytest.mark.parametrize("config", ["default", "live_phone_b2"])
def test_unsolved_without_retries_solved_with(cfg_path, config, unknown_kinds, id_noise):
    off, _ = run(cfg_path, config, unknown_kinds, id_noise, pickup_retries=0)
    on, parts = run(cfg_path, config, unknown_kinds, id_noise)
    assert not off.solved
    assert on.solved and on.steps <= 40
    keys = [a for a in parts.world.state.attempts if a.target == "key" or a.label == "key"]
    assert keys[-1].outcome.startswith("gained:") and len(keys) <= 3
