"""End to end: with configs/default.yaml the agent solves the simulator puzzles through solve_puzzle (offline)."""

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config


@pytest.mark.parametrize("scenario", ["queens_room", "sliding_room"])
def test_agent_solves_puzzle_room_with_solve_puzzle(cfg_path, scenario):
    cfg = load_config(cfg_path("default"), {"device": {"options": {"scenario": scenario}}})
    parts = build(cfg)
    result = Agent(cfg, parts).run()
    assert result.solved, result
    assert result.skill_counts.get("solve_puzzle", 0) >= 1
    assert parts.device.solved                      # the puzzle itself was completed, not bypassed
