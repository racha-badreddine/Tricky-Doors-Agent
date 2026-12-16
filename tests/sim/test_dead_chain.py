"""The dead chain of the 16 Dec phone run (issue #105): room -> chest -> barrel -> a board that gives nothing.

``dup_noise`` repeats boxes like real perception did. Without merging them the agent walks back into the
chain again and again; here it must go in once, try the other objects of the room, find the key and leave.
"""

from __future__ import annotations

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config

_PRIORITY = ["solve_puzzle", "leave_puzzle", "enter_code", "plan_dependency", "investigate"]
CONFIGS = {
    "default": {},
    "leave_screen": {
        "router": {"stuck_skill": "leave_screen", "skill_priority": [*_PRIORITY, "leave_screen", "explore"]},
        "skills": {"leave_screen": {"cap": 24}},
    },
    "eval_phone": {                                        # like configs/eval_phone_b1.yaml
        "router": {"stuck_skill": "leave_screen",
                   "skill_priority": [*_PRIORITY, "leave_screen", "sweep", "explore"]},
        "skills": {"leave_screen": {"cap": 24}, "sweep": {"sweep_grid": [8, 5], "max_taps": 16},
                   "explore": {"unproductive_wait_untried": True}},
        "run": {"max_steps": 120},
    },
}


def run(cfg_path, config: str, **perception):
    overrides = {**CONFIGS[config], "device": {"kind": "sim", "options": {"scenario": "dead_chain"}},
                 "perception": {"kind": "sim", "options": perception}}
    cfg = load_config(cfg_path(), overrides)
    parts = build(cfg)
    result = Agent(cfg, parts, None).run()
    return result, parts.device.history


@pytest.mark.parametrize("config", list(CONFIGS))
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_dead_chain_is_entered_once_and_the_room_key_found(cfg_path, config, seed):
    result, history = run(cfg_path, config, dup_noise=0.9, noise_seed=seed)
    assert result.solved
    assert history == ["room", "chest_closeup", "board", "chest_closeup", "room", "exit"]


def test_without_merging_the_agent_walks_back_into_the_chain(cfg_path, monkeypatch):
    """The scenario really shows the problem."""
    monkeypatch.setitem(CONFIGS, "off", {"skills": {"explore": {"merge_duplicates": False}}})
    _, history = run(cfg_path, "off", dup_noise=0.9, noise_seed=0)
    assert history.count("board") > 1


@pytest.mark.parametrize("kw", [{}, {"unknown_kinds": True}, {"id_noise": 0.3}])
def test_solves_without_duplicates_too(cfg_path, kw):
    result, history = run(cfg_path, "default", **kw)
    assert result.solved and history.count("board") == 1
