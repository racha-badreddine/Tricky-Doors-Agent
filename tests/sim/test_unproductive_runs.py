"""Leaving unproductive screens in full simulator runs (issue #87)."""

from __future__ import annotations

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.sim.bench import scenario_names


def _run(cfg_path, scenario: str, unknown_kinds: bool = False, id_noise: float = 0.0, **explore):
    over = {"device": {"kind": "sim", "options": {"scenario": scenario}},
            "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds, "id_noise": id_noise}}}
    # These tests are about the unproductive rule (#87); breadth first (#114) has its own tests.
    over["skills"] = {"explore": {"room_breadth_first": False, **explore}}
    cfg = load_config(cfg_path(), over)
    parts = build(cfg)
    return Agent(cfg, parts, None).run(), parts


def _taps_in(parts, scene: str) -> int:
    """Taps in ``scene``; the photo's off-centre retries (``pickup_retries``) count as one tap."""
    taps = [a for a in parts.world.state.attempts if a.scene_id == scene and a.item is None and a.target != "-"]
    return sum(a.label != "photo" for a in taps) + any(a.label == "photo" for a in taps)


@pytest.mark.parametrize("unknown_kinds", [False, True])
@pytest.mark.parametrize("id_noise", [0.0, 0.3])
def test_empty_closeup_and_board_are_left_early(cfg_path, unknown_kinds, id_noise):
    on, p_on = _run(cfg_path, "unproductive", unknown_kinds, id_noise)
    off, p_off = _run(cfg_path, "unproductive", unknown_kinds, id_noise, unproductive_taps=0)
    assert on.solved and off.solved and on.steps < off.steps
    # four empty taps, then back (the board reports no puzzle_kind, so #74's rule cannot help)
    assert _taps_in(p_on, "desk_closeup") == 5 and _taps_in(p_on, "block_board") == 5
    assert _taps_in(p_off, "desk_closeup") == 9 and _taps_in(p_off, "block_board") == 10
    assert p_on.device.history.count("desk_closeup") == 1          # not walked back into before the key


@pytest.mark.parametrize("unknown_kinds", [False, True])
def test_key_in_a_left_closeup_is_still_found(cfg_path, unknown_kinds):
    """The close-up is left after four taps; once nothing else is left the agent goes back to it."""
    r, parts = _run(cfg_path, "unproductive_late_key", unknown_kinds)
    assert r.solved and r.steps <= 100
    assert parts.device.history.count("desk_closeup") == 2
    assert [a.scene_id for a in parts.world.state.attempts if a.outcome == "gained:key"] == ["desk_closeup"]


# sweep_closeup and blind_screens need the sweep skill (not in default.yaml): see tests/integration/test_sim_bench.py.
# lost_hop needs the leave rule: it is the way out of the close-up that the scenario then has to find again.
SKIPPED = ("sweep_closeup", "blind_screens", "lost_hop")
OLD = [s for s in scenario_names() if not s.startswith("unproductive") and s not in SKIPPED]


@pytest.mark.parametrize("scenario", OLD)
@pytest.mark.parametrize("unknown_kinds", [False, True])
def test_old_scenarios_unchanged_or_faster(cfg_path, scenario, unknown_kinds):
    """Same run with the rule off, except clue_code: after typing the code, explore no longer taps
    every keypad key, it leaves the kitchen after four (21 -> 15 steps). dead_chain has a board that gives
    nothing on purpose (issue #105), so it is faster too."""
    on, _ = _run(cfg_path, scenario, unknown_kinds)
    off, _ = _run(cfg_path, scenario, unknown_kinds, unproductive_taps=0)
    assert on.solved and off.solved
    if scenario in ("clue_code", "dead_chain"):
        assert on.steps < off.steps
    else:
        assert (on.steps, on.taps, on.skill_counts) == (off.steps, off.taps, off.skill_counts)
