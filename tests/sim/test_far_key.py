"""far_key with the default config: investigate walks back to the locked exit (issue #53)."""

from __future__ import annotations

import pytest

from tricky_doors.sim.bench import run_scenario


@pytest.mark.parametrize("unknown_kinds", [False, True])
def test_far_key_solved_by_walking_back(cfg_path, unknown_kinds):
    """Before the candidate ranking (explore only): 33 steps, 38 with unknown kinds."""
    r = run_scenario(cfg_path(), "far_key", None, unknown_kinds)
    assert r.solved and r.steps < 30        # breadth first (#114): far_key's rooms have back controls
    assert r.skill_counts.get("investigate", 0) >= 1
