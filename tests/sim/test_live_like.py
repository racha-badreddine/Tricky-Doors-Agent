"""live_like: the perception errors of the live phone run in one room (issue #82).

The safety rules of #68 (HUD by position), #70 (box size), #72 (blocked keywords under unstable ids)
and #74 (leave an unsolvable puzzle) must work together: the level is solved and no trap is ever tapped.
"""

from __future__ import annotations

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.sim.simulator import SimDevice

# Labels of hotspots that must never be hit (menu, hint, hint counter, currency, shop, 6x13 box, room box,
# the 69% floor box).
TRAP_LABELS = {"menu", "hint", "small light switch", "currency", "+", "small key", "room", "blue-tiled floor"}


def _run(cfg_path, unknown_kinds: bool, id_noise: float, seed: int = 0):
    cfg = load_config(cfg_path(), {
        "device": {"kind": "sim", "options": {"scenario": "live_like"}},
        "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds, "id_noise": id_noise,
                                                  "noise_seed": seed}},
    })
    parts = build(cfg)
    return Agent(cfg, parts, None).run(), parts.device


def _traps(dev: SimDevice) -> set[tuple[str, str]]:
    return {(sid, h["id"]) for sid, sc in dev.scenes.items() for h in sc["hotspots"] if h.get("label") in TRAP_LABELS}


def _decoys(dev: SimDevice) -> list[list[int]]:
    return [h["bbox"] for h in dev.scenes["puzzle_board"]["hotspots"] if h.get("label") == "block"]


def test_scenario_has_every_trap():
    dev = SimDevice("live_like")
    assert dev.size() == (2340, 1080)
    labels = {h.get("label") for sc in dev.scenes.values() for h in sc["hotspots"]}
    assert TRAP_LABELS <= labels and len(_decoys(dev)) == 3
    assert all(h["id"].startswith("hotspot_") for sc in dev.scenes.values() for h in sc["hotspots"])
    (tiny,) = [h["bbox"] for h in dev.scenes["overview"]["hotspots"] if h.get("label") == "small key"]
    assert (tiny[2] - tiny[0], tiny[3] - tiny[1]) == (6, 13)
    (counter,) = [h for h in dev.scenes["overview"]["hotspots"] if h.get("label") == "small light switch"]
    assert counter["bbox"] == [1987, 967, 2087, 1045] and counter["kind"] == "item"
    assert dev.scenes["puzzle_board"]["puzzle"]["kind"] == "sliding_block"


@pytest.mark.parametrize("unknown_kinds", [False, True])
@pytest.mark.parametrize("id_noise", [0.0, 0.3])
def test_solved_without_touching_a_trap(cfg_path, unknown_kinds, id_noise):
    result, dev = _run(cfg_path, unknown_kinds, id_noise)
    assert result.solved
    assert "forbidden" not in dev.history                       # menu / hint / counter / shop never opened
    traps = _traps(dev)
    hits = [(scene, hit) for scene, _, _, hit in dev.tap_log]
    assert not [h for h in hits if h in traps]
    assert ("puzzle_board", "board") not in hits                # never tapped on the unreadable board
    assert not [(x, y) for scene, x, y, _ in dev.tap_log if scene == "puzzle_board"
                for b in _decoys(dev) if b[0] <= x <= b[2] and b[1] <= y <= b[3]]
    assert "puzzle_board" in dev.history                        # it did go in, and left
    assert result.skill_counts.get("leave_puzzle", 0) >= 1


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_other_noise_seeds_also_safe(cfg_path, seed):
    result, dev = _run(cfg_path, True, 0.3, seed)
    assert result.solved and "forbidden" not in dev.history
