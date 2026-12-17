"""A key that perception never detects is found by sweeping the close-up (issue #89).

``MimicSweep`` below is NOT Member 4's sweep skill and is not part of the repository's code. It is the
smallest skill that uses ``sweep_cells`` the way the interface note suggests, to show that the cells
reach an undetected object. M4 writes the real skill and the router wiring.
"""

from __future__ import annotations

import yaml

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SolverSkill
from tricky_doors.core.config import load_config
from tricky_doors.exploration.sweep import is_closeup, sweep_cells, sweep_remaining, untried_objects
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.simulator import SCENARIO_DIR, SimDevice


class MimicSweep(SolverSkill):
    """Test only. Eligible in a close-up once the detected objects are used up and cells remain."""

    name = "mimic_sweep"

    def __init__(self, passes: int = 1) -> None:
        super().__init__()
        self.opts = {"sweep_passes": passes}
        self.tapped: dict[str, list[tuple[int, int]]] = {}

    def _args(self, world: WorldModel):
        here = world.scene_id or ""
        return here, self.opts, self.tapped.get(here, [])

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        here, opts, points = self._args(world)
        found = any(a.outcome.startswith("gained:") for a in world.state.attempts)
        return (not found and is_closeup(world, here) and not untried_objects(world, here, opts)
                and sweep_remaining(world, here, opts, points) > 0)

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        here, opts, points = self._args(world)
        cell = sweep_cells(world, here, opts, points)[0]
        self.tapped.setdefault(here, []).append(cell.xy)
        return Proposal(actions=[Action(kind=ActionKind.TAP, xy=cell.xy)], rationale=f"sweep {cell.xy}")


def _run(scenario_path: str | None = None, passes: int | None = None, id_noise: float = 0.0, max_steps: int = 120):
    device = {"kind": "sim", "options": {"scenario": "sweep_closeup"}}
    if scenario_path:
        device = {"kind": "sim", "options": {"path": scenario_path}}
    base = load_config("configs/default.yaml")
    over = {"device": device, "perception": {"kind": "sim", "options": {"id_noise": id_noise}},
            "run": {"max_steps": max_steps, "stuck_after": 1000}}       # a sweep is many taps without new info
    if passes is not None:
        over["router"] = {"skill_priority": ["mimic_sweep", *base.router.skill_priority]}
    cfg = load_config("configs/default.yaml", over)
    parts = build(cfg)
    mimic = MimicSweep(passes or 1)
    if passes is not None:
        parts.skills["mimic_sweep"] = mimic
    return Agent(cfg, parts, None).run(), parts, mimic


def test_the_key_is_never_reported():
    dev = SimDevice("sweep_closeup")
    dev.scene = "desk_closeup"
    assert "key" not in [h["id"] for h in dev.screenshot()["hotspots"]]
    dev.tap(1743, 827)                                              # but it answers a tap at the right place
    assert dev.inventory == ["key"]


def test_without_a_sweep_the_level_cannot_be_solved():
    result, parts, _ = _run(max_steps=80)
    assert not result.solved and "key" not in parts.world.inventory


def test_a_sweep_over_the_closeup_finds_the_undetected_key():
    result, parts, mimic = _run(passes=1)
    assert result.solved and result.skill_counts.get("mimic_sweep", 0) >= 1
    assert parts.device.history.count("desk_closeup") == 1
    taps = mimic.tapped["desk_closeup"]
    assert taps[-1] == (1743, 827) and len(taps) < 24               # centre-out: found before the grid is done
    hud = [(2106, 946, 2226, 1064), (170, 946, 290, 1064), (1854, 945, 1970, 1065), (2126, 0, 2324, 75)]
    assert not [(x, y) for x, y in taps if any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in hud)]
    assert all(scene != "forbidden" for scene in parts.device.history)


def test_the_sweep_also_works_with_unstable_ids():
    result, parts, mimic = _run(passes=1, id_noise=0.3)
    assert result.solved and mimic.tapped["desk_closeup"][-1][0] in range(1735, 1752)    # cells shift a few px


def test_a_small_key_between_first_pass_centres_needs_the_second_pass(tmp_path):
    spec = yaml.safe_load((SCENARIO_DIR / "sweep_closeup.yaml").read_text())
    key = next(h for h in spec["scenes"]["desk_closeup"]["hotspots"] if h["id"] == "key")
    key["bbox"] = [745, 445, 805, 500]                              # holds a second-pass centre, no first-pass one
    path = tmp_path / "offgrid.yaml"
    path.write_text(yaml.safe_dump(spec))
    one, parts1, m1 = _run(str(path), passes=1)
    assert not one.solved and len(m1.tapped["desk_closeup"]) == 24 - 1      # first pass done: 23 open cells
    two, parts2, m2 = _run(str(path), passes=2)
    assert two.solved and m2.tapped["desk_closeup"][-1] == (775, 473)
    assert len(m2.tapped["desk_closeup"]) > 23                              # only after the first pass
