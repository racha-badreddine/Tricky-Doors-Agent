"""trap: the obvious key is a decoy and a clue names the right container (issue #84, B1 vs B2).

``ClueFollower`` below is NOT a real LLM. It is a fixed rule that stands in for the LLM client: when
the prompt's ``Clues:`` line names an object from its ``Untried here`` list, it answers ``explore``,
otherwise the first option. It only shows the opportunity a router that follows the clue can take;
it says nothing about whether a real model sees it. Member 4 measures real models (see the PR).
"""

from __future__ import annotations

import re

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import ActionKind
from tricky_doors.core.config import load_config
from tricky_doors.exploration.scoring import explore_options, untried
from tricky_doors.sim.simulator import SimDevice, SimPerceiver

CLUE = "The real key is in the blue vase."
TRAPS = ["wall_safe", "padlocked_chest", "cabinet_keyhole"]
DECOY = "golden_key"


def _parts(cfg_path, config: str, unknown_kinds: bool):
    cfg = load_config(cfg_path(config), {
        "device": {"kind": "sim", "options": {"scenario": "trap"}},
        "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds}},
    })
    return cfg, build(cfg)


def _decoy_uses(world) -> int:
    return sum(a.item == DECOY for a in world.state.attempts)


# ------------------------------------------------------------------ the scenario itself
def _tap(dev: SimDevice, hid: str) -> None:
    x1, y1, x2, y2 = next(h["bbox"] for h in dev.screenshot()["hotspots"] if h["id"] == hid)
    dev.tap((x1 + x2) // 2, (y1 + y2) // 2)


def _use(dev: SimDevice, item: str, hid: str) -> None:
    dev.tap(*next(i["xy"] for i in dev.screenshot()["inventory"] if i["id"] == item))
    _tap(dev, hid)


def _with_decoy() -> SimDevice:
    dev = SimDevice("trap")
    _tap(dev, "glass_case")
    _tap(dev, DECOY)
    assert dev.inventory == [DECOY]
    return dev


def test_clue_reaches_observation_texts():
    dev = SimDevice("trap")
    assert SimPerceiver().observe(dev.screenshot(), 0).texts == []
    _tap(dev, "note")
    assert SimPerceiver().observe(dev.screenshot(), 1).texts == [CLUE]


@pytest.mark.parametrize("target", [*TRAPS, "exit_door"])
def test_decoy_opens_nothing(target):
    dev = _with_decoy()
    _use(dev, DECOY, target)
    assert dev.scene == "room" and not dev.unlocked
    assert next(h for h in dev.screenshot()["hotspots"] if h["id"] == target)["state"] == "locked"


def test_vase_key_opens_the_exit():
    dev = _with_decoy()
    _tap(dev, "blue_vase")
    _use(dev, "brass_key", "exit_door")
    assert dev.is_done()


# ------------------------------------------------------------------ B1 (rule router)
@pytest.mark.parametrize("unknown_kinds", [False, True])
def test_b1_solves_but_tries_the_decoy_everywhere(cfg_path, unknown_kinds):
    cfg, parts = _parts(cfg_path, "default", unknown_kinds)
    r = Agent(cfg, parts, None).run()
    assert r.solved and r.steps <= 100
    tried = {a.target for a in parts.world.state.attempts if a.item == DECOY}
    assert set(TRAPS) | {"exit_door"} <= tried            # the decoy went to every trap and to the door
    assert CLUE in [c.text for c in parts.world.clues()]


@pytest.mark.parametrize("unknown_kinds", [False, True])
def test_decision_point_when_the_decoy_is_picked_up(cfg_path, unknown_kinds, monkeypatch):
    """The scenario relies on hotspot order and explore weights. When the decoy enters the inventory:
    the clue is known, only the exit door and the vase were never tapped, and explore's next tap is
    one of them. If the weights or the YAML order change and this breaks, this test fails."""
    cfg, parts = _parts(cfg_path, "default", unknown_kinds)
    seen: dict = {}
    select = parts.router.select

    def spy(world, goal, event):
        if DECOY in world.inventory and not seen:
            here = world.scene_id
            tapped = {a.target for a in world.state.attempts if a.scene_id == here}
            seen["never_tapped"] = {h.id for h in world.hotspots()} - tapped
            seen["untried"] = {h.id for h in untried(world, here, explore_options())}
            seen["clues"] = [c.text for c in world.clues()]
            proposal = parts.skills["explore"].propose(world, goal)
            seen["explore_next"] = [a.target for a in proposal.actions if a.kind == ActionKind.TAP]
            seen["eligible"] = parts.router.eligible(world, goal)
        return select(world, goal, event)

    monkeypatch.setattr(parts.router, "select", spy)
    assert Agent(cfg, parts, None).run().solved
    assert seen["clues"] == [CLUE]
    assert "blue_vase" in seen["never_tapped"]
    assert seen["never_tapped"] <= {"exit_door", "blue_vase"}
    assert seen["untried"] - {"glass_case"} <= {"exit_door", "blue_vase"}   # glass case: opened once, retried once
    assert seen["explore_next"] and seen["explore_next"][0] in {"exit_door", "blue_vase"}
    assert {"investigate", "explore"} <= set(seen["eligible"])                # a real choice for the router


# ------------------------------------------------------------------ B2 opportunity (not a real LLM)
class ClueFollower:
    """NOT a real LLM: a fixed rule in the LLM client's place (see the module docstring).

    ``explore`` when the prompt's clue names an untried object here, else the first option.
    """

    def __init__(self) -> None:
        self.calls = 0
        self.followed = 0
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls += 1
        return ""

    def choose(self, prompt: str, options: list[str]) -> str | None:
        self.calls += 1
        self.prompts.append(prompt)
        clues = re.search(r"^Clues: (.*)$", prompt, re.M)
        fresh = re.search(r"^Untried here \(\d+\): (.*)$", prompt, re.M)
        if clues and fresh and "explore" in options:
            names = [n.strip().casefold() for n in fresh.group(1).split(",")]
            if any(n and n != "none" and n in clues.group(1).casefold() for n in names):
                self.followed += 1
                return "explore"
        return options[0] if options else None


@pytest.mark.parametrize("unknown_kinds", [False, True])
def test_a_clue_following_router_takes_the_short_way(cfg_path, unknown_kinds):
    """Shows the opportunity only: the LLM router's prompt carries the clue, and a router that follows
    it is faster than B1. ClueFollower is a rule, not a model."""
    cfg, b1 = _parts(cfg_path, "default", unknown_kinds)
    r1 = Agent(cfg, b1, None).run()
    cfg2, b2 = _parts(cfg_path, "eval_b2", unknown_kinds)
    assert cfg2.router.kind == "llm"
    b2.router.llm = llm = ClueFollower()
    r2 = Agent(cfg2, b2, None).run()
    assert r2.solved and llm.followed >= 1
    assert any(f"Clues: {CLUE}" in p and "blue vase" in p for p in llm.prompts)
    assert r2.steps < r1.steps and _decoy_uses(b2.world) < _decoy_uses(b1.world)
