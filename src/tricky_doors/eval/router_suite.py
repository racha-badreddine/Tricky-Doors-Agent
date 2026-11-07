"""Router test suite (Member 4): situations -> expected skill. Cases live in tests/router_situations.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from tricky_doors.app.build import build
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.contracts.skill import Event
from tricky_doors.core.config import load_config
from tricky_doors.strategy.goal_manager import GoalManager


def run_suite(config_path: str, cases_path: str) -> list[tuple[str, str, str]]:
    """Return (case name, expected, got) for every case."""
    cfg = load_config(config_path)
    cases: list[dict[str, Any]] = yaml.safe_load(Path(cases_path).read_text(encoding="utf-8"))
    results = []
    for case in cases:
        parts = build(cfg)
        world = parts.world
        obs = Observation(
            step=1,
            scene_id=case["scene"],
            hotspots=[Hotspot(id=h, bbox=(0, 0, 10, 10), kind="door") for h in case["hotspots"]],
            inventory=[InventoryItem(id=i, xy=(10, 10)) for i in case.get("inventory", [])],
            puzzle_kind=case.get("puzzle_kind"),
            puzzle_state=case.get("puzzle_state"),
        )
        world.update(observation=obs)
        for target, outcome_changed in case.get("tapped", {}).items():
            world.update(
                feedback=Feedback(
                    step=1, action=Action(kind=ActionKind.TAP, target=target), scene_before=case["scene"],
                    scene_after=case["scene"], changed=bool(outcome_changed),
                )
            )
        goal = GoalManager().current(world)
        got = parts.router.select(world, goal, Event.START).skill.name
        results.append((case["name"], case["expected"], got))
    return results
