from __future__ import annotations

from typing import Any

from tricky_doors.contracts.goals import Goal
from tricky_doors.memory.world_model import WorldModel

DESCRIPTIONS: dict[str, str] = {
    "explore": "tap objects not tried yet, or walk to a room that still has untried objects",
    "investigate": "use an inventory item on an object (e.g. a key on a lock)",
    "plan_dependency": "follow a plan built from verified facts: fetch the item that opens a known lock, then use it",
    "solve_puzzle": "solve the open mini-game (board puzzle) with an exact solver",
    "enter_code": "type a code read from a clue on the visible keypad",
    "leave_puzzle": "leave a puzzle the agent cannot solve (no solver, or its board was not read)",
    "llm_direct": "let the language model pick an object to tap directly",
}


def describe(name: str, skill: Any) -> str:
    return str(getattr(skill, "description", "") or DESCRIPTIONS.get(name, "no description"))


def explain(name: str, skill: Any, world: WorldModel, goal: Goal) -> str:
    """Why this skill is eligible in the current state (short, one line)."""
    own = getattr(skill, "explain", None)
    if callable(own):
        try:
            text = own(world, goal)
        except Exception:  # noqa: BLE001 (an explanation must never break routing)
            text = ""
        if text:
            return str(text)
    if name == "explore":                         # what explore itself sees (HUD out, re-ids matched)
        from tricky_doors.exploration.frontier import frontier_scenes  # noqa: PLC0415
        from tricky_doors.exploration.scoring import explore_options, untried  # noqa: PLC0415

        opts = explore_options(getattr(skill, "options", None))
        here = len(untried(world, world.scene_id or "", opts))
        others = [s for s in frontier_scenes(world, opts) if s != world.scene_id]
        return f"{here} untried object(s) here; {len(others)} other known room(s) with untried objects"
    if name == "solve_puzzle":
        return f"a '{world.puzzle_kind}' puzzle is open and a solver for it exists"
    if name == "plan_dependency":
        from tricky_doors.execution.planning.dependency_planner import next_planned_action  # noqa: PLC0415

        action = next_planned_action(world)
        return f"memory holds a verified plan; next step: {action.describe()}" if action else "a verified plan exists"
    return "eligible"
