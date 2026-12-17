"""solve_puzzle skill (Member 5): dispatch to a registered solver, return taps for each move.

Contract: ``world.puzzle_state`` holds the parsed board plus ``cell_xy`` (cell key -> [x, y]);
a solver is ``solve(state) -> list[cell key] | None``.
"""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SolverSkill
from tricky_doors.core.registries import SKILLS, SOLVERS
from tricky_doors.memory.world_model import WorldModel


@SKILLS.register("solve_puzzle")
class SolvePuzzleSkill(SolverSkill):
    name = "solve_puzzle"

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        kind, state = world.puzzle_kind, world.state.puzzle_state
        return bool(kind and kind in SOLVERS and state and "cell_xy" in state)

    def estimate_cost(self, world: WorldModel, goal: Goal) -> float:
        return 10.0

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        if not self.can_run(world, goal):
            return Proposal(actions=[Action(kind=ActionKind.WAIT)], rationale="no compatible solver state")
        state = world.state.puzzle_state or {}
        moves = SOLVERS.get(world.puzzle_kind or "")(state)
        if not moves:
            return Proposal(actions=[Action(kind=ActionKind.WAIT)], rationale="solver found no solution")
        actions = [Action(kind=ActionKind.TAP, xy=tuple(state["cell_xy"][m])) for m in moves]
        return Proposal(actions=actions, rationale=f"{world.puzzle_kind}: {len(moves)} moves")
