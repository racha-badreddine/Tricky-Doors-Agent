"""leave_puzzle (Member 4): get out of a puzzle the agent cannot solve, instead of tapping around in it.

Eligible when a puzzle is open (``puzzle_kind`` is set) that ``solve_puzzle`` cannot handle: no solver
is registered for that kind, or perception did not read a board (``puzzle_state`` with ``cell_xy``).
It taps the on-screen back control; without one it sends the Android back key (``ActionKind.BACK``).
The rule and the actions are exploration's (``unsolvable_open_puzzle``, ``leave_puzzle_proposal``), which
explore also uses when it is forced on STUCK, so both skills leave a puzzle the same way.

Memory keeps the puzzle kind per scene, and exploration's frontier skips such scenes
(``puzzle_unsolvable``), so the agent does not walk straight back in. Once a solver exists and a board
is read, the scene is solvable again and both rules lift by themselves.
"""

from __future__ import annotations

from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SolverSkill, Termination
from tricky_doors.core.registries import SKILLS, SOLVERS
from tricky_doors.exploration.explore_skill import leave_puzzle_proposal, unsolvable_open_puzzle
from tricky_doors.memory.world_model import WorldModel


@SKILLS.register("leave_puzzle")
class LeavePuzzleSkill(SolverSkill):
    name = "leave_puzzle"

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        kind = unsolvable_open_puzzle(world)
        return kind is not None and bool(leave_puzzle_proposal(world, kind).actions)

    def explain(self, world: WorldModel, goal: Goal) -> str:
        kind = world.puzzle_kind
        why = "no solver for it" if kind not in SOLVERS else "its board could not be read"
        return f"a '{kind}' puzzle is open and {why}"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        return leave_puzzle_proposal(world, world.puzzle_kind or "")

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        left = feedback.scene_after != feedback.scene_before or not world.puzzle_kind
        return Termination.DONE if left else Termination.FAILED
