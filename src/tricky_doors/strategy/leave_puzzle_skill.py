"""leave_puzzle (Member 4): get out of a puzzle the agent cannot solve, instead of tapping around in it.

Eligible when a puzzle is open (``puzzle_kind`` is set) that ``solve_puzzle`` cannot handle: no solver
is registered for that kind, or perception did not read a board (``puzzle_state`` with ``cell_xy``).
It taps the on-screen back control; without one it sends the Android back key (``ActionKind.BACK``).

Memory keeps the puzzle kind per scene, and exploration's frontier skips such scenes
(``puzzle_unsolvable``), so the agent does not walk straight back in. Once a solver exists and a board
is read, the scene is solvable again and both rules lift by themselves.
"""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SolverSkill, Termination
from tricky_doors.core.puzzles import puzzle_unsolvable
from tricky_doors.core.registries import SKILLS, SOLVERS
from tricky_doors.exploration.scoring import is_back
from tricky_doors.memory.world_model import WorldModel


def _open_puzzle(world: WorldModel) -> tuple[str | None, bool]:
    state = world.state.puzzle_state
    return world.puzzle_kind, bool(state and "cell_xy" in state)


@SKILLS.register("leave_puzzle")
class LeavePuzzleSkill(SolverSkill):
    name = "leave_puzzle"

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        return puzzle_unsolvable(*_open_puzzle(world))

    def explain(self, world: WorldModel, goal: Goal) -> str:
        kind, board = _open_puzzle(world)
        why = "no solver for it" if kind not in SOLVERS else "its board could not be read"
        return f"a '{kind}' puzzle is open and {why}"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        kind, _ = _open_puzzle(world)
        back = next((h for h in world.hotspots() if is_back(h)), None)
        if back is not None:
            return Proposal(actions=[Action(kind=ActionKind.TAP, target=back.id)],
                            rationale=f"leave unsolvable '{kind}' puzzle via '{back.id}'",
                            expected="the puzzle closes")
        return Proposal(actions=[Action(kind=ActionKind.BACK)],
                        rationale=f"leave unsolvable '{kind}' puzzle with the back key",
                        expected="the puzzle closes")

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        left = feedback.scene_after != feedback.scene_before or not world.puzzle_kind
        return Termination.DONE if left else Termination.FAILED
