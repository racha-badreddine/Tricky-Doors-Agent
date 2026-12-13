"""Shared rule: can the agent work on this puzzle? (used by leave_puzzle and exploration's frontier)."""

from __future__ import annotations

from .registries import SOLVERS


def puzzle_unsolvable(kind: str | None, board: bool) -> bool:
    """A puzzle solve_puzzle cannot handle: no solver registered for ``kind``, or no board was read.

    Same condition as ``SolvePuzzleSkill.can_run`` (kind in SOLVERS and puzzle_state with cell_xy).
    """
    return bool(kind) and (kind not in SOLVERS or not board)
