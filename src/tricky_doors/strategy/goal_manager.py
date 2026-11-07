"""Goal Manager (Member 4): turns world state into the current Goal (never writes memory)."""

from __future__ import annotations

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.memory.world_model import WorldModel

from .classify import Situation, classify


class GoalManager:
    def current(self, world: WorldModel) -> Goal:
        situation = classify(world)
        if situation == Situation.PUZZLE_ON_SCREEN:
            return Goal(kind=GoalKind.SOLVE, target=world.puzzle_kind, priority=3, reason="puzzle visible")
        if situation == Situation.ITEM_IN_HAND:
            return Goal(kind=GoalKind.OPEN, priority=2, reason="untried item/target pairs")
        return Goal(kind=GoalKind.EXPLORE, priority=1, reason=situation.value)
