"""Goal Manager (Member 4): turns world state into the current Goal (never writes memory).

The goal is what the LLM router and the logs see as "what the agent is trying to do now"; it is
derived from the same views the skills use (see ``classify``).
"""

from __future__ import annotations

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.memory.world_model import WorldModel

from .classify import Situation, classify
from .memory_view import object_name

_EXPLORE_REASON = {
    Situation.FRONTIER: "untried objects here",
    Situation.FRONTIER_ELSEWHERE: "untried objects in another room",
    Situation.NOTHING_NEW: "nothing new found yet",
}


class GoalManager:
    def current(self, world: WorldModel) -> Goal:
        situation = classify(world)
        if situation == Situation.PUZZLE_ON_SCREEN:
            return Goal(kind=GoalKind.SOLVE, target=world.puzzle_kind, priority=3, reason="puzzle visible")
        if situation == Situation.ITEM_IN_HAND:
            best = candidate_pairs(world, limit=1)[0]
            where = "" if best.scene_id == world.scene_id else " (in another room)"
            target = f"{best.item} on {object_name(world, best.scene_id, best.target_id)}{where}"
            return Goal(kind=GoalKind.OPEN, target=target, priority=2, reason="an item may fit a target")
        return Goal(kind=GoalKind.EXPLORE, priority=1, reason=_EXPLORE_REASON[situation])
