"""Situation classification (Member 4): cheap, rule-based, no LLM."""

from __future__ import annotations

from enum import Enum

from tricky_doors.memory.world_model import WorldModel


class Situation(str, Enum):
    PUZZLE_ON_SCREEN = "puzzle_on_screen"
    ITEM_IN_HAND = "item_in_hand"
    FRONTIER = "frontier"
    NOTHING_NEW = "nothing_new"


def classify(world: WorldModel) -> Situation:
    if world.puzzle_kind:
        return Situation.PUZZLE_ON_SCREEN
    if world.inventory and any(
        world.pair_retry_allowed(item, h) for item in world.inventory for h in world.hotspots()
    ):
        return Situation.ITEM_IN_HAND
    if world.untried_hotspots():
        return Situation.FRONTIER
    return Situation.NOTHING_NEW
