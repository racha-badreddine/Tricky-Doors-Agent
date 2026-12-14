"""Situation classification (Member 4): cheap, rule-based, no LLM.

It uses what the skills themselves see, so the goal matches what the agent can actually do:

* an item/target pair exists only if Member 3's ranking (``candidate_pairs``, the one ``investigate``
  acts on) offers one: HUD controls and pairs already tried in the same context do not count;
* untried objects are exploration's (``exploration.scoring.untried``): menu / hint / shop and other HUD
  controls are never "untried", and an object re-detected under a new id counts as tried.
"""

from __future__ import annotations

from enum import Enum

from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.frontier import frontier_scenes
from tricky_doors.exploration.scoring import explore_options, untried
from tricky_doors.memory.world_model import WorldModel


class Situation(str, Enum):
    PUZZLE_ON_SCREEN = "puzzle_on_screen"
    ITEM_IN_HAND = "item_in_hand"
    FRONTIER = "frontier"            # untried objects here
    FRONTIER_ELSEWHERE = "frontier_elsewhere"   # nothing new here, but other known rooms have untried objects
    NOTHING_NEW = "nothing_new"


def classify(world: WorldModel) -> Situation:
    if world.puzzle_kind:
        return Situation.PUZZLE_ON_SCREEN
    if world.inventory and candidate_pairs(world, limit=1):
        return Situation.ITEM_IN_HAND
    opts = explore_options()
    here = world.scene_id or ""
    if untried(world, here, opts):
        return Situation.FRONTIER
    if any(s != here for s in frontier_scenes(world, opts)):
        return Situation.FRONTIER_ELSEWHERE
    return Situation.NOTHING_NEW
