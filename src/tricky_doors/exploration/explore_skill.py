"""Explore skill (Member 3): tap untried hotspots; otherwise walk to the nearest frontier."""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SolverSkill
from tricky_doors.core.registries import SKILLS
from tricky_doors.memory.world_model import WorldModel

from .frontier import frontier_scenes
from .navigation import first_hop
from .scoring import hotspot_score


@SKILLS.register("explore")
class ExploreSkill(SolverSkill):
    name = "explore"

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        return bool(world.hotspots())      # always eligible when anything is on screen

    def estimate_cost(self, world: WorldModel, goal: Goal) -> float:
        return 3.0

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        here = world.scene_id or ""
        untried = sorted(world.untried_hotspots(here), key=lambda h: -hotspot_score(world, h))
        if untried:
            return Proposal(
                actions=[Action(kind=ActionKind.TAP, target=untried[0].id)],
                rationale=f"untried hotspot '{untried[0].id}' in {here}",
            )
        for scene in frontier_scenes(world):
            hop = first_hop(world, here, scene)
            if hop:
                return Proposal(
                    actions=[Action(kind=ActionKind.TAP, target=hop)],
                    rationale=f"walking to frontier scene '{scene}' via '{hop}'",
                )
        # Nothing new: cycle through the least-tried hotspots (STUCK recovery relies on this).
        hs = sorted(world.hotspots(here), key=lambda h: (len(world.attempts_on(here, h.id)), -hotspot_score(world, h)))
        return Proposal(
            actions=[Action(kind=ActionKind.TAP, target=hs[0].id)] if hs else [Action(kind=ActionKind.WAIT)],
            rationale="no frontier left; retrying best hotspot",
        )
