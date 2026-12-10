"""Explore skill (Member 3): tap the best untried hotspot; otherwise walk to the nearest frontier.

Options (``skills.explore`` in the config) are the scoring weights in ``scoring.DEFAULTS``.
Hotspots matching ``blocked_keywords`` (menu, hint, currency, shop...) are never tapped.
"""

from __future__ import annotations

from typing import Any

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SkillContext, SolverSkill
from tricky_doors.core.registries import SKILLS
from tricky_doors.memory.world_model import WorldModel

from .frontier import frontier_scenes
from .navigation import first_hop
from .scoring import candidates, explore_options, hotspot_score, untried


@SKILLS.register("explore")
class ExploreSkill(SolverSkill):
    name = "explore"

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        super().__init__(ctx, **options)
        self.opts = explore_options(self.options)

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        return bool(world.hotspots())      # always eligible when anything is on screen

    def estimate_cost(self, world: WorldModel, goal: Goal) -> float:
        return 3.0

    def _best(self, world: WorldModel, here: str, spots: list) -> Any:
        # max() keeps the first of equal scores, so ties follow perception order (deterministic).
        return max(spots, key=lambda h: hotspot_score(world, h, self.opts, here))

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        here = world.scene_id or ""
        fresh = untried(world, here, self.opts)
        if fresh:
            h = self._best(world, here, fresh)
            return Proposal(
                actions=[Action(kind=ActionKind.TAP, target=h.id)],
                rationale=f"untried hotspot '{h.id}' in {here}",
            )
        for scene in frontier_scenes(world, self.opts):
            hop = first_hop(world, here, scene)
            if hop:
                return Proposal(
                    actions=[Action(kind=ActionKind.TAP, target=hop)],
                    rationale=f"walking to frontier scene '{scene}' via '{hop}'",
                )
        # Nothing new: retry the best (= least tried) safe hotspot (STUCK recovery relies on this).
        safe = candidates(world, here, self.opts)
        if not safe:
            return Proposal(actions=[Action(kind=ActionKind.WAIT)], rationale="only blocked ui on screen")
        h = self._best(world, here, safe)
        return Proposal(
            actions=[Action(kind=ActionKind.TAP, target=h.id)],
            rationale="no frontier left; retrying best hotspot",
        )
