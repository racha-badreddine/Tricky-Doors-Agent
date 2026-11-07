"""B0 baseline skill (Member 4): the LLM picks a hotspot directly, with no structured memory."""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SolverSkill
from tricky_doors.core.registries import SKILLS
from tricky_doors.memory.world_model import WorldModel


@SKILLS.register("llm_direct")
class LLMDirectSkill(SolverSkill):
    name = "llm_direct"

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        return bool(world.hotspots())

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        ids = [h.id for h in world.hotspots()]
        prompt = f"Escape-room scene '{world.scene_id}'. Inventory: {world.inventory}. Pick one thing to tap."
        pick = self.ctx.llm.choose(prompt, ids) if self.ctx.llm else None
        pick = pick if pick in ids else ids[self.ctx.rng.randrange(len(ids))]
        return Proposal(actions=[Action(kind=ActionKind.TAP, target=pick)], rationale="llm baseline")
