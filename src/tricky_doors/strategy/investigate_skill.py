from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SolverSkill, Termination
from tricky_doors.core.registries import SKILLS
from tricky_doors.exploration.scoring import pair_score
from tricky_doors.memory.world_model import WorldModel


@SKILLS.register("investigate")
class InvestigateSkill(SolverSkill):
    name = "investigate"

    def _candidates(self, world: WorldModel) -> list[tuple[float, str, str]]:
        here = world.scene_id or ""
        min_score = float(self.options.get("min_pair_score", 0.5))
        out = []
        for item in world.inventory:
            for h in world.hotspots(here):
                s = pair_score(world, here, item, h)
                if s >= min_score and world.pair_retry_allowed(item, h):
                    out.append((s, item, h.id))
        return sorted(out, reverse=True)

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        return bool(self._candidates(world))

    def explain(self, world: WorldModel, goal: Goal) -> str:
        cands = self._candidates(world)
        if not cands:
            return ""
        score, item, target = cands[0]
        return f"{len(cands)} untried item/object pair(s); best: {item} on {target} (score {score:.2f})"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        _, item, target = self._candidates(world)[0]
        return Proposal(
            actions=[Action(kind=ActionKind.USE_ITEM, item=item, target=target)],
            rationale=f"try {item} on {target}",
            expected="scene change or state change",
        )

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        return Termination.DONE if feedback.changed else Termination.FAILED
