"""investigate_v2 (Member 3): use the best ``candidate_pairs`` target, walking to it if needed.

Shows what ``exploration.candidates`` adds to Investigate (M4 owns ``strategy/investigate_skill.py``).
Enable it with ``plugins: [tricky_doors.exploration.investigate_v2]`` and ``skills.investigate_v2``
(see ``configs/m3_candidates.yaml``); options are those of ``candidates.DEFAULTS``.
"""

from __future__ import annotations

from typing import Any

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SkillContext, SolverSkill, Termination
from tricky_doors.core.registries import SKILLS
from tricky_doors.memory.world_model import WorldModel

from .candidates import Candidate, candidate_options, candidate_pairs
from .navigation import first_hop
from .spatial import remember


@SKILLS.register("investigate_v2")
class InvestigateV2Skill(SolverSkill):
    name = "investigate_v2"

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        super().__init__(ctx, **options)
        self.opts = candidate_options(self.options)

    def _best(self, world: WorldModel) -> tuple[Candidate, str | None] | None:
        """Best candidate we can act on now, with the hop to take (``None`` = it is here)."""
        here = world.scene_id or ""
        for c in candidate_pairs(world, limit=10, options=self.opts):
            if c.scene_id == here:
                return c, None
            hop = first_hop(world, here, c.scene_id, infer_back=bool(self.opts["infer_back"]),
                            threshold=float(self.opts["iou_threshold"]))
            if hop:
                return c, hop
        return None

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        return bool(world.inventory) and self._best(world) is not None

    def explain(self, world: WorldModel, goal: Goal) -> str:
        best = self._best(world)
        if best is None:
            return ""
        c, _ = best
        where = "here" if c.distance == 0 else f"in {c.scene_id} ({c.distance} hop(s) away)"
        return f"best: {c.item} on {c.target_id} {where} (score {c.score:.2f}: {c.reason})"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        remember(world)                        # box record for re-id'd hotspots (until M2's box history)
        best = self._best(world)
        if best is None:                       # can_run was checked by the router; stay safe anyway
            return Proposal(actions=[Action(kind=ActionKind.WAIT)], rationale="no candidate pair")
        c, hop = best
        if hop is None:
            return Proposal(
                actions=[Action(kind=ActionKind.USE_ITEM, item=c.item, target=c.target_id)],
                rationale=f"try {c.item} on {c.target_id} ({c.reason})",
                expected="scene change or state change",
            )
        return Proposal(
            actions=[Action(kind=ActionKind.TAP, target=hop)],
            rationale=f"walking to {c.scene_id} via '{hop}' to try {c.item} on {c.target_id} ({c.reason})",
            expected=f"scene change toward {c.scene_id}",
        )

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        if feedback.action.kind == ActionKind.USE_ITEM:
            return Termination.DONE if feedback.changed else Termination.FAILED
        if feedback.scene_after != feedback.scene_before:
            return Termination.CONTINUE        # one hop done; the router re-plans on NEW_INFO
        return Termination.FAILED
