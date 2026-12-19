"""Investigate (Member 4): try an inventory item on the most promising target, walking there if needed.

The ranking is Member 3's ``exploration.candidates.candidate_pairs``: (item, target) pairs over every
discovered scene, scored by "looks locked", item/target affinity and distance. This skill acts on it:

* best pair in the current scene -> ``USE_ITEM`` (select the item, tap the target);
* best pair in another scene -> one ``TAP`` on the first hop of the known path there (the router
  re-plans after the move, so the next step is chosen with fresh information).

Options: those of ``candidates.DEFAULTS`` (``affinity``, ``affinity_bonus``, ``locked_bonus``,
``distance_penalty``, ``min_score``, ``infer_back`` ...), plus ``walk`` (default true; false = only
targets in the current scene, the earlier behaviour) and ``min_pair_score`` (old name of ``min_score``).
"""

from __future__ import annotations

from typing import Any

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SkillContext, SolverSkill, Termination
from tricky_doors.core.registries import SKILLS
from tricky_doors.exploration.candidates import Candidate, candidate_options, candidate_pairs
from tricky_doors.exploration.navigation import first_hop
from tricky_doors.memory.world_model import WorldModel


@SKILLS.register("investigate")
class InvestigateSkill(SolverSkill):
    name = "investigate"

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        super().__init__(ctx, **options)
        opts = dict(options)
        self.walk = bool(opts.pop("walk", True))
        if "min_pair_score" in opts:                    # configs written before the candidate ranking
            opts.setdefault("min_score", opts.pop("min_pair_score"))
        self.opts = candidate_options(opts)

    def _best(self, world: WorldModel) -> tuple[Candidate, str | None] | None:
        """Best pair we can act on now, with the hop to take toward it (None = it is here)."""
        here = world.scene_id or ""
        for c in candidate_pairs(world, limit=10, options=self.opts):
            if c.scene_id == here:
                return c, None
            if not self.walk:
                continue
            hop = first_hop(world, here, c.scene_id, infer_back=bool(self.opts["infer_back"]))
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
        where = "here" if c.distance == 0 else f"in {c.scene_id} ({c.distance} room(s) away)"
        from tricky_doors.strategy.memory_view import item_name, object_name  # noqa: PLC0415 (no import cycle)

        target = object_name(world, c.scene_id, c.target_id)
        return f"best: {item_name(world, c.item)} on {target} {where} (score {c.score:.2f}: {c.reason})"

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        best = self._best(world)
        if best is None:                                # the router checked can_run; stay safe anyway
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
            rationale=f"walk to {c.scene_id} via '{hop}' to try {c.item} on {c.target_id} ({c.reason})",
            expected=f"scene change toward {c.scene_id}",
        )

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        if feedback.action.kind == ActionKind.USE_ITEM:
            return Termination.DONE if feedback.changed else Termination.FAILED
        if feedback.scene_after != feedback.scene_before:
            return Termination.CONTINUE                 # one hop done; the router re-plans on NEW_INFO
        return Termination.FAILED
