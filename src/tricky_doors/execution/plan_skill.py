"""plan_dependency skill (Member 5): executes plans produced by planning/dependency_planner.py.

With ``llm_hints: true`` (B2 arm "hints", strategy/llm_pairs.py) it also asks the LLM, once per new item, which
known objects to try the item on, stores the answers in memory as LLM hypotheses, and follows them after the
verified plans: walk to the object, use the item. Options: ``llm_hints`` (false), ``hint_max_calls`` (24),
``hint_per_item`` (3), ``hint_refresh_objects`` (6).
"""

from __future__ import annotations

from typing import Any

from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SkillContext, SolverSkill, Termination
from tricky_doors.core.registries import SKILLS
from tricky_doors.memory.world_model import WorldModel

from .planning.dependency_planner import next_hint_step, next_planned_action

OWN: dict[str, Any] = {"llm_hints": False, "hint_max_calls": 24, "hint_per_item": 3, "hint_refresh_objects": 6}


@SKILLS.register("plan_dependency")
class PlanDependencySkill(SolverSkill):
    name = "plan_dependency"

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        super().__init__(ctx, **options)
        unknown = set(options) - set(OWN)
        if unknown:
            raise ValueError(f"unknown plan_dependency options {sorted(unknown)}; allowed: {sorted(OWN)}")
        self.own = {**OWN, **options}
        self.asker = None
        if self.own["llm_hints"]:
            from tricky_doors.strategy.llm_pairs import HintAsker  # noqa: PLC0415 (only for the hints arm)

            self.asker = HintAsker(self.ctx.llm, max_calls=int(self.own["hint_max_calls"]),
                                   per_item=int(self.own["hint_per_item"]),
                                   refresh_objects=int(self.own["hint_refresh_objects"]))
            self.description = ("follow a verified plan if memory has one; else try an item on an object the LLM "
                                "suggested for it, walking there if needed")
        self.given_up: set[str] = set()      # LLM ideas whose object was not there on arrival
        self._idea: str | None = None        # the idea the last proposal followed
        self._logged = 0                     # asker.log entries already handed to the step log

    def _step(self, world: WorldModel):
        action = next_planned_action(world)
        if action is not None:
            return action, "known unlock from memory", None
        if self.asker is None:
            return None
        return next_hint_step(world, self.given_up)

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        if self.asker is not None:
            self.asker.refresh_now(world)    # asks the LLM only for a new item (or many new objects)
        return self._step(world) is not None

    def explain(self, world: WorldModel, goal: Goal) -> str:
        step = self._step(world)
        return step[1] if step else ""

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        step = self._step(world)
        if step is None:
            self._idea = None
            return Proposal(actions=[], rationale="no plan step", expected="state change")
        action, why, self._idea = step
        return Proposal(actions=[action], rationale=why, expected="state change")

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        if self._idea is not None and feedback.action.item is None and feedback.scene_after == feedback.scene_before:
            # a hop toward the idea's room that did not move us: give that idea up
            self.given_up.add(self._idea)
            return Termination.FAILED
        if feedback.action.item is not None:
            if self._idea is not None:
                # an idea is tried once: memory allows a retry when the inventory changed, the LLM idea does not
                # (a sim run walked back to try the same idea again after a new item arrived)
                self.given_up.add(self._idea)
            return Termination.DONE if feedback.changed else Termination.FAILED
        return Termination.CONTINUE

    def pop_llm_events(self) -> list[dict[str, Any]]:
        """The LLM questions asked since the last call (the agent logs them with the step)."""
        if self.asker is None:
            return []
        out = self.asker.log[self._logged:]
        self._logged = len(self.asker.log)
        return [{"arm": "hints", **e} for e in out]

    def status(self, world: WorldModel) -> str | None:
        if self.asker is None or not self.asker.log:
            return None
        last = self.asker.log[-1]
        return f"plan_dependency: the LLM's ideas for the newest item: {', '.join(last['picks']) or 'none'}"
