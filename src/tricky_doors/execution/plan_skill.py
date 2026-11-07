"""plan_dependency skill (Member 5): executes plans produced by planning/dependency_planner.py."""

from __future__ import annotations

from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Proposal, SolverSkill
from tricky_doors.core.registries import SKILLS
from tricky_doors.memory.world_model import WorldModel

from .planning.dependency_planner import next_planned_action


@SKILLS.register("plan_dependency")
class PlanDependencySkill(SolverSkill):
    name = "plan_dependency"

    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        return next_planned_action(world) is not None

    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        action = next_planned_action(world)
        actions = [action] if action else []
        return Proposal(actions=actions, rationale="known unlock from memory", expected="state change")
