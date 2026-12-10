"""Router (Member 4): picks WHICH skill runs. Re-evaluated only on events.

Modes (config ``router.kind``): ``rule`` = B1, ``llm`` = B2 (LLM ranks *eligible* skills only,
falls back to rules on abstain/invalid), ``fixed`` = always one skill (B0-style baselines).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tricky_doors.contracts.goals import Goal
from tricky_doors.contracts.skill import Event, SolverSkill
from tricky_doors.core.config import RouterCfg
from tricky_doors.core.protocols import LLMClient
from tricky_doors.core.registries import ROUTERS
from tricky_doors.memory.world_model import WorldModel

from . import memory_view


@dataclass
class Selection:
    skill: SolverSkill
    eligible: list[str]
    reason: str
    rerouted: bool = True


@dataclass
class _Base:
    skills: dict[str, SolverSkill]
    cfg: RouterCfg
    llm: LLMClient | None = None
    view_chars: int = 1500
    current: str | None = field(default=None, init=False)
    _last_eligible: set[str] = field(default_factory=set, init=False)

    def eligible(self, world: WorldModel, goal: Goal) -> list[str]:
        order = [n for n in self.cfg.skill_priority if n in self.skills]
        order += [n for n in self.skills if n not in order]
        return [n for n in order if self.skills[n].can_run(world, goal)]

    def select(self, world: WorldModel, goal: Goal, event: Event | None) -> Selection:
        elig = self.eligible(world, goal)
        if not elig:
            raise RuntimeError("no eligible skill: enable at least 'explore' in the config")
        newly_eligible = not set(elig) <= self._last_eligible
        self._last_eligible = set(elig)
        if event is None and self.current in elig and not newly_eligible:   # sticky until something happens
            return Selection(self.skills[self.current], elig, "sticky", rerouted=False)
        if event == Event.STUCK:
            choice, why = self._recover(world, goal, elig)
        else:
            choice, why = self.choose(world, goal, elig)
        self.current = choice
        return Selection(self.skills[choice], elig, why)

    def _recover(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        """STUCK: always switch to a *different* eligible skill, so a skill can never starve the others.

        Without this, a router that picked ``explore`` stays on it forever: stuck recovery would
        "switch" to ``explore`` again and the other skills were never offered.
        """
        others = [n for n in elig if n != self.current]
        if self.cfg.stuck_skill in others:
            return self.cfg.stuck_skill, "stuck recovery"
        if others:
            choice, why = self.choose(world, goal, others)
            return choice, f"stuck recovery -> {why}"
        return self.choose(world, goal, elig)           # the current skill is the only one eligible

    def choose(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        raise NotImplementedError


@ROUTERS.register("rule")
class RuleRouter(_Base):
    def choose(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        return elig[0], "priority order"


@ROUTERS.register("fixed")
class FixedRouter(_Base):
    def choose(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        name = self.cfg.fixed_skill or elig[0]
        if name not in self.skills:
            raise KeyError(f"fixed_skill '{name}' is not enabled")
        return name, "fixed"


@ROUTERS.register("llm")
class LLMRouter(_Base):
    def choose(self, world: WorldModel, goal: Goal, elig: list[str]) -> tuple[str, str]:
        if len(elig) == 1 or self.llm is None:
            return elig[0], "only option" if len(elig) == 1 else "no llm"
        prompt = memory_view.render(world, goal, self.view_chars) + "\nWhich skill should run next?"
        answer = self.llm.choose(prompt, elig)
        if answer in elig:                  # the LLM can only choose among eligible skills
            return answer, "llm"
        return elig[0], "llm abstained/invalid -> priority order"


def build_router(cfg: RouterCfg, skills: dict[str, SolverSkill], llm: Any, view_chars: int) -> _Base:
    return ROUTERS.create(cfg.kind, skills=skills, cfg=cfg, llm=llm, view_chars=view_chars)
