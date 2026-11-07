"""The one interface every skill implements (Members 3, 4, 5 each ship skills)."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel

from .actions import Action
from .feedback import Feedback
from .goals import Goal

if TYPE_CHECKING:
    from tricky_doors.core.protocols import LLMClient
    from tricky_doors.memory.world_model import WorldModel


class Termination(str, Enum):
    CONTINUE = "continue"
    DONE = "done"
    FAILED = "failed"


class Event(str, Enum):
    """Routing is re-evaluated only on these (not every step)."""

    START = "start"
    PUZZLE_DONE = "puzzle_done"
    SKILL_FAILED = "skill_failed"
    CONTRADICTION = "contradiction"
    NEW_INFO = "new_info"
    STUCK = "stuck"


class Proposal(BaseModel):
    actions: list[Action]
    rationale: str = ""
    expected: str = ""                 # what the skill expects to see after (verifier hint)


@dataclass
class SkillContext:
    """Shared services handed to every skill at construction time."""

    llm: LLMClient | None = None
    rng: random.Random = field(default_factory=lambda: random.Random(0))
    extras: dict[str, Any] = field(default_factory=dict)


class SolverSkill(ABC):
    name: ClassVar[str]

    def __init__(self, ctx: SkillContext | None = None, **options: Any) -> None:
        self.ctx = ctx or SkillContext()
        self.options = options

    @abstractmethod
    def can_run(self, world: WorldModel, goal: Goal) -> bool:
        """Eligibility gate. Must be cheap, side-effect free, and never call the LLM."""

    def estimate_cost(self, world: WorldModel, goal: Goal) -> float:
        """Rough expected number of actions; used for tie-breaks."""
        return 1.0

    @abstractmethod
    def propose(self, world: WorldModel, goal: Goal) -> Proposal:
        """Next action(s). Read-only on ``world``; never write memory from here."""

    def check_termination(self, world: WorldModel, feedback: Feedback) -> Termination:
        return Termination.CONTINUE
