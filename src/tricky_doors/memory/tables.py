"""Plain state tables. Only WorldModel.update() mutates them."""

from __future__ import annotations

from pydantic import BaseModel, Field

from tricky_doors.contracts.facts import Fact
from tricky_doors.contracts.observation import Hotspot


class SceneRecord(BaseModel):
    id: str
    hotspots: dict[str, Hotspot] = Field(default_factory=dict)
    visits: int = 0
    first_step: int = 0


class Attempt(BaseModel):
    step: int
    scene_id: str
    target: str
    item: str | None
    outcome: str               # "no_change" | "changed" | "moved:<scene>" | "gained:<item>"
    context: str               # memory.ids.context_sig at the time


class Clue(BaseModel):
    step: int
    scene_id: str
    text: str


class WorldState(BaseModel):
    step: int = 0
    scene_id: str | None = None
    scenes: dict[str, SceneRecord] = Field(default_factory=dict)
    inventory: list[str] = Field(default_factory=list)
    attempts: list[Attempt] = Field(default_factory=list)
    transitions: dict[str, str] = Field(default_factory=dict)   # "scene/hotspot" -> scene
    facts: dict[str, Fact] = Field(default_factory=dict)        # "subject|predicate" -> Fact
    clues: list[Clue] = Field(default_factory=list)
    puzzle_kind: str | None = None
    puzzle_state: dict | None = None
    solved_puzzles: list[str] = Field(default_factory=list)
    opened: list[str] = Field(default_factory=list)          # targets unlocked THIS episode
