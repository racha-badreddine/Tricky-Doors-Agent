"""Goals chosen by the Goal Manager; GoalChange events are how others influence it."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class GoalKind(str, Enum):
    EXPLORE = "explore"          # find new hotspots / scenes
    OPEN = "open"                # open a specific locked thing
    SOLVE = "solve"              # a puzzle is on screen
    ESCAPE = "escape"            # final objective


class Goal(BaseModel):
    kind: GoalKind
    target: str | None = None
    priority: int = 0
    reason: str = ""


class GoalChange(BaseModel):
    """Sent to the world model/goal manager instead of mutating state directly."""

    add: list[Goal] = []
    drop_targets: list[str] = []
