"""Verified result of one executed action (Member 5 -> Member 2/4)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from .actions import Action
from .text_feedback import ActionTextEvent


class Feedback(BaseModel):
    step: int
    action: Action
    scene_before: str
    scene_after: str
    changed: bool                              # anything observable changed?
    gained_items: list[str] = Field(default_factory=list)
    lost_items: list[str] = Field(default_factory=list)
    message: str | None = None                 # text shown by the game, if read
    text_events: list[ActionTextEvent] = Field(default_factory=list)
    error: str | None = None                   # executor/ADB failure, not a game outcome
