"""Untrusted OCR evidence from the game's feedback strip."""

from typing import Literal

from pydantic import BaseModel, Field


class VisibleGameText(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    confidence: float = Field(ge=0, le=1)
    bbox: tuple[int, int, int, int]


class TextCapture(VisibleGameText):
    source: Literal["early", "stable", "before"]
    offset_s: float  # relative to the return of the device action
    capture_seconds: float = 0.0


class ActionTextEvent(BaseModel):
    episode: str
    step: int
    action_kind: str
    target_id: str | None = None
    target_label: str | None = None
    item_id: str | None = None
    scene_before: str
    scene_after: str | None
    capture: TextCapture
    attribution: Literal["likely", "uncertain"]
    reason: str

    @property
    def key(self) -> str:
        return f"{self.episode}/{self.step}/{self.capture.offset_s}"
