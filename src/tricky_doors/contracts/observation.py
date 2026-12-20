"""Perception output (Member 1 -> everyone). Changing this file needs all five to review."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from .text_feedback import VisibleGameText


class Hotspot(BaseModel):
    id: str                                  # stable within a scene (see memory/ids.py)
    bbox: tuple[int, int, int, int]          # x1, y1, x2, y2 in screen pixels
    kind: str = "unknown"                    # door | container | item | ui | puzzle | unknown
    label: str | None = None                 # optional OCR/VLM description
    state: str | None = None                 # e.g. "open", "locked"; None if unknown

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) // 2, (y1 + y2) // 2


class InventoryItem(BaseModel):
    id: str
    xy: tuple[int, int]                      # where to tap to select it
    label: str | None = None                 # optional visual description, independent of identity


class Observation(BaseModel):
    step: int
    scene_id: str                            # stable room/screen identifier
    hotspots: list[Hotspot] = Field(default_factory=list)
    inventory: list[InventoryItem] = Field(default_factory=list)
    inventory_known: bool = True             # False when the strip is hidden and no slots can be reported
    texts: list[str] = Field(default_factory=list)        # currently visible text, including the feedback strip
    feedback_strip: VisibleGameText | None = None       # tagged separately from environmental clues
    puzzle_kind: str | None = None           # "queens" | "sliding" | ... when a mini-game is open
    puzzle_state: dict[str, Any] | None = None            # parsed board, if available
    source: str = "unknown"                  # which extractor produced it (for trust ordering)
    confidence: float = 1.0

    @model_validator(mode="after")
    def _validate_inventory(self) -> Observation:
        if not self.inventory_known and self.inventory:
            raise ValueError("An observation with unknown inventory cannot include item tap positions.")
        return self
