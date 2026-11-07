"""Perception building blocks (Member 1). Each extractor fills in part of an Observation."""

from __future__ import annotations

from typing import Any, Protocol

from tricky_doors.contracts.observation import Hotspot, InventoryItem


class Extractor(Protocol):
    """One technique (CV hotspots, OCR, VLM, ...). Return only what you are sure about."""

    name: str

    def extract(self, frame: Any) -> PartialObservation: ...


class PartialObservation:
    def __init__(
        self,
        scene_id: str | None = None,
        hotspots: list[Hotspot] | None = None,
        inventory: list[InventoryItem] | None = None,
        texts: list[str] | None = None,
        puzzle_kind: str | None = None,
        puzzle_state: dict | None = None,
        confidence: float = 1.0,
    ) -> None:
        self.scene_id = scene_id
        self.hotspots = hotspots or []
        self.inventory = inventory or []
        self.texts = texts or []
        self.puzzle_kind = puzzle_kind
        self.puzzle_state = puzzle_state
        self.confidence = confidence
