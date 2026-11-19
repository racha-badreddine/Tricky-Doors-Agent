"""Vision perceiver (Member 1): runs extractors, merges, validates -> Observation."""

from __future__ import annotations

from typing import Any

from tricky_doors.contracts.observation import Observation
from tricky_doors.core.frame import frame_size
from tricky_doors.core.registries import PERCEIVERS

from .interface import Extractor
from .validator import validate


@PERCEIVERS.register("vision")
class VisionPerceiver:
    def __init__(self, extractors: list[Extractor] | None = None, **_: Any) -> None:
        self.extractors = extractors or []

    def observe(self, frame: Any, step: int) -> Observation:
        if not self.extractors:
            raise NotImplementedError("Member 1: register extractors (see perception/extractors/)")
        obs = Observation(step=step, scene_id="unknown", source="vision")
        for ex in self.extractors:
            part = ex.extract(frame)
            obs.scene_id = part.scene_id or obs.scene_id
            obs.hotspots += part.hotspots
            obs.inventory += part.inventory
            obs.texts += part.texts
            obs.puzzle_kind = part.puzzle_kind or obs.puzzle_kind
            obs.puzzle_state = part.puzzle_state or obs.puzzle_state
            obs.confidence = min(obs.confidence, part.confidence)
        problems = validate(obs, frame_size(frame))
        if problems:
            obs.confidence = min(obs.confidence, 0.3)
            obs.texts.append("VALIDATION: " + "; ".join(problems))
        return obs
