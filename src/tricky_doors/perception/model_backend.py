"""Screenshot model boundary for the standalone perception baseline."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite
from typing import Protocol

from PIL.Image import Image

from tricky_doors.core.geometry import PixelBox, ScreenGeometry


@dataclass(frozen=True)
class Detection:
    label: str
    # XYXY edges in pixels of the exact image sent to the backend.
    bbox: tuple[float, float, float, float]
    confidence: float | None = None
    model_label: str | None = None


@dataclass(frozen=True)
class ModelPrediction:
    scene_description: str
    detections: tuple[Detection, ...]


class ModelBackend(Protocol):
    model_id: str
    revision: str | None

    def predict(self, image: Image) -> ModelPrediction: ...


def frame_bbox(edges: tuple[float, ...], geometry: ScreenGeometry) -> PixelBox | None:
    """Validate and round model box edges outward, then clip to the input image."""
    if len(edges) != 4 or not all(isfinite(edge) for edge in edges):
        return None
    x1, y1, x2, y2 = edges
    if x1 >= x2 or y1 >= y2:
        return None
    width, height = geometry.size
    bbox = (max(0, floor(x1)), max(0, floor(y1)), min(width, ceil(x2)), min(height, ceil(y2)))
    return bbox if geometry.contains_bbox(bbox) else None
