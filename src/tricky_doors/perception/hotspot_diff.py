"""CPU visual change measurements for hotspot probing."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry

from .scene_identifier import Frame

ChangeKind = Literal["no_change", "localized", "inventory_ui", "scene_transition", "puzzle_state", "ambiguous"]


@dataclass(frozen=True)
class DifferenceConfig:
    noise: int = 24
    min_component_fraction: float = 0.0004
    max_local_fraction: float = 0.12
    near_tap: int = 32

    def __post_init__(self) -> None:
        if not (0 < self.noise < 255 and 0 < self.min_component_fraction < self.max_local_fraction < 1
                and self.near_tap >= 0):
            raise ValueError("Invalid visual difference settings.")


@dataclass(frozen=True)
class VisualChange:
    kind: ChangeKind
    world_fraction: float = 0.0
    hud_fraction: float = 0.0
    world_boxes: tuple[PixelBox, ...] = ()


def probe_image(frame: Frame) -> np.ndarray:
    """Decode into an owned BGR array so a backend cannot mutate earlier evidence."""
    if isinstance(frame, Path):
        frame = frame.read_bytes()
    if isinstance(frame, bytes):
        with Image.open(BytesIO(frame)) as image:
            return probe_image(image)
    if isinstance(frame, Image.Image):
        return cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2BGR)
    if isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and frame.size:
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim == 3 and frame.shape[2] in {3, 4}:
            return frame[:, :, :3].copy()
    raise ValueError("Expected a nonempty encoded image, Pillow image or uint8 grayscale/BGR/BGRA array.")


class ProbeDifference:
    """Compare frames in screenshot coordinates with separate world and HUD masks."""

    def __init__(self, geometry: ScreenGeometry, hud: tuple[PixelBox, ...], config: DifferenceConfig) -> None:
        self.config = config
        width, height = geometry.size
        left, top, right, bottom = geometry.bounds
        self.world = np.zeros((height, width), dtype=np.uint8)
        self.world[top:bottom, left:right] = 1
        self.hud = np.zeros_like(self.world)
        for x1, y1, x2, y2 in hud:
            self.hud[y1:y2, x1:x2] = 1
        self.world[self.hud != 0] = 0
        self.min_pixels = max(4, round((right - left) * (bottom - top) * config.min_component_fraction))
        self.world_area = max(1, cv2.countNonZero(self.world))
        self.hud_area = max(1, cv2.countNonZero(self.hud))

    def _components(self, mask: np.ndarray) -> tuple[int, tuple[PixelBox, ...]]:
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        rows = [(int(x), int(y), int(w), int(h), int(area)) for x, y, w, h, area in stats[1:]
                if area >= self.min_pixels]
        return sum(area for _, _, _, _, area in rows), tuple((x, y, x + w, y + h) for x, y, w, h, _ in rows)

    def compare(self, before: np.ndarray, after: np.ndarray, point: PixelPoint | None = None) -> VisualChange:
        if before.shape != after.shape:
            return VisualChange("scene_transition")
        # Max channel difference retains equal-luminance color changes in puzzle pieces and inventory.
        changed = (cv2.absdiff(before, after).max(axis=2) >= self.config.noise).astype(np.uint8)
        world_count, boxes = self._components(changed * self.world)
        hud_count, _ = self._components(changed * self.hud)
        world_fraction, hud_fraction = world_count / self.world_area, hud_count / self.hud_area
        kind: ChangeKind = "ambiguous"
        if hud_count and not world_count:
            kind = "inventory_ui"
        elif not world_count:
            kind = "no_change"
        elif not hud_count and point is not None and world_fraction <= self.config.max_local_fraction:
            x, y = point
            reach = self.config.near_tap
            if all(x1 - reach <= x < x2 + reach and y1 - reach <= y < y2 + reach for x1, y1, x2, y2 in boxes):
                kind = "localized"
        return VisualChange(kind, world_fraction, hud_fraction, boxes)
