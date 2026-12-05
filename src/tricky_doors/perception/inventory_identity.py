"""Optional identity extraction from independently localized inventory crops."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import sqrt
from typing import Protocol

from PIL import Image, ImageChops, ImageStat

from .hud import HudDetection
from .small_objects import visible_phrase


class InventoryRecognizer(Protocol):
    def recognize(self, crop: Image.Image) -> str | None:
        """Return a supported item ID, or None when the crop is inconclusive."""
        ...


def inventory_records(
    screenshot: Image.Image, slots: list[HudDetection], recognizer: InventoryRecognizer | None,
) -> list[dict]:
    records = []
    for slot in slots:
        record = slot.record()
        item = recognizer.recognize(screenshot.crop(slot.bbox)) if recognizer is not None else None
        item = item.strip() if item is not None and visible_phrase(item) else None
        record.update(item_id=item, identity_status="recognized" if item else "unknown")
        records.append(record)
    return records


class TemplateInventoryRecognizer:
    """Compare aligned inventory images by RGB RMS, with an abstention margin."""

    def __init__(
        self, templates: Mapping[str, Sequence[Image.Image]], *, max_distance: float = 0.12, margin: float = 0.04,
    ) -> None:
        if not 0 < max_distance <= 1 or not 0 < margin <= 1:
            raise ValueError("Template distance and margin must lie within (0, 1].")
        if any(not visible_phrase(key) or not images for key, images in templates.items()):
            raise ValueError("Each verified template identity requires at least one crop.")
        self.templates = {key: tuple(self._sample(image) for image in images) for key, images in templates.items()}
        self.max_distance = max_distance
        self.margin = margin

    @staticmethod
    def _sample(image: Image.Image) -> Image.Image:
        return image.convert("RGB").resize((24, 24), Image.Resampling.BILINEAR)

    def recognize(self, crop: Image.Image) -> str | None:
        sample = self._sample(crop)
        if max(high - low for low, high in sample.getextrema()) < 12:
            return None

        def distance(reference: Image.Image) -> float:
            rms = ImageStat.Stat(ImageChops.difference(sample, reference)).rms
            return sqrt(sum(channel**2 for channel in rms) / 3) / 255

        ranked = sorted((min(map(distance, images)), key) for key, images in self.templates.items())
        if not ranked or ranked[0][0] > self.max_distance:
            return None
        if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < self.margin:
            return None
        return ranked[0][1]
