"""Optional identity extraction from independently localized inventory crops."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from math import cos, pi, sqrt
from statistics import median
from typing import Protocol

from PIL import Image, ImageChops, ImageStat

from .hud import HudDetection
from .small_objects import visible_phrase

_HASH_SIZE = 32
_COSINES = tuple(
    tuple(cos(pi * frequency * (position + 0.5) / _HASH_SIZE) for position in range(_HASH_SIZE))
    for frequency in range(8)
)


class InventoryRecognizer(Protocol):
    def recognize(self, crop: Image.Image) -> str | None:
        """Return a supported item ID, or None when the crop is inconclusive."""
        ...


def _validate_templates(templates: Mapping[str, Sequence[Image.Image]]) -> None:
    if any(not visible_phrase(key) or not images for key, images in templates.items()):
        raise ValueError("Each verified template identity requires at least one crop.")


def _best_match(ranked: Iterable[tuple[float, str]], max_distance: float, margin: float) -> str | None:
    ranked = sorted(ranked)
    if not ranked or ranked[0][0] > max_distance:
        return None
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < margin:
        return None
    return ranked[0][1]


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
        _validate_templates(templates)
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

        distances = ((min(map(distance, images)), key) for key, images in self.templates.items())
        return _best_match(distances, self.max_distance, self.margin)


def _perceptual_hash(crop: Image.Image) -> int | None:
    sample = crop.convert("L").resize((_HASH_SIZE, _HASH_SIZE), Image.Resampling.LANCZOS)
    low, high = sample.getextrema()
    if high - low < 12:
        return None
    pixels = sample.tobytes()
    rows = (pixels[start:start + _HASH_SIZE] for start in range(0, len(pixels), _HASH_SIZE))
    # Projects the image onto the eight lowest frequencies along each axis.
    horizontal = [
        [sum(value * weight for value, weight in zip(row, basis, strict=True)) for basis in _COSINES]
        for row in rows
    ]
    coefficients = [
        round(sum(row[x] * weight for row, weight in zip(horizontal, basis, strict=True)), 6)
        for basis in _COSINES for x in range(8)
    ][1:]  # Ignore the DC component, which represents mean luminance.
    pivot = median(coefficients)
    return sum(1 << bit for bit, value in enumerate(coefficients) if value > pivot)


class PerceptualHashInventoryRecognizer:
    """Match enrolled identities by Hamming distance between low-frequency hashes."""

    def __init__(
        self, templates: Mapping[str, Sequence[Image.Image]], *, max_distance: int = 10, margin: int = 4,
    ) -> None:
        if not 0 <= max_distance <= 63 or not 1 <= margin <= 63:
            raise ValueError("Hash distance must be within [0, 63] and margin within [1, 63].")
        _validate_templates(templates)
        self.templates = {}
        for key, images in templates.items():
            hashes = tuple(value for image in images if (value := _perceptual_hash(image)) is not None)
            if hashes:
                self.templates[key] = hashes
        self.max_distance = max_distance
        self.margin = margin

    def recognize(self, crop: Image.Image) -> str | None:
        query = _perceptual_hash(crop)
        if query is None:
            return None
        distances = (
            (min((query ^ reference).bit_count() for reference in hashes), key)
            for key, hashes in self.templates.items()
        )
        return _best_match(distances, self.max_distance, self.margin)
