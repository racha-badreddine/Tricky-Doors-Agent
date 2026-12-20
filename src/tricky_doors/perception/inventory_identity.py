"""Optional identity extraction from independently localized inventory crops."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import blake2s
from math import cos, pi, sqrt
from statistics import median
from typing import Literal, Protocol

from PIL import Image, ImageChops, ImageStat

from .hud import HudDetection
from .small_objects import visible_phrase

_HASH_SIZE = 32
_HASH_DISTANCE = 10
_HASH_MARGIN = 4
_MAX_CHROMA_RMS = 12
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
        self, templates: Mapping[str, Sequence[Image.Image]], *,
        max_distance: int = _HASH_DISTANCE, margin: int = _HASH_MARGIN,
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
        return _best_match(_hash_distances(query, self.templates), self.max_distance, self.margin)


def _hash_distances(query: int, references: Mapping[str, tuple[int, ...]]) -> Iterable[tuple[int, str]]:
    return ((min((query ^ reference).bit_count() for reference in hashes), key) for key, hashes in references.items())


@dataclass(frozen=True)
class InventoryAssignment:
    slot_index: int
    item_id: str
    status: Literal["matched", "registered", "provisional"]
    candidates: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True)
class _Sample:
    signature: int | None
    fingerprint: str
    pixels: bytes = b""

    @classmethod
    def from_crop(cls, crop: Image.Image) -> _Sample:
        pixels = crop.convert("RGB").resize((_HASH_SIZE, _HASH_SIZE), Image.Resampling.LANCZOS)
        return cls(_perceptual_hash(crop), blake2s(pixels.tobytes()).hexdigest(), pixels.convert("YCbCr").tobytes())

    def distance(self, other: _Sample) -> int:
        if self.fingerprint == other.fingerprint:
            return 0
        if self.signature is None or other.signature is None or not _similar_chroma(self.pixels, other.pixels):
            return 64
        return (self.signature ^ other.signature).bit_count()


def _similar_chroma(left: bytes, right: bytes) -> bool:
    if not left or not right:  # older checkpoints cannot rule out a different colour
        return False
    shape = (_HASH_SIZE, _HASH_SIZE)
    # Use RGB as a storage mode for ImageChops. Bytes 1 and 2 hold Cb and Cr.
    diff = ImageChops.difference(Image.frombytes("RGB", shape, left), Image.frombytes("RGB", shape, right))
    _, cb, cr = ImageStat.Stat(diff).rms
    return (cb * cb + cr * cr) / 2 <= _MAX_CHROMA_RMS**2


def _matches_selected_icon(before: _Sample, after: _Sample) -> bool:
    """Match the common lower region when a selected icon grows and clips against its slot."""
    if before.signature is None or after.signature is None or not (before.pixels and after.pixels):
        return False
    try:
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
    except ImportError:
        return False
    a, b = (np.frombuffer(sample.pixels, dtype=np.uint8).reshape(_HASH_SIZE, _HASH_SIZE, 3)
            for sample in (before, after))
    for reference, query in ((a, b), (b, a)):
        for size in (28, 32, 36, 38, 40):
            scaled = cv2.resize(reference, (size, size))
            left = (size - 25) // 2
            patch = scaled[size - 26:size - 5, left:left + 25]
            luminance = patch[:, :, 0]
            if int(np.ptp(luminance)) < 12:
                continue
            scores = cv2.matchTemplate(query[:, :, 0], luminance, cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            if score >= 0.92:
                diff = query[y:y + 21, x:x + 25, 1:].astype(np.int16) - patch[:, :, 1:]
                if float(np.mean(diff.astype(np.float32)**2)) <= _MAX_CHROMA_RMS**2:
                    return True
    return False


class OnlineInventory:
    """Associate an entire visible strip with a session's visual identities."""

    def __init__(self) -> None:
        self.references: dict[str, tuple[int, ...]] = {}
        self.reference_pixels: dict[str, bytes] = {}
        self.provisional: dict[str, tuple[_Sample, tuple[tuple[int, str], ...]]] = {}
        self.previous: dict[int, tuple[InventoryAssignment, _Sample]] = {}

    def fork(self) -> OnlineInventory:
        staged = OnlineInventory()
        staged.references = self.references.copy()
        staged.reference_pixels = self.reference_pixels.copy()
        staged.provisional = self.provisional.copy()
        staged.previous = self.previous.copy()
        return staged

    def _same_slot(self, index: int, query: _Sample, item_id: str) -> bool:
        previous = self.previous.get(index)
        return bool(previous and previous[0].item_id == item_id and previous[1].fingerprint == query.fingerprint)

    def assign(
        self, crops: Mapping[int, Image.Image], allocate: Callable[[], str],
    ) -> tuple[InventoryAssignment, ...]:
        samples = {index: _Sample.from_crop(crop) for index, crop in sorted(crops.items())}
        ranked = {index: tuple(sorted(
            (distance, item_id) for distance, item_id in _hash_distances(sample.signature, self.references)
            if distance < _HASH_DISTANCE + _HASH_MARGIN
            and _similar_chroma(sample.pixels, self.reference_pixels.get(item_id, b""))
        )) if sample.signature is not None else () for index, sample in samples.items()}
        candidates = {index: tuple(row for row in rows if row[0] <= _HASH_DISTANCE) for index, rows in ranked.items()}
        claims: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, rows in ranked.items():
            if item_id := _best_match(rows, _HASH_DISTANCE, _HASH_MARGIN):
                claims[item_id].append((rows[0][0], index))

        assigned = {}
        for item_id, contenders in claims.items():
            contenders.sort()
            distance, index = contenders[0]
            if len(contenders) > 1 and contenders[1][0] - distance < _HASH_MARGIN:
                # Exact visual continuity can retain at most one existing ID.
                # Equal-looking slots without continuity carry provisional IDs.
                continuing = [i for _, i in contenders if self._same_slot(i, samples[i], item_id)]
                if len(continuing) != 1:
                    continue
                index = continuing[0]
            assigned[index] = InventoryAssignment(index, item_id, "matched", candidates[index])

        used = {item.item_id for item in assigned.values()}
        for index, sample in samples.items():
            if index in assigned or candidates[index] or index not in self.previous:
                continue
            prior, previous_sample = self.previous[index]
            if prior.item_id not in used and _matches_selected_icon(previous_sample, sample):
                status = "provisional" if prior.status == "provisional" else "matched"
                assigned[index] = InventoryAssignment(index, prior.item_id, status)
                used.add(prior.item_id)

        remaining = {index: sample for index, sample in samples.items() if index not in assigned}
        previous = {item.item_id: sample for item, sample in self.previous.values()
                    if item.status == "provisional" and item.item_id not in used}
        continuations = self._provisional_matches(remaining, previous)
        for index, sample in remaining.items():
            similar_slot = any(
                other != index and sample.distance(other_sample) < _HASH_MARGIN
                for other, other_sample in samples.items()
            )
            if (index in continuations or candidates[index] or sample.signature is None
                    or similar_slot):
                item_id = continuations.get(index) or allocate()
                assigned[index] = InventoryAssignment(index, item_id, "provisional", candidates[index])
            else:
                item_id = allocate()
                self.references[item_id] = (sample.signature,)
                self.reference_pixels[item_id] = sample.pixels
                assigned[index] = InventoryAssignment(index, item_id, "registered")

        for index, item in assigned.items():
            if item.status == "provisional":
                evidence = item.candidates or self.provisional.get(item.item_id, (None, ()))[1]
                self.provisional[item.item_id] = (samples[index], evidence)
        self.previous = {index: (assigned[index], sample) for index, sample in samples.items()}
        return tuple(assigned[index] for index in samples)

    def _provisional_matches(self, samples: dict[int, _Sample], previous: dict[str, _Sample]) -> dict[int, str]:
        # The same slot can break a tie only with corroborating crop evidence.
        matched = {}
        for index, sample in samples.items():
            prior = self.previous.get(index)
            if prior and prior[0].item_id in previous and prior[1].fingerprint == sample.fingerprint:
                matched[index] = prior[0].item_id
        used = set(matched.values())
        edges = {
            index: [key for key, seen in previous.items() if key not in used and seen.distance(sample) < _HASH_MARGIN]
            for index, sample in samples.items() if index not in matched
        }
        for index, keys in edges.items():
            if len(keys) == 1 and sum(keys[0] in choices for choices in edges.values()) == 1:
                matched[index] = keys[0]
        return matched

    def to_payload(self) -> dict:
        return {
            "references": self.references,
            "reference_pixels": {item_id: pixels.hex() for item_id, pixels in self.reference_pixels.items()},
            "provisional": {
                key: {"hash": sample.signature, "fingerprint": sample.fingerprint, "candidates": candidates}
                for key, (sample, candidates) in self.provisional.items()
            },
        }

    @classmethod
    def from_payload(cls, payload: dict) -> OnlineInventory:
        inventory = cls()
        inventory.references = {key: tuple(hashes) for key, hashes in payload["references"].items()}
        inventory.reference_pixels = {key: bytes.fromhex(pixels)
                                      for key, pixels in payload.get("reference_pixels", {}).items()}
        inventory.provisional = {
            key: (_Sample(row["hash"], row["fingerprint"]), tuple(tuple(candidate) for candidate in row["candidates"]))
            for key, row in payload["provisional"].items()
        }
        return inventory
