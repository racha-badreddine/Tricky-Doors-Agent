"""Match registered landscape game views using masked, spatial image features."""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import blake2s
from io import BytesIO
from os import link
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal
from uuid import uuid4

import cv2
import numpy as np
from PIL import Image

_WIDTH, _HEIGHT = 320, 144
_ROWS, _COLUMNS = 5, 8
_TILE_HEIGHT, _TILE_WIDTH = 24, _WIDTH // _COLUMNS
_MASK = np.ones((_ROWS * _TILE_HEIGHT, _WIDTH), dtype=bool)
_MASK[:12, 288:] = False  # Top-right currency and plus.
_CENTER = np.zeros((_ROWS, _COLUMNS), dtype=bool)
_CENTER[1:4, 2:6] = True
_REGISTRY_VERSION = 1

Frame = Path | bytes | Image.Image | np.ndarray


@dataclass(frozen=True)
class SceneCandidate:
    scene_id: str
    similarity: float


@dataclass(frozen=True)
class SceneMatch:
    status: Literal["matched", "empty_registry", "unknown", "ambiguous"]
    scene_id: str | None = None
    candidates: tuple[SceneCandidate, ...] = ()


@dataclass(frozen=True)
class SceneResolution:
    scene_id: str
    status: Literal["matched", "registered", "provisional"]
    match: SceneMatch


@dataclass(frozen=True)
class _Signature:
    gray: np.ndarray
    tiles: np.ndarray
    texture: np.ndarray


def _gray_frame(frame: Frame) -> np.ndarray:
    if isinstance(frame, Path):
        frame = frame.read_bytes()
    if isinstance(frame, bytes):
        with Image.open(BytesIO(frame)) as image:
            gray = np.asarray(image.convert("L"))
    elif isinstance(frame, Image.Image):
        gray = np.asarray(frame.convert("L"))
    elif isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and frame.size:
        if frame.ndim == 2:
            gray = frame
        elif frame.ndim == 3 and frame.shape[2] in {3, 4}:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY if frame.shape[2] == 3 else cv2.COLOR_BGRA2GRAY)
        else:
            raise ValueError("Expected a grayscale, BGR or BGRA frame.")
    else:
        raise TypeError("Expected a path, encoded image, Pillow image or uint8 NumPy frame.")
    height, width = gray.shape
    if abs(width / height / (20 / 9) - 1) > 0.05:
        raise ValueError("Scene identification requires the landscape 20:9 game layout (within 5%).")
    return cv2.resize(gray, (_WIDTH, _HEIGHT), interpolation=cv2.INTER_AREA)


def _signature(gray: np.ndarray) -> _Signature:
    # Drop the bottom sixth for the HUD. Compute gradients before masking so
    # the fixed mask itself creates no matching edge.
    blurred = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0)
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, scale=0.125)
    height = _MASK.shape[0]
    channels = np.stack([blurred[:height], dx[:height], dy[:height]], axis=-1)
    mask = _MASK.reshape(_ROWS, _TILE_HEIGHT, _COLUMNS, _TILE_WIDTH).transpose(0, 2, 1, 3)
    mask = mask.reshape(_ROWS, _COLUMNS, -1, 1)
    tiles = channels.reshape(_ROWS, _TILE_HEIGHT, _COLUMNS, _TILE_WIDTH, 3).transpose(0, 2, 1, 3, 4)
    tiles = tiles.reshape(_ROWS, _COLUMNS, -1, 3)
    mean = (tiles * mask).sum(axis=2, keepdims=True) / mask.sum(axis=2, keepdims=True)
    centered = (tiles - mean) * mask
    norms = np.linalg.norm(centered, axis=2, keepdims=True)
    texture = norms[:, :, 0, 1:].sum(axis=-1) / np.sqrt(mask[:, :, :, 0].sum(axis=2))
    return _Signature(gray, centered / np.maximum(norms, 1e-6), texture)


def _similarity(query: _Signature, reference: _Signature) -> float:
    correlations = (query.tiles * reference.tiles).sum(axis=2)
    scores = np.clip(correlations @ np.array([0.35, 0.325, 0.325]), 0, 1)
    # Flat tiles carry little evidence. A tile rich in just one frame still
    # counts against that comparison, as an occluder or a different view.
    weights = np.clip(np.maximum(query.texture, reference.texture) / 4, 0, 1)

    def average(tiles: np.ndarray, strength: np.ndarray, drop: int) -> float:
        keep = np.argsort(tiles, kind="stable")[drop:]
        return float(np.dot(tiles[keep], strength[keep]) / max(1.0, strength[keep].sum()))

    center, center_weights = scores[_CENTER], weights[_CENTER]
    whole = average(scores.ravel(), weights.ravel(), 8)
    return 0.45 * whole + 0.35 * average(center, center_weights, 2) + 0.20 * average(center, center_weights, 0)


def write_registry(path: Path, payload: dict, *, create: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        staged = Path(stream.name)
        try:
            json.dump(payload, stream, sort_keys=True)
            stream.close()
            if create:
                link(staged, path)
            else:
                staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)


class SceneIdentifier:
    """Register trusted view exemplars, resolve frames, and persist IDs on disk."""

    def __init__(self, *, threshold: float = 0.62, margin: float = 0.10) -> None:
        if not 0 < threshold <= 1 or not 0 < margin <= 1:
            raise ValueError("Similarity threshold and ambiguity margin must be within (0, 1].")
        self.threshold = threshold
        self.margin = margin
        self._registry: dict[str, tuple[_Signature, ...]] = {}
        self._provisional: dict[str, SceneResolution] = {}

    def fork(self) -> SceneIdentifier:
        staged = SceneIdentifier(threshold=self.threshold, margin=self.margin)
        staged._registry = self._registry.copy()
        staged._provisional = self._provisional.copy()
        return staged

    def register(self, frame: Frame, scene_id: str | None = None) -> str:
        """Enroll a trusted frame, optionally adding an exemplar to an existing ID."""
        if scene_id is not None and (not scene_id.strip() or scene_id == "unknown" or "/" in scene_id):
            raise ValueError("Use a nonempty scene ID without slashes, other than 'unknown'.")
        signature = _signature(_gray_frame(frame))
        if np.count_nonzero(signature.texture >= 1) < 4:
            raise ValueError("Frame has too little visible detail to enroll as a scene.")
        if scene_id is None:
            scene_id = f"scene_{uuid4().hex}"
        self._registry[scene_id] = (*self._registry.get(scene_id, ()), signature)
        return scene_id

    def identify(self, frame: Frame) -> SceneMatch:
        """Return a registered ID only when its score and lead clear both gates."""
        return self._identify(_signature(_gray_frame(frame))) if self._registry else SceneMatch("empty_registry")

    def _identify(self, query: _Signature) -> SceneMatch:
        if not self._registry:
            return SceneMatch("empty_registry")
        if np.count_nonzero(query.texture >= 1) < 4:
            return SceneMatch("unknown")
        candidates = tuple(sorted(
            (SceneCandidate(scene_id, max(_similarity(query, exemplar) for exemplar in exemplars))
             for scene_id, exemplars in self._registry.items()),
            key=lambda candidate: (-candidate.similarity, candidate.scene_id),
        ))
        best = candidates[0]
        if best.similarity < self.threshold:
            return SceneMatch("unknown", candidates=candidates)
        if len(candidates) > 1 and best.similarity - candidates[1].similarity < self.margin:
            return SceneMatch("ambiguous", candidates=candidates)
        return SceneMatch("matched", best.scene_id, candidates)

    def resolve(self, frame: Frame, allocate: Callable[[], str]) -> SceneResolution:
        """Enroll an online view only when the match evidence supports doing so."""
        gray = _gray_frame(frame)
        # Mask before gradients as well as before fingerprinting, so HUD edges
        # cannot affect the online match along the mask boundary.
        height = _MASK.shape[0]
        fingerprint = blake2s(gray[:height][_MASK].tobytes()).hexdigest()
        if fingerprint in self._provisional:
            return self._provisional[fingerprint]

        gray[height:] = gray[height - 1]
        gray[:12, 288:] = gray[:12, 287:288]
        query = _signature(gray)
        match = self._identify(query)
        if match.scene_id is not None:
            exemplars = self._registry[match.scene_id]
            if (len(exemplars) < 4 and _similarity(query, exemplars[0]) >= 0.80
                    and match.candidates[0].similarity < 0.997):
                self._registry[match.scene_id] = (*exemplars, query)
            return SceneResolution(match.scene_id, "matched", match)

        scene_id = allocate()
        if match.status == "ambiguous" or np.count_nonzero(query.texture >= 1) < 4:
            result = SceneResolution(scene_id, "provisional", match)
            self._provisional[fingerprint] = result
            return result

        self._registry[scene_id] = (query,)
        return SceneResolution(scene_id, "registered", match)

    def to_payload(self) -> dict:
        return {
            "version": _REGISTRY_VERSION, "threshold": self.threshold, "margin": self.margin,
            "scenes": {key: [base64.b64encode(exemplar.gray.tobytes()).decode("ascii") for exemplar in exemplars]
                       for key, exemplars in self._registry.items()},
            **({"provisional": {
                fingerprint: {
                    "scene_id": result.scene_id, "status": result.match.status,
                    "candidates": [[candidate.scene_id, candidate.similarity] for candidate in result.match.candidates],
                } for fingerprint, result in self._provisional.items()
            }} if self._provisional else {}),
        }

    def save(self, path: Path) -> None:
        """Atomically write IDs, matching parameters and compact reference images."""
        write_registry(path, self.to_payload())

    @classmethod
    def load(cls, path: Path) -> SceneIdentifier:
        """Load a previously saved scene registry without changing its IDs."""
        return cls.from_payload(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_payload(cls, payload: dict) -> SceneIdentifier:
        if payload["version"] != _REGISTRY_VERSION:
            raise ValueError("Unsupported scene registry version.")
        identifier = cls(threshold=payload["threshold"], margin=payload["margin"])
        for key, exemplars in payload["scenes"].items():
            for encoded in exemplars:
                gray = np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8)
                identifier.register(gray.reshape(_HEIGHT, _WIDTH), key)
        for fingerprint, row in payload.get("provisional", {}).items():
            match = SceneMatch(row["status"], candidates=tuple(SceneCandidate(*entry) for entry in row["candidates"]))
            identifier._provisional[fingerprint] = SceneResolution(row["scene_id"], "provisional", match)
        return identifier
