"""Run screenshot perception and write standalone review artifacts."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw, ImageFont

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry

from .model_backend import ModelBackend, frame_bbox
from .refinement import RefinementConfig


@dataclass(frozen=True)
class Candidate:
    label: str
    bbox: PixelBox
    confidence: float | None
    tap_point: PixelPoint
    refinement_crop_bbox: PixelBox
    tap_verified: bool = False


class Annotation(Protocol):
    @property
    def label(self) -> str: ...

    @property
    def bbox(self) -> PixelBox: ...

    @property
    def tap_point(self) -> PixelPoint: ...


def annotate(image: Image.Image, candidates: Sequence[Annotation], color: str = "#39f5ff") -> Image.Image:
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()
    for candidate in candidates:
        x1, y1, x2, y2 = candidate.bbox
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), outline=color, width=2)
    for candidate in candidates:
        x1, y1, _, _ = candidate.bbox
        _, _, text_width, text_height = draw.textbbox((0, 0), candidate.label, font=font, anchor="lt")
        label_x = min(x1, max(0, image.width - text_width - 4))
        label_y = max(0, y1 - text_height - 4)
        draw.rectangle((label_x, label_y, label_x + text_width + 3, label_y + text_height + 3), fill="#152429")
        draw.text((label_x + 2, label_y + 2), candidate.label, fill="white", font=font, anchor="lt")
    for candidate in candidates:
        x, y = candidate.tap_point
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#ffce45", outline="#152429")
    return annotated


def read_screenshot(image_path: Path, output_dir: Path) -> Image.Image:
    if any((output_dir / name).resolve() == image_path.resolve() for name in ("prediction.json", "annotated.png")):
        raise ValueError("output path would overwrite the input screenshot")
    with Image.open(image_path) as source:
        return source.convert("RGB")


def write_artifacts(output_dir: Path, result: dict, annotated: Image.Image) -> tuple[Path, Path]:
    json_path = output_dir / "prediction.json"
    png_path = output_dir / "annotated.png"
    payload = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    output_dir.mkdir(parents=True, exist_ok=True)
    annotated.save(png_path)
    json_path.write_text(payload, encoding="utf-8")
    return json_path, png_path


def run_demo(
    image_path: Path,
    output_dir: Path,
    backend: ModelBackend,
    refinement: RefinementConfig | None = None,
) -> tuple[Path, Path]:
    if refinement is None:
        refinement = RefinementConfig()
    image = read_screenshot(image_path, output_dir)
    geometry = ScreenGeometry(image.size)
    prediction = backend.predict(image)
    candidates = []
    for detection in prediction.detections:
        bbox = frame_bbox(detection.bbox, geometry)
        label = " ".join(detection.label.split())
        if bbox is None or not label:
            continue
        x1, y1, x2, y2 = bbox
        confidence = detection.confidence
        if confidence is not None and not 0 <= confidence <= 1:
            confidence = None
        candidates.append(Candidate(
            label, bbox, confidence, ((x1 + x2) // 2, (y1 + y2) // 2),
            refinement.crop_bounds(image.size, bbox),
        ))

    result = {
        "model": backend.model_id,
        "model_revision": backend.revision,
        "image": str(image_path),
        "image_size": {"width": image.width, "height": image.height},
        "scene_description": prediction.scene_description.strip(),
        "detections": [asdict(candidate) for candidate in candidates],
        "refinement": {"status": "pending", "padding_px": refinement.padding_px},
    }
    return write_artifacts(output_dir, result, annotate(image, candidates))
