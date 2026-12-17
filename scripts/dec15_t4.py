"""Checkpoint, calibration and reporting for the December 15 phone evaluation."""

from __future__ import annotations

import csv
import io
import json
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.metadata import version
from math import ceil
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile

from evaluate_collectible_recovery import build_pipeline, evaluate_recording, load_recordings
from PIL import Image, ImageDraw

from tricky_doors.core.geometry import PixelBox
from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer, parse_direct_boxes
from tricky_doors.perception.scene_analysis import SceneJSONError, parse_analysis
from tricky_doors.perception.two_stage import _iou

ARMS = ("direct_qwen", "full_frame_dino", "tile_dino", "combined")
ARM_LABELS = ("Direct Qwen", "Full-frame DINO", "Six fixed DINO tiles", "Combined recovery")
COHORT = {"clear": "clear_key", "absent": "key_absent", "occluded": "occluded_key"}
SECTIONS = ("grounding", "occlusion", "puzzles")
TRANSFORMERS_PIN = "4.57.3"


class CudaMemory:
    def __init__(self, cuda):
        self.cuda = cuda

    def reset(self):
        self.cuda.reset_peak_memory_stats()

    def read(self):
        return {"allocated": self.cuda.max_memory_allocated(), "reserved": self.cuda.max_memory_reserved()}


def runtime_identity(bundle_sha, implementation):
    import torch

    libraries = {name: version(name) for name in ("torch", "torchvision", "transformers", "accelerate", "pillow")}
    if libraries["transformers"] != TRANSFORMERS_PIN:
        raise ValueError(f"Transformers {TRANSFORMERS_PIN} is required")
    gpu = torch.cuda.get_device_name()
    if "T4" not in gpu:
        raise ValueError(f"The notebook requires a T4. Found {gpu}")
    return {"bundle_sha256": bundle_sha, "implementation_commit": implementation, "libraries": libraries,
            "gpu": gpu, "cuda": torch.version.cuda}


@dataclass(frozen=True)
class CalibrationFrame:
    size: tuple[int, int]
    marker: PixelBox
    crop: PixelBox | None = None

    def input(self):
        image = Image.new("RGB", self.size, (24, 31, 46))
        x1, y1, x2, y2 = self.marker
        ImageDraw.Draw(image).rectangle((x1, y1, x2 - 1, y2 - 1), fill=(255, 15, 212))
        return image.crop(self.crop) if self.crop else image


CALIBRATION = (
    CalibrationFrame((2340, 1080), (1641, 287, 1917, 489)),
    CalibrationFrame((2400, 1080), (770, 528, 991, 724), (322, 173, 1586, 913)),
)


def calibrate_geometry(processor=None):
    if processor is None:
        from transformers import AutoProcessor

        if version("transformers") != TRANSFORMERS_PIN:
            raise ValueError(f"Transformers {TRANSFORMERS_PIN} is required")
        processor = AutoProcessor.from_pretrained(
            QwenSceneAnalyzer.model_id, revision=QwenSceneAnalyzer.revision, max_pixels=640 * 28**2, use_fast=True,
        )
    rows = []
    for sample in CALIBRATION:
        image = sample.input()
        image_processor = processor.image_processor
        grid = image_processor(images=[image], return_tensors="pt")["image_grid_thw"][0].tolist()
        _, grid_h, grid_w = grid
        width, height = image.width, image.height
        model_width, model_height = grid_w * image_processor.patch_size, grid_h * image_processor.patch_size
        left, top, _, _ = sample.crop or (0, 0, *sample.size)
        x1, y1, x2, y2 = sample.marker
        model_box = [
            (x1 - left) * model_width // width, (y1 - top) * model_height // height,
            -((left - x2) * model_width // width), -((top - y2) * model_height // height),
        ]
        payload = {"space": "model_pixels", "boxes": [{"label": "marker", "bbox_2d": model_box}]}
        model_size = (model_width, model_height)
        boxes, audit = parse_direct_boxes(payload, model_size, sample.size, sample.crop)
        if len(boxes) != 1 or audit["rejections"]:
            raise ValueError("Calibration edges did not parse.")
        mapped = boxes[0].bbox
        error = [abs(a - b) for a, b in zip(mapped, sample.marker, strict=True)]
        tolerance = (ceil(width / model_width) + 1, ceil(height / model_height) + 1) * 2
        if any(delta > limit for delta, limit in zip(error, tolerance, strict=True)):
            raise ValueError(f"Qwen coordinate round trip exceeded its rounding bound: {error}")
        for malformed in (
            {**payload, "space": "normalized"},
            {**payload, "boxes": [{"label": "marker", "bbox_2d": [False, 0, 20, 20]}]},
            {**payload, "boxes": [{"label": "marker", "bbox_2d": [0, 0, model_width + 1, 20]}]},
        ):
            if parse_direct_boxes(malformed, model_size, sample.size, sample.crop)[0]:
                raise ValueError("Calibration accepted a malformed box.")
        rows.append({
            "source_size": sample.size, "input_crop": sample.crop, "processor": type(image_processor).__name__,
            "image_grid_thw": grid, "model_size": model_size, "model_box": model_box,
            "reference_bbox": sample.marker, "mapped_bbox": mapped, "edge_error_px": error,
        })
    return {"qwen_model": QwenSceneAnalyzer.model_id, "qwen_revision": QwenSceneAnalyzer.revision,
            "transformers": TRANSFORMERS_PIN, "cases": rows}


def calibrate_model(analyzer, index):
    sample = CALIBRATION[index]
    prompt = (
        'Return only a JSON object with "scene_description": "marker", "view_type": "close_up", '
        'and "collectible_boxes": {"space": "model_pixels", "boxes": [{"label": "marker", '
        '"bbox_2d": [left,top,right,bottom]}]}. Box the solid magenta rectangle in the resized '
        'MODEL_WIDTH by MODEL_HEIGHT image. Use integer pixel edges in that resized image.'
    )
    with analyzer._generation_session(sample.input()) as generate:
        text, tokens, model_size = generate(prompt, 160)
    row = {"case": index, "reference_bbox": sample.marker, "input_crop": sample.crop,
           "generated_tokens": tokens, "model_size": model_size, "raw_response": text, "qwen_generations": 1}
    try:
        scene = parse_analysis(text, direct_grounding=True)
    except SceneJSONError as exc:
        return {**row, "error": str(exc)}
    boxes, audit = parse_direct_boxes(scene.collectible_boxes, model_size, sample.size, sample.crop)
    return {**row, "audit": audit, "mapped_boxes": [obj.bbox for obj in boxes],
            "best_iou": max((_iou(obj.bbox, sample.marker) for obj in boxes), default=0.0)}


class Checkpoint:
    def __init__(self, path, identity):
        self.path = Path(path)
        self.data = {"version": 1, "identity": identity, **{name: {} for name in SECTIONS},
                     "geometry_calibration": None, "model_calibration": {}}
        if self.path.exists():
            self._accept(json.loads(self.path.read_text(encoding="utf-8")))

    def _accept(self, data):
        if data["version"] != self.data["version"] or data["identity"] != self.data["identity"]:
            raise ValueError("Checkpoint does not match the bundle, pinned runtime, libraries, and GPU.")
        self.data = data

    def restore(self, source):
        with ZipFile(source) as archive:
            data = json.loads(archive.read("checkpoint.json"))
        self._accept(data)
        self.save()

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def done(self, section, key, value):
        self.data[section][key] = value
        self.save()


class GroundingSession:
    def __init__(self):
        import torch

        self.cuda = torch.cuda
        self.memory = CudaMemory(self.cuda)
        self.resources = ExitStack()
        self.pipeline = build_pipeline("cuda")
        try:
            self.resources.enter_context(self.pipeline.analyzer.resident())
            self.pipeline.grounder._load()
        except BaseException:
            self.close()
            raise

    def close(self):
        self.resources.close()
        self.pipeline = None
        self.cuda.empty_cache()

    def run(self, cases, prompts, checkpoint, section, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError("Batch size must be a positive integer.")
        pending = [row for row in cases if row["id"] not in checkpoint.data[section]]
        for row in pending[:limit]:
            print(f"Evaluating {row['id']} ({row['key_visibility']})", flush=True)
            result = evaluate_recording(self.pipeline, row, prompts, self.cuda.synchronize, self.memory)
            checkpoint.done(section, row["id"], result)
        return len(checkpoint.data[section]), len(cases)


def summarize(data):
    results = [*data["grounding"].values(), *data["occlusion"].values()]
    records = []
    for visibility, group in COHORT.items():
        cohort = [row for row in results if row["key_visibility"] == visibility]
        for arm in ARMS:
            if not cohort:
                continue
            arms = [row[arm] for row in cohort]
            valid = [row for row in arms if not row.get("error")]
            targets = sum(len(row["target_bboxes"]) for row in cohort)
            hits = sum(row.get("top_tap_hits", False) for row in valid)
            recalled = sum(row.get("targets_recalled", 0) for row in valid)
            abstained = sum(row.get("abstained", False) for row in valid)
            memory = [row["gpu_peak_bytes"] for row in arms if row.get("gpu_peak_bytes")]
            records.append({
                "cohort": group, "arm": arm, "frames": len(cohort), "errors": len(arms) - len(valid),
                "top_ranked_tap_accuracy": hits / len(cohort) if visibility == "clear" else None,
                "collectible_recall": recalled / targets if targets else None,
                "false_actionable_key_detections": sum(row["false_tap_candidates"] for row in valid)
                if visibility != "occluded" and valid else None,
                "correct_abstention": abstained / len(cohort) if visibility == "absent" else None,
                "occlusion_key_candidates": sum(row["candidate_count"] for row in valid)
                if visibility == "occluded" and valid else None,
                "median_seconds": median(row["seconds"] for row in valid) if valid else None,
                "qwen_generations": sum(row["calls"]["qwen_generations"] for row in arms),
                "dino_batches": sum(row["calls"]["dino_batches"] for row in arms),
                "peak_allocated_bytes": max((row["allocated"] for row in memory), default=None),
                "peak_reserved_bytes": max((row["reserved"] for row in memory), default=None),
            })
    return records


def visualization(case, result=None):
    with Image.open(case["path"]) as source:
        image = source.convert("RGB")
    width = 650
    height = round(image.height * width / image.width)
    thumb = image.resize((width, height), Image.Resampling.LANCZOS)
    reference = [(obj["bbox"], "key", "#57ff9e") for obj in case["collectibles"]]
    if case["visible_key_fragment_bbox"]:
        reference.append((case["visible_key_fragment_bbox"], "occluded; unscored", "#ffd365"))
    panels = [(label, result[arm]) for arm, label in zip(ARMS, ARM_LABELS, strict=True)] if result else []
    line_height = height + 30
    canvas = Image.new("RGB", (2 * width, line_height * max(1, len(panels))), "#162230")
    draw = ImageDraw.Draw(canvas)

    def panel(column, row, title, boxes):
        x, y = column * width, row * line_height
        canvas.paste(thumb, (x, y + 25))
        draw.text((x + 8, y + 6), title, fill="white")
        for box, label, color in boxes:
            left, top, right, bottom = box
            bounds = (x + left * width / image.width, y + 25 + top * height / image.height,
                      x + right * width / image.width, y + 25 + bottom * height / image.height)
            draw.rectangle(bounds, outline=color, width=2)
            draw.text((bounds[0] + 2, max(y + 25, bounds[1] - 13)), label, fill=color, stroke_width=2, stroke_fill="black")

    for index, (label, arm) in enumerate(panels or [("Diagnostic only", {})]):
        status = case["key_visibility"]
        panel(0, index, f"{case['id']}  Ground truth | {status}", reference)
        predictions = [(obj["bbox"], f"{rank}. {obj['label']}", "#ffa082")
                       for rank, obj in enumerate(arm.get("candidates", ()), 1)]
        detail = " | model response error" if arm.get("error") else f" | {len(predictions)} candidates"
        panel(1, index, label + (detail if result else " | evaluation pending"), predictions)
    return canvas


def export(checkpoint, directory, destination):
    data = checkpoint.data
    report = summarize(data)
    stream = io.StringIO()
    if report:
        writer = csv.DictWriter(stream, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    manifest = directory / "recordings" / "manifest.json"
    cases = [*load_recordings(manifest, "collectibles")[0], *load_recordings(manifest, "occlusion")[0]]
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
        archive.writestr("checkpoint.json", json.dumps(data, indent=2))
        archive.writestr("metrics.json", json.dumps(report, indent=2))
        archive.writestr("metrics.csv", stream.getvalue())
        if data["puzzles"]:
            archive.writestr("puzzle_replay.json", json.dumps(data["puzzles"], indent=2))
        for case in cases:
            key = case["id"]
            result = data["grounding"].get(key) or data["occlusion"].get(key)
            if result is not None or case["key_visibility"] == "occluded":
                buffer = io.BytesIO()
                visualization(case, result).save(buffer, format="PNG")
                archive.writestr(f"review/{key.replace(':', '-')}.png", buffer.getvalue())
