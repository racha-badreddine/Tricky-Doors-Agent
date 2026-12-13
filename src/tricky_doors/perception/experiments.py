"""Opt-in proposal sources and measurement tools for the World 01 experiments."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from io import BytesIO
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw

from tricky_doors.core.geometry import PixelBox, ScreenGeometry

from .demo import annotate
from .grounding_dino import GroundingDinoBackend
from .grounding_labels import label_status
from .hud import inspect_hud, is_hud_label
from .inventory_identity import inventory_records
from .model_backend import frame_bbox
from .qwen_scene import QwenSceneAnalyzer
from .refinement import RefinementConfig
from .small_objects import class_key
from .two_stage import GroundedObject, TwoStagePerceiver, _area, _deduplicate, _intersection, _iou

MODES = ("updated", "v1", "v2", "v3")
_BACKGROUND = {"room", "background", "wall", "ceiling", "floor", "scenery"}
SAM_MODEL = "facebook/sam-vit-base"
SAM_REVISION = "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f"


class FrameProfiler:
    """Synchronize CUDA at timing boundaries and measure allocator peak deltas."""

    def __init__(self, cuda=None, clock=perf_counter):
        self.cuda = cuda
        self.clock = clock
        self.durations = Counter()
        self.last_profile = None

    def synchronize(self) -> None:
        if self.cuda is not None:
            self.cuda.synchronize()

    @contextmanager
    def stage(self, name: str):
        self.synchronize()
        start = self.clock()
        try:
            yield
        finally:
            self.synchronize()
            self.durations[name] += self.clock() - start

    def measure(self, action):
        self.durations.clear()
        self.synchronize()
        allocated = reserved = None
        if self.cuda is not None:
            allocated = self.cuda.memory_allocated()
            reserved = self.cuda.memory_reserved()
            self.cuda.reset_peak_memory_stats()
        start = self.clock()
        try:
            result = action()
        finally:
            self.synchronize()
            total = self.clock() - start
            stages = {**self.durations, "other": max(0.0, total - sum(self.durations.values()))}
            self.last_profile = {
                "total_seconds": total, "stages_seconds": stages,
                "start_allocated_bytes": allocated, "start_reserved_bytes": reserved,
                "peak_allocated_bytes": self.cuda.max_memory_allocated() if self.cuda is not None else None,
                "peak_reserved_bytes": self.cuda.max_memory_reserved() if self.cuda is not None else None,
            }
        return result, self.last_profile


def runtime_summary(measurements: list[dict]) -> dict:
    def summarize(values: list[float]) -> dict | None:
        if not values:
            return None
        return {"mean": mean(values), "median": median(values), "p95": sorted(values)[ceil(0.95 * len(values)) - 1]}

    stages = sorted({stage for row in measurements for stage in row["stages_seconds"]})
    return {
        "frames": len(measurements),
        "total_seconds": summarize([row["total_seconds"] for row in measurements]),
        "stage_seconds": {name: summarize([row["stages_seconds"].get(name, 0) for row in measurements]) for name in stages},
        "serial_source_work_seconds": summarize([
            row["serial_source_work_seconds"] for row in measurements if "serial_source_work_seconds" in row
        ]),
        **{key: max((row[key] for row in measurements if row[key] is not None), default=None)
           for key in ("peak_allocated_bytes", "peak_reserved_bytes")},
    }


@dataclass(frozen=True)
class ProposalFilter:
    min_edge_fraction: float = 0.002
    max_area_fraction: float = 0.55
    max_hud_overlap: float = 0.25

    def __post_init__(self) -> None:
        if not (0 < self.min_edge_fraction < 0.1 and 0 < self.max_area_fraction < 1 and 0 < self.max_hud_overlap <= 1):
            raise ValueError("Invalid proposal filter settings.")

    def allows(self, obj: GroundedObject, geometry: ScreenGeometry, masks: list[PixelBox]) -> bool:
        if not geometry.contains_bbox(obj.bbox):
            return False
        width, height = geometry.size
        x1, y1, x2, y2 = obj.bbox
        area = _area(obj.bbox)
        if (x2 - x1 < ceil(width * self.min_edge_fraction) or y2 - y1 < ceil(height * self.min_edge_fraction)
                or area > width * height * self.max_area_fraction):
            return False
        if any(is_hud_label(label) or class_key(label) in _BACKGROUND
               for label in (obj.label, obj.model_label or "", obj.proposed_label or "")):
            return False
        x, y = obj.tap_point
        return all(
            not (left <= x < right and top <= y < bottom)
            and _intersection(obj.bbox, (left, top, right, bottom)) < area * self.max_hud_overlap
            for left, top, right, bottom in masks
        )


def fixed_hud(geometry: ScreenGeometry) -> list[PixelBox]:
    return [geometry.denormalize_bbox(region) for region in ((0, 5 / 6, 1, 1), (0.90, 0, 1, 1 / 12))]


def masked_world(image: Image.Image, masks: list[PixelBox]) -> Image.Image:
    world = image.copy()
    draw = ImageDraw.Draw(world)
    for x1, y1, x2, y2 in masks:
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=(96, 96, 96))
    return world


def mask_proposals(masks, scores, geometry: ScreenGeometry) -> list[GroundedObject]:
    proposals = []
    width, height = geometry.size
    for mask, score in zip(masks, scores, strict=True):
        bits = np.asarray(mask, dtype=bool)
        if bits.ndim != 2:
            raise ValueError("SAM must return two-dimensional masks.")
        rows = np.flatnonzero(bits.any(axis=1))
        cols = np.flatnonzero(bits.any(axis=0))
        if not rows.size or not cols.size:
            continue
        mask_height, mask_width = bits.shape
        bbox = frame_bbox((
            cols[0] * width / mask_width, rows[0] * height / mask_height,
            (cols[-1] + 1) * width / mask_width, (rows[-1] + 1) * height / mask_height,
        ), geometry)
        if bbox is not None:
            quality = float(score)
            proposals.append(GroundedObject(
                "unknown", bbox, quality if isfinite(quality) and 0 <= quality <= 1 else None,
                provenance="sam_mask", stage="automatic_mask", label_status="unknown",
            ))
    return proposals


def combine_proposals(semantic: list[GroundedObject], masks: list[GroundedObject], threshold: float) -> list[GroundedObject]:
    """Use each source's own score ordering; keep semantic boxes on cross-source conflicts."""
    if not 0 < threshold <= 1:
        raise ValueError("Union IoU threshold must be in (0, 1].")
    retained = []
    for source in (semantic, masks):
        ordered = sorted(source, key=lambda obj: (
            obj.label_status == "unknown", -(obj.confidence or 0), obj.bbox, obj.label,
        ))
        for obj in ordered:
            if all(_iou(obj.bbox, previous.bbox) < threshold for previous in retained):
                retained.append(obj)
    return retained


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as source:
        return source.convert("RGB")


def overlay_bytes(image: Image.Image, rows: list[GroundedObject]) -> bytes:
    stream = BytesIO()
    annotate(image, rows).save(stream, format="PNG")
    return stream.getvalue()


def make_runtime(mode: str, config: dict, profiler: FrameProfiler, stack):
    """Load only the requested mode and register its cleanup in the caller's stack."""
    grounder = analyzer = segmenter = None
    if mode in {"updated", "v1"}:
        settings = config[mode]
        with profiler.stage("load_dino"):
            grounder = GroundingDinoBackend("cuda", settings["box_threshold"], settings["text_threshold"])
            grounder._load()
        stack.callback(setattr, grounder, "_model", None)
        if mode == "updated":
            analyzer = QwenSceneAnalyzer("cuda", settings["visual_tokens"])
            with profiler.stage("load_qwen"):
                stack.enter_context(analyzer.resident())
    if mode == "v2":
        with profiler.stage("load_sam"):
            from transformers import pipeline

            segmenter = pipeline(
                "mask-generation", model=SAM_MODEL, revision=SAM_REVISION, device=0, dtype="float32",
                model_kwargs={"use_safetensors": True},
            )
    if mode not in MODES[:-1]:
        raise ValueError(f"{mode!r} does not run model inference.")
    return ExperimentPerceiver(mode, config, profiler, grounder=grounder, analyzer=analyzer, segmenter=segmenter)


class ExperimentPerceiver:
    def __init__(self, mode, config, profiler, *, grounder=None, analyzer=None, segmenter=None):
        self.mode, self.config, self.profiler = mode, config, profiler
        self.grounder, self.analyzer, self.segmenter = grounder, analyzer, segmenter
        self.filter = ProposalFilter(**config["filter"])

    def predict(self, image: Image.Image) -> tuple[dict, list[GroundedObject]]:
        geometry = ScreenGeometry(image.size)
        stage = self.profiler.stage
        masks = fixed_hud(geometry)
        if self.mode == "updated":
            settings = self.config["updated"]
            perceiver = TwoStagePerceiver(
                self.analyzer, self.grounder, RefinementConfig(settings["crop_padding"]),
                settings["max_refinements"], tuple(masks), settings["retry_missed"],
            )
            perceiver.stage = stage
            result = perceiver.predict(image)
            records, world = result.records, result.world
            masks = records["excluded_ui_regions"]
        else:
            with stage("hud_inventory"):
                ui, inventory, visible = inspect_hud(image)
                masks.extend(obj.bbox for obj in ui)
                records = {
                    "ui_detections": [obj.record() for obj in ui],
                    "inventory_detections": inventory_records(image, inventory, None),
                    "ui_visibility": visible, "excluded_ui_regions": masks,
                }
            with stage("image_preprocessing"):
                masked = masked_world(image, masks)
            world = self._generic(masked, geometry) if self.mode == "v1" else self._automatic(masked, geometry)
        with stage("postprocessing"):
            filtered = [obj for obj in world if self.filter.allows(obj, geometry, masks)]
            records.update(image_size={"width": image.width, "height": image.height},
                           detections=[obj.record() for obj in filtered], variant=self.mode,
                           proposal_filter=asdict(self.filter), proposals_before_filter=len(world))
        return records, filtered

    def _generic(self, image: Image.Image, geometry: ScreenGeometry) -> list[GroundedObject]:
        prompts = tuple(self.config["v1"]["prompts"])
        with self.profiler.stage("dino"):
            guesses = self.grounder.ground(image, prompts)
        with self.profiler.stage("postprocessing"):
            rows = []
            for guess in guesses:
                bbox = frame_bbox(guess.bbox, geometry)
                if bbox is None:
                    continue
                status = label_status(guess.label, guess.model_label, prompts)
                rows.append(GroundedObject(
                    guess.label if status != "unknown" else "unknown", bbox, guess.confidence,
                    stage="generic_prompts", model_label=guess.model_label, label_status=status,
                    proposed_label=guess.label if status == "unknown" else None,
                ))
            return _deduplicate(rows)

    def _automatic(self, image: Image.Image, geometry: ScreenGeometry) -> list[GroundedObject]:
        with self.profiler.stage("class_agnostic"):
            result = self.segmenter(image, crops_n_layers=0, **self.config["v2"])
        with self.profiler.stage("postprocessing"):
            return mask_proposals(result["masks"], result["scores"], geometry)
