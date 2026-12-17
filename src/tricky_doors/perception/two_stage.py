"""Standalone scene analysis, scoped grounding, and screenshot review artifacts."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from PIL import Image, ImageDraw

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry

from .collectibles import (
    CLOSE_UP_PROMPTS,
    CONFIRMED_COLLECTIBLE_PROVENANCE,
    CollectibleRecoveryConfig,
    InferenceBudget,
    collectible_key,
)
from .demo import annotate, read_screenshot, write_artifacts
from .grid import locate_cells
from .grounding_dino import (
    GENERIC_V1_BOX_THRESHOLD,
    GENERIC_V1_PROMPTS,
    GENERIC_V1_TEXT_THRESHOLD,
    Grounder,
)
from .grounding_labels import label_status
from .hud import HudDetection, inspect_hud, inspect_positioned_hud, is_hud_label
from .hud_guard import HudFilterConfig, hud_box_rejection
from .inventory_identity import InventoryRecognizer, inventory_records
from .model_backend import Detection, frame_bbox
from .puzzle_inspection import inspect_puzzle_type, inspect_solver_puzzle_type, sliding_block_phrases
from .refinement import RefinementConfig
from .scene_analysis import GridHint, SceneAnalysis, SceneAnalyzer
from .small_objects import SmallCandidate, class_key, collect_candidates, tile_regions, visible_phrase

SMALL_GROUNDING_CONFIDENCE = 0.45


@dataclass(frozen=True)
class GroundedObject:
    label: str
    bbox: PixelBox
    confidence: float | None
    stage: str = "first_pass"
    refinement_crop_bbox: PixelBox | None = None
    first_pass_bbox: PixelBox | None = None
    provenance: str = "grounding_dino"
    prompt: str | None = None
    grounding_input_bbox: PixelBox | None = None
    model_label: str | None = None
    label_status: str = "reported"
    proposed_label: str | None = None

    @property
    def tap_point(self) -> PixelPoint:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) // 2, (y1 + y2) // 2

    def record(self) -> dict:
        return {**asdict(self), "tap_point": self.tap_point, "tap_verified": False}


@dataclass(frozen=True)
class TwoStagePrediction:
    records: dict
    world: list[GroundedObject]
    ui: list[HudDetection]
    inventory: list[HudDetection]
    grid_marks: list[GroundedObject]
    world_kinds: tuple[str, ...] | None = None
    puzzle_world: tuple[GroundedObject, ...] | None = None


def _phrases(values: list[str]) -> tuple[str, ...]:
    normalized = (" ".join(value.lower().replace(".", " ").split())[:100].strip() for value in values)
    return tuple(dict.fromkeys(value for value in normalized if value))[:16]


def _area(box: PixelBox) -> int:
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)


def _intersection(a: PixelBox, b: PixelBox) -> int:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    return max(0, width) * max(0, height)


def _iou(a: PixelBox, b: PixelBox) -> float:
    overlap = _intersection(a, b)
    return overlap / (_area(a) + _area(b) - overlap)


def _deduplicate(objects: list[GroundedObject], grid_pass: bool = False) -> list[GroundedObject]:
    ordered = sorted(objects, key=lambda obj: (obj.label_status != "unknown", obj.confidence or 0.0), reverse=True)
    accepted = []
    for obj in ordered:
        if all(class_key(obj.proposed_label or obj.label) != class_key(prev.proposed_label or prev.label) or not (
            _iou(obj.bbox, prev.bbox) >= 0.65 if grid_pass else _same_instance(obj, prev)
        ) for prev in accepted):
            accepted.append(obj)
    return accepted


def _same_instance(a: GroundedObject, b: GroundedObject) -> bool:
    smaller, larger = sorted((_area(a.bbox), _area(b.bbox)))
    min_size_ratio = 0.40 if a.stage.startswith("small_") and b.stage.startswith("small_") else 0.50
    return _iou(a.bbox, b.bbox) >= 0.55 or (
        smaller >= min_size_ratio * larger and _intersection(a.bbox, b.bbox) >= 0.90 * smaller
    )


def collectible_object_key(obj: GroundedObject) -> str | None:
    return collectible_key(obj.label) or collectible_key(obj.proposed_label) or collectible_key(obj.model_label)


def _collectible_consensus(
    evidence: list[GroundedObject], direct: list[GroundedObject], geometry: ScreenGeometry,
) -> tuple[list[tuple[GroundedObject, list[GroundedObject]]], list[tuple[GroundedObject, str]]]:
    def independent(a: GroundedObject, b: GroundedObject) -> bool:
        if b.provenance == "qwen":
            return True
        a_input, b_input = a.grounding_input_bbox or geometry.bounds, b.grounding_input_bbox or geometry.bounds
        return _iou(a_input, b_input) <= 0.80

    def matching(a: GroundedObject, b: GroundedObject) -> bool:
        return a.label == b.label and _same_instance(a, b)

    ranked = sorted(evidence, key=lambda obj: (obj.stage == "small_crop", obj.confidence or 0.0), reverse=True)
    accepted = []
    rejected = []
    for obj in ranked:
        if any(matching(obj, kept) for kept, _ in accepted):
            rejected.append((obj, "duplicate_instance"))
            continue
        x1, y1, x2, y2 = obj.bbox
        tiny = x2 - x1 < geometry.size[0] * 0.006 or y2 - y1 < geometry.size[1] * 0.006
        conflicting = any(peer.label == obj.label and not matching(obj, peer) for peer in evidence)
        peers = [peer for peer in (*evidence, *direct) if matching(obj, peer) and independent(obj, peer)]
        if tiny or conflicting:
            peers = [peer for peer in peers if peer.provenance == "qwen" or (
                peer.stage == "small_crop" and (peer.confidence or 0.0) >= SMALL_GROUNDING_CONFIDENCE
            )]
        if (obj.confidence or 0.0) < SMALL_GROUNDING_CONFIDENCE:
            rejected.append((obj, "weak_dino_score"))
        elif (tiny or conflicting) and obj.stage != "small_crop":
            rejected.append((obj, "requires_local_crop"))
        elif not peers:
            rejected.append((obj, "no_independent_spatial_support"))
        else:
            accepted.append((obj, peers))
    return accepted, rejected


def generic_objects(
    guesses: Iterable[Detection], geometry: ScreenGeometry, prompts: tuple[str, ...], *, deduplicate: bool = True,
) -> list[GroundedObject]:
    """Convert generic prompt detections using the World 01 v1 label and box rules."""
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
    return _deduplicate(rows) if deduplicate else rows


def _masked_world(image: Image.Image, masks: list[PixelBox]) -> Image.Image:
    world = image.copy()
    draw = ImageDraw.Draw(world)
    for x1, y1, x2, y2 in masks:
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=(96, 96, 96))
    return world


def _hud_clearance(size: PixelPoint, masks: list[PixelBox]) -> Callable[[GroundedObject], bool]:
    viewports = [ScreenGeometry(size, region) for region in masks]

    def clear(obj: GroundedObject) -> bool:
        return all(
            not viewport.contains_point(obj.tap_point)
            and _intersection(obj.bbox, viewport.bounds) < _area(obj.bbox) * 0.5
            for viewport in viewports
        )

    return clear


def _non_hud_label(obj: GroundedObject) -> bool:
    return not any(is_hud_label(label) for label in (obj.label, obj.model_label or "", obj.proposed_label or ""))


def _focus(scene: SceneAnalysis, geometry: ScreenGeometry) -> PixelBox | None:
    if scene.view_type == "room":
        return geometry.bounds
    if scene.foreground_region is None:
        return None if scene.foreground_region_invalid or scene.background_objects else geometry.bounds
    try:
        return geometry.denormalize_bbox(tuple(edge / 1000 for edge in scene.foreground_region))
    except ValueError:
        return None


def _probe_grid(foreground_objects: list[str]) -> GridHint | None:
    panel_names = ("puzzle panel", "keypad", "control panel")
    for phrase in _phrases(foreground_objects):
        if visible_phrase(phrase) and any(name in phrase for name in panel_names):
            return GridHint(rows=3, columns=3, panel_label=phrase, cell_label="square button")
    return None


class PredictionHUD:
    """Shared classical HUD, inventory and prediction-refresh behavior."""

    def __init__(self, hud_filter, collectible_recovery, inventory_recognizer, fixed_ui_regions=()):
        self.fixed_ui_regions = fixed_ui_regions
        self.inventory_recognizer = inventory_recognizer
        self.hud_filter = hud_filter or HudFilterConfig()
        self.collectible_recovery = collectible_recovery or CollectibleRecoveryConfig()
        self.stage = nullcontext

    def _inspect_hud(
        self, image: Image.Image,
    ) -> tuple[list[HudDetection], list[HudDetection], dict[str, bool], list[PixelBox]]:
        geometry = ScreenGeometry(image.size)
        if not all(geometry.contains_bbox(region) for region in self.fixed_ui_regions):
            raise ValueError("fixed UI regions must be nonempty boxes inside the screenshot")
        with self.stage("hud_inventory"):
            detect = inspect_positioned_hud if self.hud_filter.enabled else inspect_hud
            ui, inventory, visibility = detect(image)
        protected = ui + inventory if self.hud_filter.enabled or self.collectible_recovery.enabled else ui
        masks = list(dict.fromkeys((*self.fixed_ui_regions, *(obj.bbox for obj in protected))))
        return ui, inventory, visibility, masks

    def _world_clearance(
        self, size: PixelPoint, masks: list[PixelBox], decisions: list[dict], source: str,
    ) -> Callable[[GroundedObject], bool]:
        if not self.hud_filter.enabled:
            return _hud_clearance(size, masks)
        regions = tuple(masks)

        def clear(obj: GroundedObject) -> bool:
            rejected = hud_box_rejection(obj.bbox, regions, self.hud_filter.overlap_fraction, source=source,
                                         label=obj.label, model_label=obj.model_label)
            if rejected is not None:
                decisions.append(rejected)
            return rejected is None

        return clear

    def _hud_audit(self, decisions: list[dict], masks: list[PixelBox]) -> dict:
        if not self.hud_filter.enabled:
            return {}
        return {"hud_filter": {"overlap_fraction": self.hud_filter.overlap_fraction,
                               "regions": [list(box) for box in masks], "rejections": decisions}}

    def _hud_records(
        self, image: Image.Image, ui: list[HudDetection], inventory: list[HudDetection],
        visibility: dict[str, bool], masks: list[PixelBox],
    ) -> dict:
        with self.stage("hud_inventory"):
            return {
                "ui_detections": [obj.record() for obj in ui],
                "ui_visibility": visibility,
                "inventory_detections": inventory_records(image, inventory, self.inventory_recognizer),
                "excluded_ui_regions": masks,
            }

    def refresh_hud(
        self, image: Image.Image, prediction: TwoStagePrediction, *, rejections: list[dict] | None = None,
    ) -> TwoStagePrediction | None:
        """Read current HUD and inventory if the world prediction's masks still apply."""
        ui, inventory, visibility, masks = self._inspect_hud(image)
        unsafe = False
        if self.hud_filter.enabled:
            clear = self._world_clearance(image.size, masks, rejections if rejections is not None else [], "cache")
            validations = [clear(obj) for obj in prediction.world]
            unsafe = not all(validations)
        if unsafe or masks != prediction.records["excluded_ui_regions"] or ui != prediction.ui:
            return None
        records = {**prediction.records, **self._hud_records(image, ui, inventory, visibility, masks)}
        return replace(prediction, records=records, ui=ui, inventory=inventory)

class TwoStagePerceiver(PredictionHUD):
    def __init__(
        self,
        analyzer: SceneAnalyzer,
        grounder: Grounder,
        refinement: RefinementConfig,
        max_refinements: int = 0,
        fixed_ui_regions: tuple[PixelBox, ...] = (),
        retry_missed: int = 0,
        inventory_recognizer: InventoryRecognizer | None = None,
        hud_filter: HudFilterConfig | None = None,
        collectible_recovery: CollectibleRecoveryConfig | None = None,
    ) -> None:
        if min(max_refinements, retry_missed) < 0:
            raise ValueError("refinement counts must be nonnegative")
        self.analyzer = analyzer
        self.grounder = grounder
        self.refinement = refinement
        self.max_refinements = max_refinements
        self.retry_missed = retry_missed
        super().__init__(hud_filter, collectible_recovery, inventory_recognizer, fixed_ui_regions)

    def _ground(
        self, image: Image.Image, prompts: tuple[str, ...], region: PixelBox | None = None, *, grid_pass: bool = False,
        suppress: bool = True, budget: InferenceBudget | None = None, recovery: bool = False,
    ) -> list[GroundedObject]:
        if budget is not None:
            prompts = budget.take_dino(prompts, recovery=recovery)
        if not prompts:
            return []
        crop = self.refinement.prepare_crop(image, region) if region is not None else None
        model_image = crop.image if crop is not None else image
        geometry = ScreenGeometry(model_image.size)
        grounded = []
        with self.stage("dino"):
            candidates = self.grounder.ground(model_image, prompts)
        for detection in candidates:
            bbox = frame_bbox(detection.bbox, geometry)
            label = detection.label.strip().lower()
            if bbox is None or not label:
                continue
            if crop is not None:
                bbox = crop.remap_bbox(bbox)
            score = detection.confidence
            confidence = float(score) if score is not None and 0 <= score <= 1 else None
            status = label_status(label, detection.model_label, prompts)
            grounded.append(GroundedObject(label if status != "unknown" else "unknown", bbox, confidence,
                                           prompt=prompts[0] if len(prompts) == 1 else None,
                                           grounding_input_bbox=crop.bbox if crop is not None else None,
                                           model_label=detection.model_label, label_status=status,
                                           proposed_label=label if status == "unknown" else None))
        return _deduplicate(grounded, grid_pass) if suppress else grounded

    def _ground_small(
        self, image: Image.Image, candidates: list[SmallCandidate], detections: list[GroundedObject],
        focus: PixelBox | None, allowed: Callable[[GroundedObject], bool], background_only: set[str],
        *, deduplicate_world: bool = True, budget: InferenceBudget | None = None,
    ) -> tuple[list[GroundedObject], list[dict]]:
        size = image.size
        frame = (0, 0, *size)
        found: list[GroundedObject] = []
        audit = []
        remaining_retries = self.retry_missed
        for index, candidate in enumerate(candidates):
            record = asdict(candidate)
            audit.append(record)
            attempts: list[dict] = []
            record.update(attempts=attempts, localized=False)
            if focus is None or index >= 8:
                record["status"] = "scope_unresolved" if focus is None else "candidate_limit"
                continue
            parent_key = class_key(candidate.parent) if candidate.parent else None
            parent = next((obj.bbox for obj in detections if class_key(obj.label) == parent_key), None)
            if parent is None and parent_key in background_only:
                record["status"] = "parent_outside_foreground"
                continue
            anchor = parent or focus
            scope = ScreenGeometry(size, anchor)

            def search(region: PixelBox, stage: str, prompt: str, attempts=attempts, scope=scope) -> list[GroundedObject]:
                whole = region == frame
                crop_bbox = frame if whole else self.refinement.crop_bounds(size, region)
                boxes = [replace(obj, stage=stage) for obj in self._ground(
                    image, (prompt,), None if whole else region, suppress=deduplicate_world, budget=budget,
                ) if allowed(obj) and scope.contains_point(obj.tap_point) and _area(obj.bbox) <= 0.16 * _area(scope.bounds)]
                attempts.append({"stage": stage, "prompt": prompt, "input_bbox": crop_bbox, "accepted_boxes": len(boxes)})
                return boxes

            matches = search(anchor, "small_parent" if parent else "small_first_pass", candidate.label)
            retry_evidence = matches if deduplicate_world else _deduplicate(matches)
            supported = [obj for obj in retry_evidence if obj.label_status != "unknown"]
            if remaining_retries and (len(supported) != 1 or (supported[0].confidence or 0.0) < SMALL_GROUNDING_CONFIDENCE):
                remaining_retries -= 1
                prompt = f"small {candidate.label}" if candidate.label == class_key(candidate.label) else candidate.label
                for region in tile_regions(anchor):
                    matches.extend(search(region, "small_crop", prompt))
            localized = _deduplicate(matches) if deduplicate_world else matches
            found.extend(localized)
            confirmed = any(obj.label_status != "unknown" for obj in localized)
            status = "localized" if confirmed else "label_unresolved" if localized else "unlocalized"
            record.update(localized=confirmed, status=status)
        return found, audit

    def _refine(
        self, image: Image.Image, seed: GroundedObject, allowed: Callable[[GroundedObject], bool],
        budget: InferenceBudget | None = None,
    ) -> GroundedObject:
        crop_bbox = self.refinement.crop_bounds(image.size, seed.bbox)
        candidates = self._ground(image, _phrases([seed.label]), seed.bbox, budget=budget)
        for obj in candidates:
            if obj.label_status != "unknown" and class_key(obj.label) == class_key(seed.label) and allowed(obj) and (
                _iou(obj.bbox, seed.bbox) >= 0.35
            ):
                return replace(obj, stage="crop", refinement_crop_bbox=crop_bbox, first_pass_bbox=seed.bbox)
        return replace(seed, refinement_crop_bbox=crop_bbox)

    def _ground_collectibles(
        self, image: Image.Image, scene: SceneAnalysis, candidates: list[SmallCandidate],
        detections: list[GroundedObject], focus: PixelBox | None,
        clear_of_ui: Callable[[GroundedObject], bool], budget: InferenceBudget, collectible_hints: tuple[str, ...],
    ) -> tuple[list[GroundedObject], list[GroundedObject], dict]:
        geometry = ScreenGeometry(image.size)
        frame = geometry.bounds
        hinted = [key for row in candidates if (key := collectible_key(row.label))]
        direct = [GroundedObject(key, row.bbox, None, stage="direct_qwen", provenance="qwen",
                                 model_label=row.model_label, label_status="supported")
                  for row in scene.direct_groundings
                  if (key := collectible_key(row.label)) and geometry.contains_bbox(row.bbox)]
        use_vocabulary = scene.view_type == "close_up" and self.collectible_recovery.close_up_vocabulary
        vocabulary = CLOSE_UP_PROMPTS if use_vocabulary else ()
        prompts = tuple(dict.fromkeys((*collectible_hints, *hinted, *(obj.label for obj in direct), *vocabulary)))[:8]
        attempts: list[dict] = []
        rejected: list[dict] = []
        evidence: list[GroundedObject] = []
        tried: set[PixelBox] = set()

        def reject(obj: GroundedObject, reason: str) -> None:
            rejected.append({"reason": reason, "proposal": obj.record()})

        def allowed(obj: GroundedObject) -> bool:
            if not (clear_of_ui(obj) and _non_hud_label(obj)):
                reject(obj, "hud_excluded")
                return False
            x1, y1, x2, y2 = obj.bbox
            if (x2 - x1 < max(2, image.width * 0.001) or y2 - y1 < max(2, image.height * 0.001)
                    or _area(obj.bbox) > 0.16 * _area(frame)):
                reject(obj, "implausible_size")
                return False
            return True

        direct = [obj for obj in direct if allowed(obj)]

        def search(region: PixelBox, source: str) -> None:
            if not prompts or budget.remaining == 0 or budget.recovery_batches >= budget.max_recovery_calls:
                return
            crop = None if region == frame else region
            actual = frame if crop is None else self.refinement.crop_bounds(image.size, crop)
            if actual in tried:
                return
            tried.add(actual)
            scope = ScreenGeometry(image.size, region)
            attempts.append({"source": source, "input_bbox": actual, "prompts": prompts})
            for obj in self._ground(image, prompts, crop, suppress=False, budget=budget, recovery=True):
                obj = replace(obj, stage="small_crop" if crop else "small_full")
                key = collectible_key(obj.label)
                if obj.label_status != "supported" or key not in prompts or collectible_key(obj.model_label) != key:
                    reject(obj, "unconfirmed_decoded_collectible")
                elif not scope.contains_point(obj.tap_point):
                    reject(obj, "outside_search_region")
                elif allowed(obj):
                    evidence.append(replace(obj, label=key))

        search(frame, "full_frame")
        # Search one parent or the foreground first, then widen across the whole world view.
        parent_classes = {class_key(row.parent) for row in candidates if row.parent and collectible_key(row.label)}
        parent = next((row.bbox for row in detections if class_key(row.label) in parent_classes), None)
        if parent is not None:
            search(parent, "parent")
        elif focus is not None:
            search(focus, "foreground")
        if direct:
            search(direct[0].bbox, "qwen_region")
        for tile in tile_regions(frame):
            search(tile, "tile")
        # A target seen only once can still be confirmed by a tighter fresh view.
        supported, remaining = _collectible_consensus(evidence, direct, geometry)
        for obj, _ in remaining:
            if (obj.confidence or 0.0) >= SMALL_GROUNDING_CONFIDENCE and not any(
                obj.label == kept.label and _same_instance(obj, kept) for kept, _ in supported
            ):
                search(obj.bbox, "confirmation")
        supported, remaining = _collectible_consensus(evidence, direct, geometry)
        for obj, reason in remaining:
            reject(obj, reason)
        for obj in direct:
            if not any(obj.label == kept.label and _same_instance(obj, kept) for kept, _ in supported):
                reject(obj, "qwen_without_confirmed_dino")
        audit = {
            "attempts": attempts,
            "accepted": [{"proposal": obj.record(), "corroboration": [row.record() for row in peers]}
                         for obj, peers in supported],
            "rejected": rejected,
            "supplemental_prompt_classes": collectible_hints,
        }
        return [replace(obj, provenance=CONFIRMED_COLLECTIBLE_PROVENANCE) for obj, _ in supported], evidence, audit

    def _grid(
        self, image: Image.Image, hint: GridHint, scope: PixelBox | None, allowed: Callable[[GroundedObject], bool],
        budget: InferenceBudget | None = None,
    ) -> tuple[dict, list[GroundedObject], list[GroundedObject]]:
        panels = [obj for obj in self._ground(image, _phrases([hint.panel_label]), scope, budget=budget)
                  if obj.label_status != "unknown" and allowed(obj)]
        fits = []
        for panel in panels[:3]:
            candidates = self._ground(image, _phrases([hint.cell_label]), panel.bbox, grid_pass=True, budget=budget)
            cells = [obj for obj in candidates if obj.label_status != "unknown" and allowed(obj)]
            layout = locate_cells(panel.bbox, [obj.bbox for obj in cells])
            if layout:
                ordered = [cells[cell.box_index] for cell in layout]
                fits.append((panel, layout, ordered))
        if len(fits) != 1:
            status = "grid_unconfirmed" if panels else "panel_not_grounded"
            return {"status": status, "cells": []}, [], panels
        panel, layout, ordered = fits[0]
        records = [dict(replace(obj, stage="grid_crop").record(), row=cell.row, column=cell.column)
                   for cell, obj in zip(layout, ordered, strict=True)]
        marks = [replace(obj, label=f"cell {cell.row + 1},{cell.column + 1}")
                 for cell, obj in zip(layout, ordered, strict=True)]
        return {"status": "located", "panel": panel.record(), "cells": records}, [panel, *marks], panels

    def predict_generic(
        self, image: Image.Image, *, deduplicate_world: bool = True, budget: InferenceBudget | None = None,
    ) -> TwoStagePrediction:
        """Run the frozen v1 detector with the live pipeline's HUD exclusions."""
        geometry = ScreenGeometry(image.size)
        ui, inventory, visibility, masks = self._inspect_hud(image)
        with self.stage("image_preprocessing"):
            world_image = _masked_world(image, masks)
        prompts = GENERIC_V1_PROMPTS if budget is None else budget.take_dino(GENERIC_V1_PROMPTS)
        with self.stage("generic_dino"):
            guesses = self.grounder.ground(
                world_image, prompts,
                box_threshold=GENERIC_V1_BOX_THRESHOLD, text_threshold=GENERIC_V1_TEXT_THRESHOLD,
            )
        rejections: list[dict] = []
        clear_of_ui = self._world_clearance(image.size, masks, rejections, "generic_dino")
        world = generic_objects(guesses, geometry, GENERIC_V1_PROMPTS,
                                deduplicate=deduplicate_world and not self.hud_filter.enabled)
        world = [obj for obj in world if clear_of_ui(obj) and _non_hud_label(obj)]
        if deduplicate_world and self.hud_filter.enabled:
            world = _deduplicate(world)
        records = {
            "analyzer": {"model": None, "revision": None},
            "grounder": {"model": self.grounder.model_id, "revision": self.grounder.revision},
            "view_type": "room",  # Published only after ModelPerceiver verifies room continuity.
            "puzzle_hints": [],
            "puzzle": {"type": "unknown", "type_evidence": []},
            "grid_geometry": {"status": "not_requested", "cells": []},
            **self._hud_records(image, ui, inventory, visibility, masks),
            **self._hud_audit(rejections, masks),
        }
        return TwoStagePrediction(records, world, ui, inventory, [])

    def predict(
        self, image: Image.Image, *, deduplicate_world: bool = True,
        budget: InferenceBudget | None = None, collectible_hints: tuple[str, ...] = (),
    ) -> TwoStagePrediction:
        """Analyze an RGB screenshot in memory, using its original pixel coordinates."""
        geometry = ScreenGeometry(image.size)
        if budget is None and self.collectible_recovery.enabled:
            config = self.collectible_recovery
            budget = InferenceBudget(config.max_model_calls, config.max_recovery_calls)
        ui, inventory, ui_visibility, masks = self._inspect_hud(image)
        if budget is not None:
            # The analyzer can retry once. Account for both before dispatch, including error paths.
            budget.qwen_generations += 2
        with self.stage("qwen"):
            scene = self.analyzer.analyze(image)
        if budget is not None:
            budget.qwen_generations -= 2 - (len(scene.qwen_scene_attempts) or 1)
        small_candidates = collect_candidates(scene)
        if self.collectible_recovery.enabled and budget is not None and (
            collectible_hints or any(collectible_key(row.label) for row in (*small_candidates, *scene.direct_groundings))
            or (scene.view_type == "close_up" and self.collectible_recovery.close_up_vocabulary)
        ):
            budget.reserved_for_recovery = min(2, budget.max_recovery_calls)
        focus = _focus(scene, geometry)
        ui_prompts = _phrases(scene.ui_objects)
        with self.stage("image_preprocessing"):
            world = _masked_world(image, masks)
        rejections: list[dict] = []
        clear_of_ui = self._world_clearance(image.size, masks, rejections, "qwen_dino")

        grid: dict = {"status": "not_requested", "cells": []}
        marks: list[GroundedObject] = []
        panels: list[GroundedObject] = []
        focus_from_grid = False
        puzzle_type, puzzle_evidence = inspect_puzzle_type(scene)
        solver_kind, solver_evidence = inspect_solver_puzzle_type(scene)
        block_phrases = sliding_block_phrases([scene.scene_description, *scene.foreground_objects, *scene.puzzle_hints])
        grid_supported = solver_kind == "unknown" and not solver_evidence and not block_phrases and (
            puzzle_type == "keypad" or (puzzle_type == "unknown" and not puzzle_evidence)
        )
        grid_hint = (scene.grid or _probe_grid(scene.foreground_objects)) if grid_supported else None
        if grid_hint is not None and (focus is None or scene.foreground_region_invalid):
            grid, marks, panels = self._grid(world, grid_hint, None, clear_of_ui, budget)
            if grid["status"] == "located":
                focus = marks[0].bbox
                focus_from_grid = True

        scope = focus if focus != geometry.bounds else None
        detections = []
        small_classes = {class_key(item.label) for item in small_candidates[:8]}
        world_prompts: tuple[str, ...] = ()
        removed = 0
        viewport = ScreenGeometry(image.size, focus)

        def allowed(obj: GroundedObject) -> bool:
            return (clear_of_ui(obj) and _non_hud_label(obj)
                    and (focus is not None or obj.label_status != "unknown")
                    and viewport.contains_point(obj.tap_point))

        world_objects = scene.foreground_objects
        if scene.view_type == "room" and not focus_from_grid:
            world_objects = [*world_objects, *scene.background_objects]
        excluded_classes = small_classes | {class_key(phrase) for phrase in ui_prompts}
        if focus is None:
            excluded_classes.update(map(class_key, scene.background_objects))
        distinct: dict[str, str] = {}
        for phrase in _phrases(world_objects):
            key = class_key(phrase)
            collect = self.collectible_recovery.enabled and collectible_key(phrase)
            if not collect and visible_phrase(phrase) and not is_hud_label(phrase) and key not in excluded_classes:
                distinct.setdefault(key, phrase)
        world_prompts = tuple(distinct.values())
        if world_prompts:
            raw_detections = [obj for obj in self._ground(world, world_prompts, scope, suppress=False, budget=budget)
                              if allowed(obj)]
            with self.stage("combination_deduplication"):
                detections = _deduplicate(raw_detections) if deduplicate_world else raw_detections
            removed = len(raw_detections) - len(detections)
            seeds = sorted((index for index, obj in enumerate(detections) if obj.label_status != "unknown"),
                           key=lambda index: _area(detections[index].bbox))
            for index in seeds[:self.max_refinements]:
                detections[index] = self._refine(world, detections[index], allowed, budget)
        else:
            seeds = []
        if grid_hint is not None and grid["status"] == "not_requested":
            grid, marks, panels = self._grid(world, grid_hint, scope, allowed, budget)

        foreground_classes = {class_key(phrase) for phrase in scene.foreground_objects}
        background_only = {class_key(phrase) for phrase in scene.background_objects} - foreground_classes if scope else set()
        recovery_audit = None
        collectible_evidence: list[GroundedObject] = []
        if self.collectible_recovery.enabled and budget is not None:
            parents = detections
            budget.reserved_for_recovery = 0
            detections = [obj for obj in detections if collectible_object_key(obj) is None]
            recovered, collectible_evidence, recovery_audit = self._ground_collectibles(
                world, scene, small_candidates, parents, focus, clear_of_ui, budget, collectible_hints,
            )
            recovery_audit["rejected"].extend(
                {"reason": "unconfirmed_scene_prompt", "proposal": obj.record()}
                for obj in parents if collectible_object_key(obj) is not None
            )
            detections = [*detections, *recovered]
            small_candidates = [row for row in small_candidates if collectible_key(row.label) is None]
        small_detections, candidate_audit = self._ground_small(
            world, small_candidates, detections if deduplicate_world else _deduplicate(detections), focus,
            allowed if focus is not None else clear_of_ui, background_only,
            deduplicate_world=deduplicate_world, budget=budget,
        )
        if recovery_audit is not None:
            small_detections = [obj for obj in small_detections if collectible_object_key(obj) is None]
        prior_count = len(detections) + len(small_detections)
        refinement_attempted = min(self.max_refinements, len(seeds))
        with self.stage("combination_deduplication"):
            combined = detections + small_detections
            puzzle_world = _deduplicate(combined)
            detections = puzzle_world if deduplicate_world else combined

        if scene.grid is None and grid_hint is not None:
            grid["prompt_source"] = "panel_probe"

        evidence_keys = {class_key(phrase) for phrase in puzzle_evidence if class_key(phrase) != "chess pieces"}
        if not panels:
            panels = [obj for obj in puzzle_world if obj.label_status != "unknown" and class_key(obj.label) in evidence_keys]
        panel = grid.get("panel") or (panels[0].record() if len(panels) == 1 else None)
        grounding_scope = "foreground_crop" if scope else "full_frame"
        if focus is None:
            grounding_scope = "foreground_prompts_full_frame" if world_prompts else "unresolved"
        result = {
            "analyzer": {"model": self.analyzer.model_id, "revision": self.analyzer.revision},
            "grounder": {"model": self.grounder.model_id, "revision": self.grounder.revision},
            "image_size": {"width": image.width, "height": image.height},
            **scene.model_dump(mode="json", exclude={"foreground_region_invalid"}),
            "foreground_bbox": focus,
            "grounding_scope": grounding_scope,
            "detections": [obj.record() for obj in detections],
            **self._hud_records(image, ui, inventory, ui_visibility, masks),
            **self._hud_audit(rejections, masks),
            "grounding_prompts": world_prompts,
            "small_object_candidates": candidate_audit,
            "duplicates_removed": removed + prior_count - len(detections),
            "grid_geometry": grid,
            "puzzle": {
                "type": puzzle_type, "type_evidence": puzzle_evidence,
                "panel": panel,
                "panel_status": "located" if panel else "ambiguous" if panels else "unresolved",
                "layout_status": grid["status"] if grid_supported else "unsupported",
                "state": None, "state_status": "not_extracted",
            },
            "refinement": {"padding_px": self.refinement.padding_px, "max_objects": self.max_refinements,
                           "attempted": refinement_attempted, "retry_missed": self.retry_missed,
                           "accepted": sum(obj.stage == "crop" for obj in detections)},
        }
        if scene.foreground_region_invalid:
            result["foreground_region_invalid"] = True
        if solver_kind != "unknown":
            result["puzzle"]["solver_kind_candidate"] = solver_kind
        if scene.qwen_scene_attempts:
            result["qwen_scene_attempts"] = scene.qwen_scene_attempts
        if focus_from_grid:
            result["foreground_source"] = "grid_panel"
        if scene.direct_grounding_audit:
            result["direct_grounding"] = {
                **scene.direct_grounding_audit,
                "candidates": [asdict(obj) for obj in scene.direct_groundings],
            }
        if recovery_audit is not None:
            recovery_audit["budget"] = budget.record()
            result["collectible_recovery"] = recovery_audit
            puzzle_world = _deduplicate([*puzzle_world, *collectible_evidence])
        return TwoStagePrediction(
            result, detections, ui, inventory, marks,
            puzzle_world=tuple(puzzle_world) if not deduplicate_world or recovery_audit is not None else None,
        )

    def run(self, image_path: Path, output_dir: Path) -> tuple[Path, Path]:
        image = read_screenshot(image_path, output_dir)
        prediction = self.predict(image)
        records = prediction.records
        result = {
            "analyzer": records["analyzer"], "grounder": records["grounder"],
            "image": str(image_path), **records,
        }
        overlay = annotate(image, prediction.world)
        overlay = annotate(overlay, prediction.ui, "#e493ff")
        overlay = annotate(overlay, prediction.inventory, "#e6af62")
        return write_artifacts(output_dir, result, annotate(overlay, prediction.grid_marks, "#68f098"))
