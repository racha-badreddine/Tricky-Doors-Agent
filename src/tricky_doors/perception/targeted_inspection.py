"""Bounded, read-only world-object inspection using the existing two-stage backend."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from PIL.Image import Image

from tricky_doors.core.geometry import PixelBox, ScreenGeometry

from .grounding_labels import grounding_subject, label_status, normalize_label
from .hotspot_history import HotspotFrame, HotspotHistory, HotspotSample, history_hud_rejection, match_hotspots
from .hud import inspect_hud, is_hud_label
from .hud_guard import hud_box_rejection
from .small_objects import tile_regions, visible_phrase
from .tap_candidates import TapCandidate, TapPointEvidence, generate_tap_candidates, world_hud_regions
from .two_stage import (
    GroundedObject,
    TwoStagePerceiver,
    _deduplicate,
    _iou,
    _masked_world,
    _non_hud_label,
    _phrases,
)

InspectionStatus = Literal[
    "found", "ambiguous", "not_found", "incompatible_history", "budget_exhausted", "invalid_request", "backend_error",
]
SearchSource = Literal["current_box", "history", "scene_area", "fallback_tile"]
_GENERIC_PROMPTS = ("object", "small object")


@dataclass(frozen=True)
class InspectionBudget:
    max_calls: int = 3
    max_candidates: int = 5

    def __post_init__(self) -> None:
        if (type(self.max_calls) is not int or not 0 <= self.max_calls <= 8
                or type(self.max_candidates) is not int or not 1 <= self.max_candidates <= 10):
            raise ValueError("Inspection budget permits 0–8 grounding calls and 1–10 returned candidates.")


@dataclass(frozen=True)
class InspectionRequest:
    frame: HotspotFrame
    target: str | None = None
    current_bbox: PixelBox | None = None
    history: tuple[HotspotSample, ...] = ()
    hotspot_id: str | None = None
    search_region: PixelBox | None = None
    neighbors: tuple[HotspotSample, ...] = ()
    verified: tuple[TapPointEvidence, ...] = ()
    attempted: tuple[TapPointEvidence, ...] = ()
    action_context: str | None = None
    budget: InspectionBudget = InspectionBudget()


@dataclass(frozen=True)
class InspectionAttempt:
    source: SearchSource
    input_bbox: PixelBox
    prompts: tuple[str, ...]
    history_step: int | None = None


@dataclass(frozen=True)
class InspectionCandidate:
    sample: HotspotSample
    grounding: GroundedObject
    label_evidence: Literal["target_supported", "region_only"]
    hotspot_id: str | None
    tap_candidates: tuple[TapCandidate, ...]


@dataclass(frozen=True)
class InspectionResult:
    status: InspectionStatus
    reasons: tuple[str, ...] = ()
    attempts: tuple[InspectionAttempt, ...] = ()
    candidates: tuple[InspectionCandidate, ...] = ()
    hud_rejections: tuple[dict, ...] = ()


def inspect_target(
    pipeline: TwoStagePerceiver, image: Image, request: InspectionRequest, *, foreground_panel: PixelBox | None = None,
) -> InspectionResult:
    """Inspect fresh pixels with the resident grounder, without scene analysis."""
    frame = request.frame
    geometry = frame.geometry
    if image.size != geometry.size:
        return InspectionResult("invalid_request", ("frame_size_mismatch",))
    if any(box is not None and not geometry.contains_bbox(box) for box in (request.search_region, request.current_bbox)):
        return InspectionResult("invalid_request", ("box_outside_viewport",))
    if request.hotspot_id is not None and (
        not request.hotspot_id.strip() or request.hotspot_id.strip() != request.hotspot_id
    ):
        return InspectionResult("invalid_request", ("invalid_hotspot_id",))
    if any(row.frame != frame for row in request.neighbors):
        return InspectionResult("invalid_request", ("neighbors_from_another_frame",))
    scope = ScreenGeometry(image.size, request.search_region or geometry.viewport)
    if request.current_bbox is not None and not scope.contains_bbox(request.current_bbox):
        return InspectionResult("invalid_request", ("current_box_outside_search_region",))
    search_area = scope.bounds
    frame = replace(frame, foreground_panel=foreground_panel)
    if foreground_panel is not None:
        x1, y1, x2, y2 = search_area
        a, b, c, d = foreground_panel
        search_area = max(x1, a), max(y1, b), min(x2, c), min(y2, d)
        if not scope.contains_bbox(search_area) or (
            request.current_bbox is not None and not frame.allows_world_box(request.current_bbox)
        ):
            return InspectionResult("not_found", ("outside_closeup_panel",))
    if image.mode != "RGB":
        image = image.convert("RGB")
    hud_rejections: list[dict] = []
    if pipeline.hud_filter.enabled:
        if not all(ScreenGeometry(image.size).contains_bbox(box) for box in pipeline.fixed_ui_regions):
            return InspectionResult("invalid_request", ("invalid_fixed_ui_region",))
        _, _, _, current_masks = pipeline._inspect_hud(image)
        masks = list(dict.fromkeys((*current_masks, *frame.excluded_regions)))
        limit = pipeline.hud_filter.overlap_fraction
        frame = replace(frame, excluded_regions=tuple(masks), hud_overlap_fraction=limit)
        if request.current_bbox is not None:
            if blocked := hud_box_rejection(request.current_bbox, frame.excluded_regions, limit,
                                            source="inspection_current_box"):
                return InspectionResult("invalid_request", ("current_box_in_hud",), hud_rejections=(blocked,))

    compatible = []
    rejected = []
    for row in request.history:
        if row.kind == "ui":
            rejected.append("history_not_world")
        elif row.frame.context != frame.context:
            rejected.append("history_context_mismatch")
        elif row.frame.step >= frame.step:
            rejected.append("history_not_earlier")
        elif not frame.accepts(row.frame):
            rejected.append("history_viewport_mismatch")
        elif blocked := history_hud_rejection(row, frame):
            rejected.append("history_box_in_hud")
            hud_rejections.append(blocked)
        else:
            compatible.append(row)
    compatible.sort(key=lambda row: -row.frame.step)
    historical = []
    for row in compatible:
        box = geometry.denormalize_bbox(row.frame.geometry.normalize_bbox(row.bbox))
        if scope.contains_bbox(box) and frame.allows_world_box(box):
            historical.append((row, box))
    if len({row.frame.step for row, _ in historical}) != len(historical):
        return InspectionResult("invalid_request", ("duplicate_history_step",), hud_rejections=tuple(hud_rejections))
    reasons = []
    if rejected:
        reasons.extend(("incompatible_history", *dict.fromkeys(rejected)))
    if len(historical) != len(compatible):
        reasons.append("history_outside_search_region")
    if not historical and request.current_bbox is None and request.target is None and request.search_region is None:
        status: InspectionStatus = "incompatible_history" if request.history else "invalid_request"
        return InspectionResult(status, (*reasons, "no_usable_target_or_region"), hud_rejections=tuple(hud_rejections))

    hint = request.target
    if hint is None and historical:
        label = historical[0][0].label
        if normalize_label(label, layer="world").canonical is not None:
            hint = label
    if hint is not None:
        prompts = _phrases([hint])
        if not prompts or not visible_phrase(prompts[0]) or is_hud_label(grounding_subject(prompts[0])):
            return InspectionResult("invalid_request", (*reasons, "target_requires_a_world_object_description"),
                                    hud_rejections=tuple(hud_rejections))
    else:
        prompts = _GENERIC_PROMPTS
    if request.budget.max_calls == 0:
        return InspectionResult("budget_exhausted", (*reasons, "grounding_call_limit"),
                                hud_rejections=tuple(hud_rejections))
    if not pipeline.hud_filter.enabled:
        if not all(ScreenGeometry(image.size).contains_bbox(box) for box in pipeline.fixed_ui_regions):
            return InspectionResult("invalid_request", (*reasons, "invalid_fixed_ui_region"))
        with pipeline.stage("hud_inventory"):
            ui, inventory, _ = inspect_hud(image)
        masks = list(dict.fromkeys((
            *pipeline.fixed_ui_regions, *frame.excluded_regions, *world_hud_regions(geometry),
            *(row.bbox for row in ui), *(row.bbox for row in inventory),
        )))
    with pipeline.stage("image_preprocessing"):
        world = _masked_world(image, masks)
    clear_of_hud = pipeline._world_clearance(image.size, masks, hud_rejections, "inspection_grounding")
    frame = replace(frame, excluded_regions=tuple(masks))
    neighbors = tuple(replace(row, frame=frame) for row in request.neighbors
                      if row.kind == "ui" or frame.allows_world_box(row.bbox))
    regions: list[tuple[PixelBox, SearchSource, int | None]] = []
    if request.current_bbox is not None:
        regions.append((request.current_bbox, "current_box", None))
    regions.extend((box, "history", row.frame.step) for row, box in historical)
    if not regions:
        regions.append((search_area, "scene_area", None))
    anchor = regions[0][0]
    attempts: list[InspectionAttempt] = []
    detections: list[GroundedObject] = []
    tried: set[PixelBox] = set()

    def search(plan: list[tuple[PixelBox, SearchSource, int | None]], *, stop_on_detection: bool = False) -> bool:
        for box, source, step in plan:
            whole = box == (0, 0, *image.size)
            crop = box if whole else pipeline.refinement.crop_bounds(image.size, box)
            if crop in tried:
                continue
            if len(attempts) >= request.budget.max_calls:
                return False
            tried.add(crop)
            attempts.append(InspectionAttempt(source, crop, prompts, step))
            local = ScreenGeometry(image.size, box)
            for found in pipeline._ground(world, prompts, None if whole else box, suppress=False):
                decoded = found.model_label or found.proposed_label or found.label
                if (scope.contains_point(found.tap_point) and geometry.contains_bbox(found.bbox)
                        and frame.allows_world_point(found.tap_point)
                        and (local.contains_point(found.tap_point) or _iou(found.bbox, box) >= 0.35)
                        and clear_of_hud(found) and _non_hud_label(found)
                        and (hint is None or label_status(prompts[0], decoded, prompts) == "supported")):
                    detections.append(found)
            if stop_on_detection and detections:
                return True
        return True

    error = None
    try:
        finished = search(regions)
        if finished and not detections:
            finished = search([(tile, "fallback_tile", regions[0][2]) for tile in tile_regions(anchor)],
                              stop_on_detection=True)
    except (OSError, RuntimeError, ValueError) as exc:
        error = f"{type(exc).__name__}: {exc}"

    detections = _deduplicate(detections)
    if len(detections) > 1:
        reasons.append("multiple_candidates")
    if error is not None:
        status = "backend_error"
        reasons.append(error)
    elif not finished:
        status = "budget_exhausted"
        reasons.append("grounding_call_limit")
    elif len(detections) > 1:
        status = "ambiguous"
    elif detections:
        status = "found"
    else:
        status = "not_found"
    if not detections:
        return InspectionResult(status, (*reasons, "no_fresh_detection"), tuple(attempts),
                                hud_rejections=tuple(hud_rejections))
    if hint is None:
        reasons.append("generic_region_proposal")

    history = None
    if request.hotspot_id and historical:
        samples = [row for row, _ in historical]
        history = HotspotHistory(request.hotspot_id, samples[0], tuple(samples[1:]))
    candidates = []
    for found in detections[:request.budget.max_candidates]:
        decoded = found.model_label or found.proposed_label or found.label
        name = normalize_label(grounding_subject(decoded), layer="world")
        sample = HotspotSample(frame, found.bbox, name.kind, name.canonical, found.provenance, found.confidence)
        identity = None
        if status == "found":
            conflict = any(
                ScreenGeometry(image.size, row.bbox).contains_point(found.tap_point) or _iou(row.bbox, found.bbox) >= 0.35
                for row in neighbors
            )
            if conflict:
                status = "ambiguous"
                reasons.append("neighboring_hotspot_conflict")
            elif request.hotspot_id and hint is not None:
                if history is not None:
                    prior_label = history.current.label
                    if (prior_label and normalize_label(prior_label, layer="world").canonical
                            and label_status(prior_label, decoded, (prior_label,)) != "supported"):
                        reasons.append("historical_label_conflict")
                    else:
                        matching = match_hotspots(frame, [sample], [history])
                        hud_rejections.extend(matching.hud_rejections)
                        [association] = matching.associations
                        identity = association.hotspot_id
                elif not request.history and request.current_bbox and _iou(found.bbox, request.current_bbox) >= 0.55:
                    identity = request.hotspot_id
        if request.hotspot_id and identity is None and "unconfirmed_hotspot_identity" not in reasons:
            reasons.append("unconfirmed_hotspot_identity")
        taps = generate_tap_candidates(
            sample, history if identity else None, neighbors=neighbors, verified=request.verified if identity else (),
            attempted=request.attempted, action_context=request.action_context, hud_rejections=hud_rejections,
        )
        candidates.append(InspectionCandidate(sample, found, "target_supported" if hint else "region_only", identity, taps))
    if len(detections) > len(candidates):
        reasons.append("candidate_limit")
    return InspectionResult(status, tuple(reasons), tuple(attempts), tuple(candidates), tuple(hud_rejections))
