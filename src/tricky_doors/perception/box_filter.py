"""Optional evidence-based filtering for live world hotspot proposals."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

from tricky_doors.core.geometry import ScreenGeometry

from .collectibles import (
    COLLECTIBLE_CLASSES,
    CONFIRMED_COLLECTIBLE_PROVENANCE,
    NATIVE_COLLECTIBLE_PROVENANCE,
    collectible_key,
)
from .grounding_labels import WORLD_HOTSPOT_KINDS, grounding_subject
from .small_objects import class_key
from .two_stage import SMALL_GROUNDING_CONFIDENCE, GroundedObject, TwoStagePrediction, _area, _iou

_COLLECTIBLES = {"key", "coin", "magnet", "fuse", "chess piece", "token", "chip", "matchstick"}
_STRUCTURES = {"door", "locked door", "cabinet", "chest", "fridge", "bookshelf", "window", "safe", "wardrobe"}
_PUZZLE_REGIONS = {"keypad", "puzzle panel", "puzzle board", "chessboard", "sliding tile puzzle", "color chip board"}
_MAX_SUPPORTED_STRUCTURE_AREA = 0.85


@dataclass(frozen=True)
class BoxFilterConfig:
    enabled: bool = False
    min_edge_fraction: float = 0.003
    supported_small_edge_fraction: float = 0.001
    max_area_fraction: float = 0.40
    duplicate_iou: float = 0.80

    def __post_init__(self) -> None:
        if not (isinstance(self.enabled, bool) and 0 < self.supported_small_edge_fraction <= self.min_edge_fraction < 0.1
                and 0 < self.max_area_fraction <= 1 and 0 < self.duplicate_iou <= 1):
            raise ValueError("Invalid live box filter settings.")


def _direct_name(obj: GroundedObject) -> bool:
    if obj.provenance == CONFIRMED_COLLECTIBLE_PROVENANCE:
        return obj.label_status == "supported" and collectible_key(obj.model_label) == obj.label
    return (obj.label_status == "supported" and bool(obj.model_label)
            and grounding_subject(obj.label) == grounding_subject(obj.model_label))


def _strong_name(obj: GroundedObject) -> bool:
    return _direct_name(obj) and (
        obj.provenance == NATIVE_COLLECTIBLE_PROVENANCE or (obj.confidence or 0) >= SMALL_GROUNDING_CONFIDENCE
    )


def _cropped(obj: GroundedObject, geometry: ScreenGeometry) -> bool:
    return (obj.grounding_input_bbox is not None and obj.grounding_input_bbox != geometry.bounds
            and geometry.contains_bbox(obj.grounding_input_bbox)
            and ScreenGeometry(geometry.size, obj.grounding_input_bbox).contains_bbox(obj.bbox))


def _large_exception(obj: GroundedObject, records: dict, geometry: ScreenGeometry, fraction: float) -> str | None:
    grid = records.get("grid_geometry", {})
    grid_panel = grid.get("panel") or {}
    if grid.get("status") == "located" and grid.get("cells") and tuple(grid_panel.get("bbox", ())) == obj.bbox:
        return "located_puzzle_grid"
    panel = records.get("closeup_panel")
    if panel and _direct_name(obj) and geometry.contains_bbox(panel):
        scope = ScreenGeometry(geometry.size, tuple(panel))
        if scope.contains_bbox(obj.bbox):
            return "inside_verified_closeup_panel"
    if not _strong_name(obj):
        return None
    key = class_key(obj.label)
    puzzle = records.get("puzzle", {})
    if key in _PUZZLE_REGIONS:
        if puzzle.get("type_evidence") and tuple((puzzle.get("panel") or {}).get("bbox", ())) == obj.bbox:
            return "recognized_puzzle_panel"
        focus = records.get("foreground_bbox")
        if (records.get("view_type") in {"puzzle", "close_up"} and focus and tuple(focus) != geometry.bounds
                and geometry.contains_bbox(focus) and ScreenGeometry(geometry.size, tuple(focus)).contains_bbox(obj.bbox)):
            return "scoped_puzzle_region"
    if key in _STRUCTURES and fraction <= _MAX_SUPPORTED_STRUCTURE_AREA:
        return "supported_large_structure"
    return None


def _duplicate_reason(obj: GroundedObject, other: GroundedObject, threshold: float) -> str | None:
    if _iou(obj.bbox, other.bbox) < threshold:
        return None
    a, b = (class_key(row.proposed_label or row.label) for row in (obj, other))
    if a == b:
        return "duplicate_same_label"
    if obj.bbox == other.bbox:
        return "duplicate_exact_cross_label"
    # Distinct, directly grounded subjects can overlap, even above the IoU gate.
    if not (_direct_name(obj) and _direct_name(other)):
        return "duplicate_cross_label_unconfirmed"
    return None


def filter_world(prediction: TwoStagePrediction, geometry: ScreenGeometry, config: BoxFilterConfig) -> TwoStagePrediction:
    """Filter ranked world candidates while leaving HUD, inventory and puzzle evidence intact."""
    if not config.enabled:
        return prediction
    width, height = geometry.size
    minimum = (ceil(width * config.min_edge_fraction), ceil(height * config.min_edge_fraction))
    small_minimum = (ceil(width * config.supported_small_edge_fraction), ceil(height * config.supported_small_edge_fraction))
    records = prediction.records
    explicit_small = {class_key(row["label"]) for row in records.get("small_objects", ())}
    decisions: list[dict] = []

    def note(action: str, reason: str, obj: GroundedObject, **details: object) -> None:
        decisions.append({"action": action, "reason": reason, "bbox": list(obj.bbox), "label": obj.label,
                          "model_label": obj.model_label, "confidence": obj.confidence, **details})

    eligible: list[tuple[int, GroundedObject]] = []
    protected: set[int] = set()
    for index, obj in enumerate(prediction.world):
        if not geometry.contains_bbox(obj.bbox):
            note("reject", "invalid_geometry", obj)
            continue
        left, top, right, bottom = obj.bbox
        w, h = right - left, bottom - top
        if w < minimum[0] or h < minimum[1]:
            tiny_collectible = class_key(obj.label) in _COLLECTIBLES or obj.provenance == NATIVE_COLLECTIBLE_PROVENANCE or (
                obj.provenance == CONFIRMED_COLLECTIBLE_PROVENANCE and class_key(obj.label) in COLLECTIBLE_CLASSES
            )
            if (tiny_collectible and _strong_name(obj)
                    and obj.stage in {"small_crop", "crop"} and _cropped(obj, geometry)
                    and w >= small_minimum[0] and h >= small_minimum[1]):
                note("keep_exception", "supported_small_collectible", obj)
            else:
                note("reject", "below_minimum_edges", obj)
                continue
        fraction = _area(obj.bbox) / (width * height)
        if fraction > config.max_area_fraction:
            exception = _large_exception(obj, records, geometry, fraction)
            if exception is None:
                note("reject", "above_maximum_area", obj, area_fraction=fraction)
                continue
            protected.add(index)
            note("keep_exception", exception, obj, area_fraction=fraction)
        eligible.append((index, obj))

    ranked = sorted(eligible, key=lambda row: (row[0] in protected, _direct_name(row[1]), row[1].confidence or 0.0),
                    reverse=True)
    kept: dict[int, GroundedObject] = {}
    disputed: set[int] = set()
    for index, obj in ranked:
        for other_index, other in kept.items():
            if reason := _duplicate_reason(obj, other, config.duplicate_iou):
                note("reject", reason, obj, kept_bbox=list(other.bbox), kept_label=other.label,
                     iou=_iou(obj.bbox, other.bbox))
                if reason == "duplicate_exact_cross_label" and _direct_name(obj) and _direct_name(other):
                    disputed.add(other_index)
                break
        else:
            kept[index] = obj

    world, kinds = [], []
    for index, obj in sorted(kept.items()):
        key = class_key(obj.label)
        recovered = obj.provenance in {CONFIRMED_COLLECTIBLE_PROVENANCE, NATIVE_COLLECTIBLE_PROVENANCE}
        kind = "item" if recovered else WORLD_HOTSPOT_KINDS.get(key, "unknown")
        if obj.label != "unknown" and (index in disputed or not _direct_name(obj)):
            reason = "conflicting_duplicate_labels" if index in disputed else "unconfirmed_decoded_label"
            note("downgrade_label", reason, obj)
            if kind == "item":
                note("downgrade_kind", reason, obj, previous_kind="item", kind="unknown")
            obj = replace(obj, label="unknown", label_status="unknown", proposed_label=obj.proposed_label or obj.label)
            kind = "unknown"
        elif kind == "item" and not (_strong_name(obj) and (recovered or key in explicit_small or _cropped(obj, geometry))):
            note("downgrade_kind", "insufficient_collectible_evidence", obj, previous_kind="item", kind="unknown")
            kind = "unknown"
        world.append(obj)
        kinds.append(kind)
    audit = {"input_count": len(prediction.world), "output_count": len(world), "decisions": decisions}
    filtered_records = {**records, "detections": [obj.record() for obj in world], "box_filter": audit}
    puzzle_world = prediction.puzzle_world if prediction.puzzle_world is not None else tuple(prediction.world)
    return replace(prediction, records=filtered_records, world=world, world_kinds=tuple(kinds), puzzle_world=puzzle_world)
