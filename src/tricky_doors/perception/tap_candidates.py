"""Propose bounded screenshot coordinates from compatible hotspot evidence."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry, UnitBox, UnitPoint

from .hotspot_history import HotspotFrame, HotspotHistory, HotspotSample, box_overlap
from .hud_guard import hud_box_rejection

TapOrigin = Literal["verified_success", "current_center", "shared_overlap", "historical_center", "historical_only"]
_ORIGIN_PRIORITY: tuple[TapOrigin, ...] = (
    "verified_success", "current_center", "shared_overlap", "historical_center", "historical_only",
)


@dataclass(frozen=True)
class TapPointEvidence:
    frame: HotspotFrame
    point: PixelPoint
    action_context: str

    def __post_init__(self) -> None:
        if not self.action_context.strip():
            raise ValueError("Tap evidence requires an action context.")


@dataclass(frozen=True)
class TapCandidateConfig:
    limit: int = 5
    previous_limit: int = 3
    separation_px: float = 6.0

    def __post_init__(self) -> None:
        if (type(self.limit) is not int or self.limit < 0 or type(self.previous_limit) is not int
                or self.previous_limit < 0 or not isfinite(self.separation_px) or self.separation_px < 0):
            raise ValueError("Invalid tap candidate limit, history depth or separation.")


@dataclass(frozen=True)
class TapCandidate:
    point: PixelPoint
    origin: TapOrigin
    source_steps: tuple[int, ...]
    supporting_steps: tuple[int, ...]


def _contains(box: UnitBox | PixelBox, point: UnitPoint | PixelPoint) -> bool:
    return box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]


def _center(box: UnitBox) -> UnitPoint:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _outside_box(box: UnitBox, overlap: UnitBox) -> tuple[UnitBox, ...]:
    x1, y1, x2, y2 = box
    u1, v1, u2, v2 = overlap
    return tuple(region for region in ((x1, y1, u1, y2), (u2, y1, x2, y2), (u1, y1, u2, v1), (u1, v2, u2, y2))
                 if region[0] < region[2] and region[1] < region[3])


def _point_in_frame(evidence: TapPointEvidence, frame: HotspotFrame, action_context: str | None) -> PixelPoint | None:
    old = evidence.frame
    same_frame = (old.context, old.geometry, old.step) == (frame.context, frame.geometry, frame.step)
    if (action_context != evidence.action_context or (not same_frame and not frame.accepts(old))
            or not old.geometry.contains_point(evidence.point)):
        return None
    return frame.geometry.denormalize_point(old.geometry.normalize_point(evidence.point))


def world_hud_regions(geometry: ScreenGeometry) -> tuple[PixelBox, ...]:
    """Conservative screen-relative fallback when HUD detection misses a region."""
    return tuple(geometry.denormalize_bbox(region) for region in ((0, 5 / 6, 1, 1), (0.90, 0, 1, 1 / 12)))


def generate_tap_candidates(
    current: HotspotSample,
    history: HotspotHistory | None = None,
    *,
    neighbors: Sequence[HotspotSample] = (),
    verified: Sequence[TapPointEvidence] = (),
    attempted: Sequence[TapPointEvidence] = (),
    action_context: str | None = None,
    config: TapCandidateConfig = TapCandidateConfig(),
    hud_rejections: list[dict] | None = None,
) -> tuple[TapCandidate, ...]:
    """Rank candidate points for a visible hotspot. Pass history from an accepted association."""
    frame = current.frame
    geometry = frame.geometry
    if any(neighbor.frame != frame for neighbor in neighbors):
        raise ValueError("Neighbor boxes must come from the current frame.")
    if config.limit == 0:
        return ()
    if current.kind != "ui" and frame.hud_overlap_fraction is not None:
        if rejected := hud_box_rejection(current.bbox, frame.excluded_regions, frame.hud_overlap_fraction,
                                         source="tap_candidate_box", label=current.label):
            if hud_rejections is not None:
                hud_rejections.append(rejected)
            return ()

    def normalized(sample: HotspotSample) -> UnitBox:
        return sample.frame.geometry.normalize_bbox(sample.bbox)

    box = normalized(current)
    earlier = history.compatible_samples(frame, config.previous_limit, hud_rejections) if history else ()
    footprints = [(frame.step, box)]
    proposals: list[tuple[PixelPoint, TapOrigin, tuple[int, ...]]] = [
        (((current.bbox[0] + current.bbox[2]) // 2, (current.bbox[1] + current.bbox[3]) // 2),
         "current_center", (frame.step,)),
    ]
    for sample in earlier:
        old_box = normalized(sample)
        overlap = box_overlap(box, old_box)
        if overlap is None:
            continue
        step = sample.frame.step
        for other_step, other_box in footprints:
            if shared := box_overlap(old_box, other_box):
                proposals.append((geometry.denormalize_point(_center(shared)), "shared_overlap",
                                  tuple(sorted((step, other_step), reverse=True))))
        footprints.append((step, old_box))
        proposals.append((geometry.denormalize_point(_center(old_box)), "historical_center", (step,)))
        for region in _outside_box(old_box, overlap):
            proposals.append((geometry.denormalize_point(_center(region)), "historical_only", (step,)))

    for evidence in verified:
        if (point := _point_in_frame(evidence, frame, action_context)) is not None:
            proposals.append((point, "verified_success", (evidence.frame.step,)))
    attempts = [point for evidence in attempted if (point := _point_in_frame(evidence, frame, action_context)) is not None]
    forbidden = [neighbor.bbox for neighbor in neighbors]
    hud_regions: tuple[PixelBox, ...] = ()
    if current.kind != "ui":
        hud_regions = frame.excluded_regions
        if frame.hud_overlap_fraction is None:
            hud_regions += world_hud_regions(geometry)

    def near(xy: PixelPoint, other: PixelPoint) -> bool:
        return (xy[0] - other[0]) ** 2 + (xy[1] - other[1]) ** 2 <= config.separation_px ** 2

    ranked = []
    for point, origin, steps in proposals:
        if current.kind != "ui" and not frame.allows_world_point(point):
            continue
        hits = [list(region) for region in hud_regions if _contains(region, point)]
        if hits:
            if hud_rejections is not None:
                hud_rejections.append({"source": "tap_candidate", "reason": "point_in_hud", "point": list(point),
                                       "origin": origin, "regions": hits, "source_steps": steps})
            continue
        if (not geometry.contains_point(point) or any(_contains(region, point) for region in forbidden)
                or any(near(point, other) for other in attempts)):
            continue
        uv = geometry.normalize_point(point)
        supporting = tuple(step for step, region in footprints if _contains(region, uv))
        ranked.append(TapCandidate(point, origin, steps, supporting))
    ranked.sort(key=lambda candidate: (
        candidate.origin != "verified_success", -len(candidate.supporting_steps),
        _ORIGIN_PRIORITY.index(candidate.origin), tuple(-step for step in candidate.source_steps), candidate.point,
    ))
    result: list[TapCandidate] = []
    for candidate in ranked:
        if not any(near(candidate.point, chosen.point) for chosen in result):
            result.append(candidate)
            if len(result) == config.limit:
                break
    return tuple(result)
