"""Associate screenshot detections with caller-owned hotspot history."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import hypot
from typing import Literal

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry, UnitBox

from .grounding_labels import normalize_label
from .hud_guard import hud_box_rejection


@dataclass(frozen=True)
class HotspotContext:
    scene_id: str
    viewpoint: str
    scene_state: str

    def __post_init__(self) -> None:
        if not all(value.strip() for value in (self.scene_id, self.viewpoint, self.scene_state)):
            raise ValueError("Hotspot history requires explicit scene, viewpoint and state.")


@dataclass(frozen=True)
class HotspotFrame:
    context: HotspotContext
    geometry: ScreenGeometry
    step: int
    excluded_regions: tuple[PixelBox, ...] = ()
    hud_overlap_fraction: float | None = None
    foreground_panel: PixelBox | None = None

    def __post_init__(self) -> None:
        frame = ScreenGeometry(self.geometry.size)
        if self.step < 0 or not all(frame.contains_bbox(box) for box in self.excluded_regions):
            raise ValueError("Expected a nonnegative step and valid screenshot exclusions.")
        if self.hud_overlap_fraction is not None and not 0 < self.hud_overlap_fraction <= 1:
            raise ValueError("Invalid HUD overlap threshold.")
        if self.foreground_panel is not None and not frame.contains_bbox(self.foreground_panel):
            raise ValueError("Foreground panel must lie inside the screenshot.")

    def allows_world_point(self, point: PixelPoint) -> bool:
        panel = self.foreground_panel
        return panel is None or ScreenGeometry(self.geometry.size, panel).contains_point(point)

    def allows_world_box(self, box: PixelBox) -> bool:
        x1, y1, x2, y2 = box
        return self.allows_world_point(((x1 + x2) // 2, (y1 + y2) // 2))

    def accepts(self, earlier: HotspotFrame) -> bool:
        """Check context, chronology and the aspect of the declared game viewport."""
        a, b = self.geometry.bounds, earlier.geometry.bounds
        a_ratio = (a[2] - a[0]) / (a[3] - a[1])
        b_ratio = (b[2] - b[0]) / (b[3] - b[1])
        return (
            self.context == earlier.context and earlier.step < self.step
            and max(a_ratio, b_ratio) <= 1.02 * min(a_ratio, b_ratio)
        )


@dataclass(frozen=True)
class HotspotSample:
    frame: HotspotFrame
    bbox: PixelBox
    kind: str = "unknown"
    label: str | None = None
    source: str | None = None
    score: float | None = None

    def __post_init__(self) -> None:
        if not self.frame.geometry.contains_bbox(self.bbox):
            raise ValueError("Hotspot box must lie inside its observed viewport.")


def history_hud_rejection(sample: HotspotSample, frame: HotspotFrame) -> dict | None:
    if sample.kind == "ui" or frame.hud_overlap_fraction is None:
        return None
    earlier = sample.frame
    mapped = frame.geometry.denormalize_bbox(earlier.geometry.normalize_bbox(sample.bbox))
    current = hud_box_rejection(mapped, frame.excluded_regions, frame.hud_overlap_fraction,
                                source="history_current_hud", label=sample.label, history_step=earlier.step)
    if current is not None or earlier.hud_overlap_fraction is None:
        return current
    return hud_box_rejection(sample.bbox, earlier.excluded_regions, earlier.hud_overlap_fraction,
                             source="history_original_hud", label=sample.label, history_step=earlier.step)


@dataclass(frozen=True)
class HotspotHistory:
    hotspot_id: str
    current: HotspotSample
    previous: tuple[HotspotSample, ...] = ()

    def __post_init__(self) -> None:
        if not self.hotspot_id.strip() or self.hotspot_id != self.hotspot_id.strip():
            raise ValueError("Expected a nonempty hotspot ID without surrounding whitespace.")
        steps = {sample.frame.step for sample in self.previous}
        if len(steps) != len(self.previous) or any(step >= self.current.frame.step for step in steps):
            raise ValueError("Previous boxes must come from distinct steps earlier than the latest historical box.")

    def compatible_samples(
        self, frame: HotspotFrame, previous_limit: int, hud_rejections: list[dict] | None = None,
    ) -> tuple[HotspotSample, ...]:
        if not frame.accepts(self.current.frame):
            return ()
        earlier = sorted(self.previous, key=lambda sample: sample.frame.step, reverse=True)
        compatible = (self.current, *(sample for sample in earlier[:previous_limit] if frame.accepts(sample.frame)))
        allowed = []
        for sample in compatible:
            if sample.kind != "ui" and frame.foreground_panel is not None:
                box = frame.geometry.denormalize_bbox(sample.frame.geometry.normalize_bbox(sample.bbox))
                if not frame.allows_world_box(box):
                    if sample is self.current:
                        return ()
                    continue
            if rejected := history_hud_rejection(sample, frame):
                if hud_rejections is not None:
                    hud_rejections.append({**rejected, "hotspot_id": self.hotspot_id})
                if sample is self.current:
                    return ()
            else:
                allowed.append(sample)
        return tuple(allowed)


@dataclass(frozen=True)
class HotspotHistoryInput:
    context: HotspotContext
    records: tuple[HotspotHistory, ...] = ()
    session_step: int | None = None


@dataclass(frozen=True)
class HotspotHistoryQuery:
    scene_id: str
    geometry: ScreenGeometry
    step: int
    view_type: str | None = None


HotspotHistoryProvider = Callable[[HotspotHistoryQuery], HotspotHistoryInput | None]


@dataclass(frozen=True)
class HotspotMatchConfig:
    previous_limit: int = 3
    minimum_score: float = 0.52
    ambiguity_margin: float = 0.08

    def __post_init__(self) -> None:
        if (type(self.previous_limit) is not int or self.previous_limit < 0
                or not 0 < self.ambiguity_margin < self.minimum_score <= 1):
            raise ValueError("Invalid hotspot history limit, score or ambiguity margin.")


@dataclass(frozen=True)
class HotspotCandidate:
    hotspot_id: str
    score: float
    supporting_steps: tuple[int, ...]


@dataclass(frozen=True)
class HotspotAssociation:
    current: HotspotSample
    status: Literal["matched", "unmatched", "ambiguous"]
    hotspot_id: str | None = None
    candidates: tuple[HotspotCandidate, ...] = ()


@dataclass(frozen=True)
class HotspotReinspection:
    history: HotspotHistory
    reason: Literal["not_detected", "ambiguous"]


@dataclass(frozen=True)
class HotspotMatchResult:
    frame: HotspotFrame
    associations: tuple[HotspotAssociation, ...]
    reinspection: tuple[HotspotReinspection, ...]
    hud_rejections: tuple[dict, ...] = ()


def box_overlap(a: UnitBox, b: UnitBox) -> UnitBox | None:
    bounds = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return bounds if bounds[0] < bounds[2] and bounds[1] < bounds[3] else None


def _pair_score(a: HotspotSample, b: HotspotSample) -> float:
    if a.kind != b.kind and ("ui" in {a.kind, b.kind} or "unknown" not in {a.kind, b.kind}):
        return 0.0
    x1, y1, x2, y2 = a.frame.geometry.normalize_bbox(a.bbox)
    u1, v1, u2, v2 = b.frame.geometry.normalize_bbox(b.bbox)
    w, h, old_w, old_h = x2 - x1, y2 - y1, u2 - u1, v2 - v1
    dx, dy = abs(x1 + x2 - u1 - u2) / 2, abs(y1 + y2 - v1 - v2) / 2
    distance = hypot(dx, dy)
    size = min(w / old_w, old_w / w, h / old_h, old_h / h)
    ratio = (w / h) / (old_w / old_h)
    aspect = min(ratio, 1 / ratio)
    overlap = box_overlap((x1, y1, x2, y2), (u1, v1, u2, v2))
    intersection = (overlap[2] - overlap[0]) * (overlap[3] - overlap[1]) if overlap else 0.0
    iou = intersection / (w * h + old_w * old_h - intersection)
    same_center = distance <= 0.025 and dx <= 0.35 * max(w, old_w) and dy <= 0.35 * max(h, old_h)
    if distance > 0.075 or size < 0.33 or aspect < 0.55 or (iou < 0.25 and not same_center):
        return 0.0
    layer = "ui" if a.kind == "ui" else "world"
    label = normalize_label(a.label, layer=layer).canonical
    agree = label is not None and label == normalize_label(b.label, layer=layer).canonical
    return 0.46 * iou + 0.32 * (1 - distance / 0.075) + 0.08 * (size + aspect) + 0.06 * agree


def _candidate(
    sample: HotspotSample, key: str, history: tuple[HotspotSample, ...], config: HotspotMatchConfig,
) -> HotspotCandidate | None:
    scores = [_pair_score(sample, earlier) for earlier in history]
    supporting_steps = tuple(
        earlier.frame.step for earlier, score in zip(history, scores, strict=True) if score >= config.minimum_score
    )
    if scores[0] < config.minimum_score - 0.12 and len(supporting_steps) < 2:
        return None
    best, second, *_ = sorted([*scores, 0.0], reverse=True)
    score = min(1.0, best + 0.08 * second * (1 - best))
    if score < config.minimum_score - config.ambiguity_margin:
        return None
    return HotspotCandidate(key, score, supporting_steps)


def _clear_lead(scores: Sequence[float], margin: float) -> bool:
    return len(scores) == 1 or scores[0] - scores[1] >= margin


def match_hotspots(
    frame: HotspotFrame, detections: Sequence[HotspotSample], history: Sequence[HotspotHistory],
    *, config: HotspotMatchConfig = HotspotMatchConfig(),
) -> HotspotMatchResult:
    """Return results in detection order. Only mutually clear winners keep a historical ID."""
    if any(sample.frame != frame for sample in detections):
        raise ValueError("All current detections must use the supplied frame.")
    records: dict[str, HotspotHistory] = {}
    compatible: dict[str, tuple[HotspotSample, ...]] = {}
    hud_rejections: list[dict] = []
    for record in history:
        if samples := record.compatible_samples(frame, config.previous_limit, hud_rejections):
            if record.hotspot_id in compatible:
                raise ValueError(f"Duplicate compatible hotspot history ID: {record.hotspot_id}")
            compatible[record.hotspot_id] = samples
            records[record.hotspot_id] = record

    ranked = []
    claimants: dict[str, list[tuple[float, int]]] = defaultdict(list)
    for index, sample in enumerate(detections):
        if sample.kind != "ui" and frame.hud_overlap_fraction is not None:
            if rejected := hud_box_rejection(sample.bbox, frame.excluded_regions, frame.hud_overlap_fraction,
                                             source="association_current", label=sample.label):
                hud_rejections.append(rejected)
                ranked.append(())
                continue
        candidates = sorted(
            (candidate for key, boxes in compatible.items() if (candidate := _candidate(sample, key, boxes, config))),
            key=lambda candidate: (-candidate.score, candidate.hotspot_id),
        )
        ranked.append(tuple(candidates))
        for candidate in candidates:
            claimants[candidate.hotspot_id].append((candidate.score, index))
    for claims in claimants.values():
        claims.sort(key=lambda claim: (-claim[0], claim[1]))

    associations = []
    matched: set[str] = set()
    ambiguous: set[str] = set()
    for index, (sample, candidates) in enumerate(zip(detections, ranked, strict=True)):
        if not candidates or candidates[0].score < config.minimum_score:
            associations.append(HotspotAssociation(sample, "unmatched", candidates=candidates))
            continue
        best = candidates[0]
        claims = claimants[best.hotspot_id]
        if (claims[0][1] == index and _clear_lead([score for score, _ in claims], config.ambiguity_margin)
                and _clear_lead([candidate.score for candidate in candidates], config.ambiguity_margin)):
            matched.add(best.hotspot_id)
            associations.append(HotspotAssociation(sample, "matched", best.hotspot_id, candidates))
        else:
            ambiguous.update(candidate.hotspot_id for candidate in candidates if candidate.score >= config.minimum_score)
            associations.append(HotspotAssociation(sample, "ambiguous", candidates=candidates))

    reinspection = tuple(
        HotspotReinspection(records[key], "ambiguous" if key in ambiguous else "not_detected")
        for key in sorted(records.keys() - matched)
    )
    return HotspotMatchResult(frame, tuple(associations), reinspection, tuple(hud_rejections))
