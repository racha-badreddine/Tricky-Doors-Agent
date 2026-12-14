"""Current-frame spatial exclusions for world detections and taps."""

from __future__ import annotations

from dataclasses import dataclass

from tricky_doors.core.geometry import PixelBox, PixelPoint


@dataclass(frozen=True)
class HudFilterConfig:
    enabled: bool = False
    overlap_fraction: float = 0.50

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool) or not 0 < self.overlap_fraction <= 1:
            raise ValueError("Invalid HUD filter settings.")


def point_in_box(box: PixelBox, point: PixelPoint) -> bool:
    return box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]


def _union_area(boxes: list[PixelBox]) -> int:
    edges = sorted({x for left, _, right, _ in boxes for x in (left, right)})
    area = 0
    for left, right in zip(edges[:-1], edges[1:], strict=True):
        end = 0
        for top, bottom in sorted((y1, y2) for x1, y1, x2, y2 in boxes if x1 <= left < x2):
            area += (right - left) * max(0, bottom - max(top, end))
            end = max(end, bottom)
    return area


def hud_box_rejection(
    box: PixelBox, regions: tuple[PixelBox, ...], limit: float, *, source: str, **detail: object,
) -> dict | None:
    left, top, right, bottom = box
    center = ((left + right) // 2, (top + bottom) // 2)
    hits = []
    intersections = []
    for region in regions:
        x1, y1, x2, y2 = region
        cut = (max(left, x1), max(top, y1), min(right, x2), min(bottom, y2))
        if cut[0] < cut[2] and cut[1] < cut[3]:
            hits.append(region)
            intersections.append(cut)
    if not hits:
        return None
    fraction = _union_area(intersections) / ((right - left) * (bottom - top))
    inside = any(point_in_box(region, center) for region in hits)
    if inside or fraction >= limit:
        return {"source": source, "reason": "center_in_hud" if inside else "hud_overlap",
                "bbox": list(box), "overlap_fraction": fraction, "regions": [list(region) for region in hits], **detail}
    return None
