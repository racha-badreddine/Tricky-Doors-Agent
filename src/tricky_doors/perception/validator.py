"""Sanity checks for frame-relative pixel coordinates in observations."""

from __future__ import annotations

from collections.abc import Mapping

from tricky_doors.contracts.observation import Observation
from tricky_doors.core.geometry import ScreenGeometry, is_pixel_point


def validate(obs: Observation, screen: tuple[int, int] | None = None) -> list[str]:
    """Return problems, checking upper bounds only when the frame dimensions are known."""
    geometry = ScreenGeometry(screen) if screen is not None else None
    problems = []

    def valid_point(point: object) -> bool:
        if geometry is not None:
            return geometry.contains_point(point)
        return is_pixel_point(point) and min(point) >= 0

    for h in obs.hotspots:
        x1, y1, x2, y2 = h.bbox
        if geometry is not None:
            valid_bbox = geometry.contains_bbox(h.bbox)
        else:
            valid_bbox = 0 <= x1 < x2 and 0 <= y1 < y2
        if not valid_bbox:
            problems.append(f"hotspot {h.id} bbox out of screen: {h.bbox}")
    ids = [h.id for h in obs.hotspots]
    if len(ids) != len(set(ids)):
        problems.append("duplicate hotspot ids")
    for item in obs.inventory:
        if not valid_point(item.xy):
            problems.append(f"inventory item {item.id} xy out of screen: {item.xy}")
    puzzle = obs.puzzle_state or {}
    if "cell_xy" in puzzle:
        cells = puzzle["cell_xy"]
        if not isinstance(cells, Mapping):
            problems.append("puzzle cell_xy must be a mapping of cell keys to pixel points")
        else:
            for cell, point in cells.items():
                if not valid_point(point):
                    problems.append(f"puzzle cell {cell} xy out of screen: {point}")
    return problems
