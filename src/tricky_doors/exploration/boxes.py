"""Keep exploration off boxes that cannot be objects: tiny boxes and near-full-screen boxes (Member 3).

A live run got a 6x13 px "small key" (kind ``item``, so explore tapped it first) and a box covering
the whole 2340x1080 screen. Member 1 filters these in perception; this is a second safety net.

a. Tiny: the shorter side is below ``min_box_side`` px.
b. Near full screen: the box covers more than ``max_box_area`` of the estimated screen.

``Observation`` carries no screen size, so the screen is estimated from the other hotspots of the
frame. Coordinates are pixels of the full screenshot (``docs/coordinates.md``), so the screen starts
at (0, 0); its far corner is taken as the largest x2 / y2 of every *other* hotspot. HUD controls sit
at the screen edges (menu bottom left, back bottom right, currency top right), so the estimate is
only trusted with at least ``screen_min_controls`` of them in the frame; otherwise rule (b) is off.
The box itself is left out of its own estimate, so a large object in a zoomed view is measured
against the HUD and the rest of the frame, never against itself.

Back and ui controls are never removed by either rule (back is needed for navigation).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tricky_doors.contracts.observation import Hotspot

from .hud import is_back, is_hud_control

# Merged into scoring.DEFAULTS (ExploreSkill options) and candidates.DEFAULTS.
BOX_DEFAULTS: dict[str, Any] = {
    "min_box_side": 8,          # rule (a): shorter side below this (px) is not an object
    "max_box_area": 0.85,       # rule (b): share of the estimated screen above which a box is not an object
    "screen_min_controls": 2,   # HUD controls needed to trust the screen estimate; fewer: rule (b) is off
}


def _area(b: tuple[int, int, int, int]) -> int:
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def screen_estimate(
    hotspots: Sequence[Hotspot], opts: Mapping[str, Any], exclude: Hotspot | None = None,
) -> tuple[int, int] | None:
    """(width, height) of the screen from the other hotspots, or None when it cannot be trusted."""
    others = [h for h in hotspots if h is not exclude]
    if sum(is_hud_control(h, opts) for h in others) < int(opts["screen_min_controls"]):
        return None
    w, h = max(o.bbox[2] for o in others), max(o.bbox[3] for o in others)
    return (w, h) if w > 0 and h > 0 else None


def too_small(h: Hotspot, opts: Mapping[str, Any]) -> bool:
    x1, y1, x2, y2 = h.bbox
    return min(x2 - x1, y2 - y1) < int(opts["min_box_side"])


def too_large(h: Hotspot, hotspots: Sequence[Hotspot], opts: Mapping[str, Any]) -> bool:
    screen = screen_estimate(hotspots, opts, exclude=h)
    if screen is None:
        return False
    return _area(h.bbox) > float(opts["max_box_area"]) * screen[0] * screen[1]


def non_objects(hotspots: Sequence[Hotspot], opts: Mapping[str, Any]) -> set[str]:
    """Ids of hotspots that are too small or too large to be objects. Back and ui are never included."""
    return {
        h.id for h in hotspots
        if not (is_back(h) or h.kind == "ui") and (too_small(h, opts) or too_large(h, hotspots, opts))
    }
