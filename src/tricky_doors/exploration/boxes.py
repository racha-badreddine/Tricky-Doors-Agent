"""Keep exploration off boxes that cannot be objects: tiny boxes and near-full-screen boxes (Member 3).

A live run got a 6x13 px "small key" (kind ``item``, so explore tapped it first) and a box covering
the whole 2340x1080 screen. Member 1 filters these in perception; this is a second safety net.

a. Tiny: the shorter side is below ``min_box_side`` px.
b. Near full screen: the box covers more than ``max_box_area`` of the estimated screen. A box of kind
   ``unknown`` has a lower limit, ``unknown_max_box_area``: a live run tapped a "blue-tiled floor"
   (kind unknown, 69% of the screen) that passed the 0.85 limit. A box with a known kind keeps 0.85.
c. Background: a box that holds the centres of at least ``background_min_contained`` other boxes, and of
   at least ``background_contained_share`` of all the other boxes, is a floor, a wall or a table top, not
   an object. It needs no screen estimate. The "other boxes" leave out HUD controls (they overlay
   everything and say nothing about a box), tiny boxes and boxes that are too large. Only a box without a
   label or labelled as a surface (``background_labels``: floor, wall, tiles...) can be a background: on the
   phone a "wooden barrel" holding rivet boxes was the chest whose tap opened the lock puzzle, and a
   "table" in a room overview opens its close-up.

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

import re
from collections.abc import Mapping, Sequence
from typing import Any

from tricky_doors.contracts.observation import Hotspot

from .hud import is_back, is_hud_control

# Merged into scoring.DEFAULTS (ExploreSkill options) and candidates.DEFAULTS.
BOX_DEFAULTS: dict[str, Any] = {
    "min_box_side": 8,          # rule (a): shorter side below this (px) is not an object
    "max_box_area": 0.85,       # rule (b): share of the estimated screen above which a box is not an object
    "unknown_max_box_area": 0.5,    # rule (b) for kind "unknown" boxes (lower: a floor is rarely a known kind)
    "screen_min_controls": 2,   # HUD controls needed to trust the screen estimate; fewer: rule (b) is off
    "background_min_contained": 3,      # rule (c): other boxes whose centre lies inside the box, at least
    "background_contained_share": 0.5,  # rule (c): ... and at least this share of all the other boxes
    # rule (c) only for boxes without a label or labelled with one of these words (objects hold boxes too)
    "background_labels": ["floor", "wall", "walls", "ceiling", "ground", "tile", "tiles", "tiled",
                          "background", "scenery", "room", "carpet", "rug"],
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


def is_big(area: int, objects_area: int, screen_area: int, opts: Mapping[str, Any]) -> bool:
    """The big object of a close-up: ``exit_big_share`` of the screen, or ``exit_dominant_share`` of all the
    objects' area while ``exit_dominant_min_share`` of the screen (``exits``, ``puzzle_screen``)."""
    share = area / screen_area
    if share >= float(opts["exit_big_share"]):
        return True
    return (share >= float(opts["exit_dominant_min_share"]) and objects_area > 0
            and area / objects_area >= float(opts["exit_dominant_share"]))


def too_small(h: Hotspot, opts: Mapping[str, Any]) -> bool:
    x1, y1, x2, y2 = h.bbox
    return min(x2 - x1, y2 - y1) < int(opts["min_box_side"])


def too_large(h: Hotspot, hotspots: Sequence[Hotspot], opts: Mapping[str, Any]) -> bool:
    screen = screen_estimate(hotspots, opts, exclude=h)
    if screen is None:
        return False
    limit = float(opts["unknown_max_box_area"] if (h.kind or "unknown").casefold() == "unknown"
                  else opts["max_box_area"])
    return _area(h.bbox) > limit * screen[0] * screen[1]


def _centre_in(o: Hotspot, h: Hotspot) -> bool:
    x, y = (o.bbox[0] + o.bbox[2]) / 2, (o.bbox[1] + o.bbox[3]) / 2
    return h.bbox[0] <= x <= h.bbox[2] and h.bbox[1] <= y <= h.bbox[3]


def object_boxes(hotspots: Sequence[Hotspot], opts: Mapping[str, Any]) -> list[Hotspot]:
    """The boxes that count when asking what a background holds: no HUD controls, tiny or too large boxes."""
    return [h for h in hotspots if not is_hud_control(h, opts) and not too_small(h, opts)
            and not too_large(h, hotspots, opts)]


def is_background(
    h: Hotspot, hotspots: Sequence[Hotspot], opts: Mapping[str, Any], pool: Sequence[Hotspot] | None = None,
) -> bool:
    """``h`` holds the centres of most of the other boxes: a floor or wall that the others lie on.

    ``pool`` is ``object_boxes(hotspots, opts)`` when the caller has it already (it is the costly part).
    """
    if h.label and not set(re.split(r"[^a-z]+", h.label.casefold())) & {
            str(w).casefold() for w in opts["background_labels"]}:
        return False                                       # a named object (barrel, chest, table) holds boxes too
    others = [o for o in (object_boxes(hotspots, opts) if pool is None else pool) if o is not h]
    inside = sum(_centre_in(o, h) for o in others)
    return (inside >= int(opts["background_min_contained"])
            and inside >= float(opts["background_contained_share"]) * len(others))


def non_objects(hotspots: Sequence[Hotspot], opts: Mapping[str, Any]) -> set[str]:
    """Ids of hotspots that are too small, too large or a background to be objects. Back and ui are never included."""
    pool = object_boxes(hotspots, opts)
    return {
        h.id for h in hotspots
        if not (is_back(h) or h.kind == "ui")
        and (too_small(h, opts) or too_large(h, hotspots, opts) or is_background(h, hotspots, opts, pool))
    }
