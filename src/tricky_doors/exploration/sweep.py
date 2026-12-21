"""Grid cells and coverage for a close-up sweep (Member 3, issue #89).

A live run needed keys that were visible but never detected, so exploration had nothing to tap.
A sweep taps the centres of a coarse grid over the game area once the detected objects are used up.
Member 4 owns the skill and its router wiring; this module only answers *which cells, in which order,
and what counts as covered*. Everything is a pure function of the world model (read-only).

Game area
    ``Observation`` carries no screen size, so the screen is estimated from the hotspots on screen
    (``boxes.screen_estimate``: needs ``screen_min_controls`` HUD controls) and the bottom HUD row is
    cut off (``hud.strip_top``). Without an estimate (and without a ``screen`` argument) there are no
    cells: the sweep stays off instead of tapping blind. A landscape area uses ``sweep_grid`` as
    (columns, rows); a portrait one swaps them.

Masked (never tapped)
    The centre lies in a HUD control (menu, hint, back, currency, "+", blocked words) or in a hotspot
    that is HUD by position (``hud.hud_hits``), grown by ``sweep_mask_margin`` px; in an inventory item
    (``inventory_points``, ``sweep_inventory_half`` px around each point); or in a fixed screen
    fraction (``sweep_fixed_masks``: the currency corner, in case perception missed it).

Covered (already tried)
    The centre lies in a hotspot box that was tried (also under an earlier id, ``spatial``), or near a
    point that was tapped (``tapped_points``, see below): within ``sweep_point_radius`` of a cell, per
    axis. A tried box larger than ``sweep_cover_max_cells`` cells (a whole desk) was tapped at its
    centre only, so it covers just the cell that holds that centre: otherwise one big box would hide
    the rest of the grid.

Detected
    The centre lies in a detected object that is still untried: explore's job, not the sweep's.

Order
    Centre of the game area outward (objects sit in the middle more often than at the edges); ties by
    row, then column. With ``sweep_passes: 2`` the centres of a second grid, shifted by half a cell
    (the interior grid corners), follow after the whole first pass, with the same rules.

Coordinate taps are stored by ``WorldModel`` with target ``"-"`` and no position, so the caller passes
the points it tapped as ``tapped_points``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

from .boxes import screen_estimate
from .hud import hud_hits, is_back, is_hud_control, strip_top
from .puzzle_screen import unrecognized_puzzle
from .scoring import explore_options, object_attempts, untried
from .spatial import last_box

Box = tuple[int, int, int, int]
Point = tuple[int, int]

SWEEP_DEFAULTS: dict[str, Any] = {
    "sweep_grid": [6, 4],           # (columns, rows) of a landscape game area; portrait swaps them
    "sweep_passes": 1,              # 2 = after the first pass, a grid shifted by half a cell
    "sweep_mask_margin": 12,        # px around HUD controls and HUD-by-position hotspots that are masked
    "sweep_inventory_half": 60,     # px around an inventory item's point that are masked
    "sweep_cover_max_cells": 2.0,   # a tried box above this many cells covers only its centre
    # How that centre counts: "cell" = the whole cell holding it; "point" = like a tapped point (within
    # sweep_point_radius of a cell centre). 21 Dec: the ruby sits 37 px under the mask close-up's centre, in the
    # cell the centre tap had "covered"; on 20 Dec it came from a tap at (1181, 462), never from the centre.
    "sweep_big_box_cover": "cell",
    "sweep_point_radius": 0.25,     # a tapped point covers a cell centre within this share of a cell
    # Always masked, as fractions (x1, y1, x2, y2) of the estimated screen: the currency corner
    # (World 01 fixtures: currency 0.91-0.99 of the width, top 7% of the height).
    "sweep_fixed_masks": [[0.88, 0.0, 1.0, 0.09]],
}


@dataclass(frozen=True)
class Cell:
    xy: Point               # where to tap (pixels of the full screenshot)
    bbox: Box               # the cell's area
    row: int
    col: int
    pass_no: int            # 1 = the grid, 2 = the grid shifted by half a cell
    status: str             # "open" | "masked" | "covered" | "detected"
    reason: str             # why, for logs


def sweep_options(options: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Explore's options (HUD and box rules) plus the sweep's, with ``options`` on top."""
    opts = explore_options({**SWEEP_DEFAULTS, **(options or {})})
    grid = opts["sweep_grid"]
    if not (isinstance(grid, (list, tuple)) and len(grid) == 2
            and all(isinstance(n, int) and not isinstance(n, bool) and n >= 1 for n in grid)):
        raise ValueError(f"sweep_grid must be [columns, rows] with positive ints, got {grid!r}")
    if opts["sweep_passes"] not in (1, 2):
        raise ValueError(f"sweep_passes must be 1 or 2, got {opts['sweep_passes']!r}")
    if opts["sweep_big_box_cover"] not in ("cell", "point"):
        raise ValueError(f"sweep_big_box_cover must be 'cell' or 'point', got {opts['sweep_big_box_cover']!r}")
    return opts


def is_closeup(world: WorldModel, scene_id: str) -> bool:
    """The scene has a back control: it is a close-up or a board, not a room overview."""
    return any(is_back(h) for h in world.hotspots(scene_id))


def untried_objects(world: WorldModel, scene_id: str, options: Mapping[str, Any] | None = None) -> list[Hotspot]:
    """Detected objects explore would still tap here, back controls left out.

    Explore's own ``untried`` list keeps the back control until it is tapped, so it is never empty
    in a close-up; "the detected objects are used up" means this list is empty.
    """
    return [h for h in untried(world, scene_id, sweep_options(options)) if not is_back(h)]


def _name(h: Hotspot) -> str:
    return h.label or h.id


def _grow(b: Box, m: int) -> Box:
    return (b[0] - m, b[1] - m, b[2] + m, b[3] + m)


def _inside(p: tuple[float, float], b: tuple[float, float, float, float]) -> bool:
    return b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]


def _geometry(
    world: WorldModel, scene_id: str, opts: Mapping[str, Any], screen: tuple[int, int] | None,
) -> tuple[tuple[int, int], Box] | None:
    """(screen size, game area) or None when the screen cannot be estimated."""
    spots = world.hotspots(scene_id)
    size = screen or screen_estimate(spots, opts)
    if size is None or size[0] <= 0 or size[1] <= 0:
        return None
    top = strip_top(spots, opts)
    bottom = min(size[1], top) if top is not None else size[1]
    if bottom <= 0:
        return None
    return size, (0, 0, size[0], bottom)


def game_area(
    world: WorldModel, scene_id: str, options: Mapping[str, Any] | None = None, screen: tuple[int, int] | None = None,
) -> Box | None:
    """The part of the screen the sweep covers: the screen above the bottom HUD row, or None."""
    geo = _geometry(world, scene_id, sweep_options(options), screen)
    return geo[1] if geo else None


def _masks(
    spots: list[Hotspot], opts: Mapping[str, Any], size: tuple[int, int], inventory_points: Iterable[Point],
) -> list[tuple[tuple[float, float, float, float], str]]:
    margin, half = int(opts["sweep_mask_margin"]), int(opts["sweep_inventory_half"])
    hits = hud_hits(spots, opts)
    out: list[tuple[tuple[float, float, float, float], str]] = [
        (_grow(tuple(h.bbox), margin), f"HUD '{_name(h)}'")
        for h in spots if is_hud_control(h, opts) or h.id in hits
    ]
    out += [((x - half, y - half, x + half, y + half), "inventory") for x, y in inventory_points]
    for f in opts["sweep_fixed_masks"]:
        out.append(((f[0] * size[0], f[1] * size[1], f[2] * size[0], f[3] * size[1]), "fixed HUD area"))
    return out


def _tried(world: WorldModel, scene_id: str, opts: Mapping[str, Any]) -> list[tuple[Box, str]]:
    """Boxes of hotspots that were tried: the visible ones (any of their ids) and earlier ids' last boxes."""
    thr = float(opts["iou_threshold"])
    spots = world.hotspots(scene_id)
    shown = {h.id for h in spots}
    out = [(tuple(h.bbox), _name(h)) for h in spots if object_attempts(world, scene_id, h, opts, thr)]
    for hid in dict.fromkeys(a.target for a in world.state.attempts if a.scene_id == scene_id):
        if hid != "-" and hid not in shown and (box := last_box(world, scene_id, hid)) is not None:
            out.append((box, hid))
    return out


_Centre = tuple[int, int, float, float]      # (row, col, x, y)


def _order(cells: list[_Centre], area: Box, cw: float, ch: float) -> list[_Centre]:
    """Nearest to the middle of the area first (distance in cells), ties by row, then column."""
    acx, acy = (area[0] + area[2]) / 2, (area[1] + area[3]) / 2
    return sorted(cells, key=lambda c: (round(((c[2] - acx) / cw) ** 2 + ((c[3] - acy) / ch) ** 2, 6), c[0], c[1]))


def sweep_grid(
    world: WorldModel, scene_id: str, options: Mapping[str, Any] | None = None,
    tapped_points: Iterable[Point] = (), inventory_points: Iterable[Point] = (), screen: tuple[int, int] | None = None,
) -> list[Cell]:
    """Every grid cell of the scene with its status, in tap order (first pass, then the shifted pass).

    ``tapped_points``: pixels the caller tapped by coordinate in this scene. ``inventory_points``: the
    ``xy`` of the inventory items (``Observation.inventory``), whose surroundings are masked.
    ``screen``: (width, height) when the caller knows it; otherwise it is estimated, and an estimate
    that cannot be trusted gives ``[]``.
    """
    opts = sweep_options(options)
    geo = _geometry(world, scene_id, opts, screen)
    if geo is None:
        return []
    size, area = geo
    cols, rows = opts["sweep_grid"]
    if area[3] - area[1] > area[2] - area[0]:
        cols, rows = rows, cols                                     # portrait
    cw, ch = (area[2] - area[0]) / cols, (area[3] - area[1]) / rows
    spots = world.hotspots(scene_id)
    masks = _masks(spots, opts, size, list(inventory_points))
    radius = float(opts["sweep_point_radius"])
    points: list[tuple[Point, str]] = [((int(x), int(y)), f"tap near ({int(x)}, {int(y)})") for x, y in tapped_points]
    boxes: list[tuple[Box, str]] = []
    centres: list[tuple[Point, str]] = []           # centres of tried boxes too big to cover their whole area
    for box, name in _tried(world, scene_id, opts):
        if (box[2] - box[0]) * (box[3] - box[1]) > float(opts["sweep_cover_max_cells"]) * cw * ch:
            centre = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
            if opts["sweep_big_box_cover"] == "point":
                points.append((centre, f"centre of tried '{name}'"))
            else:
                centres.append((centre, name))
        else:
            boxes.append((box, name))
    fresh = [(tuple(h.bbox), _name(h)) for h in untried_objects(world, scene_id, opts)]

    def status(cx: float, cy: float) -> tuple[str, str]:
        if (m := next((n for b, n in masks if _inside((cx, cy), b)), None)) is not None:
            return "masked", m
        if (t := next((n for b, n in boxes if _inside((cx, cy), b)), None)) is not None:
            return "covered", f"inside tried '{t}'"
        if (c := next((n for (px, py), n in centres
                       if cx - cw / 2 <= px < cx + cw / 2 and cy - ch / 2 <= py < cy + ch / 2), None)) is not None:
            return "covered", f"holds the centre of tried '{c}'"
        if (p := next((n for (px, py), n in points if abs(px - cx) <= radius * cw and abs(py - cy) <= radius * ch), None)):
            return "covered", p
        if (f := next((n for b, n in fresh if _inside((cx, cy), b)), None)) is not None:
            return "detected", f"untried object '{f}'"
        return "open", "free"

    passes = [(1, [(j, i, area[0] + (i + 0.5) * cw, area[1] + (j + 0.5) * ch) for j in range(rows) for i in range(cols)])]
    if opts["sweep_passes"] >= 2:
        passes.append((2, [(j, i, area[0] + (i + 1) * cw, area[1] + (j + 1) * ch)
                           for j in range(rows - 1) for i in range(cols - 1)]))
    out: list[Cell] = []
    for pass_no, grid_centres in passes:
        for row, col, cx, cy in _order(grid_centres, area, cw, ch):
            st, why = status(cx, cy)
            box = (int(cx - cw / 2 + 0.5), int(cy - ch / 2 + 0.5), int(cx + cw / 2 + 0.5), int(cy + ch / 2 + 0.5))
            out.append(Cell((int(cx + 0.5), int(cy + 0.5)), box, row, col, pass_no, st, why))
    return out


def sweep_cells(
    world: WorldModel, scene_id: str, options: Mapping[str, Any] | None = None,
    tapped_points: Iterable[Point] = (), inventory_points: Iterable[Point] = (), screen: tuple[int, int] | None = None,
) -> list[Cell]:
    """The cells still worth a tap, in tap order (see ``sweep_grid`` for the arguments).

    None on a puzzle screen perception did not recognise (``puzzle_screen``): grid taps cannot solve it.
    """
    if unrecognized_puzzle(world, scene_id, sweep_options(options), screen):
        return []
    return [c for c in sweep_grid(world, scene_id, options, tapped_points, inventory_points, screen)
            if c.status == "open"]


def sweep_remaining(
    world: WorldModel, scene_id: str, options: Mapping[str, Any] | None = None,
    tapped_points: Iterable[Point] = (), inventory_points: Iterable[Point] = (), screen: tuple[int, int] | None = None,
) -> int:
    """How many cells ``sweep_cells`` would return."""
    return len(sweep_cells(world, scene_id, options, tapped_points, inventory_points, screen))
