"""Extract visual puzzle evidence and publish only solver-compatible states."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Literal

import cv2
import numpy as np
from PIL.Image import Image

from tricky_doors.core.geometry import PixelBox, ScreenGeometry

from .puzzle_grid import (
    CELL_PIXELS,
    QUEENS_SIZES,
    PuzzleLayout,
    cell_interiors,
    checker_grid,
    indexed_grid,
    keypad_grid,
    sliding_grid,
)

ExtractionStatus = Literal["ready", "geometry_only", "incomplete", "unsupported", "finished"]


@dataclass(frozen=True)
class PuzzleEvidence:
    kind: str
    region: PixelBox | None = None
    cell_boxes: tuple[PixelBox, ...] = ()
    queen_boxes: tuple[PixelBox, ...] = ()


@dataclass(frozen=True)
class PuzzleMarker:
    row: int
    column: int
    source: Literal["red_piece_pixels", "grounded_queen_box"]


@dataclass(frozen=True)
class PuzzleExtraction:
    kind: str
    status: ExtractionStatus
    reason: str
    provenance: str
    layout: PuzzleLayout | None = None
    state: dict[str, Any] | None = None
    colors: tuple[str | None, ...] = ()
    markers: tuple[PuzzleMarker, ...] = ()


def validate_solver_state(kind: str, state: dict, layout: PuzzleLayout, frame: ScreenGeometry) -> str | None:
    """Verify the exact row/column and tile-index contracts consumed by SolvePuzzleSkill."""
    n = layout.rows
    if (kind not in {"queens", "sliding"} or n != layout.columns
            or n not in (QUEENS_SIZES if kind == "queens" else (3,))):
        return "unsupported_dimensions"
    coords = state.get("cell_xy")
    expected = [(r, c) for r in range(n) for c in range(n)]
    if [(cell.row, cell.column) for cell in layout.cells] != expected or not isinstance(coords, dict):
        return "incomplete_cell_coordinates"
    keys = [f"{r},{c}" for r, c in expected] if kind == "queens" else [str(i) for i in range(n * n)]
    if set(coords) != set(keys):
        return "incomplete_cell_coordinates"
    points = [coords[key] for key in keys]
    if any(not frame.contains_point(point) for point in points):
        return "cell_outside_screenshot"
    if len({tuple(point) for point in points}) != n * n or any(
        tuple(point) != cell.xy for point, cell in zip(points, layout.cells, strict=True)
    ):
        return "invalid_cell_mapping"
    if kind == "queens":
        if type(state.get("n")) is not int or state["n"] != n:
            return "invalid_queens_dimension"
        if state.get("queens") or state.get("regions"):
            return "queens_solver_requires_empty_classic_board"
        return None
    board = state.get("board")
    if (not isinstance(board, list) or len(board) != 9 or any(type(tile) is not int for tile in board)
            or sorted(board) != list(range(9))):
        return "invalid_tile_permutation"
    numbered = [tile for tile in board if tile]
    if sum(a > b for i, a in enumerate(numbered) for b in numbered[i + 1:]) % 2:
        return "unsolvable_tile_parity"
    return None


def _ready(result: PuzzleExtraction, state: dict, frame: ScreenGeometry) -> PuzzleExtraction:
    layout = result.layout
    if layout is None:
        return replace(result, status="incomplete", reason="missing_layout")
    if reason := validate_solver_state(result.kind, state, layout, frame):
        return replace(result, status="incomplete", reason=reason)
    if result.kind == "sliding" and state["board"] == [1, 2, 3, 4, 5, 6, 7, 8, 0]:
        return replace(result, status="finished", reason="already_solved", state=state)
    return replace(result, status="ready", reason="validated", state=state)


def _queen_markers(
    rectified: np.ndarray, inverse: np.ndarray, n: int, boxes: tuple[PixelBox, ...],
) -> tuple[PuzzleMarker, ...]:
    hsv = cv2.cvtColor(rectified, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    mask = (((h <= 9) | (h >= 171)) & (s >= 150) & (v >= 70)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    markers = {}
    for index, (x, y, width, height, area) in enumerate(stats[1:], 1):
        if area < 0.07 * CELL_PIXELS**2 or height < 8:
            continue
        # Attribute a projected three-dimensional piece to the base, not the head.
        base_y = y + 3 * height // 4
        ys, xs = np.where(labels[base_y:y + height, x:x + width] == index)
        if xs.size:
            key = (int((base_y + np.median(ys)) / CELL_PIXELS), int((x + np.median(xs)) / CELL_PIXELS))
            markers[key] = PuzzleMarker(*key, "red_piece_pixels")
    for x1, _y1, x2, y2 in boxes:
        points = np.float32([[[(x1 + x2) / 2, y2 - 1]]])
        (u, v), = cv2.perspectiveTransform(points, inverse)[0]
        if 0 <= u < n and 0 <= v < n:
            key = int(v), int(u)
            markers[key] = PuzzleMarker(*key, "grounded_queen_box")
    return tuple(markers[key] for key in sorted(markers))


def _queens(image: np.ndarray, evidence: PuzzleEvidence, frame: ScreenGeometry) -> PuzzleExtraction:
    result = PuzzleExtraction(evidence.kind, "incomplete", "checkerboard_not_resolved", "perspective_checker_corners")
    found = checker_grid(image, evidence.region or frame.bounds)
    if found is None:
        return result
    layout, rectified, inverse = found
    n = layout.rows
    interiors = cell_interiors(cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY), n)
    medians = [float(np.median(cell)) for cell in interiors]
    parity = [(cell.row + cell.column) % 2 for cell in layout.cells]
    anchors = [float(np.median([value for value, turn in zip(medians, parity, strict=True) if turn == k]))
               for k in (0, 1)]
    names = ("dark", "light") if anchors[0] < anchors[1] else ("light", "dark")
    colors = tuple(names[k] if abs(value - anchors[k]) <= 25 else None
                   for value, k in zip(medians, parity, strict=True))
    markers = _queen_markers(rectified, inverse, n, evidence.queen_boxes)
    result = replace(result, layout=layout, colors=colors, markers=markers)
    if markers or evidence.queen_boxes:
        return replace(result, status="geometry_only", reason="occupied_queens_layout")
    # Only the empty, two-color classic profile can be handed to the toggle-based solver.
    # Wide intensity/color spreads in a cell can be caused by a piece, shadow, or overlay.
    rgb_interiors = cell_interiors(rectified, n)
    palettes = np.array([np.median(cell, axis=(0, 1)) for cell in rgb_interiors])
    groups = np.array(parity)
    palette = np.array([np.median(palettes[groups == k], axis=0) for k in (0, 1)])
    if None in colors or any(
        np.max(np.abs(palettes[i] - palette[parity[i]])) > 22
        or np.max(np.percentile(cell, 99, axis=(0, 1)) - np.percentile(cell, 1, axis=(0, 1))) > 24
        for i, cell in enumerate(rgb_interiors)
    ):
        return replace(result, status="geometry_only", reason="empty_classic_board_not_verified")
    if evidence.kind != "queens":
        return replace(result, status="geometry_only", reason="queens_rules_not_established")
    return _ready(result, {"n": n, "cell_xy": {f"{c.row},{c.column}": list(c.xy) for c in layout.cells}}, frame)


def _normalized_glyph(mask: np.ndarray) -> np.ndarray:
    x, y, w, h = cv2.boundingRect(mask)
    scale = 28 / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    glyph = cv2.resize(mask[y:y + h, x:x + w], (width, height), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((32, 32), dtype=bool)
    top, left = (32 - height) // 2, (32 - width) // 2
    canvas[top:top + height, left:left + width] = glyph != 0
    return canvas


@lru_cache(maxsize=1)
def _digit_templates() -> dict[int, list[np.ndarray]]:
    templates: dict[int, list[np.ndarray]] = {}
    for digit in range(1, 9):
        variants = []
        for font in (cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX):
            for thickness in (2, 3, 4, 5):
                canvas = np.zeros((100, 100), dtype=np.uint8)
                cv2.putText(canvas, str(digit), (10, 78), font, 2.5, 255, thickness, cv2.LINE_8)
                variants.append(_normalized_glyph(canvas))
        templates[digit] = variants
    return templates


def _read_tile(gray: np.ndarray, box: PixelBox) -> int | None:
    x1, y1, x2, y2 = box
    dx, dy = max(1, (x2 - x1) // 10), max(1, (y2 - y1) // 10)
    tile = gray[y1 + dy:y2 - dy, x1 + dx:x2 - dx]
    low, median, high = np.percentile(tile, (5, 50, 95))
    if 75 <= median <= 125 and high - low <= 18:
        return 0
    if median < 155:
        return None
    ink = (tile <= median - 55).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    if count != 2:
        return None
    x, y, width, height, area = stats[1]
    if (not 0.25 <= height / tile.shape[0] <= 0.85 or not 0.015 <= area / tile.size <= 0.35
            or not 0 < x < x + width < tile.shape[1] or not 0 < y < y + height < tile.shape[0]):
        return None
    glyph = _normalized_glyph(ink)
    ranked = sorted((
        (max(np.count_nonzero(glyph & ref) / np.count_nonzero(glyph | ref) for ref in variants), digit)
        for digit, variants in _digit_templates().items()
    ), reverse=True)
    (best, digit), (runner, _) = ranked[:2]
    return digit if best >= 0.72 and best - runner >= 0.06 else None


def _sliding(gray: np.ndarray, evidence: PuzzleEvidence, frame: ScreenGeometry) -> PuzzleExtraction:
    result = PuzzleExtraction("sliding", "incomplete", "tile_grid_not_resolved", "tile_contours_and_digit_templates")
    if evidence.region is None:
        return replace(result, reason="sliding_region_required")
    found = sliding_grid(gray, evidence.region)
    if found is None:
        return result
    layout, boxes = found
    result = replace(result, layout=layout)
    board = [_read_tile(gray, box) for box in boxes]
    if None in board:
        return replace(result, reason="ambiguous_tile_or_blank")
    return _ready(result, {"board": board, "cell_xy": {str(i): list(c.xy) for i, c in enumerate(layout.cells)}}, frame)


def extract_puzzle(image: Image, evidence: PuzzleEvidence) -> PuzzleExtraction:
    """Inspect the current screenshot without fixture labels or solver answers."""
    frame = ScreenGeometry(image.size)
    if (evidence.region is not None and not frame.contains_bbox(evidence.region)) or not all(
        frame.contains_bbox(box) for box in (*evidence.cell_boxes, *evidence.queen_boxes)
    ):
        return PuzzleExtraction(evidence.kind, "incomplete", "invalid_pixel_bounds", "input_validation")
    try:
        if evidence.kind in {"queens", "chessboard"}:
            return _queens(np.asarray(image.convert("RGB")), evidence, frame)
        if evidence.kind == "sliding":
            return _sliding(np.asarray(image.convert("L")), evidence, frame)
        if evidence.kind == "keypad":
            width, height = image.size
            indexed = indexed_grid(evidence.region or frame.bounds, list(evidence.cell_boxes))
            layout = indexed[0] if indexed else keypad_grid(
                np.asarray(image.convert("L")), evidence.region or (0, 0, width, max(1, 5 * height // 6)),
            )
            if layout:
                return PuzzleExtraction("keypad", "geometry_only", "no_keypad_solver",
                                        "grounded_3x3_cells" if indexed else "button_contours", layout)
            return PuzzleExtraction("keypad", "incomplete", "keypad_grid_not_resolved", "keypad_geometry")
    except (cv2.error, np.linalg.LinAlgError):
        return PuzzleExtraction(evidence.kind, "incomplete", "vision_geometry_unusable", "classical_vision")
    return PuzzleExtraction(evidence.kind, "unsupported", "no_compatible_extractor", "type_evidence")
