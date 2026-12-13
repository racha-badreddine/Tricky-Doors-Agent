"""Classical grid evidence for screenshot puzzle extraction."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import cv2
import numpy as np

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry

from .grid import locate_cells

CELL_PIXELS = 48
QUEENS_SIZES = (8, 4)


@dataclass(frozen=True)
class PuzzleCell:
    row: int
    column: int
    xy: PixelPoint
    corners: tuple[PixelPoint, ...]


@dataclass(frozen=True)
class PuzzleLayout:
    rows: int
    columns: int
    cells: tuple[PuzzleCell, ...]


def _project(points: list[tuple[float, float]], transform: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.float32([points]), transform)[0]


def _checker_transform(gray: np.ndarray, region: PixelBox, n: int) -> np.ndarray | None:
    left, top, right, bottom = region
    width, height = right - left, bottom - top
    scale = min(1.0, 800 / max(width, height))
    size = round(width * scale), round(height * scale)
    if min(size) < n * 8:
        return None
    sample = cv2.resize(gray[top:bottom, left:right], size, interpolation=cv2.INTER_AREA)
    found, points = cv2.findChessboardCornersSB(sample, (n - 1, n - 1), flags=cv2.CALIB_CB_EXHAUSTIVE)
    if not found:
        return None
    corners = points.reshape(n - 1, n - 1, 2) * (width / size[0], height / size[1]) + (left, top)
    if abs(corners[0, -1, 0] - corners[0, 0, 0]) < abs(corners[-1, 0, 0] - corners[0, 0, 0]):
        corners = corners.transpose(1, 0, 2)
    if corners[0, -1, 0] < corners[0, 0, 0]:
        corners = corners[:, ::-1]
    if corners[-1, 0, 1] < corners[0, 0, 1]:
        corners = corners[::-1]
    grid = [(x, y) for y in range(1, n) for x in range(1, n)]
    transform, _ = cv2.findHomography(np.float32(grid), corners.reshape(-1, 2))
    if transform is None:
        return None
    outline = _project([(0, 0), (n, 0), (n, n), (0, n)], transform)
    if (not cv2.isContourConvex(outline) or not np.isfinite(outline).all()
            or not ((left - 1 <= outline[:, 0]) & (outline[:, 0] <= right + 1)
                    & (top - 1 <= outline[:, 1]) & (outline[:, 1] <= bottom + 1)).all()):
        return None
    pitch = min(hypot(*edge) for edge in np.roll(outline, -1, axis=0) - outline) / n
    residual = np.linalg.norm(_project(grid, transform) - corners.reshape(-1, 2), axis=1)
    if pitch < 8 or np.quantile(residual, 0.95) > 0.11 * pitch or max(residual) > 0.25 * pitch:
        return None
    return transform


def _continued_pattern(gray: np.ndarray, n: int, transform: np.ndarray, medians: np.ndarray) -> bool:
    parity = np.indices((n, n)).sum(axis=0) % 2
    colors = [np.median(medians[parity == side]) for side in (0, 1)]
    indices = range(n)
    sides = [
        [(c + 0.5, -0.35, (c + 1) % 2) for c in indices],
        [(c + 0.5, n + 0.35, (c + n) % 2) for c in indices],
        [(-0.35, r + 0.5, (r + 1) % 2) for r in indices],
        [(n + 0.35, r + 0.5, (r + n) % 2) for r in indices],
    ]
    height, width = gray.shape
    for side in sides:
        coords = _project([(x, y) for x, y, _ in side], transform)
        matching = sum(
            abs(int(np.median(gray[y - 2:y + 3, x - 2:x + 3])) - colors[kind]) <= 20
            for (x, y), (_, _, kind) in zip(np.rint(coords).astype(int), side, strict=True)
            if 2 <= x < width - 2 and 2 <= y < height - 2
        )
        if matching >= n - 1:
            return True
    return False


def cell_interiors(rectified: np.ndarray, n: int) -> list[np.ndarray]:
    """Return interior pixels from the rectified checkerboard in row-major order."""
    p = CELL_PIXELS
    return [rectified[r * p + 4:(r + 1) * p - 4, c * p + 4:(c + 1) * p - 4]
            for r in range(n) for c in range(n)]


def checker_grid(
    rgb: np.ndarray, region: PixelBox,
) -> tuple[PuzzleLayout, np.ndarray, np.ndarray] | None:
    """Fit a perspective board from observed internal corners and alternating tile evidence."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    frame = ScreenGeometry((gray.shape[1], gray.shape[0]))
    for n in QUEENS_SIZES:
        # Crop proposals can cut off the context used by the corner detector.
        # A frame-level retry still has to fit inside the supplied region.
        for search in dict.fromkeys((region, frame.bounds)):
            transform = _checker_transform(gray, search, n)
            if transform is None:
                continue
            outline = _project([(0, 0), (n, 0), (n, n), (0, n)], transform)
            if (outline[:, 0].min() < region[0] - 1 or outline[:, 1].min() < region[1] - 1
                    or outline[:, 0].max() > region[2] + 1 or outline[:, 1].max() > region[3] + 1):
                continue
            side = n * CELL_PIXELS
            warp = np.diag([CELL_PIXELS, CELL_PIXELS, 1.0]) @ np.linalg.inv(transform)
            rectified = cv2.warpPerspective(rgb, warp, (side, side))
            interiors = cell_interiors(cv2.cvtColor(rectified, cv2.COLOR_RGB2GRAY), n)
            medians = np.array([np.median(cell) for cell in interiors]).reshape(n, n)
            parity = np.indices((n, n)).sum(axis=0) % 2
            even, odd = (np.median(medians[parity == k]) for k in (0, 1))
            if abs(even - odd) < 30 or np.mean((medians > (even + odd) / 2) == (parity == int(odd > even))) < 0.75:
                continue
            if _continued_pattern(gray, n, transform, medians):
                continue
            cells = []
            for row in range(n):
                for col in range(n):
                    points = _project([(col + 0.5, row + 0.5), (col, row), (col + 1, row),
                                       (col + 1, row + 1), (col, row + 1)], transform)
                    xy, *corners = [tuple(map(int, point)) for point in np.rint(np.clip(points, (0, 0), frame.size))]
                    cells.append(PuzzleCell(row, col, xy, tuple(corners)))
            if all(frame.contains_point(cell.xy) for cell in cells):
                return PuzzleLayout(n, n, tuple(cells)), rectified, np.linalg.inv(transform)
    return None


def sliding_grid(gray: np.ndarray, region: PixelBox) -> tuple[PuzzleLayout, list[PixelBox]] | None:
    """Require nine separately visible tile/cavity faces on a dark, regular 3×3 grid."""
    left, top, right, bottom = region
    width, height = right - left, bottom - top
    if min(width, height) < 90 or not 0.8 <= width / height <= 1.25:
        return None
    mask = cv2.inRange(gray[top:bottom, left:right], 70, 255)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if 0.20 <= w / width <= 0.34 and 0.20 <= h / height <= 0.34 and cv2.contourArea(contour) >= 0.8 * w * h:
            boxes.append((x + left, y + top, x + left + w, y + top + h))
    return indexed_grid(region, boxes)


def indexed_grid(region: PixelBox, boxes: list[PixelBox]) -> tuple[PuzzleLayout, list[PixelBox]] | None:
    """Reuse the existing keypad geometry validator for nine current cell boxes."""
    if len(boxes) != 9 or not (indexed := locate_cells(region, boxes)):
        return None
    ordered = [boxes[cell.box_index] for cell in indexed]
    cells = tuple(
        PuzzleCell(cell.row, cell.column, ((x1 + x2) // 2, (y1 + y2) // 2), ((x1, y1), (x2, y1), (x2, y2), (x1, y2)))
        for cell, (x1, y1, x2, y2) in zip(indexed, ordered, strict=True)
    )
    return PuzzleLayout(3, 3, cells), ordered


def keypad_grid(gray: np.ndarray, region: PixelBox) -> PuzzleLayout | None:
    """Find nine dark, round button recesses, with no inference of their values."""
    left, top, right, bottom = region
    height = bottom - top
    mask = cv2.inRange(gray[top:bottom, left:right], 0, 75)
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        perimeter = cv2.arcLength(contour, True)
        if (not perimeter or not 0.075 * height <= w <= 0.23 * height or not 0.75 <= w / h <= 1.3
                or 4 * np.pi * cv2.contourArea(contour) / perimeter**2 < 0.75):
            continue
        candidates.append((x + left, y + top, x + left + w, y + top + h))
    boxes = []
    for x1, y1, x2, y2 in sorted(candidates, key=lambda box: -(box[2] - box[0]) * (box[3] - box[1])):
        # A single recess can have several concentric contour boundaries.
        x, y = (x1 + x2) // 2, (y1 + y2) // 2
        if not any(a <= x < c and b <= y < d for a, b, c, d in boxes):
            boxes.append((x1, y1, x2, y2))
    if len(boxes) != 9:
        return None
    xs, ys = zip(*(((x1 + x2) / 2, (y1 + y2) / 2) for x1, y1, x2, y2 in boxes), strict=True)
    dx, dy = (max(xs) - min(xs)) / 4, (max(ys) - min(ys)) / 4
    panel = (max(left, round(min(xs) - dx)), max(top, round(min(ys) - dy)),
             min(right, round(max(xs) + dx)), min(bottom, round(max(ys) + dy)))
    result = indexed_grid(panel, boxes)
    return result[0] if result else None
