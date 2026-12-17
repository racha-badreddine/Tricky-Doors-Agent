"""Screen-relative visual evidence for a rectangular sliding-block board."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL.Image import Image

from tricky_doors.core.geometry import PixelBox, ScreenGeometry


@dataclass(frozen=True)
class BlockBoard:
    region: PixelBox
    tracks: tuple[int, int]
    blocks: int
    orientations: int
    distinctive_block: bool


def _axis_edges(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    dy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    return ((dx >= 22) & (dx >= 1.7 * dy)).astype("uint8"), ((dy >= 22) & (dy >= 1.7 * dx)).astype("uint8")


def _track_support(edges: np.ndarray, scale: int) -> np.ndarray:
    # Connect short edge gaps, then keep only long, straight runs.
    gaps = np.ones((max(3, round(0.017 * scale) | 1), 1), np.uint8)
    length = np.ones((max(4, round(0.12 * scale)), 1), np.uint8)
    joined = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, gaps)
    straight = cv2.morphologyEx(joined, cv2.MORPH_OPEN, length)
    tolerance = np.ones((1, max(3, round(0.017 * scale) | 1)), np.uint8)
    return cv2.dilate(straight.mean(axis=0)[None, :], tolerance)[0]


def _lattice(vertical: np.ndarray, horizontal: np.ndarray, scale: int) -> tuple[int, np.ndarray, np.ndarray] | None:
    # Fit the same pitch on both axes. Strong edges from isolated furniture or
    # one set of parallel slats cannot support a two-dimensional board.
    axes = (_track_support(vertical, scale), _track_support(horizontal.T, scale))
    indices = tuple(np.arange(len(axis)) for axis in axes)
    best, best_score = None, 0.0
    for pitch in range(max(8, round(scale * 0.075)), round(scale * 0.29)):
        lines = []
        support = []
        for values, index in zip(axes, indices, strict=True):
            offsets = index % pitch
            hits = values >= 0.36
            vote = np.bincount(offsets, weights=np.where(hits, values - 0.14, 0), minlength=pitch)
            candidates = index[int(vote.argmax())::pitch]
            present = candidates[hits[candidates]]
            lines.append(present)
            support.append(float(values[present].mean()) if len(present) else 0.0)
        xs, ys = lines
        if min(len(xs), len(ys)) < 4 or min(support) < 0.46 or max(support) < 0.60:
            continue
        span = (xs[-1] - xs[0]) * (ys[-1] - ys[0]) / (len(axes[0]) * len(axes[1]))
        if span < 0.35 or any(len(line) < (2 / 3) * (1 + (line[-1] - line[0]) / pitch) for line in lines):
            continue
        score = len(xs) * support[0] + len(ys) * support[1]
        if score > best_score:
            best, best_score = (pitch, xs, ys), score
    return best


def _rectangles(
    vertical: np.ndarray, horizontal: np.ndarray, pitch: int, xs: np.ndarray, ys: np.ndarray,
) -> list[PixelBox]:
    # Blocks cross several cells with a continuous perimeter and weaker internal seams.
    # Constant grid lines on a checkerboard or tiled wall fail the internal-seam test.
    spread = max(3, round(pitch * 0.175) | 1)
    vertical = cv2.dilate(vertical, np.ones((1, spread), np.uint8))
    horizontal = cv2.dilate(horizontal, np.ones((spread, 1), np.uint8))
    pad = max(1, round(0.13 * pitch))
    candidates = []
    for top in range(int(ys[0]), int(ys[-1]), pitch):
        for left in range(int(xs[0]), int(xs[-1]), pitch):
            for columns, rows in ((1, 2), (1, 3), (1, 4), (2, 1), (3, 1), (4, 1)):
                right, bottom = left + columns * pitch, top + rows * pitch
                if right > xs[-1] or bottom > ys[-1]:
                    continue
                vertical_slice = slice(top + pad, bottom - pad)
                horizontal_slice = slice(left + pad, right - pad)
                edge = min(vertical[vertical_slice, left].mean(), vertical[vertical_slice, right].mean(),
                           horizontal[top, horizontal_slice].mean(), horizontal[bottom, horizontal_slice].mean())
                if edge < 0.66:
                    continue
                seams = (vertical[vertical_slice, left + pitch:right:pitch].mean(axis=0) if rows == 1 else
                         horizontal[top + pitch:bottom:pitch, horizontal_slice].mean(axis=1))
                if seams.max() <= 0.80 * edge:
                    candidates.append((float(edge), (left, top, right, bottom)))
    blocks: list[PixelBox] = []
    for _, box in sorted(candidates, reverse=True):
        left, top, right, bottom = box
        if not any(max(left, a) < min(right, c) and max(top, b) < min(bottom, d) for a, b, c, d in blocks):
            blocks.append(box)
    return blocks


def inspect_block_board(image: Image, region: PixelBox | None = None) -> BlockBoard | None:
    frame = ScreenGeometry(image.size)
    if region is not None and not frame.contains_bbox(region):
        return None
    left, top, right, bottom = region or frame.bounds
    source = image.crop(region) if region is not None else image
    # Thumbnail preserves aspect ratio and bounds the work independently of phone resolution.
    source = source.convert("RGB")
    source.thumbnail((640, 640))
    width, height = source.size
    scale = min(width, height)
    if scale < 84:
        return None
    # Reserve edge margins for game chrome, including top feedback banners.
    margin_x, margin_y = round(width * 0.08), round(height * 0.09)
    rgb = np.asarray(source)[margin_y:round(height * 0.84), margin_x:width - margin_x]
    vertical, horizontal = _axis_edges(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    fit = _lattice(vertical, horizontal, scale)
    if fit is None:
        return None
    pitch, xs, ys = fit
    blocks = _rectangles(vertical, horizontal, pitch, xs, ys)
    if len(blocks) < 2:
        return None
    orientations = len({(x2 - x1) > (y2 - y1) for x1, y1, x2, y2 in blocks})
    inset = max(1, round(pitch * 0.15))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    swatches = np.asarray([np.median(lab[y1 + inset:y2 - inset, x1 + inset:x2 - inset], axis=(0, 1))
                          for x1, y1, x2, y2 in blocks])
    # Relative color distance supports a distinct target in any palette.
    delta = np.linalg.norm((swatches[:, None] - swatches) * (0.35, 1, 1), axis=2)
    np.fill_diagonal(delta, np.inf)
    distinct = bool(delta.min(axis=1).max() >= 21)
    bounds = (
        left + round((int(xs[0]) + margin_x) * (right - left) / width),
        top + round((int(ys[0]) + margin_y) * (bottom - top) / height),
        left + round((int(xs[-1]) + margin_x) * (right - left) / width),
        top + round((int(ys[-1]) + margin_y) * (bottom - top) / height),
    )
    return BlockBoard(bounds, (len(xs), len(ys)), len(blocks), orientations, distinct)
