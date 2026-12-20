"""Locate the bright, thin rim of a modal panel over a dimmed room."""

from __future__ import annotations

from typing import Any

from tricky_doors.core.geometry import PixelBox


def closeup_panel(frame: Any) -> PixelBox | None:
    """Return the panel interior in screenshot pixels when the rim is unambiguous."""
    try:
        import cv2
        import numpy as np
        from PIL import Image

        from tricky_doors.execution.frame_diff import _image
    except ImportError:
        return None

    image = _image(frame)
    if image is None:
        return None
    sample = image.convert("L")
    sample.thumbnail((1200, 900), Image.Resampling.BILINEAR)
    gray = np.asarray(sample, dtype=np.int16)
    h, w = gray.shape
    if min(h, w) < 96:
        return None
    offset = max(2, round(h * .012))
    bright = gray >= 95

    def contrast(axis: int, direction: int):
        return bright & (gray - np.roll(gray, offset * direction, axis=axis) >= 35)

    def sides(direction: int):
        mask = contrast(1, direction).astype(np.uint8)
        mask[:, :offset] = mask[:, -offset:] = 0
        kernel = np.ones((round(h * .24), 1), dtype=np.uint8)
        runs = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        _, _, stats, _ = cv2.connectedComponentsWithStats(runs)
        return [(int(x), int(y), int(x + width), int(y + height))
                for x, y, width, height, _ in stats[1:] if width <= h * .025 and height >= h * .24]

    above, below = contrast(0, 1), contrast(0, -1)
    tolerance = max(3, round(h * .026))

    def horizontal_edge(mask, left: int, right: int, expected: int) -> int | None:
        lo, hi = max(offset, expected - tolerance), min(h - offset, expected + tolerance + 1)
        if lo >= hi:
            return None
        # Ignore the corners, which can be rounded or covered by a tooltip.
        trim = (right - left) // 12
        coverage = mask[lo:hi, left + trim:right - trim].mean(axis=1)
        peak = int(coverage.argmax())
        return lo + peak if coverage[peak] >= .55 else None

    def clipped_panel_bottom(left: int, right: int, bottom: int) -> int | None:
        # The HUD can cover the middle of a low panel. Both corners must show the
        # same bottom edge when the top edge is clipped by the screen.
        lo, hi = bottom - offset, min(h - offset, bottom + offset + 1)
        if lo >= hi:
            return None
        span = (right - left) // 6
        coverage = np.minimum(below[lo:hi, left + offset:left + span].mean(axis=1),
                              below[lo:hi, right - span:right - offset].mean(axis=1))
        peak = int(coverage.argmax())
        return lo + peak if coverage[peak] >= .70 else None

    candidates = []
    clipped = []
    left_sides, right_sides = sides(1), sides(-1)
    for _, ly, left, lb in left_sides:
        for right, ry, _, rb in right_sides:
            width, top, bottom = right - left, min(ly, ry), max(lb, rb)
            height = bottom - top
            if not (.18 * w <= width <= .92 * w and .30 * h <= height <= .93 * h):
                continue
            if min(lb, rb) - max(ly, ry) < .70 * height:
                continue
            upper = horizontal_edge(above, left, right, top)
            lower = horizontal_edge(below, left, right, bottom)
            # A clipped top has no rim to verify. Require a thin bright strip on both
            # sides (contrast in both directions) as well as the aligned bottom corners.
            if (ly == ry == 0 and height >= .55 * h and abs(lb - rb) <= offset
                    and any(abs(x - left) <= offset and end - start >= .70 * height
                            for x, start, _, end in right_sides)
                    and any(abs(x - right) <= offset and end - start >= .70 * height
                            for _, start, x, end in left_sides)):
                if (edge := clipped_panel_bottom(left, right, bottom)) is not None:
                    clipped.append((left, 0, right, edge))
                    continue
            # At most one obscured horizontal edge, and only if both side rims locate it.
            if upper is None and (lower is None or abs(ly - ry) > tolerance):
                continue
            if lower is None and abs(lb - rb) > tolerance:
                continue
            candidate = left, upper + 1 if upper is not None else max(ly, ry), right, (
                lower if lower is not None else min(lb, rb)
            )
            candidates.append(candidate)

    # An enclosed object's edges do not define a second panel inside a verified, clipped panel.
    candidates = clipped + [box for box in candidates if not any(
        left < box[0] and top < box[1] and right > box[2] and bottom > box[3]
        for left, top, right, bottom in clipped
    )]
    if not candidates:
        return None
    if any(any(abs(a - b) > offset for a, b in zip(candidates[0], candidate, strict=True))
           for candidate in candidates[1:]):
        return None
    left, top, right, bottom = candidates[0]
    return (round(left * image.width / w), round(top * image.height / h),
            round(right * image.width / w), round(bottom * image.height / h))
