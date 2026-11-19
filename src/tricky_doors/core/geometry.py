"""Convert between screenshot pixels and coordinates relative to a game viewport."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isclose, ulp
from numbers import Integral, Real

PixelPoint = tuple[int, int]
PixelBox = tuple[int, int, int, int]
UnitPoint = tuple[float, float]
UnitBox = tuple[float, float, float, float]


def _pixels(values: object, length: int) -> bool:
    return isinstance(values, (list, tuple)) and len(values) == length and all(
        isinstance(n, Integral) and not isinstance(n, bool) for n in values
    )


def is_pixel_point(value: object) -> bool:
    """Whether a value is a pair of integer pixel coordinates."""
    return _pixels(value, 2)


def _size(size: PixelPoint) -> None:
    if not _pixels(size, 2) or min(size) < 1:
        raise ValueError("expected a positive integer (width, height)")


def _unit(values: tuple[float, ...], length: int) -> None:
    if len(values) != length or not all(
        isinstance(n, Real) and not isinstance(n, bool) and 0 <= n <= 1 for n in values
    ):
        raise ValueError("normalized coordinates must be between 0 and 1")


def _snap_integer(value: float) -> float:
    """Avoid growing a box by a pixel because of floating-point round-off."""
    nearest = round(value)
    return float(nearest) if isclose(value, nearest, rel_tol=0, abs_tol=2 * ulp(value)) else value


@dataclass(frozen=True)
class ScreenGeometry:
    """Full screenshot size and an optional game viewport in screenshot pixels.

    Tap points address existing pixels. Boxes use exclusive right/bottom edges.
    Points normalize their pixel centers using the same extent as box edges.
    Normalized box edges map 0/1 to the viewport's outer edges.
    """

    size: PixelPoint
    viewport: PixelBox | None = None

    def __post_init__(self) -> None:
        _size(self.size)
        if self.viewport is not None and not self._contains_box(self.viewport, (0, 0, *self.size)):
            raise ValueError("viewport must be a nonempty box inside the screenshot")

    @classmethod
    def letterboxed(cls, size: PixelPoint, content_size: PixelPoint) -> ScreenGeometry:
        """Fit a content aspect ratio inside a frame and center it, leaving extra odd pixels right/bottom."""
        _size(size)
        _size(content_size)
        w, h = size
        cw, ch = content_size
        if w * ch <= h * cw:
            vw, vh = w, max(1, (2 * w * ch + cw) // (2 * cw))
        else:
            vw, vh = max(1, (2 * h * cw + ch) // (2 * ch)), h
        x, y = (w - vw) // 2, (h - vh) // 2
        return cls(size, (x, y, x + vw, y + vh))

    @property
    def bounds(self) -> PixelBox:
        return self.viewport if self.viewport is not None else (0, 0, *self.size)

    def contains_point(self, point: object) -> bool:
        if not _pixels(point, 2):
            return False
        x, y = point
        left, top, right, bottom = self.bounds
        return left <= x < right and top <= y < bottom

    @staticmethod
    def _contains_box(box: object, bounds: PixelBox) -> bool:
        if not _pixels(box, 4):
            return False
        x1, y1, x2, y2 = box
        left, top, right, bottom = bounds
        return left <= x1 < x2 <= right and top <= y1 < y2 <= bottom

    def contains_bbox(self, bbox: object) -> bool:
        return self._contains_box(bbox, self.bounds)

    def normalize_point(self, point: PixelPoint) -> UnitPoint:
        if not self.contains_point(point):
            raise ValueError("point is outside the viewport")
        x, y = point
        left, top, right, bottom = self.bounds
        return (x - left + 0.5) / (right - left), (y - top + 0.5) / (bottom - top)

    def denormalize_point(self, point: UnitPoint) -> PixelPoint:
        _unit(point, 2)
        u, v = point
        left, top, right, bottom = self.bounds
        w, h = right - left, bottom - top
        x = min(w - 1, floor(_snap_integer(u * w)))
        y = min(h - 1, floor(_snap_integer(v * h)))
        return left + x, top + y

    def normalize_bbox(self, bbox: PixelBox) -> UnitBox:
        if not self.contains_bbox(bbox):
            raise ValueError("bbox is empty or outside the viewport")
        x1, y1, x2, y2 = bbox
        left, top, right, bottom = self.bounds
        w, h = right - left, bottom - top
        return (x1 - left) / w, (y1 - top) / h, (x2 - left) / w, (y2 - top) / h

    def denormalize_bbox(self, bbox: UnitBox) -> PixelBox:
        _unit(bbox, 4)
        u1, v1, u2, v2 = bbox
        if u1 >= u2 or v1 >= v2:
            raise ValueError("normalized bbox must be nonempty")
        left, top, right, bottom = self.bounds
        w, h = right - left, bottom - top
        x1 = min(w - 1, floor(_snap_integer(u1 * w)))
        y1 = min(h - 1, floor(_snap_integer(v1 * h)))
        x2 = max(x1 + 1, ceil(_snap_integer(u2 * w)))
        y2 = max(y1 + 1, ceil(_snap_integer(v2 * h)))
        return left + x1, top + y1, left + x2, top + y2
