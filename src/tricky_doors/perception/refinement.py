"""Prepare padded crops and map their coordinates back to a screenshot."""

from __future__ import annotations

from dataclasses import dataclass

from PIL.Image import Image

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry


@dataclass(frozen=True)
class PaddedCrop:
    image: Image
    bbox: PixelBox

    def remap_bbox(self, bbox: PixelBox) -> PixelBox:
        if not ScreenGeometry(self.image.size).contains_bbox(bbox):
            raise ValueError("box is empty or outside the crop")
        left, top, _, _ = self.bbox
        x1, y1, x2, y2 = bbox
        return left + x1, top + y1, left + x2, top + y2

    def remap_point(self, point: PixelPoint) -> PixelPoint:
        if not ScreenGeometry(self.image.size).contains_point(point):
            raise ValueError("point is outside the crop")
        left, top, _, _ = self.bbox
        x, y = point
        return left + x, top + y


@dataclass(frozen=True)
class RefinementConfig:
    padding_px: int = 24

    def __post_init__(self) -> None:
        if type(self.padding_px) is not int or self.padding_px < 0:
            raise ValueError("crop padding must be a nonnegative integer")

    def crop_bounds(self, size: PixelPoint, bbox: PixelBox) -> PixelBox:
        if not ScreenGeometry(size).contains_bbox(bbox):
            raise ValueError("seed box is empty or outside the screenshot")
        x1, y1, x2, y2 = bbox
        width, height = size
        padding = self.padding_px
        return (max(0, x1 - padding), max(0, y1 - padding),
                min(width, x2 + padding), min(height, y2 + padding))

    def prepare_crop(self, image: Image, bbox: PixelBox) -> PaddedCrop:
        padded = self.crop_bounds(image.size, bbox)
        return PaddedCrop(image.crop(padded), padded)
