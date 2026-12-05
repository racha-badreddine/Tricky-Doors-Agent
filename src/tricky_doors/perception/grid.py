"""Group visible repeated controls into a 3-by-3 grid when geometry agrees."""

from __future__ import annotations

from dataclasses import dataclass

from tricky_doors.core.geometry import PixelBox


@dataclass(frozen=True)
class GridCell:
    row: int
    column: int
    box_index: int


def locate_cells(panel: PixelBox, boxes: list[PixelBox]) -> list[GridCell]:
    left, top, right, bottom = panel
    width, height = right - left, bottom - top
    cells = {}
    centers = {}
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        if not (left <= x1 < x2 <= right and top <= y1 < y2 <= bottom):
            continue
        if not (0.12 <= (x2 - x1) / width <= 0.34 and 0.12 <= (y2 - y1) / height <= 0.34):
            continue
        u = ((x1 + x2) / 2 - left) * 3 / width
        v = ((y1 + y2) / 2 - top) * 3 / height
        row, column = int(v), int(u)
        if abs(u - column - 0.5) > 0.30 or abs(v - row - 0.5) > 0.30:
            continue
        if (row, column) in cells:
            return []
        cells[row, column] = GridCell(row, column, index)
        centers[row, column] = (u, v)
    if len(cells) != 9:
        return []
    for index in range(3):
        column_centers = [centers[row, index][0] for row in range(3)]
        row_centers = [centers[index, column][1] for column in range(3)]
        if max(column_centers) - min(column_centers) > 0.18 or max(row_centers) - min(row_centers) > 0.18:
            return []
    return [cells[key] for key in sorted(cells)]
