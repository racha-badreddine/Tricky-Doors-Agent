"""Read the game's selected-item name from the same frame as a fresh observation."""

from __future__ import annotations

from hashlib import blake2s

from tricky_doors.execution.frame_diff import _image
from tricky_doors.execution.selection import BAND, TOLERANCE, TOOLTIP_RGB, tooltip_box

_TOOLTIP_HEIGHTS = {1: (.035, .08), 2: (.065, .11)}


class InventoryTooltip:
    def __init__(self, ocr) -> None:
        self.ocr = ocr
        self._last: tuple[bytes, str, str | None] | None = None

    def apply(self, frame, observation):
        if not observation.inventory_known or not observation.inventory:
            self._last = None
            return observation
        try:
            return self._apply(frame, observation)
        except Exception:  # noqa: BLE001 (OCR is advisory)
            return observation

    def _apply(self, frame, observation):
        import numpy as np  # noqa: PLC0415 (optional local dependency)

        from .inventory_labels import normalize_inventory_name  # noqa: PLC0415

        image = _image(frame)
        box = tooltip_box(image)
        if box is None:
            self._last = None
            return observation
        left, right = box
        center = (left + right) / 2
        # Require unique, close alignment. The action layer's wider slot lookup
        # is useful for deselection but can be ambiguous between adjacent icons.
        nearby = [item for item in observation.inventory if abs(item.xy[0] - center) <= image.width * .022]
        if len(nearby) != 1:
            return observation
        item, = nearby
        start = round(image.height * BAND[0])
        band = np.asarray(image.crop((left, start, right, round(image.height * BAND[1]))), dtype=np.int16)
        flat = np.abs(band - TOOLTIP_RGB).max(axis=2) <= TOLERANCE
        rows = np.flatnonzero(flat.mean(axis=1) >= .65)
        if not rows.size:
            return observation
        top, bottom = start + int(rows[0]), start + int(rows[-1]) + 1
        height = (bottom - top) / image.height
        if not (_TOOLTIP_HEIGHTS[1][0] <= height <= _TOOLTIP_HEIGHTS[2][1]
                and .07 <= (item.xy[1] - bottom) / image.height <= .15
                and flat[rows[0]:rows[-1] + 1].mean() >= .45):
            return observation
        region = (left, top, right, bottom)
        digest = blake2s(image.crop(region).tobytes(), digest_size=16).digest()
        if self._last and digest == self._last[0]:
            if self._last[1] != item.id:
                return observation  # an unchanged tooltip cannot name a replacement occupant
            label = self._last[2]
        else:
            result = self.ocr.read_region(image, region, center=center)
            if result.status == "backend_unavailable":
                return observation
            label = None
            if result.status == "read" and result.message:
                lines = result.message.text.splitlines()
                limits = _TOOLTIP_HEIGHTS.get(len(lines))
                x0, _, x1, _ = result.message.bbox
                if (limits and limits[0] <= height <= limits[1] and all(line.strip() for line in lines)
                        and abs((x0 + x1) / 2 - center) <= (right - left) * .12):
                    label = normalize_inventory_name(result.message.text)
            self._last = (digest, item.id, label)
        if label is None or label == item.label:
            return observation
        return observation.model_copy(update={"inventory": [
            row.model_copy(update={"label": label}) if row.id == item.id else row for row in observation.inventory
        ]})
