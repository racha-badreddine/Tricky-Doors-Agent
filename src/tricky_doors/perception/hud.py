"""Find Tricky Doors HUD chrome in bounded screen-relative search regions."""

from __future__ import annotations

from dataclasses import dataclass

from PIL.Image import Image

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry, UnitBox

# Normalized search windows for the landscape HUD. All pixel evidence is read
# from the input, and all output is mapped back to the unresized screenshot.
_CONTROLS: dict[str, UnitBox] = {
    "menu": (0.07, 0.87, 0.13, 0.99),
    "hint": (0.79, 0.87, 0.85, 0.99),
    "back": (0.897, 0.87, 0.955, 0.99),
    "currency_plus": (0.961, 0.0, 0.992, 0.068),
}
_CURRENCY: UnitBox = (0.908, 0.0, 0.995, 0.073)
_SAMPLE = ScreenGeometry((400, 180))
_HUD_LABELS = {
    "inventory strip", "inventory bar", "inventory tray", "inventory icon", "inventory item", "inventory", "menu button",
    "back button", "hint button", "currency hud", "currency counter", "coin counter", "currency plus",
    "game overlay buttons", "hud buttons", "currency", "menu", "back", "hint",
}


def is_hud_label(label: str) -> bool:
    return " ".join(label.casefold().replace("_", " ").split()) in _HUD_LABELS


@dataclass(frozen=True)
class HudDetection:
    label: str
    bbox: PixelBox
    provenance: str
    slot_index: int | None = None

    @property
    def tap_point(self) -> PixelPoint:
        x1, y1, x2, y2 = self.bbox
        return (x1 + x2) // 2, (y1 + y2) // 2

    def record(self) -> dict:
        row = {"label": self.label, "bbox": self.bbox, "provenance": self.provenance, "confidence": None,
               "tap_point": self.tap_point, "tap_verified": False}
        if self.slot_index is not None:
            row.update(slot_index=self.slot_index, item_id=None)
        return row


def _blue(red: int, green: int, blue: int) -> bool:
    return green >= 76 and blue >= 90 and green - red >= 24 and blue - red >= 30


def _rim(red: int, green: int, blue: int) -> bool:
    return min(red, green, blue) >= 57 and max(red, green, blue) - min(red, green, blue) <= 17


def _pixels(image: Image):
    pixels = image.load()
    return (pixels[x, y] for y in range(image.height) for x in range(image.width))


def _inventory_rim(image: Image) -> PixelBox | None:
    pixels = image.load()
    # Look for a long neutral upper rim with a dark interior and both side rails.
    for y in range(147, 155):
        top = sum(_rim(*pixels[x, y]) for x in range(120, 280))
        if top < 120:
            continue
        left, right = (max(range(start, stop), key=lambda x: sum(_rim(*pixels[x, k]) for k in range(y + 4, 178)))
                       for start, stop in ((107, 117), (282, 293)))
        if all(sum(_rim(*pixels[x, k]) for k in range(y + 4, 178)) >= 15 for x in (left, right)):
            if sum(max(pixels[x, y + 6]) < 90 for x in range(120, 280)) >= 120:
                return left, y, right + 1, 180
    return None


def _occupied_slots(image: Image, strip: PixelBox) -> list[tuple[int, PixelBox]]:
    left, top, right, bottom = strip
    # The strip has seven positions, with equal center spacing and end margins.
    width = (right - left - 6) / 7
    results = []
    for index in range(7):
        x1 = round(left + 5 + index * width)
        x2 = round(left + 5 + (index + 1) * width) - 1
        region = (x1, top + 5, x2, bottom - 4)
        samples = _pixels(image.crop(region))
        # Compare against the dark brown slot fill. Ignore the surrounding rim.
        if sum(max(r, g, b) >= 69 or b - r >= 15 or g - r >= 15 for r, g, b in samples) >= 9:
            results.append((index, region))
    return results


def inspect_hud(image: Image) -> tuple[list[HudDetection], list[HudDetection], dict[str, bool]]:
    geometry = ScreenGeometry(image.size)
    sampled = image.resize(_SAMPLE.size)
    ui = []
    inventory = []
    visible = {role: False for role in (*_CONTROLS, "currency_hud", "inventory_strip")}
    for role, window in _CONTROLS.items():
        crop = sampled.crop(_SAMPLE.denormalize_bbox(window))
        blue_fraction = sum(_blue(*rgb) for rgb in _pixels(crop)) / (crop.width * crop.height)
        if 0.17 <= blue_fraction <= 0.85:
            visible[role] = True
            ui.append(HudDetection(role, geometry.denormalize_bbox(window), "hud_chrome"))
    currency = sampled.crop(_SAMPLE.denormalize_bbox(_CURRENCY))
    if visible["currency_plus"] and sum(r > 115 and r > g + 10 and g > b + 20 for r, g, b in _pixels(currency)) >= 5:
        visible["currency_hud"] = True
        ui.append(HudDetection("currency_hud", geometry.denormalize_bbox(_CURRENCY), "hud_chrome"))

    strip = _inventory_rim(sampled)
    if strip is not None:
        visible["inventory_strip"] = True
        box = geometry.denormalize_bbox(_SAMPLE.normalize_bbox(strip))
        ui.append(HudDetection("inventory_strip", box, "hud_chrome"))
        inventory = [HudDetection("inventory_item", geometry.denormalize_bbox(_SAMPLE.normalize_bbox(slot)),
                                  "inventory_slot_pixels", index) for index, slot in _occupied_slots(sampled, strip)]
    return ui, inventory, visible
