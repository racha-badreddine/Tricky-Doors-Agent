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
POSITIONED_HUD_LABELS = {"hint_counter", "currency_hud", "inventory_strip", "back_inactive", "shop_inactive"}
_POSITION_WINDOWS: dict[str, UnitBox] = {
    "menu": (0.045, 0.85, 0.15, 1),
    "hint": (0.755, 0.85, 0.865, 1),
    "back": (0.875, 0.85, 0.98, 1),
    "currency_plus": (0.945, 0, 1, 0.09),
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
    return _inspect_sampled_hud(image, image.resize(_SAMPLE.size))


def _inspect_sampled_hud(image: Image, sampled: Image) -> tuple[list[HudDetection], list[HudDetection], dict[str, bool]]:
    geometry = ScreenGeometry(image.size)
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


def _button_component(mask, role: str) -> PixelBox | None:
    import cv2

    left, top, right, bottom = _SAMPLE.denormalize_bbox(_POSITION_WINDOWS[role])
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask[top:bottom, left:right].astype("uint8"))
    small = role == "currency_plus"
    nominal = _SAMPLE.size[1] * (0.043 if small else 0.095)
    candidates = []
    for x, y, w, h, area in stats[1:].tolist():
        if (0.64 * nominal <= min(w, h) <= max(w, h) <= 1.42 * nominal
                and 0.43 <= area / (w * h) <= 0.95 and 0.72 <= w / h <= 1.45):
            candidates.append((abs(w - nominal) + abs(h - nominal), (left + x, top + y, left + x + w, top + y + h)))
    return min(candidates)[1] if candidates else None


def _relative_box(box: PixelBox, offsets: UnitBox) -> PixelBox:
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    return (max(0, round(left + offsets[0] * w)), max(0, round(top + offsets[1] * h)),
            min(_SAMPLE.size[0], round(right + offsets[2] * w)), min(_SAMPLE.size[1], round(bottom + offsets[3] * h)))


def _coin_badge(coin_pixels, anchor: PixelBox, *, hint: bool) -> PixelBox | None:
    # The badge shares the button's vertical center. Require the adjacent coin
    # glyph in its own small search region before projecting the surrounding rail.
    search = (1.0, 0.15, 0.72, -0.12) if hint else (-2.45, 0, -2.2, 0)
    left, top, right, bottom = _relative_box(anchor, search)
    patch = coin_pixels[top:bottom, left:right]
    if patch.sum() < max(3, round(0.07 * patch.size)):
        return None
    offsets = (0.88, 0.08, 1.25, -0.04) if hint else (-2.8, -0.55, 0.45, 0.48)
    return _relative_box(anchor, offsets)


def inspect_positioned_hud(image: Image) -> tuple[list[HudDetection], list[HudDetection], dict[str, bool]]:
    """Use observed phone chrome anchors and the existing inventory detector."""
    import numpy as np

    geometry = ScreenGeometry(image.size)
    if abs(image.width / image.height / (20 / 9) - 1) > 0.05:
        return inspect_hud(image)
    sampled = image.resize(_SAMPLE.size)
    legacy, inventory, visible = _inspect_sampled_hud(image, sampled)
    rgb = np.asarray(sampled, dtype=np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    blue = (g >= 76) & (b >= 90) & (g - r >= 24) & (b - r >= 30)
    coin = (r >= 50) & (r - g >= 7) & (g - b >= 9)
    ui = {row.label: row for row in legacy}

    def add(role: str, box: PixelBox) -> None:
        visible[role] = True
        ui[role] = HudDetection(role, geometry.denormalize_bbox(_SAMPLE.normalize_bbox(box)), "hud_position")

    anchors = {role: _button_component(blue, role) for role in _POSITION_WINDOWS}
    for role, button in anchors.items():
        if button:
            add(role, _relative_box(button, (-0.10, -0.10, 0.10, 0.10)))

    if hint := anchors["hint"]:
        if counter := _coin_badge(coin, hint, hint=True):
            add("hint_counter", counter)
        if not visible["back"]:
            grey = (rgb.max(axis=2) - rgb.min(axis=2) <= 18) & (rgb.max(axis=2) >= 70)
            if inactive := _button_component(grey, "back"):
                if abs(sum(inactive[1::2]) - sum(hint[1::2])) <= (hint[3] - hint[1]) / 2:
                    add("back_inactive", inactive)

    plus = anchors["currency_plus"]
    if plus is None and not visible["currency_plus"]:
        dim = (g >= 20) & (b >= 27) & (g - r >= 7) & (b - r >= 9)
        plus = _button_component(dim, "currency_plus")
    if plus and (bar := _coin_badge(coin, plus, hint=False)):
        add("currency_hud", bar)
        if not visible["currency_plus"]:
            add("shop_inactive", _relative_box(plus, (-0.10, -0.10, 0.10, 0.10)))
    for role in POSITIONED_HUD_LABELS:
        visible.setdefault(role, False)
    return list(ui.values()), inventory, visible
