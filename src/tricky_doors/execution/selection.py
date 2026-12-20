"""Which inventory item the game shows as selected: its name tooltip above the inventory strip.

20 Dec emulator run: after a use that did not work the game keeps the item selected and shows its name
("Broomstick", "Key with balls") in a flat slate box above the strip. While it is selected every tap on the
room is a use of that item ("No, this item can't be used here..."), and tapping the item again unselects it,
so the next "use" was only a plain tap. The agent asks this before each action; the executor unselects first.

The box colour is flat (38, 45, 53): no room frame of that run had a run of it as wide as a tooltip.
"""

from __future__ import annotations

from typing import Any

from tricky_doors.execution.frame_diff import _image

TOOLTIP_RGB = (38, 45, 53)
TOLERANCE = 4               # per channel
BAND = (0.72, 0.84)         # rows searched, as fractions of the frame height (just above the inventory strip)
MIN_COLUMN_SHARE = 0.12     # a column belongs to the box when this share of the band has the box colour
MIN_WIDTH = 0.04            # the box is at least this share of the frame width
GAP_PX = 6                  # text inside the box breaks the colour for a few columns


def tooltip_box(frame: Any) -> tuple[int, int] | None:
    """``(x0, x1)`` of the selected item's name box, ``None`` when no item is selected (or no frame)."""
    try:
        import numpy as np  # noqa: PLC0415 (vision extra)
    except ImportError:
        return None
    im = _image(frame)
    if im is None:
        return None
    w, h = im.size
    band = np.asarray(im.crop((0, int(h * BAND[0]), w, int(h * BAND[1]))), dtype=np.int16)
    mask = (np.abs(band - np.array(TOOLTIP_RGB, dtype=np.int16)).max(axis=2) <= TOLERANCE)
    on = mask.mean(axis=0) >= MIN_COLUMN_SHARE
    best, x = None, 0
    while x < w:
        if on[x]:
            start = x
            while x < w and (on[x] or on[x:x + GAP_PX].any()):
                x += 1
            if x - start >= MIN_WIDTH * w and (best is None or x - start > best[1] - best[0]):
                best = (start, x)
        x += 1
    return best


def selected_slot(frame: Any, inventory: list[Any], max_px: int = 120) -> tuple[int, int] | None:
    """Inventory point of the item under the tooltip (the box is centred on its icon), or ``None``."""
    box = tooltip_box(frame)
    if box is None or not inventory:
        return None
    centre = (box[0] + box[1]) / 2
    item = min(inventory, key=lambda i: abs(i.xy[0] - centre))
    return tuple(item.xy) if abs(item.xy[0] - centre) <= max_px else None
