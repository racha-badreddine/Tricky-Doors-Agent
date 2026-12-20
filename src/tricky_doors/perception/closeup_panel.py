"""The game's close-up panel: a framed view over the darkened room, found from its bright border.

20 Dec emulator run: in close-ups (cobweb, golden mask, cabinet) the model also boxed the room behind the panel
("wooden chest", "wooden cabinet", "wooden door"). Tapping those closes the close-up, so exploration left "via
wooden chest" five times and never tapped the golden mask. The model's own "foreground_region" came and went
(the retry pass dropped it). The frame does not: a light rim (gray 130-145) between dark sides (about 10-30),
at the same place in every close-up of that run (x 0.289 and 0.709 of the width, y 0.062 of the height).
"""

from __future__ import annotations

from typing import Any

LEFT, RIGHT, TOP, BOTTOM = 0.289, 0.709, 0.062, 0.793   # border centre lines, as fractions of the frame
SEARCH = 0.006          # the border may sit this far (fraction of the frame) from the expected line
SPAN = (0.15, 0.65)     # part of each side checked (fraction along it), clear of the corners
MIN_RIM = 100           # mean gray of the rim
MIN_STEP = 45           # rim brighter than both sides by at least this


def _best(profile: Any, centre: int, reach: int, outward: int) -> tuple[int, float, float] | None:
    """Brightest 3-pixel run near ``centre`` and how much darker the dimmed room is 12 px outside it
    (``outward`` -1: before it, +1: after it). The inside can be as bright as the rim (a stained-glass window)."""
    lo, hi = max(12, centre - reach), min(len(profile) - 13, centre + reach)
    if lo >= hi:
        return None
    pos = max(range(lo, hi), key=lambda i: float(profile[i - 1:i + 2].mean()))
    rim = float(profile[pos - 1:pos + 2].mean())
    return pos, rim, rim - float(profile[pos + 12 * outward])


def closeup_panel(frame: Any) -> tuple[int, int, int, int] | None:
    """``(x1, y1, x2, y2)`` inside the close-up border, or ``None`` when the view is not a framed close-up."""
    try:
        import numpy as np  # noqa: PLC0415 (vision extra)

        from tricky_doors.execution.frame_diff import _image  # noqa: PLC0415
    except ImportError:
        return None
    im = _image(frame)
    if im is None:
        return None
    w, h = im.size
    gray = np.asarray(im.convert("L"), dtype=np.float32)
    rows = slice(int(h * SPAN[0]), int(h * SPAN[1]))
    cols = slice(int(w * (LEFT + 0.1)), int(w * (RIGHT - 0.1)))
    across, down = gray[rows].mean(axis=0), gray[:, cols].mean(axis=1)

    def rim(profile, centre, size, outward):
        best = _best(profile, round(centre), max(3, round(SEARCH * size)), outward)
        return best[0] if best is not None and best[1] >= MIN_RIM and best[2] >= MIN_STEP else None

    left, right = rim(across, LEFT * w, w, -1), rim(across, RIGHT * w, w, 1)
    if left is None or right is None:
        return None
    # A game message over the top border hides it (fixtures: "This item is unlikely to be of any use..."):
    # the bottom border then counts instead.
    top, bottom = rim(down, TOP * h, h, -1), rim(down, BOTTOM * h, h, 1)
    if top is None and bottom is None:
        return None
    return (left + 4, (top + 4) if top is not None else round(TOP * h) + 4, right - 4,
            (bottom - 4) if bottom is not None else round(BOTTOM * h))
