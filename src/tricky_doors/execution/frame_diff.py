"""Did the screen change? A cheap pixel comparison of two screenshots, no model needed (Member 4 / 5).

Used by the agent's fast path (``run.fast_no_change``): after a tap, two quick screenshots are compared
with the frame perception last saw. If nothing changed, perception is skipped (it costs ~50 s on the
phone) and the tap is recorded as "no change".

How it decides (calibrated on the 15 Dec phone frames, 2340x1080):

* frames are shrunk 4x, blurred, and compared per pixel (largest RGB channel difference > ``pixel``);
* the game area is cut into blocks of ``block`` px (at 1/4 scale); a block counts as changed when at
  least ``density`` of its pixels changed. Scattered noise does not fill a block, real objects do;
* the bottom HUD band (``hud_band`` of the height: menu, hint, coins, back) is ignored, except its
  middle part, the inventory strip, which is checked on its own: an item gained shows up there;
* animated game areas (water, flames) are found by comparing the two "after" screenshots with each other;
  blocks that move between them are ignored in the world, while inventory movement calls for a settled capture.

Measured: no-effect taps 0 changed blocks (water board: 12 without the animation mask), a removed key
10 blocks, a scene change 550-810 blocks. Changed means ``min_blocks`` blocks or more, in the game area
or the inventory strip.

Frames: PNG/JPEG bytes (adb), a Path (replay) or a PIL image. Anything else (the simulator's dict
frames) gives ``None``: unknown, so the caller perceives as usual. Needs numpy and Pillow (``vision``
extra); without them it also returns ``None``.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, float] = {
    "scale": 4,           # shrink factor before comparing
    "pixel": 30,          # per-pixel change: largest RGB channel difference (0-255)
    "block": 8,           # block side, in shrunk pixels (8 at scale 4 = 32 screen px)
    "density": 0.3,       # share of a block's pixels that must change
    "hud_band": 0.17,     # bottom share of the screen holding the HUD and the inventory strip
    "inventory_x": (0.28, 0.72),   # the inventory strip, as a share of the width, inside the HUD band
    "min_blocks": 3,      # changed blocks needed to call it a change
    "max_animated": 0.15,  # more of the game area moving than this: the screen has not settled -> "changed"
    "message_band": 0.125,  # top share of the screen where the game prints a line after a tap ("What an
                            # impressive magic book."): counted apart, not a change. 18 Dec phone run: the
                            # banner covers 4 rows of 32 px blocks (~12% of 1080 px); 9% kept 3 rows and let
                            # 34-36 blocks through, so a tap that only showed a message cost a perception
}


@dataclass
class FrameChange:
    changed: bool
    game_blocks: int          # changed blocks in the game area
    inventory_blocks: int     # changed blocks in the inventory strip
    animated_blocks: int      # blocks ignored because they moved between the two "after" frames
    game_total: int = 0       # blocks in the game area
    unsettled: bool = False   # too much of the screen still moving (a transition): the "after" frame is not final
    message_blocks: int = 0   # changed blocks in the top message band (the game's comment on the tap)

    def as_log(self) -> dict[str, Any]:
        return {"changed": self.changed, "game_blocks": self.game_blocks,
                "inventory_blocks": self.inventory_blocks, "animated_blocks": self.animated_blocks,
                "unsettled": self.unsettled, "message_blocks": self.message_blocks}


def _image(frame: Any) -> Any:
    try:
        from PIL import Image  # noqa: PLC0415 (vision extra)
    except ImportError:
        return None
    try:
        if isinstance(frame, (bytes, bytearray)):
            return Image.open(BytesIO(frame)).convert("RGB")
        if isinstance(frame, Path):
            return Image.open(frame).convert("RGB")
        if hasattr(frame, "convert") and hasattr(frame, "size") and hasattr(frame, "mode"):
            return frame.convert("RGB")
    except (OSError, ValueError):
        return None
    return None


def _small(frame: Any, opts: dict[str, Any]) -> Any:
    try:
        import numpy as np  # noqa: PLC0415 (vision extra)
        from PIL import ImageFilter  # noqa: PLC0415
    except ImportError:
        return None
    im = _image(frame)
    if im is None:
        return None
    s = int(opts["scale"])
    w, h = im.size
    im = im.resize((max(1, w // s), max(1, h // s))).filter(ImageFilter.GaussianBlur(1))
    return np.asarray(im, dtype=np.int16)


def _blocks(mask: Any, block: int, density: float) -> Any:
    h, w = mask.shape[0] // block * block, mask.shape[1] // block * block
    if h == 0 or w == 0:
        return mask[:0, :0]
    return mask[:h, :w].reshape(h // block, block, w // block, block).mean(axis=(1, 3)) >= density


def compare(before: Any, after: Any, after2: Any = None, **options: Any) -> FrameChange | None:
    """Compare ``before`` with ``after``; ``after2`` (taken a moment later) marks animated areas.

    Returns None when the frames cannot be compared (unsupported frame type, different sizes, no numpy).
    """
    opts = {**DEFAULTS, **options}
    a, b = _small(before, opts), _small(after, opts)
    if a is None or b is None or a.shape != b.shape:
        return None
    import numpy as np  # noqa: PLC0415 (present: _small succeeded)

    block, density = int(opts["block"]), float(opts["density"])
    diff = np.abs(a - b).max(axis=2) > int(opts["pixel"])
    changed = _blocks(diff, block, density)
    animated = np.zeros_like(changed)
    motion = None
    c = _small(after2, opts) if after2 is not None else None
    if c is not None and c.shape == b.shape:
        motion = np.abs(b - c).max(axis=2) > int(opts["pixel"])
        moving = _blocks(motion, block, 0.05)
        animated = moving.copy()                       # grow by one block: animation edges move too
        animated[1:, :] |= moving[:-1, :]
        animated[:-1, :] |= moving[1:, :]
        animated[:, 1:] |= moving[:, :-1]
        animated[:, :-1] |= moving[:, 1:]
    rows, cols = changed.shape
    band = int(round(rows * (1 - float(opts["hud_band"]))))
    x1, x2 = (int(round(cols * f)) for f in opts["inventory_x"])
    real = changed & ~animated
    top = int(round(rows * float(opts["message_band"])))
    message = int(real[:top].sum())
    real[:top] = False                                  # a message line is not a change of the scene
    animated[:top] = False
    game = int(real[:band].sum())
    inventory = int(changed[band:, x1:x2].sum())
    need = int(opts["min_blocks"])
    # A transition still running (a zoom into a close-up) moves most of the screen between the two shots;
    # masking it would hide the change itself. Water or flames move a few percent (15 Dec board: 3.6%).
    inventory_moving = (motion is not None
                        and int(_blocks(motion[band * block:, x1 * block:x2 * block], block, density).sum()) >= need)
    unsettled = inventory_moving or int(animated[:band].sum()) > float(opts["max_animated"]) * max(1, animated[:band].size)
    return FrameChange(changed=game >= need or inventory >= need or unsettled, game_blocks=game,
                       inventory_blocks=inventory, animated_blocks=int(animated.sum()),
                       game_total=int(animated[top:band].size), unsettled=unsettled, message_blocks=message)


def looks_stable(before: Any, after: Any, max_share: float = 0.02, **options: Any) -> bool | None:
    """Two consecutive screenshots show the same screen: at most ``max_share`` of the game area changed
    (water, flames, a blinking light), not a transition. None when the frames cannot be compared."""
    c = compare(before, after, **options)
    if c is None:
        return None
    need = int(DEFAULTS["min_blocks"])
    return c.inventory_blocks < need and c.game_blocks <= max(need, max_share * max(1, c.game_total))
