"""How likely a tap on a box leads away from the screen (Member 3, issue #105).

For Member 4's "sweep before exits" rule: on the phone the only object of the barrel close-up was the
barrel itself; tapping it opened the lock board and the key next to it was never tried. The sweep can
run first when every untried object left is likely an exit (docs/exploration/sweep.md).

The likelihood is the strongest of these signals (0 when none applies); they need no level knowledge:

* a back control, or a box that already moved us to another screen: 1.0;
* kind ``door``;
* in a close-up (there is a back control): the big object, i.e. ``exit_big_share`` of the screen, or
  most of the detected objects' area while ``exit_dominant_min_share`` of the screen. Pickup words
  (key, map...) are never "big exits". Without a screen size this signal is off;
* a label word of something that opens its own view (``exit_words``: lock, board, panel...).

Read-only on the world.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

from .boxes import screen_estimate
from .hud import is_back
from .scoring import candidates, explore_options, leaves_scene, pickup_bonus
from .sweep import is_closeup
from .words import has_any_phrase


def _area(h: Hotspot) -> int:
    return max(0, h.bbox[2] - h.bbox[0]) * max(0, h.bbox[3] - h.bbox[1])


def _is_big(
    world: WorldModel, scene_id: str, h: Hotspot, opts: Mapping[str, Any], screen: tuple[int, int] | None,
) -> bool:
    size = screen or screen_estimate(world.hotspots(scene_id), opts)
    if size is None or size[0] <= 0 or size[1] <= 0:
        return False
    share = _area(h) / (size[0] * size[1])
    if share >= float(opts["exit_big_share"]):
        return True
    others = [o for o in candidates(world, scene_id, opts) if o.id != h.id and not is_back(o) and o.kind != "ui"]
    total = _area(h) + sum(_area(o) for o in others)
    return (share >= float(opts["exit_dominant_min_share"]) and total > 0
            and _area(h) / total >= float(opts["exit_dominant_share"]))


def exit_likelihood(
    world: WorldModel, scene_id: str, hotspot: Hotspot, options: Mapping[str, Any] | None = None,
    screen: tuple[int, int] | None = None,
) -> float:
    """0..1: how likely a tap on ``hotspot`` leaves ``scene_id``. ``screen``: (width, height) if known."""
    opts = explore_options(options)
    if is_back(hotspot) or leaves_scene(world, scene_id, hotspot, float(opts["iou_threshold"]), opts):
        return 1.0
    if hotspot.kind == "ui":
        return 0.0
    out = 0.0
    if hotspot.kind == "door":
        out = float(opts["exit_door_likelihood"])
    if (is_closeup(world, scene_id) and not pickup_bonus(hotspot, opts)
            and _is_big(world, scene_id, hotspot, opts, screen)):
        out = max(out, float(opts["exit_big_likelihood"]))
    if has_any_phrase(hotspot.label or hotspot.id, opts["exit_words"]):
        out = max(out, float(opts["exit_word_likelihood"]))
    return min(1.0, max(0.0, out))


def likely_exit(
    world: WorldModel, scene_id: str, hotspot: Hotspot, options: Mapping[str, Any] | None = None,
    screen: tuple[int, int] | None = None,
) -> bool:
    """``exit_likelihood`` at or above ``exit_threshold``."""
    opts = explore_options(options)
    return exit_likelihood(world, scene_id, hotspot, options, screen) >= float(opts["exit_threshold"])
