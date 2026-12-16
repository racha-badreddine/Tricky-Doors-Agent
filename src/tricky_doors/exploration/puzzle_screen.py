"""A puzzle screen perception does not recognise (Member 3, issue #107).

On the phone the agent spent 52 actions on a board that perception named "large puzzle structure" but
reported with ``puzzle_kind: None``, so neither ``solve_puzzle`` nor ``leave_puzzle`` applied. There is no
solver for such a screen: exploration does not sweep it and leaves once its objects are used up.

The screen is one when it is a close-up (it has a back control), no puzzle is reported, and the boxes whose
label says so (``unrecognized_puzzle_words``, never ``unrecognized_puzzle_not_words``) dominate it:

* one of them covers ``exit_big_share`` of the screen (also a box too large to be an object: it names the
  screen itself), or
* together they are the big object in ``exits``' sense (``boxes.is_big``): perception often lists only the
  parts of a board.

Read-only on the world.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tricky_doors.contracts.observation import Hotspot
from tricky_doors.memory.world_model import WorldModel

from .boxes import is_big, screen_estimate
from .hud import is_back, is_hud_control
from .scoring import candidates, explore_options
from .words import has_any_phrase


def _area(h: Hotspot) -> int:
    return max(0, h.bbox[2] - h.bbox[0]) * max(0, h.bbox[3] - h.bbox[1])


def unrecognized_puzzle(
    world: WorldModel, scene_id: str, options: Mapping[str, Any] | None = None,
    screen: tuple[int, int] | None = None,
) -> bool:
    """``scene_id`` shows a puzzle that perception did not report. ``screen``: (width, height) if known."""
    opts = explore_options(options)
    spots = world.hotspots(scene_id)
    if world.scene_puzzle(scene_id)[0] or not any(is_back(h) for h in spots):
        return False
    size = screen or screen_estimate(spots, opts)
    if size is None or size[0] <= 0 or size[1] <= 0:
        return False
    total = size[0] * size[1]

    def says_puzzle(h: Hotspot) -> bool:
        name = h.label or h.id
        return (has_any_phrase(name, opts["unrecognized_puzzle_words"])
                and not has_any_phrase(name, opts["unrecognized_puzzle_not_words"]))

    named = [h for h in spots if not is_hud_control(h, opts) and says_puzzle(h)]
    if not named:
        return False
    if any(_area(h) >= float(opts["exit_big_share"]) * total for h in named):
        return True
    objects = [h for h in candidates(world, scene_id, opts) if not is_back(h) and h.kind != "ui"]
    together = sum(_area(h) for h in objects if says_puzzle(h))
    return is_big(together, sum(_area(h) for h in objects), total, opts)
