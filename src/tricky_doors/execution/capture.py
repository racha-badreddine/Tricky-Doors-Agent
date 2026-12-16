"""Stable frame capture (Member 5): wait until the screen stops animating before perceiving."""

from __future__ import annotations

import time
from typing import Any

from tricky_doors.core.protocols import Device
from tricky_doors.execution import frame_diff


def stable_frame(device: Device, tries: int = 4, interval_s: float = 0.0) -> Any:
    """Screenshots until two in a row show the same screen; the last one, or the last of ``tries + 1``.

    "The same" is byte-equal, or (real screenshots) visually equal: at most a small share of the game
    area changed (``frame_diff.looks_stable``). Animated scenery (water, flames) is never byte-equal, so
    byte equality alone took all five screenshots on the phone (~20 s, 16 Dec).
    """
    prev = device.screenshot()
    for _ in range(tries):
        if interval_s:
            time.sleep(interval_s)
        cur = device.screenshot()
        if cur == prev or frame_diff.looks_stable(prev, cur):
            return cur
        prev = cur
    return prev
