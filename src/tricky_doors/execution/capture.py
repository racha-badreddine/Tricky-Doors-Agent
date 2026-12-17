"""Stable frame capture (Member 5): wait until the screen stops animating before perceiving."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from tricky_doors.core.protocols import Device
from tricky_doors.execution import frame_diff


def stable_frame(
    device: Device, tries: int = 4, interval_s: float = 0.0, *,
    on_capture: Callable[[Any, float, float], None] | None = None,
) -> Any:
    """Capture a settled frame and optionally sample the actual screenshot stream."""
    def capture():
        if on_capture is None:
            return device.screenshot()
        started = time.monotonic()
        frame = device.screenshot()
        on_capture(frame, started, time.monotonic())
        return frame

    prev = capture()
    for _ in range(tries):
        if interval_s:
            time.sleep(interval_s)
        cur = capture()
        if cur == prev or frame_diff.looks_stable(prev, cur):
            return cur
        prev = cur
    return prev
