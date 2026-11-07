"""Stable frame capture (Member 5): wait until the screen stops animating before perceiving."""

from __future__ import annotations

import time
from typing import Any

from tricky_doors.core.protocols import Device


def stable_frame(device: Device, tries: int = 4, interval_s: float = 0.0) -> Any:
    prev = device.screenshot()
    for _ in range(tries):
        if interval_s:
            time.sleep(interval_s)
        cur = device.screenshot()
        if cur == prev:
            return cur
        prev = cur
    return prev
