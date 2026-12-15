"""Replay device (Member 5/1): serves saved screenshots from a folder, so vision can be tested offline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tricky_doors.core.frame import frame_size
from tricky_doors.core.registries import DEVICES


@DEVICES.register("replay")
class ReplayDevice:
    def __init__(self, folder: str = "fixtures/screenshots", advance_on_tap: bool = True, **_: Any) -> None:
        self.files = sorted(p for p in Path(folder).rglob("*.png"))
        self.advance_on_tap = advance_on_tap
        self.i = 0
        self.taps: list[tuple[int, int]] = []
        self.keys: list[int] = []                 # Android key events (e.g. 4 = BACK)

    def size(self) -> tuple[int, int]:
        size = frame_size(self.screenshot())
        if size is None:
            raise ValueError("replay has no readable frame dimensions")
        return size

    def screenshot(self) -> Path | None:
        return self.files[self.i] if self.files else None

    def tap(self, x: int, y: int) -> None:
        self.taps.append((x, y))
        if self.advance_on_tap and self.i < len(self.files) - 1:
            self.i += 1

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.taps.append((x1, y1))

    def key(self, keycode: int) -> None:
        self.keys.append(keycode)                 # recorded only; the replay does not move on

    def reset(self) -> None:
        self.i = 0

    def is_done(self) -> bool:
        return bool(self.files) and self.i >= len(self.files) - 1
