"""Android backend over adb (Member 5). Works with an emulator or a USB-debugging phone.

``runner`` is injectable so the command lines can be unit-tested without a device.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from typing import Any

from tricky_doors.core.registries import DEVICES

Runner = Callable[[list[str]], bytes]


def _run(cmd: list[str]) -> bytes:
    return subprocess.run(cmd, check=True, capture_output=True, timeout=30).stdout


@DEVICES.register("android")
class AdbDevice:
    def __init__(
        self,
        serial: str | None = None,
        package: str | None = None,
        reset_mode: str = "clear_data",       # clear_data | snapshot | none
        snapshot: str = "td_start",
        runner: Runner | None = None,
        **_: Any,
    ) -> None:
        self.serial, self.package = serial, package
        self.reset_mode, self.snapshot = reset_mode, snapshot
        self._run = runner or _run
        self._size: tuple[int, int] | None = None

    def _adb(self, *args: str) -> list[str]:
        return ["adb", *(["-s", self.serial] if self.serial else []), *args]

    def size(self) -> tuple[int, int]:
        if self._size is None:
            out = self._run(self._adb("shell", "wm", "size")).decode()
            w, h = out.strip().split(":")[-1].strip().split("x")
            self._size = (int(w), int(h))
        return self._size

    def screenshot(self) -> bytes:
        return self._run(self._adb("exec-out", "screencap", "-p"))

    def tap(self, x: int, y: int) -> None:
        self._run(self._adb("shell", "input", "tap", str(x), str(y)))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self._run(self._adb("shell", "input", "swipe", *map(str, (x1, y1, x2, y2, duration_ms))))

    def reset(self) -> None:
        if self.reset_mode == "clear_data" and self.package:
            self._run(self._adb("shell", "pm", "clear", self.package))
            self._run(self._adb("shell", "monkey", "-p", self.package, "1"))
        elif self.reset_mode == "snapshot":
            self._run(["adb", "emu", "avd", "snapshot", "load", self.snapshot])

    def is_done(self) -> bool:
        return False        # real game has no oracle; episodes end on max_steps or a detected end screen
