"""Android backend over adb (Member 5). Targets a real USB-debugging phone (an emulator works too).

``runner`` is injectable so the command lines can be unit-tested without a device.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from typing import Any

from tricky_doors.core.frame import png_size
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
        reset_mode: str = "manual",           # manual | clear_data | snapshot | none
        snapshot: str = "td_start",
        runner: Runner | None = None,
        **_: Any,
    ) -> None:
        self.serial, self.package = serial, package
        self.reset_mode, self.snapshot = reset_mode, snapshot
        self._run = runner or _run
        self._size: tuple[int, int] | None = None
        self._frame_size: tuple[int, int] | None = None
        self._capture_attempted = False

    def _adb(self, *args: str) -> list[str]:
        return ["adb", *(["-s", self.serial] if self.serial else []), *args]

    def preflight(self) -> str:
        """Checked before a run (``tricky-doors --run``): adb installed and one phone ready. Fails fast."""
        if self._run is _run and shutil.which("adb") is None:
            raise RuntimeError("adb not found on PATH: install Android platform-tools or add them to PATH")
        try:
            state = self._run(self._adb("get-state")).decode(errors="ignore").strip()
        except subprocess.CalledProcessError as e:
            why = (e.stderr or b"").decode(errors="ignore").strip() or "adb get-state failed"
            raise RuntimeError(f"no phone ready over adb ({why}): plug it in, allow USB debugging, "
                               "check `adb devices` (set device.options.serial if several are listed)") from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError("adb did not answer within 30 s: try `adb kill-server` and replug the phone") from e
        if state != "device":
            raise RuntimeError(f"phone is '{state}' over adb, not ready: unlock it and allow USB debugging")
        return f"adb phone {self.serial or '(only one connected)'}: ready"

    def size(self) -> tuple[int, int]:
        if self._frame_size is not None:
            return self._frame_size
        if self._capture_attempted:
            raise ValueError("last ADB capture has no readable frame dimensions")
        if self._size is None:
            out = self._run(self._adb("shell", "wm", "size")).decode()
            w, h = out.strip().split(":")[-1].strip().split("x")
            self._size = (int(w), int(h))
        return self._size

    def screenshot(self) -> bytes:
        self._capture_attempted = True
        self._frame_size = None
        frame = self._run(self._adb("exec-out", "screencap", "-p"))
        self._frame_size = png_size(frame)
        return frame

    def tap(self, x: int, y: int) -> None:
        self._run(self._adb("shell", "input", "tap", str(x), str(y)))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self._run(self._adb("shell", "input", "swipe", *map(str, (x1, y1, x2, y2, duration_ms))))

    def key(self, keycode: int) -> None:
        """Android key event, e.g. 4 = BACK."""
        self._run(self._adb("shell", "input", "keyevent", str(keycode)))

    def foreground_package(self) -> str | None:
        out = self._run(self._adb("shell", "dumpsys", "window")).decode(errors="ignore")
        for line in out.splitlines():
            if "mCurrentFocus" in line and "/" in line:
                return line.split("{")[-1].split("/")[0].split()[-1]
        return None

    def reset(self) -> None:
        self._frame_size = None
        if self.reset_mode == "manual":
            input("Put the game back in its start state on the phone, then press Enter... ")
        elif self.reset_mode == "clear_data" and self.package:   # WARNING: wipes game progress
            self._run(self._adb("shell", "pm", "clear", self.package))
            self._run(self._adb("shell", "monkey", "-p", self.package, "1"))
        elif self.reset_mode == "snapshot":
            self._run(["adb", "emu", "avd", "snapshot", "load", self.snapshot])

    def is_done(self) -> bool:
        return False        # real game has no oracle; episodes end on max_steps or a detected end screen
