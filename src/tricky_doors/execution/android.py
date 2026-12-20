"""Android backend over adb (Member 5). Targets a real USB-debugging phone (an emulator works too).

``runner`` is injectable so the command lines can be unit-tested without a device.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from collections.abc import Callable
from io import BytesIO
from struct import unpack_from
from typing import Any

from tricky_doors.core.frame import png_size
from tricky_doors.core.registries import DEVICES

Runner = Callable[[list[str]], bytes]


def _run(cmd: list[str]) -> bytes:
    return subprocess.run(cmd, check=True, capture_output=True, timeout=30).stdout


def raw_to_png(raw: bytes) -> bytes:
    """``adb exec-out screencap`` (no ``-p``) gives width, height, format (+ colour space on Android 9+)
    and RGBA pixels. The phone skips its slow PNG encoding (16 Dec: ~4 s a screenshot); we encode here,
    fast (compress_level 1). Raises ValueError on anything unexpected (the caller falls back to ``-p``)."""
    if len(raw) < 12:
        raise ValueError("raw screencap too short")
    w, h, fmt = unpack_from("<III", raw, 0)
    pixels = w * h * 4
    header = len(raw) - pixels
    if w <= 0 or h <= 0 or header not in (12, 16) or fmt not in (1, 2):   # 1 RGBA_8888, 2 RGBX_8888
        raise ValueError(f"unexpected raw screencap ({w}x{h}, format {fmt}, {len(raw)} bytes)")
    from PIL import Image  # noqa: PLC0415 (vision extra; the -p path does not need it)

    img = Image.frombuffer("RGBA", (w, h), raw[header:], "raw", "RGBA", 0, 1).convert("RGB")
    out = BytesIO()
    img.save(out, format="PNG", compress_level=1)
    return out.getvalue()


@DEVICES.register("android")
class AdbDevice:
    def __init__(
        self,
        serial: str | None = None,
        package: str | None = None,
        reset_mode: str = "manual",           # manual | clear_data | snapshot | none
        snapshot: str = "td_start",
        runner: Runner | None = None,
        raw_screencap: bool = False,          # raw pixels + PNG on the PC: much faster than screencap -p
        **_: Any,
    ) -> None:
        # TD_ADB_SERIAL picks the device when several are connected (a phone and an emulator, docs/emulator.md).
        self.serial, self.package = os.environ.get("TD_ADB_SERIAL", "").strip() or serial, package
        self.raw_screencap = raw_screencap
        self._raw_failed = ""                 # why raw capture was given up (then -p is used)
        self._frame_t: float | None = None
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
        times = ""
        if self._run is _run:                   # a real phone: measure the screenshot once
            try:
                times = f"; {self.capture_times()}"
            except (subprocess.SubprocessError, OSError) as e:
                times = f"; screenshot test failed ({type(e).__name__})"
        return f"adb phone {self.serial or '(only one connected)'}: ready{times}"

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
        frame = None
        if self.raw_screencap and not self._raw_failed:
            try:
                frame = raw_to_png(self._run(self._adb("exec-out", "screencap")))
            except (ValueError, ImportError, OSError) as e:
                self._raw_failed = f"{type(e).__name__}: {e}"
        if frame is None:
            frame = self._run(self._adb("exec-out", "screencap", "-p"))
        self._frame_size = png_size(frame)
        self._frame_t = time.monotonic()
        return frame

    def recent_size(self, max_age_s: float = 30.0) -> tuple[int, int] | None:
        """Size of a screenshot taken in the last ``max_age_s`` seconds, or None. The executor uses it instead
        of a new screenshot before every tap (16 Dec: a full screenshot per action only to read the size)."""
        if self._frame_size is None or self._frame_t is None or time.monotonic() - self._frame_t > max_age_s:
            return None
        return self._frame_size

    def capture_times(self) -> str:
        """For preflight: how long one screenshot takes each way (and whether raw works on this phone)."""
        t = time.monotonic()
        png = self._run(self._adb("exec-out", "screencap", "-p"))
        png_s = time.monotonic() - t
        size = png_size(png)
        shown = f"{size[0]}x{size[1]}" if size else "unknown size"
        if not self.raw_screencap:
            return f"screenshot {png_s:.1f} s (screencap -p; raw_screencap off), frame {shown}"
        t = time.monotonic()
        try:
            frame = raw_to_png(self._run(self._adb("exec-out", "screencap")))
        except (ValueError, ImportError, OSError, subprocess.SubprocessError) as e:
            self._raw_failed = f"{type(e).__name__}: {e}"
            return f"screenshot {png_s:.1f} s with -p; raw capture failed ({self._raw_failed}), using -p"
        raw_s = time.monotonic() - t
        if png_size(frame) != png_size(png):
            self._raw_failed = f"raw frame {png_size(frame)} != png frame {png_size(png)}"
            return f"screenshot {png_s:.1f} s with -p; raw capture disagrees ({self._raw_failed}), using -p"
        return f"screenshot {raw_s:.1f} s raw (screencap -p: {png_s:.1f} s), frame {shown}"

    def wake(self) -> None:
        """Screen on and the (swipe) lock screen away. 18 Dec: the phone locked after its 3-minute timeout, the
        frames showed the lock screen and the run ended on "Inventory strip is not visible"."""
        self._run(self._adb("shell", "input", "keyevent", "224"))      # KEYCODE_WAKEUP
        self._run(self._adb("shell", "wm", "dismiss-keyguard"))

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
