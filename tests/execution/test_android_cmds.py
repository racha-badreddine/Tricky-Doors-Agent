from tricky_doors.execution.android import AdbDevice


def test_adb_command_lines():
    calls = []

    def runner(cmd):
        calls.append(cmd)
        return b"Physical size: 1080x2400\n" if "size" in cmd else b"PNG"

    d = AdbDevice(serial="emulator-5554", package="com.example.td", reset_mode="clear_data", runner=runner)
    assert d.size() == (1080, 2400)
    d.tap(10, 20)
    d.swipe(1, 2, 3, 4, 100)
    assert d.screenshot() == b"PNG"
    d.reset()
    flat = [" ".join(c) for c in calls]
    assert "adb -s emulator-5554 shell input tap 10 20" in flat
    assert "adb -s emulator-5554 shell input swipe 1 2 3 4 100" in flat
    assert "adb -s emulator-5554 exec-out screencap -p" in flat
    assert "adb -s emulator-5554 shell pm clear com.example.td" in flat


def test_key_foreground_and_manual_reset(monkeypatch):
    def runner(cmd):
        if "window" in cmd:
            return b"  mCurrentFocus=Window{abc u0 com.example.td/com.example.td.Main}\n"
        return b""

    d = AdbDevice(package="com.example.td", runner=runner)       # default reset mode is manual
    assert d.foreground_package() == "com.example.td"
    asked = []
    monkeypatch.setattr("builtins.input", lambda msg="": asked.append(msg) or "")
    d.reset()
    assert asked, "manual reset must wait for the human"


def _device(answer):
    def runner(cmd):
        if isinstance(answer, Exception):
            raise answer
        return answer
    return AdbDevice(runner=runner)


def test_preflight_accepts_a_ready_phone():
    assert "ready" in _device(b"device\n").preflight()


def test_preflight_explains_why_the_phone_is_not_ready():
    import subprocess

    import pytest

    unauthorized = subprocess.CalledProcessError(1, ["adb", "get-state"], stderr=b"error: device unauthorized.")
    with pytest.raises(RuntimeError, match="unauthorized"):
        _device(unauthorized).preflight()
    with pytest.raises(RuntimeError, match="'offline'"):
        _device(b"offline\n").preflight()
    with pytest.raises(RuntimeError, match="did not answer"):
        _device(subprocess.TimeoutExpired(["adb"], 30)).preflight()


def test_preflight_fails_fast_without_adb(monkeypatch):
    import pytest

    monkeypatch.setattr("tricky_doors.execution.android.shutil.which", lambda name: None)
    with pytest.raises(RuntimeError, match="adb not found"):
        AdbDevice().preflight()


def test_back_key_command_line():
    calls = []
    d = AdbDevice(serial="emulator-5554", runner=lambda cmd: calls.append(cmd) or b"")
    d.key(4)
    assert " ".join(calls[-1]) == "adb -s emulator-5554 shell input keyevent 4"


def test_replay_records_back_without_moving_on(tmp_path):
    from tricky_doors.execution.replay import ReplayDevice

    d = ReplayDevice(folder=str(tmp_path))
    d.key(4)
    assert d.keys == [4] and d.taps == [] and d.i == 0


def _raw(w=4, h=3, header=16, fmt=1):
    import struct

    head = struct.pack("<III", w, h, fmt) + (b"\0\0\0\0" if header == 16 else b"")
    return head + bytes([10, 20, 30, 255]) * (w * h)


def test_raw_screencap_is_turned_into_a_png_on_the_pc():
    from tricky_doors.core.frame import png_size

    calls = []

    def runner(cmd):
        calls.append(" ".join(cmd))
        return _raw() if cmd[-1] == "screencap" else b"unused"

    d = AdbDevice(runner=runner, raw_screencap=True)
    png = d.screenshot()
    assert png_size(png) == (4, 3) and calls == ["adb exec-out screencap"]
    assert d.recent_size() == (4, 3)
    assert AdbDevice(runner=runner, raw_screencap=True).screenshot() == png       # same pixels, same PNG
    assert png_size(AdbDevice(runner=lambda c: _raw(header=12), raw_screencap=True).screenshot()) == (4, 3)  # Android < 9


def test_a_phone_without_raw_capture_falls_back_to_png_for_the_whole_run():
    from tricky_doors.execution.android import raw_to_png

    png = raw_to_png(_raw())
    calls = []

    def runner(cmd):
        calls.append(cmd[-1])
        return b"garbage" if cmd[-1] == "screencap" else png

    d = AdbDevice(runner=runner, raw_screencap=True)
    assert d.screenshot() == png and d.screenshot() == png
    assert calls == ["screencap", "-p", "-p"] and "too short" in d._raw_failed


def test_recent_size_expires(monkeypatch):
    import tricky_doors.execution.android as android

    d = AdbDevice(runner=lambda c: _raw(), raw_screencap=True)
    now = [100.0]
    monkeypatch.setattr(android.time, "monotonic", lambda: now[0])
    d.screenshot()
    assert d.recent_size(30) == (4, 3)
    now[0] += 31
    assert d.recent_size(30) is None


def test_wake_turns_the_screen_on_and_dismisses_the_swipe_lock():
    calls = []
    AdbDevice(serial="R5", runner=lambda cmd: calls.append(" ".join(cmd)) or b"").wake()
    assert calls == ["adb -s R5 shell input keyevent 224", "adb -s R5 shell wm dismiss-keyguard"]


def test_td_adb_serial_picks_the_emulator(monkeypatch):
    """docs/emulator.md: phone and emulator both connected."""
    calls = []
    monkeypatch.setenv("TD_ADB_SERIAL", "emulator-5554")
    AdbDevice(runner=lambda cmd: calls.append(" ".join(cmd)) or b"").tap(1, 2)
    assert calls == ["adb -s emulator-5554 shell input tap 1 2"]
    monkeypatch.delenv("TD_ADB_SERIAL")
    assert AdbDevice(serial="R5", runner=lambda cmd: b"").serial == "R5"


def test_preflight_capture_times_report_the_frame_size():
    d = AdbDevice(runner=lambda cmd: _raw() if cmd[-1] == "screencap" else __import__(
        "tricky_doors.execution.android", fromlist=["raw_to_png"]).raw_to_png(_raw()), raw_screencap=True)
    assert d.capture_times().endswith("frame 4x3")
