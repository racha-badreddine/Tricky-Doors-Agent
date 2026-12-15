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
