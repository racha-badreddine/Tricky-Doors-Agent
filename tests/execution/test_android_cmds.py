from tricky_doors.execution.android import AdbDevice


def test_adb_command_lines():
    calls = []

    def runner(cmd):
        calls.append(cmd)
        return b"Physical size: 1080x2400\n" if "size" in cmd else b"PNG"

    d = AdbDevice(serial="emulator-5554", package="com.example.td", runner=runner)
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
