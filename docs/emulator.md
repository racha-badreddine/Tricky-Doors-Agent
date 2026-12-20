# Running the agent on an Android emulator

The agent only talks to `adb`, so an Android Studio emulator works like the phone. Use it for tests when the
phone is not at hand; report emulator results as emulator results (the evaluation numbers come from the phone).

## 1. Create the emulator (once)

1. Install [Android Studio](https://developer.android.com/studio). Open **More Actions → Virtual Device Manager → +**.
2. Pick a phone with the **Play Store** icon (e.g. *Pixel 7*), then a system image marked **Google Play**,
   Android 13 or 14, **x86_64** (it runs ARM apps such as Tricky Doors).
3. Finish, start the emulator, sign in to the Play Store and install **Tricky Doors**.

## 2. Same resolution as our phone: 2340 x 1080

Our runs, thresholds and test frames come from a 2340 x 1080 phone (landscape). With the emulator running:

```powershell
$env:Path += ";D:\Dowloads\platform-tools-latest-windows\platform-tools"   # your platform-tools folder
adb devices                                   # emulator-5554   device
adb -s emulator-5554 shell wm size 1080x2340  # portrait numbers: the game turns it to 2340 x 1080
adb -s emulator-5554 shell wm density 420
adb -s emulator-5554 shell settings put system screen_off_timeout 1800000   # 30 min, no lock during a run
```

`wm size reset` / `wm density reset` undo it. The emulator window may show black bars: that is fine, the
screenshots are what counts. The run's first line checks it: `preflight : device: ... frame 2340x1080`.

## 3. Run

If only the emulator is connected, nothing else changes: same Colab server, same commands as on the phone
(`configs/live_phone_b1.yaml`, `configs/live_phone_b2.yaml`). With the phone plugged in too, pick the emulator:

```powershell
$env:TD_ADB_SERIAL = "emulator-5554"
tricky-doors --config configs/live_phone_b1.yaml --run --judge --note "B1 on the emulator"
```

Notes

* Start level 1 from the game's menu before every run (the game keeps progress between runs).
* The emulator and Ollama share the laptop's GPU: B2 still works, the game may just react a bit slower.
* One Colab perception server per running agent: each run resets the server's identities when it starts, so
  an emulator run and a phone run at the same time need two Colab sessions.

## If Colab drops during a run

The run does not stop: it waits up to 30 minutes (`reconnect_s: 1800`) for the perception server, and keeps the
server's room and item identities on the laptop (`runs/<run>/perception_session.json`).

1. In Colab: reconnect, **Run all** with the same `REVISION`. Copy the new URL and TOKEN.
2. On the laptop, in a second PowerShell window in the repo folder (the running agent stays as it is):

```powershell
.\.venv\Scripts\Activate.ps1
python -m tricky_doors.perception.remote switch --url "<new URL>" --token "<new TOKEN>"
```

Within about 30 s the run moves to the new server, gives it the kept identities (same room and item ids) and
continues from the same step with its memory. `perception_switch.txt` holds the token: it is git-ignored, never
commit it. A switch file written before the run started is ignored.
