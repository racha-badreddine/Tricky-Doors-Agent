#!/usr/bin/env bash
# Member 5: notes + helpers for the Android emulator. Fill in once the platform decision is final.
set -euo pipefail
adb devices
adb shell wm size
echo "Find the package:   adb shell pm list packages | grep -i tricky"
echo "Save a snapshot:    adb emu avd snapshot save td_start     (pair it with memory_store/*.json)"
