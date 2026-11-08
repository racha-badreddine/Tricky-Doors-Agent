#!/usr/bin/env bash
# Member 5: check and prepare a real Android phone. Usage: ./scripts/setup_device.sh [serial]
set -euo pipefail
S=${1:+-s $1}
adb devices
echo "--- device"
adb $S shell getprop ro.product.model
adb $S shell getprop ro.build.version.release
adb $S shell wm size
adb $S shell wm density
echo "--- settings (animations off, stay awake while charging)"
adb $S shell settings put global window_animation_scale 0
adb $S shell settings put global transition_animation_scale 0
adb $S shell settings put global animator_duration_scale 0
adb $S shell settings put global stay_on_while_plugged_in 3
adb $S shell settings put system show_touches 0
adb $S shell settings put system pointer_location 0
echo "--- find the game package"
adb $S shell pm list packages | grep -i tricky || echo "not found: install the game first"
echo "Then put the package name in configs/android.yaml and turn on Do Not Disturb by hand."
