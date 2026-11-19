"""Click-and-diff hotspot probe (Member 1). Needs the `vision` extra and a connected device.

Taps a grid, measures how much the screen changed, prints responsive points. Starting point
for perception/hotspots.py. WARNING: taps really happen in the game; run on a throw-away level.
"""

import argparse

import cv2
import numpy as np

from tricky_doors.execution.android import AdbDevice
from tricky_doors.perception.diff import changed_fraction

ap = argparse.ArgumentParser()
ap.add_argument("--serial")
ap.add_argument("--step", type=int, default=200)
ap.add_argument("--threshold", type=float, default=0.02)
args = ap.parse_args()

dev = AdbDevice(serial=args.serial)


def grab():
    frame = cv2.imdecode(np.frombuffer(dev.screenshot(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("ADB returned an unreadable screenshot")
    return frame


h, w = grab().shape[:2]
for y in range(args.step // 2, h, args.step):
    for x in range(args.step // 2, w, args.step):
        before = grab()
        if before.shape[:2] != (h, w):
            raise RuntimeError("screen size changed during probe")
        dev.tap(x, y)
        after = grab()
        if after.shape[:2] != (h, w):
            raise RuntimeError("screen size changed during probe")
        frac = changed_fraction(before, after)
        if frac > args.threshold:
            print(f"responsive ({x},{y}) changed={frac:.3f}")
