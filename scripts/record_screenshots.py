"""Save screenshots from a connected device into fixtures/screenshots/_raw/<level>/ (Member 1/5).

    python scripts/record_screenshots.py --level world3_room1 --count 5 --serial emulator-5554
"""

import argparse
import time
from pathlib import Path

from tricky_doors.execution.android import AdbDevice

ap = argparse.ArgumentParser()
ap.add_argument("--level", required=True)
ap.add_argument("--count", type=int, default=1)
ap.add_argument("--serial")
ap.add_argument("--interval", type=float, default=1.0)
args = ap.parse_args()

dev = AdbDevice(serial=args.serial)
out = Path("fixtures/screenshots/_raw") / args.level
out.mkdir(parents=True, exist_ok=True)
for i in range(args.count):
    (out / f"{i:03d}.png").write_bytes(dev.screenshot())
    print("saved", out / f"{i:03d}.png")
    time.sleep(args.interval)
