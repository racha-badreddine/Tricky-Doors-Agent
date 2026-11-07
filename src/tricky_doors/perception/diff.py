"""Frame differencing (Member 1): did the screen change after a tap? Also used for hotspot discovery."""

from __future__ import annotations

from typing import Any


def changed_fraction(before: Any, after: Any, threshold: int = 25) -> float:
    """Fraction of pixels whose gray value changed by more than ``threshold``.

    Needs the ``vision`` extra (numpy + opencv). Implementation is Member 1's first task;
    until then callers should fall back on scene_id/inventory comparison (execution/verifier.py).
    """
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    a = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(a, b) > threshold))
