"""Hotspot discovery (Member 1).

Plan: click-and-diff. For a grid of candidate points, tap, take a stable frame, run
``diff.changed_fraction``, merge neighbouring responsive points into boxes, then undo
(back / reset). Results are cached per scene in fixtures/ so repeat runs are cheap.
"""

from __future__ import annotations

from typing import Any

from tricky_doors.contracts.observation import Hotspot


class HotspotFinder:
    def find(self, frame: Any) -> list[Hotspot]:
        raise NotImplementedError("Member 1: implement click-and-diff or detector-based discovery")
