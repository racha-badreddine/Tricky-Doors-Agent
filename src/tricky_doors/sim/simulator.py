"""Fake game (Member 3): scenario YAML -> a Device + Perceiver, so the whole agent runs offline.

Scenario schema (see scenarios/*.yaml): start, goal_scene, scenes -> hotspots with
``goto`` (move), ``requires`` (needs that item selected), ``gives`` (adds item, once).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.core.registries import DEVICES, PERCEIVERS

SCENARIO_DIR = Path(__file__).parent / "scenarios"
_INV_Y = 1750      # inventory slots live in a strip at the bottom of the fake screen


def _in(bbox: list[int], x: int, y: int) -> bool:
    return bbox[0] <= x <= bbox[2] and bbox[1] <= y <= bbox[3]


class _SimFrame(dict[str, Any]):
    """Dict frame with dimensions read by the same path as image frames."""

    size = (1080, 1920)


@DEVICES.register("sim")
class SimDevice:
    def __init__(self, scenario: str = "two_rooms", path: str | None = None, **_: Any) -> None:
        p = Path(path) if path else SCENARIO_DIR / f"{scenario}.yaml"
        self.spec: dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8"))
        self.taps = 0
        self.reset()

    # --- Device protocol
    def size(self) -> tuple[int, int]:
        return _SimFrame.size

    def reset(self) -> None:
        self.scene: str = self.spec["start"]
        self.inventory: list[str] = []
        self.selected: str | None = None
        self.taken: set[str] = set()
        self.unlocked: set[str] = set()      # opened locks stay open
        self.history: list[str] = [self.scene]

    def is_done(self) -> bool:
        return self.scene == self.spec["goal_scene"]

    def screenshot(self) -> dict[str, Any]:
        spots = [] if self.is_done() else self.spec["scenes"][self.scene]["hotspots"]
        return _SimFrame({
            "scene": self.scene,
            "hotspots": [
                {"id": h["id"], "bbox": h["bbox"], "kind": h.get("kind", "unknown")} for h in spots
            ],
            "inventory": [{"id": it, "xy": (60 + 120 * i, _INV_Y)} for i, it in enumerate(self.inventory)],
            "puzzle_kind": None,
        })

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.taps += 1

    def tap(self, x: int, y: int) -> None:
        self.taps += 1
        if y >= _INV_Y - 50:                       # inventory strip
            slot = x // 120
            self.selected = self.inventory[slot] if 0 <= slot < len(self.inventory) else None
            return
        for h in self.spec["scenes"][self.scene]["hotspots"]:
            if not _in(h["bbox"], x, y):
                continue
            need = h.get("requires")
            key = f"{self.scene}/{h['id']}"
            if need and key not in self.unlocked:
                if self.selected != need:
                    break                          # locked: nothing happens
                self.unlocked.add(key)
            if h.get("gives") and key not in self.taken:
                self.taken.add(key)
                self.inventory.append(h["gives"])
            if h.get("goto"):
                self.scene = h["goto"]
                self.history.append(self.scene)
            break
        self.selected = None


@PERCEIVERS.register("sim")
class SimPerceiver:
    """Reads the simulator's ground-truth frame (replaces Member 1's vision in offline runs)."""

    def __init__(self, **_: Any) -> None: ...

    def observe(self, frame: dict[str, Any], step: int) -> Observation:
        return Observation(
            step=step,
            scene_id=frame["scene"],
            hotspots=[Hotspot(id=h["id"], bbox=tuple(h["bbox"]), kind=h["kind"]) for h in frame["hotspots"]],
            inventory=[InventoryItem(id=i["id"], xy=tuple(i["xy"])) for i in frame["inventory"]],
            puzzle_kind=frame.get("puzzle_kind"),
            source="sim",
        )


@PERCEIVERS.register("null")
class NullPerceiver:
    """Returns an empty observation. Useful to test wiring without vision."""

    def __init__(self, **_: Any) -> None: ...

    def observe(self, frame: Any, step: int) -> Observation:
        return Observation(step=step, scene_id="unknown", source="null", confidence=0.0)
