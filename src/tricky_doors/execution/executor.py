"""Turns Actions into checked device calls. Knows nothing about strategy."""

from __future__ import annotations

from collections.abc import Callable
from enum import Enum
from subprocess import SubprocessError

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Observation
from tricky_doors.core.frame import frame_size
from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry
from tricky_doors.core.protocols import Device

ANDROID_BACK = 4          # Android KEYCODE_BACK


class ExecutionError(RuntimeError):
    pass


class FrameGeometryError(ExecutionError):
    """No usable frame geometry, or the planned geometry has changed."""


class _ObservationSize(Enum):
    UNSPECIFIED = 0


def _same_slot(a: PixelPoint, b: PixelPoint, px: int = 40) -> bool:
    return abs(a[0] - b[0]) <= px and abs(a[1] - b[1]) <= px


class Executor:
    def __init__(self, device: Device) -> None:
        self.device = device
        self.sent: list[dict] = []     # what the last run() sent to the device (taps/swipes in pixels), for the logs
        self.after_unselect: Callable[[], None] | None = None   # called after an unselect tap (app/agent.py)

    def _tap(self, xy: PixelPoint) -> None:
        self.sent.append({"tap": list(xy)})
        self.device.tap(*xy)

    def _unselect(self, selected: PixelPoint | None) -> None:
        """Tap the selected inventory item once: the game unselects it (its name box goes away)."""
        if selected is not None:
            self.sent.append({"unselect": list(selected)})
            self.device.tap(*selected)
            if self.after_unselect is not None:
                # 21 Dec run 012513: the strip changed by the unselect made the agent's check perceive the
                # screen twice after the real tap (41 steps, ~74 s each). The agent takes a new reference here.
                self.after_unselect()

    def run(
        self,
        action: Action,
        obs: Observation,
        *,
        observed_size: PixelPoint | None | _ObservationSize = _ObservationSize.UNSPECIFIED,
        target_box: PixelBox | None = None,
        on_before: Callable[[object], None] | None = None,
        selected: PixelPoint | None = None,
    ) -> None:
        """Check coordinates against a fresh frame; optionally reject a stale observation.

        ``selected``: inventory point of the item the game shows selected (execution.selection). While an item
        is selected every tap is a use of it, and tapping it unselects it: so it is unselected before any other
        action, and a use of that same item taps only the target (20 Dec emulator run).

        ``target_box``: where to tap the target hotspot instead of its box in ``obs`` (the agent passes
        memory's ``object_box``: the box a tap already worked on). The hotspot must still be on screen.
        """
        k = action.kind
        self.sent = []
        if k == ActionKind.WAIT:
            self._unselect(selected)
            return
        if k == ActionKind.BACK:              # no coordinates, so no frame-geometry check
            key = getattr(self.device, "key", None)
            if key is None:
                raise ExecutionError("this device cannot send the BACK key")
            self._unselect(selected)
            self.sent.append({"key": ANDROID_BACK})      # shows up in the run log
            key(ANDROID_BACK)
            return

        geometry = self._geometry(observed_size, on_before)
        if k == ActionKind.TAP:
            xy = self._xy(action, obs, geometry, target_box)
            self._unselect(selected)
            self._tap(xy)
        elif k == ActionKind.USE_ITEM:
            if not obs.inventory_known:
                raise ExecutionError("inventory is hidden in the current observation")
            item = next((i for i in obs.inventory if i.id == action.item), None)
            if item is None:
                raise ExecutionError(f"item '{action.item}' not in inventory")
            item_xy = self._checked(item.xy, geometry, "inventory point")
            target_xy = self._xy(action, obs, geometry, target_box)
            if selected is None or not _same_slot(selected, item_xy):
                self._unselect(selected)
                self._tap(item_xy)
            self._tap(target_xy)
        elif k == ActionKind.SWIPE:
            start = self._checked(action.xy, geometry, "swipe start")
            end = self._checked(action.xy2, geometry, "swipe end")
            self._unselect(selected)
            self.sent.append({"swipe": [*start, *end]})
            self.device.swipe(*start, *end)

    def _geometry(
        self, observed_size: PixelPoint | None | _ObservationSize, on_before: Callable[[object], None] | None = None,
    ) -> ScreenGeometry:
        if observed_size is None:
            raise FrameGeometryError("observation frame dimensions are unknown")
        recent = getattr(self.device, "recent_size", None)
        size = recent() if on_before is None and callable(recent) else None
        if size is None:
            try:
                frame = self.device.screenshot()
                size = frame_size(frame)
            except (OSError, SubprocessError) as exc:
                raise FrameGeometryError("could not capture current frame dimensions") from exc
        if size is None:
            raise FrameGeometryError("current frame dimensions are unknown")
        if observed_size is not _ObservationSize.UNSPECIFIED and size != observed_size:
            raise FrameGeometryError(f"frame size changed from {observed_size} to {size}; recapture and replan")
        if on_before is not None:
            on_before(frame)
        return ScreenGeometry(size)

    @staticmethod
    def _checked(point: PixelPoint | None, geometry: ScreenGeometry, label: str) -> PixelPoint:
        if point is None or not geometry.contains_point(point):
            raise ExecutionError(f"{label} outside current frame: {point}")
        return point

    @classmethod
    def _xy(
        cls, action: Action, obs: Observation, geometry: ScreenGeometry, target_box: PixelBox | None = None,
    ) -> PixelPoint:
        if action.xy is not None:
            return cls._checked(action.xy, geometry, "target point")
        h = next((h for h in obs.hotspots if h.id == action.target), None)
        if h is None:
            raise ExecutionError(f"hotspot '{action.target}' not on screen")
        if target_box is not None and geometry.contains_bbox(target_box):
            x1, y1, x2, y2 = target_box
            return (x1 + x2) // 2, (y1 + y2) // 2
        if not geometry.contains_bbox(h.bbox):
            raise ExecutionError(f"hotspot '{h.id}' box outside current frame: {h.bbox}")
        return h.center
