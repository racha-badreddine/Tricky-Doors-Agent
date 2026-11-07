"""Turns Actions into device calls (Member 5). Knows nothing about strategy."""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Observation
from tricky_doors.core.protocols import Device


class ExecutionError(RuntimeError):
    pass


class Executor:
    def __init__(self, device: Device) -> None:
        self.device = device

    def run(self, action: Action, obs: Observation) -> None:
        k = action.kind
        if k == ActionKind.TAP:
            self.device.tap(*self._xy(action, obs))
        elif k == ActionKind.USE_ITEM:
            item = next((i for i in obs.inventory if i.id == action.item), None)
            if item is None:
                raise ExecutionError(f"item '{action.item}' not in inventory")
            self.device.tap(*item.xy)
            self.device.tap(*self._xy(action, obs))
        elif k == ActionKind.SWIPE and action.xy and action.xy2:
            self.device.swipe(*action.xy, *action.xy2)
        elif k == ActionKind.WAIT:
            pass
        elif k == ActionKind.BACK:
            raise NotImplementedError("Member 5: map BACK to the game's back control / adb keyevent 4")

    @staticmethod
    def _xy(action: Action, obs: Observation) -> tuple[int, int]:
        if action.xy:
            return action.xy
        h = next((h for h in obs.hotspots if h.id == action.target), None)
        if h is None:
            raise ExecutionError(f"hotspot '{action.target}' not on screen")
        return h.center
