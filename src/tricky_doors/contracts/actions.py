"""Actions the controller asks the executor to perform."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel


class ActionKind(str, Enum):
    TAP = "tap"              # tap a hotspot by id (or raw xy)
    USE_ITEM = "use_item"    # select inventory item, then tap target hotspot
    SWIPE = "swipe"
    WAIT = "wait"
    BACK = "back"


class Action(BaseModel):
    kind: ActionKind
    target: str | None = None                 # hotspot id
    item: str | None = None                   # inventory item id (USE_ITEM)
    xy: tuple[int, int] | None = None         # raw coordinates (TAP/SWIPE start)
    xy2: tuple[int, int] | None = None        # SWIPE end

    def describe(self) -> str:
        if self.kind == ActionKind.USE_ITEM:
            return f"use({self.item} -> {self.target})"
        return f"{self.kind.value}({self.target or self.xy})"
