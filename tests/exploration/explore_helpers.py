"""Small builders for exploration tests (world state goes through WorldModel.update only)."""

from __future__ import annotations

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.memory.world_model import WorldModel

_SLOTS: dict[str, int] = {}


def box_for(id_: str) -> tuple[int, int, int, int]:
    """A small box of its own for every id, on a diagonal: no two ids overlap or share a row.

    The same id always gets the same box, so frames of one scene stay consistent.
    """
    i = _SLOTS.setdefault(id_, len(_SLOTS))
    return (50 * i, 50 * i, 50 * i + 40, 50 * i + 40)


def hs(id_, kind="unknown", label=None, bbox=None):
    return Hotspot(id=id_, bbox=bbox or box_for(id_), kind=kind, label=label)


def see(w: WorldModel, scene: str, *spots: Hotspot, step: int = 0) -> None:
    w.update(observation=Observation(step=step, scene_id=scene, hotspots=list(spots)))


def tap(w: WorldModel, step: int, target: str, before: str, after: str | None = None,
        changed: bool = False, item: str | None = None, gained=(), lost=()) -> None:
    kind = ActionKind.USE_ITEM if item else ActionKind.TAP
    w.update(feedback=Feedback(
        step=step, action=Action(kind=kind, target=target, item=item), scene_before=before,
        scene_after=after or before, changed=changed or after not in (None, before), gained_items=list(gained),
        lost_items=list(lost),
    ))
