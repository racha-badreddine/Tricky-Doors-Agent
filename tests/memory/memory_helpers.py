"""Small builders for memory tests."""

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation


def obs(scene="hall", inv=(), step=0, hotspots=("door", "box"), states=None, boxes=None, texts=(), puzzle=None,
        puzzle_state=None):
    states, boxes = states or {}, boxes or {}
    return Observation(
        step=step, scene_id=scene,
        hotspots=[Hotspot(id=h, bbox=boxes.get(h, (0, 0, 10, 10)), state=states.get(h)) for h in hotspots],
        inventory=[InventoryItem(id=i, xy=(5, 5)) for i in inv],
        texts=list(texts), puzzle_kind=puzzle, puzzle_state=puzzle_state,
    )


def fb(step, target, before="hall", after="hall", changed=False, item=None, gained=(), lost=(), error=None, kind=None):
    kind = kind or (ActionKind.USE_ITEM if item else ActionKind.TAP)
    return Feedback(
        step=step, action=Action(kind=kind, target=target, item=item), scene_before=before,
        scene_after=after, changed=changed, gained_items=list(gained), lost_items=list(lost), error=error,
    )
