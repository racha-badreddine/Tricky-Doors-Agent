"""Items that open a page of their own (run 142123: the "weathered map" is a recipe) are not tried on objects."""

from __future__ import annotations

from explore_helpers import hs, see

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import InventoryItem, Observation
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.memory.world_model import WorldModel

MAP = InventoryItem(id="item_map", xy=(751, 993), label="weathered map")
KEY = InventoryItem(id="item_key", xy=(892, 993), label="silver key")


def spots():
    return [hs("lock", label="door lock"), hs("chest", label="wooden chest"), hs("shelf", label="shelf")]


def room(items) -> WorldModel:
    w = WorldModel()
    see(w, "room", *spots())
    for i, t in enumerate(["lock", "chest", "shelf"], 1):
        w.update(feedback=Feedback(step=i, action=Action(kind=ActionKind.TAP, target=t), scene_before="room",
                                   scene_after="room", changed=False))
    w.update(observation=Observation(step=4, scene_id="room", hotspots=spots(), inventory=items, inventory_known=True))
    return w


def use(w, step, item, target, after, after_spots, items):
    w.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.USE_ITEM, item=item, target=target),
                               scene_before="room", scene_after=after, changed=True),
             observation=Observation(step=step, scene_id=after, hotspots=after_spots, inventory=items,
                                     inventory_known=True))


def back_to_room(w, step, items):
    w.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.TAP, target="back"), scene_before="page",
                               scene_after="room", changed=True),
             observation=Observation(step=step, scene_id="room", hotspots=spots(), inventory=items,
                                     inventory_known=True))


def test_a_use_that_opens_an_empty_page_marks_the_item_as_a_viewer():
    w = room([MAP, KEY])
    assert "item_map" in {c.item for c in candidate_pairs(w, limit=20)}
    use(w, 5, "item_map", "chest", "page", [hs("back", "ui", "back")], [MAP, KEY])
    assert w.viewer_items() == {"item_map"}
    back_to_room(w, 6, [MAP, KEY])
    assert "item_map" not in {c.item for c in candidate_pairs(w, limit=20)}
    assert "item_key" in {c.item for c in candidate_pairs(w, limit=20)}


def test_two_targets_opening_the_same_screen_mark_it_too():
    w = room([MAP])
    page = [hs("apple", label="red apple"), hs("back", "ui", "back")]
    use(w, 5, "item_map", "chest", "page", page, [MAP])
    assert w.viewer_items() == set()                     # one use into a screen with objects: maybe a real door
    back_to_room(w, 6, [MAP])
    use(w, 7, "item_map", "shelf", "page", page, [MAP])
    assert w.viewer_items() == {"item_map"}


def test_an_item_used_up_by_its_move_is_not_a_viewer():
    w = room([KEY])
    use(w, 5, "item_key", "lock", "hall", [hs("back", "ui", "back")], [])
    assert w.viewer_items() == set()
