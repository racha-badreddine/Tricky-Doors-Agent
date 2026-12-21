"""What an object said it wants is remembered, and an item that fits it goes back to it (21 Dec).

A cabinet answered "It is locked with a key." long before a key was held. Perception does not box it as
"locked", and its name does not say "lock", so in another scene it was no candidate at all: the key found later
was never brought back to it.
"""

from __future__ import annotations

from explore_helpers import hs

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import InventoryItem, Observation
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.memory import replies
from tricky_doors.memory.world_model import WorldModel

KEY = InventoryItem(id="item_a", xy=(751, 993), label="silver key")
KNIFE = InventoryItem(id="item_b", xy=(892, 993), label="ritual knife")


def room_spots():
    return [hs("cabinet", label="wooden cabinet"), hs("shelf", label="shelf"), hs("arch", label="arch")]


def hall_spots():
    return [hs("statue", label="statue"), hs("way", label="archway")]


def step(w, n, target, before, after, spots, items, message=None, item=None, gained=()):
    kind = ActionKind.USE_ITEM if item else ActionKind.TAP
    w.update(feedback=Feedback(step=n, action=Action(kind=kind, target=target, item=item), scene_before=before,
                               scene_after=after, changed=before != after or bool(gained), message=message,
                               gained_items=list(gained)),
             observation=Observation(step=n, scene_id=after, hotspots=spots, inventory=items, inventory_known=True))


def world(said="It is locked with a key.") -> WorldModel:
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="room", hotspots=room_spots(), inventory=[],
                                     inventory_known=True))
    step(w, 1, "cabinet", "room", "room", room_spots(), [], message=said)
    step(w, 2, "shelf", "room", "room", room_spots(), [])
    step(w, 3, "arch", "room", "hall", hall_spots(), [])
    step(w, 4, "way", "hall", "room", room_spots(), [])
    step(w, 5, "arch", "room", "hall", hall_spots(), [])
    step(w, 6, "statue", "hall", "hall", hall_spots(), [KEY, KNIFE], gained=("item_a", "item_b"))
    return w


def test_fits_need_matches_whole_words():
    assert replies.fits_need("a key", "item_a silver key")
    assert replies.fits_need("a key", "Keys")
    assert not replies.fits_need("a key", "monkey statue")
    assert not replies.fits_need("another item", "silver key")
    assert not replies.fits_need(None, "silver key")


def test_memory_remembers_what_the_cabinet_wants():
    w = world()
    assert w.wants("room", "cabinet") == "a key"
    assert w.wants("room", "shelf") is None
    assert w.wanted_by("item_a") == ["room/cabinet"]
    assert w.wanted_by("item_b") == []


def test_the_key_goes_back_to_the_cabinet_in_another_scene_first():
    w = world()
    assert w.scene_id == "hall"
    pairs = [c for c in candidate_pairs(w, limit=20) if c.target_id == "cabinet"]
    assert [c.item for c in pairs][:1] == ["item_a"]
    best = pairs[0]
    assert best.scene_id == "room" and best.distance == 1 and "wants a key" in best.reason and best.fits
    knife = next((c for c in pairs if c.item == "item_b"), None)
    assert knife is None or knife.score < best.score


def test_another_item_makes_it_a_target_but_prefers_none():
    w = world(said="Some other item is needed.")
    pairs = {c.item: c for c in candidate_pairs(w, limit=20) if c.target_id == "cabinet"}
    assert set(pairs) == {"item_a", "item_b"}
    assert pairs["item_a"].score == pairs["item_b"].score
    assert w.wanted_by("item_a") == []


def test_an_open_cabinet_wants_nothing_and_a_tried_key_is_not_brought_back():
    w = world()
    step(w, 7, "way", "hall", "room", room_spots(), [KEY, KNIFE])
    step(w, 8, "cabinet", "room", "room", room_spots(), [KEY, KNIFE], item="item_a", message="It doesn't fit.")
    assert w.wanted_by("item_a") == []                      # used there already
    assert w.wants("room", "cabinet") == "a key"            # still waits for (another) key
