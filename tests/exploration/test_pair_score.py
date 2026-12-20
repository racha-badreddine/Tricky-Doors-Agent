"""pair_score: an opens_with fact blocks only the item it names (issue #127, 20 Dec run)."""

from __future__ import annotations

import pytest
from explore_helpers import hs, see, tap

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import InventoryItem, Observation
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.scoring import item_uses, pair_score
from tricky_doors.memory.world_model import WorldModel


def lock_world() -> WorldModel:
    """A door lock (four keyholes for different keys) tapped without effect, then opened with ``figured_key``."""
    w = WorldModel()
    lock = hs("lock", label="four keyholes for different keys")
    see(w, "room", lock, hs("table"))
    tap(w, 1, "lock", "room")
    tap(w, 2, "lock", "room", item="figured_key", changed=True, lost=["figured_key"])
    return w


def test_other_items_stay_free_for_the_same_target():
    w = lock_world()
    lock = next(h for h in w.hotspots("room") if h.id == "lock")
    assert w.fact("room/lock", "opens_with").value == "figured_key"
    assert pair_score(w, "room", "figured_key", lock) == 0.0           # known: do not repeat
    assert pair_score(w, "room", "key_with_balls", lock) > 0.0
    assert pair_score(w, "room", "simple_key", lock) > 0.0


def test_a_target_without_a_fact_is_unchanged():
    w = WorldModel()
    see(w, "room", hs("lock"))
    lock = w.hotspots("room")[0]
    assert pair_score(w, "room", "key", lock) == 0.3                   # never tapped
    tap(w, 1, "lock", "room")
    assert pair_score(w, "room", "key", lock) == 1.0                   # looks locked


def test_a_door_that_was_opened_and_used_blocks_every_item():
    w = WorldModel()
    see(w, "hall", hs("vault_door"))
    tap(w, 1, "vault_door", "hall")
    tap(w, 2, "vault_door", "hall", after="vault", item="silver_key", changed=True)
    see(w, "hall", hs("vault_door"), step=3)
    door = w.hotspots("hall")[0]
    assert pair_score(w, "hall", "silver_key", door) == 0.0
    assert pair_score(w, "hall", "gold_key", door) == 0.0


def test_a_container_that_gave_an_item_blocks_every_item():
    w = WorldModel()
    see(w, "vault", hs("safe"))
    tap(w, 1, "safe", "vault")
    tap(w, 2, "safe", "vault", item="silver_key", changed=True, gained=["gold_key"])
    safe = w.hotspots("vault")[0]
    assert pair_score(w, "vault", "gold_key", safe) == 0.0


# ------------------------------------------------------------------------ evidence (issue #139, run 190208)
NO = "No, this item can't be used here..."


def tapped(label, kind="unknown", message=None, state=None, items=("rope",)):
    """``label`` tapped once without effect (the game said ``message``), ``items`` in the inventory."""
    w = WorldModel()
    h = hs("obj", kind, label).model_copy(update={"state": state})
    look(w, h, items=items)
    w.update(feedback=Feedback(step=1, action=Action(kind=ActionKind.TAP, target="obj"), scene_before="room",
                               scene_after="room", changed=False, message=message),
             observation=view(h, items=items, step=1))
    return w, h


def view(*spots, items=(), step=0):
    return Observation(step=step, scene_id="room", hotspots=list(spots),
                       inventory=[InventoryItem(id=i, xy=(0, 0)) for i in items])


def look(w, *spots, items=(), step=0):
    w.update(observation=view(*spots, items=items, step=step))


def use(w, step, item, target="obj", message=None):
    w.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.USE_ITEM, target=target, item=item),
                               scene_before="room", scene_after="room", changed=False, message=message))


@pytest.mark.parametrize("label", ["metal pot", "cup", "silver vase", "clock", "boxing glove", None])
def test_decor_without_evidence_scores_low(label):
    w, h = tapped(label)
    assert pair_score(w, "room", "rope", h) == 0.2
    assert pair_score(w, "room", "rope", h, {"pair_no_evidence": 0.4}) == 0.4


@pytest.mark.parametrize("label", ["wooden chest", "metal lock plate", "four keyholes", "round recess", "fuse box"])
def test_a_lock_word_is_evidence(label):
    w, h = tapped(label)
    assert pair_score(w, "room", "rope", h) == 1.0
    assert pair_score(w, "room", "rope", h, {"lock_words": []}) == 0.2


def test_a_door_kind_and_a_locked_state_are_evidence():
    assert pair_score(*_args(tapped("portal", kind="door"))) == 1.0
    assert pair_score(*_args(tapped("statue", state="locked"))) == 1.0


def _args(world_and_spot):
    w, h = world_and_spot
    return w, "room", "rope", h


@pytest.mark.parametrize(("message", "score"), [
    ("It is locked with a key.", 1.0), ("Some other item is needed.", 1.0),
    ("It has four keyholes for different keys.", 1.0), ("I wonder why there are so many different dishes here?", 0.2),
])
def test_what_the_game_said_is_evidence(message, score):
    w, h = tapped("statue", message=message)
    look(w, h, items=["rope"], step=2)
    if "Some other" in message:             # a failed item use: the object itself still has to be tapped
        tap(w, 2, "obj", "room")
    assert pair_score(w, "room", "rope", h) == score


def test_an_affinity_match_is_evidence_for_that_item_only():
    w, h = tapped("spider web", items=("broom", "rope"))
    assert pair_score(w, "room", "broom", h) == 1.0
    assert pair_score(w, "room", "rope", h) == 0.2


def test_an_item_is_used_once_on_an_object_without_evidence():
    w, h = tapped("vase", items=("rope", "bell"))
    use(w, 2, "rope")
    look(w, h, items=["rope", "bell", "coin"], step=3)                    # new inventory: memory would allow a retry
    assert w.pair_retry_allowed("rope", h, "room")
    assert pair_score(w, "room", "rope", h) == 0.0
    assert pair_score(w, "room", "rope", h, {"pair_tries_without_affinity": 2}) == 0.2
    assert pair_score(w, "room", "bell", h) == 0.2


def test_a_refused_use_under_another_id_counts():
    w, h = tapped("vase")
    use(w, 2, "rope", message=NO)
    again = h.model_copy(update={"id": "other_id"})
    look(w, again, items=["rope"], step=3)
    assert w.refused_uses_at(again, "room") and item_uses(w, "room", "rope", again) == 1


def test_weak_pairs_wait_until_nothing_is_left_to_explore():
    w, h = tapped("vase")
    look(w, h, hs("curtain", label="curtain"), items=["rope"], step=2)
    assert candidate_pairs(w) == []                                       # the curtain was never tapped
    tap(w, 3, "curtain", "room")
    got = candidate_pairs(w)
    assert {c.target_id for c in got} == {"obj", "curtain"} and all("last resort" in c.reason for c in got)
