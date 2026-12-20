"""pair_score: an opens_with fact blocks only the item it names (issue #127, 20 Dec run)."""

from __future__ import annotations

from explore_helpers import hs, see, tap

from tricky_doors.exploration.scoring import pair_score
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
