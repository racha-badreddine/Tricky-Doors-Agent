"""What memory learns from the 20 Dec emulator run (``live_phone_b2-20261220-134013``), replayed."""

from __future__ import annotations

from pathlib import Path

import pytest

from tricky_doors.contracts.facts import FactStatus
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.replay import replay_run

RUN = Path(__file__).parents[1] / "fixtures" / "real_runs" / "live_phone_b2-20261220-134013"
CONFIG = Path(__file__).parents[2] / "configs" / "default.yaml"
ITEM = "item_e11ab69c744949eca0f3f5097b23d204_"


@pytest.fixture(scope="module")
def replayed():
    worlds: list[WorldModel] = []
    real = WorldModel.update

    def update(self, *a, **k):
        if not worlds:
            worlds.append(self)
        return real(self, *a, **k)

    mp = pytest.MonkeyPatch()
    mp.setattr(WorldModel, "update", update)
    try:
        rr = replay_run(RUN, CONFIG)
    finally:
        mp.undo()
    return rr, worlds[0]


def _facts(world: WorldModel, predicate: str) -> dict[str, str]:
    out = {}
    for f in world.state.facts.values():
        if f.predicate == predicate:
            scene, hid = f.subject.split("/", 1)
            out[world.state.scenes[scene].boxes[hid].label] = f.value
    return out


def test_the_door_lock_wants_three_more_keys(replayed):
    _, w = replayed
    (lock,) = w.multi_locks()
    assert lock.needed == 4 and lock.used == [ITEM + "0001"]            # the figured key, step 15
    assert list(w.keys_wanted().values()) == [3]
    assert _facts(w, "needs_keys") == {"metal lock plate": "4"}


def test_replies_mark_what_is_locked(replayed):
    _, w = replayed
    assert _facts(w, "needs") == {"wooden cabinet door": "a key", "wooden shelf": "another item"}


def test_failed_uses_open_nothing(replayed):
    """Steps 29 / 42: refused ("unlikely to be of any use", "Some other item is needed."); step 76: silent,
    the item stayed. None of them is a known opening."""
    _, w = replayed
    known = [f for f in w.state.facts.values() if f.predicate == "opens_with" and f.status == FactStatus.KNOWN_TRUE]
    assert known and not any(f.evidence.startswith(("step 29:", "step 42:", "step 76:")) for f in known)
    assert "wooden shelf" not in _facts(w, "opens_with")


def test_the_late_key_is_not_named_back(replayed):
    _, w = replayed
    # The pick-up box perception saw before the tap that brought it ("key with balls") names it now (Attempt.popup);
    # before that, the collectible tapped at step 48 ("key"). Never "back", the tap it arrived with.
    assert w.item_label(ITEM + "0004") == "key with balls"


def test_explore_does_not_go_back_to_a_shelf_that_only_made_a_remark(replayed):
    rr, _ = replayed
    step72 = next(s for s in rr.steps if s.step == 72)
    assert step72.phone_label == "wooden shelf" and step72.proposal_label == "wooden door"
