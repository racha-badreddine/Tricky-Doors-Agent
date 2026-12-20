"""Real frames of run 190208 (``live_phone_b2-20261220-190208``, issue #139)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pytest

from tricky_doors.contracts.feedback import Feedback
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.scoring import explore_options, pickup_retry_index
from tricky_doors.memory.rules import inside
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.replay import _phone_action, load_observation, read_rows, replay_run

RUN = Path(__file__).parents[1] / "fixtures" / "real_runs" / "live_phone_b2-20261220-190208"
CONFIGS = Path(__file__).parents[2] / "configs"


@lru_cache(maxsize=1)
def phone_uses() -> dict[int, tuple[str, bool]]:
    """step -> (target label, is the pair the phone used still offered?) for every item use of the run."""
    w = WorldModel()
    w.start_episode()
    w.update(observation=load_observation(RUN, "obs_0000"))
    out = {}
    for row in read_rows(RUN):
        action = _phone_action(row)
        if action.item:
            label = next((h.label for h in w.hotspots() if h.id == action.target), None)
            out[row["step"]] = label, any(
                (c.item, c.target_id, c.scene_id) == (action.item, action.target, w.scene_id)
                for c in candidate_pairs(w, limit=1000))
        w.update(observation=load_observation(RUN, row["obs_after"]),
                 feedback=Feedback.model_validate({**row["feedback"], "action": action}))
    phone_uses.world = w
    return out


@pytest.mark.parametrize("config", ["default", "live_phone_b2"])
def test_the_keyholes_are_not_tapped_again(config):
    """Steps 27-38: four "key" boxes on the lock, three taps each."""
    steps = {s.step: s for s in replay_run(RUN, CONFIGS / f"{config}.yaml").steps}
    assert [steps[i].phone_label for i in range(27, 39)] == ["key"] * 12
    assert not [i for i in range(27, 40) if steps[i].rationale.startswith("retry pickup")]


def test_items_are_no_longer_offered_for_decor():
    uses = phone_uses()
    offered = [step for step, (_, still) in uses.items() if still]
    assert len(uses) == 28 and len(offered) <= 10                        # 26 before #139
    assert not {"wooden stool", "stained glass window", "golden mask", "wooden bench", "metal cup",
                "metal pitcher"} & {uses[i][0] for i in offered}
    assert {11, 26, 129} <= set(offered)                                 # keys on the doors and the safe stay


def test_the_pot_stays_a_target_because_the_game_asked_for_another_item():
    """Step 138: "Some other item is needed." is evidence, so steps 139-142 are still offered."""
    assert all(phone_uses()[i] == ("metal pot", True) for i in (139, 140, 141, 142))


def test_the_keyholes_lie_on_the_lock_and_got_no_new_reply():
    """Steps 28-38: no new reply (the strip still showed step 27's), so the lock box rule has to stop the retries."""
    phone_uses()
    w = phone_uses.world
    taps = [a for a in w.state.attempts if 28 <= a.step <= 38]
    assert len(taps) == 11 and not any(a.message for a in taps)
    spots = load_observation(RUN, "obs_0026").hotspots
    plate = next(h for h in spots if h.label == "metal lock plate")
    keys = [h for h in spots if h.label == "key"]
    assert len(keys) == 6 and all(inside(h.center, plate.bbox) for h in keys)


def test_the_visit_cap_alone_also_limits_the_retries():
    """Without the lock words: the phone made two retries in steps 29 and 30; from then on none is pending."""
    opts = explore_options({"pickup_retry_lock_words": []})
    w = WorldModel()
    w.start_episode()
    w.update(observation=load_observation(RUN, "obs_0000"))
    pending = {}
    for row in read_rows(RUN)[:38]:
        pending[row["step"]] = any(pickup_retry_index(w, w.scene_id, h, opts) is not None for h in w.hotspots())
        w.update(observation=load_observation(RUN, row["obs_after"]),
                 feedback=Feedback.model_validate({**row["feedback"], "action": _phone_action(row)}))
    assert pending[29] and pending[30] and not any(pending[i] for i in range(31, 39))


def test_the_gem_is_offered_for_the_chest_that_opens_the_board():
    """Perception listed only HUD controls on the board, so the gem goes to its entrance."""
    phone_uses()
    w = phone_uses.world
    best = [c for c in candidate_pairs(w, limit=1000) if w.item_label(c.item) == "colorful gemstone" and c.fits]
    assert best and best[0].scene_id.endswith("_0002")
    target = next(h for h in w.hotspots(best[0].scene_id) if h.id == best[0].target_id)
    assert target.label == "wooden chest"
