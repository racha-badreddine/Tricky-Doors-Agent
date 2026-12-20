"""A pickup tapped without effect is tapped again off the box centre (issue #114, 18 Dec phone run).

On the phone a key in the fireplace close-up was tapped at the centre of its box, nothing happened and the
agent left. ``pickup_retries`` more taps at ``pickup_offsets`` inside the box follow; the tried-places count
of the world (M2) says "tried" after the first one, so the exploration side must not trust it.
"""

from __future__ import annotations

import pytest
from explore_helpers import hs, see

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.scoring import (
    explore_options,
    hotspot_score,
    pickup_retry_index,
    pickup_retry_point,
    untried,
)
from tricky_doors.exploration.unproductive import leave_target, unproductive_taps
from tricky_doors.memory.world_model import WorldModel

GOAL = Goal(kind=GoalKind.EXPLORE)
KEY = (1000, 300, 1400, 600)                       # centre (1200, 450), 400 x 300
BACK = (30, 30, 170, 150)


def room(opts=None, labels=("key", "poker", "ash")):
    w = WorldModel()
    spots = [hs("key", label=labels[0], bbox=KEY), hs("poker", label=labels[1], bbox=(200, 200, 700, 500)),
             hs("ash", label=labels[2], bbox=(200, 600, 900, 850)), hs("back", kind="ui", label="back", bbox=BACK)]
    see(w, "closeup", *spots)
    return w, spots


def tap_xy(w, step, target, xy, **kw):
    kw.setdefault("changed", False)
    w.update(feedback=Feedback(step=step, action=Action(kind=ActionKind.TAP, target=target, xy=xy),
                               scene_before="closeup", scene_after="closeup", **kw))


def idx(w, spots, **over):
    opts = explore_options(over or None)
    return pickup_retry_index(w, "closeup", spots[0], opts)


def test_retry_points_are_off_centre_and_inside_the_box():
    opts = explore_options()
    p0, p1 = pickup_retry_point(KEY, 0, opts), pickup_retry_point(KEY, 1, opts)
    assert p0 == (1100, 375) and p1 == (1300, 525)
    for x, y in (p0, p1):
        assert KEY[0] < x < KEY[2] and KEY[1] < y < KEY[3]
    assert pickup_retry_point(KEY, 2, opts) == p0                    # wraps around
    far = explore_options({"pickup_offsets": [[9, -9]]})
    assert pickup_retry_point(KEY, 0, far) == (1200 + round(0.45 * 400), 450 - round(0.45 * 300))   # clamped


def test_a_pickup_without_effect_is_untried_until_its_retries_are_used():
    w, spots = room()
    opts = explore_options()
    assert idx(w, spots) is None                                       # never tapped: a plain first tap
    tap_xy(w, 1, "key", (1200, 450))
    assert idx(w, spots) == 0 and "key" in {h.id for h in untried(w, "closeup", opts)}
    tap_xy(w, 2, "key", (1100, 375))
    assert idx(w, spots) == 1 and "key" in {h.id for h in untried(w, "closeup", opts)}
    tap_xy(w, 3, "key", (1300, 525))
    assert idx(w, spots) is None and "key" not in {h.id for h in untried(w, "closeup", opts)}


def test_explore_taps_the_target_with_the_retry_point():
    w, _ = room()
    tap_xy(w, 1, "key", (1200, 450))
    a = ExploreSkill().propose(w, GOAL).actions[0]
    assert (a.kind, a.target, a.xy) == (ActionKind.TAP, "key", (1100, 375))
    tap_xy(w, 2, "key", a.xy)
    b = ExploreSkill().propose(w, GOAL).actions[0]
    assert (b.target, b.xy) == ("key", (1300, 525))
    tap_xy(w, 3, "key", b.xy)
    assert ExploreSkill().propose(w, GOAL).actions[0].target != "key"      # retries are used up


def test_first_tap_has_no_xy():
    w, _ = room()
    a = ExploreSkill().propose(w, GOAL).actions[0]
    assert a.target == "key" and a.xy is None                          # the executor taps the centre


@pytest.mark.parametrize("retries,offsets", [(0, [[-0.25, -0.25]]), (2, [])])
def test_retries_can_be_switched_off(retries, offsets):
    w, spots = room()
    tap_xy(w, 1, "key", (1200, 450))
    assert idx(w, spots, pickup_retries=retries, pickup_offsets=offsets) is None


def test_only_pickups_are_retried():
    w, spots = room(labels=("broom", "poker", "ash"))
    tap_xy(w, 1, "key", (1200, 450))
    assert idx(w, spots) is None


def test_a_tap_that_did_something_is_not_retried():
    for kw in ({"changed": True}, {"message": "locked"}):
        w, spots = room()
        tap_xy(w, 1, "key", (1200, 450), **kw)
        assert idx(w, spots) is None, kw


def test_retry_keeps_its_rank():
    w, spots = room()
    before = hotspot_score(w, spots[0], None, "closeup")
    tap_xy(w, 1, "key", (1200, 450))
    assert hotspot_score(w, spots[0], None, "closeup") == before
    tap_xy(w, 2, "key", (1100, 375))
    tap_xy(w, 3, "key", (1300, 525))
    assert hotspot_score(w, spots[0], None, "closeup") < before


def test_leave_rule_waits_for_the_retries_but_they_do_not_use_the_budget():
    opts = explore_options({"unproductive_taps": 3, "unproductive_grace": 0})
    w, _ = room()
    tap_xy(w, 1, "poker", (450, 350))
    tap_xy(w, 2, "ash", (550, 725))
    tap_xy(w, 3, "key", (1200, 450))
    assert unproductive_taps(w, "closeup", opts) == 3
    assert leave_target(w, opts) is None                               # a retry is pending
    tap_xy(w, 4, "key", (1100, 375))
    assert unproductive_taps(w, "closeup", opts) == 3                  # the retry is not counted again
    assert leave_target(w, opts) is None
    tap_xy(w, 5, "key", (1300, 525))
    assert unproductive_taps(w, "closeup", opts) == 3
    assert leave_target(w, opts).id == "back"                          # all done: leave


def test_non_pickup_repeats_still_count():
    opts = explore_options({"unproductive_taps": 3, "unproductive_grace": 0})
    w, _ = room()
    for step, xy in enumerate([(450, 350), (460, 360), (470, 370)], 1):
        tap_xy(w, step, "poker", xy)
    assert unproductive_taps(w, "closeup", opts) == 3


# ---------------------------------------------------------------- locks, replies and the visit cap (issue #139)
KEYS = [hs(f"k{i}", label="key", bbox=(800 + 200 * i, 250, 900 + 200 * i, 400)) for i in range(4)]
PLATE = (700, 150, 1600, 750)
BACK_SPOT = hs("back", kind="ui", label="back", bbox=BACK)


def closeup(*extra):
    w = WorldModel()
    see(w, "closeup", *KEYS, *extra, BACK_SPOT)
    return w


def centre_tap(w, step, h, **kw):
    tap_xy(w, step, h.id, h.center, **kw)


def pending(w, **over):
    opts = explore_options(over or None)
    return [h.id for h in w.hotspots("closeup") if pickup_retry_index(w, "closeup", h, opts) is not None]


def test_a_reply_to_an_item_use_also_stops_the_retries():
    """Any answer about the object proves that taps arrive there, not only one to a plain tap."""
    w = closeup()
    centre_tap(w, 1, KEYS[0])
    assert pending(w) == ["k0"]
    w.update(feedback=Feedback(step=2, action=Action(kind=ActionKind.USE_ITEM, target="k0", item="rope"),
                               scene_before="closeup", scene_after="closeup", changed=False,
                               message="No, this item can't be used here..."))
    assert pending(w) == []


@pytest.mark.parametrize(("label", "retried"), [
    ("metal lock plate", False), ("four keyholes", False), ("padlock", False), ("keypad", False),
    ("wooden table", True), ("clock", True), (None, True),
])
def test_no_retry_inside_a_box_named_as_a_lock(label, retried):
    w = closeup(hs("plate", label=label, bbox=PLATE))
    centre_tap(w, 1, KEYS[0])
    assert pending(w) == (["k0"] if retried else [])
    assert pending(w, pickup_retry_lock_words=[]) == ["k0"]


def test_a_key_next_to_a_lock_is_still_retried():
    w = closeup(hs("lock", label="lock", bbox=(100, 500, 300, 700)))
    centre_tap(w, 1, KEYS[0])
    assert pending(w) == ["k0"]


def test_retries_are_capped_per_visit_over_all_pickups():
    w = closeup()
    centre_tap(w, 1, KEYS[0])
    centre_tap(w, 2, KEYS[1])
    assert pending(w) == ["k0", "k1"]                                  # first taps are not retries
    tap_xy(w, 3, "k0", (825, 290))
    assert pending(w) == ["k0", "k1"]
    tap_xy(w, 4, "k1", (1025, 290))
    assert pending(w) == []
    assert pending(w, pickup_retries_per_visit=3) == ["k0", "k1"]


def test_the_cap_counts_again_in_the_next_visit():
    w = closeup()
    for step, h in enumerate(KEYS[:2], 1):
        centre_tap(w, step, h)
        tap_xy(w, step + 2, h.id, (h.bbox[0] + 25, 290))
    assert pending(w) == []
    w.update(feedback=Feedback(step=5, action=Action(kind=ActionKind.TAP, target="back"), scene_before="closeup",
                               scene_after="room", changed=True))
    see(w, "room", hs("door"), step=5)
    w.update(feedback=Feedback(step=6, action=Action(kind=ActionKind.TAP, target="door"), scene_before="room",
                               scene_after="closeup", changed=True))
    see(w, "closeup", *KEYS, BACK_SPOT, step=6)
    assert pending(w) == ["k0", "k1"]


def test_retries_under_new_ids_count_for_the_cap():
    w = closeup()
    centre_tap(w, 1, KEYS[0])
    renamed = [h.model_copy(update={"id": f"new_{h.id}"}) for h in KEYS]
    see(w, "closeup", *renamed, BACK_SPOT, step=1)
    tap_xy(w, 2, "new_k0", (825, 290))
    assert pending(w) == ["new_k0"] and pending(w, pickup_retries_per_visit=1) == []


def test_a_reply_that_was_already_on_screen_is_no_answer():
    """Run 190208, steps 28-38: the strip still showed the reply to step 27. Text capture marks it stale, so the
    attempt has no message, and an event it cannot attribute does not count either."""
    from tricky_doors.contracts.text_feedback import ActionTextEvent, TextCapture
    w = closeup()
    old = "The lock has four keyholes for different keys."
    centre_tap(w, 1, KEYS[0], message=old)
    centre_tap(w, 2, KEYS[1], text_events=[ActionTextEvent(
        episode="e", step=2, action_kind="tap", target_id="k1", scene_before="closeup", scene_after="closeup",
        capture=TextCapture(text=old, confidence=0.9, bbox=(642, 23, 1728, 66), source="early", offset_s=1.0),
        attribution="uncertain", reason="pre_action_strip_unverified")])
    assert pending(w) == ["k1"]                                        # k0 was answered, k1 was not
