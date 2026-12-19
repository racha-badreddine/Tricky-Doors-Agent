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
