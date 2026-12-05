"""hotspot_score components: kind prior, label bonus, novelty, attempts, leaving, ui."""

from __future__ import annotations

from explore_helpers import hs, see, tap

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.scoring import (
    DEFAULTS,
    explore_options,
    hotspot_score,
    is_novel,
    retry_once,
    untried,
)
from tricky_doors.memory.world_model import WorldModel

GOAL = Goal(kind=GoalKind.EXPLORE)


def score(w, h, **opts):
    return hotspot_score(w, h, opts or None, "room")


def test_unknown_kind_is_neutral_and_known_kinds_add():
    w = WorldModel()
    see(w, "room")
    assert score(w, hs("a")) == 0.0
    assert score(w, hs("a", "container")) > score(w, hs("a", "door")) > score(w, hs("a"))
    assert score(w, hs("a", "weird_kind")) == 0.0


def test_label_bonus_for_containers_uses_label_then_id():
    w = WorldModel()
    see(w, "room")
    assert score(w, hs("hotspot_1", label="cabinet")) > score(w, hs("hotspot_2", label="painting"))
    assert score(w, hs("shoe_box")) > score(w, hs("painting"))      # sim ids carry the name
    assert score(w, hs("hotspot_3", label="small chest")) == DEFAULTS["label_bonus"]["chest"]


def test_ui_is_lowest_except_back():
    w = WorldModel()
    see(w, "room")
    ui, back, obj = hs("settings", "ui"), hs("back", "ui"), hs("painting")
    assert score(w, ui) < score(w, obj)
    assert score(w, back) > score(w, ui)


def test_attempt_penalty_per_tap():
    w = WorldModel()
    see(w, "room", hs("a"), hs("b"))
    tap(w, 1, "a", "room")
    once = score(w, hs("a"))
    tap(w, 2, "a", "room")
    assert score(w, hs("a")) == once - DEFAULTS["attempt_penalty"] < score(w, hs("b"))


def test_novelty_for_hotspot_revealed_inside_changed_one():
    w = WorldModel()
    drawer = hs("drawer", bbox=(100, 100, 500, 500))
    key = hs("hotspot_k", bbox=(200, 200, 300, 300))
    far = hs("vase", bbox=(600, 600, 700, 700))
    see(w, "room", drawer, far)
    tap(w, 1, "drawer", "room", changed=True)
    see(w, "room", drawer, far, key, step=1)
    assert is_novel(w, "room", key) and not is_novel(w, "room", far)
    assert score(w, key) - score(w, far) == DEFAULTS["novelty_bonus"]
    assert ExploreSkill().propose(w, GOAL).actions[0].target == "hotspot_k"


def test_no_novelty_when_container_did_not_change():
    w = WorldModel()
    drawer, key = hs("drawer", bbox=(100, 100, 500, 500)), hs("k", bbox=(200, 200, 300, 300))
    see(w, "room", drawer, key)
    tap(w, 1, "drawer", "room")
    assert not is_novel(w, "room", key)


def test_leave_penalty_while_room_not_fully_explored():
    w = WorldModel()
    back, painting = hs("hotspot_b", "ui", "back"), hs("painting")
    see(w, "room", back, painting)
    with_untried = score(w, back)
    tap(w, 1, "painting", "room")
    assert score(w, back) - with_untried == DEFAULTS["leave_penalty"]
    # explore picks the painting first even though back has a higher kind prior
    w2 = WorldModel()
    see(w2, "room", back, painting)
    assert ExploreSkill().propose(w2, GOAL).actions[0].target == "painting"


def test_known_scene_change_is_penalised_but_untried_door_is_not():
    w = WorldModel()
    see(w, "hall", hs("to_study", "door"), hs("vase"), hs("exit", "door"))
    assert hotspot_score(w, hs("exit", "door")) == DEFAULTS["kind_prior"]["door"]
    tap(w, 1, "to_study", "hall", after="study")
    see(w, "hall", hs("to_study", "door"), hs("vase"), hs("exit", "door"), step=2)
    expected = DEFAULTS["kind_prior"]["door"] - DEFAULTS["attempt_penalty"] - DEFAULTS["leave_penalty"]
    assert hotspot_score(w, hs("to_study", "door")) == expected


def test_weights_come_from_skill_options():
    w = WorldModel()
    see(w, "room", hs("hotspot_1", label="cabinet"), hs("hotspot_2", label="statue"))
    assert ExploreSkill().propose(w, GOAL).actions[0].target == "hotspot_1"
    skill = ExploreSkill(label_bonus={"cabinet": 0.0, "statue": 2.0})
    assert skill.opts["label_bonus"]["drawer"] == DEFAULTS["label_bonus"]["drawer"]   # merged, not replaced
    assert skill.propose(w, GOAL).actions[0].target == "hotspot_2"
    assert explore_options({"novelty_bonus": 5})["novelty_bonus"] == 5


def test_changed_hotspot_counts_as_untried_once_more():
    w = WorldModel()
    see(w, "room", hs("drawer"), hs("vase"))
    tap(w, 1, "drawer", "room", changed=True)
    assert retry_once(w, "room", hs("drawer"))
    assert {h.id for h in untried(w, "room", DEFAULTS)} == {"drawer", "vase"}
    # fresh hotspots still go first (attempt penalty)
    assert ExploreSkill().propose(w, GOAL).actions[0].target == "vase"
    tap(w, 2, "drawer", "room", changed=True)            # toggled again: no third try
    assert {h.id for h in untried(w, "room", DEFAULTS)} == {"vase"}


def test_retry_rule_outcomes():
    w = WorldModel()
    see(w, "room", hs("a"), hs("b"), hs("c"))
    tap(w, 1, "a", "room")                                # no_change
    tap(w, 2, "b", "room", gained=["key"])                # gained, not "changed"
    tap(w, 3, "c", "room")
    tap(w, 4, "c", "room", item="key", changed=True)      # opened with an item -> tap it again
    assert [retry_once(w, "room", hs(x)) for x in "abc"] == [False, False, True]
    assert {h.id for h in untried(w, "room", {**DEFAULTS, "retry_changed_once": False})} == set()
