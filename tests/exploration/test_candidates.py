"""candidate_pairs: ranked (item, target) pairs over every discovered scene (issue #53)."""

from __future__ import annotations

import pytest
from explore_helpers import box_for, hs, see, tap

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.exploration.candidates import (
    DEFAULT_AFFINITY,
    GENERIC_AFFINITY,
    WORLD01_AFFINITY,
    Candidate,
    affinity_match,
    affinity_table,
    candidate_options,
    candidate_pairs,
    has_phrase,
    tokens,
)
from tricky_doors.memory.world_model import WorldModel


def see_inv(w: WorldModel, scene: str, *spots: Hotspot, items=(), step: int = 0) -> None:
    w.update(observation=Observation(
        step=step, scene_id=scene, hotspots=list(spots),
        inventory=[InventoryItem(id=i, xy=(0, 0)) for i in items],
    ))


def locked(id_, kind="unknown", label=None):
    return Hotspot(id=id_, bbox=box_for(id_), kind=kind, label=label, state="locked")


def _chain() -> WorldModel:
    """hall -(to_mid)-> mid -(to_far)-> far (back controls untried); we stand in far holding a key.

    hall: exit_door (locked) + statue (tapped, no effect). mid: crate (tapped, no effect).
    far: drawer (tapped, no effect) + plant (never tapped).
    """
    w = WorldModel()
    see(w, "hall", hs("to_mid", "door"), locked("exit_door", "door"), hs("statue"))
    tap(w, 1, "statue", "hall")
    tap(w, 2, "to_mid", "hall", after="mid")
    see(w, "mid", hs("to_far", "door"), hs("crate"), hs("back", "ui"), step=2)
    tap(w, 3, "crate", "mid")
    tap(w, 4, "to_far", "mid", after="far")
    see(w, "far", hs("drawer"), hs("plant"), hs("back", "ui"), step=4)
    tap(w, 5, "drawer", "far")
    see_inv(w, "far", hs("drawer"), hs("plant"), hs("back", "ui"), items=["key"], step=5)
    return w


# ---------------------------------------------------------------- token matching
def test_tokens_split_on_space_underscore_dash():
    assert tokens("Bent_pry-tool  Box") == ["bent", "pry", "tool", "box"]


def test_phrase_needs_whole_consecutive_tokens():
    assert has_phrase(tokens("living fuse_panel cover"), "fuse panel")
    assert not has_phrase(tokens("panel fuse"), "fuse panel")      # order matters
    assert not has_phrase(tokens("clock"), "lock")                 # no substrings
    assert not has_phrase(tokens("anything"), "")


def test_clock_does_not_match_key():
    assert affinity_match("key", hs("clock"), DEFAULT_AFFINITY) is None


def test_exit_door_id_and_door_label_match_key():
    assert affinity_match("key", hs("exit_door"), DEFAULT_AFFINITY) == ("key", "door")
    assert affinity_match("key", hs("hotspot_3fa2", label="door"), DEFAULT_AFFINITY) == ("key", "door")


def test_bent_pry_tool_matches_pry_tool():
    assert affinity_match("bent_pry_tool", hs("window_sash"), DEFAULT_AFFINITY) == ("pry tool", "window")


def test_multi_word_target_and_world01_names():
    assert affinity_match("fuse", hs("wall_panel", label="fuse panel"), DEFAULT_AFFINITY) is not None
    assert affinity_match("colored_chips", hs("chip_board"), DEFAULT_AFFINITY) == ("chips", "chip board")
    assert affinity_match("match", hs("fireplace"), DEFAULT_AFFINITY) == ("match", "fireplace")


def test_unknown_kind_matches_through_label_and_kind():
    assert affinity_match("key", hs("hotspot_1", kind="unknown", label="padlock"), DEFAULT_AFFINITY)
    assert affinity_match("key", hs("hotspot_1", kind="door"), DEFAULT_AFFINITY)


# ---------------------------------------------------------------- scoring
def test_candidate_fields_and_score_breakdown():
    c = candidate_pairs(_chain())[0]
    assert isinstance(c, Candidate)
    assert (c.item, c.scene_id, c.target_id, c.distance) == ("key", "hall", "exit_door", 2)
    # never tapped 0.3 + locked 0.5 + affinity 1.0 - 2 hops * 0.25
    assert c.score == 1.3
    assert "locked" in c.reason and "key~door" in c.reason and "distance 2" in c.reason


def test_unrelated_target_elsewhere_is_not_a_candidate():
    """crate (mid) and statue (hall) were tapped with no effect, but do not fit a key."""
    targets = {(c.scene_id, c.target_id) for c in candidate_pairs(_chain())}
    assert ("mid", "crate") not in targets and ("hall", "statue") not in targets
    assert ("far", "drawer") in targets            # here, no fit needed


def test_far_unrelated_object_not_chosen_while_new_scene_has_untried_hotspots():
    """New room just entered: its hotspots are untried; a far unrelated 'no effect' object stays out."""
    w = WorldModel()
    see(w, "hall", hs("to_room", "door"), hs("vase"))
    tap(w, 1, "vase", "hall")                       # looks locked (pair_score 1.0) but does not fit a rope
    tap(w, 2, "to_room", "hall", after="room")
    see_inv(w, "room", hs("shelf"), hs("box"), hs("back", "ui"), items=["rope"], step=2)
    assert candidate_pairs(w) == []                 # untried here (0.3) < min_score; vase is far + unrelated
    from tricky_doors.contracts.goals import Goal, GoalKind
    from tricky_doors.strategy.investigate_skill import InvestigateSkill
    assert not InvestigateSkill().can_run(w, Goal(kind=GoalKind.EXPLORE))


def test_far_target_with_affinity_or_locked_is_kept():
    w = WorldModel()
    see(w, "hall", hs("to_room", "door"), hs("aquarium"), locked("chest"))
    tap(w, 1, "to_room", "hall", after="room")
    see_inv(w, "room", hs("shelf"), hs("back", "ui"), items=["rope"], step=1)
    got = {c.target_id: c for c in candidate_pairs(w, options={"level_affinity": True})}
    assert set(got) == {"aquarium", "chest"}        # aquarium fits rope (World 01 pair); chest is locked
    assert got["aquarium"].score > got["chest"].score


def test_affinity_absent_stays_neutral_here():
    w = WorldModel()
    see(w, "room", hs("statue"))
    tap(w, 1, "statue", "room")
    see_inv(w, "room", hs("statue"), items=["key"], step=1)
    (c,) = candidate_pairs(w)                       # no evidence (#139): weak, offered as a last resort
    assert c.score == 0.2 and "affinity" not in c.reason and "last resort" in c.reason


def test_distance_penalty_prefers_near_target():
    w = WorldModel()
    see(w, "a", hs("to_b", "door"), hs("safe_a", label="safe"))
    tap(w, 1, "to_b", "a", after="b")
    see_inv(w, "b", hs("safe_b", label="safe"), hs("back", "ui"), items=["key"], step=1)
    cands = candidate_pairs(w)
    assert [c.target_id for c in cands] == ["safe_b", "safe_a"]
    assert cands[0].score - cands[1].score == 0.25


def test_blocked_back_and_ui_never_candidates():
    w = WorldModel()
    spots = (locked("hint_door", "door"), locked("shop_safe"), hs("back", "door"), locked("menu_lock", "ui"),
             locked("settings", "ui"))
    see(w, "room", *spots)
    see_inv(w, "room", *spots, items=["key"], step=1)
    assert candidate_pairs(w) == []


def test_already_used_target_dropped():
    """pair_score 0: the target already gave something or was opened."""
    w = WorldModel()
    see(w, "room", hs("drawer"), locked("door", "door"))
    tap(w, 1, "drawer", "room", gained=["key"])
    see_inv(w, "room", hs("drawer"), locked("door", "door"), items=["key"], step=1)
    assert [c.target_id for c in candidate_pairs(w)] == ["door"]


def test_retry_rule_respected():
    w = WorldModel()
    see_inv(w, "room", locked("door", "door"), items=["key"])
    assert candidate_pairs(w)
    tap(w, 1, "door", "room", item="key")           # failed, same context
    assert candidate_pairs(w) == []


def test_unreachable_scene_skipped():
    w = WorldModel()
    see(w, "island", locked("exit_door", "door"))   # no known path from here
    see_inv(w, "room", hs("shelf"), items=["key"], step=1)
    assert candidate_pairs(w) == []


def test_limit_and_options():
    w = WorldModel()
    see_inv(w, "room", *(locked(f"door_{i}", "door") for i in range(5)), items=["key"])
    assert len(candidate_pairs(w, limit=3)) == 3
    assert candidate_pairs(w, options={"affinity": {}})[0].score == 0.8     # 0.3 + locked 0.5
    assert candidate_pairs(w, options={"min_score": 5.0}) == []


def test_ranking_is_deterministic():
    w = _chain()
    assert candidate_pairs(w) == candidate_pairs(w)


# ---------------------------------------------------------------- generic / level-specific split
def _room_with(item: str, *spots: Hotspot) -> WorldModel:
    w = WorldModel()
    see_inv(w, "room", *spots, items=[item])
    return w


def test_level_affinity_on_merges_both_parts():
    assert set(DEFAULT_AFFINITY) == set(GENERIC_AFFINITY) | set(WORLD01_AFFINITY)
    assert DEFAULT_AFFINITY["match"][:3] == GENERIC_AFFINITY["match"]           # generic targets first
    assert set(DEFAULT_AFFINITY["match"]) == set(GENERIC_AFFINITY["match"]) | set(WORLD01_AFFINITY["match"])
    assert affinity_table(candidate_options({"level_affinity": True})) == DEFAULT_AFFINITY


def test_code_default_is_generic_only():
    """Callers without options (goal manager, classify) never see World 01 pairs."""
    assert candidate_options()["level_affinity"] is False
    assert affinity_table(candidate_options()) == GENERIC_AFFINITY


def test_no_options_finds_no_world01_pair():
    assert candidate_pairs(_room_with("magnet", hs("aquarium"))) == []
    (key,) = candidate_pairs(_room_with("key", hs("exit_door", "door")))
    assert "affinity key~door" in key.reason


def test_level_affinity_off_keeps_generic_only():
    opts = candidate_options({"level_affinity": False})
    assert affinity_table(opts) == GENERIC_AFFINITY
    assert "magnet" not in affinity_table(opts)


@pytest.mark.parametrize(("level", "want_magnet"), [(True, True), (False, False)])
def test_level_affinity_switches_world01_pairs(level, want_magnet):
    opts = {"level_affinity": level}
    magnet = candidate_pairs(_room_with("magnet", hs("aquarium")), options=opts)
    assert bool(magnet and "affinity magnet~aquarium" in magnet[0].reason) is want_magnet
    (key,) = candidate_pairs(_room_with("key", hs("exit_door", "door")), options=opts)
    assert "affinity key~door" in key.reason                    # generic pair either way


def test_level_affinity_off_drops_world01_target_words_of_generic_items():
    """match~grate is World 01 only; match~fireplace stays generic."""
    grate = Hotspot(id="grate", bbox=box_for("grate"))
    assert candidate_pairs(_room_with("match", grate), options={"level_affinity": False}) == []
    assert candidate_pairs(_room_with("match", grate), options={"level_affinity": True})
    (c,) = candidate_pairs(_room_with("match", hs("fireplace")), options={"level_affinity": False})
    assert "affinity match~fireplace" in c.reason


def test_screwdriver_does_not_fit_keypad_panel():
    """M1 labels keypads "puzzle panel"; the screwdriver must not be sent there."""
    assert affinity_match("screwdriver", hs("hotspot_1", label="puzzle panel"), DEFAULT_AFFINITY) is None
    assert affinity_match("screwdriver", hs("vent_cover"), DEFAULT_AFFINITY) == ("screwdriver", "cover")


def test_investigate_config_reaches_the_ranking(cfg_path):
    from tricky_doors.app.build import build
    from tricky_doors.core.config import load_config
    assert load_config(cfg_path()).skills["investigate"]["level_affinity"] is True
    cfg = load_config(cfg_path(), {"skills": {"investigate": {"level_affinity": False}}})
    skill = build(cfg).skills["investigate"]
    assert affinity_table(skill.opts) == GENERIC_AFFINITY


def test_phone_items_are_matched_by_the_name_of_what_was_picked_up():
    """18 Dec phone runs: items have hash ids, so "key" never matched "lock". The object the item came from
    names it: a "broomstick" fits a "spider web", a "key with monograms" fits the "metal lock" two rooms away."""
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.feedback import Feedback
    from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
    from tricky_doors.exploration.candidates import candidate_pairs
    from tricky_doors.memory.world_model import WorldModel

    w = WorldModel()
    broom = Hotspot(id="hs_broom", bbox=(2059, 361, 2213, 949), label="broomstick")
    web = Hotspot(id="hs_web", bbox=(1577, 3, 1717, 271), label="spider web")
    vase = Hotspot(id="hs_vase", bbox=(600, 300, 700, 500), label="vase")
    w.update(observation=Observation(step=0, scene_id="room", hotspots=[broom, web, vase]))
    w.update(feedback=Feedback(step=1, action=Action(kind=ActionKind.TAP, target="hs_broom"), scene_before="room",
                               scene_after="room", changed=True, gained_items=["item_ab12_0003"]),
             observation=Observation(step=1, scene_id="room", hotspots=[web, vase],
                                     inventory=[InventoryItem(id="item_ab12_0003", xy=(751, 993))]))
    assert w.item_label("item_ab12_0003") == "broomstick"
    best = candidate_pairs(w)[0]
    assert (best.item, best.target_id) == ("item_ab12_0003", "hs_web") and "affinity broomstick~web" in best.reason


def test_an_object_the_game_called_useless_is_never_an_item_target():
    """18 Dec: "I don't think I'll need this container." and items were still tried on it."""
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.feedback import Feedback
    from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
    from tricky_doors.exploration.candidates import candidate_pairs
    from tricky_doors.memory.world_model import WorldModel

    key = Hotspot(id="hs_key", bbox=(893, 716, 988, 829), label="key with balls")
    box = Hotspot(id="hs_box", bbox=(1797, 275, 1950, 497), label="lock box")
    pad = Hotspot(id="hs_pad", bbox=(1252, 10, 1428, 175), label="padlock")
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="room", hotspots=[key, box, pad]))
    w.update(feedback=Feedback(step=1, action=Action(kind=ActionKind.TAP, target="hs_key"), scene_before="room",
                               scene_after="room", changed=True, gained_items=["item_k"]),
             observation=Observation(step=1, scene_id="room", hotspots=[box, pad],
                                     inventory=[InventoryItem(id="item_k", xy=(751, 993))]))
    assert {c.target_id for c in candidate_pairs(w)} == {"hs_box", "hs_pad"}
    said = "I don\u2019t think I\u2019ll need this container."
    w.update(feedback=Feedback(step=2, action=Action(kind=ActionKind.TAP, target="hs_box"), scene_before="room",
                               scene_after="room", changed=False, message=said),
             observation=Observation(step=2, scene_id="room", hotspots=[box, pad],
                                     inventory=[InventoryItem(id="item_k", xy=(751, 993))]))
    assert {c.target_id for c in candidate_pairs(w)} == {"hs_pad"}


def test_a_reply_to_an_item_use_does_not_make_the_object_useless():
    """21 Dec run 012513: "This item is unlikely to be of any use..." after the key on the floor; the floor still
    needed "some other item". Only a plain tap's reply says the object itself is useless."""
    from tricky_doors.contracts.actions import Action, ActionKind
    from tricky_doors.contracts.feedback import Feedback
    from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
    from tricky_doors.exploration.candidates import candidate_options, useless
    from tricky_doors.memory.world_model import WorldModel

    floor = Hotspot(id="hs_floor", bbox=(600, 700, 1500, 880), label="trapdoor")
    inv = [InventoryItem(id="item_k", xy=(751, 993)), InventoryItem(id="item_s", xy=(892, 993))]
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="room", hotspots=[floor], inventory=inv))
    w.update(feedback=Feedback(step=1, action=Action(kind=ActionKind.USE_ITEM, item="item_k", target="hs_floor"),
                               scene_before="room", scene_after="room", changed=True,
                               message="This item is unlikely to be of any use in this situation."),
             observation=Observation(step=1, scene_id="room", hotspots=[floor], inventory=inv))
    assert not useless(w, "room", floor, candidate_options())
