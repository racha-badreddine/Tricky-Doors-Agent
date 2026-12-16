"""pickup_bonus / decor_penalty: generic label words move pickups ahead of decor (exploration/scoring.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from explore_helpers import hs, see, tap
from test_box_size import HUD, h

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.core.config import load_config
from tricky_doors.exploration.explore_skill import ExploreSkill
from tricky_doors.exploration.scoring import (
    DEFAULTS,
    candidates,
    decor_penalty,
    explore_options,
    hotspot_score,
    pickup_bonus,
)
from tricky_doors.exploration.words import has_any_phrase
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.sim.simulator import SimDevice

GOAL = Goal(kind=GoalKind.EXPLORE)
OPTS = explore_options()


def score(w, spot, **opts):
    return hotspot_score(w, spot, opts or None, "room")


def test_small_key_is_chosen_before_decor_when_everything_is_unknown():
    w = WorldModel()
    spots = [hs("hotspot_1", label="broom"), hs("hotspot_2", label="leaves"), hs("hotspot_3", label="book"),
             hs("hotspot_4", label="small key")]
    see(w, "room", *spots)
    assert ExploreSkill().propose(w, GOAL).actions[0].target == "hotspot_4"
    assert score(w, spots[3]) == DEFAULTS["pickup_bonus"] > score(w, spots[0]) == 0.0


@pytest.mark.parametrize("label", ["small key", "golden_key", "Key", "brass-key", "key card", "keys"])
def test_whole_token_pickup_words_match(label):
    assert pickup_bonus(hs("hotspot_x", label=label), OPTS) == 0.5


@pytest.mark.parametrize("label", ["keyboard", "keypad", "monkey", "turkey", "notebook", "mapping", "toolbox", "cardboard"])
def test_look_alike_words_get_no_bonus(label):
    assert pickup_bonus(hs("hotspot_x", label=label), OPTS) == 0.0


def test_boxes_with_a_short_side_under_pickup_min_side_get_no_bonus():
    assert DEFAULTS["pickup_min_side"] == 30
    assert pickup_bonus(h("a", (100, 100, 120, 120), label="key"), OPTS) == 0.0               # 20 x 20
    assert pickup_bonus(h("a", (100, 100, 400, 129), label="key"), OPTS) == 0.0               # long but 29 thin
    assert pickup_bonus(h("a", (100, 100, 180, 220), label="key"), OPTS) == 0.5               # 80 x 120
    assert pickup_bonus(h("a", (100, 100, 130, 400), label="key"), OPTS) == 0.5               # 30 is enough
    opts = explore_options({"pickup_min_side": 0})
    assert pickup_bonus(h("a", (100, 100, 120, 120), label="key"), opts) == 0.5


def test_small_box_stays_a_candidate_only_the_bonus_is_missing():
    rivet = h("hotspot_r", (100, 100, 120, 120), label="key")
    w = WorldModel()
    see(w, "room", *HUD, rivet)
    assert rivet.id in {x.id for x in candidates(w, "room", OPTS)}
    assert score(w, rivet) == -DEFAULTS["tiny_box_penalty"]
    assert score(w, rivet, pickup_min_side=0) == 0.5 and score(w, rivet, pickup_min_side=0, tiny_box_penalty=0.9) == 0.5


# Perception labelled the rivets of a barrel "key" (live run colab_perception-20261215-164855, obs_0008).
RIVETS = [
    h("hotspot_r1", (935, 266, 950, 281), label="key"),
    h("hotspot_r2", (1330, 373, 1350, 393), label="key"),
    h("hotspot_r3", (907, 298, 930, 319), label="key"),
    h("hotspot_r4", (880, 351, 902, 372), label="key"),
    h("hotspot_r5", (884, 354, 899, 369), label="key"),
    h("hotspot_r6", (930, 263, 954, 285), label="key"),
    h("hotspot_r7", (700, 500, 707, 513), label="small key"),                      # 7 x 13
]


def test_rivets_labelled_key_do_not_get_ahead_of_a_normal_object():
    chest = h("hotspot_c", (1500, 500, 1800, 700), label="chest")                  # 300 x 200
    w = WorldModel()
    see(w, "room", *HUD, *RIVETS, chest)
    assert all(score(w, r) <= 0.0 for r in RIVETS)
    assert score(w, chest) > max(score(w, r) for r in RIVETS)
    assert ExploreSkill().propose(w, GOAL).actions[0].target == chest.id


# The same rivets as the live frame delivered them: kind "item" (obs_0008), plus the 913 x 301 barrel.
ITEM_RIVETS = [x.model_copy(update={"kind": "item"}) for x in RIVETS[:6]]
BARREL = h("hotspot_barrel", (600, 250, 1513, 551), label="wooden barrel")


def test_rivets_of_kind_item_do_not_beat_the_barrel():
    assert (BARREL.bbox[2] - BARREL.bbox[0], BARREL.bbox[3] - BARREL.bbox[1]) == (913, 301)
    w = WorldModel()
    see(w, "room", *HUD, *ITEM_RIVETS, BARREL)
    assert score(w, BARREL) == 0.0
    assert all(score(w, r) == -DEFAULTS["tiny_box_penalty"] for r in ITEM_RIVETS)         # no item prior, no bonus
    assert ExploreSkill().propose(w, GOAL).actions[0].target == BARREL.id
    unmerged = {**OPTS, "merge_duplicates": False}                                        # r1/r6, r4/r5 overlap
    assert all(r.id in {x.id for x in candidates(w, "room", unmerged)} for r in ITEM_RIVETS)  # still candidates


def test_the_barrel_is_tapped_before_any_rivet_and_rivets_stay_last_resort():
    w = WorldModel()
    see(w, "room", *HUD, *ITEM_RIVETS, BARREL)
    first = ExploreSkill().propose(w, GOAL).actions[0].target
    assert first == BARREL.id
    tap(w, 1, BARREL.id, "room")
    see(w, "room", *HUD, *ITEM_RIVETS, BARREL, step=2)
    assert ExploreSkill().propose(w, GOAL).actions[0].target in {r.id for r in ITEM_RIVETS}


def test_only_the_item_prior_is_dropped_for_tiny_boxes_other_kinds_keep_theirs():
    w = WorldModel()
    see(w, "room")
    tiny = (100, 100, 120, 120)
    pen = DEFAULTS["tiny_box_penalty"]
    assert score(w, h("a", tiny, "item")) == -pen
    assert score(w, h("a", tiny, "container")) == DEFAULTS["kind_prior"]["container"] - pen
    assert score(w, h("a", tiny, "door")) == DEFAULTS["kind_prior"]["door"] - pen
    assert score(w, h("a", tiny)) == -pen
    assert score(w, h("a", (100, 100, 180, 220), "item")) == DEFAULTS["kind_prior"]["item"]     # normal size: unchanged


def test_tiny_box_penalty_is_an_option_and_zero_pickup_min_side_turns_the_rule_off():
    w = WorldModel()
    see(w, "room")
    tiny = h("a", (100, 100, 120, 120), "item")
    assert score(w, tiny, tiny_box_penalty=0.0) == 0.0
    assert score(w, tiny, tiny_box_penalty=1.0) == -1.0
    assert score(w, tiny, pickup_min_side=0) == DEFAULTS["kind_prior"]["item"]


def test_the_back_control_is_never_treated_as_a_tiny_box():
    w = WorldModel()
    see(w, "room")
    back = h("back", (10, 10, 30, 30), "ui", "back")
    assert score(w, back) == DEFAULTS["kind_prior"]["door"]


def test_rivets_do_not_get_ahead_of_an_unlabelled_object_either():
    plain = h("hotspot_p", (1500, 500, 1800, 700), label="barrel")
    w = WorldModel()
    see(w, "room", *RIVETS[:6], plain)
    assert not any(pickup_bonus(r, OPTS) for r in RIVETS)
    assert score(w, plain) >= max(score(w, r) for r in RIVETS)


def test_a_real_sized_key_next_to_the_rivets_still_wins():
    key = h("hotspot_k", (1500, 500, 1580, 620), label="key")                       # 80 x 120
    w = WorldModel()
    see(w, "room", *HUD, *RIVETS, key)
    assert ExploreSkill().propose(w, GOAL).actions[0].target == key.id


def test_multi_word_phrase_matches_as_consecutive_tokens():
    opts = explore_options({"pickup_words": ["playing card"]})
    assert pickup_bonus(hs("a", label="old playing card"), opts) == 0.5
    assert pickup_bonus(hs("a", label="playing_card"), opts) == 0.5
    assert pickup_bonus(hs("a", label="card playing"), opts) == 0.0
    assert pickup_bonus(hs("a", label="card"), opts) == 0.0
    assert has_any_phrase("a b c", ["b c"]) and not has_any_phrase("a b c", ["a c"]) and not has_any_phrase(None, ["a"])


def test_label_is_used_and_id_only_when_there_is_no_label():
    assert pickup_bonus(hs("golden_key"), OPTS) == 0.5                       # sim ids carry the name
    assert pickup_bonus(hs("hotspot_5b20d3f8"), OPTS) == 0.0                 # opaque id: nothing to read
    assert pickup_bonus(hs("golden_key", label="vase"), OPTS) == 0.0         # the label wins over the id


def test_list_is_generic_and_has_no_world01_objects():
    words = set(DEFAULTS["pickup_words"])
    assert {"key", "coin", "note", "tool", "screwdriver", "fuse", "playing card", "keycard"} <= words
    assert "code" not in words
    world01 = {"magnet", "chess piece", "pry tool", "chip", "gloves", "bottle", "rope", "chair leg"}
    assert not (words & world01)


def test_bonus_sits_between_label_bonus_and_item_prior():
    assert max(DEFAULTS["label_bonus"].values()) < DEFAULTS["pickup_bonus"] < DEFAULTS["kind_prior"]["item"]


def test_known_kind_and_pickup_word_add_up():
    w = WorldModel()
    see(w, "room")
    assert score(w, hs("a", "item", "key")) == DEFAULTS["kind_prior"]["item"] + DEFAULTS["pickup_bonus"]


def test_tiny_box_with_a_pickup_word_stays_dropped():
    tiny = h("hotspot_t", (1200, 600, 1206, 613), "item", "small key")
    w = WorldModel()
    see(w, "room", *HUD, tiny, h("hotspot_b2", (300, 500, 600, 700), label="broom"))
    assert tiny.id not in {x.id for x in candidates(w, "room", OPTS)}
    assert score(w, tiny) == float("-inf")
    assert ExploreSkill().propose(w, GOAL).actions[0].target == "hotspot_b2"


def test_box_on_the_hud_with_a_pickup_word_stays_dropped():
    on_hud = h("hotspot_c", (1850, 945, 1985, 1065), label="small key")           # sits on the hint control
    w = WorldModel()
    see(w, "room", *HUD, on_hud, h("hotspot_b2", (300, 500, 600, 700), label="broom"))
    assert on_hud.id not in {x.id for x in candidates(w, "room", OPTS)}
    assert score(w, on_hud) == float("-inf")


def test_decor_penalty_is_off_by_default():
    assert DEFAULTS["decor_words"] == []
    assert decor_penalty(hs("a", label="broom"), OPTS) == 0.0
    w = WorldModel()
    see(w, "room")
    assert score(w, hs("a", label="broom")) == score(w, hs("a", label="vase")) == 0.0


def test_decor_words_push_the_object_back():
    w = WorldModel()
    spots = [hs("hotspot_1", label="broom"), hs("hotspot_2", label="vase")]
    see(w, "room", *spots)
    assert ExploreSkill().propose(w, GOAL).actions[0].target == "hotspot_1"            # tie: perception order
    opts = {"decor_words": ["broom", "leaves"]}
    assert score(w, spots[0], **opts) == -DEFAULTS["decor_penalty"] < score(w, spots[1], **opts)
    assert ExploreSkill(**opts).propose(w, GOAL).actions[0].target == "hotspot_2"
    assert score(w, spots[0], decor_words=["broom"], decor_penalty=2.0) == -2.0


def test_zero_bonus_restores_the_old_scores():
    w = WorldModel()
    see(w, "room")
    assert score(w, hs("a", label="small key"), pickup_bonus=0.0) == 0.0


def test_config_mirrors_the_defaults():
    cfg = yaml.safe_load((Path(__file__).parents[2] / "configs" / "default.yaml").read_text())["skills"]["explore"]
    for key in ("pickup_bonus", "pickup_min_side", "tiny_box_penalty", "pickup_words", "decor_penalty", "decor_words"):
        assert cfg[key] == DEFAULTS[key], key


@pytest.mark.parametrize(("unknown_kinds", "id_noise"), [(False, 0.0), (True, 0.0), (True, 0.3)])
def test_pickup_room_takes_the_key_before_any_decor(cfg_path, unknown_kinds, id_noise):
    cfg = load_config(cfg_path(), {
        "device": {"kind": "sim", "options": {"scenario": "pickup_room"}},
        "perception": {"kind": "sim", "options": {"unknown_kinds": unknown_kinds, "id_noise": id_noise}},
    })
    parts = build(cfg)
    result = Agent(cfg, parts, None).run()
    assert result.solved
    dev = parts.device
    key = next(x for x in dev.scenes["room"]["hotspots"] if x.get("label") == "small key")
    first_object = next(t for t in dev.tap_log if t[3] is not None and t[3] != "inventory")
    assert first_object[3] == key["id"]                       # before: broom, leaves, book and vase came first


def test_pickup_room_is_all_unknown_with_opaque_ids():
    spots = SimDevice("pickup_room").scenes["room"]["hotspots"]
    assert all(x["id"].startswith("hotspot_") for x in spots)
    objects = [x for x in spots if x.get("kind") != "ui"]
    assert objects and {x.get("kind", "unknown") for x in objects} == {"unknown"}
