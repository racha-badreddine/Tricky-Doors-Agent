"""pickup_bonus / decor_penalty: generic label words move pickups ahead of decor (exploration/scoring.py)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from explore_helpers import hs, see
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
    for key in ("pickup_bonus", "pickup_words", "decor_penalty", "decor_words"):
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
