"""candidate_pairs: ranked (item, target) pairs over every discovered scene (issue #53)."""

from __future__ import annotations

from explore_helpers import box_for, hs, see, tap

from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.exploration.candidates import (
    DEFAULT_AFFINITY,
    Candidate,
    affinity_match,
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
    from tricky_doors.exploration.investigate_v2 import InvestigateV2Skill
    assert not InvestigateV2Skill().can_run(w, Goal(kind=GoalKind.EXPLORE))


def test_far_target_with_affinity_or_locked_is_kept():
    w = WorldModel()
    see(w, "hall", hs("to_room", "door"), hs("aquarium"), locked("chest"))
    tap(w, 1, "to_room", "hall", after="room")
    see_inv(w, "room", hs("shelf"), hs("back", "ui"), items=["rope"], step=1)
    got = {c.target_id: c for c in candidate_pairs(w)}
    assert set(got) == {"aquarium", "chest"}        # aquarium fits rope; chest is locked
    assert got["aquarium"].score > got["chest"].score


def test_affinity_absent_stays_neutral_here():
    w = WorldModel()
    see(w, "room", hs("statue"))
    tap(w, 1, "statue", "room")
    see_inv(w, "room", hs("statue"), items=["key"], step=1)
    (c,) = candidate_pairs(w)
    assert c.score == 1.0 and "affinity" not in c.reason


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
