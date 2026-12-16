"""Boxes of one object count as one (exploration/duplicates.py, issue #105)."""

from __future__ import annotations

from explore_helpers import hs, see, tap

from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.duplicates import DUPLICATE_DEFAULTS, group
from tricky_doors.exploration.scoring import DEFAULTS, candidates, is_novel, untried
from tricky_doors.memory.world_model import WorldModel


def world(*spots):
    w = WorldModel()
    see(w, "room", *spots)
    return w


def shown(w, **opts):
    return [h.id for h in candidates(w, "room", {**DEFAULTS, **opts})]


def box(id_, bbox, label, kind="unknown"):
    return hs(id_, kind=kind, label=label, bbox=bbox)


def test_same_label_merges_on_overlap_and_the_bigger_box_stands_for_both():
    w = world(box("a", (0, 0, 100, 100), "jar"), box("b", (40, 0, 160, 100), "jar"))       # IoU 0.375
    assert shown(w) == ["b"]
    assert shown(w, same_label_iou=0.5, nest_share=0.9) == ["a", "b"]


def test_same_label_merges_when_nested():
    w = world(box("big", (0, 0, 200, 200), "vase"), box("part", (10, 160, 110, 200), "vase"))
    assert shown(w) == ["big"]


def test_different_labels_merge_only_when_nearly_identical():
    w = world(box("a", (0, 0, 100, 100), "jar"), box("b", (0, 0, 100, 90), "small vase"))
    assert shown(w) == ["a"]
    w = world(box("chest", (0, 0, 400, 300), "chest"), box("key", (50, 50, 150, 100), "key"))
    assert shown(w) == ["chest", "key"]                       # nested, other label: a real sub-object


def test_neighbours_with_one_label_stay_apart():
    spots = [box(f"b{i}", (i * 100, 0, i * 100 + 100, 300), "small light switch") for i in range(4)]
    assert shown(world(*spots)) == ["b0", "b1", "b2", "b3"]


def test_a_thin_box_across_two_objects_does_not_chain_them():
    w = world(box("bottle", (0, 0, 180, 160), "jar"), box("pot", (0, 120, 160, 280), "jar"),
              box("strip", (20, 130, 120, 155), "jar"))
    assert len(shown(w)) == 2


def test_a_box_over_several_separate_boxes_of_its_label_is_not_their_copy():
    board = box("board", (0, 0, 1000, 400), "puzzle structure")
    blocks = [box(f"b{i}", (i * 300, 100, i * 300 + 100, 300), "puzzle structure") for i in range(3)]
    assert shown(world(board, *blocks)) == ["board", "b0", "b1", "b2"]
    assert len(shown(world(board, *blocks), cluster_min_boxes=4)) == 1


def test_back_and_ui_are_never_merged():
    spots = [box("back", (0, 0, 100, 100), "back", "ui"), box("zoom", (0, 0, 100, 100), "zoom", "ui"),
             box("jar", (0, 0, 100, 100), "jar")]
    assert [len(g) for g in group(spots, DEFAULTS, lambda h: 0.0)] == [1, 1, 1]


def test_an_attempt_on_any_box_counts_for_the_object():
    w = world(box("a", (0, 0, 200, 200), "jar"), box("b", (10, 120, 110, 200), "jar"))
    tap(w, 1, "b", "room")
    assert untried(w, "room", DEFAULTS) == []


def test_one_pair_per_object():
    spots = [box("a", (0, 0, 100, 100), "safe"), box("b", (0, 0, 100, 98), "safe")]
    w = world(*spots)
    w.state.inventory.append("key")
    assert [c.target_id for c in candidate_pairs(w, options={"min_score": 0.0})] == ["a"]


def test_the_switch_turns_merging_off():
    w = world(box("a", (0, 0, 100, 100), "jar"), box("b", (0, 0, 100, 90), "jar"))
    assert shown(w, merge_duplicates=False) == ["a", "b"]
    assert DUPLICATE_DEFAULTS["merge_duplicates"] is True


# ---------------------------------------------------------------- novelty without noise
def test_a_tapped_object_seen_again_under_another_label_is_not_new():
    drawer = box("a", (0, 0, 176, 156), "bottle")
    w = world(drawer)
    tap(w, 1, "a", "room", changed=True)
    see(w, "room", drawer, box("b", (0, 0, 120, 159), "small vase"), step=1)          # IoU 0.67
    assert not is_novel(w, "room", w.hotspots("room")[1])


def test_a_changed_wall_does_not_make_everything_new():
    hud = [hs("menu", "ui", "menu", (0, 1000, 100, 1080)), hs("back", "ui", "back", (2200, 1000, 2340, 1080))]
    wall = box("wall", (0, 0, 2000, 900), "metallic walls")
    screw = box("screw", (500, 500, 560, 560), "screw")
    w = world(*hud, wall, screw)
    tap(w, 1, "wall", "room", changed=True)
    assert not is_novel(w, "room", screw)


def test_a_small_thing_inside_a_changed_drawer_is_still_new():
    drawer = box("drawer", (0, 0, 400, 300), "drawer")
    w = world(drawer)
    tap(w, 1, "drawer", "room", changed=True)
    see(w, "room", drawer, box("key", (50, 50, 150, 100), "key"), step=1)
    assert is_novel(w, "room", w.hotspots("room")[1])
