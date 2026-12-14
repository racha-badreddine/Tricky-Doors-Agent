from dataclasses import replace

import pytest

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.box_filter import BoxFilterConfig, filter_world
from tricky_doors.perception.hud import HudDetection
from tricky_doors.perception.two_stage import GroundedObject, TwoStagePrediction

FILTER = BoxFilterConfig(enabled=True)
SCREEN = ScreenGeometry((2340, 1080))


def proposal(label, bbox, *, decoded=None, score=0.8, **evidence):
    return GroundedObject(label, bbox, score, model_label=decoded or label, label_status="supported", **evidence)


def prediction(*objects, **records):
    return TwoStagePrediction(records, list(objects), [], [], [])


def reasons(result, action="reject"):
    return [d["reason"] for d in result.records["box_filter"]["decisions"] if d["action"] == action]


@pytest.mark.parametrize(("size", "false_box", "coin_box"), [
    ((1600, 720), (777, 201, 781, 210), (800, 200, 803, 209)),
    ((2340, 1080), (1137, 302, 1143, 315), (1160, 302, 1166, 315)),
    ((3120, 1440), (1516, 403, 1524, 420), (1550, 405, 1558, 422)),
])
def test_relative_size_rejects_reported_chest_lid_box_and_keeps_supported_tiny_coins(size, false_box, coin_box):
    crop = (600, 140, min(1700, size[0]), 520)
    false_key = proposal("small key", false_box, stage="small_parent", grounding_input_bbox=crop)
    coin = proposal("small coin", coin_box, stage="small_crop", grounding_input_bbox=crop)
    result = filter_world(prediction(false_key, coin), ScreenGeometry(size), FILTER)
    assert result.world == [coin]
    assert reasons(result) == ["below_minimum_edges"]
    assert reasons(result, "keep_exception") == ["supported_small_collectible"]


def test_tiny_key_requires_a_localized_crop_and_absolute_floor():
    localized = proposal("key", (1137, 302, 1143, 315), stage="small_crop", grounding_input_bbox=(1100, 270, 1250, 420))
    too_thin = replace(localized, bbox=(1137, 302, 1138, 315))
    weak = replace(localized, bbox=(1160, 302, 1166, 315), confidence=0.44)
    result = filter_world(prediction(localized, too_thin, weak), SCREEN, FILTER)
    assert result.world == [localized] and result.world_kinds == ("item",)
    assert reasons(result) == ["below_minimum_edges", "below_minimum_edges"]


def test_reported_huge_area_is_rejected_but_large_structure_and_located_puzzle_are_kept():
    oversized = proposal("central puzzle area", (42, 11, 2282, 1047))
    door = proposal("door", (15, 50, 1400, 950))
    puzzle = proposal("keypad", (650, 250, 2280, 1047))
    grid = {"status": "located", "panel": {"bbox": puzzle.bbox}, "cells": [{"bbox": (710, 300, 900, 400)}]}
    result = filter_world(prediction(oversized, door, puzzle, grid_geometry=grid), SCREEN, FILTER)
    assert result.world == [door, puzzle]
    assert reasons(result) == ["above_maximum_area"]
    assert reasons(result, "keep_exception") == ["supported_large_structure", "located_puzzle_grid"]


def test_exact_bottle_and_spoon_merge_without_claiming_either_label():
    box = (517, 625, 561, 666)
    source = prediction(proposal("bottle", box), proposal("small spoon", box, score=0.9))
    assert filter_world(source, SCREEN, BoxFilterConfig()) is source
    result = filter_world(source, SCREEN, FILTER)
    [retained] = result.world
    assert retained.bbox == box and retained.label == "unknown"
    assert result.world_kinds == ("unknown",)
    assert reasons(result) == ["duplicate_exact_cross_label"]
    assert reasons(result, "downgrade_label") == ["conflicting_duplicate_labels"]
    duplicate = result.records["box_filter"]["decisions"][0]
    assert duplicate["iou"] == 1.0 and duplicate["kept_label"] == "small spoon"


def test_near_duplicates_at_point_eight_and_distinct_overlap():
    lead = proposal("door", (100, 100, 190, 200), score=0.9)
    alias = proposal("a door", (110, 100, 200, 200))
    independent = proposal("cabinet", (110, 100, 200, 200))
    uncertain = proposal("lock trim", (105, 100, 195, 200), decoded="trim")
    shifted = proposal("door", (116, 100, 206, 200))
    result = filter_world(prediction(lead, alias, independent, uncertain, shifted), SCREEN, FILTER)
    assert result.world == [lead, independent, shifted]
    assert reasons(result) == ["duplicate_same_label", "duplicate_cross_label_unconfirmed"]
    threshold = replace(FILTER, duplicate_iou=0.81)
    assert filter_world(prediction(lead, alias), SCREEN, threshold).world == [lead, alias]


def test_unsupported_labels_and_item_kinds_are_downgraded_without_deleting_boxes():
    switch = proposal("small light switch", (600, 250, 620, 290), decoded="switch")
    rod = proposal("silver rod", (660, 300, 700, 330), decoded="rod")
    key = proposal("key", (815, 350, 850, 380))
    claimed_key = proposal("golden key", (900, 350, 930, 381), decoded="lock")
    magnet = proposal("magnet", (1100, 400, 1160, 430))
    item = {"label": "magnet"}
    result = filter_world(prediction(switch, rod, key, claimed_key, magnet, small_objects=[item]), SCREEN, FILTER)
    assert [obj.label for obj in result.world] == ["unknown", "unknown", "key", "unknown", "magnet"]
    assert [obj.bbox for obj in result.world] == [switch.bbox, rod.bbox, key.bbox, claimed_key.bbox, magnet.bbox]
    assert result.world_kinds == ("unknown", "unknown", "unknown", "unknown", "item")
    assert reasons(result, "downgrade_kind") == ["insufficient_collectible_evidence", "unconfirmed_decoded_label"]


def test_filter_retains_raw_puzzle_and_hud_evidence_for_existing_consumers():
    queen = proposal("queen", (200, 250, 204, 270))
    control = HudDetection("back", (2100, 940, 2200, 1040), "test")
    inventory = HudDetection("inventory_item", (800, 930, 850, 960), "test", 0)
    grid = {"status": "located", "cells": [{"bbox": (100, 100, 150, 150)}]}
    source = TwoStagePrediction({"grid_geometry": grid}, [queen], [control], [inventory], [])
    result = filter_world(source, SCREEN, FILTER)
    assert result.world == [] and result.world_kinds == ()
    assert result.puzzle_world == (queen,)
    assert result.ui is source.ui and result.inventory is source.inventory and result.records["grid_geometry"] is grid


def test_queens_extraction_receives_piece_evidence_rejected_as_a_hotspot(monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from PIL import Image

    from tricky_doors.perception import model_observe

    queen = proposal("queen", (200, 250, 204, 270))
    board = (100, 100, 500, 500)
    source = prediction(queen, view_type="puzzle", puzzle={"type": "queens", "panel": {"bbox": board}},
                        grid_geometry={"status": "not_requested", "cells": []})
    result = filter_world(source, SCREEN, FILTER)
    expected = object()

    def extract(image, evidence):
        assert evidence.region == board and evidence.queen_boxes == (queen.bbox,)
        return expected

    monkeypatch.setattr(model_observe, "extract_puzzle", extract)
    assert result.world == []
    assert model_observe._puzzle_from_prediction(Image.new("RGB", SCREEN.size), result) is expected
