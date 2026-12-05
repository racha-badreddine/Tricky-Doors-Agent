"""Offline checks for annotation eligibility, conflict reporting and one-to-one matching."""

import runpy
from pathlib import Path

import pytest


def _evaluator():
    return runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "evaluate_perception.py"))


def test_matches_one_box_per_truth_and_preserves_label_conflicts():
    evaluate = _evaluator()["_match"]
    truth = [{"id": "key", "labels": ["key"], "bbox": [2, 2, 12, 12]}]
    predictions = [{"label": "small golden key", "bbox": [2, 2, 12, 12]},
                   {"label": "key", "bbox": [3, 2, 12, 12]}, {"label": "lock", "bbox": [2, 2, 12, 12]}]
    counts, result = evaluate(predictions, truth, 0.5, True)
    assert counts == {"tp": 1, "fp": 2, "fn": 0, "iou": 1.0}
    assert result["matches"][0]["prediction"] == predictions[0]
    assert result["ambiguous_labels"][0]["prediction"] == predictions[2]


def test_indexes_and_inventory_geometry_are_scored_separately():
    helpers = _evaluator()
    box = [0, 0, 10, 10]
    truth = {"case": {"image_size": [40, 30], "coverage": {"objects": "complete", "ui_elements": "occluded",
                                                         "inventory_detections": "complete"},
                      "objects": [{"id": "button_1", "kind": "button", "bbox": box, "row": 0, "col": 1}],
                      "ui_elements": [],
                      "inventory_detections": [{"id": "inventory_1", "item_id": "key", "bbox": box}]}}
    prediction = {"case": {"image_size": {"width": 40, "height": 30}, "detections": [], "ui_detections": [],
                           "inventory_detections": [{"label": "inventory_item", "bbox": box}],
                           "grid_geometry": {"cells": [{"label": "button", "row": 1, "column": 1, "bbox": box}]}}}
    score = helpers["_score_model"](prediction, truth, {"case"}, 0.5)
    assert score["aggregate"]["inventory"]["label"]["recall"] == 0
    assert score["aggregate"]["inventory"]["geometry"]["recall"] == 1
    assert score["aggregate"]["puzzle_cells"]["geometry"]["recall"] == 0
    assert score["frames"]["case"]["ui"]["scored"] is False


def test_center_metrics_count_predictions_and_overlapping_objects_independently():
    helpers = _evaluator()
    boxes = [[6, 6, 10, 10], [8, 6, 13, 11], [15, 15, 17, 17]]
    truth = [{"bbox": box, "labels": ["key"]} for box in boxes]
    guesses = [{"bbox": [x, y, x + 1, y + 1], "label": "unrelated"} for x, y in (
        (6, 6),   # Inclusive left and top edges.
        (7, 8),   # Another center in the first object.
        (9, 8),   # One hit covers both overlapping objects.
        (13, 7),  # Exclusive right edge.
        (7, 10),  # Exclusive bottom edge.
    )]
    counts = helpers["_center_counts"](guesses, truth)
    assert helpers["_center_summary"](counts) == {
        "prediction_count": 5, "annotation_count": 3, "hit_center_count": 3, "covered_object_count": 2,
        "tap_hit_rate": 3 / 5, "object_coverage": 2 / 3,
    }


@pytest.mark.parametrize(("prediction_count", "annotation_count", "tap_hit_rate", "object_coverage"), [
    (0, 1, None, 0.0),
    (1, 0, 0.0, None),
    (0, 0, None, None),
])
def test_center_metrics_empty_denominators(prediction_count, annotation_count, tap_hit_rate, object_coverage):
    helpers = _evaluator()
    box = {"bbox": [1, 1, 4, 4]}
    counts = helpers["_center_counts"]([box] * prediction_count, [box] * annotation_count)
    summary = helpers["_center_summary"](counts)
    assert summary["tap_hit_rate"] == tap_hit_rate
    assert summary["object_coverage"] == object_coverage
    assert summary["hit_center_count"] == summary["covered_object_count"] == 0


def test_world_counts_by_scope_without_changing_geometry_or_labels():
    def gold(coverage, label, box):
        return {
            "image_size": [40, 40],
            "coverage": {"objects": coverage, "ui_elements": "complete", "inventory_detections": "complete"},
            "objects": [{"id": "object_1", "kind": label, "bbox": box}],
            "ui_elements": [], "inventory_detections": [],
        }

    def prediction(*boxes):
        return {
            "image_size": {"width": 40, "height": 40},
            "detections": [{"label": "lock", "bbox": box} for box in boxes],
            "ui_detections": [{"label": "menu", "bbox": [10, 10, 20, 20]}],
        }

    truth = {
        "complete_hit": gold("complete", "key", [2, 2, 12, 12]),
        "complete_empty": gold("complete", "unknown_object", [2, 2, 12, 12]),
        "partial": gold("partial", "unknown_object", [14, 14, 17, 17]),
        "unreviewed": gold("not_reviewed", "key", [2, 2, 12, 12]),
        "occluded": gold("occluded", "key", [2, 2, 12, 12]),
    }
    predictions = {
        "complete_hit": prediction([2, 2, 7, 12]),  # Exactly IoU 0.50, different label.
        "complete_empty": prediction(),
        "partial": prediction([1, 1, 30, 30], [1, 1, 3, 3], [30, 30, 35, 35]),
        "unreviewed": prediction([2, 2, 12, 12]),
        "occluded": prediction([2, 2, 12, 12]),
    }
    score = _evaluator()["_score_model"](predictions, truth, set(truth), 0.5)
    assert score["world_centers"] == {
        "complete": {
            "screen_count": 2, "prediction_count": 1, "annotation_count": 2, "hit_center_count": 1,
            "covered_object_count": 1, "tap_hit_rate": 1.0, "object_coverage": 0.5, "average_boxes_per_screen": 0.5,
        },
        "all_reviewed": {
            "screen_count": 3, "prediction_count": 4, "annotation_count": 3, "hit_center_count": 2,
            "covered_object_count": 2, "tap_hit_rate": 0.5, "object_coverage": 2 / 3,
            "average_boxes_per_screen": 4 / 3,
        },
    }
    frames = score["frames"]
    assert frames["partial"]["world"]["centers"] == {
        "prediction_count": 3, "annotation_count": 1, "hit_center_count": 1, "covered_object_count": 1,
        "tap_hit_rate": 1 / 3, "object_coverage": 1.0,
    }
    assert frames["complete_empty"]["world"]["centers"]["prediction_count"] == 0
    assert frames["complete_empty"]["world"]["centers"]["annotation_count"] == 1
    assert "centers" not in frames["partial"]["ui"]
    for key in ("unreviewed", "occluded"):
        assert frames[key]["world"]["scored"] is False
        assert "centers" not in frames[key]["world"]

    world = score["aggregate"]["world"]
    assert world["geometry"] == {"tp": 1, "fp": 3, "fn": 2, "precision": 1 / 4, "recall": 1 / 3, "mean_iou": 0.5}
    assert world["geometry_complete"] == {
        "tp": 1, "fp": 0, "fn": 1, "precision": 1.0, "recall": 0.5, "mean_iou": 0.5,
    }
    assert world["label"] == {"tp": 0, "fp": 4, "fn": 1, "precision": 0.0, "recall": 0.0, "mean_iou": None}


def test_normalization_reuses_fixed_pairs_without_consuming_duplicate_predictions():
    helpers = _evaluator()

    def frame(kind, coverage):
        return {
            "image_size": [40, 40],
            "coverage": {"objects": coverage, "ui_elements": "complete", "inventory_detections": "complete"},
            "objects": [{"id": kind, "kind": kind, "bbox": [2, 2, 12, 12]}],
            "ui_elements": [], "inventory_detections": [],
        }

    def prediction(*boxes):
        return {
            "image_size": {"width": 40, "height": 40}, "ui_detections": [],
            "detections": [{"label": label, "bbox": box} for label, box in boxes],
        }

    truth = {"complete": frame("bottle", "complete"), "partial": frame("aquarium", "partial"),
             "unreviewed": frame("aquarium", "not_reviewed")}
    predictions = {
        "complete": prediction(("small golden key", [2, 2, 12, 12]), ("bottle", [3, 2, 12, 12])),
        "partial": prediction(("fish tank", [2, 2, 12, 12]), ("panel", [20, 20, 23, 24])),
        "unreviewed": prediction(("fish tank", [2, 2, 12, 12])),
    }
    score = helpers["_score_model"](predictions, truth, set(truth), 0.5)
    original = repr(score)
    report = helpers["world_label_report"](score)
    complete, reviewed = (report["scopes"][scope] for scope in ("complete", "all_reviewed"))
    assert (complete["screen_count"], reviewed["screen_count"]) == (1, 2)
    assert complete["historical_label"]["tp"] == 1
    assert reviewed["historical_label"]["tp"] == 2
    assert reviewed["geometry"] == score["aggregate"]["world"]["geometry"]
    assert reviewed["geometry"]["tp"] == 2
    assert reviewed["centers"] == score["world_centers"]["all_reviewed"]
    assert reviewed["centers"]["prediction_count"] == 4
    assert complete["canonical_label"]["agreement"] == {"numerator": 0, "denominator": 1, "rate": 0}
    assert reviewed["canonical_label"]["precision"] == {"numerator": 1, "denominator": 4, "rate": 0.25}
    assert reviewed["canonical_label"]["recall"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert complete["coarse_kind"]["agreement"] == {"numerator": 1, "denominator": 1, "rate": 1}
    assert reviewed["coarse_kind"]["agreement"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert reviewed["mappings"]["prediction"]["ambiguous_label"]["numerator"] == 1
    assert report["examples"]["complete"]["same_kind_wrong_label"][0]["prediction"] == "small golden key"
    assert report["examples"]["all_reviewed"]["synonym_match"][0]["prediction"] == "fish tank"
    assert repr(score) == original


def test_unknown_pairs_never_agree():
    helpers = _evaluator()
    score = {"matches": [{"prediction": {"label": "box", "label_status": "unknown", "proposed_label": "key"},
                          "truth": {"id": "unknown_disc", "kind": "unknown_object"}, "iou": 1.0}],
             "false_positives": [], "unmatched_truth": []}
    counts, examples = helpers["_normalization_frame"](score)
    assert counts["prediction_unknown_label"] == counts["annotation_unknown_label"] == 1
    assert counts["same_label"] == counts["same_kind"] == counts["label_pairs_known"] == counts["kind_pairs_known"] == 0
    assert examples["unresolved_pair"][0]["predicted_mapping"]["canonical"] is None
