"""Offline checks for annotation eligibility, conflict reporting and one-to-one matching."""

import runpy
from pathlib import Path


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
