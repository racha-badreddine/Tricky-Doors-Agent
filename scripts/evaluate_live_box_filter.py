"""Replay the live world-box filter over read-only frozen World 01 predictions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict, fields
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from evaluate_perception import _score_model
from evaluate_world01_colab import IOU, LABELS, prediction_folder, selected_images
from world01_experiment_protocol import validate_dataset

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.box_filter import BoxFilterConfig, filter_world
from tricky_doors.perception.grounding_labels import WORLD_HOTSPOT_KINDS
from tricky_doors.perception.small_objects import class_key
from tricky_doors.perception.two_stage import GroundedObject, TwoStagePrediction


def _object(row: dict) -> GroundedObject:
    values = {field.name: row[field.name] for field in fields(GroundedObject) if field.name in row}
    for key in ("bbox", "grounding_input_bbox"):
        if values.get(key) is not None:
            values[key] = tuple(values[key])
    return GroundedObject(**values)


def evaluate(bundle: ZipFile, root: Path, config: BoxFilterConfig) -> dict:
    freeze = json.loads(bundle.read("freeze.json"))
    validate_dataset(root, freeze["dataset"])
    report: dict = {"filter": asdict(config), "geometry_iou": IOU, "trial": freeze["trial"], "modes": {}}
    for mode in ("updated", "v1"):
        with ZipFile(BytesIO(bundle.read(f"retrospective/{mode}.zip"))) as variant:
            manifest = json.loads(variant.read("run.json"))
            before = {key: json.loads(variant.read((prediction_folder(key) / "prediction.json").as_posix()))
                      for key in selected_images(manifest)}
        truth = {key: json.loads((root / LABELS / Path(key).with_suffix(".json")).read_bytes()) for key in before}
        after, decisions, items = {}, {}, {}
        for key, row in before.items():
            size = row["image_size"]
            world = [_object(obj) for obj in row["detections"]]
            prediction = TwoStagePrediction(row, world, [], [], [])
            filtered = filter_world(prediction, ScreenGeometry((size["width"], size["height"])), config)
            after[key] = filtered.records
            events = filtered.records["box_filter"]["decisions"]
            decisions[key] = Counter((event["action"], event["reason"]) for event in events)
            items[key] = (sum(WORLD_HOTSPOT_KINDS.get(class_key(obj.label)) == "item"
                              for obj in world if obj.label_status != "unknown"), filtered.world_kinds.count("item"))
        mode_report = report["modes"][mode] = {}
        for scope in ("complete", "partial"):
            keys = {key for key, gold in truth.items() if gold["coverage"]["objects"] == scope}
            changes = Counter()
            for key in keys:
                changes.update(decisions[key])
            scope_report = mode_report[scope] = {
                "decisions": {f"{action}/{reason}": count for (action, reason), count in sorted(changes.items())},
            }
            for index, (version, rows) in enumerate((("before", before), ("after", after))):
                scored = _score_model(rows, truth, keys, IOU)
                scope_report[version] = {
                    **scored["world_centers"]["all_reviewed"],
                    "geometry": scored["aggregate"]["world"]["geometry"],
                    "item_candidates": sum(items[key][index] for key in keys),
                }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Completed World 01 Colab experiment export")
    args = parser.parse_args()
    with ZipFile(args.archive) as bundle:
        report = evaluate(bundle, Path(__file__).resolve().parents[1], BoxFilterConfig(enabled=True))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
