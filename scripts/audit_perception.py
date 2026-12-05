"""Audit an existing T4 results ZIP and replay label checks without loading models."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

from evaluate_perception import _image_key, _score_model

from tricky_doors.perception.grounding_labels import label_status
from tricky_doors.perception.puzzle_inspection import inspect_puzzle_type
from tricky_doors.perception.scene_analysis import SceneAnalysis
from tricky_doors.perception.two_stage import GroundedObject, _deduplicate

ROOT = Path(__file__).resolve().parents[1]


def replay_world(result: dict) -> dict:
    """Replay final-box post-processing only. Suppressed crops and new prompts are unavailable."""
    boxes = []
    for row in result["detections"]:
        prompts = (row["prompt"],) if row.get("prompt") else tuple(result.get("grounding_prompts", []))
        status = label_status(row["label"], row.get("model_label"), prompts)
        boxes.append(replace(GroundedObject(
            row["label"], tuple(row["bbox"]), row.get("confidence"), stage=row.get("stage", "first_pass"),
            model_label=row.get("model_label"),
        ), label="unknown" if status == "unknown" else row["label"],
            proposed_label=row["label"] if status == "unknown" else None, label_status=status))
    return {**result, "detections": [obj.record() for obj in _deduplicate(boxes)]}


def audit(archive: Path) -> dict:
    with ZipFile(archive) as bundle:
        saved = json.loads(bundle.read("metrics.json"))
        rows = [json.loads(bundle.read(name)) for name in bundle.namelist() if name.endswith("/prediction.json")]
    predictions = {_image_key(result["image"]): result for result in rows}
    keys = set(predictions)
    if len(rows) != 47 or len(keys) != 47 or keys != set(saved["held_out"]):
        raise ValueError("Expected the original 47-image run and its metrics.")
    truth = {}
    for key in sorted(keys):
        path = ROOT / "fixtures/labels/world01" / Path(key).with_suffix(".json")
        truth[key] = json.loads(path.read_text(encoding="utf-8"))
    baseline = _score_model(predictions, truth, keys, saved["iou"])["aggregate"]
    if baseline != saved["aggregate"]:
        raise ValueError("Local annotations or evaluator do not reproduce the archived aggregate.")
    replayed = {key: replay_world(pred) for key, pred in predictions.items()}
    replay = _score_model(replayed, truth, keys, saved["iou"])["aggregate"]
    scope = Counter(row["grounding_scope"] for row in rows)
    puzzles = Counter(inspect_puzzle_type(SceneAnalysis.model_validate(row))[0] for row in rows)
    return {
        "split": "retrospective", "count": len(keys), "iou": saved["iou"],
        "baseline": baseline, "label_and_duplicate_replay": replay,
        "baseline_scope": dict(scope), "baseline_duplicates_removed": sum(row["duplicates_removed"] for row in rows),
        "replay_counts": {
            "baseline_boxes": sum(len(row["detections"]) for row in rows),
            "replayed_boxes": sum(len(row["detections"]) for row in replayed.values()),
            "uncertain_boxes": sum(obj["label"] == "unknown" for row in replayed.values() for obj in row["detections"]),
            "puzzle_type_candidates": dict(puzzles),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.archive)
    payload = json.dumps(report, indent=2)
    if args.output:
        if args.output.resolve() == args.archive.resolve() or args.output.exists():
            parser.error("Choose a new report path to preserve existing artifacts.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
