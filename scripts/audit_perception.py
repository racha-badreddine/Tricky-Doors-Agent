"""Audit an existing T4 results ZIP and replay label checks without loading models."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from evaluate_perception import _image_key, _score_model, world_label_report
from evaluate_world01_colab import LABELS, SCREENSHOTS, digest

from tricky_doors.perception.grounding_labels import (
    CANONICAL_ALIASES,
    HISTORICAL_ALIASES,
    HUD_ALIASES,
    WORLD_EVALUATION_KINDS,
    label_status,
)
from tricky_doors.perception.puzzle_inspection import inspect_puzzle_type
from tricky_doors.perception.scene_analysis import SceneAnalysis
from tricky_doors.perception.two_stage import GroundedObject, _deduplicate

ROOT = Path(__file__).resolve().parents[1]
FROZEN_ARCHIVE_SHA256 = "4d552a0677f40c4227e297fb1c560b067e2dc7ca5778beb0df3b60a12e93988d"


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


def _center_report(score: dict) -> dict:
    return {
        "scopes": score["world_centers"],
        "frames": {key: {"coverage": layer["coverage"], **layer["centers"]}
                   for key, frame in score["frames"].items() if (layer := frame["world"])["scored"]},
    }


def audit(archive: Path, *, center_metrics: bool = False, label_metrics: bool = False) -> dict:
    verify_frozen = center_metrics or label_metrics
    archive_hash = digest(archive) if verify_frozen else None
    if verify_frozen and archive_hash != FROZEN_ARCHIVE_SHA256:
        raise ValueError("Expected the unchanged November 22 archive for the retrospective metrics.")
    with ZipFile(archive) as bundle:
        saved = json.loads(bundle.read("metrics.json"))
        screenshot_hashes = json.loads(bundle.read("run.json"))["screenshots_sha256"] if verify_frozen else {}
        rows = [json.loads(bundle.read(name)) for name in bundle.namelist() if name.endswith("/prediction.json")]
    predictions = {_image_key(result["image"]): result for result in rows}
    keys = set(predictions)
    if len(rows) != 47 or len(keys) != 47 or keys != set(saved["held_out"]):
        raise ValueError("Expected the original 47-image run and its metrics.")
    truth = {}
    for key in sorted(keys):
        raw = (ROOT / LABELS / Path(key).with_suffix(".json")).read_bytes()
        if verify_frozen:
            # Git may check out the same JSON as LF or CRLF. Permit only that byte difference.
            lf = raw.replace(b"\r\n", b"\n")
            hashes = {sha256(text).hexdigest() for text in (lf, lf.replace(b"\n", b"\r\n"))}
            if saved["labels_sha256"][key] not in hashes or digest(ROOT / SCREENSHOTS / key) != screenshot_hashes[key]:
                raise ValueError(f"Screenshot or annotation differs from the frozen run: {key}")
        truth[key] = json.loads(raw)
    baseline_score = _score_model(predictions, truth, keys, saved["iou"])
    baseline = baseline_score["aggregate"]
    if baseline != saved["aggregate"]:
        raise ValueError("Local annotations or evaluator do not reproduce the archived aggregate.")
    replayed = {key: replay_world(pred) for key, pred in predictions.items()}
    replay_score = _score_model(replayed, truth, keys, saved["iou"])
    scope = Counter(row["grounding_scope"] for row in rows)
    puzzles = Counter(inspect_puzzle_type(SceneAnalysis.model_validate(row))[0] for row in rows)
    report = {
        "split": "retrospective", "count": len(keys), "iou": saved["iou"],
        "baseline": baseline, "label_and_duplicate_replay": replay_score["aggregate"],
        "baseline_scope": dict(scope), "baseline_duplicates_removed": sum(row["duplicates_removed"] for row in rows),
        "replay_counts": {
            "baseline_boxes": sum(len(row["detections"]) for row in rows),
            "replayed_boxes": sum(len(row["detections"]) for row in replayed.values()),
            "uncertain_boxes": sum(obj["label"] == "unknown" for row in replayed.values() for obj in row["detections"]),
            "puzzle_type_candidates": dict(puzzles),
        },
    }
    if center_metrics:
        report["center_evaluation"] = {
            "archive_sha256": archive_hash,
            "baseline": _center_report(baseline_score),
            "label_and_duplicate_replay": _center_report(replay_score),
        }
    if label_metrics:
        report["label_evaluation"] = {
            "archive_sha256": archive_hash,
            "mapping_rules": {"historical_aliases": HISTORICAL_ALIASES, "canonical_aliases": CANONICAL_ALIASES,
                              "hud_aliases": HUD_ALIASES, "world_kinds": WORLD_EVALUATION_KINDS},
            "baseline": world_label_report(baseline_score),
            "label_and_duplicate_replay": world_label_report(replay_score),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--center-metrics", action="store_true", help="score centers and verify the frozen inputs")
    parser.add_argument("--label-metrics", action="store_true", help="score normalized labels and verify the frozen inputs")
    args = parser.parse_args()
    report = audit(args.archive, center_metrics=args.center_metrics, label_metrics=args.label_metrics)
    payload = json.dumps(report, indent=2)
    if args.output:
        if args.output.resolve() == args.archive.resolve() or args.output.exists():
            parser.error("Choose a new report path to preserve existing artifacts.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload + "\n")
    print(payload)


if __name__ == "__main__":
    main()
