"""Evaluate the CPU scene registry on labelled World 01 frames from #40."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from tricky_doors.perception.scene_identifier import SceneIdentifier

ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = frozenset({
    "world01_kitchen_microwave",
    "world01_kitchen_microwave_keypad",
    "world01_kitchen_refrigerator",
    "world01_living_room_overview",
    "world01_living_room_rug_corner",
})
SUPPLEMENTARY = {"dark", "instructions", "message", "pickup", "preview"}


@dataclass(frozen=True)
class Fixture:
    image: str
    scene_id: str
    view_type: str
    view_state: str | None

    def reference_order(self) -> tuple[bool, str]:
        qualifiers = set(Path(self.image).stem.split("_"))
        supplementary = self.view_type.startswith("item_") or bool(qualifiers & SUPPLEMENTARY)
        return supplementary, self.image


def read_fixtures(root: Path) -> dict[str, list[Fixture]]:
    groups: dict[str, list[Fixture]] = defaultdict(list)
    for path in sorted((root / "fixtures/labels/world01").rglob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        fixture = Fixture(row["image"], row["scene_id"], row["view_type"], row.get("view_state"))
        groups[fixture.scene_id].append(fixture)
    paths = [fixture.image for group in groups.values() for fixture in group]
    if len(paths) != 50 or len(set(paths)) != 50 or len(groups) != 21 or not CALIBRATION <= groups.keys():
        raise ValueError("Expected the 50 distinct World 01 fixture frames and their 21 annotated scenes.")
    return dict(groups)


def evaluate(
    root: Path, groups: dict[str, list[Fixture]], threshold: float | None = None, margin: float | None = None,
) -> dict:
    options = {name: value for name, value in {"threshold": threshold, "margin": margin}.items() if value is not None}
    identifier = SceneIdentifier(**options)
    scene_ids = sorted(groups)
    references = {scene_id: min(groups[scene_id], key=Fixture.reference_order) for scene_id in scene_ids}
    for scene_id, reference in references.items():
        identifier.register(root / reference.image, scene_id)

    columns = [*scene_ids, "unknown", "ambiguous"]
    confusion = {scene_id: dict.fromkeys(columns, 0) for scene_id in scene_ids}
    results = []
    false_merges = []
    false_splits = []
    unregistered = {"unknown": 0, "ambiguous": 0, "matched": 0}
    unregistered_false_merges = []
    for scene_id in scene_ids:
        reference = references[scene_id]
        queries = sorted((row for row in groups[scene_id] if row != reference), key=lambda item: item.image)
        if not queries:
            continue
        without_reference = SceneIdentifier(**options)
        for other, distractor in references.items():
            if other != scene_id:
                without_reference.register(root / distractor.image, other)
        for fixture in queries:
            result = identifier.identify(root / fixture.image)
            confusion[scene_id][result.scene_id or result.status] += 1
            scores = {candidate.scene_id: candidate.similarity for candidate in result.candidates}
            row = {
                **asdict(fixture), "reference": reference.image, "assigned_scene_id": result.scene_id,
                "status": result.status, "scores": scores,
            }
            results.append(row)
            if result.scene_id != scene_id:
                false_splits.append(row)
                if result.scene_id is not None:
                    false_merges.append(row)
            unseen = without_reference.identify(root / fixture.image)
            unregistered[unseen.status] += 1
            if unseen.scene_id is not None:
                unregistered_false_merges.append({
                    **asdict(fixture), "assigned_scene_id": unseen.scene_id,
                    "similarity": unseen.candidates[0].similarity,
                })

    positives = len(results)
    negatives = positives * (len(scene_ids) - 1)
    fn, fp = len(false_splits), len(false_merges)
    tp, tn = positives - fn, negatives - fp
    return {
        "threshold": identifier.threshold,
        "margin": identifier.margin,
        "fixture_count": positives + len(scene_ids),
        "scene_count": len(scene_ids),
        "query_count": positives,
        "references": {scene_id: asdict(fixture) for scene_id, fixture in references.items()},
        "pairwise": {
            "positives": positives, "negatives": negatives,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / positives if positives else None,
        },
        "confusion_matrix": confusion,
        "false_merges": false_merges,
        "false_splits": false_splits,
        "unregistered_scene_check": {"statuses": unregistered, "false_merges": unregistered_false_merges},
        "queries": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("both", "calibration", "evaluation"), default="both")
    parser.add_argument("--threshold", type=float, help="override the score threshold in calibration only")
    parser.add_argument("--margin", type=float, help="override the ambiguity margin in calibration only")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/world01-scene-identity.json")
    args = parser.parse_args()
    if args.split != "calibration" and (args.threshold is not None or args.margin is not None):
        parser.error("Threshold and margin overrides are for calibration only.")

    fixtures = read_fixtures(ROOT)
    report = {"opencv": cv2.__version__, "numpy": np.__version__, "splits": {}}
    for split in ("calibration", "evaluation"):
        if args.split not in {"both", split}:
            continue
        groups = {key: group for key, group in fixtures.items() if (key in CALIBRATION) == (split == "calibration")}
        result = evaluate(ROOT, groups, args.threshold, args.margin)
        report["splits"][split] = result
        print(f"{split}: {result['fixture_count']} frames, {result['query_count']} queries. {result['pairwise']}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
