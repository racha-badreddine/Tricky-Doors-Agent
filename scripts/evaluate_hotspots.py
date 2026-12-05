"""Inventory genuine fixture evidence and evaluate a synthetic hotspot sweep on CPU."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from tricky_doors.core.geometry import PixelBox, PixelPoint, ScreenGeometry
from tricky_doors.perception.hotspots import HotspotFinder, ProbeConfig, ProbeSnapshot
from tricky_doors.perception.scene_identifier import SceneIdentifier

ROOT = Path(__file__).resolve().parents[1]
MATCH_IOU = 0.30


@dataclass(frozen=True)
class Scenario:
    name: str
    targets: tuple[PixelBox, ...]
    decoy: PixelPoint | None = None
    inventory_change: PixelPoint | None = None


class MockExecutor:
    """Synthetic screenshot state machine. All probes stay inside this Python process."""

    def __init__(self, frame: np.ndarray, scenario: Scenario) -> None:
        self.frame = frame.copy()
        self.scenario = scenario
        self.inventory_key = "empty"

    def capture(self, deadline: float) -> ProbeSnapshot:
        return ProbeSnapshot(self.frame.copy(), self.inventory_key, "inactive")

    def tap(self, point: PixelPoint, deadline: float) -> None:
        if point == self.scenario.inventory_change:
            self.inventory_key = "collected"
        if point == self.scenario.decoy or any(
            x1 <= point[0] < x2 and y1 <= point[1] < y2 for x1, y1, x2, y2 in self.scenario.targets
        ):
            x, y = point
            self.frame[y - 7:y + 8, x - 7:x + 8] = 235

    def restore(self, baseline: ProbeSnapshot, deadline: float) -> bool:
        self.frame = baseline.frame.copy()
        self.inventory_key = baseline.inventory_key
        return True


def synthetic_frame() -> np.ndarray:
    rng = np.random.default_rng(42)
    frame = np.full((144, 320, 3), 40, dtype=np.uint8)
    for x, y in rng.integers((0, 0), (320, 118), (80, 2)):
        cv2.rectangle(frame, (int(x), int(y)), (int(x + 11), int(y + 7)), (80, 107, 118), thickness=-1)
    return frame


def iou(first: PixelBox, second: PixelBox) -> float:
    x1, y1, x2, y2 = first
    a1, b1, a2, b2 = second
    intersection = max(0, min(x2, a2) - max(x1, a1)) * max(0, min(y2, b2) - max(y1, b1))
    return intersection / ((x2 - x1) * (y2 - y1) + (a2 - a1) * (b2 - b1) - intersection)


def evaluate_synthetic() -> dict:
    scenarios = (
        Scenario("two_targets", ((35, 38, 85, 86), (150, 35, 245, 86))),
        Scenario("decoy_and_target_between_grid_points", ((25, 35, 87, 85), (95, 35, 110, 50)), decoy=(220, 60)),
        Scenario("inventory_change_stops_sweep", ((83, 40, 120, 83),), inventory_change=(20, 20)),
    )
    frame = synthetic_frame()
    geometry = ScreenGeometry((frame.shape[1], frame.shape[0]))
    config = ProbeConfig(grid_spacing=40, merge_distance=43, min_region_size=32, max_probes=30)
    registry = SceneIdentifier()
    total_tp = total_fp = total_fn = 0
    results = []
    for scenario in scenarios:
        backend = MockExecutor(frame, scenario)
        scene_id = registry.register(frame, "synthetic")
        result = HotspotFinder(backend, registry, config=config, restore=backend.restore).find(frame, scene_id)
        pairs = sorted((-score, pi, ti) for pi, region in enumerate(result.regions)
                       for ti, truth in enumerate(scenario.targets) if (score := iou(region.bbox, truth)) >= MATCH_IOU)
        matched_predictions, matched_truth = set(), set()
        matches = []
        for negative, pi, ti in pairs:
            if pi in matched_predictions or ti in matched_truth:
                continue
            matched_predictions.add(pi)
            matched_truth.add(ti)
            matches.append({"prediction": pi, "truth": ti, "iou": -negative})
        false_positives = [asdict(region) for pi, region in enumerate(result.regions) if pi not in matched_predictions]
        false_negatives = [box for ti, box in enumerate(scenario.targets) if ti not in matched_truth]
        total_tp += len(matches)
        total_fp += len(false_positives)
        total_fn += len(false_negatives)
        assert all(geometry.contains_bbox(region.bbox) for region in result.regions)
        results.append({
            "scenario": scenario.name, "targets": scenario.targets, "matches": matches,
            "false_positives": false_positives, "false_negatives": false_negatives,
            "result": asdict(result),
        })
    return {
        "evaluable_screenshots": len(scenarios), "annotated_hotspots": sum(len(scenario.targets) for scenario in scenarios),
        "iou_threshold": MATCH_IOU, "tp": total_tp, "fp": total_fp, "fn": total_fn,
        "precision": total_tp / (total_tp + total_fp), "recall": total_tp / (total_tp + total_fn), "scenarios": results,
    }


def fixture_evidence() -> dict:
    labels = [json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "fixtures/labels/world01").rglob("*.json")]
    targets = [target for label in labels for target in label["interaction_targets"]]
    confirmed = [target for target in targets if target["status"] == "confirmed"]
    pairs = [target["evidence"] for target in confirmed
             if all((ROOT / target["evidence"][key]).is_file() for key in ("before_image", "after_image"))]
    return {
        "fixture_screenshots": len(labels), "legacy_annotated_hotspots": sum(len(label["hotspots"]) for label in labels),
        "candidate_targets": sum(target["status"] == "candidate" for target in targets),
        "confirmed_targets": len(confirmed), "recorded_pairs_available": len(pairs),
        "evaluable_screenshots": len({pair["before_image"] for pair in pairs}), "status": "pending",
        "precision": None, "recall": None, "false_positives": None, "false_negatives": None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/world01-hotspot-evaluation.json")
    args = parser.parse_args()
    report = {"genuine_fixture_evidence": fixture_evidence(), "synthetic": evaluate_synthetic()}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
