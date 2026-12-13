"""Compare enrolled inventory recognizers without running Qwen or DINO."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path

from evaluate_perception import _iou
from evaluate_world01_colab import DEVELOPMENT, LABELS, SCREENSHOTS, split
from PIL import Image

from tricky_doors.perception.hud import HudDetection, inspect_hud
from tricky_doors.perception.inventory_identity import (
    PerceptualHashInventoryRecognizer,
    TemplateInventoryRecognizer,
    inventory_records,
)

ROOT = Path(__file__).resolve().parents[1]
ENROLLMENT = {
    "kitchen/microwave/door_closed.jpg": ("bottle", "match", "paper"),
    "kitchen/microwave/door_open_turntable_visible.jpg": ("fuse", "green_gloves"),
    "living_room/aquarium/key_in_inventory.jpg": ("key",),
    "living_room/overview/lit_with_rope.jpg": ("colored_chips", "chair_leg", "rope"),
    "living_room/overview/four_chips_and_pry_tool.jpg": ("bent_pry_tool", "chess_piece"),
}
METHODS = {
    "template": (TemplateInventoryRecognizer, {"max_distance": 0.12, "margin": 0.04}),
    "phash": (PerceptualHashInventoryRecognizer, {"max_distance": 10, "margin": 4}),
}
REVIEWED = {"complete", "partial"}


@dataclass(frozen=True)
class Appearance:
    frame: str
    slot_index: int
    identity: str | None
    predicted: str | None


def cohorts(keys: set[str]) -> dict[str, list[str]]:
    reference_keys = set(ENROLLMENT)
    if DEVELOPMENT & reference_keys or not keys >= DEVELOPMENT | reference_keys:
        raise ValueError("Development and reference frames must be present and disjoint.")
    return {
        "development": sorted(DEVELOPMENT),
        "enrollment": list(ENROLLMENT),
        "held_out": sorted(keys - DEVELOPMENT - reference_keys),
    }


def _ratio(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def _read_frame(root: Path, key: str) -> tuple[Image.Image, list[HudDetection], bool]:
    with Image.open(root / SCREENSHOTS / key) as screenshot:
        image = screenshot.convert("RGB")
    _, slots, visible = inspect_hud(image)
    return image, slots, visible["inventory_strip"]


def _matched_slot(annotation: dict, slots: list[HudDetection]) -> HudDetection | None:
    return next((slot for slot in slots if slot.slot_index == annotation["slot_index"]
                 and _iou(list(slot.bbox), annotation["bbox"]) >= 0.5), None)


def _references(root: Path, gold: dict) -> tuple[dict, dict, list[dict]]:
    templates, expected, records = {}, {}, []
    for key, identities in ENROLLMENT.items():
        image, slots, _ = _read_frame(root, key)
        for identity in identities:
            candidates = [row for row in gold[key]["inventory_detections"]
                          if row["item_id"] == identity and row["visibility"] == "clear"]
            if len(candidates) != 1 or identity in expected:
                raise ValueError(f"Expected exactly one new reference for {identity} in {key}.")
            slot = _matched_slot(candidates[0], slots)
            if slot is None:
                raise ValueError(f"No detected slot for reference {identity} in {key}.")
            item_id = f"item_{len(expected) + 1:02d}"
            templates[item_id] = [image.crop(slot.bbox)]
            expected[identity] = item_id
            records.append({
                "image": key, "slot_index": slot.slot_index, "identity": identity, "enrolled_id": item_id,
                "bbox": slot.bbox,
            })
    return templates, expected, records


def identity_metrics(appearances: list[Appearance], expected: dict[str, str]) -> dict:
    by_identity = defaultdict(list)
    for row in appearances:
        if row.identity is not None:
            by_identity[row.identity].append(row)

    eligible_groups = [rows for rows in by_identity.values() if len(rows) >= 2]
    recognized_groups = [
        recognized for rows in eligible_groups
        if len(recognized := [row.predicted for row in rows if row.predicted is not None]) >= 2
    ]
    same_correct = sum(None not in (ids := {row.predicted for row in rows}) and len(ids) == 1
                       for rows in eligible_groups)
    different = Counter()
    same = Counter()
    cross_slot = Counter()
    known = [row for rows in by_identity.values() for row in rows]
    for first, second in combinations(known, 2):
        if first.frame == second.frame:
            continue
        both = first.predicted is not None and second.predicted is not None
        equal = both and first.predicted == second.predicted
        if first.identity == second.identity:
            same.update(total=1, recognized=both, equal=equal)
            if first.slot_index != second.slot_index:
                cross_slot.update(total=1, recognized=both, equal=equal)
        else:
            different.update(total=1, recognized=both, equal=equal)

    recognized = sum(row.predicted is not None for row in known)
    correct = sum(row.predicted is not None and row.predicted == expected.get(row.identity) for row in known)
    unknown = [row for row in appearances if row.identity is None]
    unreferenced = [row for row in known if row.identity not in expected]
    distinguishable = different["recognized"] - different["equal"]
    return {
        "same_item_consistency": _ratio(same_correct, len(eligible_groups)),
        "same_item_among_recognized": _ratio(sum(len(set(ids)) == 1 for ids in recognized_groups), len(recognized_groups)),
        "different_item_distinguishability": _ratio(distinguishable, different["total"]),
        "different_item_among_recognized": _ratio(distinguishable, different["recognized"]),
        "false_merges": _ratio(different["equal"], different["recognized"]),
        "false_splits": _ratio(same["recognized"] - same["equal"], same["recognized"]),
        "cross_slot_consistency": _ratio(cross_slot["equal"], cross_slot["total"]),
        "cross_slot_among_recognized": _ratio(cross_slot["equal"], cross_slot["recognized"]),
        "recognition_coverage": _ratio(recognized, len(known)),
        "abstention_rate": _ratio(len(known) - recognized, len(known)),
        "correct_identity": _ratio(correct, len(known)),
        "correct_among_recognized": _ratio(correct, recognized),
        "unidentified_annotation_accepts": _ratio(sum(row.predicted is not None for row in unknown), len(unknown)),
        "unenrolled_identity_accepts": _ratio(sum(row.predicted is not None for row in unreferenced), len(unreferenced)),
        "per_item": {
            identity: {
                "appearances": len(rows), "slots": sorted({row.slot_index for row in rows}),
                "predicted_ids": dict(Counter(row.predicted or "abstained" for row in rows)),
                "correct": sum(row.predicted is not None and row.predicted == expected.get(identity) for row in rows),
            }
            for identity, rows in sorted(by_identity.items())
        },
    }


def frame_inventory_gate(visible: bool, item_ids: list[str | None]) -> dict:
    duplicates = sorted(item for item, count in Counter(item_ids).items() if item is not None and count > 1)
    missing = item_ids.count(None)
    return {
        "strip_visible": visible, "detected_slots": len(item_ids), "unidentified_slots": missing,
        "duplicate_ids": duplicates, "blocked": not visible or bool(missing or duplicates),
    }


def evaluate(root: Path, cohort: str) -> dict:
    development, earlier_held_out = split(root)
    keys = set(development + earlier_held_out)
    partitions = cohorts(keys)
    gold = {key: json.loads((root / LABELS / Path(key).with_suffix(".json")).read_bytes()) for key in sorted(keys)}
    templates, expected, references = _references(root, gold)
    counts = Counter(row["item_id"] or "unidentified" for frame in gold.values()
                     for row in frame["inventory_detections"])
    output = {
        "cohort": cohort, "split": partitions, "references": references, "methods": {},
        "fixture_appearance_counts": dict(sorted(counts.items())),
        "fixture_inventory_coverage": dict(Counter(frame["coverage"]["inventory_detections"] for frame in gold.values())),
        "unidentified_fixture_slots": [
            {"image": key, "slot_index": row["slot_index"], "appearance": row.get("appearance")}
            for key, frame in gold.items() for row in frame["inventory_detections"] if row["item_id"] is None
        ],
        "chip_stack_counts": dict(sorted(Counter(
            row["count"] for frame in gold.values() for row in frame["inventory_detections"] if "count" in row
        ).items())),
    }
    frames = {key: _read_frame(root, key) for key in partitions[cohort]}
    for name, (factory, thresholds) in METHODS.items():
        recognizer = factory(templates, **thresholds)
        appearances, gates = [], {}
        withheld_checks = Counter()
        localized = 0
        # Development open-set check: temporarily withhold the query identity's reference.
        withheld = {
            item_id: factory({key: value for key, value in templates.items() if key != item_id}, **thresholds)
            for item_id in templates
        } if cohort == "development" else {}
        for key, (image, slots, visible) in frames.items():
            predictions = inventory_records(image, slots, recognizer)
            by_slot = {row["slot_index"]: row["item_id"] for row in predictions}
            gate = frame_inventory_gate(visible, list(by_slot.values()))
            gates[key] = {"coverage": gold[key]["coverage"]["inventory_detections"], **gate}
            if gates[key]["coverage"] not in REVIEWED:
                continue
            for annotation in gold[key]["inventory_detections"]:
                if annotation["visibility"] != "clear":
                    continue
                identity = annotation["item_id"]
                slot = _matched_slot(annotation, slots)
                localized += slot is not None
                predicted = by_slot[slot.slot_index] if slot else None
                appearances.append(Appearance(key, annotation["slot_index"], identity, predicted))
                if slot and (item_id := expected.get(identity)) in withheld:
                    accepted = withheld[item_id].recognize(image.crop(slot.bbox)) is not None
                    withheld_checks.update(total=1, accepted=accepted)
        output["methods"][name] = {
            "thresholds": thresholds,
            "identities": identity_metrics(appearances, expected),
            "appearances": [asdict(row) for row in appearances],
            "localized_annotation_slots": _ratio(localized, len(appearances)),
            "inventory_gate": {
                "blocked": _ratio(sum(gate["blocked"] for gate in gates.values()), len(gates)),
                "hidden": sum(not gate["strip_visible"] for gate in gates.values()),
                "unidentified": sum(gate["unidentified_slots"] > 0 for gate in gates.values()),
                "duplicate": sum(bool(gate["duplicate_ids"]) for gate in gates.values()),
                "frames": gates,
            },
        }
        if withheld:
            output["methods"][name]["withheld_reference_accepts"] = _ratio(
                withheld_checks["accepted"], withheld_checks["total"],
            )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "held_out"), required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    payload = json.dumps(evaluate(ROOT, args.split), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
