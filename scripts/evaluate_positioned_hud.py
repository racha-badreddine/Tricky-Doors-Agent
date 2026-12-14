"""Replay current HUD detection and spatial world exclusion over frozen World 01 predictions."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

from evaluate_live_box_filter import _object
from evaluate_perception import _center_counts, _center_summary, _match, _summary, _truth
from evaluate_world01_colab import IOU, LABELS, SCREENSHOTS, prediction_folder, selected_images
from PIL import Image
from world01_experiment_protocol import validate_dataset

from tricky_doors.perception.hud import inspect_hud, inspect_positioned_hud
from tricky_doors.perception.hud_guard import HudFilterConfig, hud_box_rejection
from tricky_doors.perception.two_stage import _hud_clearance

_UI_ALIASES = {"back_inactive": "back", "shop_inactive": "currency_plus"}
_ANNOTATED_ROLES = {"menu", "hint", "back", "currency_hud", "currency_plus", "inventory_strip"}


def evaluate(bundle: ZipFile, root: Path) -> dict:
    freeze = json.loads(bundle.read("freeze.json"))
    validate_dataset(root, freeze["dataset"])
    limit = HudFilterConfig().overlap_fraction
    geometry, hud, truth = {}, {}, {}
    ui_scores = {mode: Counter() for mode in ("before", "after")}
    roles = {mode: Counter() for mode in ("before", "after")}
    for key in freeze["dataset"]["reviewed"]:
        gold = json.loads((root / LABELS / Path(key).with_suffix(".json")).read_bytes())
        truth[key] = gold
        with Image.open(root / SCREENSHOTS / key) as source:
            image = source.convert("RGB")
        geometry[key] = image.size
        boxes = hud[key] = {}
        for mode, detect in (("before", inspect_hud), ("after", inspect_positioned_hud)):
            ui, items, _ = detect(image)
            boxes[mode] = [obj.bbox for obj in ui + (items if mode == "after" else [])]
            roles[mode].update(obj.label for obj in ui)
            reviewed = [row for row in _truth(gold, "ui") if row["id"] in _ANNOTATED_ROLES]
            predictions = [dict(obj.record(), label=_UI_ALIASES.get(obj.label, obj.label))
                           for obj in ui if _UI_ALIASES.get(obj.label, obj.label) in _ANNOTATED_ROLES]
            counts, _ = _match(predictions, reviewed, IOU, semantic=True)
            ui_scores[mode].update(counts)

    report = {"iou": IOU, "hud_overlap_fraction": limit, "hud_roles": roles,
              "reviewed_phone_hud": {mode: _summary(values) for mode, values in ui_scores.items()}, "world": {}}
    for mode in ("updated", "v1"):
        with ZipFile(BytesIO(bundle.read(f"retrospective/{mode}.zip"))) as variant:
            manifest = json.loads(variant.read("run.json"))
            archived = {key: json.loads(variant.read((prediction_folder(key) / "prediction.json").as_posix()))["detections"]
                        for key in selected_images(manifest)}
        assert set(archived) == set(truth)
        report["world"][mode] = groups = {}
        for scope in ("complete", "partial"):
            centers = {version: Counter() for version in ("before", "after")}
            matches = {version: Counter() for version in ("before", "after")}
            changes = Counter()
            screens = 0
            for key, rows in archived.items():
                if truth[key]["coverage"]["objects"] != scope:
                    continue
                screens += 1
                old_clear = _hud_clearance(geometry[key], hud[key]["before"])
                new_regions = tuple(hud[key]["after"])
                expected = _truth(truth[key], "world")
                before = [row for row in rows if old_clear(_object(row))]
                after = []
                for row in rows:
                    rejection = hud_box_rejection(tuple(row["bbox"]), new_regions, limit, source="archive")
                    if rejection is None:
                        after.append(row)
                    else:
                        changes[rejection["reason"]] += 1
                changes["new_rejections"] += sum(row not in after for row in before)
                changes["new_candidates"] += sum(row not in before for row in after)
                for version, guesses in (("before", before), ("after", after)):
                    centers[version].update(_center_counts(guesses, expected))
                    counts, _ = _match(guesses, expected, IOU, semantic=False)
                    matches[version].update(counts)
            groups[scope] = {"screens": screens, "decisions": changes, **{
                version: {**_center_summary(centers[version]), "geometry": _summary(matches[version])}
                for version in centers
            }}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as bundle:
        print(json.dumps(evaluate(bundle, Path(__file__).resolve().parents[1]), indent=2))


if __name__ == "__main__":
    main()
