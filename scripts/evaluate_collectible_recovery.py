"""Compare collectible tap proposals on three reviewed World 01 fixtures."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from PIL import Image

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.box_filter import BoxFilterConfig, filter_world
from tricky_doors.perception.collectibles import CollectibleRecoveryConfig, collectible_key
from tricky_doors.perception.grounding_dino import GroundingDinoBackend
from tricky_doors.perception.hud_guard import HudFilterConfig
from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer
from tricky_doors.perception.refinement import RefinementConfig
from tricky_doors.perception.small_objects import tile_regions
from tricky_doors.perception.two_stage import GroundedObject, TwoStagePerceiver, _deduplicate, _masked_world, _non_hud_label

ROOT = Path(__file__).resolve().parents[1]
# Object IDs are used only for scoring. All crop positions come from the screenshot geometry.
CASES = (
    ("living_room/window_box/open_magnet_visible", ("magnet",), "magnet"),
    ("living_room/window_box/open_recess_covered", ("magnet",), None),
    ("living_room/sofa_pillows/purple_chip_visible", ("chip", "token"), "purple_chip"),
)


def score(rows, labels, truth, seconds):
    candidates = _deduplicate([row for row in rows if collectible_key(row.label) in labels])
    hits = [truth is not None and truth.contains_point(obj.tap_point) for obj in candidates]
    return {
        "top_tap_hits": hits[0] if hits else False,
        "false_tap_candidates": len(hits) - sum(hits),
        "abstained": not hits,
        "seconds": seconds,
        "candidates": [obj.record() for obj in candidates],
    }


def evaluate(pipeline, image, labels, truth, synchronize):
    timings = {}

    @contextmanager
    def timed(name):
        synchronize()
        started = perf_counter()
        try:
            yield
        finally:
            synchronize()
            timings[name] = timings.get(name, 0.0) + perf_counter() - started

    geometry = ScreenGeometry(image.size)
    pipeline.stage = timed
    with timed("combined"):
        prediction = filter_world(pipeline.predict(image), geometry, BoxFilterConfig(enabled=True))
    masks = prediction.records["excluded_ui_regions"]
    clear = pipeline._world_clearance(image.size, masks, [], "comparison")
    masked = _masked_world(image, masks)
    qwen_rows = [
        GroundedObject(row["label"], tuple(row["bbox"]), None, provenance="qwen", label_status="supported")
        for row in prediction.records.get("direct_grounding", {}).get("candidates", ())
    ]

    def visible(rows):
        return [obj for obj in rows if obj.label_status == "supported" and clear(obj) and _non_hud_label(obj)]

    with timed("full_frame"):
        full = visible(pipeline._ground(masked, labels))
    with timed("tiles"):
        tiles = [obj for region in tile_regions(geometry.bounds) for obj in visible(pipeline._ground(masked, labels, region))
                 if ScreenGeometry(image.size, region).contains_point(obj.tap_point)]
    return {
        "direct_qwen": score(visible(qwen_rows), labels, truth, timings["qwen"]),
        "full_frame_dino": score(full, labels, truth, timings["full_frame"]),
        "tile_dino": score(tiles, labels, truth, timings["tiles"]),
        "combined": score(prediction.world, labels, truth, timings["combined"]),
        "direct_audit": prediction.records.get("direct_grounding"),
        "combined_audit": prediction.records["collectible_recovery"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--list", action="store_true", help="List the fixed fixtures without loading models.")
    args = parser.parse_args()
    if args.list:
        print(json.dumps(CASES, indent=2))
        return

    import torch

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    analyzer = QwenSceneAnalyzer(args.device, visual_tokens=640, direct_grounding=True)
    pipeline = TwoStagePerceiver(
        analyzer, GroundingDinoBackend(args.device), RefinementConfig(), retry_missed=2,
        hud_filter=HudFilterConfig(enabled=True), collectible_recovery=CollectibleRecoveryConfig(enabled=True),
    )
    results = []
    with analyzer.resident():
        for path, labels, object_id in CASES:
            annotations = ROOT / "fixtures/labels/world01" / f"{path}.json"
            data = json.loads(annotations.read_text(encoding="utf-8"))
            with Image.open(ROOT / data["image"]) as screenshot:
                image = screenshot.convert("RGB")
            assert tuple(data["image_size"]) == image.size
            target = next(row["bbox"] for row in data["objects"] if row["id"] == object_id) if object_id else None
            truth = ScreenGeometry(image.size, tuple(target)) if target else None
            results.append({"fixture": path, "target_bbox": target, **evaluate(pipeline, image, labels, truth, synchronize)})
    print(json.dumps({"qwen_resident": True, "device": args.device, "fixtures": results}, indent=2))


if __name__ == "__main__":
    main()
