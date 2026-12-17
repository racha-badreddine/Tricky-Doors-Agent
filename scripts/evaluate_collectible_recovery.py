"""Compare collectible grounding on fixtures or recorded phone screenshots."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from PIL import Image

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.box_filter import BoxFilterConfig, filter_world
from tricky_doors.perception.collectibles import CollectibleRecoveryConfig, collectible_key
from tricky_doors.perception.grounding_dino import DINO_BATCH_SIZE, GroundingDinoBackend
from tricky_doors.perception.hud_guard import HudFilterConfig
from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer, QwenSceneResponseError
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


def score(rows, labels, targets, seconds):
    candidates = _deduplicate([row for row in rows if collectible_key(row.label) in labels])
    if targets is None:
        return {"candidate_count": len(candidates), "seconds": seconds, "candidates": [obj.record() for obj in candidates]}
    matched = set()
    hits = []
    for obj in candidates:
        index = next((idx for idx, target in enumerate(targets)
                      if idx not in matched and target.contains_point(obj.tap_point)), None)
        hits.append(index is not None)
        if index is not None:
            matched.add(index)
    return {
        "top_tap_hits": hits[0] if hits else False,
        "false_tap_candidates": len(hits) - sum(hits),
        "abstained": not hits,
        "target_count": len(targets),
        "targets_recalled": len(matched),
        "seconds": seconds,
        "candidates": [obj.record() for obj in candidates],
    }


def evaluate(pipeline, image, labels, targets, synchronize, memory=None):
    timings = {}
    peaks = {}
    reset_stages = {"combined", "full_frame", "tiles"}

    @contextmanager
    def timed(name):
        synchronize()
        if memory and name in reset_stages:
            memory.reset()
        started = perf_counter()
        try:
            yield
        finally:
            synchronize()
            timings[name] = timings.get(name, 0.0) + perf_counter() - started
            if memory and (name in reset_stages or name == "qwen"):
                peaks[name] = memory.read()

    geometry = ScreenGeometry(image.size)
    pipeline.stage = timed
    prediction = None
    error = None
    try:
        with timed("combined"):
            prediction = filter_world(pipeline.predict(image), geometry, BoxFilterConfig(enabled=True))
    except QwenSceneResponseError as exc:
        error = str(exc)
        attempts = exc.attempts
        _, _, _, masks = pipeline._inspect_hud(image)
    else:
        attempts = prediction.records.get("qwen_scene_attempts", [])
        masks = prediction.records["excluded_ui_regions"]
    clear = pipeline._world_clearance(image.size, masks, [], "comparison")
    masked = _masked_world(image, masks)
    qwen_rows = [
        GroundedObject(row["label"], tuple(row["bbox"]), None, provenance="qwen", label_status="supported")
        for row in (prediction.records.get("direct_grounding", {}).get("candidates", ()) if prediction else ())
    ]

    def visible(rows):
        return [obj for obj in rows if obj.label_status == "supported" and clear(obj) and _non_hud_label(obj)]

    with timed("full_frame"):
        full = visible(pipeline._ground(masked, labels))
    regions = tile_regions(geometry.bounds)
    with timed("tiles"):
        tiles = [obj for region in regions for obj in visible(pipeline._ground(masked, labels, region))
                 if ScreenGeometry(image.size, region).contains_point(obj.tap_point)]
    result = {
        "direct_qwen": {"error": error, "seconds": timings["qwen"]}
        if error else score(visible(qwen_rows), labels, targets, timings["qwen"]),
        "full_frame_dino": score(full, labels, targets, timings["full_frame"]),
        "tile_dino": score(tiles, labels, targets, timings["tiles"]),
        "combined": score(prediction.world, labels, targets, timings["combined"])
        if prediction else {"error": error, "seconds": timings["combined"]},
        "direct_audit": prediction.records.get("direct_grounding") if prediction else None,
        "combined_audit": prediction.records["collectible_recovery"] if prediction else None,
        "qwen_attempts": attempts,
    }
    batches = (len(labels) + DINO_BATCH_SIZE - 1) // DINO_BATCH_SIZE
    budget = prediction.records["collectible_recovery"]["budget"] if prediction else {}
    for arm, stage, qwen, dino in (
        ("direct_qwen", "qwen", len(attempts), 0),
        ("full_frame_dino", "full_frame", 0, batches),
        ("tile_dino", "tiles", 0, len(regions) * batches),
        ("combined", "combined", len(attempts), budget.get("dino_batches", 0)),
    ):
        result[arm]["calls"] = {"qwen_generations": qwen, "dino_batches": dino}
        result[arm]["gpu_peak_bytes"] = peaks.get(stage)
    return result


def load_recordings(manifest, suite):
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if data["schema_version"] != 1 or data["query_labels"] != ["key"]:
        raise ValueError("Expected a version 1 phone manifest with a fixed key prompt.")
    directory = manifest.resolve().parent
    cases = []
    for row in data["cases"]:
        selected = (row["key_visibility"] == "occluded" if suite == "occlusion"
                    else row["four_way" if suite == "collectibles" else "puzzle_replay"])
        if not selected:
            continue
        path = (directory / row["image"]).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise ValueError(f"Invalid image path for {row['id']}: {row['image']}")
        if suite == "collectibles" and row["key_visibility"] not in {"clear", "absent"}:
            raise ValueError(f"Four-way scoring requires clear or absent key ground truth: {row['id']}")
        cases.append({**row, "path": path})
    if not cases:
        raise ValueError(f"No recordings selected for {suite}.")
    return cases, tuple(data["query_labels"])


def build_pipeline(device):
    return TwoStagePerceiver(
        QwenSceneAnalyzer(device, visual_tokens=640, direct_grounding=True), GroundingDinoBackend(device),
        RefinementConfig(), retry_missed=2,
        hud_filter=HudFilterConfig(enabled=True), collectible_recovery=CollectibleRecoveryConfig(enabled=True),
    )


def evaluate_recording(pipeline, row, labels, synchronize, memory=None):
    with Image.open(row["path"]) as screenshot:
        image = screenshot.convert("RGB")
    if tuple(row["image_size"]) != image.size:
        raise ValueError(f"Frame dimensions differ from manifest: {row['id']}")
    boxes = [item["bbox"] for item in row["collectibles"] if item["label"] in labels]
    if bool(boxes) != (row["key_visibility"] == "clear"):
        raise ValueError(f"Inconsistent key annotations: {row['id']}")
    targets = (None if row["key_visibility"] == "occluded"
               else tuple(ScreenGeometry(image.size, tuple(box)) for box in boxes))
    return {"case": row["id"], "key_visibility": row["key_visibility"], "target_bboxes": boxes,
            **evaluate(pipeline, image, labels, targets, synchronize, memory)}


def evaluate_puzzles(cases, device):
    from tricky_doors.perception.model_observe import ModelPerceiver, ObservationUnavailable

    adapters = {}
    results = []
    for row in cases:
        if row["run"] not in adapters:
            adapters[row["run"]] = ModelPerceiver(device=device, inventory_method="phash")
        adapter = adapters[row["run"]]
        started = perf_counter()
        observation = None
        error = None
        try:
            observation = adapter.observe(row["path"], row["step"])
        except (ObservationUnavailable, QwenSceneResponseError) as exc:
            error = str(exc)
        extraction = adapter.last_puzzle_extraction
        observed = observation.puzzle_kind if observation else None
        results.append({
            "case": row["id"], "annotated_presence": row["puzzle_presence"], "annotated_family": row["puzzle_family"],
            "observed_kind": observed,
            "presence_correct": observation is not None and bool(observed) == row["puzzle_presence"],
            "extraction": {"kind": extraction.kind, "status": extraction.status, "reason": extraction.reason}
            if extraction else None,
            "inference": adapter.last_inference, "error": error, "seconds": perf_counter() - started,
        })
    return {"suite": "puzzles", "profile": "baseline", "device": device, "cases": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--manifest", type=Path, help="Evaluate an annotated phone recording manifest.")
    parser.add_argument("--suite", choices=("collectibles", "occlusion", "puzzles"), default="collectibles")
    parser.add_argument("--list", action="store_true", help="List the selected cases without loading models.")
    args = parser.parse_args()
    recordings, labels = (load_recordings(args.manifest, args.suite) if args.manifest is not None else ([], ()))
    if args.manifest is None and args.suite != "collectibles":
        parser.error("This suite requires --manifest")
    if args.list:
        print(json.dumps([row["id"] for row in recordings] if args.manifest else CASES, indent=2))
        return
    if args.suite == "puzzles":
        print(json.dumps(evaluate_puzzles(recordings, args.device), indent=2))
        return

    import torch

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    pipeline = build_pipeline(args.device)
    results = []
    with pipeline.analyzer.resident():
        if recordings:
            for row in recordings:
                results.append(evaluate_recording(pipeline, row, labels, synchronize))
        else:
            for path, fixture_labels, object_id in CASES:
                annotations = ROOT / "fixtures/labels/world01" / f"{path}.json"
                data = json.loads(annotations.read_text(encoding="utf-8"))
                with Image.open(ROOT / data["image"]) as screenshot:
                    image = screenshot.convert("RGB")
                assert tuple(data["image_size"]) == image.size
                target = next(row["bbox"] for row in data["objects"] if row["id"] == object_id) if object_id else None
                targets = (ScreenGeometry(image.size, tuple(target)),) if target else ()
                results.append({"fixture": path, "target_bbox": target,
                                **evaluate(pipeline, image, fixture_labels, targets, synchronize)})
    key = "cases" if recordings else "fixtures"
    print(json.dumps({"qwen_resident": True, "device": args.device, key: results}, indent=2))


if __name__ == "__main__":
    main()
