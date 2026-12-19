"""Compare the previous and revised Qwen3 pipelines on genuine screenshots using one GPU."""

import argparse
import hashlib
import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from time import perf_counter
from types import ModuleType
from zipfile import ZipFile

from PIL import Image

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.box_filter import BoxFilterConfig, filter_world
from tricky_doors.perception.collectibles import CollectibleRecoveryConfig, collectible_key
from tricky_doors.perception.hud_guard import HudFilterConfig
from tricky_doors.perception.puzzle_recognition import recognize_puzzle
from tricky_doors.perception.qwen3 import QWEN3_REVISIONS, Qwen3Analyzer, Qwen3Pipeline
from tricky_doors.perception.scene_analysis import SceneJSONError
from tricky_doors.perception.two_stage import _iou

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "e2dd3ef076da2efb74761e00f982b1d160a66352"
DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
SMOKE_SHA256 = "6775e5f57c6f99e1d1315b2dacb943d97304ec68dfba4f0bff7d54a442c6de83"


def baseline_pipeline():
    # Use the exact prior prompt, limits and fallback behavior from Git instead of a second copy.
    def load(filename):
        path = f"{BASELINE}:src/tricky_doors/perception/{filename}.py"
        source = subprocess.check_output(["git", "show", path], cwd=ROOT)
        module = ModuleType(f"tricky_doors.perception.baseline_{filename}")
        sys.modules[module.__name__] = module
        exec(compile(source, path, "exec"), module.__dict__)
        return module

    baseline = load("qwen3")
    baseline.parse_analysis = load("scene_analysis").parse_analysis
    return baseline


def measure(analyzer, pipeline, bitmap, reference, legacy_parser=None):
    torch, _, _, device = analyzer.load()
    original_generate = analyzer.generate
    calls = []

    def record(image, prompt, limit, attempt):
        # The old named fallback never added its attempt to pipeline.attempts.
        attempt.setdefault("stage", "named")
        attempt.setdefault("max_new_tokens", limit)
        calls.append(attempt)
        started = perf_counter()
        try:
            result = original_generate(image, prompt, limit, attempt)
        except RuntimeError as exc:
            attempt["error"] = {"kind": "generation_failed", "message": str(exc)}
            raise
        finally:
            attempt.setdefault("seconds", perf_counter() - started)
        attempt["raw_response"] = result
        if legacy_parser is not None:
            try:
                _, objects, _ = legacy_parser(result, ScreenGeometry(image.size),
                                              recovery=attempt["stage"] == "recovery",
                                              allow_empty=attempt["stage"] == "retry")
            except SceneJSONError as exc:
                attempt["parse_status"] = exc.kind
            else:
                attempt.update(parse_status="complete", valid_boxes=len(objects))
        return result

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    analyzer.generate = record
    try:
        prediction = pipeline.predict(bitmap)
    except (SceneJSONError, RuntimeError) as exc:
        error, prediction = str(exc), None
    else:
        error = None
    finally:
        analyzer.generate = original_generate
    torch.cuda.synchronize(device)
    seconds = perf_counter() - started
    world = []
    puzzle = None
    geometry = ScreenGeometry(bitmap.size)
    if prediction is not None:
        prediction = filter_world(prediction, geometry, BoxFilterConfig(enabled=True))
        world = prediction.world
        puzzle = recognize_puzzle(bitmap, prediction.records, (obj.label for obj in world)).kind
    keys = []
    for obj in world:
        if collectible_key(obj.label) != "key":
            continue
        candidate = {"bbox": obj.bbox}
        if reference is not None:
            x1, y1, x2, y2 = reference
            x, y = obj.tap_point
            candidate.update(center_in_reference=x1 <= x < x2 and y1 <= y < y2,
                             iou=round(_iou(obj.bbox, reference), 4))
        keys.append(candidate)
    return {
        "success": prediction is not None, "error": error, "actionable_boxes": len(world),
        "puzzle_kind": puzzle, "key_reference": reference, "key_candidates": keys,
        "seconds": round(seconds, 3), "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "model_calls": sum(bool(call.get("invoked")) for call in calls),
        "retry_calls": sum(call["stage"] == "retry" and bool(call.get("invoked")) for call in calls),
        "generated_tokens": sum(call.get("output_tokens", 0) for call in calls), "attempts": calls,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smoke_zip", type=Path, help="original live-qwen-smoke-input.zip")
    parser.add_argument("--model", choices=QWEN3_REVISIONS, default=DEFAULT_MODEL)
    parser.add_argument("--room-frame", type=Path, action="append", default=[], help="genuine room overview")
    parser.add_argument("--room-visual-tokens", type=int, help="optional extra revised trial on room frames only")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args(argv)
    if args.room_visual_tokens is not None and (not args.room_frame or not 128 <= args.room_visual_tokens < 640):
        parser.error("--room-visual-tokens needs --room-frame and a cap from 128 to 639")
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    archive_bytes = args.smoke_zip.read_bytes()
    if hashlib.sha256(archive_bytes).hexdigest() != SMOKE_SHA256:
        parser.error("smoke ZIP checksum differs from the original December 16 upload")
    with ZipFile(BytesIO(archive_bytes)) as archive:
        key = Image.open(BytesIO(archive.read("key.png"))).convert("RGB")
        puzzle = Image.open(BytesIO(archive.read("puzzle.png"))).convert("RGB")
    if key.size != (2340, 1080) or puzzle.size != key.size:
        parser.error("expected the original 2340x1080 phone screenshots")
    # Manually inspected key on obs_0007 from the genuine December 16 recording.
    frames = [("key.png", key, (898, 710, 993, 833)), ("puzzle.png", puzzle, None)]
    for path in args.room_frame:
        with Image.open(path) as image:
            frames.append((str(path), image.convert("RGB"), None))

    baseline = baseline_pipeline()
    analyzer = Qwen3Analyzer(args.model, "cuda", 640)
    options = {"hud_filter": HudFilterConfig(enabled=True), "inventory_recognizer": None,
               "collectible_recovery": CollectibleRecoveryConfig(enabled=True)}
    prior = baseline.Qwen3Pipeline(analyzer, **options)
    revised = Qwen3Pipeline(analyzer, box_filter=BoxFilterConfig(enabled=True), **options)
    torch, processor, model, device = analyzer.load()
    vision = processor.image_processor
    original_size = vision.size.copy()
    print(json.dumps({"model": args.model, "model_revision": analyzer.revision, "baseline_revision": BASELINE,
                      "gpu": torch.cuda.get_device_name(device), "dtype": str(model.dtype)}), flush=True)
    for repeat in range(args.repeats):
        for index, (name, bitmap, reference) in enumerate(frames):
            profiles = [("baseline", prior, 640), ("revised", revised, 640)]
            if index >= 2 and args.room_visual_tokens is not None:
                profiles.append(("revised_room_cap", revised, args.room_visual_tokens))
            if (repeat + index) % 2:
                profiles.reverse()
            for profile, pipeline, cap in profiles:
                vision.size = {**original_size, "longest_edge": cap * (vision.patch_size * vision.merge_size)**2}
                try:
                    row = measure(analyzer, pipeline, bitmap, reference,
                                  baseline.parse_native if profile == "baseline" else None)
                finally:
                    vision.size = original_size
                print(json.dumps({"frame": name, "profile": profile, "visual_token_limit": cap,
                                  "repeat": repeat + 1, **row}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
