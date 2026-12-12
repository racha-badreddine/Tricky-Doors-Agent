"""Profile the existing Observation adapter on real fixture captures with real models."""

from __future__ import annotations

import gc
import json
from contextlib import ExitStack
from functools import partial
from pathlib import Path

from evaluate_inventory_identity import ENROLLMENT, _references
from evaluate_world01_colab import SCREENSHOTS, write_json
from world01_experiment_protocol import fingerprint, label_bytes, read, source_lock, validate_dataset

from tricky_doors.perception.experiments import FrameProfiler
from tricky_doors.perception.inventory_identity import PerceptualHashInventoryRecognizer
from tricky_doors.perception.model_observe import ModelPerceiver, ObservationUnavailable
from tricky_doors.perception.qwen_scene import QwenSceneResponseError
from tricky_doors.perception.refinement import RefinementConfig

SCENES = {
    "living_room_overview": "living_room/overview/dark_empty_inventory.jpg",
    "kitchen_overview": "kitchen/overview/fridge_open_bin_visible.jpg",
}
QUERIES = ("living_room/overview/lit_bottle_and_chair_leg.jpg", "kitchen/overview/fridge_closed.jpg")


def smoke(root: Path, results: Path, environment: dict) -> None:
    import torch

    plan = read(results / "freeze.json")
    if plan["source"] != source_lock(root):
        raise ValueError("Smoke test source differs from the frozen plan.")
    validate_dataset(root, plan["dataset"])
    output = results / "smoke.json"
    if "updated" not in plan["active"]:
        write_json(output, {"status": "skipped", "reason": plan["skips"]["updated"]})
        return
    from run_world01_experiments import completed

    inferred = results / "retrospective/updated"
    manifest = read(inferred / "run.json")
    if (manifest["plan_sha256"] != fingerprint(plan)
            or not any(completed(inferred, key, manifest) for key in plan["dataset"]["reviewed"])):
        raise ValueError("Run fresh updated Qwen+DINO inference before the Observation smoke test.")
    if set(QUERIES) & (set(SCENES.values()) | set(ENROLLMENT)):
        raise ValueError("Smoke query was used for reference enrollment.")

    # Enroll inventory from reference annotations only. No query annotations are passed to the adapter.
    gold = {key: json.loads(label_bytes(root, key)) for key in ENROLLMENT}
    templates, _, enrollment = _references(root, gold)
    report = {"environment": environment, "models": manifest["models"], "scene_references": SCENES,
              "inventory_references": enrollment, "warmup": [], "frames": [], "status": "running"}
    updated = plan["config"]["updated"]
    adapter = ModelPerceiver(device="cuda", visual_tokens=updated["visual_tokens"], identity_mode="manual")
    adapter.pipeline.grounder.box_threshold = updated["box_threshold"]
    adapter.pipeline.grounder.text_threshold = updated["text_threshold"]
    adapter.pipeline.refinement = RefinementConfig(updated["crop_padding"])
    adapter.pipeline.max_refinements = updated["max_refinements"]
    adapter.pipeline.retry_missed = updated["retry_missed"]
    adapter.pipeline.inventory_recognizer = PerceptualHashInventoryRecognizer(templates)
    for identity, image in SCENES.items():
        adapter.scenes.register(root / SCREENSHOTS / image, identity)
    profiler = FrameProfiler(torch.cuda)
    adapter.stage = adapter.pipeline.stage = profiler.stage

    try:
        with ExitStack() as stack:
            def load():
                with profiler.stage("load_dino"):
                    adapter.pipeline.grounder._load()
                stack.callback(setattr, adapter.pipeline.grounder, "_model", None)
                with profiler.stage("load_qwen"):
                    stack.enter_context(adapter.pipeline.analyzer.resident())

            _, report["model_loading"] = profiler.measure(load)
            for step, key in enumerate(QUERIES):
                path = root / SCREENSHOTS / key
                observe = partial(adapter.observe, path, step)
                # Warm the real path separately, including any conservative abstention.
                try:
                    _, warmup_profile = profiler.measure(observe)
                    report["warmup"].append({"image": key, "profile": warmup_profile})
                except (ObservationUnavailable, QwenSceneResponseError) as exc:
                    report["warmup"].append({"image": key, "reason": str(exc), "profile": profiler.last_profile})
                try:
                    observation, profile = profiler.measure(observe)
                    report["frames"].append({"image": key, "status": "observed",
                                             "observation": observation.model_dump(mode="json"), "profile": profile})
                except (ObservationUnavailable, QwenSceneResponseError) as exc:
                    report["frames"].append({"image": key, "status": "abstained", "type": type(exc).__name__,
                                             "reason": str(exc), "profile": profiler.last_profile})
                write_json(output, report)
        report["status"] = "complete"
    except Exception as exc:
        report.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        write_json(output, report)
        gc.collect()
        torch.cuda.empty_cache()
