"""Checkpoint small, independently selectable real-model integration checks."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from zipfile import ZipFile

from evaluate_world01_colab import SCREENSHOTS, write_json
from PIL import Image
from world01_experiment_protocol import CONFIG, fingerprint, read, source_lock, validate_dataset

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.experiments import FrameProfiler
from tricky_doors.perception.hotspot_history import HotspotContext, HotspotFrame, HotspotHistory, HotspotHistoryInput
from tricky_doors.perception.model_observe import ModelPerceiver, ObservationUnavailable
from tricky_doors.perception.puzzle_state import PuzzleEvidence, extract_puzzle
from tricky_doors.perception.qwen_scene import QwenSceneResponseError
from tricky_doors.perception.refinement import RefinementConfig
from tricky_doors.perception.tap_candidates import generate_tap_candidates
from tricky_doors.perception.targeted_inspection import InspectionRequest

KITCHEN = "kitchen/overview/fridge_closed.jpg"
LIT = "living_room/overview/lit_bottle_and_chair_leg.jpg"
DARK = "living_room/overview/dark_empty_inventory.jpg"
ROPE = "living_room/overview/lit_with_rope.jpg"
AQUARIUM = "living_room/aquarium/three_chips_in_inventory.jpg"
QUEENS = "living_room/chessboard/active.jpg"
KEYPAD = "kitchen/microwave_keypad/nine_button_panel.jpg"
SYNTHETIC_SLIDING = "synthetic_numeric_sliding_on_kitchen_hud"
FRAMES = {
    "registration": (KITCHEN,),
    "revisits": (KITCHEN, LIT, DARK, KITCHEN),
    "hotspots": (LIT, ROPE),
    "tap_candidates": (LIT, ROPE),
    "targeted": (AQUARIUM,),
    "puzzle": (QUEENS, KEYPAD, SYNTHETIC_SLIDING),
}
SMOKE_CASES = tuple(FRAMES)
_ATTEMPT = re.compile(r"attempt-\d{4,}\.json")


def smoke_files(results: Path) -> list[Path]:
    directory = results / "smoke"
    manifest = directory / "manifest.json"
    if not manifest.is_file():
        return []
    return [manifest, *(path for case in SMOKE_CASES for path in _attempts(directory / case))]


def _attempts(directory: Path) -> list[Path]:
    return sorted(path for path in directory.glob("attempt-*.json") if _ATTEMPT.fullmatch(path.name))


def restore_smoke(root: Path, results: Path, export: Path) -> int:
    """Restore the smoke journal from the same outer archive used for recall."""
    with ZipFile(export) as bundle:
        if "smoke/manifest.json" not in bundle.namelist():
            return 0
        manifest = json.loads(bundle.read("smoke/manifest.json"))
        if (manifest["schema"] != 1 or manifest["source"] != source_lock(root)
                or manifest["dataset_sha256"] != fingerprint(read(results / "dataset.json"))):
            raise ValueError("Smoke export source or verified dataset does not match this run.")
        manifest_hash = fingerprint(manifest)
        pending = {}
        for name in bundle.namelist():
            parts = name.split("/")
            if name != "smoke/manifest.json" and not (
                len(parts) == 3 and parts[0] == "smoke" and parts[1] in SMOKE_CASES and _ATTEMPT.fullmatch(parts[2])
            ):
                continue
            data = json.loads(bundle.read(name))
            target = results / name
            if name != "smoke/manifest.json" and (
                data["case"] != parts[1] or data["manifest_sha256"] != manifest_hash
            ):
                raise ValueError(f"Smoke attempt does not match its case or manifest: {name}")
            if target.exists():
                if read(target) != data:
                    raise ValueError(f"Conflicting smoke checkpoint: {target}")
            else:
                pending[target] = data
        for target, data in pending.items():
            write_json(target, data)
        return len(pending)


def _synthetic_sliding(root: Path) -> Image.Image:
    import cv2
    import numpy as np

    with Image.open(root / SCREENSHOTS / KITCHEN) as background:
        pixels = np.asarray(background.convert("RGB")).copy()
    pixels[100:400, 400:700] = 22
    # This is a generated positive control, not a labeled game screenshot.
    for i, value in enumerate((1, 2, 3, 4, 5, 6, 7, 0, 8)):
        x, y = 406 + (i % 3) * 100, 106 + (i // 3) * 100
        pixels[y:y + 88, x:x + 88] = 218 if value else 94
        if value:
            (width, height), _ = cv2.getTextSize(str(value), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 3)
            cv2.putText(pixels, str(value), (x + (88 - width) // 2, y + (88 + height) // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 20, 20), 3, cv2.LINE_8)
    return Image.fromarray(pixels)


def _observed_frame(adapter: ModelPerceiver, image, key: str, step: int, profiler: FrameProfiler) -> dict:
    row = {"image": key, "step": step, "input": "synthetic_control" if key == SYNTHETIC_SLIDING else "real_fixture"}
    try:
        observation, profile = profiler.measure(lambda: adapter.observe(image, step))
        row.update(status="observed", observation=observation.model_dump(mode="json"), profile=profile)
    except (ObservationUnavailable, QwenSceneResponseError) as exc:
        inventory = exc.inventory if isinstance(exc, ObservationUnavailable) else None
        status = "hidden_inventory_abstention" if inventory and inventory.visibility == "unavailable" else "abstained"
        row.update(status=status, error=type(exc).__name__, reason=str(exc), profile=profiler.last_profile)
        if isinstance(exc, QwenSceneResponseError):
            row["responses"] = exc.attempts
    if adapter.last_identity_evidence:
        row["identity"] = asdict(adapter.last_identity_evidence)
    if adapter.last_puzzle_extraction:
        row["puzzle"] = asdict(adapter.last_puzzle_extraction)
    return row


def _puzzle_control(image: Path | Image.Image, key: str):
    # Fixed family cues measure pixel extraction independently of adapter outcomes.
    kind = {QUEENS: "queens", KEYPAD: "keypad", SYNTHETIC_SLIDING: "sliding"}[key]
    region = (400, 100, 700, 400) if key == SYNTHETIC_SLIDING else None
    evidence = PuzzleEvidence(kind, region)
    if isinstance(image, Path):
        with Image.open(image) as bitmap:
            return extract_puzzle(bitmap, evidence)
    return extract_puzzle(image, evidence)


def exercise(root: Path, case: str, adapter: ModelPerceiver, profiler: FrameProfiler, save: Callable[[dict], None]) -> dict:
    histories: dict[str, tuple[HotspotHistory, ...]] = {}
    if case in {"hotspots", "tap_candidates"}:
        # These fixture views are selected for stable room geometry. The actual
        # scene ID and all persistent hotspot IDs come from observations.
        adapter.hotspot_history_provider = lambda query: HotspotHistoryInput(
            HotspotContext(query.scene_id, "overview", "smoke_stable_room_geometry"), histories.get(query.scene_id, ()),
        )
    frames = []
    checks = {}
    controls = {}
    for step, key in enumerate(FRAMES[case]):
        image = _synthetic_sliding(root) if key == SYNTHETIC_SLIDING else root / SCREENSHOTS / key
        row = _observed_frame(adapter, image, key, step, profiler)
        frames.append(row)
        save(row)
        observation = row.get("observation")
        match = adapter.last_hotspot_match
        if case in {"hotspots", "tap_candidates"} and observation and match:
            scene = observation["scene_id"]
            if step == 0:
                histories[scene] = tuple(
                    HotspotHistory(hotspot["id"], association.current)
                    for hotspot, association in zip(observation["hotspots"], match.associations, strict=True)
                    if hotspot["kind"] != "ui"
                )
            else:
                previous = {record.hotspot_id: record for record in histories.get(scene, ())}
                world = [a for a in match.associations if a.current.kind != "ui"]
                checks["compatible_prior_world_boxes"] = len(previous)
                checks["matched_world_boxes"] = sum(a.status == "matched" for a in world)
                save({"event": "association", "step": step, "associations": [asdict(a) for a in world],
                      "reinspection": [asdict(r) for r in match.reinspection]})
                if case == "tap_candidates":
                    matches = [a for a in world if a.status == "matched"]
                    candidates = [{
                        "hotspot_id": a.hotspot_id,
                        "points": [asdict(c) for c in generate_tap_candidates(
                            a.current, previous[a.hotspot_id],
                            neighbors=[other.current for other in world if other is not a],
                        )],
                    } for a in matches]
                    save({"event": "tap_candidates", "step": step, "candidates": candidates})
                    checks["hotspots_with_historical_alternatives"] = sum(
                        len(candidate["points"]) > 1 and any(
                            point["origin"] in {"historical_center", "historical_only", "shared_overlap"}
                            for point in candidate["points"]
                        )
                        for candidate in candidates
                    )
        if case == "targeted":
            if observation is None:
                checks["localized_unique_candidate"] = False
                save({"event": "targeted_inspection", "step": step, "status": "blocked", "reason": row["status"]})
                continue
            with Image.open(image) as bitmap:
                geometry = ScreenGeometry(bitmap.size)
            frame = HotspotFrame(
                HotspotContext(observation["scene_id"], "aquarium_close_up", "current_frame"),
                geometry, step,
            )
            request = InspectionRequest(frame, target="small gold key inside the aquarium")
            inspection, profile = profiler.measure(partial(adapter.inspect_target, image, request))
            save({"event": "targeted_inspection", "step": step, "result": asdict(inspection), "profile": profile})
            checks["localized_unique_candidate"] = inspection.status == "found"
        if case == "puzzle":
            result, profile = profiler.measure(partial(_puzzle_control, image, key))
            controls[key] = result
            save({"event": "classical_puzzle_control", "image": key, "input": row["input"],
                  "result": asdict(result), "profile": profile})
    observations = [row.get("observation") for row in frames]
    if case == "registration":
        identity = frames[0].get("identity", {})
        checks = {"registered_scene": (identity.get("scene") or {}).get("status") == "registered",
                  "registered_items": sum(item["status"] == "registered"
                                          for item in identity.get("inventory", {}).get("items", []))}
    elif case == "revisits":
        first, lit, dark, revisit = observations
        checks = {
            "separate_views": bool(first and lit and first["scene_id"] != lit["scene_id"]),
            "lighting_revisit": bool(lit and dark and lit["scene_id"] == dark["scene_id"]),
            "exact_scene_revisit": bool(first and revisit and first["scene_id"] == revisit["scene_id"]),
            "same_inventory_on_exact_revisit": bool(first and revisit and first["inventory"]
                                                    and {item["id"] for item in first["inventory"]}
                                                    == {item["id"] for item in revisit["inventory"]}),
        }
    elif case == "puzzle":
        checks = {
            "occupied_queens_geometry": controls[QUEENS].reason == "occupied_queens_layout",
            "hidden_queens_inventory_safe": bool(
                observations[0] and observations[0]["puzzle_kind"] == "queens"
                and observations[0]["puzzle_state"] is None and not observations[0]["inventory_known"]
                and not observations[0]["inventory"]
            ),
            "keypad_geometry_only": controls[KEYPAD].reason == "no_keypad_solver",
            "synthetic_sliding_control_ready": controls[SYNTHETIC_SLIDING].status == "ready",
            "synthetic_sliding_observation_ready": bool(
                observations[2] and observations[2]["puzzle_kind"] == "sliding"
            ),
        }
    return {"outcome": "demonstrated" if checks and all(checks.values()) else "inconclusive",
            "checks": checks, "observation_statuses": [row["status"] for row in frames]}


@contextmanager
def model_runtime(root: Path, config: dict):
    import gc

    import torch

    profiler = FrameProfiler(torch.cuda)
    adapter = ModelPerceiver(device="cuda", visual_tokens=config["visual_tokens"], identity_mode="online")
    pipeline = adapter.pipeline
    pipeline.grounder.box_threshold = config["box_threshold"]
    pipeline.grounder.text_threshold = config["text_threshold"]
    pipeline.refinement = RefinementConfig(config["crop_padding"])
    pipeline.max_refinements = config["max_refinements"]
    pipeline.retry_missed = config["retry_missed"]
    pipeline.stage = profiler.stage
    try:
        with ExitStack() as stack:
            def load():
                with profiler.stage("load_dino"):
                    pipeline.grounder._load()
                stack.callback(setattr, pipeline.grounder, "_model", None)
                with profiler.stage("load_qwen"):
                    stack.enter_context(pipeline.analyzer.resident())

            _, loading = profiler.measure(load)
            warmup = {"image": KITCHEN, "registry_updates": False}
            with Image.open(root / SCREENSHOTS / KITCHEN) as bitmap:
                try:
                    _, warmup["profile"] = profiler.measure(lambda: pipeline.predict(bitmap))
                except QwenSceneResponseError as exc:
                    warmup.update(profile=profiler.last_profile, reason=str(exc), responses=exc.attempts)
            yield pipeline, profiler, {
                "model_loading": loading, "warmup": warmup,
                "models": {name: {"id": backend.model_id, "revision": backend.revision,
                                  "precision": precision, "quantization": None}
                           for name, backend, precision in (("qwen", pipeline.analyzer, "float16"),
                                                            ("dino", pipeline.grounder, "float32"))},
            }
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def smoke(root: Path, results: Path, environment: dict, cases: list[str], *, runtime=model_runtime) -> None:
    if not cases or set(cases) - set(SMOKE_CASES):
        raise ValueError(f"Choose smoke cases from {', '.join(SMOKE_CASES)}.")
    lock = read(results / "dataset.json")
    validate_dataset(root, lock)
    config = read(root / CONFIG)["updated"]
    manifest = {"schema": 1, "source": source_lock(root), "environment": environment, "updated": config,
                "dataset_sha256": fingerprint(lock), "fixtures": {case: list(keys) for case, keys in FRAMES.items()}}
    path = results / "smoke" / "manifest.json"
    if path.exists() and read(path) != manifest:
        raise ValueError("Smoke source, fixtures, settings or environment changed. Use another results directory.")
    if not path.exists():
        write_json(path, manifest)
    manifest_hash = fingerprint(manifest)
    with ExitStack() as stack:
        loaded = None
        for case in dict.fromkeys(cases):
            directory = path.parent / case
            attempts = _attempts(directory)
            saved = [read(attempt) for attempt in attempts]
            if any(item["manifest_sha256"] != manifest_hash or item["case"] != case for item in saved):
                raise ValueError(f"Existing smoke attempt does not match the current manifest: {case}")
            if any(item["status"] == "complete" for item in saved):
                print(f"Smoke {case}: completed checkpoint retained", flush=True)
                continue
            number = max((int(p.stem.removeprefix("attempt-")) for p in attempts), default=0) + 1
            target = directory / f"attempt-{number:04d}.json"
            report = {"case": case, "manifest_sha256": manifest_hash, "status": "running",
                      "initial_registries": "empty", "events": []}
            write_json(target, report)

            def save(event, report=report, target=target):
                report["events"].append(event)
                write_json(target, report)

            try:
                if loaded is None:
                    loaded = stack.enter_context(runtime(root, config))
                pipeline, profiler, session = loaded
                report["profiling_session"] = session
                adapter = ModelPerceiver(device="cuda", visual_tokens=config["visual_tokens"], identity_mode="online")
                adapter.pipeline = pipeline
                adapter.stage = profiler.stage
                report.update(exercise(root, case, adapter, profiler, save), status="complete")
                print(f"Smoke {case}: {report['outcome']} ({target})", flush=True)
            except (Exception, KeyboardInterrupt) as exc:
                report.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                              error={"type": type(exc).__name__, "message": str(exc)})
                raise
            finally:
                write_json(target, report)
