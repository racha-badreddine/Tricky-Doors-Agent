"""Run, resume and score independent World 01 proposal experiments in Colab."""

from __future__ import annotations

import argparse
import gc
import json
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from zipfile import ZIP_DEFLATED, ZipFile

from audit_perception import audit
from evaluate_perception import world_label_report
from evaluate_world01_colab import (
    SCREENSHOTS,
    build_report,
    completed_prediction,
    contact_sheet,
    digest,
    failure_file,
    gpu_environment,
    markdown_summary,
    prediction_folder,
    restore_checkpoint,
    selected_images,
    write_checkpoint,
    write_json,
)
from world01_experiment_protocol import (
    CONFIG,
    FRESH_MODES,
    dataset_lock,
    fingerprint,
    label_bytes,
    pack_commit,
    read,
    settings_for,
    source_lock,
    validate_dataset,
    validate_run,
)

from tricky_doors.perception.experiments import (
    SAM_MODEL,
    SAM_REVISION,
    FrameProfiler,
    combine_proposals,
    make_runtime,
    open_rgb,
    overlay_bytes,
    runtime_summary,
)
from tricky_doors.perception.grounding_dino import GroundingDinoBackend
from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer, QwenSceneResponseError
from tricky_doors.perception.two_stage import GroundedObject

WARMUP_IMAGE = "kitchen/overview/fridge_closed.jpg"


def variant_path(results: Path, split_name: str, trial: str, mode: str) -> Path:
    if (not trial or not all(char.isascii() and (char.isalnum() or char in "-_") for char in trial)
            or mode not in FRESH_MODES or split_name not in {"development", "retrospective"}):
        raise ValueError("Use a valid mode, split and alphanumeric trial name.")
    return results / split_name / trial / mode if split_name == "development" else results / split_name / mode


def models(mode: str, config: dict) -> dict:
    dino = {"id": GroundingDinoBackend.model_id, "revision": GroundingDinoBackend.revision,
            "precision": "float32", "quantization": None}
    qwen = {"id": QwenSceneAnalyzer.model_id, "revision": QwenSceneAnalyzer.revision,
            "precision": "float16", "quantization": None}
    sam = {"id": SAM_MODEL, "revision": SAM_REVISION, "precision": "float32", "quantization": None}
    if mode == "v3":
        return {**models(config["v3"]["semantic_source"], config), **models("v2", config)}
    return {"updated": {"qwen": qwen, "dino": dino}, "v1": {"dino": dino}, "v2": {"sam": sam}}[mode]


def completed(output: Path, key: str, manifest: dict) -> dict | None:
    return completed_prediction(output, key, manifest)


def _check_source(root: Path, output: Path, mode: str, config: dict, lock: dict, dev: bool, plan_hash: str | None) -> dict:
    manifest = read(output / "run.json")
    validate_run(root, manifest, manifest["environment"])
    if (manifest["experiment"] != mode or manifest["settings"] != settings_for(config, mode)
            or manifest["dataset"] != lock or manifest["development_only"] != dev
            or manifest["plan_sha256"] != plan_hash):
        raise ValueError(f"Source run does not match this configuration and cohort: {output}")
    return manifest


def manifest_for(root: Path, results: Path, mode: str, split_name: str, trial: str,
                 config: dict, lock: dict, environment: dict, plan: dict | None) -> tuple[dict, list[Path]]:
    validate_dataset(root, lock)
    settings = settings_for(config, mode)
    dev = split_name == "development"
    if dev and plan is not None:
        raise ValueError("Start a new development trial before freezing its configuration.")
    if not dev and (plan is None or plan["config"] != config or plan["source"] != source_lock(root)
                    or plan["dataset"] != lock or mode not in plan["active"]):
        raise ValueError("Retrospective inference requires an exact frozen development plan.")
    plan_hash = fingerprint(plan) if plan else None
    manifest = {
        "schema": 1, "source": source_lock(root), "dataset": lock, "experiment": mode, "settings": settings,
        "environment": environment, "models": models(mode, config), "development": lock["development"],
        "held_out": lock["reviewed"], "development_only": dev, "plan_sha256": plan_hash,
    }
    source_dirs = []
    if mode == "v3":
        manifest["source_predictions"] = {}
        for name in (config["v3"]["semantic_source"], "v2"):
            source = variant_path(results, split_name, trial, name)
            metadata = _check_source(root, source, name, config, lock, dev, plan_hash)
            hashes = {}
            for key in selected_images(manifest):
                if completed(source, key, metadata) is None:
                    raise ValueError(f"Finish {name} before combining its predictions: {key}")
                hashes[key] = digest(source / prediction_folder(key) / "prediction.json")
            manifest["source_predictions"][name] = {"run": fingerprint(metadata), "predictions_sha256": hashes}
            source_dirs.append(source)
    return manifest, source_dirs


def freeze(root: Path, results: Path, trial: str, config: dict, lock: dict, active: list[str], skips: dict) -> dict:
    validate_dataset(root, lock)
    if (not active or len(active) != len(set(active)) or set(active) | set(skips) != set(FRESH_MODES)
            or set(active) & set(skips)
            or any(not isinstance(reason, str) or not reason.strip() for reason in skips.values())):
        raise ValueError("List every fresh mode as selected or skipped with a reason.")
    if "v3" in active and not {config["v3"]["semantic_source"], "v2"} <= set(active):
        raise ValueError("Select both independent sources when selecting v3.")
    evidence = {}
    for name in active:
        output = variant_path(results, "development", trial, name)
        manifest = _check_source(root, output, name, config, lock, True, None)
        if any(completed(output, key, manifest) is None for key in selected_images(manifest)):
            raise ValueError(f"Complete development predictions for {name} before freezing.")
        metrics = read(output / "metrics.json")
        if metrics["run_fingerprint"] != fingerprint(manifest):
            raise ValueError(f"Score the selected development run for {name} before freezing.")
        if name == "v3":
            expected, _ = manifest_for(
                root, results, name, "development", trial, config, lock, manifest["environment"], None,
            )
            if manifest != expected:
                raise ValueError("Re-run the development combination with the selected source predictions.")
        evidence[name] = {"run_fingerprint": fingerprint(manifest), "metrics_sha256": digest(output / "metrics.json")}
    return {"trial": trial, "source": source_lock(root), "dataset": lock, "config": config, "active": active,
            "skips": skips, "development_evidence": evidence}


def _object(row: dict) -> GroundedObject:
    return GroundedObject(row["label"], tuple(row["bbox"]), row["confidence"], stage=row["stage"],
                          provenance=row["provenance"], model_label=row.get("model_label"),
                          label_status=row["label_status"], proposed_label=row.get("proposed_label"))


def combined_frame(output_dirs: list[Path], key: str, threshold: float, profiler: FrameProfiler,
                   expected_hashes: list[str]) -> tuple[dict, list[GroundedObject], float]:
    with profiler.stage("source_read"):
        sources = []
        for directory, expected in zip(output_dirs, expected_hashes, strict=True):
            payload = (directory / prediction_folder(key) / "prediction.json").read_bytes()
            if sha256(payload).hexdigest() != expected:
                raise ValueError(f"A v3 source prediction changed: {key}")
            sources.append(json.loads(payload))
    semantic, sam = sources
    with profiler.stage("combination_deduplication"):
        keep = combine_proposals([_object(row) for row in semantic["detections"]],
                                 [_object(row) for row in sam["detections"]], threshold)
        records = {**semantic, "variant": "v3", "proposal_sources": [semantic["variant"], sam["variant"]],
                   "detections": [obj.record() for obj in keep]}
        # Each source came from its own measured GPU run.
        source_seconds = sum(row["profile"]["total_seconds"] for row in sources)
    return records, keep, source_seconds


def _record_failure(output: Path, key: str, error: Exception) -> None:
    path = output / failure_file(key)
    record = read(path) if path.exists() else {
        "stage": "experiment", "image": (SCREENSHOTS / key).as_posix(), "attempts": [],
    }
    record["attempts"].append({"type": type(error).__name__, "message": str(error),
                               "responses": getattr(error, "attempts", None)})
    write_json(path, record)


def run(root: Path, output: Path, manifest: dict, config: dict, sources: list[Path], *, cuda=None,
        max_images: int | None = None, factory=make_runtime) -> int:
    validate_run(root, manifest, manifest["environment"])
    if max_images is not None and max_images < 1:
        raise ValueError("max-images must be positive.")
    manifest_path = output / "run.json"
    if manifest_path.exists():
        if read(manifest_path) != manifest:
            raise ValueError("Use a fresh output directory after changing settings, data, environment or source.")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Existing output has no manifest.")
        write_json(manifest_path, manifest)
    if manifest["settings"] != settings_for(config, manifest["experiment"]):
        raise ValueError("Runtime settings must match the manifest.")
    keys = selected_images(manifest)
    pending = [key for key in keys if completed(output, key, manifest) is None]
    pending.sort(key=lambda key: (output / failure_file(key)).is_file())
    done = len(keys) - len(pending)
    if not pending:
        return done
    mode = manifest["experiment"]
    profiler = FrameProfiler(None if mode == "v3" else cuda)
    status_path = output / "status.json"
    sessions = read(status_path)["sessions"] if status_path.exists() else []
    session = {"id": uuid4().hex, "state": "running", "model_loading": None, "warmup": []}
    sessions.append(session)
    write_json(status_path, {"sessions": sessions})
    key = None
    runtime = None
    try:
        with ExitStack() as stack:
            if mode != "v3":
                runtime, session["model_loading"] = profiler.measure(lambda: factory(mode, config, profiler, stack))
                for _ in range(config["warmup_frames"]):
                    try:
                        warmup = open_rgb(root / SCREENSHOTS / WARMUP_IMAGE)
                        _, profile = profiler.measure(lambda warmup=warmup: runtime.predict(warmup))
                        session["warmup"].append({"image": WARMUP_IMAGE, "profile": profile})
                    except QwenSceneResponseError as exc:
                        session["warmup"].append({"image": WARMUP_IMAGE, "error": str(exc), "responses": exc.attempts})
                write_json(status_path, {"sessions": sessions})

            for key in pending[:max_images]:
                def infer(key=key):
                    with profiler.stage("image_preprocessing"):
                        image = open_rgb(root / SCREENSHOTS / key)
                    if mode == "v3":
                        names = (config["v3"]["semantic_source"], "v2")
                        hashes = [manifest["source_predictions"][name]["predictions_sha256"][key] for name in names]
                        records, objects, serial = combined_frame(
                            sources, key, config["v3"]["iou_threshold"], profiler, hashes,
                        )
                    else:
                        records, objects = runtime.predict(image)
                        serial = None
                    return image, records, objects, serial

                try:
                    (image, records, objects, serial), profile = profiler.measure(infer)
                except QwenSceneResponseError as exc:
                    _record_failure(output, key, exc)
                    print(f"[scene JSON failed] {key}", flush=True)
                    continue
                if serial is not None:
                    profile["serial_source_work_seconds"] = serial + profile["total_seconds"]
                overlay = overlay_bytes(image, objects)
                folder = output / prediction_folder(key)
                folder.mkdir(parents=True, exist_ok=True)
                staged = folder / "annotated.tmp"
                staged.write_bytes(overlay)
                staged.replace(folder / "annotated.png")
                records.update(image=(SCREENSHOTS / key).as_posix(), annotated_sha256=sha256(overlay).hexdigest(),
                               profile=profile, profile_session=session["id"], run_fingerprint=fingerprint(manifest))
                write_json(folder / "prediction.json", records)
                done += 1
                print(f"[{mode} {done}/{len(keys)}] {key}", flush=True)
        session["state"] = "complete" if done == len(keys) else "pending"
    except Exception as exc:
        if key is not None:
            _record_failure(output, key, exc)
        session.update(state="failed", error={"type": type(exc).__name__, "message": str(exc), "image": key})
        raise
    finally:
        write_json(status_path, {"sessions": sessions})
        # The CLI process also exits after this invocation, including after a failure.
        runtime = None
        gc.collect()
        if cuda is not None:
            cuda.empty_cache()
    return done


def score(root: Path, output: Path) -> dict:
    manifest = read(output / "run.json")
    validate_run(root, manifest, manifest["environment"])
    keys = selected_images(manifest)
    scores = {key: completed(output, key, manifest) for key in keys}
    if any(val is None for val in scores.values()):
        raise ValueError("Complete the selected cohort before scoring.")
    truth = {key: json.loads(label_bytes(root, key)) for key in keys}
    report = build_report(scores, truth, manifest["development"])
    report.update(world_labels=world_label_report(report), run_fingerprint=fingerprint(manifest))
    report["evaluation_split"] = "development" if manifest["development_only"] else "retrospective"
    if manifest["development_only"]:
        report["evaluated_images"] = report.pop("held_out")
    profiles = runtime_summary([row["profile"] for row in scores.values()])
    profiles.update(environment=manifest["environment"], models=manifest["models"],
                    sessions=read(output / "status.json")["sessions"])
    write_json(output / "metrics.json", report)
    write_json(output / "profiles.json", profiles)
    contact_sheet(output, keys)
    (output / "summary.md").write_text(markdown_summary(report), encoding="utf-8")
    return report


def compare(root: Path, results: Path, archive: Path) -> str:
    plan = read(results / "freeze.json")
    if plan["source"] != source_lock(root) or plan["dataset"] != dataset_lock(root, archive):
        raise ValueError("Frozen comparison plan does not match this source or dataset.")
    baseline = audit(archive, label_metrics=True)["label_evaluation"]["baseline"]
    rows = {"v0": {"status": "frozen", "metrics": baseline, "profiles": None}}
    skip_path = results / "retrospective-skips.json"
    retrospective_skips = read(skip_path) if skip_path.is_file() else {}
    if not set(retrospective_skips) <= set(plan["active"]) or any(not str(v).strip() for v in retrospective_skips.values()):
        raise ValueError("Record retrospective skip reasons only for selected modes.")
    for mode in FRESH_MODES:
        output = variant_path(results, "retrospective", plan["trial"], mode)
        if mode in plan["skips"]:
            rows[mode] = {"status": "skipped", "reason": plan["skips"][mode]}
        elif (output / "metrics.json").is_file():
            manifest = _check_source(root, output, mode, plan["config"], plan["dataset"], False, fingerprint(plan))
            if mode == "v3":
                expected, _ = manifest_for(
                    root, results, mode, "retrospective", plan["trial"], plan["config"], plan["dataset"],
                    manifest["environment"], plan,
                )
                if expected != manifest:
                    raise ValueError("The v3 source predictions no longer match the scored union.")
            report = read(output / "metrics.json")
            if report["run_fingerprint"] != fingerprint(manifest):
                raise ValueError(f"Stale scores for {mode}.")
            rows[mode] = {
                "status": "complete", "metrics": report["world_labels"], "profiles": read(output / "profiles.json"),
            }
        elif mode in retrospective_skips:
            rows[mode] = {"status": "skipped", "reason": retrospective_skips[mode]}
        else:
            status = read(output / "status.json")["sessions"][-1] if (output / "status.json").exists() else {}
            rows[mode] = {"status": status.get("state", "pending"), "reason": status.get("error")}
    write_json(results / "comparison.json", rows)
    markdown = comparison_markdown(rows)
    (results / "comparison.md").write_text(markdown, encoding="utf-8")
    return markdown


def comparison_markdown(rows: dict) -> str:
    def pair(metric):
        return " / ".join("—" if metric[name] is None else f"{metric[name]:.1%}" for name in ("precision", "recall"))

    def exact(hit, total):
        return f"{hit}/{total} ({hit / total:.1%})" if total else "—"

    lines = ["# World 01 retrospective comparison", ""]
    for scope in ("complete", "all_reviewed"):
        lines.extend([f"## {scope}", "",
                      "| Mode | Screens | Tap hit | Object coverage | Geometry P/R | Historical P/R | Canonical P/R | "
                      "Kind P/R | Boxes / gold | Boxes/screen | Unknown label / kind (pred) | "
                      "All-frame median s | Peak alloc/res GiB |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for mode, result in rows.items():
            if "metrics" not in result:
                continue
            metrics = result["metrics"]["scopes"][scope]
            c = metrics["centers"]
            p, a = c["prediction_count"], c["annotation_count"]
            profiles = result["profiles"]
            peak = "—" if not profiles or profiles["peak_allocated_bytes"] is None else (
                f"{profiles['peak_allocated_bytes'] / 2**30:.2f} / {profiles['peak_reserved_bytes'] / 2**30:.2f}"
            )
            latency = "—" if not profiles else f"{profiles['total_seconds']['median']:.3f}"
            unknown = metrics["mappings"]["prediction"]
            canonical = pair({k: v["rate"] for k, v in metrics["canonical_label"].items()})
            kind = pair({k: v["rate"] for k, v in metrics["coarse_kind"].items()})
            lines.append(f"| {mode} | {c['screen_count']} | {exact(c['hit_center_count'], p)} | "
                         f"{exact(c['covered_object_count'], a)} | {pair(metrics['geometry'])} | "
                         f"{pair(metrics['historical_label'])} | {canonical} | {kind} | {p} / {a} | "
                         f"{c['average_boxes_per_screen']:.2f} | {unknown['unknown_label']['numerator']} / "
                         f"{unknown['unknown_kind']['numerator']} | {latency} | {peak} |")
        lines.append("")
    for mode, result in rows.items():
        if "metrics" not in result:
            lines.extend([f"- {mode}: {result['status']} {result.get('reason') or ''}"])
        else:
            examples = result["metrics"]["examples"]["all_reviewed"]
            for category in ("missed_annotation", "semantic_mismatch", "unresolved_prediction"):
                for example in examples.get(category, [])[:1]:
                    detail = example.get("prediction", "") + " → " + example.get("annotation_id", "")
                    lines.append(f"- {mode} {category}: {example['image']} ({detail.strip(' →')})")
    lines.extend(["", "Center containment measures offline candidates. v3 latency measures CPU union of saved proposals. "
                  "Use profiles.json for all-frame runtime summaries and the derived serial source-work estimate.", ""])
    return "\n".join(lines)


def export(root: Path, results: Path, archive: Path) -> None:
    from world01_observation_smoke import smoke_files

    if archive.exists():
        raise ValueError("Choose a new experiment export ZIP.")
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive.parent) as temporary:
        staged = Path(temporary) / "export.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as bundle:
            for name in (
                "dataset.json", "freeze.json", "comparison.json", "comparison.md", "smoke.json",
                "retrospective-skips.json", "development-skips.json",
            ):
                if (results / name).is_file():
                    bundle.write(results / name, name)
            for path in smoke_files(results):
                bundle.write(path, path.relative_to(results).as_posix())
            for draft in sorted((results / "configs").glob("*.json")):
                bundle.write(draft, draft.relative_to(results).as_posix())
            for log in sorted((results / "logs").rglob("*.log")):
                bundle.write(log, log.relative_to(results).as_posix())
            for path in sorted(results.glob("development/*/*/run.json")) + sorted(results.glob("retrospective/*/run.json")):
                checkpoint = Path(temporary) / "checkpoint.zip"
                write_checkpoint(root, path.parent, checkpoint, final=(path.parent / "metrics.json").is_file())
                bundle.write(checkpoint, path.parent.relative_to(results).as_posix() + ".zip")
        staged.rename(archive)


def _environment() -> dict:
    import cv2
    import torch

    environment = gpu_environment()
    if "T4" not in environment["gpu"]:
        raise RuntimeError(f"Select a T4 GPU for these comparisons. Found {environment['gpu']}.")
    properties = torch.cuda.get_device_properties(0)
    environment.update(total_vram_bytes=properties.total_memory, capability=list(torch.cuda.get_device_capability(0)))
    environment["packages"]["opencv"] = cv2.__version__
    return environment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("env")
    commands.add_parser("pack").add_argument("archive", type=Path)
    for name in ("validate", "compare", "export", "restore-smoke"):
        command = commands.add_parser(name)
        command.add_argument("results", type=Path)
        command.add_argument("archive", type=Path)
    for name in ("run", "freeze"):
        command = commands.add_parser(name)
        command.add_argument("results", type=Path)
        command.add_argument("--config", type=Path)
        command.add_argument("--trial", default="initial")
        if name == "run":
            command.add_argument("--mode", choices=FRESH_MODES, required=True)
            command.add_argument("--split", choices=("development", "retrospective"), required=True)
            command.add_argument("--max-images", type=int)
        else:
            command.add_argument("--active", nargs="+", choices=FRESH_MODES, required=True)
            command.add_argument("--skips", type=Path)
    for name in ("score", "restore", "checkpoint"):
        command = commands.add_parser(name)
        command.add_argument("output", type=Path)
        if name != "score":
            command.add_argument("archive", type=Path)
    smoke_command = commands.add_parser("smoke")
    smoke_command.add_argument("results", type=Path)
    smoke_command.add_argument("--cases", nargs="+", default=["registration"])
    args = parser.parse_args()
    root, command = args.root.resolve(), args.command
    if command == "env":
        print(json.dumps(_environment(), indent=2))
    elif command == "pack":
        print(pack_commit(root, args.archive))
    elif command == "validate":
        lock = dataset_lock(root, args.archive)
        path = args.results / "dataset.json"
        if path.exists() and read(path) != lock:
            raise ValueError("An existing dataset lock is different.")
        write_json(path, lock)
        print(f"Verified {len(lock['development'])} development and {len(lock['reviewed'])} retrospective images.")
    elif command in {"run", "freeze"}:
        lock = read(args.results / "dataset.json")
        plan_path = args.results / "freeze.json"
        if command == "freeze":
            if plan_path.exists():
                raise ValueError("A frozen plan exists. Use a new results directory to choose another plan.")
            config = read(args.config or root / CONFIG)
            skips = read(args.skips) if args.skips else {}
            write_json(plan_path, freeze(root, args.results, args.trial, config, lock, args.active, skips))
        else:
            import torch

            plan = read(plan_path) if args.split == "retrospective" else None
            config = read(args.config) if args.config else plan["config"] if plan else read(root / CONFIG)
            if plan and plan != freeze(root, args.results, plan["trial"], config, lock, plan["active"], plan["skips"]):
                raise ValueError("Frozen plan differs from the verified development evidence.")
            manifest, sources = manifest_for(
                root, args.results, args.mode, args.split, args.trial, config, lock, _environment(), plan,
            )
            output = variant_path(args.results, args.split, args.trial, args.mode)
            count = run(root, output, manifest, config, sources, cuda=torch.cuda, max_images=args.max_images)
            print(f"{count}/{len(selected_images(manifest))} completed in {output}")
    elif command == "score":
        score(root, args.output)
    elif command == "compare":
        print(compare(root, args.results, args.archive))
    elif command == "checkpoint":
        print(write_checkpoint(root, args.output, args.archive))
    elif command == "restore":
        print(restore_checkpoint(root, args.output, args.archive))
    elif command == "export":
        export(root, args.results, args.archive)
    elif command == "restore-smoke":
        from world01_observation_smoke import restore_smoke

        print(f"Restored {restore_smoke(root, args.results, args.archive)} smoke files.")
    else:
        from world01_observation_smoke import smoke

        smoke(root, args.results, _environment(), args.cases)


if __name__ == "__main__":
    main()
