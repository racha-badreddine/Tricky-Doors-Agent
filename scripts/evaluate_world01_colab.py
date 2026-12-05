"""Package, run and score the world01 held-out Colab evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

SCREENSHOTS = Path("fixtures/screenshots/world01")
LABELS = Path("fixtures/labels/world01")
DEVELOPMENT = frozenset({
    "kitchen/microwave_keypad/nine_button_panel.jpg",
    "kitchen/overview/fridge_closed.jpg",
    "living_room/aquarium/three_chips_in_inventory.jpg",
})
SETTINGS = {
    "visual_tokens": 640, "box_threshold": 0.30, "text_threshold": 0.25,
    "crop_padding": 24, "max_refinements": 0, "retry_missed": 2,
}
IOU = 0.5
RUNNER = "scripts/evaluate_world01_colab.py"
SCORER = "scripts/evaluate_perception.py"
AGENT_ADAPTER = Path("src/tricky_doors/perception/model_observe.py")
EXPERIMENT_MODULE = Path("src/tricky_doors/perception/experiments.py")
REPORTS = ("metrics.json", "summary.md", "contact_sheet.png")
# Known compatible source revisions in LF and CRLF. The Observation refactor
# and offline scoring leave saved predictions compatible. The Colab pipeline
# still runs with no inventory recognizer.
LEGACY_SOURCE_HASHES = {
    RUNNER: {
        "bab4c1f45d65fc0e5f39efb2a66630a2663ec79f8cc7ab83b2d90da6126656d7",
        "50dfabb7d4e9859fd3099598a7589195c8fe85cb672f4286e94645d7853e3727",
        "d756dfc38b23660c5c17ea9c461d06527fc8ad1d67ca58f07a059ddfd02e83e1",
        "e3c37d42c7cdb1ff216280eca51d5dd7f07dfd964cce4d77b2cb2ac62c70d14f",
        "f0fea3ad0328e82434661ae2aa31d23e51a78b8de4bae539ad3adff3405848c8",
        "fb0a69ca5a3907d09f2a58034ff158e155706793d63686eef555f7a36ff9b54d",
        "a4fd28573aad7d19ae9ae1a9671b10520b8ea5e625fe916a0001892c412c6548",
        "9a371e356ad9b2e7fc029f5009563914e8c294d8eaf4b27aadb3cc499bc59472",
        "514e6fcf7a64661315c9832324ad8c0d6c9b2919dd5353718fc90dde31401390",
        "32c69c9e265bda7acc406470fadb946c3765d9dea800665b9f346209472f6b33",
        "78264c6ecbf94ca9c0941fb9f1a0a33cc979a06918f9ab2df9029bd9b1314f6a",
        "4dafdd66638055216b9c86e683e9303ebd116a7f8b5f46df8d3eb9112d9d768e",
        "47e66b747615e9db8679862ea9ffd3d8b6c54d4482d3f05298f2870bf510b01e",
        "e3dcd22956a0a5fb1b456b6905bc14310a72cb70b2b355ccdfb761db7ce02c02",
    },
    SCORER: {
        "31f639dd870e9a29d47b4dce1759f48e8f1aad311d2de343b0725d18fdcc87a9",
        "5cf3228524de3a07fb9ded9b68ac297d8f22928fb7f1a8e5b7fbb0ad45908db4",
        "54e82af23192d6aea5daa2a06de6bd23d1f93ecb22d52d4faa673425fa3ed876",
        "0b557a57827021761117d04b627f42510d27b57afedbfad61989cdcbf8346bc1",
    },
    "src/tricky_doors/perception/grounding_labels.py": {
        "35a52b40bd7de2026fcabec9ff0dd31fd33ac83da80380356ef0624cab7fadd5",
        "b8ec12d61361b07af89f1935c639fed244753ba16ac0f2a4145cd5324992e908",
    },
    "src/tricky_doors/perception/small_objects.py": {
        "ba95c28a8b1aaf8eb6eafe7f3848efbf006a078aa7df77e4b34ace6858c9b468",
        "80fbdeedeb6a9db1d13c6f1940f9b912787ddae7798176de246a5faf2ad1021a",
    },
    "src/tricky_doors/perception/scene_analysis.py": {
        "2ef297bd0853afa162052bb2553e39cc236aca0732f0f57391224db13926ce53",
        "a64b92d179a7c46f28f45214c71fc54eacb9b743109ccf42ac22522f225e9339",
    },
    "src/tricky_doors/perception/qwen_scene.py": {
        "0d7f07a10c4bbdc1b8e408c427997d4d6fcd8d7687d215ddea0029e3cb15961d",
        "ec33ebdb76250891ae81f76bff849ff66b0940d87e45756a35f8ea1810f1fc27",
        "c4c2b98bc82d45e1efd130d5ad9c0ad034ba601b5661136ef83e76d9bef4cbd2",
        "b5a14055cf0c7c05ac6a5f48a557e85528517831b62a989ee506176af3a59861",
    },
    "src/tricky_doors/perception/inventory_identity.py": {
        "ddbf24d302dbbbf04bb52e1e8a5ef3711651e0663592395928785e488d459ebd",
        "12efcb75baaf35ae7d1140dcb9e956ffd8890f63092b4f4833fbfb014aaf1dd5",
    },
    "src/tricky_doors/perception/two_stage.py": {
        "44882f7bd4f359c79b0f264d10ba6cf2c917c6a1fa8f150db6277ce8f9b65d04",
        "8e3815b5d9a84ad418295ebc1e356613541eb0ce9c25d35c36479a9a253bd4a7",
        "0fffa962c07b426ce83e8ce47f2ec0058f99c0cff241c47c13d6ca0346c4ad41",
        "d6cfbc0866ef0f98adb70a2cf059a451ac0cc2d04d97697925e3f910fca4b9bc",
        "1271ae7493b2ad85c4f1ad0f81e964a264b2d126eed751b5517622f8254f4240",
        "e237894287616b025f91e86d6f29377516309abe6d74b74810c448ec83b19307",
    },
}


def split(root: Path) -> tuple[list[str], list[str]]:
    keys = {path.relative_to(root / SCREENSHOTS).as_posix() for path in (root / SCREENSHOTS).rglob("*.jpg")}
    if len(keys) != 50 or not DEVELOPMENT <= keys:
        raise ValueError("Expected all 50 world01 JPEGs, including the three development screenshots.")
    return sorted(DEVELOPMENT), sorted(keys - DEVELOPMENT)


def source_files(root: Path) -> list[Path]:
    # The opt-in agent adapter does not run in the standalone evaluation.
    modules = (path for path in (root / "src").rglob("*.py") if path not in {root / AGENT_ADAPTER, root / EXPERIMENT_MODULE})
    return sorted([
        root / "README.md", root / "pyproject.toml", root / SCORER,
        root / RUNNER, *modules, *(root / "src").rglob("*.yaml"),
    ])


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pack(root: Path, archive: Path) -> None:
    development, held_out = split(root)
    screenshots = [root / SCREENSHOTS / key for key in development + held_out]
    labels = [root / LABELS / Path(key).with_suffix(".json") for key in development + held_out]
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for path in source_files(root) + screenshots + labels:
            bundle.write(path, path.relative_to(root).as_posix())


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def gpu_environment() -> dict:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Connect to a Colab GPU runtime.")
    free, total = torch.cuda.mem_get_info()
    gpu = torch.cuda.get_device_name()
    print(f"{gpu}: {free / 2**30:.2f} GiB free / {total / 2**30:.2f} GiB total", flush=True)
    if free < 10 * 2**30:
        print("Free VRAM is below 10 GiB. Restart the runtime or select a GPU with more memory if loading fails.")
    return {
        "gpu": gpu, "cuda": torch.version.cuda, "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "torch", "torchvision", "transformers", "accelerate", "huggingface-hub", "pillow",
            "pydantic", "numpy", "tokenizers", "safetensors",
        )},
    }


def make_perceiver():
    from tricky_doors.perception.grounding_dino import GroundingDinoBackend
    from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer
    from tricky_doors.perception.refinement import RefinementConfig
    from tricky_doors.perception.two_stage import TwoStagePerceiver

    analyzer = QwenSceneAnalyzer("cuda", SETTINGS["visual_tokens"])
    grounder = GroundingDinoBackend("cuda", SETTINGS["box_threshold"], SETTINGS["text_threshold"])
    return TwoStagePerceiver(
        analyzer, grounder, RefinementConfig(SETTINGS["crop_padding"]), SETTINGS["max_refinements"],
        retry_missed=SETTINGS["retry_missed"],
    )


def run_manifest(root: Path, environment: dict, development_only: bool = False) -> dict:
    development, held_out = split(root)
    return {
        "development": development,
        "held_out": held_out,
        **({"development_only": True} if development_only else {}),
        "settings": SETTINGS,
        "environment": environment,
        "source_sha256": {path.relative_to(root).as_posix(): digest(path) for path in source_files(root)},
        "screenshots_sha256": {key: digest(root / SCREENSHOTS / key) for key in development + held_out},
    }


def validate_manifest(root: Path, saved: dict, environment: dict) -> dict:
    if "experiment" in saved:
        from world01_experiment_protocol import validate_run

        return validate_run(root, saved, environment)
    current = run_manifest(root, environment, saved.get("development_only", False))
    sources = saved["source_sha256"]
    normalized = dict(sources)
    for name, hashes in LEGACY_SOURCE_HASHES.items():
        if normalized.get(name) in hashes:
            normalized[name] = current["source_sha256"][name]
    comparable = {**saved, "source_sha256": normalized}
    history = comparable.pop("previous_source_sha256", [])
    if current != comparable:
        raise ValueError("Run configuration changed. Use the matching source bundle, screenshots and GPU environment.")
    if normalized != sources:
        history = [*history, sources]
    if history:
        current["previous_source_sha256"] = history
    return current


def prediction_folder(key: str) -> Path:
    return Path("predictions") / Path(key).with_suffix("")


def selected_images(manifest: dict) -> list[str]:
    return manifest["development" if manifest.get("development_only") else "held_out"]


def failure_file(key: str) -> Path:
    return Path("failures") / Path(key).with_suffix("") / "failure.json"


def record_scene_failure(output: Path, key: str, attempts: list[dict]) -> None:
    path = output / failure_file(key)
    record = read_json(path) if path.is_file() else {
        "image": (SCREENSHOTS / key).as_posix(), "stage": "qwen_scene_json", "failed_runs": [],
    }
    record["failed_runs"].append({"attempts": attempts})
    write_json(path, record)


def completed_prediction(output: Path, key: str, manifest: dict | None = None) -> dict | None:
    from evaluate_perception import _image_key

    folder = output / prediction_folder(key)
    try:
        result = read_json(folder / "prediction.json")
        if manifest is not None and "experiment" in manifest:
            from world01_experiment_protocol import fingerprint

            if result.get("run_fingerprint") != fingerprint(manifest):
                return None
        image = result["image"]
        if not isinstance(image, str) or _image_key(image) != key:
            return None
        if result["annotated_sha256"] == digest(folder / "annotated.png"):
            return result
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def predict_pending(
    root: Path, output: Path, environment: dict, factory, batch_size: int, max_images: int | None,
    development_only: bool = False,
) -> int:
    from tricky_doors.perception.qwen_scene import QwenSceneResponseError

    path = output / "run.json"
    if path.is_file():
        saved = read_json(path)
        if saved.get("development_only", False) != development_only:
            raise ValueError("Run configuration changed. Use a separate output directory for each evaluation split.")
        manifest = validate_manifest(root, saved, environment)
        if saved != manifest:
            write_json(path, manifest)
    else:
        if any((output / "predictions").rglob("prediction.json")):
            raise ValueError("Existing predictions have no run manifest. Use a new output folder.")
        manifest = run_manifest(root, environment, development_only)
        write_json(path, manifest)

    held_out = selected_images(manifest)
    split_name = "development" if development_only else "retrospective"
    pending = [key for key in held_out if completed_prediction(output, key) is None]
    failed_pending = {key for key in pending if (output / failure_file(key)).is_file()}
    # In limited batches, give unseen images a turn before retrying earlier failures.
    pending.sort(key=failed_pending.__contains__)
    selected = pending[:max_images]
    done = len(held_out) - len(pending)
    for offset in range(0, len(selected), batch_size):
        perceiver = factory()
        for key in selected[offset:offset + batch_size]:
            folder = output / prediction_folder(key)
            with TemporaryDirectory() as scratch:
                try:
                    prediction, overlay = perceiver.run(root / SCREENSHOTS / key, Path(scratch))
                except QwenSceneResponseError as exc:
                    record_scene_failure(output, key, exc.attempts)
                    failed_pending.add(key)
                    print(f"[scene JSON failed] {key}. See {failure_file(key).as_posix()}", flush=True)
                    continue
                result = read_json(prediction)
                result["image"] = (SCREENSHOTS / key).as_posix()
                result["annotated_sha256"] = digest(overlay)
                folder.mkdir(parents=True, exist_ok=True)
                temp = folder / "annotated.tmp"
                temp.write_bytes(overlay.read_bytes())
                temp.replace(folder / "annotated.png")
                write_json(folder / "prediction.json", result)
            failed_pending.discard(key)
            done += 1
            print(f"[{done}/{len(held_out)}] {key}", flush=True)
        del perceiver
    print(f"{done}/{len(held_out)} {split_name} screenshots complete.", flush=True)
    if failed_pending:
        print(f"{len(failed_pending)} pending screenshots have scene JSON failure logs and can be retried.", flush=True)
    return done


def write_checkpoint(root: Path, output: Path, archive: Path, final: bool = False) -> int:
    manifest = read_json(output / "run.json")
    validate_manifest(root, manifest, manifest["environment"])
    keys = selected_images(manifest)
    finished = [key for key in keys if completed_prediction(output, key, manifest) is not None]
    experimental = "experiment" in manifest
    reports = (*REPORTS, "profiles.json") if experimental else REPORTS
    if final and (len(finished) != len(keys) or any(not (output / name).is_file() for name in reports)):
        raise ValueError("Run inference and scoring to completion before exporting final results.")

    paths = [Path("run.json")]
    if experimental and (output / "status.json").is_file():
        paths.append(Path("status.json"))
    for key in finished:
        paths.extend(prediction_folder(key) / name for name in ("prediction.json", "annotated.png"))
    for key in keys:
        path = failure_file(key)
        if (output / path).is_file():
            paths.append(path)
    if final:
        paths.extend(map(Path, reports))
    archive.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive.parent) as scratch:
        staged = Path(scratch) / "checkpoint.zip"
        with ZipFile(staged, "w", compression=ZIP_DEFLATED) as bundle:
            for path in paths:
                bundle.write(output / path, path.as_posix())
        staged.replace(archive)
    return len(finished)


def restore_checkpoint(root: Path, output: Path, archive: Path) -> int:
    if output.exists():
        raise ValueError("Choose a fresh output folder to restore a checkpoint.")
    with ZipFile(archive) as bundle:
        entries = [entry.filename for entry in bundle.infolist() if not entry.is_dir()]
        names = set(entries)
        if len(entries) != len(names) or "run.json" not in names:
            raise ValueError("Checkpoint must have a run.json and unique file paths.")
        manifest = json.loads(bundle.read("run.json"))
        validate_manifest(root, manifest, manifest["environment"])
        allowed = {"run.json", *REPORTS}
        experimental = "experiment" in manifest
        if experimental:
            allowed.update(("status.json", "profiles.json"))
        pairs = {}
        failures = {}
        for key in selected_images(manifest):
            folder = prediction_folder(key)
            pair = [(folder / name).as_posix() for name in ("prediction.json", "annotated.png")]
            allowed.update(pair)
            if names.intersection(pair):
                if not names.issuperset(pair):
                    raise ValueError(f"Incomplete prediction pair in checkpoint for {key}")
                pairs[key] = pair
            failure = failure_file(key).as_posix()
            allowed.add(failure)
            if failure in names:
                failures[key] = failure
        if names - allowed:
            raise ValueError("Checkpoint contains unexpected files.")

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as scratch:
            staged = Path(scratch) / "results"
            write_json(staged / "run.json", manifest)
            for key, pair in pairs.items():
                (staged / prediction_folder(key)).mkdir(parents=True)
                for name in pair:
                    (staged / name).write_bytes(bundle.read(name))
                if completed_prediction(staged, key, manifest) is None:
                    raise ValueError(f"Checkpoint prediction or overlay failed validation for {key}")
            for key, name in failures.items():
                record = json.loads(bundle.read(name))
                stages = {"qwen_scene_json", "experiment"} if experimental else {"qwen_scene_json"}
                if record["image"] != (SCREENSHOTS / key).as_posix() or record["stage"] not in stages:
                    raise ValueError(f"Checkpoint failure record does not match {key}")
                write_json(staged / name, record)
            if experimental:
                for name in (*REPORTS, "status.json", "profiles.json"):
                    if name in names:
                        (staged / name).write_bytes(bundle.read(name))
            staged.rename(output)
    return len(pairs)


def build_report(predictions: dict, truth: dict, development: list[str]) -> dict:
    from evaluate_perception import CATEGORIES, _score_model

    report = _score_model(predictions, truth, set(predictions), IOU)
    review = {}
    for key, gold in sorted(truth.items()):
        review[key] = {
            "coverage": gold["coverage"],
            "candidate_interaction_targets": [row for row in gold["interaction_targets"] if row["status"] == "candidate"],
            "unknown_objects": [row for row in gold["objects"] if row["kind"] == "unknown_object"],
            "unknown_inventory": [row for row in gold["inventory_detections"] if row["item_id"] is None],
        }

    kinds: dict[str, Counter] = {}
    fp_labels: Counter = Counter()
    mismatches: dict[str, Counter] = {category: Counter() for category in CATEGORIES}
    for layers in report["frames"].values():
        for category, layer in layers.items():
            if not layer["scored"]:
                continue
            label = layer["label"]
            conflicts = sum(len(row["label_conflicts"]) for row in label["ambiguous_labels"])
            mismatches[category]["all_reviewed"] += conflicts
            if layer["coverage"] != "complete":
                continue
            mismatches[category]["complete"] += conflicts
            if category != "world":
                continue
            for match in label["matches"]:
                counts = kinds.setdefault(match["truth"]["kind"], Counter())
                counts["tp"] += 1
                counts["iou"] += match["iou"]
            for row in label["unmatched_truth"]:
                kinds.setdefault(row["kind"], Counter())["fn"] += 1
            fp_labels.update(row["label"] for row in label["false_positives"])

    return {
        "iou": IOU,
        "development": development,
        "held_out": sorted(predictions),
        **report,
        "label_conflict_pairs": {category: {"complete": totals["complete"], "all_reviewed": totals["all_reviewed"]}
                                 for category, totals in mismatches.items()},
        "complete_world_by_kind": {
            kind: {"tp": counts["tp"], "fn": counts["fn"], "recall": counts["tp"] / (counts["tp"] + counts["fn"]),
                   "mean_iou": counts["iou"] / counts["tp"] if counts["tp"] else None}
            for kind, counts in sorted(kinds.items())
        },
        "complete_world_false_positives_by_label": dict(fp_labels.most_common()),
        "annotation_review": review,
    }


def markdown_summary(report: dict) -> str:
    split_name = report.get("evaluation_split", "held-out")
    images = report["evaluated_images"] if split_name == "development" else report["held_out"]
    split_notes = ("" if split_name == "development" else f" Reserved {len(report['development'])} development screenshots.")
    lines = [
        f"# World 01 {split_name} perception evaluation", "",
        f"Scored {len(images)} {split_name} screenshots at IoU ≥ {report['iou']:.2f}.{split_notes}", "",
        "The primary table uses complete layers. The second table includes partial layers, where precision is "
        "relative to the reviewed boxes. Geometry preserves puzzle indices. Mean IoU averages matched pairs. "
        "A dash indicates an empty denominator.", "",
    ]
    for title, suffix, scope in (("Complete layers", "_complete", "complete"), ("All reviewed layers", "", "all_reviewed")):
        lines.extend([
            f"## {title}", "",
            "| Layer | Match | Precision | Recall | Mean IoU | TP | FP | FN | Label conflict pairs |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for category, modes in report["aggregate"].items():
            for mode in ("label", "geometry"):
                metrics = modes[mode + suffix]
                rates = " | ".join("—" if metrics[k] is None else f"{metrics[k]:.3f}"
                                   for k in ("precision", "recall", "mean_iou"))
                conflicts = report["label_conflict_pairs"][category][scope] if mode == "label" else "—"
                lines.append(f"| {category} | {mode} | {rates} | {metrics['tp']} | {metrics['fp']} | "
                             f"{metrics['fn']} | {conflicts} |")
        lines.append("")

    review = report["annotation_review"].values()
    candidates = sum(len(frame["candidate_interaction_targets"]) for frame in review)
    unknown = sum(len(frame["unknown_inventory"]) + len(frame["unknown_objects"]) for frame in review)
    lines.extend([
        "## Annotation review", "",
        f"The audit contains {candidates} candidate interaction targets outside the scoring layers. "
        f"It also lists {unknown} unknown identities eligible only for geometry on scored layers. "
        "Occluded and unreviewed layers are excluded. Puzzle cell scoring requires indexed truth.", "",
        "Each label conflict pair is an overlapping prediction and annotation with incompatible labels. "
        "One prediction can contribute multiple pairs.", "",
        "See `metrics.json` for per-image false positives, false negatives, label conflicts, "
        "coverage notes and complete-world counts by object kind.", "",
    ])
    return "\n".join(lines)


def contact_sheet(output: Path, keys: list[str]) -> None:
    from PIL import Image, ImageDraw

    columns, width, height = 4, 328, 174
    rows = (len(keys) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * width, rows * height), "#17212b")
    draw = ImageDraw.Draw(sheet)
    for index, key in enumerate(keys):
        x, y = index % columns * width + 4, index // columns * height + 4
        folder = output / prediction_folder(key)
        with Image.open(folder / "annotated.png") as overlay:
            overlay.thumbnail((width - 8, 144))
            sheet.paste(overlay, (x, y))
        relative = Path(key)
        draw.text((x, y + 143), relative.parent.as_posix(), fill="white")
        draw.text((x, y + 157), relative.stem, fill="white")
    sheet.save(output / "contact_sheet.png")


def score(root: Path, output: Path) -> None:
    from evaluate_perception import _image_key

    manifest = read_json(output / "run.json")
    validate_manifest(root, manifest, manifest["environment"])
    keys = selected_images(manifest)
    split_name = "development" if manifest.get("development_only") else "retrospective"
    predictions = {key: completed_prediction(output, key) for key in keys}
    missing = [key for key, prediction in predictions.items() if prediction is None]
    if missing:
        raise ValueError(f"{len(missing)} {split_name} predictions are pending. Resume inference before scoring.")
    truth = {}
    label_hashes = {}
    for key in keys:
        path = root / LABELS / Path(key).with_suffix(".json")
        annotation = read_json(path)
        if _image_key(annotation["image"]) != key:
            raise ValueError(f"Annotation refers to the wrong screenshot: {path}")
        truth[key] = annotation
        label_hashes[key] = digest(path)
    report = build_report(predictions, truth, manifest["development"])
    report["evaluation_split"] = split_name
    if split_name == "development":
        report["evaluated_images"] = report.pop("held_out")
    report["labels_sha256"] = label_hashes
    write_json(output / "metrics.json", report)
    contact_sheet(output, keys)
    (output / "summary.md").write_text(markdown_summary(report), encoding="utf-8")
    print(f"Scored {len(keys)} {split_name} screenshots. Reports saved to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="repository or extracted bundle root")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pack", help="create the working-tree Colab bundle").add_argument("archive", type=Path)
    infer = commands.add_parser("infer", help="run or resume CUDA inference with scene JSON retry")
    infer.add_argument("output", type=Path)
    infer.add_argument("--batch-size", type=int, default=3, help="sequential screenshots per DINO instance")
    infer.add_argument("--max-images", type=int, help="maximum pending images to run in this invocation")
    infer.add_argument("--development", action="store_true", help="run only the three original development screenshots")
    commands.add_parser("score", help="score and render completed held-out predictions").add_argument("output", type=Path)
    checkpoint = commands.add_parser("checkpoint", help="export completed prediction pairs")
    checkpoint.add_argument("output", type=Path)
    checkpoint.add_argument("archive", type=Path)
    checkpoint.add_argument("--final", action="store_true", help="require all results and include the reports")
    restore = commands.add_parser("restore", help="restore prediction pairs from a checkpoint or final results ZIP")
    restore.add_argument("output", type=Path)
    restore.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "pack":
            pack(args.root, args.archive)
            print(args.archive)
        elif args.command == "infer":
            if args.batch_size < 1 or (args.max_images is not None and args.max_images < 1):
                parser.error("batch size and max images must be positive")
            predict_pending(args.root, args.output, gpu_environment(), make_perceiver,
                            args.batch_size, args.max_images, args.development)
        elif args.command == "score":
            score(args.root, args.output)
        elif args.command == "checkpoint":
            count = write_checkpoint(args.root, args.output, args.archive, args.final)
            print(f"Saved {count} completed predictions to {args.archive}")
        else:
            count = restore_checkpoint(args.root, args.output, args.archive)
            print(f"Restored {count} completed predictions to {args.output}")
    except (BadZipFile, KeyError, OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
