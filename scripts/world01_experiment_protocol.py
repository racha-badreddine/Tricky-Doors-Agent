"""Freeze World 01 experiment inputs and validate exact resumability."""

from __future__ import annotations

import json
import subprocess
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from audit_perception import FROZEN_ARCHIVE_SHA256
from evaluate_world01_colab import LABELS, SCREENSHOTS, digest, split

CONFIG = Path("configs/world01_experiments.json")
STAMP = Path("experiment-source.json")
WORKFLOW_SCHEMA = 2
FRESH_MODES = ("updated", "v1", "v2", "v3")


def fingerprint(value: dict) -> str:
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def label_bytes(root: Path, key: str) -> bytes:
    return (root / LABELS / Path(key).with_suffix(".json")).read_bytes().replace(b"\r\n", b"\n")


def dataset_lock(root: Path, archive: Path) -> dict:
    """Verify every screenshot and the original 47 archived annotation hashes."""
    archive_hash = digest(archive)
    if archive_hash != FROZEN_ARCHIVE_SHA256:
        raise ValueError("Unexpected frozen November 22 archive SHA-256.")
    development, reviewed = split(root)
    with ZipFile(archive) as bundle:
        archived = json.loads(bundle.read("metrics.json"))
        shots = json.loads(bundle.read("run.json"))["screenshots_sha256"]
    if archived["held_out"] != reviewed or set(archived["labels_sha256"]) != set(reviewed):
        raise ValueError("Archived retrospective cohort does not match the fixture split.")
    labels = {}
    for key in development + reviewed:
        if digest(root / SCREENSHOTS / key) != shots[key]:
            raise ValueError(f"Changed screenshot: {key}")
        raw = label_bytes(root, key)
        labels[key] = sha256(raw).hexdigest()
        if key in archived["labels_sha256"] and archived["labels_sha256"][key] not in {
            labels[key], sha256(raw.replace(b"\n", b"\r\n")).hexdigest(),
        }:
            raise ValueError(f"Changed retrospective annotation: {key}")
    return {"archive_sha256": archive_hash, "development": development, "reviewed": reviewed,
            "screenshots_sha256": shots, "labels_sha256_lf": labels}


def validate_dataset(root: Path, lock: dict) -> None:
    if lock["archive_sha256"] != FROZEN_ARCHIVE_SHA256:
        raise ValueError("Dataset lock does not name the November 22 archive.")
    development, reviewed = split(root)
    if development != lock["development"] or reviewed != lock["reviewed"]:
        raise ValueError("Dataset lock names a different cohort.")
    for key in development + reviewed:
        if (digest(root / SCREENSHOTS / key) != lock["screenshots_sha256"][key]
                or sha256(label_bytes(root, key)).hexdigest() != lock["labels_sha256_lf"][key]):
            raise ValueError(f"Dataset lock mismatch: {key}")


def source_lock(root: Path) -> dict:
    files = [root / "pyproject.toml", root / CONFIG, *sorted((root / "src").rglob("*.py")),
             *sorted((root / "scripts").glob("*.py"))]
    return {
        "commit": read(root / STAMP)["commit"] if (root / STAMP).is_file() else None,
        "sha256": {p.relative_to(root).as_posix(): digest(p) for p in files},
    }


def pack_commit(root: Path, archive: Path) -> str:
    """Package the exact tracked commit, with no ignored inputs, credentials, or caches."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        raise ValueError("Choose a new experiment input ZIP.")
    with TemporaryDirectory(dir=archive.parent) as temporary:
        staged = Path(temporary) / "source.zip"
        subprocess.run(["git", "archive", "--format=zip", f"--output={staged}", commit], cwd=root, check=True)
        with ZipFile(staged, "a", compression=ZIP_DEFLATED) as bundle:
            bundle.writestr(STAMP.as_posix(), json.dumps({"commit": commit, "workflow_schema": WORKFLOW_SCHEMA}) + "\n")
        staged.rename(archive)
    return commit


def settings_for(config: dict, mode: str) -> dict:
    if mode not in FRESH_MODES:
        raise ValueError("v0 is read from the archive; choose a fresh mode for inference.")
    settings = {**config[mode]}
    warmup = config["warmup_frames"]
    if not isinstance(warmup, int) or not 1 <= warmup <= 3:
        raise ValueError("Warmup frames must be an integer from one to three.")
    if mode == "v1" and (not settings["prompts"] or len(set(settings["prompts"])) != len(settings["prompts"])):
        raise ValueError("v1 needs a distinct non-empty fixed vocabulary.")
    if mode == "v2":
        points, batch = settings["points_per_crop"], settings["points_per_batch"]
        if not 1 <= points <= 64 or not 1 <= batch <= 64 or points ** 2 % batch:
            raise ValueError("SAM batch size must divide the squared point grid size (and fit within 1–64).")
        if any(not 0 <= settings[key] <= 1 for key in ("pred_iou_thresh", "stability_score_thresh")):
            raise ValueError("SAM quality thresholds must be within [0, 1].")
    if mode == "v3" and (settings["semantic_source"] not in {"updated", "v1"} or not 0 < settings["iou_threshold"] <= 1):
        raise ValueError("v3 requires SAM and one DINO-based source, with a valid IoU threshold.")
    return {"filter": config["filter"], "warmup_frames": warmup, "settings": settings}


def validate_run(root: Path, saved: dict, environment: dict) -> dict:
    if saved["schema"] != 1 or saved["environment"] != environment or saved["source"] != source_lock(root):
        raise ValueError("Checkpoint source, schema or environment changed.")
    validate_dataset(root, saved["dataset"])
    if saved["development"] != saved["dataset"]["development"] or saved["held_out"] != saved["dataset"]["reviewed"]:
        raise ValueError("Checkpoint split does not match the locked dataset.")
    return saved
