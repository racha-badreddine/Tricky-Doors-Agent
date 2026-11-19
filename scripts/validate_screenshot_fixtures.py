"""Validate the curated issue #40 screenshot and label fixtures (requires Pillow)."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATASET = "world01"
IMAGE_SIZE = [1600, 720]
VIEWS = {"room", "closeup", "puzzle", "clue", "item_popup", "item_preview"}
SLUG = re.compile(r"[a-z][a-z0-9_]*")


def _object(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    return data


def _slug(value: object) -> bool:
    return isinstance(value, str) and SLUG.fullmatch(value) is not None


def _bbox(box: object, width: int, height: int) -> bool:
    if not isinstance(box, list) or len(box) != 4 or any(type(n) is not int for n in box):
        return False
    x1, y1, x2, y2 = box
    return 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height


ANNOTATION_LAYERS = ("objects", "inventory_detections", "ui_elements", "interaction_targets")
COVERAGE_STATES = ("complete", "partial", "occluded", "not_reviewed")


def _validate_layers(data: dict, size: list[int]) -> None:
    coverage = data.get("coverage")
    if not isinstance(coverage, dict) or any(coverage.get(key) not in COVERAGE_STATES for key in ANNOTATION_LAYERS):
        raise ValueError("coverage must record a status for each annotation layer")
    notes = coverage.get("notes")
    if not isinstance(notes, list) or any(not isinstance(note, str) or not note.strip() for note in notes):
        raise ValueError("coverage notes must be a list of nonempty strings")
    if any(coverage[key] != "complete" for key in ANNOTATION_LAYERS) and not notes:
        raise ValueError("incomplete coverage needs a review note")
    for layer in ANNOTATION_LAYERS:
        if not isinstance(data.get(layer), list):
            raise ValueError(f"{layer} must be a list")
    if coverage["inventory_detections"] == "occluded" and data["inventory_detections"]:
        raise ValueError("an occluded inventory cannot have detections")

    ids: set[str] = set()
    for layer in ANNOTATION_LAYERS[:3]:
        for item in data[layer]:
            if not isinstance(item, dict) or not _slug(item.get("id")):
                raise ValueError(f"{layer} entries need a slug id")
            if item["id"] in ids:
                raise ValueError(f"duplicate annotation id: {item['id']}")
            ids.add(item["id"])
            if not _bbox(item.get("bbox"), *size):
                raise ValueError(f"{layer} {item['id']} has an invalid bbox")
            if layer in ("objects", "inventory_detections") and item.get("visibility") not in ("clear", "partial"):
                raise ValueError(f"{item['id']} needs a visible extent")

    object_ids = {item["id"] for item in data["objects"]}
    for item in data["objects"]:
        if not _slug(item.get("kind")):
            raise ValueError(f"object {item['id']} needs a kind")
        if "parent_id" in item:
            parent = item["parent_id"]
            if not _slug(parent) or parent == item["id"] or parent not in object_ids:
                raise ValueError(f"object {item['id']} has an invalid parent_id")
        for field in ("row", "col", "slot_index"):
            if field in item and (type(item[field]) is not int or item[field] < 0):
                raise ValueError(f"object {item['id']} has an invalid {field}")

    slots: set[int] = set()
    for item in data["inventory_detections"]:
        slot, item_id = item.get("slot_index"), item.get("item_id")
        if type(slot) is not int or slot < 0 or slot in slots:
            raise ValueError("inventory detections need distinct nonnegative slot_index values")
        slots.add(slot)
        if "item_id" not in item or (item_id is not None and not _slug(item_id)):
            raise ValueError("inventory detection needs a slug item_id or null")
        if item_id is None and (not isinstance(item.get("appearance"), str) or not item["appearance"].strip()):
            raise ValueError("an unknown inventory item needs an appearance description")
        if "count" in item and (type(item["count"]) is not int or item["count"] < 1):
            raise ValueError("inventory count must be a positive integer")

    for item in data["ui_elements"]:
        role = item.get("role")
        if role not in ("control", "region", "indicator") or item.get("layer") not in ("hud", "foreground", "background"):
            raise ValueError("UI element needs a valid role and layer")
        if role == "control" and item.get("state") not in ("enabled", "disabled", "unknown"):
            raise ValueError("UI control needs a valid state")

    refs: set[str] = set()
    for target in data["interaction_targets"]:
        ref = target.get("ref") if isinstance(target, dict) else None
        if not _slug(ref) or ref not in ids or ref in refs:
            raise ValueError("interaction target must reference one unique annotation id")
        refs.add(ref)
        if target.get("status") not in ("candidate", "confirmed"):
            raise ValueError("interaction target must be candidate or confirmed")
        if target["status"] == "confirmed":
            ev = target.get("evidence")
            if not isinstance(ev, dict):
                raise ValueError("confirmed target needs recorded tap evidence")
            point = ev.get("tap_xy")
            after = ev.get("after_image")
            outcome = ev.get("outcome")
            if (
                not isinstance(point, list) or len(point) != 2
                or any(type(n) is not int or not 0 <= n < limit for n, limit in zip(point, size, strict=True))
                or ev.get("before_image") != data["image"]
                or not isinstance(after, str) or not after or after == data["image"]
                or not isinstance(outcome, str) or not outcome.strip()
            ):
                raise ValueError("confirmed target needs a tap, distinct before/after images and a result")


def _validate_label(data: dict, rel: Path, image_path: str) -> None:
    required = {"image", "image_size", "scene_id", "room_id", "view_type", "visit_id",
                "inventory", "puzzle_kind", "hotspots", "review", "source_image"}
    if missing := required - data.keys():
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    room, *scene, name = rel.parts
    if not all(_slug(part) for part in (room, *scene, Path(name).stem)):
        raise ValueError("room, scene and filename must be lowercase slugs")
    scene_id = "_".join((DATASET, room, *scene))
    room_id = None if room == "unassigned" else room
    if data["scene_id"] != scene_id or data["room_id"] != room_id:
        raise ValueError("scene_id or room_id does not match the canonical folder")
    if data["image"] != image_path:
        raise ValueError("image must point to the matching repo-relative JPEG")
    size = data["image_size"]
    if size != IMAGE_SIZE or any(type(n) is not int for n in size):
        raise ValueError(f"image_size must be {IMAGE_SIZE}")
    _validate_layers(data, size)
    view = data["view_type"]
    if not isinstance(view, str) or view not in VIEWS:
        raise ValueError("invalid view_type")
    if "view_state" in data and not _slug(data["view_state"]):
        raise ValueError("view_state must describe an observed state with a slug")
    puzzle = data["puzzle_kind"]
    if (view == "puzzle" and not _slug(puzzle)) or (view != "puzzle" and puzzle is not None):
        raise ValueError("puzzle_kind must be a slug for puzzle views and null otherwise")
    if data["visit_id"] is not None and not _slug(data["visit_id"]):
        raise ValueError("visit_id must be a slug or null")
    inventory = data["inventory"]
    if inventory is not None and (
        not isinstance(inventory, list) or any(not _slug(item) for item in inventory)
    ):
        raise ValueError("inventory must be a list of visible item IDs or null")
    if not isinstance(data["review"], dict) or any(
        not isinstance(note, str) or not note.strip() for note in data["review"].values()
    ):
        raise ValueError("review must map fields to nonempty notes")
    if not isinstance(data["source_image"], str) or not data["source_image"].strip():
        raise ValueError("source_image is required")
    spots = data["hotspots"]
    if not isinstance(spots, list):
        raise ValueError("hotspots must be a list")
    seen = set()
    for spot in spots:
        if not isinstance(spot, dict) or not _slug(spot.get("id")) or not _slug(spot.get("kind")):
            raise ValueError("hotspot requires slug id and kind")
        if spot["id"] in seen:
            raise ValueError(f"duplicate hotspot id: {spot['id']}")
        seen.add(spot["id"])
        if not _bbox(spot.get("bbox"), *size):
            raise ValueError(f"hotspot {spot['id']} has an invalid bbox")


def validate(root: Path) -> tuple[list[str], Counter[str], Counter[str]]:
    """Return fixture errors and counts, using Pillow to decode each JPEG."""
    screen_dir = root / "fixtures" / "screenshots" / DATASET
    label_dir = root / "fixtures" / "labels" / DATASET
    labels = sorted(label_dir.rglob("*.json"))
    images = set(screen_dir.rglob("*.jpg"))
    expected_images = set()
    errors: list[str] = []
    scenes: Counter[str] = Counter()
    puzzles: Counter[str] = Counter()
    puzzle_by_scene: dict[str, str] = {}
    source_names = set()
    image_hashes = set()

    if not 30 <= len(labels) <= 50:
        errors.append(f"expected 30-50 annotations, found {len(labels)}")
    try:
        meta = _object(screen_dir / "meta.json")
        if (meta.get("world_id") != DATASET or meta.get("image_size") != IMAGE_SIZE
                or meta.get("selected_count") != len(labels)):
            raise ValueError("world_id, image_size or selected_count does not match the dataset")
    except (ValueError, OSError) as exc:
        errors.append(f"meta.json: {exc}")

    for label in labels:
        rel = label.relative_to(label_dir)
        if len(rel.parts) not in (3, 4):
            errors.append(f"{rel}: expected room/scene/view.json or room/area/scene/view.json")
            continue
        path = screen_dir / rel.with_suffix(".jpg")
        expected_images.add(path)
        try:
            data = _object(label)
            _validate_label(data, rel, path.relative_to(root).as_posix())
            for target in data["interaction_targets"]:
                if target["status"] == "confirmed":
                    after = root / target["evidence"]["after_image"]
                    if not after.resolve().is_relative_to(root.resolve()) or not after.is_file():
                        raise ValueError("confirmed target needs an existing after-image in the repository")
            with Image.open(path) as img:
                img.load()
                if img.format != "JPEG" or list(img.size) != data["image_size"]:
                    raise ValueError(f"expected JPEG {data['image_size']}, got {img.format} {img.size}")
            digest = sha256(path.read_bytes()).digest()
            if digest in image_hashes or data["source_image"] in source_names:
                raise ValueError("duplicate screenshot or source filename")
            scene = data["scene_id"]
            puzzle = data["puzzle_kind"]
            if puzzle and puzzle != puzzle_by_scene.setdefault(scene, puzzle):
                raise ValueError(f"conflicting puzzle kinds for {scene}")
            image_hashes.add(digest)
            source_names.add(data["source_image"])
            scenes[scene] += 1
            if puzzle:
                puzzles[puzzle] += 1
        except (OSError, ValueError) as exc:
            errors.append(f"{rel}: {exc}")

    for path in sorted(images - expected_images):
        errors.append(f"{path.relative_to(root)}: missing matching annotation")
    return errors, scenes, puzzles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root (default: detected from the script)")
    args = parser.parse_args()
    errors, scenes, puzzles = validate(args.root)
    if errors:
        print("\n".join(errors))
        return 1
    print(f"OK: {sum(scenes.values())} JPEGs, {len(scenes)} scenes, {len(puzzles)} puzzle types")
    labels = [_object(p) for p in (args.root / "fixtures" / "labels" / DATASET).rglob("*.json")]
    for layer in ANNOTATION_LAYERS:
        print(f"{layer}: {sum(len(label[layer]) for label in labels)}")
    confirmed = sum(t["status"] == "confirmed" for label in labels for t in label["interaction_targets"])
    targets = sum(len(label["interaction_targets"]) for label in labels)
    print(f"targets: {targets - confirmed} candidate, {confirmed} confirmed")
    complete = sum(all(label["coverage"][key] == "complete" for key in ANNOTATION_LAYERS) for label in labels)
    print(f"frame coverage: {complete} complete, {len(labels) - complete} partial")
    for title, counts in (("Scenes", scenes), ("Puzzle types", puzzles)):
        print(title)
        for name, count in sorted(counts.items()):
            print(f"  {name}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
