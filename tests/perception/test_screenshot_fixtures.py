"""Offline checks for issue #40, enabled when the vision extra is installed."""

import json
import runpy
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


@unittest.skipUnless(find_spec("PIL"), "Pillow is provided by the vision extra")
class ScreenshotFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = runpy.run_path(str(ROOT / "scripts" / "validate_screenshot_fixtures.py"))

    def test_curated_dataset_decodes_and_matches_annotations(self):
        errors, scenes, puzzles = self.validator["validate"](ROOT)
        self.assertEqual(errors, [])
        self.assertTrue(30 <= sum(scenes.values()) <= 50)
        self.assertGreaterEqual(len(puzzles), 2)

    def test_under_sink_puzzle_has_its_own_scene(self):
        label_dir = ROOT / "fixtures" / "labels" / "world01"
        rel = Path("kitchen/under_sink/water_supply/pipes_and_valves.json")
        data = json.loads((label_dir / rel).read_text(encoding="utf-8"))
        self.assertEqual(data["room_id"], "kitchen")
        self.assertEqual(data["view_type"], "puzzle")
        self.assertEqual(data["puzzle_kind"], "pipe_rotation")
        validate_label = self.validator["_validate_label"]
        validate_label(data, rel, data["image"])
        with self.assertRaisesRegex(ValueError, "canonical folder"):
            validate_label(dict(data, scene_id="world01_kitchen_under_sink"), rel, data["image"])

    def test_rejects_wrong_scene_id_and_invalid_bounding_boxes(self):
        label_dir = ROOT / "fixtures" / "labels" / "world01"
        path = next(label_dir.rglob("*.json"))
        rel = path.relative_to(label_dir)
        data = json.loads(path.read_text(encoding="utf-8"))
        validate_label = self.validator["_validate_label"]
        image = data["image"]
        with self.assertRaisesRegex(ValueError, "canonical folder"):
            validate_label(dict(data, scene_id="wrong_scene"), rel, image)
        for box in ([0, 0, 1601, 720], [0, 0, 1600, 721], [1, 1, 1, 2], [0.0, 0, 10, 10]):
            with self.subTest(box=box), self.assertRaisesRegex(ValueError, "invalid bbox"):
                validate_label(dict(data, hotspots=[{"id": "test", "kind": "ui", "bbox": box}]), rel, image)
        validate_label(dict(data, hotspots=[{"id": "test", "kind": "ui", "bbox": [0, 0, 1600, 720]}]), rel, image)

    def test_extended_annotations_separate_geometry_from_tap_evidence(self):
        covered = ROOT / "fixtures" / "labels" / "world01"
        door = covered / "living_room" / "door_lock" / "key_in_inventory.json"
        data = json.loads(door.read_text(encoding="utf-8"))
        validate = self.validator["_validate_layers"]
        validate(data, [1600, 720])
        self.assertTrue({"handle", "keyhole"} <= {obj["id"] for obj in data["objects"]})
        self.assertTrue(any(item["item_id"] == "key" for item in data["inventory_detections"]))
        for target, error in (
            ({"ref": "missing", "status": "candidate"}, "annotation id"),
            ({"ref": "keyhole", "status": "confirmed"}, "recorded tap evidence"),
        ):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, error):
                validate(dict(data, interaction_targets=[target]), [1600, 720])
        item = dict(data["inventory_detections"][0], bbox=[0, 0, 1600, 721])
        with self.assertRaisesRegex(ValueError, "inventory_detections .* invalid bbox"):
            validate(dict(data, inventory_detections=[item]), [1600, 720])
        hidden = covered / "living_room" / "chessboard" / "instructions.json"
        data = json.loads(hidden.read_text(encoding="utf-8"))
        self.assertEqual(data["coverage"]["inventory_detections"], "occluded")
        self.assertEqual(data["inventory_detections"], [])

    def test_reports_invalid_json_and_undecodable_image(self):
        label_dir = ROOT / "fixtures" / "labels" / "world01"
        source = next(label_dir.rglob("*.json"))
        data = json.loads(source.read_text(encoding="utf-8"))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            label = root / label_dir.relative_to(ROOT) / source.relative_to(label_dir)
            label.parent.mkdir(parents=True)
            label.write_text("{", encoding="utf-8")
            errors, _, _ = self.validator["validate"](root)
            self.assertTrue(any("Expecting" in error for error in errors), errors)
            label.write_text(json.dumps(data), encoding="utf-8")
            image = root / data["image"]
            image.parent.mkdir(parents=True)
            image.write_bytes(b"not an image")
            errors, _, _ = self.validator["validate"](root)
            self.assertTrue(any("cannot identify image" in error for error in errors), errors)

            from PIL import Image

            Image.new("RGB", (10, 10)).save(image)
            errors, _, _ = self.validator["validate"](root)
            self.assertTrue(any("got JPEG (10, 10)" in error for error in errors), errors)
