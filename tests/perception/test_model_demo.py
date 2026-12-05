"""Offline tests. The fake backend never imports a model runtime or reads fixtures."""

import json
import runpy
import sys
from pathlib import Path

import pytest
from PIL import Image

from tricky_doors.perception.demo import run_demo
from tricky_doors.perception.model_backend import Detection, ModelPrediction
from tricky_doors.perception.refinement import RefinementConfig


class FakeBackend:
    model_id = "fake"
    revision = None

    def predict(self, image):
        assert image.mode == "RGB"
        assert image.size == (20, 12)
        return ModelPrediction(" A test screen. ", (
            Detection(" edge   object ", (-2.1, 7.8, 2.2, 13)),
            Detection("tiny object", (19.1, 0.1, 19.2, 0.2), confidence=0.75),
            Detection("unusable confidence", (9, 4, 11, 6), confidence=float("nan")),
            Detection("out of frame", (-4, -1, -2, 5)),
            Detection("reversed", (5.5, 2, 5.4, 4)),
            Detection("empty", (5.4, 2, 5.4, 4)),
            Detection("nonfinite", (1, 1, float("inf"), 4)),
            Detection(" ", (1, 2, 3, 4)),
        ))


def test_demo_writes_predictions_and_original_size_overlay(tmp_path):
    screenshot = tmp_path / "screenshot.png"
    Image.new("RGBA", (20, 12), "black").save(screenshot)
    original = screenshot.read_bytes()

    json_path, png_path = run_demo(screenshot, tmp_path / "review", FakeBackend(), RefinementConfig(2))

    prediction = json.loads(json_path.read_text(encoding="utf-8"))
    assert prediction["model"] == "fake"
    assert prediction["image_size"] == {"width": 20, "height": 12}
    assert prediction["scene_description"] == "A test screen."
    assert prediction["refinement"] == {"status": "pending", "padding_px": 2}
    edge, tiny, unknown = prediction["detections"]
    assert edge == {
        "label": "edge object", "bbox": [0, 7, 3, 12], "confidence": None,
        "tap_point": [1, 9], "refinement_crop_bbox": [0, 5, 5, 12], "tap_verified": False,
    }
    assert tiny["bbox"] == [19, 0, 20, 1]
    assert tiny["tap_point"] == [19, 0]
    assert tiny["confidence"] == 0.75
    assert unknown["confidence"] is None
    assert all(detection["tap_verified"] is False for detection in prediction["detections"])
    assert screenshot.read_bytes() == original
    with Image.open(png_path) as annotated:
        assert annotated.format == "PNG"
        assert annotated.size == (20, 12)
        assert annotated.getpixel((1, 9)) == (255, 206, 69)


def test_padded_crop_clips_and_remaps_box_edges_and_points():
    image = Image.new("RGB", (10, 8))
    image.putpixel((8, 4), (100, 120, 140))
    crop = RefinementConfig(3).prepare_crop(image, (8, 4, 10, 5))
    assert crop.bbox == (5, 1, 10, 8)
    assert crop.image.size == (5, 7)
    assert crop.image.getpixel((3, 3)) == image.getpixel((8, 4))
    assert crop.remap_bbox((3, 3, 5, 4)) == (8, 4, 10, 5)
    assert crop.remap_point((4, 6)) == (9, 7)
    with pytest.raises(ValueError, match="outside the crop"):
        crop.remap_bbox((1, 1, 6, 4))
    with pytest.raises(ValueError, match="outside the crop"):
        crop.remap_point((5, 6))


def test_crop_rejects_invalid_padding_and_seed_box():
    image = Image.new("RGB", (10, 8))
    for padding in (-1, 0.5, True):
        with pytest.raises(ValueError, match="nonnegative integer"):
            RefinementConfig(padding)
    config = RefinementConfig(0)
    assert config.prepare_crop(image, (9, 7, 10, 8)).image.size == (1, 1)
    with pytest.raises(ValueError, match="outside the screenshot"):
        config.prepare_crop(image, (9, 7, 11, 8))


def test_cli_passes_options_to_fake_backend_and_writes_outputs(tmp_path, monkeypatch, capsys):
    from tricky_doors.perception import florence

    screenshot = tmp_path / "arbitrary.jpg"
    Image.new("RGB", (20, 12)).save(screenshot)
    output = tmp_path / "output"
    script = Path(__file__).resolve().parents[2] / "scripts" / "run_perception_demo.py"

    def fake_florence(device):
        assert device == "cpu"
        return FakeBackend()

    monkeypatch.setattr(florence, "FlorenceBackend", fake_florence)
    monkeypatch.setattr(sys, "argv", [str(script), "--image", str(screenshot), "--output-dir", str(output),
                                    "--device", "cpu", "--crop-padding", "0"])
    runpy.run_path(str(script), run_name="__main__")

    json_path = output / "prediction.json"
    assert str(json_path) in capsys.readouterr().out
    result = json.loads(json_path.read_text(encoding="utf-8"))
    assert result["model"] == "fake"
    assert result["refinement"]["padding_px"] == 0
    assert (output / "annotated.png").is_file()


def test_demo_rejects_output_that_would_overwrite_screenshot(tmp_path):
    screenshot = tmp_path / "annotated.png"
    Image.new("RGB", (20, 12)).save(screenshot)
    with pytest.raises(ValueError, match="overwrite the input screenshot"):
        run_demo(screenshot, tmp_path, FakeBackend())
