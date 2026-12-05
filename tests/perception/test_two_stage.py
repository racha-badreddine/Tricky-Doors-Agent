"""Exercise the pipeline on synthetic images without loading either checkpoint."""

import json
import runpy
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from tricky_doors.perception.hud import HudDetection
from tricky_doors.perception.inventory_identity import TemplateInventoryRecognizer
from tricky_doors.perception.model_backend import Detection
from tricky_doors.perception.refinement import RefinementConfig
from tricky_doors.perception.scene_analysis import SceneAnalysis, parse_analysis
from tricky_doors.perception.two_stage import TwoStagePerceiver


class FakeAnalyzer:
    model_id = "fake-scene"
    revision = None

    def __init__(self, scene_description="A screenshot.", **fields):
        self.scene = SceneAnalysis(scene_description=scene_description, **fields)

    def analyze(self, image):
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (255, 0, 0)
        return self.scene


class FakeGrounder:
    model_id = "fake-grounding"
    revision = None

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def ground(self, image, prompts):
        self.calls.append((image.size, prompts))
        return self.handler(image, prompts)


def _screenshot(tmp_path, size=(120, 90)):
    path = tmp_path / "screenshot.png"
    Image.new("RGB", size, "red").save(path)
    return path


def _run(tmp_path, analyzer, grounder, size=(120, 90), padding=0, **kwargs):
    perceiver = TwoStagePerceiver(analyzer, grounder, RefinementConfig(padding), **kwargs)
    json_path, overlay = perceiver.run(_screenshot(tmp_path, size), tmp_path / "review")
    with Image.open(overlay) as image:
        assert image.size == size and image.format == "PNG"
    return json.loads(json_path.read_text(encoding="utf-8"))


def test_modal_scope_separates_background_and_masks_ui(tmp_path, monkeypatch):
    from tricky_doors.perception import two_stage

    monkeypatch.setattr(two_stage, "inspect_hud", lambda image: (
        [HudDetection("inventory_strip", (2, 75, 15, 88), "hud_chrome")], [], {"inventory_strip": True},
    ))
    analyzer = FakeAnalyzer(
        view_type="close_up", foreground_region=(250, 100, 850, 900),
        foreground_objects=["Metal KEY", "metal key.", "inventory bar"], background_objects=["chair"],
        ui_objects=["inventory bar"],
        puzzle_hints=["A key is visible."], possible_interaction_targets=["metal key"],
        small_objects=[{"label": "candle", "parent": "chair"}],
    )

    def ground(image, prompts):
        assert prompts == ("metal key",)
        assert image.size == (78, 78)
        assert image.getpixel((70, 61)) == (96, 96, 96)
        return (Detection("metal key", (20.5, 30, 26, 33.1), 0.62),
                Detection("metal key", (68, 59, 73, 64), 0.6),
                Detection("metal key", (0, 0, 2, 2), 0.9))

    result = _run(tmp_path, analyzer, FakeGrounder(ground), padding=3, fixed_ui_regions=((95, 65, 100, 70),))
    assert result["foreground_bbox"] == [30, 9, 102, 81]
    assert result["grounding_scope"] == "foreground_crop"
    assert result["background_objects"] == ["chair"]
    assert result["possible_interaction_targets"] == ["metal key"]
    assert result["excluded_ui_regions"] == [[95, 65, 100, 70], [2, 75, 15, 88]]
    obj, = result["detections"]
    assert obj["bbox"] == [47, 36, 53, 40] and obj["confidence"] == 0.62
    assert obj["tap_verified"] is False and result["ui_detections"][0]["tap_verified"] is False
    candle = next(target for target in result["small_object_candidates"] if target["label"] == "candle")
    assert candle["status"] == "parent_outside_foreground" and not candle["attempts"]


def test_optional_refinement_remaps_and_keeps_original_if_crop_misses(tmp_path):
    analyzer = FakeAnalyzer(view_type="room", foreground_objects=["knob", "button"])

    def ground(image, prompts):
        if prompts == ("knob", "button"):
            return (Detection("knob", (1, 1, 11, 11)), Detection("button", (80, 50, 99, 65), 0.7))
        if prompts == ("knob",):
            assert image.size == (15, 15)
            return (Detection("knob", (2, 3, 10, 12), 0.39),)
        assert prompts == ("button",) and image.size == (27, 23)
        return ()

    result = _run(tmp_path, analyzer, FakeGrounder(ground), padding=4, max_refinements=2)
    button, key = result["detections"]
    assert button["stage"] == "first_pass" and button["bbox"] == [80, 50, 99, 65]
    assert key["stage"] == "crop" and key["confidence"] == 0.39
    assert key["first_pass_bbox"] == [1, 1, 11, 11] and key["bbox"] == [2, 3, 10, 12]
    assert key["refinement_crop_bbox"] == [0, 0, 15, 15]
    assert result["refinement"]["attempted"] == 2 and result["refinement"]["accepted"] == 1


@pytest.mark.parametrize(
    "mode", ["located", "recovered", "panel_not_grounded", "grid_unconfirmed", "ambiguous", "misaligned"],
)
def test_grid_emits_cells_only_with_panel_and_unambiguous_geometry(tmp_path, mode):
    analyzer = FakeAnalyzer(view_type="puzzle", foreground_region="center" if mode == "recovered" else None,
                            grid={"rows": 3, "columns": 3, "panel_label": "panel", "cell_label": "tile"})

    def ground(image, prompts):
        if prompts == ("panel",):
            assert image.size == (120, 120)
            return () if mode == "panel_not_grounded" else (Detection("panel", (15, 15, 105, 105), 0.6),)
        assert prompts == ("tile",) and image.size == (90, 90)
        cells = tuple(Detection("tile", (x - 9, y - 9, x + 9, y + 9), 0.5)
                      for y in (15, 45, 75) for x in (15, 45, 75))
        if mode == "grid_unconfirmed":
            return cells[:-1]
        if mode == "ambiguous":
            return (*cells, Detection("tile", (4, 6, 18, 24), 0.5))
        if mode == "misaligned":
            return (Detection("tile", (13, 6, 31, 24), 0.5), *cells[1:])
        return cells

    result = _run(tmp_path, analyzer, FakeGrounder(ground), size=(120, 120))
    if mode == "recovered":
        assert result["grounding_scope"] == "foreground_crop" and result["foreground_source"] == "grid_panel"
        assert result["foreground_region_invalid"] is True
    else:
        assert result["grounding_scope"] == "full_frame"
    grid = result["grid_geometry"]
    if mode in {"located", "recovered"}:
        assert grid["status"] == "located"
        assert [(cell["row"], cell["column"]) for cell in grid["cells"]] == [(r, c) for r in range(3) for c in range(3)]
        assert grid["cells"][0]["bbox"] == [21, 21, 39, 39]
        assert all(cell["tap_verified"] is False for cell in grid["cells"])
    else:
        assert grid == {"status": "panel_not_grounded" if mode == "panel_not_grounded" else "grid_unconfirmed", "cells": []}


def test_unresolved_modal_does_not_ground_world_objects(tmp_path):
    analyzer = FakeAnalyzer(view_type="close_up", foreground_region=(850, 100, 250, 900), foreground_objects=["key"])
    grounder = FakeGrounder(lambda image, prompts: pytest.fail("unexpected grounding call"))
    result = _run(tmp_path, analyzer, grounder)
    assert result["detections"] == [] and result["grounding_scope"] == "unresolved"


def test_unresolved_modal_uses_only_unique_visible_foreground_prompts(tmp_path):
    analyzer = FakeAnalyzer(
        view_type="close_up", foreground_region="center",
        foreground_objects=["cupboard", "book", "unknown item", "maybe a lever", "refrigerator", "fridge"],
        background_objects=["cabinet", "plant"], puzzle_hints=["Find a key"], possible_interaction_targets=["coin"],
    )
    grounder = FakeGrounder(lambda *_: (
        Detection("book", (10, 10, 26, 35), 0.7, "book"), Detection("plant", (45, 30, 75, 65), 0.9, "plant"),
    ))
    result = _run(tmp_path, analyzer, grounder)
    assert grounder.calls == [((120, 90), ("book", "refrigerator"))]
    assert result["grounding_scope"] == "foreground_prompts_full_frame"
    assert result["foreground_bbox"] is None
    assert [box["label"] for box in result["detections"]] == ["book"]
    assert result["small_object_candidates"] == []


def test_context_noun_cannot_inherit_requested_label_and_keep_box_geometry(tmp_path):
    analyzer = FakeAnalyzer(view_type="room", foreground_objects=["book on the table"])
    grounder = FakeGrounder(lambda *_: (Detection("book on the table", (10, 10, 28, 28), 0.8, "table"),))
    result = _run(tmp_path, analyzer, grounder)
    row, = result["detections"]
    assert row["label"] == row["label_status"] == "unknown"
    assert row["bbox"] == [10, 10, 28, 28] and row["model_label"] == "table"
    assert row["proposed_label"] == row["prompt"] == "book on the table"
    assert row["tap_verified"] is False


def test_supported_alias_wins_over_uncertain_duplicate_without_merging_neighbor(tmp_path):
    analyzer = FakeAnalyzer(view_type="room", foreground_objects=["book", "table"])
    grounder = FakeGrounder(lambda *_: (
        Detection("small book", (10, 10, 28, 28), 0.95, "picture"),
        Detection("book", (10, 10, 28, 28), 0.65, "book"),
        Detection("book", (48, 22, 68, 44), 0.60, "book"),
        Detection("", (70, 12, 82, 26), 0.8),
    ))
    result = _run(tmp_path, analyzer, grounder)
    assert [row["label"] for row in result["detections"]] == ["book", "book"]
    assert [row["confidence"] for row in result["detections"]] == [0.65, 0.60]
    assert result["duplicates_removed"] == 1


@pytest.mark.parametrize("family", ["chessboard", "pipe network"])
def test_unsupported_puzzle_separates_panel_type_and_state(tmp_path, family):
    analyzer = FakeAnalyzer(
        view_type="puzzle", foreground_objects=[family],
        grid={"rows": 3, "columns": 3, "panel_label": family, "cell_label": "node"},
    )
    grounder = FakeGrounder(lambda *_: (Detection(family, (10, 10, 85, 75), 0.8, family),))
    result = _run(tmp_path, analyzer, grounder)
    assert grounder.calls == [((120, 90), (family,))]
    assert result["grid_geometry"]["cells"] == []
    puzzle = result["puzzle"]
    assert puzzle["type"] == family.replace(" ", "_")
    assert puzzle["panel_status"] == "located" and puzzle["panel"]["tap_verified"] is False
    assert puzzle["layout_status"] == "unsupported"
    assert puzzle["state"] is None and puzzle["state_status"] == "not_extracted"


def test_inventory_recognizer_uses_only_occupied_slot_crop_and_abstains(tmp_path, monkeypatch):
    from tricky_doors.perception import two_stage

    slot = HudDetection("inventory_item", (3, 70, 19, 86), "inventory_slot_pixels", 2)
    monkeypatch.setattr(two_stage, "inspect_hud", lambda image: ([], [slot], {}))
    analyzer = FakeAnalyzer(view_type="room")
    grounder = FakeGrounder(lambda *_: ())
    result = _run(tmp_path, analyzer, grounder)
    unknown, = result["inventory_detections"]
    assert unknown["item_id"] is None and unknown["identity_status"] == "unknown"

    class Recognizer:
        def recognize(self, crop):
            assert crop.size == (16, 16) and crop.getpixel((0, 0)) == (255, 0, 0)
            return "test_item"

    result = _run(tmp_path, analyzer, grounder, inventory_recognizer=Recognizer())
    item, = result["inventory_detections"]
    assert item["bbox"] == unknown["bbox"] and item["tap_verified"] is False
    assert item["item_id"] == "test_item" and item["identity_status"] == "recognized"


def test_inventory_template_requires_visual_match_and_margin():
    first = Image.new("RGB", (24, 24))
    ImageDraw.Draw(first).rectangle((2, 2, 9, 9), fill="white")
    second = Image.new("RGB", (24, 24))
    ImageDraw.Draw(second).rectangle((14, 14, 21, 21), fill="white")
    recognizer = TemplateInventoryRecognizer({"first": [first], "second": [second]})
    assert recognizer.recognize(first) == "first"
    assert recognizer.recognize(Image.new("RGB", (24, 24))) is None
    assert TemplateInventoryRecognizer({"first": [first], "tie": [first]}).recognize(first) is None


def test_room_grounding_includes_visible_objects_farther_back(tmp_path):
    analyzer = FakeAnalyzer(view_type="room", foreground_objects=["table"], background_objects=["microwave"])

    def ground(image, prompts):
        assert image.size == (120, 90) and prompts == ("table", "microwave")
        return (Detection("microwave", (20, 30, 50, 55), 0.79),)

    result = _run(tmp_path, analyzer, FakeGrounder(ground))
    assert result["detections"][0]["label"] == "microwave"


def test_hud_names_do_not_leak_from_scene_or_detector_into_world(tmp_path):
    analyzer = FakeAnalyzer(view_type="room", foreground_objects=["cup", "inventory bar"])

    def ground(image, prompts):
        assert prompts == ("cup",)
        return (Detection("inventory bar", (0, 0, *image.size), 0.99), Detection("cup", (25, 30, 40, 50), 0.7))

    result = _run(tmp_path, analyzer, FakeGrounder(ground))
    assert [obj["label"] for obj in result["detections"]] == ["cup"]
    assert result["ui_detections"] == []


def test_small_description_is_retried_in_parent_tiles_and_remapped(tmp_path):
    analyzer = FakeAnalyzer(view_type="room", foreground_objects=["aquarium"],
                            scene_description="A small golden key rests inside the aquarium.", puzzle_hints=["tiny screw"])
    hits = 0

    def ground(image, prompts):
        nonlocal hits
        if prompts == ("aquarium",):
            return (Detection("aquarium", (20, 10, 100, 80), 0.7),)
        assert prompts == ("small golden key",)
        if image.size == (84, 74):
            return ()
        hits += 1
        return (Detection("small golden key", (9, 11, 15, 17), 0.61),) if hits == 1 else ()

    result = _run(tmp_path, analyzer, FakeGrounder(ground), padding=2, retry_missed=1)
    key, = result["small_object_candidates"]
    assert key["label"] == "small golden key" and key["parent"] == "aquarium" and key["localized"]
    assert key["attempts"][0]["input_bbox"] == [18, 8, 102, 82]
    assert len(key["attempts"]) == 7 and result["puzzle_hints"] == ["tiny screw"]
    obj = next(item for item in result["detections"] if item["label"] == "small golden key")
    assert obj["bbox"] == [27, 19, 33, 25] and obj["stage"] == "small_crop" and obj["confidence"] == 0.61
    assert obj["tap_verified"] is False


def test_same_class_nested_duplicates_removed_but_repeats_and_other_classes_remain(tmp_path):
    analyzer = FakeAnalyzer(view_type="room", foreground_objects=["cabinet", "door"])
    grounder = FakeGrounder(lambda *_: (
        Detection("cabinetry", (10, 10, 50, 50), 0.91), Detection("cabinets", (10, 10, 39, 48), 0.5),
        Detection("cabinet", (53, 10, 90, 50), 0.81), Detection("door", (10, 10, 39, 48), 0.4),
    ))
    result = _run(tmp_path, analyzer, grounder)
    assert [(obj["label"], obj["confidence"]) for obj in result["detections"]] == [
        ("cabinetry", 0.91), ("cabinet", 0.81), ("door", 0.4),
    ]
    assert result["duplicates_removed"] == 1


@pytest.mark.parametrize("cell_count", [8, 9])
def test_panel_probe_checks_evidence_when_qwen_omits_the_grid_hint(tmp_path, cell_count):
    analyzer = FakeAnalyzer(view_type="room", foreground_region="center", foreground_objects=["puzzle panel"],
                            background_objects=["chair"])

    def ground(image, prompts):
        if prompts == ("puzzle panel",) and image.size == (120, 120):
            return (Detection("puzzle panel", (15, 15, 105, 105), 0.6),)
        if prompts == ("square button",):
            cells = tuple(Detection("square button", (x - 9, y - 9, x + 9, y + 9), 0.5)
                          for y in (15, 45, 75) for x in (15, 45, 75))
            return cells[:cell_count]
        assert prompts == (("puzzle panel",) if cell_count == 9 else ("puzzle panel", "chair"))
        return ()

    result = _run(tmp_path, analyzer, FakeGrounder(ground), size=(120, 120))
    assert result["grid"] is None and result["grid_geometry"]["prompt_source"] == "panel_probe"
    if cell_count == 9:
        assert result["grounding_scope"] == "foreground_crop" and result["foreground_source"] == "grid_panel"
        assert len(result["grid_geometry"]["cells"]) == 9
    else:
        assert result["grid_geometry"]["cells"] == []


def test_parse_qwen_analysis_accepts_fenced_json_and_rejects_invalid_view():
    assert parse_analysis('```json\n{"scene_description": "A room", "view_type": "room"}\n```').view_type == "room"
    with pytest.raises(ValueError, match="valid scene JSON"):
        parse_analysis('{"scene_description": "A room", "view_type": "invalid"}')


def test_parse_qwen_label_objects_without_losing_small_object_parent():
    scene = parse_analysis('''{"scene_description":"A close-up", "view_type":"close_up",
        "foreground_objects":[{"label":"aquarium", "parent":"room"}],
        "ui_objects":"inventory bar", "small_objects":[{"label":"golden key", "parent":"aquarium"}]}''')
    assert scene.foreground_objects == ["aquarium"] and scene.ui_objects == ["inventory bar"]
    assert scene.small_objects[0].parent == "aquarium"


def test_cli_selects_two_stage_models_without_loading_weights(tmp_path, monkeypatch):
    from tricky_doors.perception import grounding_dino, qwen_scene

    script = Path(__file__).resolve().parents[2] / "scripts" / "run_perception_demo.py"
    image = _screenshot(tmp_path)
    output = tmp_path / "cli"
    monkeypatch.setattr(grounding_dino, "GroundingDinoBackend", lambda *args: FakeGrounder(lambda *args: ()))
    monkeypatch.setattr(qwen_scene, "QwenSceneAnalyzer", lambda *args: FakeAnalyzer(view_type="room"))
    monkeypatch.setattr(sys, "argv", [str(script), "--backend", "qwen-dino", "--device", "cpu",
                                    "--image", str(image), "--output-dir", str(output), "--refine", "2",
                                    "--retry-missed", "1"])
    runpy.run_path(str(script), run_name="__main__")
    result = json.loads((output / "prediction.json").read_text(encoding="utf-8"))
    assert result["analyzer"]["model"] == "fake-scene" and result["grounder"]["model"] == "fake-grounding"
    assert result["refinement"]["max_objects"] == 2
    assert result["refinement"]["retry_missed"] == 1
