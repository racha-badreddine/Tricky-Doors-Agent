import json
from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from PIL import Image

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.box_filter import BoxFilterConfig, filter_world
from tricky_doors.perception.collectibles import CollectibleRecoveryConfig
from tricky_doors.perception.hud import HudDetection
from tricky_doors.perception.hud_guard import HudFilterConfig
from tricky_doors.perception.model_backend import Detection
from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer, parse_direct_boxes
from tricky_doors.perception.refinement import RefinementConfig
from tricky_doors.perception.scene_analysis import SceneAnalysis
from tricky_doors.perception.two_stage import TwoStagePerceiver

SIZE = (240, 140)
CHEST = (10, 15, 75, 55)
LEFT_KEY = (85, 72, 96, 84)
RIGHT_KEY = (151, 72, 163, 85)
LID_FRAGMENTS = ((22, 25, 25, 29), (34, 32, 37, 36), (57, 28, 60, 32))


@pytest.fixture
def image():
    # The red and green channels encode crop offsets for the test grounder.
    frame = Image.new("RGB", SIZE)
    frame.putdata([(x, y, 255) for y in range(frame.height) for x in range(frame.width)])
    return frame


def make_pipeline(scene, keys=(), fragments=(), hud=(), **options):
    analyzer = Mock(model_id="scene", revision=None)
    analyzer.analyze.return_value = scene
    grounder = Mock(model_id="grounder", revision=None)

    def ground(crop, prompts):
        left, top, _ = crop.getpixel((0, 0))
        scope = ScreenGeometry(SIZE, (left, top, left + crop.width, top + crop.height))
        objects = []
        if "chest" in prompts:
            objects.append(("chest", CHEST))
        if "key" in prompts:
            # The missed keys only appear in crop inference. Lid fragments appear
            # in full-frame and parent inference, with no corroborating tile.
            if crop.size != SIZE:
                objects.extend(("key", box) for box in keys)
            if crop.size in (SIZE, (65, 40)):
                objects.extend(("key", box) for box in fragments)
        return tuple(Detection(label, (x1 - left, y1 - top, x2 - left, y2 - top), 0.9, label)
                     for label, (x1, y1, x2, y2) in objects if scope.contains_bbox((x1, y1, x2, y2)))

    grounder.ground.side_effect = ground
    pipeline = TwoStagePerceiver(
        analyzer, grounder, RefinementConfig(0), hud_filter=HudFilterConfig(enabled=True),
        collectible_recovery=CollectibleRecoveryConfig(enabled=True, **options),
    )
    pipeline._inspect_hud = lambda frame: ([], list(hud), {"inventory_strip": True}, [slot.bbox for slot in hud])
    return pipeline


def test_wrong_parent_recovers_keys_outside_it_and_rejects_lid_fragments(image):
    scene = SceneAnalysis(scene_description="A chest and a key.", view_type="close_up", foreground_objects=["chest"],
                          foreground_region=(0, 0, 400, 500), small_objects=[{"label": "key", "parent": "chest"}])
    pipeline = make_pipeline(scene, keys=(LEFT_KEY, RIGHT_KEY), fragments=LID_FRAGMENTS)
    prediction = pipeline.predict(image)
    audit = prediction.records["collectible_recovery"]
    assert any(a["source"] == "parent" and a["input_bbox"] == CHEST for a in audit["attempts"])
    assert {obj.bbox for obj in prediction.world if obj.label == "key"} == {LEFT_KEY, RIGHT_KEY}
    assert {r["proposal"]["bbox"] for r in audit["rejected"] if r["reason"] == "no_independent_spatial_support"} == set(
        LID_FRAGMENTS,
    )
    filtered = filter_world(prediction, ScreenGeometry(SIZE), BoxFilterConfig(enabled=True))
    assert sum(kind == "item" for kind in filtered.world_kinds) == 2


@pytest.mark.parametrize("mentions_key", [True, False])
def test_missing_parent_and_unresolved_focus_recover_key_with_vocabulary(image, mentions_key):
    scene = SceneAnalysis(scene_description="A close-up.", view_type="close_up", background_objects=["wall"],
                          small_objects=[{"label": "key", "parent": "missing tray"}] if mentions_key else [])
    pipeline = make_pipeline(scene, keys=(RIGHT_KEY,))
    prediction = pipeline.predict(image)
    assert prediction.records["foreground_bbox"] is None
    [key] = prediction.world
    assert key.label == "key" and key.bbox == RIGHT_KEY


def test_key_absent_and_direct_qwen_box_alone_do_not_publish_hotspots(image):
    scene = SceneAnalysis(scene_description="A close-up.", view_type="close_up",
                          direct_groundings=(Detection("key", RIGHT_KEY, model_label="key"),))
    prediction = make_pipeline(scene, fragments=LID_FRAGMENTS).predict(image)
    assert not prediction.world
    audit = prediction.records["collectible_recovery"]
    assert not audit["accepted"]
    assert any(r["reason"] == "qwen_without_confirmed_dino" for r in audit["rejected"])


def test_direct_box_corroborates_one_cropped_detection(image):
    scene = SceneAnalysis(scene_description="A key.", view_type="close_up",
                          direct_groundings=(Detection("key", RIGHT_KEY, model_label="key"),))
    pipeline = make_pipeline(scene, keys=(RIGHT_KEY,), max_recovery_calls=2)
    prediction = pipeline.predict(image)
    [result] = prediction.records["collectible_recovery"]["accepted"]
    assert result["proposal"]["bbox"] == RIGHT_KEY
    assert [peer["provenance"] for peer in result["corroboration"]] == ["qwen"]


def test_budget_limits_dino_batches_and_does_not_reuse_hud_proposals(image):
    scene = SceneAnalysis(scene_description="A chest and a key.", view_type="close_up", foreground_objects=["chest"],
                          direct_groundings=(Detection("key", RIGHT_KEY, model_label="key"),),
                          qwen_scene_attempts=[{}, {}])
    slot = HudDetection("inventory item", (140, 65, 170, 95), "current_hud", 0)
    pipeline = make_pipeline(scene, fragments=LID_FRAGMENTS, hud=(slot,), max_model_calls=4, max_recovery_calls=1)
    prediction = pipeline.predict(image)
    audit = prediction.records["collectible_recovery"]
    assert pipeline.grounder.ground.call_count == audit["budget"]["dino_batches"] == 2
    assert audit["budget"]["qwen_generations"] == 2
    assert len(audit["attempts"]) == audit["budget"]["recovery_batches"] == 1
    assert audit["budget"]["remaining_model_calls"] == 0
    assert any(r["reason"] == "hud_excluded" and r["proposal"]["bbox"] == RIGHT_KEY for r in audit["rejected"])
    assert not any(obj.label == "key" for obj in prediction.world)


@pytest.mark.parametrize(("model_size", "model_box"), [
    ((1008, 448), [252, 112, 504, 224]),
    ((784, 336), [196, 84, 392, 168]),
])
def test_qwen_maps_resized_boxes_and_crop_origins(model_size, model_box):
    payload = {"space": "model_pixels", "boxes": [
        {"label": "key", "bbox_2d": model_box},
        {"label": "key", "bbox_2d": [False, 0, 20, 30]},
        {"label": "key", "bbox_2d": [2, 1, model_size[0] + 1, 8]},
    ]}
    boxes, audit = parse_direct_boxes(payload, model_size, (2400, 1080))
    assert [obj.bbox for obj in boxes] == [(600, 270, 1200, 540)]
    boxes, _ = parse_direct_boxes(payload, model_size, (2400, 1080), (100, 200, 900, 600))
    assert [obj.bbox for obj in boxes] == [(300, 300, 500, 400)]
    assert [r["reason"] for r in audit["rejections"]] == ["invalid_model_bbox", "invalid_model_bbox"]
    assert not parse_direct_boxes({**payload, "space": "normalized"}, model_size, (2400, 1080))[0]


@pytest.mark.parametrize("scene_retry", [False, True])
def test_qwen_requests_semantics_and_boxes_in_same_generation(monkeypatch, image, scene_retry):
    analyzer = QwenSceneAnalyzer(direct_grounding=True)
    calls = []
    response = json.dumps({"scene_description": "A key.", "view_type": "close_up", "collectible_boxes": {
        "space": "model_pixels", "boxes": [{"label": "key", "bbox_2d": [151, 72, 163, 85]}],
    }})

    @contextmanager
    def session(frame):
        def generate(prompt, limit):
            calls.append(prompt)
            return ("{" if scene_retry and len(calls) == 1 else response), limit, frame.size

        yield generate

    monkeypatch.setattr(analyzer, "_generation_session", session)
    scene = analyzer.analyze(image)
    assert "foreground_objects" in calls[0] and "bbox_2d" in calls[0]
    if scene_retry:
        assert "bbox_2d" not in calls[1]
        assert not scene.direct_groundings
    else:
        assert len(calls) == 1
        assert [box.bbox for box in scene.direct_groundings] == [RIGHT_KEY]
