from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from tricky_doors.perception.model_backend import Detection
from tricky_doors.perception.scene_analysis import SceneAnalysis

FRAME = Path(__file__).resolve().parents[2] / "fixtures/screenshots/world01/kitchen/overview/fridge_closed.jpg"
DOOR = (400, 200, 600, 400)
OTHER_DOOR = (425, 200, 625, 400)  # 0.78 IoU with DOOR.
TINY = (650, 200, 654, 209)


@pytest.mark.parametrize("inference_mode", ["qwen_dino", "hybrid"])
def test_enabled_filter_applies_before_association_and_logs_on_cache_hits(inference_mode, monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from tricky_doors.perception.hotspot_history import HotspotContext, HotspotHistoryInput
    from tricky_doors.perception.model_observe import ModelPerceiver

    perceiver = ModelPerceiver(inference_mode=inference_mode, prediction_reuse="exact", box_filter={"enabled": True})
    scene = SceneAnalysis(view_type="room", scene_description="A door in a room.", foreground_objects=["door"])
    analyze = Mock(return_value=scene)

    def detections(image, prompts, **settings):
        return (Detection("door", DOOR, 0.9, "door"), Detection("door", TINY, 0.85, "door"))

    ground = Mock(side_effect=detections)
    monkeypatch.setattr(perceiver.pipeline.analyzer, "analyze", analyze)
    monkeypatch.setattr(perceiver.pipeline.grounder, "ground", ground)
    perceiver.hotspot_history_provider = lambda query: HotspotHistoryInput(
        HotspotContext(query.scene_id, "overview", "stable"),
    )

    first = perceiver.observe(FRAME, 0)
    with Image.open(FRAME) as source:
        edited = source.convert("RGB")
    edited.putpixel((500, 250), (255, 0, 255))
    second = perceiver.observe(edited, 1)
    assert second.inventory == first.inventory
    assert [h.bbox for h in second.hotspots if h.kind != "ui"] == [DOOR]
    assert {a.current.bbox for a in perceiver.last_hotspot_match.associations if a.current.kind != "ui"} == {DOOR}
    expected_path = "generic_dino" if inference_mode == "hybrid" else "qwen_dino"
    assert perceiver.last_inference["path"] == expected_path
    audit = perceiver.last_inference["box_filter"]
    assert audit["decisions"][0]["reason"] == "below_minimum_edges"
    assert audit["input_count"] == 2 and audit["output_count"] == 1 and not audit["reused"]

    model_calls = (analyze.call_count, ground.call_count)
    assert perceiver.observe(edited, 2) == second.model_copy(update={"step": 2})
    assert (analyze.call_count, ground.call_count) == model_calls
    assert perceiver.last_inference["path"] == "cache_hit" and perceiver.last_inference["box_filter"]["reused"]


def test_enabled_runtime_replaces_legacy_world_dedup_without_affecting_targeted_inspection(monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from tricky_doors.core.geometry import ScreenGeometry
    from tricky_doors.perception.hotspot_history import HotspotContext, HotspotFrame
    from tricky_doors.perception.model_observe import ModelPerceiver
    from tricky_doors.perception.targeted_inspection import InspectionRequest

    def build(enabled):
        perceiver = ModelPerceiver(box_filter={"enabled": enabled})
        scene = SceneAnalysis(view_type="room", scene_description="Two doors.", foreground_objects=["door"])
        monkeypatch.setattr(perceiver.pipeline.analyzer, "analyze", lambda image: scene)
        monkeypatch.setattr(perceiver.pipeline.grounder, "ground", lambda image, prompts: (
            Detection("door", DOOR, 0.9, "door"), Detection("door", OTHER_DOOR, 0.8, "door"),
        ) if "door" in prompts else ())
        return perceiver

    baseline = build(False)
    filtered = build(True)
    first = baseline.observe(FRAME, 0)
    second = filtered.observe(FRAME, 0)
    assert [h.bbox for h in first.hotspots if h.kind == "door"] == [DOOR]
    assert [h.bbox for h in second.hotspots if h.kind == "door"] == [DOOR, OTHER_DOOR]
    context = HotspotContext(second.scene_id, "room", "unchanged")
    request = InspectionRequest(HotspotFrame(context, ScreenGeometry((1600, 720)), 1), target="door")
    assert filtered.inspect_target(FRAME, request) == baseline.inspect_target(FRAME, request)


def test_rejected_generic_puzzle_cue_still_triggers_full_inference(monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from tricky_doors.perception.model_observe import ModelPerceiver

    perceiver = ModelPerceiver(inference_mode="hybrid", box_filter={"enabled": True})
    scene = SceneAnalysis(view_type="room", scene_description="A door in a room.", foreground_objects=["door"])
    analyze = Mock(return_value=scene)

    def detections(image, prompts, **settings):
        door = Detection("door", DOOR, 0.9, "door")
        if settings:
            return door, Detection("puzzle board", (10, 10, 1590, 700), 0.8, "puzzle board")
        return (door,)

    monkeypatch.setattr(perceiver.pipeline.analyzer, "analyze", analyze)
    monkeypatch.setattr(perceiver.pipeline.grounder, "ground", detections)
    perceiver.observe(FRAME, 0)
    with Image.open(FRAME) as source:
        edited = source.convert("RGB")
    edited.putpixel((500, 250), (255, 0, 255))
    perceiver.observe(edited, 1)
    stats = perceiver.last_inference
    assert stats["path"] == "qwen_dino" and stats["fallback_reason"] == "possible_puzzle"
    assert stats["generic_box_filter"]["decisions"][0]["reason"] == "above_maximum_area"
    assert stats["box_filter"]["decisions"] == [] and analyze.call_count == 2
