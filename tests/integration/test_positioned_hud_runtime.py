from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.hotspot_history import (
    HotspotContext,
    HotspotFrame,
    HotspotHistory,
    HotspotHistoryInput,
    HotspotSample,
)
from tricky_doors.perception.model_backend import Detection
from tricky_doors.perception.scene_analysis import SceneAnalysis
from tricky_doors.perception.targeted_inspection import InspectionRequest

KITCHEN = Path(__file__).resolve().parents[2] / "fixtures/screenshots/world01/kitchen/overview/fridge_closed.jpg"
SIZE = (2340, 1080)
FALSE_SWITCH = (1987, 967, 2087, 1045)
NEARBY = (1970, 916, 2080, 966)
DOOR = (580, 270, 900, 520)
FALSE_CABINET = (2148, 10, 2227, 63)
FALSE_BOTTLE = (730, 947, 790, 1030)


def _room_backend(perceiver, monkeypatch):
    scene = SceneAnalysis(view_type="room", scene_description="A room with a door.",
                          foreground_objects=["door", "small light switch", "handle", "cabinet", "bottle"])
    monkeypatch.setattr(perceiver.pipeline.analyzer, "analyze", Mock(return_value=scene))
    monkeypatch.setattr(perceiver.pipeline.grounder, "ground", Mock(return_value=(
        Detection("door", DOOR, 0.9, "door"),
        Detection("small light switch", FALSE_SWITCH, 0.9, "small light switch"),
        Detection("handle", NEARBY, 0.85, "handle"),
        Detection("cabinet", FALSE_CABINET, 0.85, "cabinet"),
        Detection("bottle", FALSE_BOTTLE, 0.85, "bottle"),
    )))


@pytest.fixture
def model_adapter():
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from tricky_doors.perception.model_observe import ModelPerceiver

    return ModelPerceiver


def _frame():
    with Image.open(KITCHEN) as source:
        return source.convert("RGB").resize(SIZE)


@pytest.mark.parametrize("mode", ["qwen_dino", "hybrid"])
def test_runtime_filters_hint_counter_before_matching_and_keeps_nearby_target(model_adapter, mode, monkeypatch):
    from tricky_doors.exploration.scoring import DEFAULTS, is_blocked

    model = model_adapter(inference_mode=mode, prediction_reuse="exact", box_filter={"enabled": True},
                          hud_filter={"enabled": True})
    _room_backend(model, monkeypatch)
    frame = _frame()
    first = model.observe(frame, 0)
    assert any(h.kind == "ui" and h.label == "hint_counter" for h in first.hotspots)
    [counter] = [h for h in first.hotspots if h.label == "hint_counter"]
    [back] = [h for h in first.hotspots if h.label == "back"]
    assert is_blocked(counter, DEFAULTS) and not is_blocked(back, DEFAULTS)
    assert {h.bbox for h in first.hotspots if h.kind != "ui"} == {DOOR, NEARBY}
    context = HotspotContext(first.scene_id, "overview", "stable")
    earlier = HotspotFrame(context, ScreenGeometry(SIZE), 0)
    stale = HotspotHistory("old-switch", HotspotSample(earlier, FALSE_SWITCH, "unknown", "small light switch"))
    model.hotspot_history_provider = lambda query: HotspotHistoryInput(context, (stale,))
    changed = frame.copy()
    changed.putpixel((700, 350), (255, 0, 255))
    second = model.observe(changed, 1)
    expected = "generic_dino" if mode == "hybrid" else "qwen_dino"
    assert model.last_inference["path"] == expected
    rejects = model.last_inference["hud_filter"]["rejections"]
    assert {tuple(row["bbox"]) for row in rejects if row["reason"] == "center_in_hud"} == {
        FALSE_SWITCH, FALSE_CABINET, FALSE_BOTTLE,
    }
    assert second.inventory == first.inventory and len(second.inventory) == 2
    assert model.last_hotspot_match.hud_rejections[0]["hotspot_id"] == "old-switch"
    assert not model.last_hotspot_match.reinspection
    assert all(h.id != "old-switch" and h.bbox != FALSE_SWITCH for h in second.hotspots)
    calls = model.pipeline.grounder.ground.call_count
    assert model.observe(changed, 2) == second.model_copy(update={"step": 2})
    assert model.last_inference["path"] == "cache_hit" and model.last_inference["hud_filter"]["reused"]
    assert model.last_inference["hud_history"]["rejections"][0]["hotspot_id"] == "old-switch"
    assert model.pipeline.grounder.ground.call_count == calls


def test_near_cache_cannot_republish_box_when_current_hud_appears(model_adapter, monkeypatch):
    from tricky_doors.perception import two_stage

    frame = _frame()
    model = model_adapter(prediction_reuse="near", hud_filter={"enabled": True})
    _room_backend(model, monkeypatch)
    original = two_stage.inspect_positioned_hud

    def temporarily_hidden(image):
        ui, items, visible = original(image)
        return [row for row in ui if row.label != "hint_counter"], items, {**visible, "hint_counter": False}

    with monkeypatch.context() as patches:
        patches.setattr(two_stage, "inspect_positioned_hud", temporarily_hidden)
        first = model.observe(frame, 0)
    assert any(h.bbox == FALSE_SWITCH for h in first.hotspots)
    next_frame = frame.copy()
    red, green, blue = next_frame.getpixel((600, 300))
    next_frame.putpixel((600, 300), (red - 1 if red else 1, green, blue))
    second = model.observe(next_frame, 1)
    assert all(h.kind == "ui" or h.bbox != FALSE_SWITCH for h in second.hotspots)
    assert model.last_prediction_reuse["reason"] == "hud_changed"
    assert model.last_inference["cache_hud_filter"]["rejections"][0]["bbox"] == list(FALSE_SWITCH)


def test_disabling_positioned_filter_keeps_legacy_observation_behavior(model_adapter, monkeypatch):
    model = model_adapter(hud_filter={"enabled": False})
    _room_backend(model, monkeypatch)
    old = model.observe(_frame(), 0)
    assert any(h.bbox == FALSE_SWITCH and h.kind != "ui" for h in old.hotspots)
    assert all(h.label != "hint_counter" for h in old.hotspots)
    assert "hud_filter" not in model.last_inference


def test_targeted_inspection_rejects_stale_and_fresh_hud_boxes(model_adapter, monkeypatch):
    from tricky_doors.perception.two_stage import GroundedObject

    model = model_adapter(hud_filter={"enabled": True})
    context = HotspotContext("scene", "overview", "stable")
    geometry = ScreenGeometry(SIZE)
    current = HotspotFrame(context, geometry, 1)
    old = HotspotSample(HotspotFrame(context, geometry, 0), FALSE_SWITCH, "unknown", "switch")
    frame = _frame()
    result = model.inspect_target(frame, InspectionRequest(current, history=(old,)))
    assert result.status == "incompatible_history" and "history_box_in_hud" in result.reasons
    assert result.attempts == () and result.hud_rejections[0]["source"] == "history_current_hud"
    blocked = model.inspect_target(frame, InspectionRequest(current, current_bbox=FALSE_SWITCH, target="switch"))
    assert blocked.status == "invalid_request" and blocked.hud_rejections[0]["source"] == "inspection_current_box"
    monkeypatch.setattr(model.pipeline, "_ground", lambda *args, **kwargs: [
        GroundedObject("switch", FALSE_SWITCH, 0.9, model_label="switch"),
        GroundedObject("switch", NEARBY, 0.8, model_label="switch"),
    ])
    result = model.inspect_target(frame, InspectionRequest(current, target="switch"))
    assert result.status == "found" and [candidate.sample.bbox for candidate in result.candidates] == [NEARBY]
    assert result.hud_rejections[0]["source"] == "inspection_grounding"
