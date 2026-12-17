import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image

from tricky_doors.perception.model_backend import Detection
from tricky_doors.perception.scene_analysis import SceneAnalysis

ROOT = Path(__file__).resolve().parents[2]
SHOTS = ROOT / "fixtures/screenshots/world01"
KITCHEN = SHOTS / "kitchen/overview/fridge_closed.jpg"
DARK = SHOTS / "living_room/overview/dark_empty_inventory.jpg"
DOOR = (400, 200, 600, 400)
CURRENT_DOOR = (410, 202, 605, 400)
ROOM = SceneAnalysis(view_type="room", scene_description="Game room.", foreground_objects=["a door"])
PUZZLE = SceneAnalysis(view_type="puzzle", scene_description="A keypad puzzle.", foreground_objects=["keypad"])


@pytest.fixture
def hybrid(monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from tricky_doors.perception.model_observe import ModelPerceiver

    def build(**options):
        perceiver = ModelPerceiver(inference_mode="hybrid", **options)
        grounder = perceiver.pipeline.grounder
        analyze = Mock(return_value=ROOM)
        ground = Mock(side_effect=lambda image, prompts, **settings: (
            Detection("door", CURRENT_DOOR, 0.9, "door") if settings else Detection("a door", DOOR, 0.9, "door"),
        ))
        monkeypatch.setattr(perceiver.pipeline.analyzer, "analyze", analyze)
        monkeypatch.setattr(grounder, "ground", ground)
        return perceiver, analyze, ground

    return build


def changed(path=KITCHEN, xy=(500, 250)):
    with Image.open(path) as original:
        frame = original.convert("RGB")
    r, g, b = frame.getpixel(xy)
    frame.putpixel(xy, (255 - r, 255 - g, 255 - b))
    return frame


def test_collectible_reference_demands_fresh_pixels_and_history_cannot_restore_a_key(hybrid):
    from tricky_doors.core.geometry import ScreenGeometry
    from tricky_doors.perception.hotspot_history import (
        HotspotContext,
        HotspotFrame,
        HotspotHistory,
        HotspotHistoryInput,
        HotspotSample,
    )

    perceiver, analyze, ground = hybrid(
        prediction_reuse="near", collectible_recovery={"enabled": True, "max_recovery_calls": 1},
        box_filter={"enabled": True}, hud_filter={"enabled": True},
    )
    key = Detection("key", (320, 280, 355, 320), 0.92, "key")
    analyze.return_value = ROOM.model_copy(update={"direct_groundings": (key,)})
    ground.side_effect = lambda image, prompts, **settings: (key,) if prompts == ("key",) else (
        Detection("door", DOOR, 0.9, "door"),
    )
    first = perceiver.observe(KITCHEN, 0)
    [item] = [h for h in first.hotspots if h.kind == "item"]
    assert item.bbox == key.bbox
    context = HotspotContext(first.scene_id, "room", "same_state")
    previous = HotspotFrame(context, ScreenGeometry((1600, 720)), 0)
    history = HotspotHistory(item.id, HotspotSample(previous, item.bbox, item.kind, item.label))
    perceiver.hotspot_history_provider = lambda query: HotspotHistoryInput(context, (history,))

    analyze.return_value = ROOM
    ground.side_effect = lambda image, prompts, **settings: () if prompts == ("key",) else (
        Detection("door", DOOR, 0.9, "door"),
    )
    frame = changed(xy=(330, 290))
    second = perceiver.observe(frame, 1)
    assert second.scene_id == first.scene_id
    assert all(h.kind != "item" and h.id != item.id for h in second.hotspots)
    assert perceiver.last_inference["fallback_reason"] == "collectibles_need_fresh_check"
    assert perceiver.last_inference["collectible_recovery"]["supplemental_prompt_classes"] == ("key",)
    assert ground.call_args.args[1] == ("key",)
    assert analyze.call_count == 2


def test_collectible_budget_is_shared_with_generic_hybrid_pass(hybrid):
    perceiver, analyze, ground = hybrid(collectible_recovery={"enabled": True, "max_model_calls": 7})
    perceiver.observe(KITCHEN, 0)
    analyze.return_value = ROOM.model_copy(update={"qwen_scene_attempts": [{}, {}]})
    key = Detection("key", (320, 280, 355, 320), 0.92, "key")
    ground.side_effect = lambda image, prompts, **settings: (key,) if settings else (
        Detection("door", DOOR, 0.9, "door"),
    )
    second = perceiver.observe(changed(), 1)
    assert not any(h.kind == "item" for h in second.hotspots)
    assert perceiver.last_inference["fallback_reason"] == "generic_collectibles_need_confirmation"
    calls = perceiver.last_inference["model_calls"]
    assert calls["dino_batches"] + calls["qwen_generations"] <= 7
    assert calls["dino_batches"] == 5 and calls["qwen_generations"] == 2
    assert perceiver.last_inference["collectible_recovery"]["supplemental_prompt_classes"] == ("key",)


def test_hybrid_uses_frozen_v1_settings_and_preserves_association_on_current_boxes(hybrid):
    from tricky_doors.core.geometry import ScreenGeometry
    from tricky_doors.perception.hotspot_history import (
        HotspotContext,
        HotspotFrame,
        HotspotHistory,
        HotspotHistoryInput,
        HotspotSample,
    )

    perceiver, analyze, ground = hybrid(prediction_reuse="exact")
    first = perceiver.observe(KITCHEN, 0)
    assert perceiver.last_inference["path"] == "qwen_dino"
    assert perceiver.last_inference["reason"] == "new_scene"
    assert perceiver.last_inference["qwen_seconds"] > 0 and perceiver.last_inference["dino_seconds"] > 0
    first_door = next(h for h in first.hotspots if h.kind == "door")
    context = HotspotContext(first.scene_id, "overview", "stable")
    earlier = HotspotFrame(context, ScreenGeometry((1600, 720)), 0)
    history = HotspotHistory(first_door.id, HotspotSample(earlier, first_door.bbox, first_door.kind, first_door.label))
    perceiver.hotspot_history_provider = lambda query: HotspotHistoryInput(context, (history,))

    frame = changed()
    current = perceiver.observe(frame, 1)
    assert current.scene_id == first.scene_id and current.inventory == first.inventory
    assert perceiver.last_inference["path"] == "generic_dino"
    assert perceiver.last_inference["reason"] == "known_scene"
    assert perceiver.last_inference["qwen_seconds"] == 0
    assert perceiver.last_inference["dino_seconds"] == perceiver.last_inference["generic_dino_seconds"] > 0
    [door] = [h for h in current.hotspots if h.kind == "door"]
    assert (door.id, door.label, door.bbox) == (first_door.id, first_door.label, CURRENT_DOOR)
    [association] = [a for a in perceiver.last_hotspot_match.associations if a.current.kind == "door"]
    assert association.hotspot_id == first_door.id and association.current.bbox == CURRENT_DOOR
    frozen = json.loads((ROOT / "configs/world01_experiments.json").read_text(encoding="utf-8"))["v1"]
    assert ground.call_args.args[1] == tuple(frozen["prompts"])
    assert ground.call_args.kwargs == {"box_threshold": frozen["box_threshold"], "text_threshold": frozen["text_threshold"]}
    assert analyze.call_count == 1 and ground.call_count == 2
    assert perceiver.pipeline.grounder.box_threshold == 0.30 and perceiver.pipeline.grounder.text_threshold == 0.25

    assert perceiver.observe(frame, 2) == current.model_copy(update={"step": 2})
    assert perceiver.last_inference["path"] == "cache_hit"
    assert perceiver.last_inference["qwen_seconds"] == perceiver.last_inference["dino_seconds"] == 0
    assert analyze.call_count == 1 and ground.call_count == 2


def test_hybrid_revisits_use_per_scene_reference_with_reuse_off(hybrid):
    perceiver, analyze, ground = hybrid(prediction_reuse="off")
    first = perceiver.observe(KITCHEN, 0)
    second = perceiver.observe(DARK, 1)
    assert first.scene_id != second.scene_id and perceiver.last_inference["reason"] == "new_scene"
    frame = changed()
    for step in (2, 3):
        revisit = perceiver.observe(frame, step)
        assert revisit.scene_id == first.scene_id
        assert perceiver.last_inference["path"] == "generic_dino"
        assert perceiver.last_prediction_reuse["outcome"] == "disabled"
    assert analyze.call_count == 2 and ground.call_count == 4


def test_hybrid_runs_full_inference_for_provisional_scene(hybrid):
    perceiver, analyze, ground = hybrid()
    with Image.open(KITCHEN) as screenshot:
        frame = screenshot.convert("RGB")
    frame.paste((100, 100, 100), (0, 0, frame.width, 5 * frame.height // 6))
    first = perceiver.observe(frame, 0)
    assert perceiver.last_identity_evidence.scene.status == "provisional"
    assert perceiver.observe(frame, 1).scene_id == first.scene_id
    assert perceiver.last_inference["path"] == "qwen_dino"
    assert perceiver.last_inference["reason"] == "provisional_scene"
    assert analyze.call_count == ground.call_count == 2


@pytest.mark.parametrize(("xy", "generic_label", "fallback"), [
    ((500, 250), "panel", "possible_puzzle"),
    ((800, 250), "door", "unexplained_world_change"),
])
def test_hybrid_puzzle_transition_refreshes_scene_semantics_and_extraction(hybrid, xy, generic_label, fallback):
    perceiver, analyze, ground = hybrid()
    first = perceiver.observe(KITCHEN, 0)
    analyze.return_value = PUZZLE
    ground.side_effect = lambda image, prompts, **settings: (
        Detection(generic_label, CURRENT_DOOR, 0.9, generic_label),
    ) if settings else ()
    current = perceiver.observe(changed(xy=xy), 1)
    assert current.scene_id == first.scene_id
    assert perceiver.last_inference["fallback_reason"] == fallback
    assert perceiver.last_inference["path"] == "qwen_dino"
    assert perceiver.last_inference["qwen_seconds"] > 0 and perceiver.last_inference["generic_dino_seconds"] > 0
    assert perceiver.last_puzzle_extraction.kind == "keypad"
    assert all(h.kind != "door" for h in current.hotspots)

    analyze.return_value = ROOM
    later = perceiver.observe(KITCHEN, 2)
    assert later.scene_id == first.scene_id and later.puzzle_state is None
    assert perceiver.last_puzzle_extraction is None
    assert perceiver.last_inference["fallback_reason"] == "reference_needs_scene_analysis"
    assert perceiver.last_inference["generic_dino_seconds"] == 0 and analyze.call_count == 3


@pytest.mark.parametrize(("generic", "reason"), [
    ((), "missing_generic_hotspot_semantics"),
    ((Detection("drawer", CURRENT_DOOR, 0.9, "drawer"),), "unconfirmed_hotspot_associations"),
])
def test_hybrid_missing_or_conflicting_current_semantics_run_full_inference(hybrid, generic, reason):
    perceiver, analyze, ground = hybrid()
    perceiver.observe(KITCHEN, 0)
    ground.side_effect = lambda image, prompts, **settings: generic if settings else (
        Detection("cabinet", (700, 240, 780, 400), 0.9, "cabinet"),
    )
    analyze.return_value = ROOM.model_copy(update={"foreground_objects": ["cabinet"]})
    current = perceiver.observe(changed(), 1)
    assert perceiver.last_inference["fallback_reason"] == reason
    assert perceiver.last_inference["path"] == "qwen_dino"
    assert {h.label for h in current.hotspots if h.kind != "ui"} == {"cabinet"}


def test_hybrid_resumed_scene_without_in_memory_semantics_uses_full_inference(hybrid, tmp_path):
    perceiver, _, _ = hybrid()
    first = perceiver.observe(KITCHEN, 0)
    checkpoint = tmp_path / "identity.json"
    perceiver.save_identity_session(checkpoint)
    resumed, analyze, ground = hybrid(identity_session_path=str(checkpoint), resume_identity_session=True)
    assert resumed.observe(changed(), 1).scene_id == first.scene_id
    assert resumed.last_inference["reason"] == "known_scene"
    assert resumed.last_inference["fallback_reason"] == "missing_scene_semantics"
    assert analyze.call_count == ground.call_count == 1


def test_hybrid_falls_back_for_broad_visual_change_inside_matched_object(hybrid):
    perceiver, _, ground = hybrid()
    box = (200, 50, 800, 400)
    ground.side_effect = None
    ground.return_value = (Detection("door", box, 0.9, "door"),)
    first = perceiver.observe(KITCHEN, 0)
    with Image.open(KITCHEN) as source:
        frame = source.convert("RGB")
    change = frame.crop(box).point([value + 1 if value < 255 else value - 1 for value in range(256)] * 3)
    frame.paste(change, box)
    assert perceiver.observe(frame, 1).scene_id == first.scene_id
    assert perceiver.last_inference["fallback_reason"] == "broad_world_change"
    assert perceiver.last_inference["path"] == "qwen_dino"


def test_shared_grounder_loads_once_and_uses_frozen_prompt_batches(monkeypatch):
    from tricky_doors.perception.grounding_dino import GENERIC_V1_PROMPTS, GroundingDinoBackend

    class Inputs(dict):
        input_ids = object()

        def to(self, device):
            return self

    backend = GroundingDinoBackend("cpu")
    processor = Mock(return_value=Inputs())
    processor.post_process_grounded_object_detection.return_value = [{"text_labels": [], "boxes": [], "scores": []}]
    model = Mock()

    def load():
        backend._processor = processor
        backend._model = model
        backend._torch = Mock(inference_mode=nullcontext)

    loader = Mock(side_effect=load)
    monkeypatch.setattr(backend, "_load", loader)
    frame = Image.new("RGB", (20, 9))
    backend.ground(frame, ("door",))
    backend.ground(frame, GENERIC_V1_PROMPTS, box_threshold=0.28, text_threshold=0.24)
    backend.ground(frame, ("key",))
    loader.assert_called_once()
    assert model.call_count == 5
    assert [call.kwargs["text"][0] for call in processor.call_args_list] == [
        ["door"], *(list(GENERIC_V1_PROMPTS[i:i + 8]) for i in range(0, 24, 8)), ["key"],
    ]
    posts = processor.post_process_grounded_object_detection.call_args_list
    assert [(call.kwargs["threshold"], call.kwargs["text_threshold"]) for call in posts] == [
        (0.30, 0.25), (0.28, 0.24), (0.28, 0.24), (0.28, 0.24), (0.30, 0.25),
    ]


def test_failed_generic_inference_reports_the_attempted_path(hybrid):
    perceiver, analyze, ground = hybrid()
    perceiver.observe(KITCHEN, 0)
    ground.side_effect = RuntimeError("test backend failure")
    with pytest.raises(RuntimeError, match="test backend failure"):
        perceiver.observe(changed(), 1)
    assert perceiver.last_inference["path"] == "generic_dino"
    assert perceiver.last_inference["reason"] == "known_scene"
    assert perceiver.last_inference["generic_dino_seconds"] > 0
    assert analyze.call_count == 1
