import json
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.app.main import main
from tricky_doors.contracts.observation import Observation
from tricky_doors.core.config import load_config
from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.core.protocols import Perceiver
from tricky_doors.core.registries import PERCEIVERS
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
from tricky_doors.perception.validator import validate
from tricky_doors.strategy.episode_log import RunRecorder

FIXTURES = Path(__file__).resolve().parents[2] / "fixtures/screenshots/world01"
KITCHEN = FIXTURES / "kitchen/overview/fridge_closed.jpg"
DARK = FIXTURES / "living_room/overview/dark_empty_inventory.jpg"
LIT = FIXTURES / "living_room/overview/lit_bottle_and_chair_leg.jpg"


@pytest.fixture
def adapter():
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    from tricky_doors.perception import model_observe

    return model_observe


@pytest.fixture
def model_config(adapter, cfg_path, tmp_path, monkeypatch):
    def make(*, scenes=(), templates=None, names=(), detections=(), foreground_region=None, online=False):
        options = {}
        if not online:
            registry = adapter.SceneIdentifier()
            for scene_id, path in scenes:
                registry.register(path, scene_id)
            registry_path = tmp_path / "scenes.json"
            registry.save(registry_path)
            options = {"scene_registry": str(registry_path), "inventory_templates": templates or {}}
        scene = SceneAnalysis(
            scene_description="Visible game screenshot.",
            view_type="close_up" if foreground_region else "room",
            foreground_region=foreground_region,
            foreground_objects=list(names),
        )

        def ground(self, image, prompts):
            return tuple(d for d in detections if d.label in prompts)

        monkeypatch.setattr(adapter.QwenSceneAnalyzer, "analyze", lambda self, image: scene)
        monkeypatch.setattr(adapter.GroundingDinoBackend, "ground", ground)
        return load_config(cfg_path("model_perception"), {"perception": {"options": options}})

    return make


def _templates(path, item_ids, tmp_path):
    # Copy the detected crops to exercise the actual template loader and matcher.
    # Using the query frame as a template demonstrates wiring, not identity accuracy.
    from tricky_doors.perception.hud import inspect_hud

    with Image.open(path) as image:
        _, slots, _ = inspect_hud(image)
        templates = {}
        for item_id, slot in zip(item_ids, slots, strict=False):
            crop = tmp_path / f"{item_id}-{slot.slot_index}.png"
            image.crop(slot.bbox).save(crop)
            templates.setdefault(item_id, []).append(str(crop))
    return templates


def test_fixture_builds_valid_observation(adapter, model_config, tmp_path, monkeypatch):
    detections = (
        Detection("door", (-2, 100.4, 120.8, 240.2), 0.91, "door"),
        Detection("cabinet", (300, 200, 380, 300), 0.85, "cabinet"),
        Detection("rope", (400, 200, 460, 275), 0.83, "rope"),
        Detection("chessboard", (800, 200, 970, 350), 0.93, "chessboard"),
        Detection("candle", (1000, 200, 1050, 265), 0.81, "lamp"),
        Detection("door", (20, 20, 10, 10), 0.99, "door"),
        Detection("rope", (1700, 10, 1800, 50), 0.99, "rope"),
        Detection("cabinet", (float("nan"), 20, 50, 60), 0.99, "cabinet"),
        Detection("door", (480, 620, 530, 680), 0.99, "door"),
    )
    cfg = model_config(
        scenes=[("kitchen", KITCHEN)],
        templates=_templates(KITCHEN, ["bottle", "match"], tmp_path),
        names=[d.label for d in detections], detections=detections,
    )
    perceiver = build(cfg).perceiver
    assert isinstance(perceiver, Perceiver)
    assert isinstance(perceiver, adapter.ModelPerceiver)
    assert PERCEIVERS.get("qwen_dino") is adapter.ModelPerceiver

    def no_artifacts(*args, **kwargs):
        pytest.fail("Observation should not generate review artifacts")

    monkeypatch.setattr("tricky_doors.perception.two_stage.write_artifacts", no_artifacts)
    obs = perceiver.observe(KITCHEN.read_bytes(), 4)
    assert type(obs) is Observation
    assert Observation.model_validate_json(obs.model_dump_json()) == obs
    assert validate(obs, (1600, 720)) == []
    assert obs.step == 4 and obs.scene_id == "kitchen"
    assert obs.source == "Qwen/Qwen2.5-VL-3B-Instruct + IDEA-Research/grounding-dino-tiny"
    assert obs.confidence == 0.0
    assert obs.puzzle_kind is None and obs.puzzle_state is None and obs.texts == []
    assert {(h.label, h.kind, h.bbox) for h in obs.hotspots if h.kind != "ui"} == {
        ("door", "door", (0, 100, 121, 241)),
        ("cabinet", "container", (300, 200, 380, 300)),
        ("rope", "item", (400, 200, 460, 275)),
        ("chessboard", "puzzle", (800, 200, 970, 350)),
        (None, "unknown", (1000, 200, 1050, 265)),
    }
    assert {h.label for h in obs.hotspots if h.kind == "ui"} == {"menu", "back", "hint", "currency_plus"}
    assert [(item.id, item.xy) for item in obs.inventory] == [("bottle", (514, 662)), ("match", (610, 662))]
    assert len({h.id for h in obs.hotspots}) == len(obs.hotspots)
    assert perceiver.observe(KITCHEN, 4) == obs


def test_supported_revisit_and_missing_detections(model_config, tmp_path):
    cfg = model_config(
        scenes=[("living_room", DARK), ("kitchen", KITCHEN)],
        templates=_templates(LIT, ["colored_chips", "chair_leg", "bottle"], tmp_path),
    )
    perceiver = build(cfg).perceiver
    first = perceiver.observe(DARK, 0)
    later = perceiver.observe(LIT, 1)
    assert first.scene_id == later.scene_id == "living_room"
    assert all(h.kind == "ui" for obs in (first, later) for h in obs.hotspots)
    assert first.inventory == []
    assert {item.id for item in later.inventory} == {"colored_chips", "chair_leg", "bottle"}
    earlier_ui = {h.label: h.id for h in first.hotspots}
    assert all(h.id == earlier_ui[h.label] for h in later.hotspots if h.label in earlier_ui)


def test_crop_result_stays_in_full_frame_pixels(model_config):
    cfg = model_config(
        scenes=[("living_room", DARK)], names=["door"],
        detections=[Detection("door", (10, 20, 80, 90), 0.9, "door")],
        foreground_region=(250, 250, 750, 750),
    )
    obs = build(cfg).perceiver.observe(DARK, 0)
    assert next(h.bbox for h in obs.hotspots if h.kind == "door") == (386, 176, 456, 246)


def test_perceptual_hash_resolves_inventory_from_an_independent_fixture(adapter, model_config, tmp_path):
    reference = FIXTURES / "kitchen/microwave/door_closed.jpg"
    cfg = model_config(
        scenes=[("kitchen", KITCHEN)], templates=_templates(reference, ["item_01", "item_02", "item_03"], tmp_path),
    )
    perceiver = build(cfg).perceiver
    assert isinstance(perceiver.pipeline.inventory_recognizer, adapter.PerceptualHashInventoryRecognizer)
    assert [(item.id, item.xy) for item in perceiver.observe(KITCHEN, 1).inventory] == [
        ("item_01", (514, 662)), ("item_02", (610, 662)),
    ]


@pytest.mark.parametrize(("scenes", "status"), [
    ([], "empty_registry"),
    ([("living_room", DARK)], "unknown"),
    ([("kitchen", KITCHEN), ("another_view", KITCHEN)], "ambiguous"),
])
def test_scene_abstention_stops_before_inference(adapter, model_config, monkeypatch, scenes, status):
    cfg = model_config(scenes=scenes)

    def no_inference(*args):
        pytest.fail("Scene abstention must stop before inference")

    monkeypatch.setattr(adapter.TwoStagePerceiver, "predict", no_inference)
    with pytest.raises(adapter.ObservationUnavailable, match=rf"abstained: {status}"):
        build(cfg).perceiver.observe(KITCHEN, 0)


def test_invalid_frame_abstains(adapter, model_config):
    cfg = model_config(scenes=[("living_room", DARK)])
    with pytest.raises(adapter.ObservationUnavailable, match="Cannot identify scene"):
        build(cfg).perceiver.observe(b"invalid image", 0)


@pytest.mark.parametrize(("ids", "reason"), [
    ([], "no recognized item ID"),
    (["bottle"], "no recognized item ID"),
    (["bottle", "bottle"], "multiple slots"),
])
def test_unresolved_inventory_does_not_emit_partial_observation(adapter, model_config, tmp_path, ids, reason):
    cfg = model_config(scenes=[("kitchen", KITCHEN)], templates=_templates(KITCHEN, ids, tmp_path))
    with pytest.raises(adapter.ObservationUnavailable, match=reason):
        build(cfg).perceiver.observe(KITCHEN, 0)


def test_hidden_inventory_is_not_an_empty_inventory(adapter, model_config, monkeypatch):
    cfg = model_config(scenes=[("living_room", DARK)])
    monkeypatch.setattr(
        "tricky_doors.perception.two_stage.inspect_hud",
        lambda image: ([], [], {"inventory_strip": False}),
    )
    with pytest.raises(adapter.ObservationUnavailable, match="Inventory strip is not visible"):
        build(cfg).perceiver.observe(DARK, 0)


@pytest.mark.parametrize("unresolved_after_tap", [False, True])
def test_agent_loop_consumes_observation_on_replay(adapter, model_config, tmp_path, unresolved_after_tap):
    cfg = model_config(
        scenes=[("living_room", DARK), ("kitchen", KITCHEN)],
        names=["door"], detections=[Detection("door", (400, 200, 600, 400), 0.9, "door")],
    )
    cfg.perception.options["prediction_reuse"] = "exact"
    cfg.device.kind = "replay"
    replay = tmp_path / "replay"
    replay.mkdir()
    cfg.device.options = {"folder": str(replay)}
    frames = (DARK, KITCHEN, DARK) if unresolved_after_tap else (DARK, DARK)
    for index, path in enumerate(frames):
        with Image.open(path) as image:
            image.save(replay / f"{index}.png")
    parts = build(cfg)
    recorder = RunRecorder(tmp_path / "run", save_frames=False)
    agent = Agent(cfg, parts, recorder=recorder)
    if unresolved_after_tap:
        # The original loop raises the abstention. The newer loop on main
        # records it, retries the same capture, and ends the episode cleanly.
        try:
            result = agent.run()
        except adapter.ObservationUnavailable as exc:
            assert "no recognized item ID" in str(exc)
        else:
            assert result.steps == 1 and not result.solved
            assert any("no recognized item ID" in row.get("perception_error", "") for row in agent.log.records)
        assert parts.world.scene_id == "living_room" and not parts.world.state.attempts
        assert not parts.world.state.transitions and not parts.world.state.facts
    else:
        assert agent.run().steps == 1
        [attempt] = parts.world.state.attempts
        assert attempt.outcome == "no_change"
        assert parts.world.hotspots()[0].id == attempt.target
        observation_dir = recorder.dir / "observations"
        first = json.loads((observation_dir / "obs_0000.json").read_text())
        repeated = json.loads((observation_dir / "obs_0001.json").read_text())
        assert first["prediction_reuse"]["reason"] == "empty_cache"
        assert repeated["prediction_reuse"]["outcome"] == "hit"
        assert repeated["prediction_reuse"]["pipeline_seconds"] == 0
    assert parts.device.taps == [(500, 300)]


def test_model_config_check(adapter, cfg_path, capsys):
    perceiver_type = adapter.ModelPerceiver
    with patch.object(perceiver_type, "__init__", autospec=True, side_effect=perceiver_type.__init__) as constructor:
        assert main(["--config", cfg_path("model_perception"), "--check"]) == 0

    constructor.assert_called_once()
    options = constructor.call_args.kwargs
    assert options["identity_mode"] is None
    assert options["identity_session_path"] is None
    assert options["resume_identity_session"] is False
    assert "perceiver: qwen_dino" in capsys.readouterr().out


def test_online_fixture_observations_and_resume(model_config, tmp_path):
    cfg = model_config(
        online=True, names=["door"], detections=[Detection("door", (400, 200, 600, 400), 0.9, "door")],
    )
    checkpoint = tmp_path / "identities.json"
    cfg.perception.options["identity_session_path"] = str(checkpoint)
    perceiver = build(cfg).perceiver
    assert not checkpoint.exists()

    first = perceiver.observe(KITCHEN, 0)
    assert validate(first, (1600, 720)) == []
    assert first.scene_id.startswith("scene_") and first.scene_id.endswith("_0001")
    assert {item.xy for item in first.inventory} == {(514, 662), (610, 662)}
    assert [item.id.rsplit("_", 1)[-1] for item in first.inventory] == ["0001", "0002"]
    assert next(h.bbox for h in first.hotspots if h.label == "door") == (400, 200, 600, 400)
    assert perceiver.last_identity_evidence.scene.status == "registered"
    assert perceiver.last_identity_evidence.inventory.identities_certain
    assert first.confidence == 0.0 and first.puzzle_state is None and first.puzzle_kind is None
    assert Observation.model_validate_json(first.model_dump_json()) == first

    second = perceiver.observe(DARK, 1)
    assert second.scene_id != first.scene_id and second.inventory == []
    assert perceiver.last_identity_evidence.inventory.visibility == "visible_empty"
    assert perceiver.observe(KITCHEN, 0) == first
    with pytest.raises(FileExistsError, match="Identity checkpoint exists"):
        build(cfg)
    cfg.perception.options["resume_identity_session"] = True
    assert build(cfg).perceiver.observe(KITCHEN, 0) == first
    cfg.perception.options["resume_identity_session"] = False
    cfg.perception.options["identity_session_path"] = None
    independent = build(cfg).perceiver.observe(KITCHEN, 0)
    assert independent.scene_id != first.scene_id
    assert not {item.id for item in independent.inventory} & {item.id for item in first.inventory}


@pytest.mark.parametrize(("visible", "complete", "status"), [
    (False, False, "unavailable"),
    (True, False, "partial"),
])
def test_online_unavailable_inventory_leaves_registry_intact(
    adapter, model_config, monkeypatch, tmp_path, visible, complete, status,
):
    cfg = model_config(online=True)
    checkpoint = tmp_path / "identities.json"
    cfg.perception.options["identity_session_path"] = str(checkpoint)
    perceiver = build(cfg).perceiver
    first = perceiver.observe(KITCHEN, 0)
    saved = checkpoint.read_bytes()
    with monkeypatch.context() as patch:
        patch.setattr(
            "tricky_doors.perception.two_stage.inspect_hud",
            lambda image: ([], [], {"inventory_strip": visible, "inventory_complete": complete}),
        )
        with pytest.raises(adapter.ObservationUnavailable) as error:
            perceiver.observe(DARK, 1)
        assert error.value.inventory.visibility == status
        assert not error.value.inventory.identities_certain
        assert perceiver.last_identity_evidence.scene is None
    assert checkpoint.read_bytes() == saved
    assert perceiver.observe(KITCHEN, 0) == first
    assert perceiver.observe(DARK, 2).scene_id.endswith("_0002")


def test_online_duplicate_occupancy_keeps_the_observation(adapter, model_config, monkeypatch):
    from tricky_doors.perception.hud import HudDetection

    cfg = model_config(
        online=True, names=["door"], detections=[Detection("door", (400, 200, 600, 400), 0.9, "door")],
    )
    slots = [
        HudDetection("inventory_item", (470, 630, 550, 700), "test", 0),
        HudDetection("inventory_item", (570, 630, 650, 700), "test", 1),
    ]
    monkeypatch.setattr(
        "tricky_doors.perception.two_stage.inspect_hud",
        lambda image: ([], slots, {"inventory_strip": True}),
    )
    with Image.open(KITCHEN) as source:
        image = source.copy()
    image.paste(image.crop(slots[0].bbox), slots[1].bbox)
    perceiver = build(cfg).perceiver
    first = perceiver.observe(image, 0)
    assert len({item.id for item in first.inventory}) == 2
    assert [item.xy for item in first.inventory] == [slot.tap_point for slot in slots]
    assert any(h.label == "door" for h in first.hotspots)
    evidence = perceiver.last_identity_evidence.inventory
    assert evidence.visibility == "visible_items" and not evidence.identities_certain
    assert all(item.status == "provisional" for item in evidence.items)
    assert perceiver.observe(image, 0) == first


def test_online_failed_validation_does_not_consume_scene_or_item_ids(adapter, model_config, monkeypatch, tmp_path):
    cfg = model_config(online=True)
    checkpoint = tmp_path / "identities.json"
    cfg.perception.options["identity_session_path"] = str(checkpoint)
    perceiver = build(cfg).perceiver
    with monkeypatch.context() as patch:
        patch.setattr(adapter, "validate", lambda *args: ["invalid test observation"])
        with pytest.raises(adapter.ObservationUnavailable, match="invalid test observation"):
            perceiver.observe(KITCHEN, 0)
    assert not checkpoint.exists()
    observed = perceiver.observe(KITCHEN, 0)
    assert observed.scene_id.endswith("_0001")
    assert [item.id.rsplit("_", 1)[-1] for item in observed.inventory] == ["0001", "0002"]


def test_agent_replay_enters_unseen_scene_and_returns_to_first(model_config, monkeypatch, tmp_path):
    cfg = model_config(
        online=True, names=["door"], detections=[Detection("door", (400, 200, 600, 400), 0.9, "door")],
    )
    cfg.device.kind = "replay"
    cfg.device.options = {"folder": str(tmp_path)}
    for index, path in enumerate((DARK, KITCHEN, DARK)):
        with Image.open(path) as image:
            image.save(tmp_path / f"{index}.png")
    parts = build(cfg)
    observations = []
    observe = parts.perceiver.observe

    def record(frame, step):
        obs = observe(frame, step)
        observations.append(obs)
        return obs

    monkeypatch.setattr(parts.perceiver, "observe", record)
    assert Agent(cfg, parts).run().solved
    first, second, last = observations
    assert first.scene_id == last.scene_id != second.scene_id
    assert first.inventory == last.inventory == [] and len(second.inventory) == 2
    assert parts.world.scene_id == first.scene_id
    assert len(parts.world.state.scenes) == 2


@pytest.mark.parametrize("provisional", [False, True])
def test_opt_in_history_preserves_id_in_online_scene(model_config, monkeypatch, provisional):
    cfg = model_config(
        online=True, names=["door"], detections=[Detection("door", (400, 200, 600, 400), 0.9, "door")],
    )
    cfg.perception.options["prediction_reuse"] = "exact"
    perceiver = build(cfg).perceiver
    records = []
    queries = []

    def supply(query):
        queries.append(query)
        return HotspotHistoryInput(HotspotContext(query.scene_id, "overview", "stable"), tuple(records), query.step + 100)

    perceiver.hotspot_history_provider = supply
    with Image.open(KITCHEN) as screenshot:
        image = screenshot.copy()
    if provisional:
        image.paste((100, 100, 100), (0, 0, image.width, 5 * image.height // 6))
    first = perceiver.observe(image, 0)
    assert (perceiver.last_identity_evidence.scene.status == "provisional") == provisional
    assert first.step == 0 and perceiver.last_hotspot_match.frame.step == 100
    first_sample = next(a.current for a in perceiver.last_hotspot_match.associations if a.current.kind == "door")
    assert first_sample.source == "grounding_dino" and first_sample.score == 0.9
    records.extend((
        HotspotHistory("persisted-door", first_sample),
        HotspotHistory("missed-container", HotspotSample(first_sample.frame, (700, 200, 770, 250), "container")),
    ))
    monkeypatch.setattr(perceiver.pipeline.grounder, "ground", lambda image, prompts: (
        Detection("door", (415, 205, 615, 405), 0.8, "door"),
    ) if "door" in prompts else ())
    second = perceiver.observe(image, 1)
    assert queries[0].scene_id == queries[1].scene_id == first.scene_id == second.scene_id
    door = next(h for h in second.hotspots if h.kind == "door")
    assert door.id == "persisted-door" and door.bbox == (415, 205, 615, 405)
    assert second.inventory == first.inventory
    assert [row.history.hotspot_id for row in perceiver.last_hotspot_match.reinspection] == ["missed-container"]
    assert all(h.id != "missed-container" for h in second.hotspots)
    assert perceiver.last_hotspot_match.frame.excluded_regions
    assert perceiver.last_prediction_reuse["reason"] == "hotspot_ids_changed"
    third = perceiver.observe(image, 2)
    assert third.hotspots == second.hotspots
    assert perceiver.last_prediction_reuse["reason"] == "exact_frame"
    assert perceiver.last_hotspot_match.frame.step == 102


def test_opt_in_never_reuses_fallback_id_for_incompatible_history(model_config):
    cfg = model_config(
        online=True, names=["door"], detections=[Detection("door", (400, 200, 600, 400), 0.9, "door")],
    )
    perceiver = build(cfg).perceiver
    first = perceiver.observe(KITCHEN, 0)
    assert perceiver.last_hotspot_match is None
    door = next(h for h in first.hotspots if h.kind == "door")
    old = HotspotFrame(HotspotContext(first.scene_id, "overview", "before"), ScreenGeometry((1600, 720)), 0)
    historical = HotspotHistory(door.id, HotspotSample(old, door.bbox, door.kind, door.label))

    perceiver.hotspot_history_provider = lambda query: HotspotHistoryInput(
        HotspotContext(query.scene_id, "overview", "after"), (historical,),
    )
    second = perceiver.observe(KITCHEN, 1)
    new = next(h for h in second.hotspots if h.kind == "door")
    assert new.bbox == door.bbox and new.id != door.id
    assert not perceiver.last_hotspot_match.reinspection
    perceiver.hotspot_history_provider = lambda query: HotspotHistoryInput(
        HotspotContext("different-scene", "overview", "before"), (historical,),
    )
    assert perceiver.observe(KITCHEN, 0) == first
    assert perceiver.last_hotspot_match is None


def test_targeted_adapter_reuses_backend_without_changing_normal_observation(model_config, monkeypatch):
    cfg = model_config(
        online=True, names=["door"], detections=[Detection("door", (400, 200, 600, 400), 0.9, "door")],
    )
    perceiver = build(cfg).perceiver
    before = perceiver.observe(KITCHEN, 0)
    evidence = perceiver.last_identity_evidence
    grounder = perceiver.pipeline.grounder
    original_ground = grounder.ground
    original_analyze = perceiver.pipeline.analyzer.analyze
    calls = []

    def ground(image, prompts):
        calls.append(prompts)
        if prompts == ("key",):
            return (Detection("key", (650, 300, 665, 312), 0.81, "key"),)
        return original_ground(image, prompts)

    def analyze(image):
        pytest.fail("On-demand inspection ran the scene analyzer")

    frame = HotspotFrame(HotspotContext(before.scene_id, "overview", "unchanged"), ScreenGeometry((1600, 720)), 0)
    request = InspectionRequest(frame, target="key")
    with monkeypatch.context() as patch:
        patch.setattr(grounder, "ground", ground)
        patch.setattr(perceiver.pipeline.analyzer, "analyze", analyze)
        assert perceiver.inspect_target(b"invalid PNG", request).reasons == ("unreadable_screenshot",)
        first = perceiver.inspect_target(KITCHEN, request)
        second = perceiver.inspect_target(KITCHEN.read_bytes(), request)
    assert calls == [("key",), ("key",)] and perceiver.pipeline.grounder is grounder
    assert first == second and first.candidates[0].sample.bbox == (650, 300, 665, 312)
    assert perceiver.last_identity_evidence is evidence and perceiver.last_hotspot_match is None
    assert perceiver.pipeline.analyzer.analyze == original_analyze
    assert perceiver.observe(KITCHEN, 0) == before


@pytest.fixture
def reuse_perceiver(model_config):
    cfg = model_config(
        online=True, names=["door"], detections=[Detection("door", (400, 200, 600, 400), 0.9, "door")],
    )
    cfg.perception.options["prediction_reuse"] = "near"
    return build(cfg).perceiver


def test_prediction_reuse_skips_models_but_reads_current_hud_inventory_and_scene(reuse_perceiver):
    from tricky_doors.perception import model_observe, two_stage

    perceiver = reuse_perceiver
    with (patch.object(perceiver.pipeline.analyzer, "analyze", wraps=perceiver.pipeline.analyzer.analyze) as analyze,
          patch.object(perceiver.pipeline.grounder, "ground", wraps=perceiver.pipeline.grounder.ground) as ground,
          patch.object(two_stage, "inspect_hud", wraps=two_stage.inspect_hud) as hud,
          patch.object(model_observe, "_online_inventory", wraps=model_observe._online_inventory) as inventory):
        first = perceiver.observe(KITCHEN, 0)
        assert perceiver.last_prediction_reuse["reason"] == "empty_cache"
        assert perceiver.last_prediction_reuse["outcome"] == "miss"
        second = perceiver.observe(KITCHEN.read_bytes(), 1)
    assert second == first.model_copy(update={"step": 1})
    assert perceiver.last_identity_evidence.scene.status == "matched"
    assert analyze.call_count == ground.call_count == 1
    assert hud.call_count == inventory.call_count == 2
    stats = perceiver.last_prediction_reuse
    assert (stats["outcome"], stats["reason"], stats["pipeline_seconds"]) == ("hit", "exact_frame", 0.0)
    assert 0 < stats["check_seconds"] <= stats["observation_seconds"]


@pytest.mark.parametrize(("mode", "reason"), [("near", "minor_noise"), ("exact", "exact_required"), ("off", "disabled")])
def test_prediction_reuse_compares_noise_to_last_inference(reuse_perceiver, mode, reason):
    perceiver = reuse_perceiver
    perceiver.prediction_reuse = mode
    with Image.open(KITCHEN) as image:
        first = perceiver.observe(image, 0)
        for step, delta in enumerate((1, 2, 3), start=1):
            noisy = image.copy()
            patch_pixels = image.crop((630, 300, 634, 304)).point([min(255, value + delta) for value in range(256)] * 3)
            noisy.paste(patch_pixels, (630, 300))
            second = perceiver.observe(noisy, step)
            assert first.scene_id == second.scene_id and first.hotspots == second.hotspots
            expected = "pixels_changed" if mode == "near" and delta == 3 else reason
            assert perceiver.last_prediction_reuse["reason"] == expected


def test_prediction_reuse_refreshes_when_small_object_disappears(reuse_perceiver, monkeypatch):
    perceiver = reuse_perceiver
    box = (630, 300, 634, 304)
    marker = (255, 0, 255)
    original = perceiver.pipeline.grounder.ground

    def ground(image, prompts):
        objects = original(image, prompts)
        if image.getpixel(box[:2]) == marker:
            return (*objects, Detection("door", box, 0.8, "door"))
        return objects

    monkeypatch.setattr(perceiver.pipeline.grounder, "ground", ground)
    with Image.open(KITCHEN) as image:
        with_object = image.copy()
        with_object.paste(marker, box)
        first = perceiver.observe(with_object, 0)
        removed = perceiver.observe(image, 1)
    assert first.scene_id == removed.scene_id
    assert any(h.bbox == box for h in first.hotspots)
    assert all(h.bbox != box for h in removed.hotspots)
    assert perceiver.last_prediction_reuse["reason"] == "pixels_changed"


def test_prediction_reuse_refreshes_on_scene_transition_and_revisit(reuse_perceiver):
    perceiver = reuse_perceiver
    first = perceiver.observe(KITCHEN, 0)
    changed = perceiver.observe(DARK, 1)
    assert changed.scene_id != first.scene_id
    assert perceiver.last_prediction_reuse["reason"] == "scene_changed"
    revisit = perceiver.observe(KITCHEN, 2)
    assert revisit.scene_id == first.scene_id
    assert perceiver.last_prediction_reuse["reason"] == "scene_changed"


def test_prediction_reuse_refreshes_on_geometry_or_viewpoint_change(reuse_perceiver):
    perceiver = reuse_perceiver
    with Image.open(KITCHEN) as image:
        first = perceiver.observe(image, 0)
        shifted = image.copy()
        shifted.paste(image.crop((0, 70, image.width - 1, 570)), (1, 70))
        viewpoint = perceiver.observe(shifted, 1)
        assert viewpoint.scene_id == first.scene_id
        assert perceiver.last_prediction_reuse["reason"] == "pixels_changed"
        resized = perceiver.observe(image.resize((1200, 540)), 2)
    assert resized.scene_id == first.scene_id
    assert perceiver.last_prediction_reuse["reason"] == "geometry_changed"
    assert resized.inventory != first.inventory


def test_failed_observation_clears_reuse_anchor(reuse_perceiver, adapter):
    perceiver = reuse_perceiver
    first = perceiver.observe(KITCHEN, 0)
    with pytest.raises(adapter.ObservationUnavailable):
        perceiver.observe(b"invalid capture", 1)
    retry = perceiver.observe(KITCHEN, 2)
    assert retry.scene_id == first.scene_id and retry.hotspots == first.hotspots
    assert perceiver.last_prediction_reuse["reason"] == "empty_cache"
