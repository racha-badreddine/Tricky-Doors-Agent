"""Native grounding and live delivery tests using CPU frames and stub generations."""
import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from PIL import Image

from tricky_doors.contracts.observation import InventoryItem, Observation
from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.exploration.scoring import DEFAULTS, pickup_bonus
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.perception.hud import HudDetection
from tricky_doors.perception.model_observe import ModelPerceiver
from tricky_doors.perception.puzzle_recognition import recognize_puzzle
from tricky_doors.perception.qwen3 import QWEN3_REVISIONS, Qwen3Pipeline, parse_native
from tricky_doors.perception.qwen_scene import QwenSceneAnalyzer
from tricky_doors.perception.remote import PerceptionService, RemotePerceiver, build_perceiver
from tricky_doors.perception.scene_analysis import SceneJSONError

ROOT = Path(__file__).resolve().parents[2]


def reply(rows=(), **fields):
    return json.dumps({"scene_description": "The current view", "view_type": "room",
                       "actionable_boxes": list(rows), **fields})


def box(label, edges, collectible=False):
    return {"label": label, "bbox_2d": edges, "collectible": collectible}


def stub(monkeypatch, pipeline, responses):
    raw = iter(responses)

    def generate(image, prompt, limit, attempt):
        attempt.update(invoked=True, input_tokens=200, output_tokens=30)
        return next(raw)

    monkeypatch.setattr(pipeline.analyzer, "generate", generate)


def hud(monkeypatch, pipeline):
    masks = [(230, 110, 260, 130)]
    inventory = HudDetection("inventory_strip", masks[0], "test")
    monkeypatch.setattr(pipeline, "_inspect_hud",
                        lambda image: ([], [], {"inventory_strip": True}, [inventory.bbox]))


def test_normalized_coordinates_and_rejected_entries():
    scene, objects, rejected = parse_native(reply([
        box("key", [125, 200, 900, 990], True),
        box("outside", [-1, 2, 500, 800]),
        box("reversed", [200, 2, 100, 800]),
        box("boolean", [True, 2, 400, 800]),
    ]), ScreenGeometry((1000, 500), (120, 20, 520, 200)))
    assert objects[0].bbox == (170, 56, 480, 199)
    assert len(rejected) == 3 and not scene.foreground_objects
    with pytest.raises(SceneJSONError):
        parse_native(reply([box("key", [0, 5, 1001, 20], True)]), ScreenGeometry((120, 80)))
    _, none, rejected = parse_native(reply([box("key", [0, 5, 1001, 20], True)]), ScreenGeometry((120, 80)),
                                     allow_empty=True)       # the retry: an empty screen, not a failure
    assert none == [] and len(rejected) == 1


def test_fixed_attachment_boxes_survive_as_item_use_targets_without_pickup_bonus(monkeypatch):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), box_filter={"enabled": True})
    monkeypatch.setattr(p.pipeline, "_inspect_hud", lambda image: ([], [], {"inventory_strip": True}, []))
    response = reply([
        box("empty key hole", [160, 220, 255, 340], True),
        box("recess for a gem", [290, 350, 400, 515], True),
        box("key with monograms", [520, 540, 610, 675], True),
        box("socket wrench", [630, 735, 750, 870], True),
    ], view_type="close_up")
    stub(monkeypatch, p.pipeline, [response])
    observation = p.observe(Image.effect_noise((1200, 540), 38).convert("RGB"), 0)
    targets = {hotspot.label: hotspot for hotspot in observation.hotspots}
    assert {label for label, hotspot in targets.items() if hotspot.kind == "item"} == {
        "key with monograms", "socket wrench",
    }
    keyhole = targets["empty key hole"]
    assert pickup_bonus(keyhole, DEFAULTS) == 0
    assert pickup_bonus(targets["key with monograms"], DEFAULTS) > 0
    world = WorldModel()
    world.update(observation=observation.model_copy(update={"inventory": [
        InventoryItem(id="held-key", label="gold key", xy=(625, 520)),
    ]}))
    assert keyhole.id in {pair.target_id for pair in candidate_pairs(world)}
    attempt, = p.pipeline.attempts
    assert attempt["attachment_targets"] == [0, 1]
    _, recovered, rejections = parse_native(response, ScreenGeometry((1000, 600)), recovery=True)
    assert [obj.label for obj in recovered] == ["key with monograms", "socket wrench"]
    assert {row["reason"] for row in rejections} == {"attachment_point_in_collectible_crop"}


@pytest.mark.parametrize("model", tuple(QWEN3_REVISIONS))
def test_native_live_config_uses_no_dino_even_with_hybrid(monkeypatch, model):
    config = ROOT / "configs/live_perception_server.yaml"
    perceiver, kind = build_perceiver(config, model)
    assert kind == "qwen_dino"  # backwards-compatible config entry point
    assert isinstance(perceiver.pipeline, Qwen3Pipeline)
    assert not hasattr(perceiver.pipeline, "grounder")
    perceiver.inference_mode = "hybrid"
    hud(monkeypatch, perceiver.pipeline)
    stub(monkeypatch, perceiver.pipeline, [reply([
        box("silver key", [170, 250, 212, 300], True),
        box("key", [171, 251, 213, 301], True),
        box("brass key", [245, 250, 278, 300], True),
        box("drawer", [650, 240, 790, 600]),
        box("coin", [775, 835, 800, 930], True),
    ])])
    bitmap = Image.effect_noise((300, 135), 38).convert("RGB")
    service = PerceptionService(lambda: perceiver, "test", kind)
    client = RemotePerceiver(token="test", reset_on_start=False)
    monkeypatch.setattr(client, "_request", lambda method, path, payload:
                        json.loads(json.dumps(service.observe(payload, int(path.split("=")[1])))))
    observed = client.observe(bitmap, 1)
    assert observed.source == model and Observation.model_validate_json(observed.model_dump_json()) == observed
    assert [h.label for h in observed.hotspots if h.kind == "item"] == ["silver key", "brass key"]
    assert client.last_inference["model_calls"] == {"qwen_generations": 1, "dino_batches": 0, "recovery_batches": 0}
    assert client.last_inference["fallback_reason"] == "hybrid_uses_native_only"
    assert client.last_inference["backend"]["revision"] == QWEN3_REVISIONS[model]
    assert len(client.last_inference["direct_grounding"]["duplicates"]) == 1
    assert client.last_inference["qwen_attempts"][0]["raw_response"]
    assert client.observe(bitmap, 2).hotspots == observed.hotspots
    assert client.last_inference["path"] == "cache_hit"
    assert client.last_inference["model_calls"]["qwen_generations"] == 0


def test_crop_targets_missing_item_and_maps_back(monkeypatch):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), collectible_recovery={"enabled": True})
    hud(monkeypatch, p.pipeline)
    stub(monkeypatch, p.pipeline, [
        reply([box("chest", [200, 180, 650, 650])],
              view_type="close_up", foreground_region=[180, 150, 720, 710],
              small_objects=[{"label": "key", "parent": "chest"}]),
        reply([box("key", [200, 250, 300, 380], True)]),
    ])
    result = p.pipeline.predict(Image.new("RGB", (400, 200)))
    crop = tuple(result.records["collectible_recovery"]["crop"])
    assert crop == (75, 31, 265, 135)
    keys = [obj for obj in result.world if obj.label == "key"]
    assert keys[0].bbox == (113, 57, 132, 71)
    assert len(p.pipeline.attempts) == 2


def test_malformed_envelope_consumes_retry_and_skips_crop(monkeypatch):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), collectible_recovery={"enabled": True})
    hud(monkeypatch, p.pipeline)
    stub(monkeypatch, p.pipeline, ["garbled", reply(view_type="close_up", foreground_region=[200, 100, 750, 850])])
    result = p.pipeline.predict(Image.new("RGB", (400, 200)))
    assert [attempt["stage"] for attempt in p.pipeline.attempts] == ["full", "retry"]
    assert p.pipeline.attempts[0]["error"]["kind"] == "missing_json"
    assert result.records["collectible_recovery"]["reason"] == "generation_budget_spent"


def test_live_config_fallback_is_explicit_and_bad_model_fails(monkeypatch):
    config = ROOT / "configs/live_perception_server.yaml"
    p, _ = build_perceiver(config, QwenSceneAnalyzer.model_id)
    assert p.pipeline.grounder.model_id == "IDEA-Research/grounding-dino-tiny"
    assert p.pipeline.analyzer.direct_grounding and p.pipeline.collectible_recovery.enabled
    with pytest.raises(ValueError, match="Unsupported"):
        build_perceiver(config, "unknown/model")
    monkeypatch.setenv("TD_PERCEPTION_URL", "https://example.com/")
    assert RemotePerceiver(url_env="TD_PERCEPTION_URL").url == "https://example.com"


def test_sliding_block_recognized_with_native_scene_semantics_absent(monkeypatch):
    archive = ROOT.parent / "Tricky-Doors-Dataset/live-runs/eval_phone_b1-20261216-154459.zip"
    if not archive.exists():
        pytest.skip("external phone recording unavailable")
    with ZipFile(archive) as capture:
        frame = capture.read("eval_phone_b1-20261216-155853/frames/obs_0009.png")
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)))
    hud(monkeypatch, p.pipeline)
    stub(monkeypatch, p.pipeline, [reply(), reply()])
    with Image.open(BytesIO(frame)) as bitmap:
        observation = p.observe(bitmap, 0)
    assert observation.puzzle_kind == "sliding_block" and observation.puzzle_state is None


@pytest.mark.parametrize("with_empty_array", [True, False])
def test_named_objects_without_boxes_are_grounded_once_more(monkeypatch, with_empty_array):
    """18 Dec phone runs: a room answered with object names and no boxes, so the agent saw nothing to tap."""
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), collectible_recovery={"enabled": False})
    hud(monkeypatch, p.pipeline)
    prompts = []
    scene = {"scene_description": "Current view", "view_type": "room",
             "foreground_objects": ["wooden chest", "stone fireplace"]}
    if with_empty_array:
        scene["actionable_boxes"] = []
    stub(monkeypatch, p.pipeline, [
        json.dumps(scene),
        reply([box("wooden chest", [600, 450, 900, 800]), box("stone fireplace", [300, 150, 600, 600])]),
    ])
    generate = p.pipeline.analyzer.generate
    def recording(image, prompt, limit, attempt):
        prompts.append(prompt)
        return generate(image, prompt, limit, attempt)

    monkeypatch.setattr(p.pipeline.analyzer, "generate", recording)
    result = p.pipeline.predict(Image.new("RGB", (400, 200)))
    assert sorted(obj.label for obj in result.world) == ["stone fireplace", "wooden chest"]
    assert "Localize only visibly matching objects: wooden chest, stone fireplace" in prompts[1]
    assert [attempt["stage"] for attempt in p.pipeline.attempts] == ["full", "named"]
    assert [attempt["valid_boxes"] for attempt in p.pipeline.attempts] == [0, 2]
    assert 'with "actionable_boxes" first' in prompts[0]


@pytest.mark.parametrize("fenced", [False, True])
def test_truncated_rows_keep_only_complete_valid_boxes(monkeypatch, fenced):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)))
    hud(monkeypatch, p.pipeline)
    complete = json.dumps([
        box("key", [250, 300, 300, 400], True),
        box("bad length", [200, 300, 500], True),
        box("bad type", [200.5, 300, 500, 600]),
    ])[:-1]
    text = '{"actionable_boxes":' + complete + ',{"label":"unfinished","collectible":true,"bbox_2d":[100,200,'
    stub(monkeypatch, p.pipeline, [("```json\n" if fenced else "") + text])
    observation = p.observe(Image.new("RGB", (400, 180)), 0)
    assert [(h.label, h.bbox) for h in observation.hotspots] == [("key", (100, 54, 120, 72))]
    attempt, = p.last_inference["qwen_attempts"]
    assert attempt["parse_status"] == "truncated_prefix"
    assert attempt["valid_boxes"] == 1 and len(attempt["rejections"]) == 2
    assert p.last_inference["model_calls"]["qwen_generations"] == 1


def test_truncated_puzzle_preserves_finished_scene_fields(monkeypatch):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)))
    hud(monkeypatch, p.pipeline)
    text = ('{"actionable_boxes":' + json.dumps([box("blue button", [400, 400, 450, 500])])
            + ',"view_type":"puzzle","puzzle_hints":["number pad"],"scene_description":"unfinished')
    stub(monkeypatch, p.pipeline, [text])
    bitmap = Image.new("RGB", (400, 200))
    prediction = p.pipeline.predict(bitmap)
    assert recognize_puzzle(bitmap, prediction.records).kind == "keypad"
    assert len(p.pipeline.attempts) == 1


def test_cutoff_after_scene_field_name_preserves_boxes():
    text = '{"actionable_boxes":' + json.dumps([box("key", [250, 300, 300, 400], True)]) + ',"view_type"'
    _, objects, _ = parse_native(text, ScreenGeometry((400, 200)))
    assert [obj.label for obj in objects] == ["key"]


def test_truncated_names_with_no_usable_boxes_trigger_named_grounding(monkeypatch):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)))
    hud(monkeypatch, p.pipeline)
    stub(monkeypatch, p.pipeline, [
        '{"actionable_boxes":[],"view_type":"room","foreground_objects":["pedestal"]',
        reply([box("pedestal", [400, 400, 550, 650])]),
    ])
    prediction = p.pipeline.predict(Image.new("RGB", (400, 200)))
    assert [obj.label for obj in prediction.world] == ["pedestal"]
    assert [attempt["stage"] for attempt in p.pipeline.attempts] == ["full", "named"]


def test_named_grounding_after_only_candidate_fails_live_box_filter(monkeypatch):
    p, _ = build_perceiver(ROOT / "configs/live_perception_server.yaml")
    hud(monkeypatch, p.pipeline)
    stub(monkeypatch, p.pipeline, [
        reply([box("floor", [0, 0, 950, 950])], foreground_objects=["pedestal"]),
        reply([box("pedestal", [400, 400, 550, 550])]),
    ])
    observed = p.observe(Image.new("RGB", (400, 180)), 0)
    assert [h.label for h in observed.hotspots] == ["pedestal"]
    assert p.last_inference["model_calls"]["qwen_generations"] == 2


def test_retry_with_named_objects_does_not_start_third_call(monkeypatch):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), collectible_recovery={"enabled": True})
    hud(monkeypatch, p.pipeline)
    stub(monkeypatch, p.pipeline, [
        "garbled",
        reply(foreground_objects=["pedestal"], view_type="close_up", foreground_region=[200, 100, 750, 850]),
    ])
    obs = p.observe(Image.new("RGB", (400, 180)), 0)
    assert obs.hotspots == []
    assert [attempt["stage"] for attempt in p.last_inference["qwen_attempts"]] == ["full", "retry"]
    assert p.last_inference["model_calls"]["qwen_generations"] == 2


def test_failed_named_invocation_is_counted(monkeypatch):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)))
    hud(monkeypatch, p.pipeline)

    def generate(image, prompt, limit, attempt):
        attempt["invoked"] = True
        if "Localize only" in prompt:
            raise RuntimeError("GPU generation failed")
        return reply(foreground_objects=["pedestal"])

    monkeypatch.setattr(p.pipeline.analyzer, "generate", generate)
    with pytest.raises(RuntimeError, match="GPU generation failed"):
        p.observe(Image.new("RGB", (400, 180)), 0)
    assert p.last_inference["model_calls"]["qwen_generations"] == 2
    assert p.last_inference["qwen_attempts"][-1]["error"]["kind"] == "generation_failed"


def test_unrelated_truncated_array_is_not_grounded():
    text = '{"foreground_objects":[' + json.dumps(box("key", [250, 300, 300, 400], True))
    with pytest.raises(SceneJSONError, match="truncated_json"):
        parse_native(text, ScreenGeometry((400, 200)))


def test_an_empty_room_answer_gets_one_more_look(monkeypatch):
    """20 Dec emulator run: '"actionable_boxes": []' for a room with a fireplace, a chest and a table."""
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), collectible_recovery={"enabled": False})
    hud(monkeypatch, p.pipeline)
    prompts = []
    stub(monkeypatch, p.pipeline, [
        reply([], scene_description="Dark rustic room with fireplace and treasure chest"),
        reply([box("treasure chest", [720, 500, 900, 800]), box("stone fireplace", [450, 100, 650, 600])]),
    ])
    generate = p.pipeline.analyzer.generate

    def recording(image, prompt, limit, attempt):
        prompts.append(prompt)
        return generate(image, prompt, limit, attempt)

    monkeypatch.setattr(p.pipeline.analyzer, "generate", recording)
    result = p.pipeline.predict(Image.new("RGB", (400, 200)))
    assert sorted(obj.label for obj in result.world) == ["stone fireplace", "treasure chest"]
    assert "do not return an empty array" in prompts[1] and len(p.pipeline.attempts) == 2


def test_the_model_never_sees_the_inventory_strip(monkeypatch):
    """20 Dec emulator run: with keys in the inventory the room answer boxed only the inventory icons."""
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), collectible_recovery={"enabled": False})
    hud(monkeypatch, p.pipeline)                                   # one HUD mask at (230, 110, 260, 130)
    seen = []

    def generate(image, prompt, limit, attempt):
        attempt.update(invoked=True, input_tokens=200, output_tokens=30)
        seen.append(image)
        return reply([box("chest", [100, 100, 400, 400])])

    monkeypatch.setattr(p.pipeline.analyzer, "generate", generate)
    frame = Image.new("RGB", (400, 200), (200, 200, 200))
    p.pipeline.predict(frame)
    assert seen[0].getpixel((240, 120)) == (0, 0, 0) and seen[0].getpixel((50, 50)) == (200, 200, 200)
    assert frame.getpixel((240, 120)) == (200, 200, 200)             # the original frame is untouched


def test_inventory_icons_are_read_from_the_original_frame(monkeypatch):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), collectible_recovery={"enabled": False})
    hud(monkeypatch, p.pipeline)
    seen = []
    monkeypatch.setattr(p.pipeline, "_hud_records", lambda image, *a: seen.append(image) or {})
    monkeypatch.setattr(p.pipeline.analyzer, "generate", lambda image, prompt, limit, attempt: (
        attempt.update(invoked=True, input_tokens=200, output_tokens=30) or reply([box("chest", [100, 100, 400, 400])])))
    frame = Image.new("RGB", (400, 200), (200, 200, 200))
    p.pipeline.predict(frame)
    assert seen[0].getpixel((240, 120)) == (200, 200, 200)


def _closeup_frame():
    from PIL import ImageDraw
    im = Image.new("RGB", (2340, 1080), (25, 25, 25))                 # the dimmed room
    d = ImageDraw.Draw(im)
    d.rectangle((676, 64, 1662, 860), fill=(140, 140, 140))           # the panel's light rim
    d.rectangle((684, 71, 1655, 856), fill=(70, 60, 50))              # the close-up picture
    return im


def test_a_framed_closeup_drops_boxes_of_the_room_behind_it(monkeypatch):
    """20 Dec emulator run: in the cobweb close-up the model also boxed the chest, cabinet and door behind it;
    tapping them closed the close-up ("left via wooden chest" five times, the golden mask never tapped)."""
    from tricky_doors.perception.closeup_panel import closeup_panel

    frame = _closeup_frame()
    found = closeup_panel(frame)
    assert found is not None and all(abs(a - b) <= 8 for a, b in zip(found, (684, 71, 1655, 856), strict=True))
    assert closeup_panel(Image.new("RGB", (2340, 1080), (90, 80, 70))) is None
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), collectible_recovery={"enabled": False})
    monkeypatch.setattr(p.pipeline, "_inspect_hud", lambda image: ([], [], {"inventory_strip": True}, []))
    stub(monkeypatch, p.pipeline, [reply([box("spider web", [300, 70, 700, 780]),
                                          box("wooden chest", [720, 492, 925, 820]),
                                          box("wooden cabinet", [0, 0, 220, 720])])])
    result = p.pipeline.predict(frame)
    assert [obj.label for obj in result.world] == ["spider web"]


def test_a_complete_answer_followed_by_more_output_is_kept():
    """20 Dec Colab smoke test: the server stopped on "unexpected content after the JSON object"."""
    first = reply([box("wooden chest", [720, 492, 915, 820])])
    for tail in ("\n" + reply([box("wooden table", [200, 300, 400, 600])]), "\n```", '\n{"actionable_boxes": ['):
        attempt = {}
        scene, objects, _ = parse_native(first + tail, ScreenGeometry((1000, 1000)), attempt=attempt)
        assert [o.label for o in objects] == ["wooden chest"] and scene.view_type == "room"
        assert attempt["parse_status"] in {"trailing_content", "complete"}


@pytest.mark.parametrize("answer", [
    # rows with scene fields mixed in (20 Dec Colab: "view_type: Field required")
    '{"label":"wooden chest","collectible":false,"bbox_2d":[720,492,915,820],"scene_description":"Current screen"}\n'
    '{"label":"wooden table","collectible":false,"bbox_2d":[200,300,400,600],"view_type":"room"}',
    # a top-level array of rows
    '[{"label":"wooden chest","collectible":false,"bbox_2d":[720,492,915,820]},'
    '{"label":"wooden table","collectible":false,"bbox_2d":[200,300,400,600]}]',
])
def test_answers_made_of_box_rows_are_read(answer):
    attempt = {}
    scene, objects, _ = parse_native(answer, ScreenGeometry((1000, 1000)), attempt=attempt)
    assert [o.label for o in objects] == ["wooden chest", "wooden table"] and scene.view_type == "room"
    assert attempt["parse_status"] in {"reshaped", "trailing_content"}


def test_a_closeup_with_no_box_gets_its_panel_as_the_target(monkeypatch):
    """20 Dec run 190208: the 4-keyhole lock close-up came back with no box ("metal plate with keyholes"); memory
    lost the lock, and the key with monograms was never tried on it."""
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), collectible_recovery={"enabled": False})
    monkeypatch.setattr(p.pipeline, "_inspect_hud", lambda image: ([], [], {"inventory_strip": True}, []))
    empty = json.dumps({"actionable_boxes": [], "view_type": "close_up",
                        "scene_description": "Close-up of wooden door with metal lock plate"})
    stub(monkeypatch, p.pipeline, [empty, empty])
    result = p.pipeline.predict(_closeup_frame())
    obj, = result.world
    assert obj.label == "wooden door with metal lock plate" and obj.provenance == "closeup_panel"
    stub(monkeypatch, p.pipeline, [empty, empty])
    assert p.pipeline.predict(Image.new("RGB", (2340, 1080), (90, 80, 70))).world == []   # a room: no invented box
