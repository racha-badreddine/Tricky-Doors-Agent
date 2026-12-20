"""December 20 emulator frames with recorded telemetry and controlled model responses."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from tricky_doors.contracts.observation import Observation
from tricky_doors.contracts.text_feedback import VisibleGameText
from tricky_doors.core.config import TextFeedbackCfg
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.perception.action_text import StripOCR, StripRead
from tricky_doors.perception.inventory_labels import InventoryLabeler, _parse_labels
from tricky_doors.perception.inventory_tooltip import InventoryTooltip
from tricky_doors.perception.remote import build_perceiver

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/dec20_inventory_labels"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
SCENE = '{"actionable_boxes":[{"label":"cabinet","collectible":false,"bbox_2d":[100,220,400,700]}],"view_type":"room"}'


@pytest.mark.parametrize(("reply", "count", "expected"), [
    ('[[2,"Figured key"],[1,"Simple key"]]', 2, {0: "simple key", 1: "figured key"}),
    ('```json\n[[1,null]]\n```', 1, {0: None}),
    ("Key with balls", 1, {0: "key with balls"}),
    ('[[1,"key"],[2,"unknown item"]]', 2, {0: "key"}),
])
def test_valid_structured_and_grounded_plain_labels(reply, count, expected):
    assert _parse_labels(reply, count) == expected


@pytest.mark.parametrize(("reply", "count"), [
    ('', 1), ('[[1,"key"', 1), ('Key with', 1), ('This is a key', 1), ('Unknown item', 1),
    ('1. Key\n2. Gem', 2), ('Simple key', 2), ('[[1,"key"],[1,"gem"]]', 1),
    ('```json\nSimple key\n```', 1), ('[]', 1),
])
def test_invalid_empty_truncated_and_unmapped_responses(reply, count):
    with pytest.raises(ValueError):
        _parse_labels(reply, count)


@pytest.mark.parametrize("name", ["obs_0039", "obs_0049"])
def test_logged_failure_retries_through_exact_prediction_reuse(monkeypatch, name):
    case = CASES[name]["inventory_labels"]
    assert case["attempt"]["error"] == "JSONDecodeError" and case["attempt"]["output_tokens"] == 8
    assert case["attempt"]["output_limit_reached"] is False and "raw_response" not in case["attempt"]
    p, _ = build_perceiver(ROOT / "configs/live_perception_server.yaml")
    calls = []

    def generate(images, prompt, limit, attempt):
        attempt.update(invoked=True, output_tokens=8, output_limit_reached=False)
        if not isinstance(images, tuple):
            return SCENE
        calls.append(len(images))
        # The archive has no inventory response text. These are controlled reproductions.
        return '[[1,"key"' if len(calls) == 1 else '[[1,"simple key"],[2,"figured key"]]'

    monkeypatch.setattr(p.pipeline.analyzer, "generate", generate)
    frame = (FIXTURES / f"{name}.jpg").read_bytes()
    failed = p.observe(frame, 0)
    assert p.last_inference["inventory_labels"]["attempt"]["error"] == "JSONDecodeError"
    assert all(i.label is None for i in failed.inventory)
    assert p.observe(frame, 1).inventory == failed.inventory
    assert p.last_inference["path"] == "cache_hit"
    assert p.last_inference["model_calls"]["qwen_generations"] == 0
    recovered = p.observe(frame, 2)
    assert p.last_inference["path"] == "cache_hit"
    assert p.last_inference["model_calls"]["qwen_generations"] == 1
    assert [i.id for i in recovered.inventory] == [i.id for i in failed.inventory]
    assert [i.label for i in recovered.inventory] == ["simple key", "figured key"]
    assert p.observe(frame, 3).inventory == recovered.inventory
    assert p.last_inference["model_calls"]["qwen_generations"] == 0
    assert calls == [2, 2]


@pytest.mark.parametrize("failure", ["empty", "exception"])
def test_retry_cap_survives_crop_variation(failure):
    calls = []

    def generate(images, prompt, limit, attempt):
        calls.append(images)
        attempt["invoked"] = True
        if failure == "exception":
            raise RuntimeError("model failure")
        return ""

    labeler = InventoryLabeler()
    for step in range(12):
        crop = Image.new("RGB", (36, 36), (20, 20, step * 10))
        assert labeler.recognize({"same_id": crop}, SimpleNamespace(generate=generate))[0] == {"same_id": None}
    assert len(calls) == 3


def recorded(name):
    case = CASES[name]
    return Observation(step=case["step"], inventory=case["inventory"], scene_id=case["scene_id"])


def test_genuine_tooltip_labels_only_selected_item_and_reaches_memory():
    ocr = StripOCR(TextFeedbackCfg())
    ocr._open_backend()
    if ocr._api is None:
        pytest.skip("English Tesseract data unavailable")
    reader = InventoryTooltip(ocr)
    obs = recorded("obs_0060")
    labeled = reader.apply(FIXTURES / "obs_0060.jpg", obs)
    assert [(i.id, i.label) for i in labeled.inventory] == [(obs.inventory[0].id, "key with balls"),
                                                           (obs.inventory[1].id, None)]
    world = WorldModel()
    world.update(observation=labeled)
    world.update(observation=obs)  # loss of tooltip or server abstention
    assert world.item_label(obs.inventory[0].id) == "key with balls"
    assert world.item_label(obs.inventory[1].id) is None


def test_stale_or_ambiguous_tooltip_does_not_label_another_key():
    frame = FIXTURES / "obs_0060.jpg"
    obs = recorded("obs_0060")
    message = VisibleGameText(text="Key with balls", confidence=.98, bbox=(601, 826, 916, 874))
    ocr = SimpleNamespace(read_region=lambda *_args, **_kw: StripRead("read", message))
    reader = InventoryTooltip(ocr)
    assert reader.apply(frame, obs).inventory[0].label == "key with balls"
    swapped = obs.model_copy(deep=True)
    swapped.inventory[0].id, swapped.inventory[1].id = swapped.inventory[1].id, swapped.inventory[0].id
    assert reader.apply(frame, swapped) is swapped
    ambiguous = obs.model_copy(deep=True)
    ambiguous.inventory[1].xy = (780, 993)
    assert reader.apply(frame, ambiguous) is ambiguous
    assert reader.apply(FIXTURES / "obs_0049.jpg", recorded("obs_0049")).inventory == recorded("obs_0049").inventory
    message.bbox = (601, 826, 711, 874)
    assert reader.apply(frame, obs) is obs
