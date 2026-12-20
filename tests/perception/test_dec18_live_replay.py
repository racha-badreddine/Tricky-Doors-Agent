"""Replay original December 18 Qwen responses on genuine phone screenshots."""

import json
from pathlib import Path

import pytest

from tricky_doors.core.config import load_config
from tricky_doors.core.geometry import ScreenGeometry
from tricky_doors.perception.model_observe import ModelPerceiver
from tricky_doors.perception.qwen3 import parse_native

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/dec18_perception"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
EMPTY = '{"actionable_boxes":[],"view_type":"close_up"}'


def replay(monkeypatch, name, responses):
    settings = load_config(ROOT / "configs/live_perception_server.yaml").perception.options
    # Replay scene generations only. Inventory labeling has its own inference and tests.
    perceiver = ModelPerceiver(**{k: v for k, v in settings.items() if k != "inventory_labels"})
    pending = iter(responses)
    prompts = []

    def generate(image, prompt, limit, attempt):
        prompts.append(prompt)
        attempt["invoked"] = True
        return next(pending)

    monkeypatch.setattr(perceiver.pipeline.analyzer, "generate", generate)
    observation = perceiver.observe((FIXTURES / f"{name}.jpg").read_bytes(), 1)
    return observation, perceiver.last_inference, prompts


@pytest.mark.parametrize("name", ["obs_0002", "obs_0004", "obs_0013"])
def test_legacy_truncation_replays_the_recorded_retry(monkeypatch, name):
    case = CASES[name]
    observation, stats, _ = replay(monkeypatch, name, (a["raw_response"] for a in case["attempts"]))
    first, second = stats["qwen_attempts"]
    assert first["error"]["kind"] == "truncated_json"
    assert second["parse_status"] == "complete"
    assert stats["model_calls"]["qwen_generations"] == 2
    assert sum(h.kind != "ui" for h in observation.hotspots) == case["published_world_boxes"]


@pytest.mark.parametrize("name", ["obs_0006", "obs_0007", "obs_0008", "obs_0033"])
def test_named_room_fallback_keeps_hud_only_proposals_out_of_world(monkeypatch, name):
    actual, = CASES[name]["attempts"]
    observation, stats, _ = replay(monkeypatch, name, [actual["raw_response"], EMPTY])
    full, named = stats["qwen_attempts"]
    assert [full["stage"], named["stage"]] == ["full", "named"]
    assert full["valid_boxes"] == (0 if name == "obs_0033" else 1)
    assert all(h.kind == "ui" for h in observation.hotspots)
    assert observation.inventory


@pytest.mark.parametrize("name", ["obs_0010", "obs_0011", "obs_0032"])
def test_small_collectible_cannot_use_foreground_frame_as_its_box(monkeypatch, name):
    raw = CASES[name]["attempts"][0]["raw_response"]
    repeated_scope = ('{"actionable_boxes":[{"label":"small tool","collectible":true,'
                      '"bbox_2d":[0,0,1000,1000]}],"view_type":"close_up"}')
    observation, stats, prompts = replay(monkeypatch, name, [raw, repeated_scope])
    full, recovery = stats["qwen_attempts"]
    assert [full["stage"], recovery["stage"]] == ["full", "recovery"]
    assert recovery["max_new_tokens"] < full["max_new_tokens"]
    assert "key with balls" not in prompts[1].casefold()
    assert recovery["input_bbox"][3] < observation.inventory[0].xy[1]
    assert all(h.kind == "ui" for h in observation.hotspots)
    rejects = stats["direct_grounding"]["scope_rejections"]
    assert [r["reason"] for r in rejects] == ["collectible_matches_foreground_frame"] * 2
    if name == "obs_0010":
        case = CASES[name]
        _, [historical], _ = parse_native(raw, ScreenGeometry((2340, 1080)))
        assert historical.bbox == tuple(case["historical_bbox"])
        assert historical.tap_point == tuple(case["historical_tap"])


def test_bounded_foreground_recheck_can_keep_a_tight_box(monkeypatch):
    raw = CASES["obs_0010"]["attempts"][0]["raw_response"]
    # Stub the crop result to exercise its coordinate mapping, not to assert the object is pickable.
    tight = ('{"actionable_boxes":[{"label":"small tool","collectible":true,'
             '"bbox_2d":[395,175,423,270]}],"view_type":"close_up"}')
    observation, stats, _ = replay(monkeypatch, "obs_0010", [raw, tight])
    [candidate] = [h for h in observation.hotspots if h.kind == "item"]
    crop = stats["qwen_attempts"][1]["input_bbox"]
    expected = ScreenGeometry((2340, 1080), crop).denormalize_bbox((.395, .175, .423, .270))
    assert candidate.bbox == expected
    assert stats["model_calls"]["qwen_generations"] == 2


def test_genuine_foreground_sized_pickup_remains_available(monkeypatch):
    actual = CASES["obs_0030"]["attempts"]
    observation, stats, _ = replay(monkeypatch, "obs_0030", (a["raw_response"] for a in actual))
    [pickup] = [h for h in observation.hotspots if h.kind == "item"]
    assert pickup.label == "golden mask with red eye"
    assert pickup.center == (1170, 462)  # recorded step 54 gained an item
    assert stats["direct_grounding"]["scope_rejections"] == []
