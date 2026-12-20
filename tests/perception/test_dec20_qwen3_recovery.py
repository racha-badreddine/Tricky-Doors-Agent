"""Replay saved Qwen replies on the genuine December 20 emulator frames."""

import json
from pathlib import Path

import pytest
from PIL import Image

from tricky_doors.perception.puzzle_recognition import recognize_puzzle
from tricky_doors.perception.qwen3 import MAX_WORLD_BOXES, OUTPUT_LIMITS
from tricky_doors.perception.remote import build_perceiver

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/dec20_qwen3_recovery"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))


def _perceiver(monkeypatch, replies):
    perceiver, _ = build_perceiver(ROOT / "configs/live_perception_server.yaml")
    # Scene replay isolates the full and retry path from inventory labeling.
    monkeypatch.setattr(perceiver, "_inventory_labeler", None)
    frames = []
    responses = iter(replies)

    def generate(frame, prompt, limit, attempt):
        frames.append(frame)
        response = next(responses)
        assert limit == OUTPUT_LIMITS[attempt["stage"]]
        assert '"actionable_boxes" first' in prompt
        assert "Never repeat coordinates" in prompt
        attempt.update(invoked=True, output_tokens=response.get("output_tokens", 100))
        return response["raw_response"]

    monkeypatch.setattr(perceiver.pipeline.analyzer, "generate", generate)
    return perceiver, frames


@pytest.mark.parametrize(("case_id", "decoded", "parse_status"), [
    ("failed_0000", 24, "truncated_prefix"),
    ("failed_0001", 24, "truncated_prefix"),
    ("failed_0002", 18, "complete"),
    ("failed_0003", 24, "truncated_prefix"),
    ("failed_0004", 21, "complete"),
    ("obs_0009", 14, "complete"),
])
def test_recorded_scene_retry_recovers_valid_targets(monkeypatch, case_id, decoded, parse_status):
    case = CASES[case_id]
    perceiver, frames = _perceiver(monkeypatch, case["attempts"])
    with Image.open(FIXTURES / f"{case_id}.jpg") as frame:
        _, _, _, masks = perceiver.pipeline._inspect_hud(frame)
        result = perceiver.observe(frame, case["step"])
        assert masks and frames[0] is frames[1] and frames[0].size == frame.size
        centers = [((x1 + x2) // 2, (y1 + y2) // 2) for x1, y1, x2, y2 in masks]
        assert all(frames[0].getpixel(center) == (0, 0, 0) for center in centers)
        assert any(frame.getpixel(center) != (0, 0, 0) for center in centers)
    detections = perceiver.last_inference["direct_grounding"]["detections"]
    world_boxes = {tuple(row["bbox"]) for row in detections}
    assert 0 < len(detections) == len(world_boxes) <= MAX_WORLD_BOXES
    assert any(h.bbox in world_boxes for h in result.hotspots)
    assert perceiver.last_inference["model_calls"]["qwen_generations"] == 2
    full, retry = perceiver.last_inference["qwen_attempts"]
    assert (full["stage"], retry["stage"]) == ("full", "retry")
    assert retry["decoded_rows"] == decoded
    assert retry["parse_status"] == parse_status
    if parse_status == "truncated_prefix":
        assert retry["output_tokens"] == 1152
        assert retry["recovered_error"]["kind"] == "truncated_json"
        assert "Expecting ',' delimiter" in retry["recovered_error"]["message"]
        assert any(row["reason"] == "duplicate_native_row" for row in retry["rejections"])


@pytest.mark.parametrize(("case_id", "reply_index"), [("failed_0000", 1), ("obs_0032", 0)])
def test_usable_recorded_reply_as_first_generation_needs_no_retry(monkeypatch, case_id, reply_index):
    case = CASES[case_id]
    reply = case["attempts"][reply_index]
    perceiver, frames = _perceiver(monkeypatch, [reply])
    with Image.open(FIXTURES / f"{case_id}.jpg") as frame:
        result = perceiver.observe(frame, case["step"])
    assert result.hotspots
    assert len(frames) == perceiver.last_inference["model_calls"]["qwen_generations"] == 1


def _row(label, bbox, collectible=False):
    return json.dumps({"label": label, "bbox_2d": bbox, "collectible": collectible})


def test_missing_delimiter_recovers_distinct_keys_and_puzzle(monkeypatch):
    first = _row("key", [200, 300, 225, 360], True)
    conflicting_repeat = _row("key", [200, 300, 225, 360])
    second = _row("key", [400, 300, 425, 360], True)
    malformed = '{"label":"ignore } \\"","bbox_2d":[300 400,500,600],"collectible":true}'
    invalid = _row("invalid", [800, 300, 700, 600])
    reply = ('{"actionable_boxes":[' + first + conflicting_repeat + "," + malformed + "," + invalid + "," + second
             + '],"view_type":"puzzle","puzzle_hints":["number pad"]}')
    perceiver, frames = _perceiver(monkeypatch, [{"raw_response": reply}])
    bitmap = Image.new("RGB", (800, 360))
    prediction = perceiver.pipeline.predict(bitmap)
    assert [(obj.label, obj.bbox) for obj in prediction.world] == [
        ("key", (160, 108, 180, 130)), ("key", (320, 108, 340, 130)),
    ]
    assert prediction.world[0].provenance == prediction.world[1].provenance
    assert recognize_puzzle(bitmap, prediction.records).kind == "keypad"
    assert len(frames) == 1
    attempt, = perceiver.pipeline.attempts
    assert attempt["parse_status"] == "malformed_prefix"
    assert [row["reason"] for row in attempt["rejections"]] == [
        "duplicate_native_row", "invalid_entry", "invalid_label_flag_or_box",
    ]


def test_recovered_boxes_filtered_as_unusable_still_retry(monkeypatch):
    unusable = '{"actionable_boxes":[' + _row("floor", [0, 0, 990, 990])
    empty = '{"actionable_boxes":[],"view_type":"room"}'
    perceiver, frames = _perceiver(monkeypatch, [{"raw_response": unusable}, {"raw_response": empty}])
    with Image.open(FIXTURES / "failed_0000.jpg") as frame:
        perceiver.observe(frame, 1)
    assert perceiver.last_inference["direct_grounding"]["detections"] == []
    assert len(frames) == perceiver.last_inference["model_calls"]["qwen_generations"] == 2
    assert [attempt["stage"] for attempt in perceiver.pipeline.attempts] == ["full", "retry"]
