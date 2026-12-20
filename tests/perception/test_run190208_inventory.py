"""Replay inventory-label responses and the wrapped tooltip from run 190208."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from tricky_doors.contracts.observation import Observation
from tricky_doors.contracts.text_feedback import VisibleGameText
from tricky_doors.core.config import TextFeedbackCfg
from tricky_doors.perception.action_text import StripOCR, StripRead
from tricky_doors.perception.hud import inspect_hud
from tricky_doors.perception.inventory_labels import InventoryLabeler, _parse_labels
from tricky_doors.perception.inventory_tooltip import InventoryTooltip

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures/run190208_inventory"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))
FRAME = FIXTURES / "obs_0112.jpg"


@pytest.mark.parametrize(("name", "expected"), [
    ("obs_0009", "blue key"),
    ("obs_0108", "ornate key"),
    ("obs_0116", "straw doll"),
])
def test_recorded_trailing_commas_keep_numbered_labels(name, expected):
    attempt = CASES["responses"][name]
    assert attempt["error"] == "JSONDecodeError"
    assert _parse_labels(attempt["raw_response"], attempt["crops"]) == {0: expected}


@pytest.mark.parametrize("suffix", ["extra output", '[[1,"another key"]]'])
def test_repair_still_requires_one_complete_response(suffix):
    raw = CASES["responses"]["obs_0108"]["raw_response"]
    with pytest.raises(ValueError):
        _parse_labels(raw + suffix, 1)


def test_repaired_response_is_cached_for_the_same_crop():
    obs = Observation.model_validate(CASES["tooltip"])
    item = obs.inventory[-1]
    with Image.open(FRAME) as image:
        _, slots, _ = inspect_hud(image)
        slot, = [slot for slot in slots if slot.tap_point == item.xy]
        crop = image.crop(slot.bbox)

    def generate(images, prompt, limit, attempt):
        attempt["invoked"] = True
        return CASES["responses"]["obs_0108"]["raw_response"]

    labeler = InventoryLabeler()
    analyzer = SimpleNamespace(generate=generate)
    first, called = labeler.recognize({item.id: crop}, analyzer)
    second, cached = labeler.recognize({item.id: crop}, analyzer)
    assert first == second == {item.id: "ornate key"}
    assert called["attempt"]["invoked"] and "error" not in called["attempt"]
    assert cached["cache_hits"] == 1 and not cached["attempt"]["invoked"]


def test_recorded_wrapped_tooltip_overrides_only_the_selected_item():
    ocr = StripOCR(TextFeedbackCfg())
    ocr._open_backend()
    if ocr._api is None:
        pytest.skip("English Tesseract data unavailable")
    obs = Observation.model_validate(CASES["tooltip"])
    obs.inventory[-1].label = "ornate key"
    labeled = InventoryTooltip(ocr).apply(FRAME, obs)
    assert labeled.inventory[:-1] == obs.inventory[:-1]
    assert labeled.inventory[-1] == obs.inventory[-1].model_copy(update={"label": "key with monograms"})


def _ocr(text, bbox=(1175, 783, 1436, 874)):
    message = VisibleGameText(text=text, confidence=.95, bbox=bbox)
    return SimpleNamespace(read_region=lambda *_args, **_kwargs: StripRead("read", message))


def test_wrapped_tooltip_keeps_alignment_and_stale_occupant_guards():
    obs = Observation.model_validate(CASES["tooltip"])
    reader = InventoryTooltip(_ocr("Key with\nmonograms"))
    assert reader.apply(FRAME, obs).inventory[-1].label == "key with monograms"
    assert reader.apply(FRAME, obs).inventory[-1].label == "key with monograms"

    replacement = obs.model_copy(deep=True)
    replacement.inventory[-1].id = "replacement"
    assert reader.apply(FRAME, replacement) is replacement

    ambiguous = obs.model_copy(deep=True)
    x, y = ambiguous.inventory[-1].xy
    ambiguous.inventory[-2].xy = x - 20, y
    assert reader.apply(FRAME, ambiguous) is ambiguous


@pytest.mark.parametrize(("text", "bbox"), [
    ("Key with monograms", (1175, 783, 1436, 874)),
    ("Key\nwith\nmonograms", (1175, 783, 1436, 874)),
    ("Key with\nmonograms", (1175, 783, 1260, 874)),
])
def test_tall_tooltip_requires_two_centered_lines(text, bbox):
    obs = Observation.model_validate(CASES["tooltip"])
    assert InventoryTooltip(_ocr(text, bbox)).apply(FRAME, obs) is obs
