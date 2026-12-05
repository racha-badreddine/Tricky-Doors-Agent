from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageEnhance

from tricky_doors.perception.hud import HudDetection
from tricky_doors.perception.inventory_identity import PerceptualHashInventoryRecognizer, inventory_records

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import evaluate_inventory_identity

    return evaluate_inventory_identity


def _icons():
    first = Image.new("RGB", (36, 36), (35, 24, 21))
    draw = ImageDraw.Draw(first)
    draw.ellipse((7, 4, 15, 18), fill=(150, 184, 172))
    draw.rectangle((13, 12, 17, 31), fill=(183, 214, 206))
    second = first.copy()
    ImageDraw.Draw(second).rectangle((13, 21, 30, 31), fill=(183, 214, 206))
    return first, second


def test_hash_recognizes_rescaled_appearance_in_different_slots():
    first, second = _icons()
    recognizer = PerceptualHashInventoryRecognizer({"item_01": [first], "item_02": [second]})
    brighter = ImageEnhance.Brightness(first).enhance(1.08).resize((45, 45), Image.Resampling.LANCZOS)
    assert recognizer.recognize(brighter) == "item_01"
    assert recognizer.recognize(second) == "item_02"

    screenshot = Image.new("RGB", (90, 40))
    ids = []
    for slot, x in ((0, 0), (3, 50)):
        screenshot.paste(first, (x, 0))
        detection = HudDetection("inventory_item", (x, 0, x + 36, 36), "test", slot)
        [record] = inventory_records(screenshot, [detection], recognizer)
        ids.append(record["item_id"])
    assert ids == ["item_01", "item_01"]


def test_hash_abstains_on_ambiguous_flat_and_unrelated_icons():
    first, second = _icons()
    tied = PerceptualHashInventoryRecognizer({"item_01": [first], "item_02": [first]})
    assert tied.recognize(first) is None
    recognizer = PerceptualHashInventoryRecognizer({"item_01": [first]}, max_distance=0)
    assert recognizer.recognize(Image.new("RGB", (36, 36), "gray")) is None
    assert recognizer.recognize(second) is None


def test_identity_denominators_do_not_reward_abstentions(evaluation):
    appearance = evaluation.Appearance
    rows = [
        appearance("a", 0, "bottle", "item_01"),
        appearance("b", 1, "bottle", "item_01"),
        appearance("c", 2, "bottle", None),
        appearance("a", 1, "rope", "item_01"),
        appearance("d", 3, "rope", "item_02"),
        appearance("e", 1, "match", None),
        appearance("f", 1, None, None),
    ]
    expected = {"bottle": "item_01", "rope": "item_02"}
    metrics = evaluation.identity_metrics(rows, expected)
    for name, (numerator, denominator) in {
        "same_item_consistency": (0, 2),
        "same_item_among_recognized": (1, 2),
        "different_item_distinguishability": (2, 10),
        "different_item_among_recognized": (2, 3),
        "false_merges": (1, 3),
        "false_splits": (1, 2),
        "cross_slot_consistency": (1, 4),
        "cross_slot_among_recognized": (1, 2),
        "recognition_coverage": (4, 6),
        "abstention_rate": (2, 6),
        "correct_identity": (3, 6),
        "correct_among_recognized": (3, 4),
        "unidentified_annotation_accepts": (0, 1),
        "unenrolled_identity_accepts": (0, 1),
    }.items():
        assert metrics[name] == {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator}
    assert metrics["per_item"]["bottle"]["appearances"] == 3
    empty = evaluation.identity_metrics([], {})
    assert empty["same_item_consistency"]["rate"] is None
    assert empty["different_item_among_recognized"]["rate"] is None


def test_inventory_gate_counts_duplicate_ids_and_abstentions(evaluation):
    assert not evaluation.frame_inventory_gate(True, [])["blocked"]
    assert evaluation.frame_inventory_gate(False, [])["blocked"]
    result = evaluation.frame_inventory_gate(True, ["item_01", None, "item_01"])
    assert result == {
        "strip_visible": True, "detected_slots": 3, "unidentified_slots": 1,
        "duplicate_ids": ["item_01"], "blocked": True,
    }


def test_reference_and_evaluation_screens_are_disjoint(evaluation):
    keys = {path.relative_to(ROOT / evaluation.SCREENSHOTS).as_posix()
            for path in (ROOT / evaluation.SCREENSHOTS).rglob("*.jpg")}
    split = evaluation.cohorts(keys)
    assert {name: len(images) for name, images in split.items()} == {
        "development": 3, "enrollment": 5, "held_out": 42,
    }
    assert set().union(*map(set, split.values())) == keys
    assert not set(split["held_out"]) & (set(split["development"]) | set(split["enrollment"]))
    with pytest.raises(ValueError, match="present and disjoint"):
        evaluation.cohorts(keys - {split["enrollment"][0]})
