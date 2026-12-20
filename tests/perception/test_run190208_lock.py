"""CPU replay of the lock and a confirmed loose key from run 190208."""

import json
from pathlib import Path

import pytest

from tricky_doors.contracts.observation import InventoryItem
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.perception.remote import build_perceiver

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests/fixtures/run190208_lock"
CASES = json.loads((FIXTURES / "cases.json").read_text(encoding="utf-8"))


def _replay(monkeypatch, name):
    record = CASES[name]
    perceiver, _ = build_perceiver(ROOT / "configs/live_perception_server.yaml")
    monkeypatch.setattr(perceiver, "_inventory_labeler", None)
    attempts = iter(record["attempts"])

    def generate(image, prompt, limit, attempt):
        saved = next(attempts)
        assert attempt["stage"] == saved["stage"]
        # Current panel detection places the recovery crop up to three pixels from the archived crop.
        assert all(abs(a - b) <= 3 for a, b in zip(attempt["input_bbox"], saved["input_bbox"], strict=True))
        attempt["invoked"] = True
        return saved["raw_response"]

    monkeypatch.setattr(perceiver.pipeline.analyzer, "generate", generate)
    obs = perceiver.observe(FIXTURES / f"{name}.jpg", record["step"])
    assert next(attempts, None) is None
    return obs, perceiver.last_inference


@pytest.mark.parametrize(("name", "false_pickups"), [("obs_0025", 5), ("obs_0026", 6)])
def test_lock_slot_cluster_preserves_the_lock_for_item_use(monkeypatch, name, false_pickups):
    obs, inference = _replay(monkeypatch, name)
    assert not any(h.kind == "item" for h in obs.hotspots)
    lock, = [h for h in obs.hotspots if h.label == "metal lock plate"]
    logged_lock, = [row for row in CASES[name]["world"] if row["label"] == lock.label]
    assert lock.bbox == tuple(logged_lock["bbox"])
    rejected = inference["direct_grounding"]["lock_slot_rejections"]
    assert len(rejected) == false_pickups
    assert {entry["label"] for entry in rejected} == {"key"}
    assert {tuple(entry["lock_bbox"]) for entry in rejected} == {lock.bbox}
    assert inference["model_calls"]["qwen_generations"] == len(CASES[name]["attempts"])
    assert inference["collectible_recovery"]["accepted"] == []
    world = WorldModel()
    world.update(observation=obs.model_copy(update={"inventory": [
        *obs.inventory, InventoryItem(id="held-key", label="key with monograms", xy=(892, 993)),
    ]}))
    assert lock.id in {pair.target_id for pair in candidate_pairs(world) if pair.item == "held-key"}


def test_recorded_loose_monogram_key_stays_collectible(monkeypatch):
    obs, inference = _replay(monkeypatch, "obs_0107")
    key, = [h for h in obs.hotspots if h.label == "key with monograms"]
    assert key.kind == "item"
    assert inference["direct_grounding"]["lock_slot_rejections"] == []
