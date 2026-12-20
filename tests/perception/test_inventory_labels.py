"""Inventory names are evidence about crops, never part of an item's identity."""

import json
from pathlib import Path

import pytest
from PIL import Image

from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.exploration.candidates import candidate_pairs
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.perception.hud import HudDetection
from tricky_doors.perception.inventory_labels import InventoryLabeler
from tricky_doors.perception.model_observe import ModelPerceiver
from tricky_doors.perception.qwen3 import QWEN3_REVISIONS
from tricky_doors.perception.remote import PerceptionService, build_perceiver
from tricky_doors.strategy import memory_view
from tricky_doors.strategy.llm_direct_skill import LLMDirectSkill

ROOT = Path(__file__).resolve().parents[2]
KEY_FRAME = "living_room/aquarium/key_in_inventory"
UNKNOWN_FRAME = "living_room/fuse_panel/cover_open_unknown_item"
# A room answer with one box: an empty room answer now gets a second look (qwen3.predict), which this test
# does not count.
# Inside the fixtures' close-up frame (boxes outside it are the room behind the panel: closeup_panel).
ROOM = '{"actionable_boxes":[{"label":"wooden cabinet","collectible":false,"bbox_2d":[350,150,650,700]}],"view_type":"room"}'
BOARD = '{"actionable_boxes":[],"view_type":"puzzle","puzzle_hints":["keypad"]}'


@pytest.mark.parametrize("model", tuple(QWEN3_REVISIONS))
@pytest.mark.parametrize(("fixture", "labels"), [(KEY_FRAME, ["bottle", "match", "key"]), (UNKNOWN_FRAME, [None])])
def test_genuine_inventory_crops_round_trip_and_reset(monkeypatch, model, fixture, labels):
    cfg = ROOT / "configs/live_perception_server.yaml"
    original, kind = build_perceiver(cfg, model)
    service = PerceptionService(lambda: build_perceiver(cfg, model)[0], "test", kind)
    service.perceiver = original
    # Reset keeps the model pipeline. Label inference must also use that same resident analyzer.
    service.reset()
    analyzer = original.pipeline.analyzer
    calls = []

    def generate(image, prompt, limit, attempt):
        attempt.update(invoked=True, output_tokens=20)
        if isinstance(image, tuple):
            assert len(image) == len(labels)
            assert all(0 < max(crop.size) <= 112 for crop in image)
            calls.append(image)
            return json.dumps(list(enumerate(labels, 1)))
        return ROOM

    monkeypatch.setattr(analyzer, "generate", generate)
    frame = (ROOT / "fixtures/screenshots/world01" / (fixture + ".jpg")).read_bytes()
    original_result = service.observe(frame, 1)
    obs = Observation.model_validate(original_result["observation"])
    assert [i.label for i in obs.inventory] == labels
    assert len({i.id for i in obs.inventory}) == len(labels)
    assert original_result["inference"]["model_calls"]["qwen_generations"] == 2
    assert original_result["inference"]["inventory_labels"]["attempt"]["output_tokens"] == 20
    repeated = service.observe(frame, 2)
    assert repeated["observation"]["inventory"] == original_result["observation"]["inventory"]
    assert repeated["inference"]["inventory_labels"]["cache_hits"] == len(labels)
    assert repeated["inference"]["model_calls"]["qwen_generations"] == 0
    assert len(calls) == 1


def test_label_cache_handles_changed_crops_duplicates_and_failed_calls():
    class Analyzer:
        calls = 0

        def generate(self, images, prompt, limit, attempt):
            self.calls += 1
            attempt["invoked"] = True
            if self.calls == 1:
                assert len(images) == 2
                return '```json\n[[1,"Copper key"],[2,"probably a gem"]]\n```'
            if self.calls == 2:
                return '[[1,"emerald"],[1,"broom"]]'
            raise RuntimeError("generation failed")

    analyzer = Analyzer()
    labeler = InventoryLabeler()
    first, second, changed, failed = [Image.new("RGB", (36, 36), color) for color in ("red", "blue", "green", "white")]
    labels, audit = labeler.recognize({"a": first, "b": second, "duplicate": first}, analyzer)
    assert labels == {"a": "copper key", "b": None, "duplicate": "copper key"}
    assert audit["attempt"]["crops"] == 2
    noisy = Image.new("RGB", first.size, (254, 1, 2))
    assert labeler.recognize({"a": noisy}, analyzer)[0] == {"a": "copper key"}
    assert analyzer.calls == 1
    labels, audit = labeler.recognize({"a": changed}, analyzer)
    assert labels == {"a": None} and audit["attempt"]["invoked"]
    assert labeler.recognize({"a": first, "new id": second}, analyzer)[0] == {"a": "copper key", "new id": None}
    labels, audit = labeler.recognize({"a": failed}, analyzer)
    assert labels == {"a": None} and audit["attempt"]["error"] == "RuntimeError"
    assert not labeler.recognize({"a": failed}, analyzer)[1]["attempt"]["invoked"]
    assert analyzer.calls == 4  # a failed read is not shared as a cached abstention with the new ID


def test_moved_consumed_duplicate_and_hidden_items_keep_identity_behavior(monkeypatch):
    p = ModelPerceiver(model=next(iter(QWEN3_REVISIONS)), inventory_labels=True)
    active = {}
    hidden = False
    batches = []
    with Image.open(ROOT / "fixtures/screenshots/world01" / (KEY_FRAME + ".jpg")) as genuine:
        from tricky_doors.perception.hud import inspect_positioned_hud

        _, slots, _ = inspect_positioned_hud(genuine.convert("RGB"))
        bottle, match, key = [genuine.convert("RGB").crop(slot.bbox).resize((50, 50)) for slot in slots]

    def hud(image):
        slots = [HudDetection("inventory_item", (x, 120, x + 50, 170), "test", i)
                 for i, x in enumerate((110, 170, 230)) if i in active and not hidden]
        return [], slots, {"inventory_strip": not hidden}, []

    def generate(images, prompt, limit, attempt):
        attempt["invoked"] = True
        if not isinstance(images, tuple):
            return BOARD if hidden else ROOM
        batches.append(len(images))
        return '[[1,"match"]]' if len(images) == 1 else '[[1,"bottle"],[2,"key"]]'

    def observe(step):
        bitmap = Image.new("RGB", (400, 180))
        for index, crop in active.items():
            bitmap.paste(crop, (110 + index * 60, 120))
        return p.observe(bitmap, step)

    monkeypatch.setattr(p.pipeline, "_inspect_hud", hud)
    monkeypatch.setattr(p.pipeline.analyzer, "generate", generate)
    active = {0: bottle, 1: key}
    before = observe(0)
    active = {2: key}
    [moved] = observe(1).inventory
    assert moved.id == before.inventory[1].id and moved.xy != before.inventory[1].xy
    active = {0: key, 2: key}
    duplicated = observe(2).inventory
    assert duplicated[0].id != duplicated[1].id == moved.id
    assert [i.label for i in duplicated] == ["key", "key"]
    hidden = True
    assert not observe(3).inventory_known
    hidden = False
    assert [i.label for i in observe(4).inventory] == ["key", "key"]
    active[1] = match
    assert [i.label for i in observe(5).inventory] == ["key", "match", "key"]
    assert batches == [2, 1]


def test_labels_reach_investigate_and_both_llm_views_without_changing_actions():
    world = WorldModel()
    item = InventoryItem(id="item_opaque", xy=(600, 980), label="broomstick")
    target = Hotspot(id="web", label="spider web", bbox=(600, 100, 780, 300))
    world.update(observation=Observation(step=0, scene_id="room", hotspots=[target], inventory=[item]))
    assert world.item_label(item.id) == "broomstick"
    assert candidate_pairs(world)[0].item == item.id
    assert "broomstick" in memory_view.render(world, Goal(kind=GoalKind.EXPLORE))
    direct = LLMDirectSkill()
    assert "item_opaque (broomstick)" in direct.prompt(world, [target])
    assert direct._parse("ANSWER: 1 with item_opaque", [target], world.inventory) == (target, item.id)
    world.update(observation=Observation(step=1, scene_id="room", inventory_known=False))
    assert world.item_label(item.id) == "broomstick" and not candidate_pairs(world)
    world.update(observation=Observation(step=2, scene_id="room"))
    assert world.item_label(item.id) is None and not world.inventory
