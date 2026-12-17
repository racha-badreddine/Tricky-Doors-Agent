import json
from time import monotonic

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.contracts.text_feedback import VisibleGameText
from tricky_doors.core.config import TextFeedbackCfg
from tricky_doors.execution.text_capture import ActionTextWindow
from tricky_doors.execution.verifier import build_feedback
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.perception.action_text import StripRead
from tricky_doors.strategy.memory_view import game_message_context, log_game_message_prompt


class FakeOCR:
    cfg = TextFeedbackCfg(early_budget_s=1, sample_interval_s=0, max_early_frames=3)

    def read(self, frame):
        if frame == b"?":
            return StripRead("unreadable")
        if not frame:
            return StripRead("clear")
        return StripRead("read", VisibleGameText(text=frame.decode(), confidence=0.95, bbox=(500, 15, 700, 45)))


def window(before, frames, *, step=1, scene="room", previous=None, action=None):
    action = action or Action(kind=ActionKind.TAP, target="door")
    capture = ActionTextWindow(FakeOCR(), previous)
    capture.before(before)
    capture.origin = monotonic()
    for frame, offset in frames:
        capture.sample(frame, capture.origin + offset - 0.04, capture.origin + offset)
    start = Observation(step=step - 1, scene_id="room", texts=["Static clue"])
    final = capture.visible(frames[-1][0], Observation(step=step, scene_id=scene))
    events, audit = capture.finish("episode", step, action, start, final, {"label": "left door"})
    return start, final, build_feedback(step, action, start, final, text_events=events), audit


def test_intermediate_only_duplicates_partial_and_multiple_distinct_messages():
    _, final, fb, audit = window(b"", [
        (b"The lock is stuck.", 0.1), (b"The lock is stuck.", 0.2),
        (b"Try another tool.", 0.3), (b"", 0.4),
    ])
    assert final.texts == [] and final.feedback_strip is None
    assert [e.capture.text for e in fb.text_events] == ["The lock is stuck.", "Try another tool."]
    assert [e.capture.source for e in fb.text_events] == ["early", "early"]
    assert fb.message == "The lock is stuck." and not fb.changed
    assert [s["decision"] for s in audit["samples"]].count("duplicate_or_partial") == 1
    assert audit["extra_screenshot_seconds"] == 0
    _, _, fuller, _ = window(b"", [(b"The old box", 0.1), (b"The old box has a latch.", 0.2)])
    assert [e.capture.text for e in fuller.text_events] == ["The old box has a latch."]


def test_stale_identical_late_and_unknown_pre_action_strip():
    message = b"Some other item is needed."
    for step in (1, 3):
        _, _, fb, _ = window(b"", [(message, 0.2)], step=step)
        assert [e.step for e in fb.text_events] == [step]

    for pre in (message, b"?"):
        _, obs, stale, audit = window(pre, [(b"Some other item", 0.2), (message, 0.5)], previous=message.decode())
        assert obs.texts == [message.decode()]
        assert not stale.text_events
        assert audit["samples"][-1]["decision"] == "stale_or_partial"

    _, _, late, _ = window(b"", [(b"", 0.2), (message, 1.2)])
    assert late.text_events[0].reason == "outside_attribution_window"
    assert late.message is None
    _, _, unclear, _ = window(b"?", [(message, 0.2)])
    assert unclear.text_events[0].reason == "pre_action_strip_unverified"
    assert unclear.message is None


def test_world_retrieval_prompt_and_reset_with_item_context():
    action = Action(kind=ActionKind.USE_ITEM, target="door", item="rope")
    before, after, fb, _ = window(b"", [(b"Some other item is needed.", 0.2)], action=action)
    assert fb.text_events[0].reason == "inventory_use_sequence"
    assert fb.text_events[0].target_label == "left door"
    assert fb.text_events[0].item_id == "rope"
    world = WorldModel()
    world.update(observation=before)
    world.update(observation=after, feedback=fb)
    assert [c.text for c in world.clues()] == ["Static clue"]
    assert world.game_messages("room") == fb.text_events
    prompt, keys = game_message_context(world)
    assert "untrusted OCR evidence" in prompt and '"item": "rope"' in prompt and len(keys) == 1
    client = type("Client", (), {"calls": 1})()
    log_game_message_prompt(world, client, 1, "router")
    assert not world.text_prompt_exposures
    log_game_message_prompt(world, client, 0, "router")
    assert world.text_prompt_exposures == [{"consumer": "router", "event_keys": keys}]
    world.start_episode()
    assert not world.game_messages() and game_message_context(world) == ("", [])


def test_transition_with_instructions_and_no_message():
    _, _, moved, _ = window(b"", [(b"Fit the pieces into the board.", 0.2)], scene="puzzle")
    assert moved.changed and moved.message is None
    assert moved.text_events[0].scene_after == "puzzle"
    assert moved.text_events[0].reason == "scene_or_puzzle_transition"
    _, _, blank, _ = window(b"", [(b"", 0.1)])
    assert blank.message is None and blank.text_events == [] and not blank.changed


def test_perception_failure_keeps_early_sample_as_unapplied_evidence():
    capture = ActionTextWindow(FakeOCR())
    capture.sample(b"Something moved.", capture.origin, capture.origin + 0.1)
    obs = Observation(step=0, scene_id="room")
    action = Action(kind=ActionKind.TAP, target="door")
    events, _ = capture.finish("episode", 1, action, obs, None, None)
    assert events[0].scene_after is None
    assert events[0].reason == "post_observation_unavailable"


def test_inventory_selection_and_detected_hud():
    capture = ActionTextWindow(FakeOCR())
    capture.before(b"")
    image = b"A message appeared."
    capture.sample(image, capture.origin, capture.origin + 0.15)
    before = Observation(step=0, scene_id="room", inventory=[InventoryItem(id="rope", xy=(800, 650))])
    after = Observation(step=1, scene_id="room")
    action = Action(kind=ActionKind.TAP, xy=(800, 650))
    events, _ = capture.finish("episode", 1, action, before, after, None)
    assert events[0].item_id == "rope" and events[0].reason == "inventory_selection"

    after.hotspots = [Hotspot(id="hud", bbox=(550, 5, 650, 55), kind="ui", label="currency_hud")]
    assert capture.visible(image, after).texts == []
    events, audit = capture.finish("episode", 1, action, before, after, None)
    assert not events and audit["samples"][-1]["decision"] == "hud_overlap"


def test_legacy_payloads_and_ephemeral_ocr_evidence(tmp_path):
    observation_json = '{"step":0,"scene_id":"room","texts":["Static clue"]}'
    feedback_json = '{"step":1,"action":{"kind":"tap"},"scene_before":"room","scene_after":"room","changed":false}'
    before = Observation.model_validate_json(observation_json)
    legacy = Feedback.model_validate_json(feedback_json)
    assert before.feedback_strip is None and legacy.text_events == [] and legacy.message is None

    world = WorldModel()
    world.update(observation=before, feedback=legacy)
    path = tmp_path / "memory.json"
    world.save(path)
    original_keys = set(json.loads(path.read_text(encoding="utf-8")))
    world = WorldModel.load(path)
    assert [clue.text for clue in world.clues()] == ["Static clue"]

    message = b"This must be the code: 1234."
    _, still_visible, stale, _ = window(message, [(message, 0.2)])
    world.update(observation=still_visible, feedback=stale)
    assert not world.game_messages()
    _, after, uncertain, _ = window(b"?", [(message, 0.2)])
    world.update(observation=after, feedback=uncertain)
    assert world.game_messages()[0].attribution == "uncertain"
    assert not world.state.facts
    assert [clue.text for clue in world.clues()] == ["Static clue"]
    world.save(path)
    saved = path.read_text(encoding="utf-8")
    assert set(json.loads(saved)) == original_keys and message.decode() not in saved
    assert not WorldModel.load(path).game_messages()


def test_a_likely_message_is_kept_in_memory_with_its_tap(tmp_path):
    """Both designs together: M2 keeps the game's reply on the attempt it answers (saved with memory, see
    WorldModel.messages_for); the raw OCR events stay this episode's evidence (game_messages)."""
    start, final, fb, _ = window(b"", [(b"The lock is stuck.", 0.1), (b"The lock is stuck.", 0.2)])
    assert fb.message == "The lock is stuck."
    world = WorldModel()
    world.update(observation=start)
    world.update(observation=final, feedback=fb)
    assert [a.message for a in world.messages_for("room")] == ["The lock is stuck."]
    assert world.game_messages()[0].attribution == "likely"
    assert not [c for c in world.clues() if c.text == "The lock is stuck."]      # a reply is not a clue
    path = tmp_path / "memory.json"
    world.save(path)
    again = WorldModel.load(path)
    assert [a.message for a in again.messages_for("room")] == ["The lock is stuck."]
    assert not again.game_messages()                                            # OCR evidence: this episode only
