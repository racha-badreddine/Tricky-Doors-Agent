"""December 18 phone frames and action metadata for the inventory fast path."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("cv2")
pytest.importorskip("PIL.Image")

from tricky_doors.app.agent import Agent  # noqa: E402
from tricky_doors.app.build import build  # noqa: E402
from tricky_doors.contracts.actions import Action  # noqa: E402
from tricky_doors.contracts.observation import Hotspot, Observation  # noqa: E402
from tricky_doors.contracts.skill import Proposal, Termination  # noqa: E402
from tricky_doors.contracts.text_feedback import VisibleGameText  # noqa: E402
from tricky_doors.core.config import load_config  # noqa: E402
from tricky_doors.execution.frame_diff import compare  # noqa: E402
from tricky_doors.execution.inventory_check import inventory_effect  # noqa: E402
from tricky_doors.execution.text_capture import ActionTextWindow  # noqa: E402
from tricky_doors.execution.verifier import build_feedback, keep_item_ids  # noqa: E402
from tricky_doors.perception.action_text import StripRead  # noqa: E402

REVIEW = Path(__file__).resolve().parents[1] / "fixtures/dec18_inventory_review"
CASES = json.loads((REVIEW / "cases.json").read_text(encoding="utf-8"))


def replay(case_id: str):
    row = CASES[case_id]
    directory = REVIEW / case_id.split("/")[0]
    frames = [(directory / f"{row[f'obs_{side}']}.jpg").read_bytes() for side in ("before", "after")]
    observations = [
        Observation(step=index, scene_id=row[side]["scene_id"], inventory=row[side]["inventory"])
        for index, side in enumerate(("before", "after"))
    ]
    action = dict(row["action_detail"])
    if action.get("item"):
        action["item"] = action["item"].split("_")[-1]
    return frames, observations, Action.model_validate(action)


@pytest.mark.parametrize("case_id", [
    "143536/9", "143536/11", "143536/13", "143536/20", "143536/22", "143536/24", "143536/26",
    "150429/10", "150429/26",
])
def test_original_selection_frames_keep_the_fast_path_and_identity(case_id):
    (first, second), (before, after), action = replay(case_id)
    delta = compare(first, second, second)
    assert 11 <= delta.inventory_blocks <= 16 and delta.game_blocks < Agent.USE_MIN_GAME_BLOCKS
    effect = inventory_effect(first, second, before, action.item)
    assert effect == "selection"
    assert Agent._failed_use(SimpleNamespace(USE_MIN_GAME_BLOCKS=Agent.USE_MIN_GAME_BLOCKS), action, delta, effect)
    before.inventory[0].label = "wooden ramp"
    repaired = keep_item_ids(before, after, action, visual_continuity=True)
    assert before.inventory[0].id != after.inventory[0].id
    assert repaired.inventory[0].id == before.inventory[0].id and repaired.inventory[0].label == "wooden ramp"
    feedback = build_feedback(1, action, before, repaired)
    assert not feedback.gained_items and not feedback.lost_items


@pytest.mark.parametrize(("case_id", "evidence", "reuse"), [
    ("143536/11", "visual", True),
    ("143536/20", "fresh OCR", True),
    ("143536/20", "stale OCR", False),
    ("143536/18", "acquisition", False),
    ("223838/34", "consumption", False),
])
def test_agent_replays_selection_acquisition_and_consumption(cfg_path, monkeypatch, case_id, evidence, reuse):
    (first, second), (before, after), action = replay(case_id)
    cfg = load_config(cfg_path("default"), {"run": {
        "max_steps": 1, "fast_no_change": True, "fast_wait_s": 0, "fast_animation_gap_s": 0,
        "inventory_recheck_s": 0.01 if reuse else 0,
    }})
    parts = build(cfg)
    if action.target:
        target = Hotspot(id=action.target, bbox=(1000, 300, 1200, 500))
        before.hotspots = after.hotspots = [target]
    active = first
    looks = []

    def tap(x, y):
        nonlocal active
        if (x, y) not in [i.xy for i in before.inventory]:
            active = second

    def observe(frame, step):
        looks.append(frame)
        return (before if frame == first else after).model_copy(update={"step": step})

    parts.device = SimpleNamespace(screenshot=lambda: active, tap=tap, is_done=lambda: False)
    parts.perceiver = SimpleNamespace(observe=observe)
    skill = SimpleNamespace(name="test", propose=lambda *_: Proposal(actions=[action], rationale="recorded action"),
                            check_termination=lambda *_: Termination.CONTINUE)
    parts.router = SimpleNamespace(select=lambda *_: SimpleNamespace(
        skill=skill, reason="recorded action", eligible=["test"],
    ))
    agent = Agent(cfg, parts)
    if evidence.endswith("OCR"):
        monkeypatch.setattr("tricky_doors.app.agent.inventory_effect", lambda *args: "ambiguous")
        recorded, = CASES[case_id]["text_events"]
        message = VisibleGameText.model_validate(recorded["capture"])
        agent._ocr = SimpleNamespace(
            cfg=cfg.text_feedback,
            read=lambda frame: (
                StripRead("read", message) if frame == second or evidence == "stale OCR" else StripRead("clear")
            ),
        )
    agent.run()
    if reuse:
        assert looks == [first]
        assert parts.world.inventory == [i.id for i in before.inventory]
    else:
        assert looks == [first, second]
        assert parts.world.inventory == [i.id for i in after.inventory]


def test_current_failure_reply_can_resolve_uncertain_selection_but_not_material_change():
    case_id = "143536/20"
    _, (before, _), action = replay(case_id)
    event, = CASES[case_id]["text_events"]
    message = VisibleGameText.model_validate(event["capture"])
    ocr = SimpleNamespace(cfg=load_config("configs/live_phone_b1.yaml").text_feedback,
                          read=lambda frame: StripRead("read", message) if frame == "reply" else StripRead("clear"))
    window = ActionTextWindow(ocr)
    window.origin = 0
    window.before("clear")
    window.sample("reply", 1, 2)
    assert window.confirms_failed_use(before)
    ctx = SimpleNamespace(USE_MIN_GAME_BLOCKS=Agent.USE_MIN_GAME_BLOCKS)
    (first, second), _, _ = replay(case_id)
    delta = compare(first, second, second)
    assert Agent._failed_use(ctx, action, delta, "ambiguous", fresh_failure=True)
    assert not Agent._failed_use(ctx, action, delta, "material", fresh_failure=True)
    window.before("reply")
    assert not window.confirms_failed_use(before)
    assert not Agent._failed_use(ctx, action, delta, "ambiguous", fresh_failure=window.confirms_failed_use(before))
    window.before("clear")
    window.previous_text = message.text
    assert not window.confirms_failed_use(before)


@pytest.mark.parametrize("scene_changed", [False, True])
def test_consumed_key_does_not_lend_its_id_or_label_to_a_same_slot_reward(scene_changed):
    (old_frame, _), (before, consumed), action = replay("223838/34")
    (_, reward_frame), (_, later), _ = replay("223838/38")
    assert inventory_effect(old_frame, reward_frame, before, action.item) != "selection"
    before.inventory[0].label = "key with balls"
    reward = later.inventory[0].model_copy(update={"label": "broom"})
    replacement = consumed.model_copy(update={"inventory": [reward], "scene_id": "other" if scene_changed else
                                               before.scene_id})
    repaired = keep_item_ids(before, replacement, action, world_changed=not scene_changed, visual_continuity=True)
    assert repaired.inventory == [reward]
    feedback = build_feedback(1, action, before, repaired)
    assert feedback.gained_items == [reward.id] and feedback.lost_items == [before.inventory[0].id]


def test_zero_world_change_with_real_consumption_requires_perception():
    (first, second), (before, _), action = replay("223838/34")
    delta = compare(first, second, second)
    assert delta.game_blocks == 0 and delta.inventory_blocks >= 3
    assert inventory_effect(first, second, before, action.item) == "material"
