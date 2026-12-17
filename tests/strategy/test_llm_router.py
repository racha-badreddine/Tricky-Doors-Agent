import json

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.contracts.skill import Event
from tricky_doors.core.config import load_config
from tricky_doors.strategy.episode_log import RunRecorder

GOAL = Goal(kind=GoalKind.EXPLORE)


class Scripted:
    """Fake model: replays ``answers`` for complete() and choose(); records prompts."""

    model = "scripted"

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return self.answers.pop(0) if self.answers else ""

    def choose(self, prompt, options):
        self.prompts.append(prompt)
        a = self.answers.pop(0) if self.answers else None
        return a if a in options else None


def _router(cfg_path, options, *answers):
    cfg = load_config(cfg_path("eval_b2"), {"router": {"options": options}})
    parts = build(cfg)
    fake = Scripted(*answers)
    parts.llm.inner = fake
    world = parts.world
    world.update(observation=Observation(
        step=0, scene_id="hall", hotspots=[Hotspot(id="door", bbox=(0, 0, 9, 9), kind="door"),
                                           Hotspot(id="painting", bbox=(20, 0, 29, 9))],
        inventory=[InventoryItem(id="key", xy=(1, 1))]))
    # the door was tapped and nothing happened -> looks locked, so investigate (key on door) is eligible
    world.update(feedback=Feedback(step=1, action=Action(kind=ActionKind.TAP, target="door"),
                                   scene_before="hall", scene_after="hall", changed=False))
    assert parts.router.eligible(world, GOAL) == ["investigate", "explore"]
    return parts, fake


def test_rich_prompt_explains_each_eligible_skill(cfg_path):
    parts, fake = _router(cfg_path, {}, "explore")
    sel = parts.router.select(parts.world, GOAL, Event.START)
    assert sel.skill.name == "explore" and sel.reason == "llm"
    prompt = fake.prompts[0]
    assert "- investigate: use an inventory item" in prompt and "best: key on" in prompt
    assert "- explore: tap objects not tried yet" in prompt and "untried object(s) here" in prompt


def test_basic_prompt_is_the_original_one(cfg_path):
    parts, fake = _router(cfg_path, {"prompt": "basic"}, "explore")
    parts.router.select(parts.world, GOAL, Event.START)
    assert fake.prompts[0].splitlines()[0].startswith("Goal:") and "Skills you can choose" not in fake.prompts[0]


def test_reasoning_answer_is_parsed_and_justification_kept(cfg_path):
    parts, fake = _router(cfg_path, {"reasoning": True}, "The key fits the door.\nANSWER: investigate")
    sel = parts.router.select(parts.world, GOAL, Event.START)
    assert sel.skill.name == "investigate"
    assert sel.detail["llm_justification"] == "The key fits the door."
    assert "ANSWER: <skill>" in fake.prompts[0]


def test_reasoning_without_valid_answer_abstains_and_is_counted(cfg_path):
    parts, _ = _router(cfg_path, {"reasoning": True}, "I think solve_puzzle.\nANSWER: solve_puzzle")
    sel = parts.router.select(parts.world, GOAL, Event.START)
    assert sel.reason.startswith("llm abstained") and sel.skill.name == "investigate"   # priority order
    assert parts.llm.abstentions == 1


def test_majority_vote_and_tie_break(cfg_path):
    parts, _ = _router(cfg_path, {"votes": 3}, "explore", "investigate", "explore")
    sel = parts.router.select(parts.world, GOAL, Event.START)
    assert (sel.skill.name, sel.reason) == ("explore", "llm vote 2/3")
    assert sel.detail["llm_answers"] == ["explore", "investigate", "explore"]
    parts, _ = _router(cfg_path, {"votes": 2}, "explore", "investigate")
    assert parts.router.select(parts.world, GOAL, Event.START).skill.name == "investigate"   # tie -> priority


def test_uncertain_mode_skips_the_llm_when_rules_are_clear(cfg_path):
    parts, fake = _router(cfg_path, {"when": "uncertain"}, "explore")
    sel = parts.router.select(parts.world, GOAL, Event.START)      # investigate vs explore only
    assert sel.skill.name == "investigate" and "llm not needed" in sel.reason and fake.prompts == []


def test_unknown_option_is_rejected(cfg_path):
    parts, _ = _router(cfg_path, {"votez": 3})
    with pytest.raises(ValueError, match="unknown router.options"):
        parts.router.select(parts.world, GOAL, Event.START)


def test_history_of_skill_outcomes_reaches_the_prompt(cfg_path):
    parts, fake = _router(cfg_path, {}, "explore", "explore")
    parts.router.select(parts.world, GOAL, Event.START)
    parts.router.select(parts.world, GOAL, Event.SKILL_FAILED)
    assert "explore -> skill_failed" in fake.prompts[-1]
    assert "repeating what had no effect wastes a step" in fake.prompts[-1]


@pytest.mark.parametrize("cfg_name", ["eval_b2_ollama", "eval_b2_ollama_reason", "eval_b2_ollama_vote",
                                      "eval_b2_ollama_uncertain"])
def test_variant_configs_build(cfg_path, cfg_name):
    assert build(load_config(cfg_path(cfg_name))).router is not None


def test_justification_is_written_to_the_run_log(tmp_path, cfg_path):
    cfg = load_config(cfg_path("eval_b2"), {"router": {"options": {"reasoning": True}},
                                            "device": {"options": {"scenario": "far_key"}}})
    parts = build(cfg)
    parts.llm.inner = Scripted(*["Try the key.\nANSWER: investigate"] * 50)
    rec = RunRecorder(tmp_path / "run", cfg)
    assert Agent(cfg, parts, recorder=rec).run().solved
    lines = [json.loads(x) for x in (rec.dir / "steps.jsonl").read_text().splitlines()]
    assert any((x.get("router_detail") or {}).get("llm_justification") == "Try the key." for x in lines)


def test_skill_notes_reach_the_prompt(cfg_path):
    parts, fake = _router(cfg_path, {}, "explore")
    parts.router.skills["explore"].status = lambda world: "this screen was swept: 30 grid taps, nothing changed"
    parts.router.select(parts.world, GOAL, Event.START)
    assert "Notes: this screen was swept: 30 grid taps, nothing changed" in fake.prompts[-1]
    assert "until an item is gained" in fake.prompts[-1]
    assert "This screen: a room with" in fake.prompts[-1] or "This screen: a room" in fake.prompts[-1]
