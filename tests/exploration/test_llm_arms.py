"""B2 arms "pick" and "hints" (strategy/llm_pairs.py): the LLM says which item to try on which object."""

from __future__ import annotations

from pathlib import Path

import pytest
from explore_helpers import hs, see, tap

from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.facts import Fact, FactStatus, Source
from tricky_doors.contracts.feedback import Feedback
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import InventoryItem, Observation
from tricky_doors.contracts.skill import SkillContext, Termination
from tricky_doors.core.config import load_config
from tricky_doors.execution.plan_skill import PlanDependencySkill
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy import llm_pairs
from tricky_doors.strategy.investigate_skill import InvestigateSkill
from tricky_doors.strategy.llm_client import BudgetedLLM, MockLLM
from tricky_doors.strategy.memory_view import render

GOAL = Goal(kind=GoalKind.EXPLORE)
ROOT = Path(__file__).resolve().parents[2]
INV = [InventoryItem(id="item_key", xy=(751, 993), label="silver key"),
       InventoryItem(id="item_broom", xy=(892, 993), label="broom")]


def spots():
    return [hs("lock", label="door lock"), hs("web", label="cobweb"), hs("vase", label="vase"),
            hs("to_hall", "door", "doorway")]


def room() -> WorldModel:
    """One room, every object tapped once without effect, a key and a broom held."""
    w = WorldModel()
    see(w, "room", *spots())
    for i, t in enumerate(["lock", "web", "vase"], 1):
        tap(w, i, t, "room")
    w.update(observation=Observation(step=4, scene_id="room", hotspots=spots(), inventory=INV, inventory_known=True))
    return w


def two_rooms() -> WorldModel:
    """room -(to_hall)-> hall; we stand in the hall (a chest there), the room's objects are known."""
    w = room()
    tap(w, 5, "to_hall", "room", after="hall")
    w.update(observation=Observation(step=5, scene_id="hall", hotspots=[hs("chest", label="chest"),
                                                                        hs("back", "ui", "back")],
                                     inventory=INV, inventory_known=True))
    return w


def use(w: WorldModel, step: int, item: str, target: str, scene: str, changed=False, message=None) -> Feedback:
    fb = Feedback(step=step, action=Action(kind=ActionKind.USE_ITEM, item=item, target=target),
                  scene_before=scene, scene_after=scene, changed=changed, message=message)
    w.update(feedback=fb, observation=Observation(step=step, scene_id=scene, hotspots=w.hotspots(scene),
                                                  inventory=INV, inventory_known=True))
    return fb


class ByLabel:
    """A stand-in LLM that answers a hint question with the numbers of the objects named for that item."""

    def __init__(self, wanted: dict[str, list[str]]) -> None:
        self.wanted, self.calls, self.prompts = wanted, 0, []

    def complete(self, prompt: str) -> str:
        self.calls += 1
        self.prompts.append(prompt)
        item = next(k for k in self.wanted if f"Item in the inventory: {k}." in prompt)
        lines = [ln for ln in prompt.splitlines() if ln[:1].isdigit()]
        nums = [ln.split(".")[0] for label in self.wanted[item] for ln in lines if f". {label} (" in ln]
        return "ANSWER: " + (", ".join(nums) or "none")


# ------------------------------------------------------------------------------------------------- parsing
def test_answer_numbers_are_read_from_the_last_answer_line():
    assert llm_pairs._numbers("I think 4.\nANSWER: 2", 3) == [2]
    assert llm_pairs._numbers("ANSWER: 1\nno wait\nANSWER: 3, 1, 3, 9", 5) == [3, 1]
    assert llm_pairs._numbers("ANSWER: none", 5) == []
    assert llm_pairs._numbers("the broom, clearly", 5) is None


# ------------------------------------------------------------------------------------------------- arm pick
def test_pick_arm_follows_the_llm_choice_and_keeps_it_until_tried():
    w = room()
    llm = MockLLM(["The broom can reach the web.\nANSWER: 2"])
    skill = InvestigateSkill(SkillContext(llm=llm), llm_pick=True)
    first = skill.propose(w, GOAL)
    assert first.actions[0].item == "item_broom" and first.actions[0].target == "web"
    assert "(LLM pick)" in first.rationale and llm.calls == 1
    assert "2. broom on cobweb" in llm.prompts[0] and "item_" not in llm.prompts[0].split("Item uses")[1]
    assert skill.pop_llm_events()[0]["picked"] == 2 and skill.pop_llm_events() == []
    assert skill.propose(w, GOAL).actions[0].target == "web" and llm.calls == 1      # kept, not asked again
    fb = use(w, 6, "item_broom", "web", "room")
    assert skill.check_termination(w, fb) == Termination.FAILED
    skill.propose(w, GOAL)                                                           # tried: asked again
    assert llm.calls == 2


def test_pick_arm_without_an_answer_uses_the_rules_best_pair():
    w = room()
    skill = InvestigateSkill(SkillContext(llm=BudgetedLLM(MockLLM(["no idea"]))), llm_pick=True)
    assert skill.propose(w, GOAL).actions[0].target == "lock"
    assert skill.ctx.llm.abstentions == 1


def test_pick_arm_off_never_asks():
    llm = MockLLM(["ANSWER: 2"])
    InvestigateSkill(SkillContext(llm=llm)).propose(room(), GOAL)
    assert llm.calls == 0


def test_pick_arm_keeps_a_walk_toward_its_pick():
    w = two_rooms()
    llm = MockLLM(["ANSWER: 1"])
    skill = InvestigateSkill(SkillContext(llm=llm), llm_pick=True, llm_pick_k=5)
    p = skill.propose(w, GOAL)
    assert p.actions[0].kind == ActionKind.TAP and p.actions[0].target == "back"     # the pick is in the room
    assert p.rationale.startswith("walk to room") and "(LLM pick)" in p.rationale    # router: finish the walk
    skill.propose(w, GOAL)
    assert llm.calls == 1


# ------------------------------------------------------------------------------------------------ arm hints
def test_hints_are_stored_as_llm_hypotheses_and_followed_best_first():
    w = room()
    llm = ByLabel({"silver key": ["door lock"], "broom": ["cobweb", "door lock"]})
    skill = PlanDependencySkill(SkillContext(llm=llm), llm_hints=True)
    assert skill.can_run(w, GOAL) and llm.calls == 2
    facts = [f for f in w.state.facts.values() if f.source == Source.LLM]
    assert {(f.subject, f.value) for f in facts} == {("room/lock", "item_key"), ("room/web", "item_broom"),
                                                     ("room/lock", "item_broom")}
    assert all(f.status == FactStatus.HYPOTHESIS for f in facts)
    p = skill.propose(w, GOAL)
    assert p.actions[0].kind == ActionKind.USE_ITEM and "(LLM idea)" in p.rationale
    first = (p.actions[0].item, p.actions[0].target)
    fb = use(w, 6, *first, "room", message="No, this item can't be used here...")
    assert skill.check_termination(w, fb) == Termination.FAILED
    nxt = skill.propose(w, GOAL).actions[0]
    assert (nxt.item, nxt.target) != first                             # refused: the next idea
    assert skill.can_run(w, GOAL) and llm.calls == 2                   # no new item: not asked again
    assert "idea, not checked: try" in render(w, GOAL, 4000)
    events = skill.pop_llm_events()
    assert [e["arm"] for e in events] == ["hints", "hints"] and skill.pop_llm_events() == []


def test_hints_lead_a_walk_to_another_room():
    w = two_rooms()
    llm = ByLabel({"silver key": ["door lock"], "broom": []})
    skill = PlanDependencySkill(SkillContext(llm=llm), llm_hints=True)
    assert skill.can_run(w, GOAL)
    assert "doorway" not in llm.prompts[0]                             # a known way to the hall, not a target
    p = skill.propose(w, GOAL)
    assert p.actions[0].kind == ActionKind.TAP and p.rationale.startswith("walk to room")


def test_a_hint_never_overwrites_a_verified_fact():
    w = room()
    w._add_fact(Fact(subject="room/lock", predicate="llm_try:item_key", value="item_key",
                     status=FactStatus.KNOWN_TRUE, source=Source.ACTION_RESULT))
    assert not w.add_hypothesis(Fact(subject="room/lock", predicate="llm_try:item_key", value="item_key",
                                     status=FactStatus.HYPOTHESIS, source=Source.LLM))
    with pytest.raises(ValueError):
        w.add_hypothesis(Fact(subject="room/lock", predicate="x", value="y", status=FactStatus.KNOWN_TRUE))


def test_hints_off_keeps_plan_dependency_as_before():
    llm = MockLLM(["ANSWER: 1"])
    skill = PlanDependencySkill(SkillContext(llm=llm))
    assert not skill.can_run(room(), GOAL) and llm.calls == 0
    with pytest.raises(ValueError):
        PlanDependencySkill(SkillContext(), llm_hint=True)


def test_hint_questions_stop_at_the_budget():
    w = room()
    llm = MockLLM(["ANSWER: 1"] * 10)
    skill = PlanDependencySkill(SkillContext(llm=llm), llm_hints=True, hint_max_calls=1)
    skill.can_run(w, GOAL)
    skill.can_run(w, GOAL)
    assert llm.calls == 1


# -------------------------------------------------------------------------------------------------- configs
@pytest.mark.parametrize(("name", "skill", "option"), [("live_phone_b2_pick", "investigate", "llm_pick"),
                                                       ("live_phone_b2_hints", "plan_dependency", "llm_hints")])
def test_arm_configs_extend_b2(name, skill, option):
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    base = load_config(ROOT / "configs" / "live_phone_b2.yaml")
    assert cfg.name == name and cfg.router.kind == "llm" and cfg.skills[skill][option] is True
    assert cfg.skills["sweep"] == base.skills["sweep"] and cfg.run == base.run
    assert not base.skills.get(skill, {}).get(option)


def test_an_idea_is_tried_once_even_when_a_new_item_would_allow_a_retry():
    """Sim run: after a new item arrived, memory allowed the same use again and the plan walked back to it."""
    w = room()
    llm = ByLabel({"silver key": ["door lock"], "broom": []})
    skill = PlanDependencySkill(SkillContext(llm=llm), llm_hints=True)
    assert skill.can_run(w, GOAL)
    p = skill.propose(w, GOAL)
    fb = use(w, 6, p.actions[0].item, p.actions[0].target, "room")
    skill.check_termination(w, fb)
    w.update(observation=Observation(step=7, scene_id="room", hotspots=spots(), inventory_known=True,
                                     inventory=[*INV, InventoryItem(id="item_gem", xy=(1032, 993), label="gem")]))
    step = skill._step(w)
    assert step is None or (step[0].item, step[0].target) != ("item_key", "lock")
