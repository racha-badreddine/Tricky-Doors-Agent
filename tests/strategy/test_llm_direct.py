from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, InventoryItem, Observation
from tricky_doors.contracts.skill import SkillContext
from tricky_doors.core.config import load_config
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.llm_client import BudgetedLLM, MockLLM
from tricky_doors.strategy.llm_direct_skill import LLMDirectSkill, safe_objects

GOAL = Goal(kind=GoalKind.EXPLORE)

# Sunday's live screen (2340x1080): HUD row at the bottom, and the hint counter mislabelled "small light switch".
LIVE = [
    Hotspot(id="hotspot_chest", bbox=(1689, 525, 2150, 887), kind="container", label="chest"),
    Hotspot(id="hotspot_window", bbox=(561, 74, 727, 355), label="window"),
    Hotspot(id="hotspot_menu", bbox=(163, 939, 305, 1070), kind="ui", label="menu"),
    Hotspot(id="hotspot_hint", bbox=(1848, 939, 1989, 1070), kind="ui", label="hint"),
    Hotspot(id="hotspot_back", bbox=(2098, 939, 2235, 1070), kind="ui", label="back"),
    Hotspot(id="hotspot_coins", bbox=(2248, 0, 2322, 74), kind="ui", label="currency_plus"),
    Hotspot(id="hotspot_badge", bbox=(1987, 967, 2087, 1045), label="small light switch"),
]


def _world(hotspots=LIVE, inventory=()):
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="room", hotspots=list(hotspots),
                                     inventory=[InventoryItem(id=i, xy=(50, 1000)) for i in inventory]))
    return w


def _skill(*answers):
    llm = BudgetedLLM(MockLLM(script=list(answers)))
    return LLMDirectSkill(SkillContext(llm=llm)), llm


def test_only_safe_objects_are_offered():
    ids = [h.id for h in safe_objects(_world())]
    assert "hotspot_chest" in ids and "hotspot_window" in ids
    for unsafe in ("hotspot_menu", "hotspot_hint", "hotspot_coins", "hotspot_badge"):
        assert unsafe not in ids, unsafe                        # by label, by kind, or by position (the badge)


def test_prompt_shows_labels_kinds_positions_not_hash_ids():
    skill, llm = _skill("ANSWER: 1")
    skill.propose(_world(inventory=["key"]), GOAL)
    prompt = llm.inner.prompts[0]
    assert "chest (container) at (1919, 706)" in prompt and "Inventory: key" in prompt
    assert "hotspot_" not in prompt and "hint" not in prompt.split("Objects on screen:")[1]


def test_answers_tap_and_use_item():
    w = _world(inventory=["key"])
    objects = safe_objects(w)
    chest = 1 + [h.id for h in objects].index("hotspot_chest")
    skill, _ = _skill(f"I will open it.\nANSWER: {chest}")
    p = skill.propose(w, GOAL)
    assert [(a.kind, a.target) for a in p.actions] == [(ActionKind.TAP, "hotspot_chest")]
    skill, _ = _skill(f"ANSWER: {chest} with Key")
    a = skill.propose(w, GOAL).actions[0]
    assert (a.kind, a.item, a.target) == (ActionKind.USE_ITEM, "key", "hotspot_chest")


def test_unusable_answers_fall_back_to_a_random_safe_object_and_count_as_abstentions():
    safe = {h.id for h in safe_objects(_world())}
    for answer in ("", "ANSWER: 99", "tap the chest", "ANSWER: 1 with sword"):    # sword is not held
        skill, llm = _skill(answer)
        p = skill.propose(_world(), GOAL)
        assert p.actions[0].target in safe and "random safe" in p.rationale, answer
        assert llm.abstentions == 1


def test_on_a_screen_of_hud_only_just_the_back_control_is_offered():
    hud = [h for h in LIVE if h.kind == "ui"]
    assert [h.id for h in safe_objects(_world(hud))] == ["hotspot_back"]       # leaving is allowed
    no_back = [h for h in hud if h.label != "back"]
    assert not LLMDirectSkill().can_run(_world(no_back), GOAL)


def test_b0_ollama_config_builds_and_b0_runs_on_the_simulator(cfg_path):
    assert build(load_config(cfg_path("eval_b0_ollama"))).router is not None
    cfg = load_config(cfg_path("eval_b0"), {"run": {"max_steps": 30}})
    result = Agent(cfg, build(cfg)).run()
    assert result.llm_calls > 0 and set(result.skill_counts) == {"llm_direct"}
