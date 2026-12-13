from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.contracts.actions import ActionKind
from tricky_doors.contracts.goals import Goal, GoalKind
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.contracts.skill import SkillContext
from tricky_doors.core.config import load_config
from tricky_doors.memory.world_model import WorldModel
from tricky_doors.strategy.enter_code_skill import EnterCodeSkill, code_candidates, keypad_buttons
from tricky_doors.strategy.llm_client import MockLLM

GOAL = Goal(kind=GoalKind.EXPLORE)


def _keypad(by_label=False):
    if by_label:
        return [Hotspot(id=f"btn{i}", bbox=(i * 10, 0, i * 10 + 9, 9), label=str(i)) for i in range(10)]
    return [Hotspot(id=f"d{i}", bbox=(i * 10, 0, i * 10 + 9, 9), kind="button") for i in range(10)]


def _world(texts, hotspots=None):
    w = WorldModel()
    w.update(observation=Observation(step=0, scene_id="study", texts=texts))
    w.update(observation=Observation(step=1, scene_id="kitchen", hotspots=hotspots or _keypad()))
    return w


def _pressed(world, proposal):
    """Which key each press lands on (keys are pressed by position, not by id)."""
    by_xy = {h.center: h.id for h in world.hotspots()}
    assert all(a.kind == ActionKind.TAP and a.target is None for a in proposal.actions)
    return [by_xy[a.xy] for a in proposal.actions]


def test_code_candidates_prefers_newest_code_clue():
    texts = ["Room 12", "Kitchen code: 1984", "Painted in 1730", "The safe code is 0451"]
    assert code_candidates(texts) == ["0451", "1984", "1730"]          # '12' too short
    assert code_candidates(["phone 123456789"]) == []                   # too long


def test_keypad_by_id_or_label_needs_at_least_nine_digits():
    assert keypad_buttons(_keypad())["7"] == "d7"
    assert keypad_buttons(_keypad(by_label=True))["7"] == "btn7"
    assert "0" not in keypad_buttons(_keypad()[1:])                  # 1-9 without 0 is still a keypad
    assert keypad_buttons(_keypad()[:8]) == {}


def test_label_variants():
    for label in ("7", "button 7", "Key 7", "seven", "7 button", "digit 7"):
        keys = [Hotspot(id=f"h{i}", bbox=(i * 10, 0, i * 10 + 9, 9), label=str(i)) for i in range(10) if i != 7]
        keys.append(Hotspot(id="x", bbox=(70, 0, 79, 9), label=label))
        assert keypad_buttons(keys)["7"] == "x", label


def _grid(rows, with_zero=None, noise=0):
    """Hash-id boxes in a phone layout, no labels (what real perception returns)."""
    out = []
    for r in range(rows):
        for c in range(3):
            out.append(Hotspot(id=f"hotspot_{r}{c}", bbox=(400 + 150 * c + noise * r, 300 + 150 * r,
                                                          520 + 150 * c + noise * r, 420 + 150 * r)))
    if with_zero:
        out.append(Hotspot(id="hotspot_zero", bbox=(550, 750, 670, 870)))
    return out


def test_keypad_from_grid_position_when_ids_and_labels_say_nothing():
    keys = keypad_buttons(_grid(3))
    assert keys["1"] == "hotspot_00" and keys["3"] == "hotspot_02" and keys["9"] == "hotspot_22" and "0" not in keys
    keys = keypad_buttons(_grid(3, with_zero=True) + [Hotspot(id="lamp", bbox=(0, 0, 900, 200))])
    assert keys["0"] == "hotspot_zero" and keys["5"] == "hotspot_11"   # unrelated big box ignored
    dup = _grid(3) + [Hotspot(id="dup", bbox=(401, 301, 521, 421), label="small button")]
    assert keypad_buttons(dup)["1"] in ("hotspot_00", "dup")          # duplicate box does not break the grid
    assert keypad_buttons(_grid(2)) == {}                             # 6 boxes are not a keypad
    assert keypad_buttons(_grid(3, noise=120)) == {}                   # columns do not line up


def test_only_codes_the_keypad_can_type_are_offered():
    w = _world(["code 1984", "safe code 702"], hotspots=_grid(3))     # 3x3: no 0 key
    skill = EnterCodeSkill()
    assert skill.can_run(w, GOAL)
    assert _pressed(w, skill.propose(w, GOAL)) == ["hotspot_00", "hotspot_22", "hotspot_21", "hotspot_10"]


def test_missed_keypad_without_any_change_is_not_success():
    from tricky_doors.contracts.feedback import Feedback
    from tricky_doors.contracts.skill import Termination

    skill, w = EnterCodeSkill(), _world(["code 123"], hotspots=_grid(3))
    proposal = skill.propose(w, GOAL)
    w.update(observation=Observation(step=2, scene_id="kitchen", hotspots=[]))   # perception missed it
    term = None
    for a in proposal.actions:
        term = skill.check_termination(w, Feedback(step=2, action=a, scene_before="kitchen",
                                                   scene_after="kitchen", changed=False))
    assert term == Termination.FAILED


def test_eligibility():
    skill = EnterCodeSkill()
    assert skill.can_run(_world(["Kitchen code: 1984"]), GOAL)
    assert not skill.can_run(_world(["no digits here"]), GOAL)
    assert not skill.can_run(_world(["code 1984"], hotspots=[Hotspot(id="door", bbox=(0, 0, 5, 5))]), GOAL)


def test_types_the_code_once_then_steps_aside():
    skill, world = EnterCodeSkill(), _world(["Kitchen code: 1984"])
    proposal = skill.propose(world, GOAL)
    assert _pressed(world, proposal) == ["d1", "d9", "d8", "d4"]
    assert all(a.kind == ActionKind.TAP for a in proposal.actions)
    assert not skill.can_run(world, GOAL)                                # same code is not retried


def test_llm_chooses_between_several_codes():
    llm = MockLLM(script=["1730"])
    skill = EnterCodeSkill(SkillContext(llm=llm))
    proposal = skill.propose(_world(["code 1984", "the year 1730 opens it"]), GOAL)
    assert _pressed(_world(["code 1984", "the year 1730 opens it"]), proposal) == ["d1", "d7", "d3", "d0"]
    assert "1984" in llm.prompts[0] and "1730" in llm.prompts[0]


def test_agent_solves_clue_code_scenario(cfg_path):
    cfg = load_config(cfg_path("default"), {"device": {"options": {"scenario": "clue_code"}}})
    result = Agent(cfg, build(cfg)).run()
    assert result.solved and result.skill_counts.get("enter_code") == 1, result


# ---------------------------------------------------------------- verdicts from the executor's feedback
def _type(skill, world, changes):
    """Run one proposal; ``changes[i]`` says whether digit i changed the screen. Returns (code, last termination)."""
    from tricky_doors.contracts.feedback import Feedback

    proposal = skill.propose(world, GOAL)
    term = None
    for action, changed in zip(proposal.actions, changes, strict=False):
        fb = Feedback(step=1, action=action, scene_before="kitchen", scene_after="kitchen", changed=changed)
        term = skill.check_termination(world, fb)
    return "".join(k[1] for k in _pressed(world, proposal)), term


def test_accepted_code_stops_the_skill_even_if_other_codes_exist():
    from tricky_doors.contracts.skill import Termination

    skill, world = EnterCodeSkill(), _world(["code 1984", "painted in 1730"])
    code, term = _type(skill, world, [False, False, False, True])        # last digit opened something
    assert (code, term) == ("1984", Termination.DONE)
    assert not skill.can_run(world, GOAL)                                # 1730 is never typed


def test_rejected_code_lets_the_next_candidate_run():
    from tricky_doors.contracts.skill import Termination

    skill, world = EnterCodeSkill(), _world(["code 1984", "painted in 1730"])
    assert _type(skill, world, [False] * 4) == ("1984", Termination.FAILED)
    assert skill.can_run(world, GOAL)
    assert _type(skill, world, [False, False, False, True]) == ("1730", Termination.DONE)
    assert [v[2] for v in skill.verdicts] == ["rejected", "accepted"]


def test_retries_are_capped_per_keypad():
    skill, world = EnterCodeSkill(max_codes=2), _world(["111 222 333 444"])
    _type(skill, world, [False] * 3)
    _type(skill, world, [False] * 3)
    assert not skill.can_run(world, GOAL)


def test_display_echo_is_not_mistaken_for_success():
    from tricky_doors.contracts.skill import Termination

    skill, world = EnterCodeSkill(), _world(["code 1984"])
    assert _type(skill, world, [True, True, True, True])[1] == Termination.FAILED
