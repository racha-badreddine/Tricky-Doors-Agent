import json

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.app.supervisor import Decision, StepSupervisor, describe_target
from tricky_doors.contracts.actions import Action, ActionKind
from tricky_doors.contracts.observation import Hotspot, Observation
from tricky_doors.core.config import load_config
from tricky_doors.strategy.episode_log import RunRecorder


def _keys(*answers):
    """Fake keyboard: returns the given answers in order, then Enter forever."""
    queue = list(answers)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        return queue.pop(0) if queue else ""

    return ask, asked


def _agent(tmp_path, cfg_path, *answers, scenario="two_rooms"):
    cfg = load_config(cfg_path("default"), {"device": {"options": {"scenario": scenario}}})
    parts = build(cfg)
    ask, asked = _keys(*answers)
    shown = []
    rec = RunRecorder(tmp_path / "run", cfg)
    agent = Agent(cfg, parts, recorder=rec, supervisor=StepSupervisor(ask=ask, say=shown.append))
    return agent, parts, asked, shown, rec


def test_enter_runs_every_action_and_solves(tmp_path, cfg_path):
    agent, parts, asked, shown, _ = _agent(tmp_path, cfg_path)
    result = agent.run()
    assert result.solved
    assert len(asked) == result.steps                     # asked once per action sent
    assert any("next: tap" in line for line in shown)


def test_quit_stops_cleanly_before_anything_is_sent(tmp_path, cfg_path):
    agent, parts, _, _, rec = _agent(tmp_path, cfg_path, "q")
    result = agent.run()
    assert parts.device.taps == 0 and result.steps == 0 and not result.solved
    done = json.loads((rec.dir / "result.json").read_text())
    assert done["end_reason"] == "quit"
    (line,) = (rec.dir / "steps.jsonl").read_text().splitlines()
    assert json.loads(line)["supervisor"] == "quit"


def test_skip_sends_nothing_and_is_logged(tmp_path, cfg_path):
    agent, parts, _, _, rec = _agent(tmp_path, cfg_path, "s", "q")
    agent.run()
    assert parts.device.taps == 0
    decisions = [json.loads(x).get("supervisor") for x in (rec.dir / "steps.jsonl").read_text().splitlines()]
    assert decisions == ["skip", "quit"]


def test_wait_takes_a_new_screenshot_without_tapping(tmp_path, cfg_path):
    agent, parts, _, _, rec = _agent(tmp_path, cfg_path, "w", "q")
    agent.run()
    assert parts.device.taps == 0
    assert len(list((rec.dir / "observations").iterdir())) == 2   # start + the requested new screenshot


def test_run_all_stops_asking(tmp_path, cfg_path):
    agent, _, asked, _, _ = _agent(tmp_path, cfg_path, "a")
    assert agent.run().solved
    assert len(asked) == 1


def test_unknown_key_asks_again_and_closed_input_quits():
    ask, asked = _keys("x", "")
    sup = StepSupervisor(ask=ask, say=lambda _: None)
    obs = Observation(step=0, scene_id="room")
    assert sup.review(1, "explore", "priority order", "", Action(kind=ActionKind.WAIT), obs) == Decision.RUN
    assert len(asked) == 2

    def closed(_):
        raise EOFError

    assert StepSupervisor(ask=closed, say=lambda _: None).review(
        1, "explore", "", "", Action(kind=ActionKind.WAIT), obs) == Decision.QUIT


def test_target_description_shows_label_and_tap_point():
    obs = Observation(step=0, scene_id="room", hotspots=[
        Hotspot(id="hotspot_06", bbox=(60, 1000, 600, 1400), label="cabinet")])
    text = describe_target(Action(kind=ActionKind.TAP, target="hotspot_06"), obs)
    assert "label='cabinet'" in text and "(330, 1200)" in text
    assert "use key on" in describe_target(Action(kind=ActionKind.USE_ITEM, item="key", target="hotspot_06"), obs)
    assert "not in the current observation" in describe_target(Action(kind=ActionKind.TAP, target="gone"), obs)
