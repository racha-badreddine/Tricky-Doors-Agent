import json

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.app.supervisor import StepSupervisor, ask_if_solved
from tricky_doors.core.config import load_config
from tricky_doors.strategy.episode_log import RunRecorder


class NeverDone:
    """Wraps the simulator like a real phone: it cannot report that the level is won."""

    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def is_done(self):
        return False


def _agent(tmp_path, cfg_path, max_steps=3, **kw):
    cfg = load_config(cfg_path("default"), {"run": {"max_steps": max_steps}})
    parts = build(cfg)
    parts.device = NeverDone(parts.device)
    rec = RunRecorder(tmp_path / "run", cfg)
    return Agent(cfg, parts, recorder=rec, **kw), rec


def _done(rec):
    return json.loads((rec.dir / "result.json").read_text())


def test_d_in_step_mode_marks_the_level_solved(tmp_path, cfg_path):
    answers = iter(["", "", "d"])
    sup = StepSupervisor(ask=lambda _: next(answers), say=lambda _: None)
    agent, rec = _agent(tmp_path, cfg_path, supervisor=sup)
    result = agent.run()
    assert (result.solved, result.solved_by, result.steps) == (True, "human", 2)
    assert _done(rec)["end_reason"] == "level marked solved"


def test_judge_is_asked_when_a_phone_run_ends_unsolved(tmp_path, cfg_path):
    asked = []
    agent, rec = _agent(tmp_path, cfg_path, judge=lambda reason: asked.append(reason) or True)
    result = agent.run()
    assert asked == ["max_steps"] and result.solved and result.solved_by == "human"
    assert _done(rec)["solved_by"] == "human"


def test_judge_answering_no_keeps_the_run_unsolved(tmp_path, cfg_path):
    agent, _ = _agent(tmp_path, cfg_path, judge=lambda reason: False)
    result = agent.run()
    assert not result.solved and result.solved_by == ""


def test_judge_is_not_asked_when_the_simulator_already_knows(tmp_path, cfg_path):
    cfg = load_config(cfg_path("default"))
    asked = []
    result = Agent(cfg, build(cfg), judge=lambda r: asked.append(r) or False).run()
    assert result.solved and result.solved_by == "device" and asked == []


def test_ctrl_c_stops_the_run_but_still_records_it(tmp_path, cfg_path):
    calls = iter(["", ""])

    def ask(_):
        try:
            return next(calls)
        except StopIteration:
            raise KeyboardInterrupt from None

    asked = []
    agent, rec = _agent(tmp_path, cfg_path, supervisor=StepSupervisor(ask=ask, say=lambda _: None),
                        judge=lambda reason: asked.append(reason) or False)
    result = agent.run()
    assert result.steps == 2 and asked == ["interrupted"]
    assert _done(rec)["end_reason"] == "interrupted"


def test_ask_if_solved_parses_answers():
    def keys(*a):
        it = iter(a)
        return lambda _: next(it)

    assert ask_if_solved("max_steps", ask=keys("maybe", "Y"), say=lambda _: None) is True
    assert ask_if_solved("quit", ask=keys("no"), say=lambda _: None) is False

    def closed(_):
        raise EOFError

    assert ask_if_solved("quit", ask=closed, say=lambda _: None) is False


def test_a_screen_with_nothing_to_tap_is_waited_out_then_ends_cleanly(tmp_path, cfg_path):
    """Win / loading / black screens have no hotspots: retry, then end with a reason (no crash)."""
    cfg = load_config(cfg_path("default"), {"run": {"perception_retry_wait_s": 0}})
    parts = build(cfg)
    parts.device = NeverDone(parts.device)                 # like a phone: the sim's exit screen is empty
    rec = RunRecorder(tmp_path / "run", cfg)
    asked = []
    result = Agent(cfg, parts, recorder=rec, judge=lambda r: asked.append(r) or True).run()
    assert result.steps >= 1 and result.solved_by == "human"     # reached the empty exit screen
    assert _done(rec)["end_reason"].startswith("nothing to do") and asked[0].startswith("nothing to do")


def test_ctrl_c_at_the_solved_question_counts_as_not_solved():
    from tricky_doors.app.supervisor import ask_if_solved

    def ctrl_c(_prompt):
        raise KeyboardInterrupt

    assert ask_if_solved("interrupted", ask=ctrl_c, say=lambda _m: None) is False


def test_ctrl_c_while_saving_only_prints_a_note():
    import os
    import signal

    from tricky_doors.app.supervisor import ctrl_c_deferred

    notes = []
    before = signal.getsignal(signal.SIGINT)
    with ctrl_c_deferred(say=notes.append):
        signal.raise_signal(signal.SIGINT) if hasattr(signal, "raise_signal") else os.kill(os.getpid(), signal.SIGINT)
    assert notes and "saving the run" in notes[0]
    assert signal.getsignal(signal.SIGINT) is before


def test_json_files_are_written_whole(tmp_path):
    from tricky_doors.strategy.episode_log import _write_json

    _write_json(tmp_path / "result.json", {"steps": 3})
    assert [p.name for p in tmp_path.iterdir()] == ["result.json"]
    assert (tmp_path / "result.json").read_text(encoding="utf-8").startswith("{")
