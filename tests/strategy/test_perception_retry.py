import json

import pytest

from tricky_doors.app.agent import Agent
from tricky_doors.app.build import build
from tricky_doors.core.config import load_config
from tricky_doors.strategy.episode_log import RunRecorder


class Flaky:
    """Wraps the real perceiver; raises ``error`` on the listed call numbers (1-based)."""

    def __init__(self, inner, fail_on, error=None):
        self.inner, self.fail_on, self.calls = inner, set(fail_on), 0
        self.error = error or RuntimeError("model abstained")

    def observe(self, frame, step):
        self.calls += 1
        if self.calls in self.fail_on:
            raise self.error
        return self.inner.observe(frame, step)


def _setup(tmp_path, cfg_path, fail_on, retries=3, error=None):
    cfg = load_config(cfg_path("default"), {"run": {"perception_retries": retries, "perception_retry_wait_s": 0}})
    parts = build(cfg)
    parts.perceiver = Flaky(parts.perceiver, fail_on, *([error] if error else []))
    rec = RunRecorder(tmp_path / "run", cfg)
    return Agent(cfg, parts, recorder=rec), parts, rec


def _result(rec):
    return json.loads((rec.dir / "result.json").read_text())


def test_a_few_failures_are_retried_and_the_run_still_solves(tmp_path, cfg_path):
    agent, parts, rec = _setup(tmp_path, cfg_path, fail_on={1, 2, 5})
    assert agent.run().solved
    done = _result(rec)
    assert done["end_reason"] == "solved" and done["failed_observations"] == 3
    errors = [json.loads(x) for x in (rec.dir / "steps.jsonl").read_text().splitlines() if "perception_error" in x]
    assert [e["attempt"] for e in errors] == [1, 2, 1]
    assert (rec.dir / "observations" / "failed_0000.json").exists()


def test_too_many_failures_in_a_row_end_the_run_cleanly(tmp_path, cfg_path):
    agent, parts, rec = _setup(tmp_path, cfg_path, fail_on=range(1, 100), retries=3)
    result = agent.run()
    assert not result.solved and result.steps == 0 and parts.device.taps == 0
    reason = _result(rec)["end_reason"]
    assert reason.startswith("perception_failed: 3 failed observations in a row") and "model abstained" in reason


def test_failure_after_an_action_ends_the_run_with_a_result(tmp_path, cfg_path):
    agent, parts, rec = _setup(tmp_path, cfg_path, fail_on=range(3, 100), retries=2)
    result = agent.run()
    assert result.steps == 2 and not result.solved                 # two actions went through, then it gave up
    assert _result(rec)["end_reason"].startswith("perception_failed")
    assert (rec.dir / "memory.json").exists()


def test_a_stub_perceiver_is_not_retried(tmp_path, cfg_path):
    agent, parts, rec = _setup(tmp_path, cfg_path, fail_on=range(1, 100), error=NotImplementedError("Member 1: ..."))
    agent.run()
    assert parts.perceiver.calls == 1
    assert _result(rec)["end_reason"].startswith("perception_failed: perception not implemented")


@pytest.mark.parametrize("retries", [0, 1])
def test_zero_or_one_retry_means_a_single_attempt(tmp_path, cfg_path, retries):
    agent, parts, rec = _setup(tmp_path, cfg_path, fail_on={1}, retries=retries)
    agent.run()
    assert parts.perceiver.calls == 1 and _result(rec)["end_reason"].startswith("perception_failed")
